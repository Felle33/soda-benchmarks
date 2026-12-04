//===-- SODAPTransforms.cpp - SODAP transform dialect ops -----------------===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements SODAP transform dialect extension operations.
//
//===----------------------------------------------------------------------===//

#include "sodap/SODAPTransforms.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Dialect/Transform/IR/TransformDialect.h"
#include "mlir/Dialect/Transform/IR/TransformTypes.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Transforms/RegionUtils.h"
#include "sodap/Dialect/Dataflow/Dataflow.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <numeric>
#include <string>

class SODAPTransformsExtension
    : public ::mlir::transform::TransformDialectExtension<
          SODAPTransformsExtension> {
public:
  using Base::Base;
  void init();
};

void SODAPTransformsExtension::init() {
  declareGeneratedDialect<::mlir::affine::AffineDialect>();
  declareGeneratedDialect<::mlir::memref::MemRefDialect>();
  declareGeneratedDialect<::mlir::arith::ArithDialect>();
  declareGeneratedDialect<::mlir::bufferization::BufferizationDialect>();
  declareGeneratedDialect<::mlir::scf::SCFDialect>();
  declareGeneratedDialect<::mlir::tensor::TensorDialect>();
  declareGeneratedDialect<::mlir::sodap::dataflow::DataflowDialect>();
  registerTransformOps<
#define GET_OP_LIST
#include "sodap/SODAPTransforms.cpp.inc"
      >();
}

#define GET_OP_CLASSES
#include "sodap/SODAPTransforms.cpp.inc"

::mlir::DiagnosedSilenceableFailure
mlir::transform::TagOpsOp::apply(::mlir::transform::TransformRewriter &rewriter,
                                 ::mlir::transform::TransformResults &results,
                                 ::mlir::transform::TransformState &state) {

  auto payload = state.getPayloadOps(getTarget());
  unsigned counter = 0;
  for (Operation *payloadOp : payload) {
    std::string uid = getPrefix().str() + "_" + std::to_string(counter++);
    payloadOp->setAttr("uid", StringAttr::get(payloadOp->getContext(), uid));
  }
  return DiagnosedSilenceableFailure::success();
}

void mlir::transform::TagOpsOp::getEffects(
    ::llvm::SmallVectorImpl<::mlir::MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  modifiesPayload(effects);
}

/// Tile sizes of `op`: `sizes` (one per loop) for its parallel dims (or for
/// the others, if `parallel` is false), 0 for the rest.
static ::mlir::SmallVector<::mlir::OpFoldResult>
tileSizes(::mlir::OpBuilder &builder, ::mlir::linalg::LinalgOp op,
          ::llvm::ArrayRef<int64_t> sizes, bool parallel) {
  using namespace ::mlir;
  SmallVector<OpFoldResult> result;
  for (auto [iterator, size] :
       llvm::zip_equal(op.getIteratorTypesArray(), sizes))
    result.push_back(builder.getIndexAttr(
        (iterator == utils::IteratorType::parallel) == parallel ? size : 0));
  return result;
}

namespace {
/// One dim of a tile: the size of loop `id` (see TileModel), or `fixed`.
struct Extent {
  int id = -1;
  int64_t fixed = 1;
};

/// A tile buffer in the accelerator, and the DMA transfers filling or draining
/// it, if `moves`: one per iteration of `loops`.
struct Tile {
  ::mlir::SmallVector<Extent> extents;
  int64_t elementBytes;
  /// 2 for a ping-pong buffer between tasks, 1 for one inside a compute task.
  int64_t copies;
  bool moves;
  ::mlir::SmallVector<int> loops;
};

/// What tile_and_fuse's nests keep and move, as a function of the size of
/// every loop of the yielded ops. Loop ids follow the yielded ops' order.
struct TileModel {
  ::mlir::SmallVector<int64_t> ranges;
  ::mlir::SmallVector<int64_t> bankFactors, minimums;
  /// The parallel loops of each yielded op.
  ::mlir::SmallVector<::mlir::SmallVector<int>> parallel;
  ::mlir::SmallVector<Tile> tiles;
  /// Loops that must have one size: a task and the one reading its result
  /// exchange tiles of one shape (ping-pong).
  ::llvm::EquivalenceClasses<int> same;
  /// Leaders of classes that must stay whole: their tile meets a whole dim.
  ::llvm::SmallDenseSet<int> whole;
};
} // namespace

static int64_t elementBytes(::mlir::ShapedType type) {
  ::mlir::Type element = type.getElementType();
  return element.isIntOrFloat()
             ? ::llvm::divideCeil(element.getIntOrFloatBitWidth(), 8)
             : 4;
}

/// The tile of an operand read through `map` by loops of the given extents.
static ::mlir::SmallVector<Extent> tileOf(::mlir::AffineMap map,
                                          ::llvm::ArrayRef<Extent> loops,
                                          ::mlir::ShapedType type) {
  using namespace ::mlir;
  SmallVector<Extent> tile;
  for (auto [r, expr] : llvm::enumerate(map.getResults())) {
    if (auto dim = dyn_cast<AffineDimExpr>(expr))
      tile.push_back(loops[dim.getPosition()]);
    else if (isa<AffineConstantExpr>(expr))
      tile.push_back({-1, 1});
    else // ponytail: a window (conv) counts whole; size it if convs matter.
      tile.push_back({-1, type.getDimSize(r)});
  }
  return tile;
}

/// The value of an index argument of a sodap-join-multiple-tiles tile in one
/// invocation (`inv`: the index arguments' values, in order), or a constant.
static int64_t valueIn(::mlir::Value v, ::llvm::ArrayRef<int64_t> inv) {
  using namespace ::mlir;
  if (std::optional<int64_t> c = getConstantIntValue(v))
    return *c;
  auto arg = dyn_cast<BlockArgument>(v);
  auto func = arg ? dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp())
                  : nullptr;
  if (!func || !arg.getType().isIndex())
    return ShapedType::kDynamic;
  size_t position = llvm::count_if(
      func.getArguments().take_front(arg.getArgNumber()),
      [](BlockArgument a) { return a.getType().isIndex(); });
  return position < inv.size() ? inv[position] : ShapedType::kDynamic;
}

/// Dimension `d` of `v` in one invocation: through sodap.dims on an argument,
/// the sizes of an empty tensor, inits and task results.
static int64_t dimIn(::mlir::Value v, unsigned d,
                     ::llvm::ArrayRef<int64_t> inv) {
  using namespace ::mlir;
  while (true) {
    auto type = cast<ShapedType>(v.getType());
    if (!type.isDynamicDim(d))
      return type.getDimSize(d);
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      auto func = dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp());
      auto dims = func ? func.getArgAttrOfType<DenseI64ArrayAttr>(
                             arg.getArgNumber(), "sodap.dims")
                       : nullptr;
      if (!dims || d >= dims.size())
        return ShapedType::kDynamic;
      return valueIn(func.getArgument(dims[d]), inv);
    }
    Operation *def = v.getDefiningOp();
    if (auto empty = dyn_cast<tensor::EmptyOp>(def))
      return valueIn(empty.getDynamicSize(d), inv);
    if (auto alloc = dyn_cast<bufferization::AllocTensorOp>(def))
      return valueIn(alloc.getDynamicSizes()[alloc.getType().getDynamicDimIndex(d)], inv);
    if (auto task = dyn_cast<sodap::dataflow::TaskOp>(def)) {
      v = task.getYieldOp()->getOperand(cast<OpResult>(v).getResultNumber());
      continue;
    }
    if (auto dps = dyn_cast<DestinationStyleOpInterface>(def)) {
      v = dps.getDpsInitOperand(cast<OpResult>(v).getResultNumber())->get();
      continue;
    }
    return ShapedType::kDynamic;
  }
}

/// The loop ranges of `op`, static, or in one invocation if `inv` is given.
static ::mlir::SmallVector<int64_t> loopRanges(::mlir::linalg::LinalgOp op,
                                               ::llvm::ArrayRef<int64_t> inv) {
  using namespace ::mlir;
  if (inv.empty())
    return op.getStaticLoopRanges();
  SmallVector<int64_t> shapes;
  for (OpOperand &operand : op->getOpOperands()) {
    auto type = dyn_cast<ShapedType>(operand.get().getType());
    if (!type)
      continue;
    for (unsigned d = 0; d < type.getRank(); ++d)
      shapes.push_back(dimIn(operand.get(), d, inv));
  }
  return op.getShapesToLoopsMap().compose(shapes);
}

/// The model of the nests tile_and_fuse makes for `lasts`, before tiling, as
/// sodap-dataflow-load-store will cut them: each operand read from outside the
/// tasks (an argument) is loaded a tile at a time, at the innermost loop around
/// its reader (a yielded op reads its inputs in the reduction loops, its init
/// and its fused producers once per parallel tile); each yielded value has a
/// ping-pong buffer, stored a tile at a time if read outside the tasks; values
/// computed in the nest keep a buffer of their own.
static TileModel buildTileModel(::llvm::ArrayRef<::mlir::Operation *> lasts,
                                ::llvm::ArrayRef<int64_t> inv = {}, int64_t computeLanes = 0) {
  using namespace ::mlir;
  using sodap::dataflow::TaskOp;
  TileModel m;
  DenseMap<Value, SmallVector<Extent>> written;
  SmallVector<std::pair<Value, SmallVector<Extent>>> read;
  for (Operation *op : lasts) {
    auto last = cast<linalg::LinalgOp>(op);
    auto task = op->getParentOfType<TaskOp>();
    unsigned firstId = m.ranges.size();
    SmallVector<Extent> leaf, fused;
    SmallVector<int> all, parallel;
    for (auto [iterator, range] : llvm::zip_equal(
             last.getIteratorTypesArray(), loopRanges(last, inv))) {
      int id = m.ranges.size();
      m.ranges.push_back(range); m.bankFactors.push_back(1); m.minimums.push_back(1);
      m.same.insert(id);
      leaf.push_back({id, 0});
      all.push_back(id);
      bool isParallel = iterator == utils::IteratorType::parallel;
      // Producers are fused in the parallel loops: they see whole reductions.
      fused.push_back(isParallel ? Extent{id, 0} : Extent{-1, range});
      if (isParallel)
        parallel.push_back(id);
    }
    m.parallel.push_back(parallel);
    if (computeLanes && last.getNumReductionLoops() && last.getNumDpsInputs() == 2) {
      auto maps = last.getIndexingMapsArray();
      auto uses = [&](unsigned operand,unsigned dim) {
        return llvm::is_contained(maps[operand].getResults(), getAffineDimExpr(dim,last.getContext()));
      };
      int left = -1, right = -1;
      for (auto [d,kind] : llvm::enumerate(last.getIteratorTypesArray())) if (kind == utils::IteratorType::parallel) {
        if (uses(0,d) && !uses(1,d) && (left < 0 || m.ranges[firstId+d] > m.ranges[firstId+left])) left = d;
        if (uses(1,d) && !uses(0,d) && (right < 0 || m.ranges[firstId+d] > m.ranges[firstId+right])) right = d;
      }
      int64_t rows = 1, cols = computeLanes;
      if (right < 0) { rows = computeLanes; cols = 1; }
      else if (left >= 0) for (int64_t f=1; f*f<=computeLanes; ++f) if (!(computeLanes%f)) { rows=f; cols=computeLanes/f; }
      for (auto [dim,factor] : {std::pair<int,int64_t>{left,rows}, {right,cols}}) if (dim >= 0) {
        m.bankFactors[firstId+dim] = factor;
        if (m.ranges[firstId+dim] >= 2*factor) m.minimums[firstId+dim] = factor;
      }
    }

    for (OpOperand &yielded : task.getYieldOp()->getOpOperands()) {
      if (yielded.get().getDefiningOp() != op)
        continue;
      auto result = cast<OpResult>(yielded.get());
      auto type = cast<ShapedType>(result.getType());
      Value taskResult = task->getResult(yielded.getOperandNumber());
      SmallVector<Extent> tile =
          tileOf(last.getIndexingMapMatchingResult(result), leaf, type);
      bool stored = llvm::any_of(taskResult.getUsers(), [](Operation *user) {
        return !user->getParentOfType<TaskOp>();
      });
      m.tiles.push_back({tile, elementBytes(type), 2, stored, parallel});
      written[taskResult] = tile;
    }

    SmallVector<std::pair<linalg::LinalgOp, SmallVector<Extent>>> worklist{
        {last, leaf}};
    while (!worklist.empty()) {
      auto [current, loops] = worklist.pop_back_val();
      bool isLast = current == last;
      for (OpOperand &operand : current->getOpOperands()) {
        auto type = dyn_cast<ShapedType>(operand.get().getType());
        if (!type)
          continue;
        AffineMap map = current.getMatchingIndexingMap(&operand);
        Operation *def = operand.get().getDefiningOp();
        if (isa_and_nonnull<bufferization::AllocTensorOp, tensor::EmptyOp>(def))
          continue;
        if (def && task->isProperAncestor(def)) {
          auto producer = dyn_cast<linalg::LinalgOp>(def);
          if (!producer)
            continue;
          SmallVector<Extent> tile = tileOf(map, isLast ? fused : loops, type);
          m.tiles.push_back({tile, elementBytes(type), 1, false, {}});
          SmallVector<Extent> producerLoops;
          for (int64_t range : loopRanges(producer, inv))
            producerLoops.push_back({-1, range});
          AffineMap producerMap = producer.getIndexingMapMatchingResult(
              cast<OpResult>(operand.get()));
          for (auto [r, expr] : llvm::enumerate(producerMap.getResults()))
            if (auto dim = dyn_cast<AffineDimExpr>(expr))
              producerLoops[dim.getPosition()] = tile[r];
          worklist.push_back({producer, producerLoops});
          continue;
        }
        SmallVector<Extent> tile = tileOf(map, loops, type);
        if (isa_and_nonnull<TaskOp>(def)) {
          read.push_back({operand.get(), tile});
          continue;
        }
        bool everyIteration = isLast && !current.isDpsInit(&operand);
        m.tiles.push_back({tile, elementBytes(type), 2, true,
                           everyIteration ? all : parallel});
      }
    }
  }

  SmallVector<int> whole;
  for (auto &[value, tile] : read) {
    auto it = written.find(value);
    if (it == written.end())
      continue;
    for (auto [a, b] : llvm::zip_equal(tile, it->second)) {
      if (a.id >= 0 && b.id >= 0)
        m.same.unionSets(a.id, b.id);
      else if (a.id >= 0 || b.id >= 0)
        whole.push_back(std::max(a.id, b.id));
    }
  }
  for (int id : whole) m.whole.insert(m.same.getLeaderValue(id));
  for (unsigned i=0;i<m.ranges.size();++i) for (unsigned j=0;j<m.ranges.size();++j)
    if (m.same.getLeaderValue(i) == m.same.getLeaderValue(j)) {
      m.bankFactors[i] = std::lcm(m.bankFactors[i],m.bankFactors[j]);
      m.minimums[i] = std::max(m.minimums[i],m.minimums[j]);
    }
  return m;
}

/// DMA cycles and buffer bytes of the model with loop `id` tiled by `size[id]`.
static std::pair<int64_t, int64_t> tileCost(const TileModel &m,
                                            ::llvm::ArrayRef<int64_t> size,
                                            int64_t requestCycles,
                                            int64_t wordCycles) {
  int64_t cycles = 0, bytes = 0;
  for (const Tile &tile : m.tiles) {
    int64_t elements = 1, rows = 1, physicalElements = 1;
    for (auto [d, extent] : llvm::enumerate(tile.extents)) {
      int64_t n = extent.id < 0 ? extent.fixed : size[extent.id];
      elements *= n;
      int64_t factor = extent.id < 0 ? 1 : m.bankFactors[extent.id];
      physicalElements *= llvm::divideCeil(n,factor)*factor;
      if (d + 1 < tile.extents.size())
        rows *= n;
    }
    bytes += tile.copies * physicalElements * tile.elementBytes;
    if (!tile.moves)
      continue;
    // CopyToDMA: a request per row, then the row's words.
    int64_t transfers = 1;
    for (int id : tile.loops)
      transfers *= m.ranges[id] / size[id];
    int64_t words = elements * llvm::divideCeil(tile.elementBytes, 4);
    cycles += transfers * (rows * requestCycles + words * wordCycles);
  }
  return {cycles, bytes};
}

/// DMA cycles summed over the models (one per invocation), and the bytes of
/// the largest.
static std::pair<int64_t, int64_t> tileCost(::llvm::ArrayRef<TileModel> models,
                                            ::llvm::ArrayRef<int64_t> size,
                                            int64_t requestCycles,
                                            int64_t wordCycles) {
  int64_t cycles = 0, bytes = 0;
  for (const TileModel &m : models) {
    auto [c, b] = tileCost(m, size, requestCycles, wordCycles);
    cycles += c;
    bytes = std::max(bytes, b);
  }
  return {cycles, bytes};
}

/// The sizes, one per loop id, with the fewest DMA cycles summed over the
/// models (one per invocation) whose buffers fit in `budget` bytes (fewer
/// bytes on a tie), each a divisor of its range in every model, and every
/// yielded op with a parallel loop tiled. Empty if none fits.
// ponytail: exhaustive over every class's divisors; prune (e.g. branch and
// bound on bytes) if a kernel has many classes.
static ::mlir::SmallVector<int64_t>
searchTileSizes(::llvm::ArrayRef<TileModel> models, int64_t budget,
                int64_t requestCycles, int64_t wordCycles) {
  using namespace ::mlir;
  const TileModel &m = models.front();
  SmallVector<int> leaders, classOf;
  SmallVector<SmallVector<int64_t>> choices;
  DenseMap<int, int> index;
  for (auto [id, range] : llvm::enumerate(m.ranges)) {
    int leader = m.same.getLeaderValue(id);
    auto [it, inserted] = index.try_emplace(leader, leaders.size());
    if (inserted) {
      leaders.push_back(leader);
      SmallVector<int64_t> divisors;
      for (int64_t d = m.minimums[id]; d <= range; ++d)
        if (llvm::all_of(models,
                         [&](const TileModel &each) {
                           return each.ranges[id] % d == 0;
                         }) &&
            (!m.whole.contains(leader) || d == range))
          divisors.push_back(d);
      choices.push_back(divisors);
    }
    classOf.push_back(it->second);
  }

  SmallVector<size_t> pick(leaders.size(), 0);
  SmallVector<int64_t> size(m.ranges.size()), best;
  int64_t bestCycles = 0, bestBytes = 0;
  while (true) {
    for (auto [id, c] : llvm::enumerate(classOf))
      size[id] = choices[c][pick[c]];
    bool nested = llvm::all_of(m.parallel, [&](const SmallVector<int> &ids) {
      return llvm::any_of(ids, [&](int id) { return size[id] < m.ranges[id]; });
    });
    if (nested) {
      auto [cycles, bytes] = tileCost(models, size, requestCycles, wordCycles);
      if (bytes <= budget &&
          (best.empty() ||
           std::tie(cycles, bytes) < std::tie(bestCycles, bestBytes))) {
        best = size;
        bestCycles = cycles;
        bestBytes = bytes;
      }
    }
    size_t c = 0;
    for (; c < pick.size(); ++c) {
      if (++pick[c] < choices[c].size())
        break;
      pick[c] = 0;
    }
    if (c == pick.size())
      return best;
  }
}

::mlir::DiagnosedSilenceableFailure mlir::transform::TileAndFuseOp::apply(
    ::mlir::transform::TransformRewriter &rewriter,
    ::mlir::transform::TransformResults &results,
    ::mlir::transform::TransformState &state) {
  std::optional<int64_t> maxTileSize = getMaxTileSize();
  ArrayAttr explicitSizes = getTileSizesAttr();
  std::optional<int64_t> plmBytes = getPlmBytes();
  if (maxTileSize.has_value() + static_cast<bool>(explicitSizes) +
          plmBytes.has_value() !=
      1)
    return emitSilenceableError()
           << "expected exactly one of max_tile_size, tile_sizes and plm_bytes";

  // The op producing each yielded value, before anything changes, with its
  // tile sizes, one per loop: the tile of its function in every loop, or
  // tile_sizes below.
  llvm::MapVector<Operation *, SmallVector<int64_t>> lasts;
  // With tile_sizes: the sizes of the reduction loops of the producers fused
  // under a yielded op, in the order the nest has them.
  DenseMap<Operation *, SmallVector<int64_t>> fusedSizes;
  // A tile from sodap-join-multiple-tiles: its index arguments' values in
  // each invocation. Its ranges are dynamic; the sizes must fit them all.
  SmallVector<SmallVector<int64_t>> invocations;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    auto task = dyn_cast<sodap::dataflow::TaskOp>(target);
    auto func = task ? task->getParentOfType<func::FuncOp>() : nullptr;
    if (!func)
      return emitSilenceableError()
             << "expected a dataflow.task in a func.func";
    // A compiler-selected reusable implementation uses one hardware tile
    // independent of all invocation shapes. Explicit transform sizes win.
    if (auto module = func->getParentOfType<ModuleOp>())
      if (auto selected = module->getAttrOfType<ArrayAttr>("sodap.hardware_tile_sizes")) {
        if (!getTileSizesAttr()) {
          explicitSizes = selected;
          plmBytes.reset();
          maxTileSize.reset();
        }
      }
    if (auto module = func->getParentOfType<ModuleOp>())
      if (auto list = module->getAttrOfType<ArrayAttr>("sodap.invocations")) {
        invocations.clear();
        for (Attribute inv : list)
          invocations.push_back(
              llvm::to_vector(cast<DenseI64ArrayAttr>(inv).asArrayRef()));
      }

    // The GCD of every loop range in the function, so every loop tiles
    // evenly and every task gets the same tile.
    int64_t gcd = 0;
    Operation *dynamic = nullptr;
    func.walk([&](linalg::LinalgOp op) {
      for (int64_t range : op.getStaticLoopRanges()) {
        if (ShapedType::isDynamic(range))
          dynamic = op;
        else
          gcd = std::gcd(gcd, range);
      }
    });
    if (dynamic && (invocations.empty() || maxTileSize)) {
      DiagnosedSilenceableFailure diag =
          emitSilenceableError()
          << "expected static loop ranges, or sodap.invocations with "
             "plm_bytes or tile_sizes";
      diag.attachNote(dynamic->getLoc()) << "op";
      return diag;
    }
    int64_t size = 0;
    if (maxTileSize) {
      size = std::min<int64_t>(*maxTileSize, std::max<int64_t>(gcd, 1));
      while (gcd % size != 0)
        --size;
    }

    Value invalid;
    for (Value result : task.getYieldOp().getOperands()) {
      auto last = result.getDefiningOp<linalg::LinalgOp>();
      if (!last || last.getNumParallelLoops() == 0)
        invalid = result;
      else
        lasts.insert({last, SmallVector<int64_t>(last.getNumLoops(), size)});
    }
    if (invalid) {
      DiagnosedSilenceableFailure diag =
          emitSilenceableError()
          << "expected a result produced by a linalg op with a parallel dim";
      diag.attachNote(invalid.getLoc()) << "result";
      return diag;
    }
  }

  if (explicitSizes) {
    if (explicitSizes.size() != lasts.size())
      return emitSilenceableError()
             << "expected " << lasts.size()
             << " lists in tile_sizes, one per yielded op, got "
             << explicitSizes.size();
    for (auto [entry, attr] : llvm::zip_equal(lasts, explicitSizes)) {
      auto &[last, sizes] = entry;
      SmallVector<SmallVector<int64_t>> allRanges;
      if (invocations.empty())
        allRanges.push_back(cast<linalg::LinalgOp>(last).getStaticLoopRanges());
      for (ArrayRef<int64_t> inv : invocations)
        allRanges.push_back(loopRanges(cast<linalg::LinalgOp>(last), inv));
      SmallVector<int64_t> ranges = allRanges.front();
      auto list = dyn_cast<ArrayAttr>(attr);
      // After the op's own sizes: one per reduction loop of the producers
      // fused in its nest (gemm's matmul under its epilogue).
      unsigned fusedReductions = 0;
      if (auto task = last->getParentOfType<sodap::dataflow::TaskOp>())
        task->walk([&](linalg::LinalgOp op) {
          if (op.getOperation() != last)
            fusedReductions += op.getNumReductionLoops();
        });
      if (!list || (list.size() != ranges.size() &&
                    list.size() != ranges.size() + fusedReductions)) {
        DiagnosedSilenceableFailure diag =
            emitSilenceableError() << "expected a list of " << ranges.size()
                                   << " sizes, one per loop of the op";
        if (fusedReductions)
          diag << ", or " << ranges.size() + fusedReductions
               << " with the reduction loops of its fused producers";
        diag.attachNote(last->getLoc()) << "op";
        return diag;
      }
      for (auto [d, element] : llvm::enumerate(list)) {
        auto value = dyn_cast<IntegerAttr>(element);
        int64_t tile = value ? value.getInt() : -1;
        if (d >= ranges.size()) {
          if (tile <= 0) {
            DiagnosedSilenceableFailure diag =
                emitSilenceableError()
                << "expected a positive size #" << d
                << " for a fused producer's reduction loop";
            diag.attachNote(last->getLoc()) << "op";
            return diag;
          }
          fusedSizes[last].push_back(tile);
          continue;
        }
        // With invocations the tiles are cut at run time
        // (sodap-dataflow-tails): a size need not divide the ranges.
        bool divides = !invocations.empty() ||
                       llvm::all_of(allRanges, [&](ArrayRef<int64_t> r) {
                         return tile && r[d] % tile == 0;
                       });
        if (tile < 0 || (tile && !divides) ||
            (!tile && !invocations.empty())) {
          DiagnosedSilenceableFailure diag = emitSilenceableError()
                                             << "expected size #" << d
                                             << (invocations.empty()
                                                     ? " to be 0 or a divisor of "
                                                     : " to be positive, range ")
                                             << ranges[d];
          diag.attachNote(last->getLoc()) << "op";
          return diag;
        }
        sizes[d] = tile;
      }
    }
  }

  SmallVector<Operation *> lastOps =
      llvm::to_vector(llvm::make_first_range(lasts));
  SmallVector<TileModel, 1> models;
  if (invocations.empty())
    models.push_back(buildTileModel(lastOps, {}, getComputeLanes()));
  for (ArrayRef<int64_t> inv : invocations)
    models.push_back(buildTileModel(lastOps, inv, getComputeLanes()));
  const TileModel &model = models.front();
  // Before tiling replaces the ops.
  SetVector<func::FuncOp> funcs;
  for (Operation *last : lastOps)
    funcs.insert(last->getParentOfType<func::FuncOp>());
  int64_t requestCycles = getDmaRequestCycles();
  int64_t wordCycles = getDmaWordCycles();
  if (plmBytes) {
    SmallVector<int64_t> size =
        searchTileSizes(models, *plmBytes, requestCycles, wordCycles);
    if (size.empty())
      return emitSilenceableError()
             << "expected tile sizes whose buffers fit in " << *plmBytes
             << " bytes";
    int id = 0;
    for (auto &[last, sizes] : lasts)
      for (int64_t &tile : sizes) {
        // With invocations a whole range is still a size: it differs
        // between them, and the buffer must not.
        tile = size[id] == model.ranges[id] && invocations.empty() ? 0
                                                                  : size[id];
        ++id;
      }
  }

  // The model's prediction for the sizes used, whichever chose them.
  {
    SmallVector<int64_t> size;
    for (auto &[last, sizes] : lasts)
      llvm::append_range(size, sizes);
    for (auto [tile, range] : llvm::zip_equal(size, model.ranges))
      if (tile == 0)
        tile = range;
    auto [cycles, bytes] = tileCost(models, size, requestCycles, wordCycles);
    emitRemark() << "dma_cycles = " << cycles << ", plm_bytes = " << bytes;
  }

  // Selection is compiler metadata, not a diagnostic parsed by a driver.
  // Opt in only for the bounded single-kernel search; reusable-operator IR is unchanged.
  if (!lastOps.empty()) {
    auto module = lastOps.front()->getParentOfType<ModuleOp>();
    if (module->hasAttr("sodap.capture_tile_selection")) {
      SmallVector<Attribute> selected;
      for (auto &[last, sizes] : lasts) {
        SmallVector<int64_t> all(sizes);
        llvm::append_range(all, fusedSizes.lookup(last));
        SmallVector<Attribute> dims;
        for (int64_t size : all) dims.push_back(rewriter.getI64IntegerAttr(size));
        selected.push_back(rewriter.getArrayAttr(dims));
      }
      module->setAttr("sodap.selected_tile_sizes", rewriter.getArrayAttr(selected));
    }
  }

  // The sizes used, as tile_sizes would give them.
  {
    InFlightDiagnostic remark = emitRemark() << "tile_sizes = [";
    llvm::interleaveComma(lasts, remark, [&](const auto &entry) {
      SmallVector<int64_t> all(entry.second);
      llvm::append_range(all, fusedSizes.lookup(entry.first));
      remark << "[";
      llvm::interleaveComma(all, remark);
      remark << "]";
    });
    remark << "]";
  }

  // With invocations, an element-wise yielded op (GEMM's epilogue) runs
  // only on the part of its tile inside the matrix: its tile sizes, before
  // they become static below, min(step, ub - iv) per loop.
  struct ValidPart {
    linalg::LinalgOp op;
    SmallVector<OpFoldResult> sizes;
  };
  SmallVector<ValidPart> validParts;

  for (auto &[last, sizes] : lasts) {
    OperationName lastName = last->getName();
    auto boundAxes=last->getAttrOfType<DenseI64ArrayAttr>("sodap.bound_axes");
    auto lastIterators=cast<linalg::LinalgOp>(last).getIteratorTypesArray();
    scf::SCFTilingOptions parallelTiling;
    parallelTiling.setTileSizes(
        tileSizes(rewriter, cast<linalg::LinalgOp>(last), sizes, true));
    scf::SCFTileAndFuseOptions options;
    options.setTilingOptions(parallelTiling);
    // Fuse only the tileable producers in the task. LLVM 19 clones a producer
    // before checking that it can be tiled and leaves the clone behind when it
    // can't: a task reading another task's result would get a copy of that
    // whole task in its loop.
    Operation *task = last->getParentOfType<sodap::dataflow::TaskOp>();
    options.setFusionControlFn(
        [task](tensor::ExtractSliceOp, OpResult producer, bool) {
          Operation *op = producer.getOwner();
          return std::make_tuple(
              isa<TilingInterface>(op) && task->isAncestor(op), false);
        });
    rewriter.setInsertionPoint(last);
    FailureOr<scf::SCFTileAndFuseResult> nest =
        scf::tileConsumerAndFuseProducersUsingSCF(
            rewriter, cast<TilingInterface>(last), options);
    if (failed(nest))
      return emitDefiniteFailure() << "failed to tile and fuse";

    if (nest->loops.empty())
      return emitSilenceableError()
             << "expected at least one tiled parallel dimension";

    // Preserve semantic axes, not a hand-selected schedule. Later lowering
    // obtains valid local extents from the actual tiled loop bounds/origins.
    if(boundAxes) {
      unsigned loop=0;
      for(unsigned d=0;d<sizes.size();++d)
        if(sizes[d] && lastIterators[d]==utils::IteratorType::parallel) {
          if(boundAxes[d])nest->loops[loop]->setAttr("sodap.bound_axis",rewriter.getI64IntegerAttr(boundAxes[d]));
          ++loop;
        }
    }

    SmallVector<Operation *> replaced{last};
    llvm::append_range(replaced, nest->fusedProducers);
    for (Operation *op : replaced) {
      for (OpResult result : op->getResults())
        if (Value replacement = nest->replacements.lookup(result))
          rewriter.replaceAllUsesWith(result, replacement);
      if (op->use_empty())
        rewriter.eraseOp(op);
    }

    // The tiled `last` comes first, before the fused producers.
    Operation *tiledLast = nest->tiledAndFusedOps.front();
    assert(tiledLast->getName() == lastName && "expected the tiled consumer");
    (void)lastName;
    SmallVector<linalg::LinalgOp> reductions;
    nest->loops.front().getOperation()->walk([&](linalg::LinalgOp op) {
      if (op.getNumReductionLoops() > 0)
        reductions.push_back(op);
    });
    SmallVector<int64_t> fusedOfLast = fusedSizes.lookup(last);
    ArrayRef<int64_t> fusedLeft = fusedOfLast;
    for (linalg::LinalgOp op : reductions) {
      // A fused producer: the tile of the function in every loop, as `last`
      // got; with tile_sizes, its reduction loops take the sizes after the
      // yielded op's own (its parallel loops are already the tile).
      bool isLast = op.getOperation() == tiledLast;
      SmallVector<int64_t> opSizes =
          isLast ? sizes : SmallVector<int64_t>(op.getNumLoops(), sizes[0]);
      if (!isLast && explicitSizes) {
        if (fusedLeft.size() < op.getNumReductionLoops())
          return emitDefiniteFailure()
                 << "expected the reductions in the yielded op with "
                    "tile_sizes, or a size per reduction loop of its fused "
                    "producers after its own";
        for (auto [type, size] :
             llvm::zip_equal(op.getIteratorTypesArray(), opSizes)) {
          size = 0;
          if (type == utils::IteratorType::reduction) {
            size = fusedLeft.front();
            fusedLeft = fusedLeft.drop_front();
          }
        }
      }
      if (llvm::all_of(llvm::zip_equal(op.getIteratorTypesArray(), opSizes),
                       [](auto pair) {
                         return std::get<0>(pair) ==
                                    utils::IteratorType::parallel ||
                                std::get<1>(pair) == 0;
                       }))
        continue;
      scf::SCFTilingOptions reductionTiling;
      reductionTiling.setTileSizes(tileSizes(rewriter, op, opSizes, false));
      rewriter.setInsertionPoint(op);
      FailureOr<scf::SCFTilingResult> tiled = scf::tileUsingSCF(
          rewriter, cast<TilingInterface>(op.getOperation()), reductionTiling);
      if (failed(tiled))
        return emitDefiniteFailure() << "failed to tile a reduction";
      if(auto axes=op->getAttrOfType<DenseI64ArrayAttr>("sodap.bound_axes")) {
        unsigned loop=0;
        for(auto [d,type]:llvm::enumerate(op.getIteratorTypesArray()))
          if(type==utils::IteratorType::reduction && opSizes[d]) {
            if(axes[d])tiled->loops[loop]->setAttr("sodap.bound_axis",rewriter.getI64IntegerAttr(axes[d]));
            ++loop;
          }
      }
      rewriter.replaceOp(op, tiled->replacements);
    }

    auto elementwise = dyn_cast<linalg::LinalgOp>(tiledLast);
    if (!invocations.empty() && elementwise &&
        elementwise.getNumReductionLoops() == 0 &&
        elementwise.getNumDpsInits() == 1 && elementwise->getNumResults() == 1) {
      // Every tensor operand a tile of the iteration domain (identity map);
      // rank-0 operands (scalars) are left as they are.
      bool identity = llvm::all_of(elementwise->getOpOperands(), [&](OpOperand &o) {
        auto type = dyn_cast<RankedTensorType>(o.get().getType());
        return !type || type.getRank() == 0 ||
               elementwise.getMatchingIndexingMap(&o).isIdentity();
      });
      auto init = elementwise.getDpsInits()[0].getDefiningOp<tensor::ExtractSliceOp>();
      if (identity && init &&
          init.getType().getRank() == int64_t(elementwise.getNumLoops())) {
        ValidPart part{elementwise, {}};
        for (OpFoldResult size : init.getMixedSizes()) {
          auto min = dyn_cast_if_present<Value>(size)
                         ? cast<Value>(size).getDefiningOp<affine::AffineMinOp>()
                         : affine::AffineMinOp();
          if (!min) {
            part.sizes.push_back(size);
            continue;
          }
          // A copy that stays dynamic: the original becomes the step below.
          rewriter.setInsertionPointAfter(min);
          Operation *copy = rewriter.clone(*min);
          copy->setAttr("sodap.valid_size", rewriter.getUnitAttr());
          part.sizes.push_back(copy->getResult(0));
        }
        validParts.push_back(std::move(part));
      }
    }
  }

  // With invocations the tiles keep a static shape: min(step, ub - iv) on a
  // tiled loop becomes the step. The last tile of a range the step doesn't
  // divide then reaches past the range; sodap-dataflow-tails cuts every
  // transfer of a tile of an argument to min(step, range - offset) and pads
  // the local tile with zeros, so the tasks compute on whole tiles.
  if (!invocations.empty()) {
    for (func::FuncOp func : funcs)
      func.walk([&](affine::AffineMinOp min) {
        if (min->hasAttr("sodap.valid_size"))
          return;
        for (Value operand : min.getOperands()) {
          auto loop = scf::getForInductionVarOwner(operand);
          std::optional<int64_t> step =
              loop ? getConstantIntValue(loop.getStep()) : std::nullopt;
          if (!step || !llvm::any_of(min.getMap().getResults(),
                                     [&](AffineExpr e) {
                                       auto c = dyn_cast<AffineConstantExpr>(e);
                                       return c && c.getValue() == *step;
                                     }))
            continue;
          rewriter.setInsertionPoint(min);
          rewriter.replaceOpWithNewOp<arith::ConstantIndexOp>(min, *step);
          return;
        }
      });
  }
  // The element-wise yielded ops on [0, 0][valid sizes] of their static
  // tiles, inserted back: the rest of the tile is never stored
  // (sodap-dataflow-tails cuts the store to the same part).
  for (ValidPart &part : validParts) {
    linalg::LinalgOp op = part.op;
    Location loc = op.getLoc();
    rewriter.setInsertionPoint(op);
    int64_t rank = op.getNumLoops();
    SmallVector<OpFoldResult> zeros(rank, rewriter.getIndexAttr(0)),
        ones(rank, rewriter.getIndexAttr(1));
    IRMapping mapping;
    for (OpOperand &o : op->getOpOperands()) {
      auto type = dyn_cast<RankedTensorType>(o.get().getType());
      if (!type || type.getRank() != rank)
        continue;
      mapping.map(o.get(), rewriter.create<tensor::ExtractSliceOp>(
                               loc, o.get(), zeros, part.sizes, ones));
    }
    Value init = op.getDpsInits()[0];
    Operation *cut = rewriter.clone(*op.getOperation(), mapping);
    cut->getResult(0).setType(mapping.lookup(init).getType());
    Value whole = rewriter.create<tensor::InsertSliceOp>(
        loc, cut->getResult(0), init, zeros, part.sizes, ones);
    rewriter.replaceOp(op, whole);
  }
  for (func::FuncOp func : funcs)
    func.walk([](affine::AffineMinOp min) { min->removeAttr("sodap.valid_size"); });
  return DiagnosedSilenceableFailure::success();
}

void mlir::transform::TileAndFuseOp::getEffects(
    ::llvm::SmallVectorImpl<::mlir::MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  modifiesPayload(effects);
}

::mlir::DiagnosedSilenceableFailure mlir::transform::CreateTasksOp::apply(
    ::mlir::transform::TransformRewriter &rewriter,
    ::mlir::transform::TransformResults &results,
    ::mlir::transform::TransformState &state) {
  namespace df = ::mlir::sodap::dataflow;
  SmallVector<Operation *> dispatches;
  for (Operation *target : state.getPayloadOps(getTarget())) {
    auto func = dyn_cast<func::FuncOp>(target);
    if (!func || !func.getBody().hasOneBlock())
      return emitSilenceableError() << "expected a func.func with one block";
    Block &body = func.getBody().front();

    // The compute ops, in program order.
    SmallVector<Operation *> computes;
    for (Operation &op : body.without_terminator()) {
      auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
      if (linalgOp && linalgOp.hasPureTensorSemantics())
        computes.push_back(&op);
      else if (!isa<tensor::EmptyOp, arith::ConstantOp>(op)) {
        DiagnosedSilenceableFailure diag =
            emitSilenceableError()
            << "expected only linalg ops on tensors, tensor.empty and "
               "constants";
        diag.attachNote(op.getLoc()) << "op";
        return diag;
      }
    }
    if (computes.empty())
      return emitSilenceableError() << "expected a linalg op";

    // The partition: ops chained through their inits, then the groups.
    llvm::EquivalenceClasses<Operation *> partition;
    auto isCompute = [&](Operation *op) {
      return op && partition.findValue(op) != partition.end();
    };
    for (Operation *op : computes) {
      partition.insert(op);
      for (OpOperand &init : cast<linalg::LinalgOp>(op).getDpsInitsMutable())
        if (Operation *producer = init.get().getDefiningOp();
            isCompute(producer))
          partition.unionSets(op, producer);
    }
    for (Value handle : getGroups()) {
      Operation *first = nullptr;
      for (Operation *op : state.getPayloadOps(handle)) {
        if (!func->isAncestor(op))
          continue;
        if (!isCompute(op)) {
          DiagnosedSilenceableFailure diag =
              emitSilenceableError()
              << "expected grouped ops to be linalg ops of the function";
          diag.attachNote(op->getLoc()) << "op";
          return diag;
        }
        if (first)
          partition.unionSets(first, op);
        first = op;
      }
    }

    // The groups, in program order of their first op.
    SmallVector<SmallVector<Operation *>> groups;
    DenseMap<Operation *, unsigned> groupOfLeader;
    for (Operation *op : computes) {
      auto [it, inserted] = groupOfLeader.try_emplace(
          partition.getLeaderValue(op), groups.size());
      if (inserted)
        groups.emplace_back();
      groups[it->second].push_back(op);
    }
    auto groupOf = [&](Operation *op) {
      return groupOfLeader.lookup(partition.getLeaderValue(op));
    };

    // The task order: a group after the groups whose results it uses, in
    // program order when there is a choice.
    SmallVector<llvm::SmallSetVector<unsigned, 4>> deps(groups.size());
    for (auto [i, ops] : llvm::enumerate(groups))
      for (Operation *op : ops)
        for (Value operand : op->getOperands())
          if (Operation *def = operand.getDefiningOp();
              isCompute(def) && groupOf(def) != i)
            deps[i].insert(groupOf(def));
    SmallVector<unsigned> order;
    SmallVector<bool> placed(groups.size(), false);
    while (order.size() < groups.size()) {
      unsigned next = 0;
      while (next < groups.size() &&
             (placed[next] || !llvm::all_of(deps[next], [&](unsigned dep) {
               return placed[dep];
             })))
        ++next;
      if (next == groups.size())
        return emitSilenceableError() << "expected groups that don't depend "
                                         "on each other";
      placed[next] = true;
      order.push_back(next);
    }

    // What each group yields, its results used outside it, and the init each
    // one is written into: the root of its chain of inits, a tensor.empty.
    SmallVector<llvm::SmallSetVector<Value, 4>> yields(groups.size());
    SmallVector<llvm::SmallSetVector<OpOperand *, 4>> edges(groups.size());
    for (unsigned i = 0; i < groups.size(); ++i)
      for (Operation *op : groups[i])
        for (OpResult result : op->getResults()) {
          if (llvm::all_of(result.getUsers(), [&](Operation *user) {
                return isCompute(user) && groupOf(user) == i;
              }))
            continue;
          yields[i].insert(result);
          OpOperand *init = nullptr;
          for (OpResult value = result; value && isCompute(value.getOwner());
               value = dyn_cast<OpResult>(init->get()))
            init = cast<DestinationStyleOpInterface>(value.getOwner())
                       .getTiedOpOperand(value);
          if (!init->get().getDefiningOp<tensor::EmptyOp>()) {
            DiagnosedSilenceableFailure diag =
                emitSilenceableError()
                << "expected an edge written into a tensor.empty";
            diag.attachNote(op->getLoc()) << "op";
            return diag;
          }
          edges[i].insert(init);
        }

    // The values the function returns, from the dispatch.
    auto ret = cast<func::ReturnOp>(body.getTerminator());
    llvm::SmallSetVector<Value, 4> outputs;
    for (Value value : ret.getOperands())
      if (isCompute(value.getDefiningOp()))
        outputs.insert(value);

    Location loc = func.getLoc();
    rewriter.setInsertionPoint(ret);
    auto dispatch = rewriter.create<df::DispatchOp>(
        loc, TypeRange(ValueRange(outputs.getArrayRef())));
    Block *dispatchBlock = rewriter.createBlock(&dispatch.getBody());
    DenseMap<Value, Value> taskResults;
    for (unsigned i : order) {
      rewriter.setInsertionPointToEnd(dispatchBlock);
      for (OpOperand *edge : edges[i]) {
        auto empty = edge->get().getDefiningOp<tensor::EmptyOp>();
        Value buffer = rewriter.create<bufferization::AllocTensorOp>(
            empty.getLoc(), empty.getType(), empty.getDynamicSizes());
        rewriter.modifyOpInPlace(edge->getOwner(), [&] { edge->set(buffer); });
      }

      auto task = rewriter.create<df::TaskOp>(
          loc, TypeRange(ValueRange(yields[i].getArrayRef())));
      task->setAttr("compute", rewriter.getUnitAttr());
      Block *taskBlock = rewriter.createBlock(&task.getBody());
      for (Operation *op : groups[i]) {
        rewriter.moveOpBefore(op, taskBlock, taskBlock->end());
        // A private init: a tensor.empty of its own, in the task.
        for (OpOperand &operand : op->getOpOperands())
          if (auto empty = operand.get().getDefiningOp<tensor::EmptyOp>();
              empty && !task->isAncestor(empty)) {
            rewriter.setInsertionPoint(op);
            Value copy = rewriter.clone(*empty)->getResult(0);
            rewriter.modifyOpInPlace(op, [&] { operand.set(copy); });
          }
      }
      rewriter.setInsertionPointToEnd(taskBlock);
      rewriter.create<df::YieldOp>(loc, yields[i].getArrayRef());

      for (auto [value, result] : llvm::zip(yields[i], task.getResults())) {
        rewriter.replaceUsesWithIf(value, result, [&](OpOperand &use) {
          return !task->isAncestor(use.getOwner());
        });
        taskResults[value] = result;
      }
    }
    rewriter.setInsertionPointToEnd(dispatchBlock);
    SmallVector<Value> dispatchYields;
    for (Value output : outputs)
      dispatchYields.push_back(taskResults.lookup(output));
    rewriter.create<df::YieldOp>(loc, dispatchYields);
    for (auto [value, result] :
         llvm::zip(dispatchYields, dispatch.getResults()))
      rewriter.replaceUsesWithIf(value, result, [&](OpOperand &use) {
        return use.getOwner() == ret;
      });

    for (Operation &op : llvm::make_early_inc_range(body))
      if (isa<tensor::EmptyOp>(op) && op.use_empty())
        rewriter.eraseOp(&op);
    dispatches.push_back(dispatch);
  }
  results.set(cast<OpResult>(getDispatch()), dispatches);
  return DiagnosedSilenceableFailure::success();
}

void mlir::transform::CreateTasksOp::getEffects(
    ::llvm::SmallVectorImpl<::mlir::MemoryEffects::EffectInstance> &effects) {
  onlyReadsHandle(getTargetMutable(), effects);
  onlyReadsHandle(getGroupsMutable(), effects);
  producesHandle(getOperation()->getOpResults(), effects);
  modifiesPayload(effects);
}

namespace mlir {
namespace sodap {
void registerSODAPTransforms(::mlir::DialectRegistry &registry) {
  registry.addExtensions<SODAPTransformsExtension>();
}
} // namespace sodap
} // namespace mlir
