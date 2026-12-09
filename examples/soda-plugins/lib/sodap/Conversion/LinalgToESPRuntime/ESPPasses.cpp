//===- ESPPasses.cpp - Host-side ESP lowering passes -------------*- C++-*-===//
//
// This file is licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"

#include "sodap/Dialect/Dataflow/Dataflow.h"
#include "sodap/ExecutionEngine/DmaTransport.h"
#include "sodap/SODAPPasses.h"

/// ESP runtime wrapper function names — mirror the C invocation steps.
static constexpr const char *kEspAllocShared = "esp_alloc_shared";
static constexpr const char *kEspFreeShared = "esp_free_shared";
static constexpr const char *kEspCopyToSharedF32 = "esp_copy_to_shared_f32";
static constexpr const char *kEspCopyFromSharedF32 = "esp_copy_from_shared_f32";
static constexpr const char *kEspAccelStart = "esp_accel_start";
static constexpr const char *kEspAccelWait = "esp_accel_wait";
static constexpr const char *kEspProfBegin = "esp_prof_begin";
static constexpr const char *kEspProfEnd = "esp_prof_end";

/// Region ids for esp_prof_begin/end. Must match esp_prof.h.
static constexpr uint32_t kProfPack = 1;
static constexpr uint32_t kProfAccel = 2;
static constexpr uint32_t kProfUnpack = 3;
static constexpr uint32_t kProfAlloc = 5;
static constexpr uint32_t kProfKernel = 7;

using namespace mlir;

namespace mlir::sodap {
#define GEN_PASS_DEF_LAUNCHESTOESP
#define GEN_PASS_DEF_PROFILEKERNEL
#define GEN_PASS_DEF_ORDERKERNELARGUMENTS
#include "sodap/SODAPPasses.h.inc"

namespace {

/// Look up or create a private function declaration in the module.
static FlatSymbolRefAttr getOrInsertFunc(ModuleOp module, OpBuilder &builder,
                                         StringRef name, TypeRange resultTypes,
                                         TypeRange argTypes) {
  MLIRContext *ctx = module.getContext();
  auto symRef = SymbolRefAttr::get(ctx, name);
  if (module.lookupSymbol<func::FuncOp>(symRef.getAttr()))
    return symRef;

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  auto funcOp = builder.create<func::FuncOp>(
      module.getLoc(), name, FunctionType::get(ctx, argTypes, resultTypes));
  funcOp.setPrivate();
  return symRef;
}

class ProfileKernel : public impl::ProfileKernelBase<ProfileKernel> {
public:
  using impl::ProfileKernelBase<ProfileKernel>::ProfileKernelBase;
  void runOnOperation() final {
    ModuleOp module = getOperation();
    auto function = module.lookupSymbol<func::FuncOp>(kernel);
    if (!function || function.isExternal()) {
      module.emitError("no function with a body named '") << kernel << "'";
      return signalPassFailure();
    }
    // Reapplying a pipeline must not nest the same profiler region.
    if (function->hasAttr("sodap.kernel_profiled"))
      return;
    OpBuilder builder(module.getContext());
    Type i32 = builder.getI32Type();
    getOrInsertFunc(module, builder, kEspProfBegin, {}, {i32});
    getOrInsertFunc(module, builder, kEspProfEnd, {}, {i32});
    builder.setInsertionPointToStart(&function.getBody().front());
    Value id = builder.create<arith::ConstantIntOp>(function.getLoc(),
                                                    kProfKernel, 32);
    builder.create<func::CallOp>(function.getLoc(), kEspProfBegin, TypeRange{},
                                 ValueRange{id});
    function.walk([&](func::ReturnOp ret) {
      builder.setInsertionPoint(ret);
      builder.create<func::CallOp>(ret.getLoc(), kEspProfEnd, TypeRange{},
                                   ValueRange{id});
    });
    function->setAttr("sodap.kernel_profiled", builder.getUnitAttr());
  }
};

/// The host's ESP runtime calls, at the builder's insertion point. Operands
/// lie in shared memory at word offsets; the data is copied as its bits: the
/// accelerator reads `f32` from the DMA channel as is.
struct EspCalls {
  OpBuilder &builder;
  Location loc;
  unsigned dmaWordStride;
  bool profile;
  unsigned dmaDataWidth = 0;

  /// Declares what the calls below use.
  void declare(ModuleOp module) {
    OpBuilder::InsertionGuard guard(builder);
    Type i32Ty = builder.getI32Type();
    Type i64Ty = builder.getI64Type();
    Type urMemRefF32 = UnrankedMemRefType::get(builder.getF32Type(), 0);
    getOrInsertFunc(module, builder, kEspAllocShared, {i64Ty}, {i64Ty});
    getOrInsertFunc(module, builder, kEspFreeShared, {}, {i64Ty});
    SmallVector<Type> inTypes{urMemRefF32, i64Ty, i64Ty};
    SmallVector<Type> outTypes{i64Ty, i64Ty, urMemRefF32};
    if (dmaWordStride != 1 || dmaDataWidth) {
      inTypes.push_back(i64Ty);
      outTypes.push_back(i64Ty);
    }
    getOrInsertFunc(module, builder, copyInName(), {}, inTypes);
    getOrInsertFunc(module, builder, copyOutName(), {}, outTypes);
    getOrInsertFunc(module, builder, kEspAccelStart, {}, {});
    getOrInsertFunc(module, builder, kEspAccelWait, {}, {});
    if (profile) {
      getOrInsertFunc(module, builder, kEspProfBegin, {}, {i32Ty});
      getOrInsertFunc(module, builder, kEspProfEnd, {}, {i32Ty});
    }
  }

  StringRef copyInName() const {
    if (dmaDataWidth) return "esp_copy_to_shared_f32_packed";
    return dmaWordStride == 1 ? kEspCopyToSharedF32
                              : "esp_copy_to_shared_f32_strided";
  }
  StringRef copyOutName() const {
    if (dmaDataWidth) return "esp_copy_from_shared_f32_packed";
    return dmaWordStride == 1 ? kEspCopyFromSharedF32
                              : "esp_copy_from_shared_f32_strided";
  }

  Value constant(int64_t value) {
    return builder.create<arith::ConstantOp>(loc, builder.getI64Type(),
                                             builder.getI64IntegerAttr(value));
  }
  void mark(const char *callee, uint32_t region) {
    if (!profile)
      return;
    Value id = builder.create<arith::ConstantIntOp>(loc, region, 32);
    builder.create<func::CallOp>(loc, callee, TypeRange{}, ValueRange{id});
  }
  Value alloc(int64_t words) {
    mark(kEspProfBegin, kProfAlloc);
    Value handle = builder
                       .create<func::CallOp>(loc, kEspAllocShared,
                                             TypeRange{builder.getI64Type()},
                                             ValueRange{constant(words * 4)})
                       .getResult(0);
    mark(kEspProfEnd, kProfAlloc);
    return handle;
  }
  void free(Value handle) {
    builder.create<func::CallOp>(loc, kEspFreeShared, TypeRange{},
                                 ValueRange{handle});
  }
  void copyIn(Value value, Value handle, int64_t offset) {
    Value cast = builder.create<memref::CastOp>(
        loc, UnrankedMemRefType::get(builder.getF32Type(), 0), value);
    SmallVector<Value> args{cast, handle, constant(dmaDataWidth ? offset * 4 : offset)};
    if (dmaWordStride != 1 || dmaDataWidth)
      args.push_back(constant(dmaDataWidth ? dmaDataWidth : dmaWordStride));
    builder.create<func::CallOp>(loc, copyInName(), TypeRange{}, args);
  }
  void copyOut(Value handle, int64_t offset, Value value) {
    Value cast = builder.create<memref::CastOp>(
        loc, UnrankedMemRefType::get(builder.getF32Type(), 0), value);
    SmallVector<Value> args{handle, constant(dmaDataWidth ? offset * 4 : offset), cast};
    if (dmaWordStride != 1 || dmaDataWidth)
      args.push_back(constant(dmaDataWidth ? dmaDataWidth : dmaWordStride));
    builder.create<func::CallOp>(loc, copyOutName(), TypeRange{}, args);
  }
  void run() {
    mark(kEspProfBegin, kProfAccel);
    builder.create<func::CallOp>(loc, kEspAccelStart, TypeRange{}, ValueRange{});
    builder.create<func::CallOp>(loc, kEspAccelWait, TypeRange{}, ValueRange{});
    mark(kEspProfEnd, kProfAccel);
  }
};

/// The words of an f32 memref with a static shape and the identity layout in
/// shared memory, or failure.
static FailureOr<int64_t> sharedWords(Value value, Location loc,
                                      unsigned dmaWordStride, unsigned dmaDataWidth = 0) {
  auto type = dyn_cast<MemRefType>(value.getType());
  if (!type || !type.getElementType().isF32() || !type.hasStaticShape() ||
      !type.getLayout().isIdentity())
    return emitError(loc, "expected f32 memrefs with static shapes and the "
                          "identity layout, got ")
           << value.getType();
  if (dmaDataWidth) {
    uint64_t words;
    if (!::sodap::DmaTransport{dmaDataWidth}.tensorWords(type.getShape().data(),type.getRank(),words))
      return emitError(loc,"invalid packed DMA layout/width or address range");
    return int64_t(words);
  }
  return type.getNumElements() * dmaWordStride;
}

/// A result of a launch that the host only copies into an out-param of its
/// function (`buffer-results-to-out-params`): the launch writes the out-param
/// instead, and the allocation and the copy go.
static void forwardOutParams(dataflow::LaunchOp launch) {
  for (OpOperand &out : launch.getOutsMutable()) {
    auto alloc = out.get().getDefiningOp<memref::AllocOp>();
    if (!alloc || !llvm::hasNItems(alloc->getUses(), 2))
      continue;
    memref::CopyOp copy;
    for (Operation *user : alloc->getUsers())
      if (auto c = dyn_cast<memref::CopyOp>(user);
          c && c.getSource() == alloc.getResult())
        copy = c;
    auto arg = copy ? dyn_cast<BlockArgument>(copy.getTarget()) : nullptr;
    if (!arg || !arg.hasOneUse() || arg.getType() != alloc.getType() ||
        !isa<func::FuncOp>(arg.getOwner()->getParentOp()) ||
        copy->getBlock() != launch->getBlock() ||
        copy->isBeforeInBlock(launch))
      continue;
    out.set(arg);
    copy.erase();
    alloc.erase();
  }
}

class LaunchesToESP : public impl::LaunchesToESPBase<LaunchesToESP> {
public:
  using impl::LaunchesToESPBase<LaunchesToESP>::LaunchesToESPBase;

  void runOnOperation() final {
    ModuleOp module = getOperation();
    if (dmaWordStride != 1 && dmaWordStride != 2) {
      module.emitError("dma-word-stride must be 1 or 2");
      return signalPassFailure();
    }
    SmallVector<ModuleOp> tiles;
    for (auto tile : module.getOps<ModuleOp>())
      if (tile->hasAttr("sodap.tile"))
        tiles.push_back(tile);
    SmallVector<dataflow::LaunchOp> launches;
    module.walk([&](dataflow::LaunchOp launch) { launches.push_back(launch); });
    if (launches.empty())
      return;
    if (tiles.size() != 1) {
      module.emitError("expected one tile module, got ") << tiles.size();
      return signalPassFailure();
    }
    func::FuncOp host = launches.front()->getParentOfType<func::FuncOp>();
    auto argumentOrder=host->getAttrOfType<DenseI64ArrayAttr>("sodap.kernel_argument_order");
    if (!argumentOrderFile.empty()) {
      if (!argumentOrder || argumentOrder.size()!=host.getNumArguments()) {
        host.emitError("missing or inconsistent single-kernel argument order from outline pass");
        return signalPassFailure();
      }
      std::error_code ec;
      llvm::raw_fd_ostream out(argumentOrderFile,ec);
      if (ec) { host.emitError(ec.message()); return signalPassFailure(); }
      llvm::interleave(argumentOrder.asArrayRef(),out," "); out << "\n";
    }
    host->removeAttr("sodap.kernel_argument_order");
    for (dataflow::LaunchOp launch : launches) {
      if (launch->getParentOfType<func::FuncOp>() != host ||
          launch->getBlock() != launches.front()->getBlock()) {
        launch.emitOpError("expected every launch in one block");
        return signalPassFailure();
      }
      if (launch.getNumResults() != 0) {
        launch.emitOpError("expected a bufferized launch");
        return signalPassFailure();
      }
      if (launch.getKernel().getRootReference() != tiles.front().getSymNameAttr()) {
        launch.emitOpError("expected a kernel in the tile module");
        return signalPassFailure();
      }
      auto first = launches.front();
      if (launch.getKernel() != first.getKernel() ||
          launch.getInputs().size() != first.getInputs().size() ||
          launch.getOuts().size() != first.getOuts().size() ||
          launch->getOperandTypes() != first->getOperandTypes()) {
        launch.emitOpError("expected identical kernel and static buffer ABI "
                           "for every launch of one hardware tile");
        return signalPassFailure();
      }
      for (Value operand : launch->getOperands())
        if (failed(sharedWords(operand, launch.getLoc(), dmaWordStride, dmaDataWidth)))
          return signalPassFailure();
      forwardOutParams(launch);
    }

    // The operands one after the other, as copy-to-dma lays out the kernel's
    // arguments; each launch copies all its operands in and its outs out.
    SmallVector<int64_t> offsets;
    int64_t words = 0;
    for (Value operand : launches.front()->getOperands()) {
      FailureOr<int64_t> size =
          sharedWords(operand, launches.front().getLoc(), dmaWordStride, dmaDataWidth);
      if (failed(size))
        return signalPassFailure();
      offsets.push_back(words);
      words += *size;
    }

    OpBuilder builder(module.getContext());
    builder.setInsertionPoint(launches.front());
    EspCalls esp{builder, launches.front().getLoc(), dmaWordStride, profile, dmaDataWidth};
    esp.declare(module);
    Value handle = esp.alloc(words);
    for (dataflow::LaunchOp launch : launches) {
      unsigned numInputs = launch.getInputs().size();
      builder.setInsertionPoint(launch);
      esp.loc = launch.getLoc();
      esp.mark(kEspProfBegin, kProfPack);
      for (auto [i, operand] : llvm::enumerate(launch->getOperands()))
        if (i < numInputs || !operand.getDefiningOp<memref::AllocOp>())
          esp.copyIn(operand, handle, offsets[i]);
      esp.mark(kEspProfEnd, kProfPack);
      esp.run();
      esp.mark(kEspProfBegin, kProfUnpack);
      for (auto [i, out] : llvm::enumerate(launch.getOuts()))
        esp.copyOut(handle, offsets[numInputs + i], out);
      esp.mark(kEspProfEnd, kProfUnpack);
    }
    esp.free(handle);
    for (dataflow::LaunchOp launch : launches)
      launch.erase();
    tiles.front().erase();
    host.setSymName(this->host);
  }
};

/// The soda ops by name: the plugin doesn't link the soda dialect.
class OrderKernelArguments
    : public impl::OrderKernelArgumentsBase<OrderKernelArguments> {
public:
  using Base::Base;
  void runOnOperation() override {
    ModuleOp module = getOperation();
    WalkResult result = module.walk([&](Operation *launch) {
      if (launch->getName().getStringRef() != "soda.launch_func")
        return WalkResult::advance();
      return succeeded(order(module, launch)) ? WalkResult::advance()
                                              : WalkResult::interrupt();
    });
    if (result.wasInterrupted())
      signalPassFailure();
  }

private:
  /// The op named `name` with symbol `symbol` under `scope`, if any.
  static Operation *find(Operation *scope, StringRef name, StringAttr symbol) {
    Operation *found = nullptr;
    scope->walk([&](Operation *op) {
      if (op->getName().getStringRef() == name &&
          op->getAttrOfType<StringAttr>("sym_name") == symbol) {
        found = op;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return found;
  }

  LogicalResult order(ModuleOp module, Operation *launch) {
    auto ref = launch->getAttrOfType<SymbolRefAttr>("kernel");
    Operation *container =
        ref ? find(module, "soda.module", ref.getRootReference()) : nullptr;
    Operation *kernel =
        container ? find(container, "soda.func", ref.getLeafReference())
                  : nullptr;
    if (!kernel || kernel->getNumRegions() != 1 || kernel->getRegion(0).empty())
      return launch->emitOpError("expected the kernel's soda.func");
    if (auto sizes =
            launch->getAttrOfType<DenseI32ArrayAttr>("operandSegmentSizes");
        sizes && sizes.asArrayRef().front() != 0)
      return launch->emitOpError("expected no async dependencies");

    // Each operand a distinct argument of the caller: sort by its number.
    Block &caller = launch->getParentOfType<func::FuncOp>().front();
    SmallVector<unsigned> numbers;
    for (Value operand : launch->getOperands()) {
      auto arg = dyn_cast<BlockArgument>(operand);
      if (!arg || arg.getOwner() != &caller ||
          llvm::is_contained(numbers, arg.getArgNumber()))
        return launch->emitOpError(
            "expected distinct arguments of the caller as operands");
      numbers.push_back(arg.getArgNumber());
    }
    auto order = llvm::to_vector(llvm::seq<unsigned>(0, numbers.size()));
    llvm::sort(order,
               [&](unsigned a, unsigned b) { return numbers[a] < numbers[b]; });

    Block &entry = kernel->getRegion(0).front();
    auto type = kernel->getAttrOfType<TypeAttr>("function_type");
    auto function = type ? dyn_cast<FunctionType>(type.getValue()) : nullptr;
    if (!function || entry.getNumArguments() != numbers.size() ||
        function.getNumInputs() != numbers.size())
      return kernel->emitOpError(
          "expected as many arguments as the launch has operands");

    // Permute the launch's operands, the kernel's arguments, their types and
    // attributes alike.
    unsigned n = numbers.size();
    SmallVector<Value> operands;
    SmallVector<Type> inputs;
    for (unsigned i : order) {
      operands.push_back(launch->getOperand(i));
      inputs.push_back(function.getInput(i));
      BlockArgument old = entry.getArgument(i);
      old.replaceAllUsesWith(entry.addArgument(old.getType(), old.getLoc()));
    }
    entry.eraseArguments(0, n);
    launch->setOperands(operands);
    kernel->setAttr("function_type",
                    TypeAttr::get(FunctionType::get(&getContext(), inputs,
                                                    function.getResults())));
    if (auto attrs = kernel->getAttrOfType<ArrayAttr>("arg_attrs")) {
      SmallVector<Attribute> permuted;
      for (unsigned i : order)
        permuted.push_back(attrs[i]);
      kernel->setAttr("arg_attrs", ArrayAttr::get(&getContext(), permuted));
    }
    if (!argumentOrderFile.empty()) {
      std::error_code ec;
      llvm::raw_fd_ostream out(argumentOrderFile,ec);
      if (ec) return launch->emitError(ec.message());
      llvm::interleave(order,out,[&](unsigned i) { out << numbers[i]; }," ");
      out << "\n";
    }
    return success();
  }
};

} // namespace
} // namespace mlir::sodap
