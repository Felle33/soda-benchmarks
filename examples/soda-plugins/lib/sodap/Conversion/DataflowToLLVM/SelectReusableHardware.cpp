// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "sodap/Conversion/DataflowToLLVM/Passes.h"
#include "sodap/Conversion/DataflowToLLVM/TileSizes.h"
#include "mlir/IR/Builders.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include <tuple>

namespace mlir::sodap {
#define GEN_PASS_DEF_SELECTREUSABLEHARDWARE
#include "sodap/Conversion/DataflowToLLVM/Passes.h.inc"
}
using namespace mlir;
namespace {
struct SelectReusableHardware
    : sodap::impl::SelectReusableHardwareBase<SelectReusableHardware> {
  using Base::Base;
  void runOnOperation() override {
    if (!lanes || lanes > 256 || !plmBytes) {
      getOperation().emitError("positive storage and 1..256 compute lanes required");
      return signalPassFailure();
    }
    unsigned mr = 1, nr = lanes;
    for (unsigned r = 1; r * r <= lanes; ++r)
      if (lanes % r == 0) { mr = r; nr = lanes / r; }
    // A tile given by the user replaces the selection; it is parsed first, so the selection below is only
    // required to succeed when it is the one used.
    std::vector<std::vector<int64_t>> forced;
    if (!tileSizes.empty()) {
      std::string error = sodap::parseTileSizes(tileSizes, forced);
      if (error.empty() && forced.size() != 1)
        error = "a reusable engine takes one list of tile sizes; got " + tileSizes;
      if (!error.empty()) { getOperation().emitError(error); return signalPassFailure(); }
    }
    // Port of the existing bounded policy. No invocation shapes, model names,
    // measured results or generated code enter selection. The final banking
    // report checks actual storage; this is a conservative proposal estimate.
    // Candidates and given tiles pass the same admission (admitContractionTile).
    int64_t bestM = 0, bestN = 0, bestK = 0, bestBytes = 0;
    for (int64_t m : {8, 16, 32, 64, 128})
      for (int64_t n : {8, 16, 32, 64, 128})
        for (int64_t k : {8, 16, 32, 64, 128}) {
          if (!sodap::admitContractionTile(m, n, k, mr, nr, plmBytes).empty())
            continue;
          int64_t bytes = sodap::contractionTileBytes(m, n, k) - 4096;
          // Exact rational comparison of m*n/(m+n), then K, smaller storage,
          // then lexicographic dimensions, matching the previous policy.
          int64_t lhs = m*n*(bestM+bestN), rhs = bestM*bestN*(m+n);
          if (!bestM || lhs > rhs ||
              (lhs == rhs && std::make_tuple(k,-bytes,m,n) >
                             std::make_tuple(bestK,-bestBytes,bestM,bestN))) {
            bestM=m; bestN=n; bestK=k; bestBytes=bytes;
          }
        }
    if (!bestM && forced.empty()) {
      getOperation().emitError("storage budget cannot service requested lanes");
      return signalPassFailure();
    }
    OpBuilder b(&getContext());
    unsigned count = 0;
    bool invalid = false;
    getOperation().walk([&](ModuleOp tile) {
      auto op = tile->getAttrOfType<StringAttr>("sodap.operator");
      if (!op || (op.getValue() != "gemm" && op.getValue() != "conv")) return;
      if (!forced.empty()) {
        bool conv = op.getValue() == "conv";
        ArrayRef<int64_t> given(forced[0]);
        if (given.size() != (conv ? 4u : 3u) || (conv && given[0] != 1)) {
          tile.emitError(conv ? "the convolution engine takes tile sizes [[1, M, N, K]]; got "
                              : "the GEMM engine takes tile sizes [[M, N, K]]; got ") << tileSizes;
          invalid = true; return;
        }
        int64_t m = given[conv], n = given[conv + 1], k = given[conv + 2];
        if (std::string error = sodap::admitContractionTile(m, n, k, mr, nr, plmBytes); !error.empty()) {
          tile.emitError(error);
          invalid = true; return;
        }
        int64_t bytes = sodap::contractionTileBytes(m, n, k) - 4096;
        bestM = m; bestN = n; bestK = k; bestBytes = bytes;
      }
      SmallVector<Attribute> sizes;
      if(op.getValue()=="conv")sizes.push_back(b.getI64IntegerAttr(1));
      for(int64_t size:{bestM,bestN,bestK})sizes.push_back(b.getI64IntegerAttr(size));
      tile->setAttr("sodap.hardware_tile_sizes", b.getArrayAttr({b.getArrayAttr(sizes)}));
      tile->setAttr("sodap.compute_lanes", b.getI64IntegerAttr(lanes));
      ++count;
    });
    if (invalid) return signalPassFailure();
    if (!count) {
      getOperation().emitError("expected a model-derived GEMM or convolution operator tile");
      return signalPassFailure();
    }
    if (!report.empty()) {
      std::error_code error;
      llvm::raw_fd_ostream out(report, error, llvm::sys::fs::OF_Text);
      if (error) { getOperation().emitError(error.message()); return signalPassFailure(); }
      out << llvm::json::Value(llvm::json::Object{
          {"tile_m",bestM}, {"tile_n",bestN}, {"tile_k",bestK},
          {"logical_bytes",bestBytes}, {"plm_bytes",uint64_t(plmBytes)},
          {"lanes",unsigned(lanes)}, {"register_rows",mr}, {"register_columns",nr},
          {"policy",forced.empty() ? "balanced_operand_reuse_then_reduction_burst" : "tile sizes given by the user"},
          {"implementation","sodap-select-reusable-hardware"},
          {"domain","Runtime shapes and tails independent of these local extents"}})
          << "\n";
    }
  }
};
} // namespace
