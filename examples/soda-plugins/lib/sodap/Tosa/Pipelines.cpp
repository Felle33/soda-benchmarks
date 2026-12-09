// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "sodap/Tosa/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/ErrorHandling.h"
using namespace mlir;
namespace mlir::sodap {
#define GEN_PASS_DEF_TOSAEXTRACTHARDWARE
#include "sodap/Tosa/Passes.h.inc"
namespace {
struct ExtractHardware : impl::TosaExtractHardwareBase<ExtractHardware> {
  void runOnOperation() override {
    auto module=getOperation();
    auto hardware=[](Operation &op) {return isa<ModuleOp>(op) && op.hasAttr("sodap.tile");};
    if(!llvm::any_of(*module.getBody(),hardware)) {
      module.emitError("no source-outlined hardware modules to extract");
      return signalPassFailure();
    }
    for(auto &op:llvm::make_early_inc_range(*module.getBody()))
      if(!hardware(op))op.erase();
  }
};
} // namespace
} // namespace mlir::sodap
namespace {
struct OutlineOptions : PassPipelineOptions<OutlineOptions> {
  Option<std::string> family{*this,"family",llvm::cl::init("kernel")};
  Option<unsigned> lanes{*this,"lanes",llvm::cl::init(64)};
  Option<uint64_t> plmBytes{*this,"plm-bytes",llvm::cl::init(327680)};
  Option<std::string> tileSizes{*this,"tile-sizes",llvm::cl::init(""),
    llvm::cl::desc("Addition engine tile instead of the selection; the other families take theirs in the backend")};
};
struct GraphOptions : PassPipelineOptions<GraphOptions> {
  Option<std::string> directory{*this,"directory",llvm::cl::init(".")};
  Option<unsigned> dmaWidth{*this,"dma-width",llvm::cl::init(64)};
  Option<unsigned> convLanes{*this,"conv-lanes",llvm::cl::init(64)};
  Option<unsigned> gemmLanes{*this,"gemm-lanes",llvm::cl::init(0)};
  Option<unsigned> addLanes{*this,"add-lanes",llvm::cl::init(4)};
  Option<unsigned> convInstance{*this,"conv-instance",llvm::cl::init(0)};
  Option<unsigned> gemmInstance{*this,"gemm-instance",llvm::cl::init(0)};
  Option<unsigned> addInstance{*this,"add-instance",llvm::cl::init(0)};
  Option<uint64_t> plmBytes{*this,"plm-bytes",llvm::cl::init(327680)};
  Option<bool> foldConvAffine{*this,"fold-conv-affine",llvm::cl::init(false),
    llvm::cl::desc("Fold constant per-channel affine operations (batch normalization) into convolution parameters; reassociates FP32")};
};
}
void mlir::sodap::registerSODAPTosaPipelines() {
  PassPipelineRegistration<OutlineOptions>("sodap-tosa-esp-outline","ESP kernel/operator hardware extraction",
    [](OpPassManager &pm,const OutlineOptions &o) {
      std::string outline;
      if(o.family=="kernel") outline="sodap-tosa-outline-kernel";
      else if(o.family=="gemm") outline="sodap-tosa-outline-operators,sodap-join-multiple-tiles,func.func(canonicalize)";
      else if(o.family=="conv") outline="sodap-tosa-outline-convolutions{lanes="+std::to_string(o.lanes)+"}";
      else if(o.family=="add") outline="sodap-tosa-outline-additions{lanes="+std::to_string(o.lanes)+
        " plm-bytes="+std::to_string(o.plmBytes)+(o.tileSizes.empty() ? "" : " tile-sizes="+o.tileSizes.getValue())+"}";
      else llvm::report_fatal_error("unsupported ESP outline family");
      std::string pipeline="func.func(sodap-tosa-raise-transposes,sodap-tosa-fold-constant-transposes),"+outline;
      if(o.family!="kernel") pipeline+=",sodap-tosa-extract-hardware";
      if(failed(parsePassPipeline(pipeline,pm))) llvm::report_fatal_error("cannot construct ESP outlining");
    });
  PassPipelineRegistration<GraphOptions>("sodap-tosa-graph-pipeline","Unified operator host frontend",
    [](OpPassManager &pm,const GraphOptions &o) {
      std::string fold=std::string("sodap-tosa-fold-conv-affine{reassociate=")+(o.foldConvAffine?"true":"false")+"}";
      std::string pipeline="func.func(sodap-tosa-sink-transposes,tosa-layerwise-constant-fold,"
        "sodap-tosa-sink-transposes,tosa-layerwise-constant-fold,"+fold+","
        "sodap-tosa-sink-transposes,tosa-layerwise-constant-fold,"+fold+"),"
        "canonicalize,sodap-tosa-graph-host{directory="+o.directory.getValue()+
        " dma-width="+std::to_string(o.dmaWidth)+" conv-instance="+std::to_string(o.convInstance)+
        " add-instance="+std::to_string(o.addInstance)+" gemm-instance="+std::to_string(o.gemmInstance)+
        " conv-lanes="+std::to_string(o.convLanes)+" gemm-lanes="+std::to_string(o.gemmLanes)+
        " add-lanes="+std::to_string(o.addLanes)+" plm-bytes="+std::to_string(o.plmBytes)+"}";
      if(failed(parsePassPipeline(pipeline,pm))) llvm::report_fatal_error("cannot construct graph host pipeline");
    });
}
