// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "sodap/Tosa/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "llvm/Support/ErrorHandling.h"
using namespace mlir;
namespace {
struct OutlineOptions : PassPipelineOptions<OutlineOptions> {
  Option<std::string> family{*this,"family",llvm::cl::init("kernel")};
  Option<unsigned> lanes{*this,"lanes",llvm::cl::init(64)};
  Option<uint64_t> plmBytes{*this,"plm-bytes",llvm::cl::init(327680)};
  Option<std::string> tileSizes{*this,"tile-sizes",llvm::cl::init(""),
    llvm::cl::desc("Addition engine tile instead of the selection; the other families take theirs in the backend")};
};
}
void mlir::sodap::registerSODAPTosaPipelines() {
  PassPipelineRegistration<OutlineOptions>("sodap-tosa-esp-outline","ESP kernel/operator hardware extraction",
    [](OpPassManager &pm,const OutlineOptions &o) {
      std::string outline;
      if(o.family=="kernel") outline="sodap-tosa-outline-kernel";
      else if(o.family=="gemm") outline="sodap-tosa-outline-operators{source-semantics=true},sodap-join-multiple-tiles,func.func(canonicalize)";
      else if(o.family=="conv" || o.family=="add") outline=
        std::string(o.family=="conv" ? "sodap-tosa-outline-convolutions" : "sodap-tosa-outline-additions")+
        "{lanes="+std::to_string(o.lanes)+" plm-bytes="+std::to_string(o.plmBytes)+
        (o.family=="add" && !o.tileSizes.empty() ? " tile-sizes="+o.tileSizes.getValue() : "")+"}";
      else llvm::report_fatal_error("unsupported ESP outline family");
      std::string pipeline="func.func(sodap-tosa-raise-transposes,sodap-tosa-fold-constant-transposes),"+outline;
      if(o.family!="kernel") pipeline+=",sodap-tosa-extract-hardware";
      if(failed(parsePassPipeline(pipeline,pm))) llvm::report_fatal_error("cannot construct ESP outlining");
    });
}
