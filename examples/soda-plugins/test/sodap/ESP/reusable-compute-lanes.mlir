// sodap-tosa-graph-host gives the GEMM engine the units of gemm-lanes, and 64 without a convolution in the
// program. The engine list of graph.json is what the backend of each engine is run with.
// RUN: rm -rf %t.g %t.d && mkdir -p %t.g %t.d
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-host{directory=%t.g gemm-lanes=16})" -o /dev/null
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-host{directory=%t.d})" -o /dev/null
// RUN: FileCheck %s --check-prefix=SIXTEEN < %t.g/graph.json
// RUN: FileCheck %s --check-prefix=DEFAULT < %t.d/graph.json
// SIXTEEN: "lanes": 16,
// SIXTEEN-NEXT: "name": "gemm_default",
// SIXTEEN-NEXT: "operator": "gemm"
// DEFAULT: "lanes": 64,
// DEFAULT-NEXT: "name": "gemm_default",
// DEFAULT-NEXT: "operator": "gemm"
module {
  func.func @forward(%a: tensor<1x5x3xf32>, %b: tensor<1x3x7xf32>) -> tensor<1x5x7xf32> {
    %m = tosa.matmul %a, %b : (tensor<1x5x3xf32>, tensor<1x3x7xf32>) -> tensor<1x5x7xf32>
    return %m : tensor<1x5x7xf32>
  }
}
