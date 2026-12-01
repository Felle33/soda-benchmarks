// The addition engine adds two tensors of one shape. A constant that would be broadcast is an error that says what
// to do; a constant added directly to a convolution result is folded into the bias when the fold is requested, and
// an operation without a lowering is an error at the operation, not a silent CPU fallback.
// RUN: mkdir -p %t.dir
// RUN: not mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-pipeline{directory=%t.dir})" -o /dev/null 2>&1 | FileCheck %s
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-pipeline{directory=%t.dir fold-conv-affine=true})" -o /dev/null
// RUN: FileCheck %s --check-prefix=FOLD --input-file %t.dir/graph.json
// CHECK: error: addition offload requires equal shapes; normalize broadcasting first
// CHECK: note: the addition engine adds two tensors of the same shape and does not broadcast a constant. A scalar or per-channel constant added directly to a convolution result is folded into its bias with fold-conv-affine=true
// FOLD: conv
// FOLD-NOT: "add"
module {
  func.func @forward(%arg0: tensor<1x2x2x1xf32>) -> tensor<1x2x2x1xf32> {
    %b = "tosa.const"() <{value = dense<5.000000e-01> : tensor<1xf32>}> : () -> tensor<1xf32>
    %w = "tosa.const"() <{value = dense<1.000000e+00> : tensor<1x1x1x1xf32>}> : () -> tensor<1x1x1x1xf32>
    %s = "tosa.const"() <{value = dense<3.000000e+00> : tensor<1x1x1x1xf32>}> : () -> tensor<1x1x1x1xf32>
    %c = tosa.conv2d %arg0, %w, %b {dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>} : (tensor<1x2x2x1xf32>, tensor<1x1x1x1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>
    %m = tosa.add %c, %s : (tensor<1x2x2x1xf32>, tensor<1x1x1x1xf32>) -> tensor<1x2x2x1xf32>
    return %m : tensor<1x2x2x1xf32>
  }
}
