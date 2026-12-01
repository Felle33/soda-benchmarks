// Batch normalization that was not folded has no host lowering; the diagnostic names the option that folds it.
// RUN: mkdir -p %t.dir
// RUN: not mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-pipeline{directory=%t.dir})" -o /dev/null 2>&1 | FileCheck %s
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-pipeline{directory=%t.dir fold-conv-affine=true})" | FileCheck %s --check-prefix=FOLD
// CHECK: error: operation has no ESP graph lowering
// CHECK: note: a constant per-channel multiply or subtract after a convolution (batch normalization) is folded into the convolution only with fold-conv-affine=true
// FOLD-NOT: tosa.mul
module {
  func.func @forward(%arg0: tensor<1x2x2x1xf32>) -> tensor<1x2x2x1xf32> {
    %b = "tosa.const"() <{value = dense<5.000000e-01> : tensor<1xf32>}> : () -> tensor<1xf32>
    %w = "tosa.const"() <{value = dense<1.000000e+00> : tensor<1x1x1x1xf32>}> : () -> tensor<1x1x1x1xf32>
    %s = "tosa.const"() <{value = dense<3.000000e+00> : tensor<1x1x1x1xf32>}> : () -> tensor<1x1x1x1xf32>
    %c = tosa.conv2d %arg0, %w, %b {dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>} : (tensor<1x2x2x1xf32>, tensor<1x1x1x1xf32>, tensor<1xf32>) -> tensor<1x2x2x1xf32>
    %m = tosa.mul %c, %s {shift = 0 : i8} : (tensor<1x2x2x1xf32>, tensor<1x1x1x1xf32>) -> tensor<1x2x2x1xf32>
    return %m : tensor<1x2x2x1xf32>
  }
}
