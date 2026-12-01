// A constant added after a convolution. Folding it into the bias changes where FP32 rounds: with bias 2^24 and
// input -2^24 the exact program returns 1, the folded one 0 (2^24 + 1 is not representable). The fold is
// therefore only done on request.
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(func.func(sodap-tosa-fold-conv-affine))" | FileCheck %s --check-prefix=EXACT
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(func.func(sodap-tosa-fold-conv-affine{reassociate=true}))" | FileCheck %s --check-prefix=FOLD
// RUN: rm -rf %t.exact %t.fold && mkdir -p %t.exact %t.fold
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-pipeline{directory=%t.exact})" -o %t.exact/host.mlir
// RUN: soda-opt %t.exact/host.mlir --lower-all-to-llvm=use-bare-ptr-memref-call-conv --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir -o %t.exact/host.ll
// RUN: /usr/bin/clang-19 -shared -fPIC -O2 -ffp-contract=off %t.exact/host.ll %S/../../../lib/sodap/ExecutionEngine/ReusableOperatorRuntime.cpp -I %S/../../../include -o %t.exact/native.so
// RUN: python3 %S/Inputs/run_native_host.py %t.exact -16777216 2>&1 | FileCheck %s --check-prefix=RUN-EXACT
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-pipeline{directory=%t.fold fold-conv-affine=true})" -o %t.fold/host.mlir
// RUN: soda-opt %t.fold/host.mlir --lower-all-to-llvm=use-bare-ptr-memref-call-conv --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir -o %t.fold/host.ll
// RUN: /usr/bin/clang-19 -shared -fPIC -O2 -ffp-contract=off %t.fold/host.ll %S/../../../lib/sodap/ExecutionEngine/ReusableOperatorRuntime.cpp -I %S/../../../include -o %t.fold/native.so
// RUN: python3 %S/Inputs/run_native_host.py %t.fold -16777216 2>&1 | FileCheck %s --check-prefix=RUN-FOLD

// EXACT: tosa.conv2d
// EXACT-NOT: sodap.folded_channel_affine
// EXACT: tosa.add
// FOLD: tosa.conv2d {{.*}}sodap.folded_channel_affine = 1
// FOLD-NOT: tosa.add
// RUN-EXACT: calls conv add
// RUN-EXACT: result 1.0
// RUN-FOLD: calls conv{{$}}
// RUN-FOLD: result 0.0
module {
  func.func @forward(%arg0: tensor<1x1x1x1xf32>) -> tensor<1x1x1x1xf32> {
    %0 = "tosa.const"() <{value = dense<0x4B800000> : tensor<1xf32>}> : () -> tensor<1xf32>
    %1 = "tosa.const"() <{value = dense<1.000000e+00> : tensor<1x1x1x1xf32>}> : () -> tensor<1x1x1x1xf32>
    %2 = tosa.conv2d %arg0, %1, %0 {dilation = array<i64: 1, 1>, pad = array<i64: 0, 0, 0, 0>, stride = array<i64: 1, 1>} : (tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>, tensor<1xf32>) -> tensor<1x1x1x1xf32>
    %3 = tosa.add %2, %1 : (tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>) -> tensor<1x1x1x1xf32>
    return %3 : tensor<1x1x1x1xf32>
  }
}
