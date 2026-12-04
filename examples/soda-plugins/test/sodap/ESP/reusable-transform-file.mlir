// sodap-reusable-operator-pipeline lowers an engine with the transform library it is given, and a library that is
// not valid MLIR is an error that names it. The first run is the control: the same engine with a valid library.
// RUN: rm -rf %t.lib %t.ok %t.bad && mkdir -p %t.lib %t.ok %t.bad
// RUN: cp %S/../../../../../scripts/lcs/transform.mlir %t.lib/copy.mlir && echo "invalid MLIR" > %t.lib/bad.mlir
// RUN: cd %t.ok && mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-esp-outline{family=gemm lanes=64 plm-bytes=327680})" | mlir-opt --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-reusable-operator-pipeline{family=gemm transform-file=%t.lib/copy.mlir directory=%t.ok})" -o %t.ok/acc.mlir
// RUN: test -s %t.ok/acc.mlir
// RUN: cd %t.bad && mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-esp-outline{family=gemm lanes=64 plm-bytes=327680})" | not mlir-opt --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-reusable-operator-pipeline{family=gemm transform-file=%t.lib/bad.mlir directory=%t.bad})" -o %t.bad/acc.mlir 2>&1 | FileCheck %s
// RUN: not test -e %t.bad/acc.mlir
// CHECK: bad.mlir:1:1: error: custom op 'invalid' is unknown
module {
  func.func @forward(%a: tensor<1x5x3xf32>, %b: tensor<1x3x7xf32>) -> tensor<1x5x7xf32> {
    %m = tosa.matmul %a, %b : (tensor<1x5x3xf32>, tensor<1x3x7xf32>) -> tensor<1x5x7xf32>
    return %m : tensor<1x5x7xf32>
  }
}
