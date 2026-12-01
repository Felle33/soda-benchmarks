// --transform-file reaches the lowering of the engines in reusable mode, as it reaches the single-kernel lowering:
// a copy of the default library gives the default engine, and a library that is not valid MLIR is an error
// (the reusable driver used to drop the option and succeed).
// RUN: rm -rf %t.d %t.c %t.bad && mkdir -p %t.lib && cp %S/../../../../../scripts/lcs/transform.mlir %t.lib/copy.mlir && echo "invalid MLIR" > %t.lib/bad.mlir
// RUN: env CLANG=/usr/bin/clang-19 RISCV_CLANG=/usr/bin/clang-19 bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t.d --mode reusable
// RUN: env CLANG=/usr/bin/clang-19 RISCV_CLANG=/usr/bin/clang-19 bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t.c --mode reusable --transform-file %t.lib/copy.mlir
// RUN: cmp %t.d/engines/gemm_default/05_hw_acc.ll %t.c/engines/gemm_default/05_hw_acc.ll
// RUN: not env CLANG=/usr/bin/clang-19 RISCV_CLANG=/usr/bin/clang-19 bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t.bad --mode reusable --transform-file %t.lib/bad.mlir 2>&1 | FileCheck %s
// RUN: not test -e %t.bad/engines/gemm_default/05_hw_acc.ll
// CHECK: bad.mlir:1:1: error: custom op 'invalid' is unknown
// CHECK: Engine gemm_default failed
module {
  func.func @forward(%a: tensor<1x5x3xf32>, %b: tensor<1x3x7xf32>) -> tensor<1x5x7xf32> {
    %m = tosa.matmul %a, %b : (tensor<1x5x3xf32>, tensor<1x3x7xf32>) -> tensor<1x5x7xf32>
    return %m : tensor<1x5x7xf32>
  }
}
