// In reusable mode --compute-lanes and --gemm-lanes name the same thing, the units of the GEMM engine, whichever
// entry point passes them (make passes --compute-lanes for LCS_COMPUTE_LANES). The spellings meet in the option
// parser, so both give the same engine.
// RUN: rm -rf %t.c %t.g %t.d
// RUN: env CLANG=/usr/bin/clang-19 RISCV_CLANG=/usr/bin/clang-19 bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t.c --mode reusable --compute-lanes 16
// RUN: env CLANG=/usr/bin/clang-19 RISCV_CLANG=/usr/bin/clang-19 bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t.g --mode reusable --gemm-lanes 16
// RUN: env CLANG=/usr/bin/clang-19 RISCV_CLANG=/usr/bin/clang-19 bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t.d --mode reusable
// RUN: FileCheck %s --check-prefix=SIXTEEN < %t.c/engines.tsv
// RUN: FileCheck %s --check-prefix=SIXTEEN < %t.g/engines.tsv
// RUN: FileCheck %s --check-prefix=DEFAULT < %t.d/engines.tsv
// RUN: cmp %t.c/engines/gemm_default/05_hw_acc.ll %t.g/engines/gemm_default/05_hw_acc.ll
// RUN: not cmp -s %t.c/engines/gemm_default/05_hw_acc.ll %t.d/engines/gemm_default/05_hw_acc.ll
// RUN: not bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t.b --mode reusable --compute-lanes 16 --gemm-lanes 32 2>&1 | FileCheck %s --check-prefix=BOTH
// RUN: not bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t.k --mode single-kernel --gemm-lanes 16 2>&1 | FileCheck %s --check-prefix=KERNEL
// SIXTEEN: gemm_default{{[[:space:]]+}}gemm{{[[:space:]]+}}16{{[[:space:]]}}
// DEFAULT: gemm_default{{[[:space:]]+}}gemm{{[[:space:]]+}}64{{[[:space:]]}}
// BOTH: Give --gemm-lanes or --compute-lanes in reusable mode, not both
// KERNEL: --gemm-lanes is only valid in reusable mode
module {
  func.func @forward(%a: tensor<1x5x3xf32>, %b: tensor<1x3x7xf32>) -> tensor<1x5x7xf32> {
    %m = tosa.matmul %a, %b : (tensor<1x5x3xf32>, tensor<1x3x7xf32>) -> tensor<1x5x7xf32>
    return %m : tensor<1x5x7xf32>
  }
}
