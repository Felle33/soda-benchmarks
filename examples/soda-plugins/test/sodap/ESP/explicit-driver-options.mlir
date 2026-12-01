// RUN: not env LCS_COMPUTE_LANES=32 bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t --mode single-kernel 2>&1 | FileCheck %s --check-prefix=ENV
// RUN: not bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t --mode single-kernel --hardware-family conv 2>&1 | FileCheck %s --check-prefix=MODE
// RUN: not bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t --mode kernel --hardware-family conv 2>&1 | FileCheck %s --check-prefix=MODE
// RUN: not bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t --mode single-kernel --fold-conv-affine true 2>&1 | FileCheck %s --check-prefix=FOLD
// Profiling exists in the single-kernel host only; the shared option parser says so for every entry point.
// RUN: not bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t --mode reusable --profile true 2>&1 | FileCheck %s --check-prefix=PROFILE
// RUN: not bash %S/../../../../../scripts/tosa_to_lcs.sh %s %t --mode reusable --hardware-family gemm --profile true 2>&1 | FileCheck %s --check-prefix=PROFILE
// RUN: not bash %S/../../../../../scripts/lcs/graph_host.sh %s %t --mode reusable --profile true 2>&1 | FileCheck %s --check-prefix=PROFILE
// PROFILE: --profile is only valid in --mode single-kernel
// ENV: LCS_COMPUTE_LANES is no longer a compiler option
// FOLD: --fold-conv-affine is only valid in reusable mode
// MODE: A hardware family is only valid for reusable engine extraction
module {}
