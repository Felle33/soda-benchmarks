// A given engine tile replaces the selection. The tile the selection takes gives the same module; another
// tile is admitted under the same rules: one list of the family's arity, multiples of the register block of the
// lanes, storage within the budget.
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680})" -o %t.selected
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[128,64,64]]})" -o %t.same
// RUN: diff %t.selected %t.same
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[64,64,32]]})" | FileCheck %s
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[128,64]]})" 2>&1 | FileCheck %s --check-prefix=ARITY
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[128,64,64],[128,64]]})" 2>&1 | FileCheck %s --check-prefix=LISTS
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[100,64,64]]})" 2>&1 | FileCheck %s --check-prefix=BLOCK
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[128,128,128]]})" 2>&1 | FileCheck %s --check-prefix=STORAGE
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[1,64,64,32]]})" 2>&1 | FileCheck %s --check-prefix=ARITY
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[2147483648,2147483648,2147483648]]})" 2>&1 | FileCheck %s --check-prefix=HUGE
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=6000 tile-sizes=[[8,8,1]]})" | FileCheck %s --check-prefix=SMALL
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=6000})" 2>&1 | FileCheck %s --check-prefix=NONE
// RUN: python3 %S/Inputs/tile_roundtrip.py sodap-select-reusable-hardware %sodap_libs/SODAPlugin%shlibext %s %sodap_libs/SODAPlugin%shlibext gemm | FileCheck %s --check-prefix=ROUNDTRIP
// The property check tells a selector failure from a small budget: with a stand-in mlir-opt that fails for one
// feasible and for one infeasible configuration with an unrelated error, it fails and says which.
// RUN: rm -rf %t.fake && mkdir %t.fake && cp %S/Inputs/failing_mlir_opt.sh %t.fake/mlir-opt
// RUN: not env REAL_MLIR_OPT=$(command -v mlir-opt) FAIL_FOR="lanes=64 plm-bytes=327680}" PATH=%t.fake:%PATH% python3 %S/Inputs/tile_roundtrip.py sodap-select-reusable-hardware %sodap_libs/SODAPlugin%shlibext %s %sodap_libs/SODAPlugin%shlibext gemm 2>&1 | FileCheck %s --check-prefix=INJECTED
// RUN: not env REAL_MLIR_OPT=$(command -v mlir-opt) FAIL_FOR="lanes=256 plm-bytes=24}" PATH=%t.fake:%PATH% python3 %S/Inputs/tile_roundtrip.py sodap-select-reusable-hardware %sodap_libs/SODAPlugin%shlibext %s %sodap_libs/SODAPlugin%shlibext gemm 2>&1 | FileCheck %s --check-prefix=INJECTED-SMALL
// INJECTED: lanes=64 plm-bytes=327680: a tile fits this budget, but the pass failed: unrelated lowering failure
// INJECTED-SMALL: lanes=256 plm-bytes=24: rejected, but not as an insufficient budget: unrelated lowering failure
// A size beyond 2^20 is rejected before any storage is computed; a tile that fits a budget too small for
// every tile of the selection is accepted on its own terms (8x8x1 needs 5504 bytes).
// HUGE: has a size above 1048576
// SMALL: sodap.hardware_tile_sizes = {{\[\[}}8, 8, 1{{\]\]}}
// NONE: storage budget cannot service requested lanes
// ROUNDTRIP: sodap-select-reusable-hardware: 52 selections reproduced by giving the tile, 169 budgets too small
// CHECK: sodap.hardware_tile_sizes = {{\[\[}}64, 64, 32{{\]\]}}
// ARITY: the GEMM engine takes tile sizes {{\[\[}}M, N, K{{\]\]}}
// LISTS: a reusable engine takes one list of tile sizes
// BLOCK: tile 100x64 is not a multiple of the 8x8 register block of 64 lanes
// STORAGE: tile 128x128x128 needs 593920 bytes of local storage, above the budget of 327680
module {
  module @a attributes {sodap.operator = "gemm", sodap.invocations = [array<i64: 3, 5, 7>]} {}
}
