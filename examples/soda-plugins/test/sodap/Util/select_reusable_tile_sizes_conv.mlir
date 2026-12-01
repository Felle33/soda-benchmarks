// The convolution engine's tile is written as its selection reports it, with the leading 1 of the batch loop.
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680})" -o %t.selected
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[1,128,64,64]]})" -o %t.same
// RUN: diff %t.selected %t.same
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[1,64,64,32]]})" | FileCheck %s
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[64,64,32]]})" 2>&1 | FileCheck %s --check-prefix=ARITY
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[2,64,64,32]]})" 2>&1 | FileCheck %s --check-prefix=ARITY
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=327680 tile-sizes=[[1,2147483648,2147483648,2147483648]]})" 2>&1 | FileCheck %s --check-prefix=HUGE
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=6000 tile-sizes=[[1,8,8,1]]})" | FileCheck %s --check-prefix=SMALL
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-reusable-hardware{lanes=64 plm-bytes=6000})" 2>&1 | FileCheck %s --check-prefix=NONE
// RUN: python3 %S/Inputs/tile_roundtrip.py sodap-select-reusable-hardware %sodap_libs/SODAPlugin%shlibext %s %sodap_libs/SODAPlugin%shlibext conv | FileCheck %s --check-prefix=ROUNDTRIP
// A size beyond 2^20 is rejected before any storage is computed; a tile that fits a budget too small for
// every tile of the selection is accepted on its own terms (8x8x1 needs 5504 bytes).
// HUGE: has a size above 1048576
// SMALL: sodap.hardware_tile_sizes = {{\[\[}}1, 8, 8, 1{{\]\]}}
// NONE: storage budget cannot service requested lanes
// ROUNDTRIP: sodap-select-reusable-hardware: 52 selections reproduced by giving the tile, 169 budgets too small
// CHECK: sodap.hardware_tile_sizes = {{\[\[}}1, 64, 64, 32{{\]\]}}
// ARITY: the convolution engine takes tile sizes {{\[\[}}1, M, N, K{{\]\]}}
module {
  module @a attributes {sodap.operator = "conv"} {}
}
