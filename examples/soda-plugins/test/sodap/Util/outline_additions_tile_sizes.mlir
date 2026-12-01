// The addition engine's tile is one row of C elements, {{\[\[}}1, C{{\]\]}}. A given tile replaces the selection and
// must be within the 4096-element row and within the storage budget, exactly as the selection is. The row need
// not be a multiple of the lanes: with 3 lanes the compiler itself selects 4096.
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=4 plm-bytes=327680})" -o %t.selected
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=4 plm-bytes=327680 tile-sizes=[[1,4096]]})" -o %t.same
// RUN: diff %t.selected %t.same
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=4 plm-bytes=327680 tile-sizes=[[1,1024]]})" | FileCheck %s
// RUN: not mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=4 plm-bytes=327680 tile-sizes=[[2,64]]})" 2>&1 | FileCheck %s --check-prefix=ARITY
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=4 plm-bytes=327680 tile-sizes=[[1,6]]})" | FileCheck %s --check-prefix=ODD
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=3 plm-bytes=327680})" -o %t.three
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=3 plm-bytes=327680 tile-sizes=[[1,4096]]})" -o %t.three.same
// RUN: diff %t.three %t.three.same
// RUN: not mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=4 plm-bytes=327680 tile-sizes=[[1,0]]})" 2>&1 | FileCheck %s --check-prefix=ZERO
// RUN: python3 %S/Inputs/tile_roundtrip.py sodap-tosa-outline-additions %sodap_libs/SODATosaPlugin%shlibext %s - add | FileCheck %s --check-prefix=ROUNDTRIP
// RUN: not mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=4 plm-bytes=327680 tile-sizes=[[1,8192]]})" 2>&1 | FileCheck %s --check-prefix=ROW
// RUN: not mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-outline-additions{lanes=4 plm-bytes=327680 tile-sizes=[[1,1024]] plm-bytes=4096})" 2>&1 | FileCheck %s --check-prefix=STORAGE
// CHECK: sodap.hardware_tile_sizes = {{\[\[}}1, 1024{{\]\]}}
// ARITY: the addition engine takes tile sizes {{\[\[}}1, C{{\]\]}}
// ODD: sodap.hardware_tile_sizes = {{\[\[}}1, 6{{\]\]}}
// ZERO: addition tile of 0 elements is not positive
// ROUNDTRIP: sodap-tosa-outline-additions: 183 selections reproduced by giving the tile, 38 budgets too small
// ROW: addition tile of 8192 elements exceeds the 4096-element row of the engine
// STORAGE: addition tile of 1024 elements needs 24576 bytes of local storage, above the budget of 4096
func.func @forward(%a: tensor<3x7xf32>, %b: tensor<3x7xf32>) -> tensor<3x7xf32> {
  %0 = tosa.add %a, %b : (tensor<3x7xf32>, tensor<3x7xf32>) -> tensor<3x7xf32>
  return %0 : tensor<3x7xf32>
}
