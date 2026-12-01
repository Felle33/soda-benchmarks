// RUN: mkdir -p %t.o %t.reject
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-kernel-tiles{transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.o})" -o %t.o/tasks.mlir
// RUN: python3 %S/Inputs/check_kernel_selection.py %t.o/tile_search.json
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-kernel-tiles{plm-bytes=1 transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.reject})" 2>&1 | FileCheck %s --check-prefix=REJECT
// REJECT: all single-kernel tile candidates rejected

// Given tile sizes replace the search. The sizes the search selects give the same tiled tasks.
// RUN: mkdir -p %t.same %t.other %t.bad
// RUN: FileCheck %s --check-prefix=SELECTED --input-file=%t.o/tile_sizes.txt
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-kernel-tiles{tile-sizes=[[10,0,0],[10,0]] transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.same})" -o %t.same/tasks.mlir
// RUN: diff %t.o/tasks.mlir %t.same/tasks.mlir
// RUN: diff %t.o/tile_sizes.txt %t.same/tile_sizes.txt
// RUN: mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-kernel-tiles{tile-sizes=[[4,5,10],[4,5]] transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.other})" -o %t.other/tasks.mlir
// RUN: FileCheck %s --check-prefix=OTHER --input-file=%t.other/tile_sizes.txt
// RUN: not diff %t.o/tasks.mlir %t.other/tasks.mlir
// SELECTED: {{\[\[}}10, 0, 0], [10, 0{{\]\]}}
// OTHER: {{\[\[}}4, 5, 10], [4, 5{{\]\]}}

// Sizes that cannot be used are an error; the search is not run in their place.
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-kernel-tiles{tile-sizes=[10,0,0] transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.bad})" 2>&1 | FileCheck %s --check-prefix=FORM
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-kernel-tiles{tile-sizes=[[10,0,0]] transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.bad})" 2>&1 | FileCheck %s --check-prefix=LISTS
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-kernel-tiles{tile-sizes=[[10,0],[10,0]] transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.bad})" 2>&1 | FileCheck %s --check-prefix=LOOPS
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-kernel-tiles{tile-sizes=[[7,0,0],[7,0]] transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.bad})" 2>&1 | FileCheck %s --check-prefix=DIVISOR
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-select-kernel-tiles{tile-sizes=[[20,25,30],[20,25]] plm-bytes=2048 transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.bad})" 2>&1 | FileCheck %s --check-prefix=STORAGE
// RUN: not ls %t.bad/tile_sizes.txt
// FORM: tile sizes are not a list of lists of integers
// LISTS: tile sizes {{.*}} rejected, and the search is not run
// LISTS: expected 2 lists in tile_sizes, one per yielded op, got 1
// LOOPS: expected a list of 3 sizes, one per loop of the op
// DIVISOR: expected size #0 to be 0 or a divisor of 20
// STORAGE: scheduled local storage {{[0-9]+}} exceeds budget 2048
module attributes {torch.debug_module_name = "Gemm"} {
  module @forward_kernel attributes {sodap.tile = 0 : i64, sodap.tile_dir = "tiles/forward_kernel"} {
    func.func @forward_kernel(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<20x25xf32>, %arg3: tensor<20x30xf32>, %arg4: tensor<30x25xf32>) -> tensor<20x25xf32> {
      %0 = tosa.reshape %arg3 {new_shape = array<i64: 1, 20, 30>} : (tensor<20x30xf32>) -> tensor<1x20x30xf32>
      %1 = tosa.reshape %arg4 {new_shape = array<i64: 1, 30, 25>} : (tensor<30x25xf32>) -> tensor<1x30x25xf32>
      %2 = tosa.matmul %0, %1 : (tensor<1x20x30xf32>, tensor<1x30x25xf32>) -> tensor<1x20x25xf32>
      %3 = tosa.reshape %2 {new_shape = array<i64: 20, 25>} : (tensor<1x20x25xf32>) -> tensor<20x25xf32>
      %4 = tosa.reshape %arg0 {new_shape = array<i64: 1, 1>} : (tensor<f32>) -> tensor<1x1xf32>
      %5 = tosa.mul %4, %3 {shift = 0 : i8} : (tensor<1x1xf32>, tensor<20x25xf32>) -> tensor<20x25xf32>
      %6 = tosa.reshape %arg1 {new_shape = array<i64: 1, 1>} : (tensor<f32>) -> tensor<1x1xf32>
      %7 = tosa.mul %6, %arg2 {shift = 0 : i8} : (tensor<1x1xf32>, tensor<20x25xf32>) -> tensor<20x25xf32>
      %8 = tosa.add %7, %5 : (tensor<20x25xf32>, tensor<20x25xf32>) -> tensor<20x25xf32>
      return %8 : tensor<20x25xf32>
    }
  }
  func.func @forward(%arg0: tensor<f32>, %arg1: tensor<f32>, %arg2: tensor<20x25xf32>, %arg3: tensor<20x30xf32>, %arg4: tensor<30x25xf32>) -> tensor<20x25xf32> {
    %0 = dataflow.launch @forward_kernel::@forward_kernel(%arg0, %arg1, %arg2, %arg3, %arg4) : (tensor<f32>, tensor<f32>, tensor<20x25xf32>, tensor<20x30xf32>, tensor<30x25xf32>) -> tensor<20x25xf32>
    return %0 : tensor<20x25xf32>
  }
}

