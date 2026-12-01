// Giving the single-kernel backend the tile sizes its search selects reproduces its output byte for byte:
// the scheduled dataflow, the hardware LLVM and the architecture file. Other sizes give another accelerator.
// REQUIRES: panda
// RUN: rm -rf %t.search %t.same %t.other && mkdir -p %t.search %t.same %t.other
// RUN: cd %t.search && mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-single-kernel-backend{transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.search})" -o %t.search/acc.mlir
// RUN: FileCheck %s --input-file=%t.search/tile_sizes.txt
// RUN: cd %t.same && mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-single-kernel-backend{tile-sizes=[[10,0,0],[10,0]] transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.same})" -o %t.same/acc.mlir
// RUN: diff %t.search/acc.mlir %t.same/acc.mlir
// RUN: diff %t.search/dataflow.mlir %t.same/dataflow.mlir
// RUN: diff %t.search/tiles/forward_kernel/acc.ll %t.same/tiles/forward_kernel/acc.ll
// RUN: diff %t.search/tiles/forward_kernel/architecture.xml %t.same/tiles/forward_kernel/architecture.xml
// RUN: cd %t.other && mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-single-kernel-backend{tile-sizes=[[4,5,10],[4,5]] transform-file=%S/../../../../../scripts/lcs/transform.mlir report-dir=%t.other})" -o %t.other/acc.mlir
// RUN: not diff %t.search/tiles/forward_kernel/acc.ll %t.other/tiles/forward_kernel/acc.ll
// CHECK: {{\[\[}}10, 0, 0], [10, 0{{\]\]}}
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

