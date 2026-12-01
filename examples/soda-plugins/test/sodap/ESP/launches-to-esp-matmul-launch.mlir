// A launch is a GEMM: (A, B, C, M, K, N, alpha, beta) outs(D). The earlier matmul launch, (A, B, M, K, N)
// outs(D), which sodap-tosa-outline-operators no longer produces, is rejected with the expected form.
// RUN: not mlir-opt %s --load-dialect-plugin=%sodap_libs/SODAPlugin%shlibext --load-pass-plugin=%sodap_libs/SODAPlugin%shlibext --pass-pipeline="builtin.module(sodap-launches-to-esp)" -o /dev/null 2>&1 | FileCheck %s
// CHECK: error: 'dataflow.launch' op expected a gemm launch: (A, B, C, M, K, N, alpha, beta) outs(D)
module {
  module @forward_kernel attributes {sodap.operator = "matmul", sodap.tile = 0 : i64} {
    func.func private @forward_kernel(memref<?x?xf32>, memref<?x?xf32>, index, index, index, memref<?x?xf32>)
  }
  func.func @forward(%a: memref<4x4xf32>, %b: memref<4x4xf32>, %c: memref<4x4xf32>, %d: memref<4x4xf32>) {
    %c4 = arith.constant 4 : index
    %t = memref.alloc() : memref<4x4xf32>
    dataflow.launch @forward_kernel::@forward_kernel(%a, %b, %c4, %c4, %c4) outs(%t : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, index, index, index) -> ()
    %r = memref.alloc() : memref<4x4xf32>
    dataflow.launch @forward_kernel::@forward_kernel(%t, %c, %c4, %c4, %c4) outs(%r : memref<4x4xf32>) : (memref<4x4xf32>, memref<4x4xf32>, index, index, index) -> ()
    memref.copy %r, %d : memref<4x4xf32> to memref<4x4xf32>
    return
  }
}
