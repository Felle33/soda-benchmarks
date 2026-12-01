// (A.B) + (C.D): both products match the addition as their GEMM. One keeps it and the other stays a product whose result is its C; A.B = 8 and C.D = 9 for the constant inputs below.
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-pipeline{directory=%t.dir})" -o %t.dir/host.mlir
// RUN: soda-opt %t.dir/host.mlir --lower-all-to-llvm=use-bare-ptr-memref-call-conv --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir -o %t.dir/host.ll
// RUN: /usr/bin/clang-19 -shared -fPIC -O2 -ffp-contract=off %t.dir/host.ll %S/../../../lib/sodap/ExecutionEngine/ReusableOperatorRuntime.cpp -I %S/../../../include -o %t.dir/native.so
// RUN: python3 %S/Inputs/run_native_host.py %t.dir 1 2 3 0.5 2>&1 | FileCheck %s
// CHECK: calls gemm gemm{{$}}
// CHECK: result 17.0 17.0 17.0 17.0 17.0 17.0 17.0 17.0 17.0 17.0 17.0 17.0 17.0 17.0 17.0{{$}}
module attributes {torch.debug_module_name = "Model"} {
  func.func @forward(%arg0: tensor<3x4xf32>, %arg1: tensor<4x5xf32>, %arg2: tensor<3x6xf32>, %arg3: tensor<6x5xf32>) -> tensor<3x5xf32> {
    %0 = tosa.reshape %arg0 {new_shape = array<i64: 1, 3, 4>} : (tensor<3x4xf32>) -> tensor<1x3x4xf32>
    %1 = tosa.reshape %arg1 {new_shape = array<i64: 1, 4, 5>} : (tensor<4x5xf32>) -> tensor<1x4x5xf32>
    %2 = tosa.matmul %0, %1 : (tensor<1x3x4xf32>, tensor<1x4x5xf32>) -> tensor<1x3x5xf32>
    %3 = tosa.reshape %2 {new_shape = array<i64: 3, 5>} : (tensor<1x3x5xf32>) -> tensor<3x5xf32>
    %4 = tosa.reshape %arg2 {new_shape = array<i64: 1, 3, 6>} : (tensor<3x6xf32>) -> tensor<1x3x6xf32>
    %5 = tosa.reshape %arg3 {new_shape = array<i64: 1, 6, 5>} : (tensor<6x5xf32>) -> tensor<1x6x5xf32>
    %6 = tosa.matmul %4, %5 : (tensor<1x3x6xf32>, tensor<1x6x5xf32>) -> tensor<1x3x5xf32>
    %7 = tosa.reshape %6 {new_shape = array<i64: 3, 5>} : (tensor<1x3x5xf32>) -> tensor<3x5xf32>
    %8 = tosa.add %3, %7 : (tensor<3x5xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
    return %8 : tensor<3x5xf32>
  }
}
