// alpha*(A.B) + beta*(C.D): the multiply by beta is the second product's scaling and the first GEMM's beta*C. Only one of them may use it; 0.5*8 - 2*9 = -14.
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: mlir-opt %s --load-pass-plugin=%sodap_libs/SODATosaPlugin%shlibext --pass-pipeline="builtin.module(sodap-tosa-graph-pipeline{directory=%t.dir})" -o %t.dir/host.mlir
// RUN: soda-opt %t.dir/host.mlir --lower-all-to-llvm=use-bare-ptr-memref-call-conv --convert-func-to-llvm --reconcile-unrealized-casts | mlir-translate --mlir-to-llvmir -o %t.dir/host.ll
// RUN: /usr/bin/clang-19 -shared -fPIC -O2 -ffp-contract=off %t.dir/host.ll %S/../../../lib/sodap/ExecutionEngine/ReusableOperatorRuntime.cpp -I %S/../../../include -o %t.dir/native.so
// RUN: python3 %S/Inputs/run_native_host.py %t.dir 1 2 3 0.5 0.5 -2 2>&1 | FileCheck %s
// CHECK: calls gemm gemm{{$}}
// CHECK: result -14.0 -14.0 -14.0 -14.0 -14.0 -14.0 -14.0 -14.0 -14.0 -14.0 -14.0 -14.0 -14.0 -14.0 -14.0{{$}}
module attributes {torch.debug_module_name = "Model"} {
  func.func @forward(%arg0: tensor<3x4xf32>, %arg1: tensor<4x5xf32>, %arg2: tensor<3x6xf32>, %arg3: tensor<6x5xf32>, %arg4: tensor<f32>, %arg5: tensor<f32>) -> tensor<3x5xf32> {
    %0 = tosa.reshape %arg0 {new_shape = array<i64: 1, 3, 4>} : (tensor<3x4xf32>) -> tensor<1x3x4xf32>
    %1 = tosa.reshape %arg1 {new_shape = array<i64: 1, 4, 5>} : (tensor<4x5xf32>) -> tensor<1x4x5xf32>
    %2 = tosa.matmul %0, %1 : (tensor<1x3x4xf32>, tensor<1x4x5xf32>) -> tensor<1x3x5xf32>
    %3 = tosa.reshape %2 {new_shape = array<i64: 3, 5>} : (tensor<1x3x5xf32>) -> tensor<3x5xf32>
    %4 = tosa.reshape %arg4 {new_shape = array<i64: 1, 1>} : (tensor<f32>) -> tensor<1x1xf32>
    %5 = tosa.mul %4, %3 {shift = 0 : i8} : (tensor<1x1xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
    %6 = tosa.reshape %arg2 {new_shape = array<i64: 1, 3, 6>} : (tensor<3x6xf32>) -> tensor<1x3x6xf32>
    %7 = tosa.reshape %arg3 {new_shape = array<i64: 1, 6, 5>} : (tensor<6x5xf32>) -> tensor<1x6x5xf32>
    %8 = tosa.matmul %6, %7 : (tensor<1x3x6xf32>, tensor<1x6x5xf32>) -> tensor<1x3x5xf32>
    %9 = tosa.reshape %8 {new_shape = array<i64: 3, 5>} : (tensor<1x3x5xf32>) -> tensor<3x5xf32>
    %10 = tosa.reshape %arg5 {new_shape = array<i64: 1, 1>} : (tensor<f32>) -> tensor<1x1xf32>
    %11 = tosa.mul %10, %9 {shift = 0 : i8} : (tensor<1x1xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
    %12 = tosa.add %5, %11 : (tensor<3x5xf32>, tensor<3x5xf32>) -> tensor<3x5xf32>
    return %12 : tensor<3x5xf32>
  }
}
