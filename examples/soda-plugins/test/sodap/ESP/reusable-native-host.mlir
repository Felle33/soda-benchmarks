// The native library of a reusable host is compiled from the runtime on every call of scripts/lcs/native_host.sh,
// which make runs whenever the library is requested: a deleted library comes back, a runtime that no longer
// compiles (here a required header is gone) is an error, and no library of an earlier build is left.
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: env CLANG=/usr/bin/clang-19 RISCV_CLANG=/usr/bin/clang-19 bash %S/../../../../../scripts/lcs/graph_host.sh %s %t.dir/out --mode reusable
// RUN: test -s %t.dir/out/native.so && rm %t.dir/out/native.so
// RUN: env -u SODAP_DIR CLANG=/usr/bin/clang-19 bash %S/../../../../../scripts/lcs/native_host.sh %t.dir/out && test -s %t.dir/out/native.so
// RUN: mkdir -p %t.dir/plugins/include/sodap %t.dir/plugins/lib/sodap && cp -r %S/../../../include/sodap/ExecutionEngine %t.dir/plugins/include/sodap/ && cp -r %S/../../../lib/sodap/ExecutionEngine %t.dir/plugins/lib/sodap/
// RUN: env CLANG=/usr/bin/clang-19 SODAP_DIR=%t.dir/plugins bash %S/../../../../../scripts/lcs/native_host.sh %t.dir/out && test -s %t.dir/out/native.so
// RUN: rm %t.dir/plugins/include/sodap/ExecutionEngine/DmaTransport.h
// RUN: not env CLANG=/usr/bin/clang-19 SODAP_DIR=%t.dir/plugins bash %S/../../../../../scripts/lcs/native_host.sh %t.dir/out 2>&1 | FileCheck %s
// RUN: not test -e %t.dir/out/native.so && not test -e %t.dir/out/native.so.tmp
// RUN: not bash %S/../../../../../scripts/lcs/native_host.sh %t.dir/nowhere 2>&1 | FileCheck %s --check-prefix=NOHOST
// CHECK: DmaTransport.h{{.*}} file not found
// CHECK: The native host library of {{.*}} could not be built
// NOHOST: host.ll not found
module {
  func.func @forward(%a: tensor<1x5x3xf32>, %b: tensor<1x3x7xf32>) -> tensor<1x5x7xf32> {
    %m = tosa.matmul %a, %b : (tensor<1x5x3xf32>, tensor<1x3x7xf32>) -> tensor<1x5x7xf32>
    return %m : tensor<1x5x7xf32>
  }
}
