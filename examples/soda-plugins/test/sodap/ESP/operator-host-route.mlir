// RUN: bash %S/../../../../../scripts/lcs/check_host_mode.sh single-kernel
// RUN: not bash %S/../../../../../scripts/lcs/check_host_mode.sh reusable 2>&1 | FileCheck %s
// CHECK: Reusable mode must use sodap-tosa-graph-host; refusing sodap-launches-to-esp
module {}
