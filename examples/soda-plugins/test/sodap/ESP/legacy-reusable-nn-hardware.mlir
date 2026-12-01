// The earlier reusable neural-network generators (scripts/reusable_nn) feed the same HLS script as the budgeted
// flows. That script requires a constraint file and refuses an empty one; these generators have no arithmetic
// budget and say so with the marker line, with which the script runs Bambu without constraint arguments.
// RUN: rm -rf %t.dir
// RUN: env NN_SYNTHESIZE=0 MLIR_PLUGIN_PATH=%sodap_libs/SODAPlugin%shlibext bash %S/../../../../../scripts/reusable_nn/generate_hardware.sh %t.dir
// RUN: test -s %t.dir/conv/accelerator.ll -a -s %t.dir/add/accelerator.ll -a -s %t.dir/gemm/accelerator.ll
// RUN: test -s %t.dir/conv/architecture.xml -a -s %t.dir/add/architecture.xml -a -s %t.dir/gemm/architecture.xml
// RUN: test -f %t.dir/conv/bambu_fp_constraints.txt -a -f %t.dir/add/bambu_fp_constraints.txt -a -f %t.dir/gemm/bambu_fp_constraints.txt
// RUN: for k in conv add gemm; do echo '# unbudgeted' | cmp - %t.dir/$k/bambu_fp_constraints.txt; done
// RUN: cd %t.dir/gemm && env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh accelerator.ll gemm_kernel
// RUN: test -s %t.dir/gemm/bambu_syn/gemm_kernel.v && not grep -q -e '-C=' %t.dir/gemm/bambu_syn/command.txt
// A design without the file is still refused.
// RUN: mkdir -p %t.dir/none && cp %t.dir/gemm/accelerator.ll %t.dir/gemm/architecture.xml %t.dir/none/
// RUN: cd %t.dir/none && not bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh accelerator.ll gemm_kernel 2>&1 | FileCheck %s
// CHECK: Missing compiler-emitted bambu_fp_constraints.txt
module {}
