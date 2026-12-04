// scripts/ll_to_verilog_esp_version.sh passes the arithmetic budget of a design to Bambu from the constraint file
// the compiler wrote. A design must not reach HLS without it. Bambu is a stand-in here; the test is about the
// command line the script builds and what it refuses.
// RUN: rm -rf %t.dir && mkdir -p %t.dir/budgeted %t.dir/empty %t.dir/garbage %t.dir/crlf %t.dir/blank %t.dir/options
// RUN: for d in budgeted empty garbage crlf blank options; do echo "; llvm" > %t.dir/$d/05_hw_acc.ll && echo "<x/>" > %t.dir/$d/architecture.xml; done

// The budget reaches Bambu.
// RUN: echo "-C=__float_mule8m23b_127nih=64,__float_adde8m23b_127nih=64" > %t.dir/budgeted/bambu_fp_constraints.txt
// RUN: env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/budgeted/05_hw_acc.ll forward_kernel
// RUN: FileCheck %s --check-prefix=BUDGETED --input-file %t.dir/budgeted/bambu_syn/command.txt
// BUDGETED: --no-clean -v3 -C=__float_mule8m23b_127nih=64{{.?}},__float_adde8m23b_127nih=64

// An empty constraint file is refused, and Bambu is not run; other content is refused too.
// RUN: touch %t.dir/empty/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/empty/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: not test -e %t.dir/empty/bambu_syn/forward_kernel.v
// EMPTY: has no constraint arguments; regenerate the design
// RUN: echo "--device=other" > %t.dir/garbage/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/garbage/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=GARBAGE
// GARBAGE: Unexpected line in

// An argument reaches Bambu exactly as written, so a constraint file with CRLF line ends, whose last limit would
// end in a carriage return, is refused, and so is an argument with a blank.
// RUN: sed 's/$/\r/' %t.dir/budgeted/bambu_fp_constraints.txt > %t.dir/crlf/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/crlf/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=CRLF
// RUN: not test -e %t.dir/crlf/bambu_syn/command.txt
// CRLF: contains a blank, a carriage return or another non-printing character
// RUN: echo "-C=a=1 --device=other" > %t.dir/blank/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/blank/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=CRLF

// The device and the clock period are options of the script; its environment does not set them.
// RUN: cp %t.dir/budgeted/bambu_fp_constraints.txt %t.dir/options/
// RUN: env BAMBU_BIN=%S/Inputs/fake_bambu.sh BAMBU_DEVICE=ignored BAMBU_CLOCK_PERIOD=3 bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/options/05_hw_acc.ll forward_kernel --device xc7vx485t-2ffg1761 --clock-period 20
// RUN: FileCheck %s --check-prefix=OPTIONS --input-file %t.dir/options/bambu_syn/command.txt
// OPTIONS: --clock-period=20 {{.*}}--device=xc7vx485t-2ffg1761
// OPTIONS-NOT: ignored
module {}
