// scripts/ll_to_verilog_esp_version.sh passes the arithmetic budget of a design to Bambu from the constraint file
// the compiler wrote. A budgeted design must not reach HLS without it: an empty file is an error, and a flow
// without a budget says so with the marker line "# unbudgeted". Bambu is a stand-in here; the test is about the
// command line the script builds and what it refuses.
// RUN: rm -rf %t.dir && mkdir -p %t.dir/budgeted %t.dir/emptied %t.dir/marked-budgeted %t.dir/unbudgeted %t.dir/empty %t.dir/garbage %t.dir/both
// RUN: for d in budgeted emptied marked-budgeted unbudgeted empty garbage both; do echo "; llvm" > %t.dir/$d/05_hw_acc.ll && echo "<x/>" > %t.dir/$d/architecture.xml; done
// RUN: for d in budgeted emptied marked-budgeted; do echo '{"enabled":true,"selection":"compiler_compute_budget","fp_units_per_task":64,"bank_local":true}' > %t.dir/$d/compute_config.json; done

// The budget reaches Bambu.
// RUN: echo "-C=__float_mule8m23b_127nih=64,__float_adde8m23b_127nih=64" > %t.dir/budgeted/bambu_fp_constraints.txt
// RUN: env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/budgeted/05_hw_acc.ll forward_kernel
// RUN: FileCheck %s --check-prefix=BUDGETED --input-file %t.dir/budgeted/bambu_syn/command.txt
// BUDGETED: --no-clean -v3 -C=__float_mule8m23b_127nih=64{{.?}},__float_adde8m23b_127nih=64

// The same design with its constraint file emptied is refused, and Bambu is not run.
// RUN: touch %t.dir/emptied/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/emptied/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=EMPTIED
// RUN: not test -e %t.dir/emptied/bambu_syn/forward_kernel.v
// EMPTIED: has no constraint arguments, but compute_config.json declares a budget of 64 units per task
// EMPTIED: A budgeted design must not reach HLS without them

// The marker of an unbudgeted flow does not excuse a design that declares a budget.
// RUN: echo "# unbudgeted" > %t.dir/marked-budgeted/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/marked-budgeted/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=MARKED
// MARKED: says '# unbudgeted', but compute_config.json declares a budget of 64 units per task

// A flow without a budget: the marker, no compute configuration, no -C argument.
// RUN: echo "# unbudgeted" > %t.dir/unbudgeted/bambu_fp_constraints.txt
// RUN: env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/unbudgeted/05_hw_acc.ll forward_kernel
// RUN: test -s %t.dir/unbudgeted/bambu_syn/forward_kernel.v && not grep -q -e '-C=' %t.dir/unbudgeted/bambu_syn/command.txt

// An empty file means nothing, whatever the design; other content is refused too.
// RUN: touch %t.dir/empty/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/empty/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=EMPTY
// EMPTY: has no constraint arguments.
// RUN: echo "--device=other" > %t.dir/garbage/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/garbage/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=GARBAGE
// GARBAGE: Unexpected line in
// RUN: echo "# unbudgeted" > %t.dir/both/bambu_fp_constraints.txt && echo "-C=x=1" >> %t.dir/both/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/both/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=BOTH
// BOTH: has both '# unbudgeted' and constraint arguments

// The budget is read from compute_config.json as JSON. The same 64-unit configuration reformatted (python -m
// json.tool) beside the marker is still a budgeted design and is refused; a configuration that cannot be read is
// an error, not "no budget".
// RUN: mkdir -p %t.dir/reformatted %t.dir/unreadable %t.dir/crlf %t.dir/blank %t.dir/reformatted-ok
// RUN: for d in reformatted unreadable crlf blank reformatted-ok; do echo "; llvm" > %t.dir/$d/05_hw_acc.ll && echo "<x/>" > %t.dir/$d/architecture.xml; done
// RUN: python3 -m json.tool %t.dir/budgeted/compute_config.json %t.dir/reformatted/compute_config.json && not cmp -s %t.dir/budgeted/compute_config.json %t.dir/reformatted/compute_config.json
// RUN: echo "# unbudgeted" > %t.dir/reformatted/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/reformatted/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=MARKED
// RUN: not test -e %t.dir/reformatted/bambu_syn/forward_kernel.v
// RUN: cp %t.dir/reformatted/compute_config.json %t.dir/reformatted-ok/ && cp %t.dir/budgeted/bambu_fp_constraints.txt %t.dir/reformatted-ok/
// RUN: env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/reformatted-ok/05_hw_acc.ll forward_kernel
// RUN: FileCheck %s --check-prefix=BUDGETED --input-file %t.dir/reformatted-ok/bambu_syn/command.txt
// RUN: echo '{"enabled":true,"fp_units_per_task":"many"' > %t.dir/unreadable/compute_config.json && echo "# unbudgeted" > %t.dir/unreadable/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/unreadable/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=UNREADABLE
// UNREADABLE: is not a compute configuration with an integer fp_units_per_task
// UNREADABLE: Cannot tell whether the design has an arithmetic budget

// An argument reaches Bambu exactly as written, so a constraint file with CRLF line ends, whose last limit would
// end in a carriage return, is refused, and so is an argument with a blank.
// RUN: cp %t.dir/budgeted/compute_config.json %t.dir/crlf/ && sed 's/$/\r/' %t.dir/budgeted/bambu_fp_constraints.txt > %t.dir/crlf/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/crlf/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=CRLF
// RUN: not test -e %t.dir/crlf/bambu_syn/command.txt
// CRLF: contains a blank, a carriage return or another non-printing character
// RUN: echo "-C=a=1 --device=other" > %t.dir/blank/bambu_fp_constraints.txt
// RUN: not env BAMBU_BIN=%S/Inputs/fake_bambu.sh bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/blank/05_hw_acc.ll forward_kernel 2>&1 | FileCheck %s --check-prefix=CRLF
// The device and the clock period are options of the script; its environment does not set them.
// RUN: mkdir -p %t.dir/options && cp %t.dir/unbudgeted/05_hw_acc.ll %t.dir/unbudgeted/architecture.xml %t.dir/unbudgeted/bambu_fp_constraints.txt %t.dir/options/
// RUN: env BAMBU_BIN=%S/Inputs/fake_bambu.sh BAMBU_DEVICE=ignored BAMBU_CLOCK_PERIOD=3 bash %S/../../../../../scripts/ll_to_verilog_esp_version.sh %t.dir/options/05_hw_acc.ll forward_kernel --device xc7vx485t-2ffg1761 --clock-period 20
// RUN: FileCheck %s --check-prefix=OPTIONS --input-file %t.dir/options/bambu_syn/command.txt
// OPTIONS: --clock-period=20 {{.*}}--device=xc7vx485t-2ffg1761
// OPTIONS-NOT: ignored
module {}
