// The application staged for the ESP bare-metal build holds the runtime sources and every runtime header they
// include. A header added to the runtime but not staged used to be found only when linking inside ESP.
// RUN: rm -rf %t.dir && mkdir -p %t.dir/k %t.dir/g && touch %t.dir/testdata.h
// RUN: env CC=/usr/bin/clang-19 TESTDATA_DIR=%t.dir SODAP_DIR=%S/../../.. bash %S/../../../../../scripts/ll_to_riscv.sh %S/Inputs/staged_kernel.ll %t.dir/k/out/kernel.o 2>&1
// RUN: python3 %S/Inputs/check_staged_app.py %t.dir/k/out/esp-app EspRuntime.cpp ESPRuntime.h DmaTransport.h esp_prof.c esp_prof.h kernel.o Makefile | FileCheck %s
// RUN: env CC=/usr/bin/clang-19 TESTDATA_DIR=%t.dir SODAP_DIR=%S/../../.. bash %S/../../../../../scripts/ll_to_riscv.sh %S/Inputs/staged_gemm_kernel.ll %t.dir/g/out/kernel.o 2>&1
// RUN: python3 %S/Inputs/check_staged_app.py %t.dir/g/out/esp-app ReusableGemmRuntime.cpp ReusableGemmABI.h ReusableGemmProfile.h DmaTransport.h | FileCheck %s
// RUN: grep -q 'EspRuntime.o: EspRuntime.cpp $(wildcard \*.h)' %t.dir/k/out/esp-app/Makefile
// RUN: not env CC=/usr/bin/clang-19 SODAP_DIR=%t.dir/nowhere bash %S/../../../../../scripts/ll_to_riscv.sh %S/Inputs/staged_kernel.ll %t.dir/k/out2/kernel.o 2>&1 | FileCheck %s --check-prefix=NORUNTIME
// Other legal spellings of the include directive, headers that include headers, a sibling included by its bare
// name and a header in a subdirectory that includes relative to itself: every include that is followed is
// rewritten for the flat directory, so the staged sources compile (-fsyntax-only with stand-ins for ESP's headers).
// RUN: python3 %S/Inputs/vary_runtime_includes.py %S/../../.. %t.dir/varied
// RUN: env CC=/usr/bin/clang-19 TESTDATA_DIR=%t.dir SODAP_DIR=%t.dir/varied bash %S/../../../../../scripts/ll_to_riscv.sh %S/Inputs/staged_kernel.ll %t.dir/v/out/kernel.o 2>&1
// RUN: python3 %S/Inputs/check_staged_app.py %t.dir/v/out/esp-app ESPRuntime.h DmaTransport.h StagedNestedA.h StagedNestedB.h StagedSibling.h StagedBelow.h StagedBeside.h | FileCheck %s
// RUN: grep -q '#include "StagedBeside.h"' %t.dir/v/out/esp-app/StagedBelow.h && grep -q '#include "StagedSibling.h"' %t.dir/v/out/esp-app/StagedBelow.h
// RUN: grep -q '#include "StagedBelow.h"' %t.dir/v/out/esp-app/StagedNestedB.h
// RUN: not grep -n 'sodap/ExecutionEngine/' %t.dir/v/out/esp-app/ESPRuntime.h %t.dir/v/out/esp-app/StagedNestedA.h
// RUN: grep -q '#  include   "StagedNestedB.h" // nested' %t.dir/v/out/esp-app/StagedNestedA.h
// RUN: /usr/bin/clang-19 -fsyntax-only -x c++ -std=c++17 -I%t.dir/v/out/esp-app %t.dir/v/out/esp-app/ESPRuntime.h
// CHECK: staged application is self-contained
// NORUNTIME: ERROR: {{.*}}EspRuntime.cpp not found
module {}
