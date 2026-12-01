// The binary stage links the staged application for a configured ESP SoC. Without an ESP checkout the test covers
// the make command link_esp_app.sh composes (ESP_LINK_DRY_RUN) and its errors; the link itself needs ESP.
// RUN: rm -rf %t.dir && mkdir -p %t.dir && touch %t.dir/testdata.h
// RUN: python3 %S/Inputs/fake_soc.py %t.dir/esp board && python3 %S/Inputs/fake_soc.py %t.dir/bare board unconfigured
// RUN: env CC=/usr/bin/clang-19 ESP_REQUIRE_DEVICE=1 ESP_APP_NAME=app TESTDATA_DIR=%t.dir SODAP_DIR=%S/../../.. bash %S/../../../../../scripts/ll_to_riscv.sh %S/Inputs/staged_kernel.ll %t.dir/out/kernel.o 2>&1

// The variables ESP's own <app>-baremetal target passes, read from the SoC, in the environment of make.
// RUN: env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CROSS_COMPILE -u CPU_ARCH -u CACHELINE_WIDTH -u BUILD_PATH -u DESIGN_PATH -u ESP_LD -u EXTRA_CFLAGS ESP_LINK_DRY_RUN=1 ESP_ROOT=%t.dir/esp/socs/board SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/out/app.riscv | FileCheck %s
// CHECK: env CROSS_COMPILE=riscv64-unknown-elf- CPU_ARCH=ariane DRIVERS={{.*}}/esp/soft/common/drivers/baremetal DESIGN_PATH={{.*}}/esp/socs/board/socgen/esp BUILD_PATH={{.*}}/out/esp-app/build/app/baremetal CACHELINE_WIDTH=128 SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu MAKEFLAGS= MAKEOVERRIDES= make -C {{.*}}/out/esp-app
// CHECK: executable: {{.*}}/out/esp-app/build/app/baremetal/bin/app.exe
// The other spellings: the SoC directory as ESP_SOC_DIR, and the checkout with the design path (ESP's own names).
// RUN: env -u ESP_ROOT -u ESP_SOC -u DRIVERS -u CROSS_COMPILE -u CPU_ARCH -u CACHELINE_WIDTH -u BUILD_PATH -u DESIGN_PATH -u ESP_LD -u EXTRA_CFLAGS ESP_LINK_DRY_RUN=1 ESP_SOC_DIR=%t.dir/esp/socs/board SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/out/app.riscv | FileCheck %s
// RUN: env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CROSS_COMPILE -u CPU_ARCH -u CACHELINE_WIDTH -u BUILD_PATH -u ESP_LD -u EXTRA_CFLAGS ESP_LINK_DRY_RUN=1 ESP_ROOT=%t.dir/esp DESIGN_PATH=%t.dir/esp/socs/board/socgen/esp SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/out/app.riscv | FileCheck %s

// A build directory outside the staged application, and another linker: BUILD_PATH is passed on as given, the
// linker reaches the compiler driver through ESP's EXTRA_CFLAGS, and the executable is where the makefile says.
// RUN: env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CROSS_COMPILE -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS ESP_LINK_DRY_RUN=1 ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw/apps/out ESP_LD=/bin/true SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/out/app.riscv | FileCheck %s --check-prefix=OUTOFTREE
// OUTOFTREE: BUILD_PATH=[[B:.*/sw/apps/out]] CACHELINE_WIDTH=128 EXTRA_CFLAGS=-B{{.*}}/sw/linker/ SODAP_ESP_DEVICE_ID=0x07a
// OUTOFTREE: executable: [[B]]/bin/app.exe

// The whole wrapper with stand-in tools. The stand-in makefile writes the executable below BUILD_PATH, not where
// a fixed layout would look, and outside the staged directory: the wrapper copies what make reports.
// RUN: env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw/apps/out SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/linked/app.riscv
// RUN: FileCheck %s --check-prefix=LINKED --input-file %t.dir/linked/app.riscv
// RUN: cmp %t.dir/linked/app.riscv %t.dir/linked/app.bin && test -f %t.dir/sw/apps/out/kernel.o && not test -e %t.dir/out/esp-app/build
// LINKED: executable of app for ariane, cache line 128, esp, flags
// The default build directory is inside the staged application.
// RUN: env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u BUILD_PATH PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- ESP_ROOT=%t.dir/esp/socs/board SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/linked2/app.riscv
// RUN: test -f %t.dir/out/esp-app/build/app/baremetal/bin/app.exe && cmp %t.dir/out/esp-app/build/app/baremetal/bin/app.exe %t.dir/linked2/app.riscv

// The same directories linked again for another device: every object is rebuilt, so the executable carries the
// new device and nothing of the old one (the objects of the first link are up to date for make).
// RUN: grep -q 'DSODAP_ESP_DEVICE_NAME="sld,sqr_bambu"' %t.dir/linked/app.riscv
// RUN: env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u ESP_BOOT_ADDRESS PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw/apps/out SODAP_ESP_DEVICE_ID=0x777 SODAP_ESP_DEVICE_NAME=sld,audit_second bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/linked/app.riscv
// RUN: grep -q 'DSODAP_ESP_DEVICE_ID=0x777' %t.dir/linked/app.riscv && grep -q 'DSODAP_ESP_DEVICE_NAME="sld,audit_second"' %t.dir/linked/app.riscv && not grep -q 'sqr_bambu' %t.dir/linked/app.riscv
// Control: a fresh build directory gives the same executable as the reused one.
// RUN: env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u ESP_BOOT_ADDRESS PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw-fresh/apps/out SODAP_ESP_DEVICE_ID=0x777 SODAP_ESP_DEVICE_NAME=sld,audit_second bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/fresh/app.riscv
// RUN: sed 's|sw-fresh|sw|g' %t.dir/fresh/app.riscv | cmp - %t.dir/linked/app.riscv

// A call that fails leaves no executable from an earlier call: here the SoC directory does not exist.
// RUN: test -s %t.dir/linked/app.riscv && test -s %t.dir/linked/app.bin
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u ESP_BOOT_ADDRESS PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- ESP_ROOT=%t.dir/no-such-soc BUILD_PATH=%t.dir/sw/apps/out SODAP_ESP_DEVICE_ID=0x999 SODAP_ESP_DEVICE_NAME=sld,third bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/linked/app.riscv 2>&1 | FileCheck %s --check-prefix=NOSOC
// RUN: not test -e %t.dir/linked/app.riscv && not test -e %t.dir/linked/app.bin
// NOSOC: does not exist

// The flat binary is what the board loads at the address the boot ROM jumps to (DRAM_BASE_ADDR of the SoC), so it
// must begin with the instructions at _start. The check is made on the exported files, for any linker, and an
// image that fails it is deleted, from the build directory too.
// (1) The layout ld.lld 16 gives with the linker script of ESP: data first, _start and the entry point behind it.
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u ESP_BOOT_ADDRESS -u FAKE_LOADS -u FAKE_START -u FAKE_ENTRY -u FAKE_BIN_PREFIX PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- FAKE_START=0000000080001024 FAKE_ENTRY=0x80001024 "FAKE_LOADS=  LOAD 0x000000 0x0000000080000000 0x0000000080000000 0x002000 0x002000 RWE 0x1000" ESP_LD=/bin/true ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw-lld/apps/out SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/lld/app.riscv 2>&1 | FileCheck %s --check-prefix=BOOT
// RUN: not test -e %t.dir/lld/app.riscv && not test -e %t.dir/lld/app.bin && not test -e %t.dir/sw-lld/apps/out/bin/app.exe && not test -e %t.dir/sw-lld/apps/out/bin/app.bin
// BOOT: the linked image would not boot and was discarded: its entry is not at the boot address
// BOOT: The boot ROM jumps to 0x80000000 (DRAM_BASE_ADDR of the SoC)
// BOOT: _start at 0x80001024, loaded at 0x80001024; ELF entry point 0x80001024; first loaded byte at 0x80000000
// BOOT: ESP_LD=/bin/true does not give the required layout
// (2) The fourth review's GNU variation: _start has the boot address as its virtual address, so the entry point
// looks right, but it is loaded 4 KiB higher and a data segment is loaded at the boot address; the flat binary
// begins with that data.
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u ESP_BOOT_ADDRESS -u FAKE_LOADS -u FAKE_START -u FAKE_ENTRY -u FAKE_BIN_PREFIX PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- FAKE_BIN_PREFIX=xV4. "FAKE_LOADS=  LOAD 0x001000 0x0000000080100000 0x0000000080000000 0x000004 0x000004 RW 0x1000;  LOAD 0x000000 0x0000000080000000 0x0000000080001000 0x000040 0x000040 R E 0x1000" ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw-lld/apps/out SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/lld/app.riscv 2>&1 | FileCheck %s --check-prefix=LMA
// RUN: not test -e %t.dir/lld/app.riscv && not test -e %t.dir/lld/app.bin && not test -e %t.dir/sw-lld/apps/out/bin/app.bin
// LMA: discarded: the code at _start is not what is loaded at the boot address
// LMA: _start at 0x80000000, loaded at 0x80001000; ELF entry point 0x80000000; first loaded byte at 0x80000000
// (3) Every address right, but the flat binary does not begin with the bytes of _start.
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u ESP_BOOT_ADDRESS -u FAKE_LOADS -u FAKE_START -u FAKE_ENTRY -u FAKE_BIN_PREFIX PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- FAKE_BIN_PREFIX=xV4. ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw-lld/apps/out SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/lld/app.riscv 2>&1 | FileCheck %s --check-prefix=BYTES
// BYTES: discarded: the flat binary does not begin with the instructions at _start
// (4) A segment loaded below _start, and another boot address for this SoC.
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u ESP_BOOT_ADDRESS -u FAKE_LOADS -u FAKE_START -u FAKE_ENTRY -u FAKE_BIN_PREFIX PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- "FAKE_LOADS=  LOAD 0x001000 0x000000007ffff000 0x000000007ffff000 0x000004 0x000004 RW 0x1000;  LOAD 0x000000 0x0000000080000000 0x0000000080000000 0x000040 0x000040 R E 0x1000" ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw-lld/apps/out SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/lld/app.riscv 2>&1 | FileCheck %s --check-prefix=LOAD
// LOAD: first loaded byte at 0x7ffff000
// RUN: not env ESP_BOOT_ADDRESS=0x40000000 PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw-lld/apps/out SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/lld/app.riscv 2>&1 | FileCheck %s --check-prefix=OTHERBOOT
// OTHERBOOT: The boot ROM jumps to 0x40000000
// (5) The SoC reconfigured in place: the same call that linked a bootable image a moment ago now fails, because
// the boot address is read from the SoC on every call.
// RUN: env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u ESP_BOOT_ADDRESS -u FAKE_LOADS -u FAKE_START -u FAKE_ENTRY -u FAKE_BIN_PREFIX PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw-lld/apps/out SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/lld/app.riscv && test -s %t.dir/lld/app.riscv && cmp %t.dir/lld/app.riscv %t.dir/lld/app.bin
// RUN: sed -i 's/0x80000000/0x90000000/' %t.dir/esp/socs/board/socgen/esp/esplink.h
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u CPU_ARCH -u CACHELINE_WIDTH -u DESIGN_PATH -u EXTRA_CFLAGS -u ESP_LD -u ESP_LINK_DRY_RUN -u ESP_BOOT_ADDRESS -u FAKE_LOADS -u FAKE_START -u FAKE_ENTRY -u FAKE_BIN_PREFIX PATH=%t.dir/esp/tools:%PATH% CROSS_COMPILE=fake- ESP_ROOT=%t.dir/esp/socs/board BUILD_PATH=%t.dir/sw-lld/apps/out SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/lld/app.riscv 2>&1 | FileCheck %s --check-prefix=INPLACE
// RUN: not test -e %t.dir/lld/app.riscv && not test -e %t.dir/lld/app.bin
// RUN: sed -i 's/0x90000000/0x80000000/' %t.dir/esp/socs/board/socgen/esp/esplink.h
// INPLACE: The boot ROM jumps to 0x90000000

// The kernel object is linked without the attributes section that older GNU linkers reject.
// RUN: grep -q 'objcopy --remove-section=.riscv.attributes' %t.dir/out/esp-app/Makefile
// RUN: grep -q 'OBJS += $(BUILD_PATH)/kernel.o' %t.dir/out/esp-app/Makefile

// Errors: no SoC, the ESP checkout instead of the SoC directory, an SoC that was not configured, no device.
// RUN: not env -u ESP_ROOT -u ESP_SOC_DIR -u ESP_SOC bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/out/app.riscv 2>&1 | FileCheck %s --check-prefix=NOROOT
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC ESP_ROOT=%t.dir/esp bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/out/app.riscv 2>&1 | FileCheck %s --check-prefix=NOTSOC
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC ESP_ROOT=%t.dir/bare/socs/board bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/out/app.riscv 2>&1 | FileCheck %s --check-prefix=NOTSOC
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC -u SODAP_ESP_DEVICE_ID -u SODAP_ESP_DEVICE_NAME ESP_ROOT=%t.dir/esp/socs/board bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/out/app.riscv 2>&1 | FileCheck %s --check-prefix=NODEVICE
// RUN: not env -u ESP_SOC_DIR -u ESP_SOC -u DRIVERS -u ESP_ROOT DESIGN_PATH=%t.dir/esp/socs/board/socgen SODAP_ESP_DEVICE_ID=1 SODAP_ESP_DEVICE_NAME=x bash %S/../../../../../scripts/link_esp_app.sh %t.dir/out/kernel.o %t.dir/out/app.riscv 2>&1 | FileCheck %s --check-prefix=BADDESIGN
// BADDESIGN: is not the socgen/esp directory of a configured SoC
// RUN: not test -e %t.dir/out/app.riscv
// NOROOT: Error: ESP_ROOT is not set
// NOTSOC: is not a configured SoC directory: socgen/esp/.esp_config is missing
// NODEVICE: set SODAP_ESP_DEVICE_ID and SODAP_ESP_DEVICE_NAME
module {}
