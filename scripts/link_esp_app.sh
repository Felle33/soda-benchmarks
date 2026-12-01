#!/bin/bash
# Link the staged ESP application (esp-app/, written by ll_to_riscv.sh) for a configured ESP SoC.
#
# Usage: link_esp_app.sh <kernel_riscv.o> <output.riscv>
#
#   ESP_ROOT               the configured SoC directory, <esp>/socs/<board>. It must hold socgen/esp/.esp_config
#                          and the generated headers (socgen/esp/soc_defs.h, soc_locs.h, esplink.h), which ESP
#                          writes when the SoC is configured; the ESP checkout is its ../.. and supplies
#                          soft/common/drivers/baremetal/common_bare.mk.
#                          With ESP_SOC_DIR (or ESP_SOC) set, that is the SoC directory and ESP_ROOT is not used.
#   SODAP_ESP_DEVICE_ID    device ID of the accelerator in that SoC, for example 0x07a
#   SODAP_ESP_DEVICE_NAME  its device-tree name, for example sld,sqr_bambu (socgen/esp/riscv.dts)
#   CROSS_COMPILE          toolchain prefix, riscv64-unknown-elf- by default; its gcc and g++ must be on PATH
#   BUILD_PATH             ESP's build directory of the application; default esp-app/build/<app>/baremetal.
#                          The executable is copied from where ESP's makefile writes it, whatever this is
#   ESP_LD                 a linker to use instead of the toolchain's ld. The stage is qualified with the GNU
#                          linker of ESP's toolchain; another linker is accepted only if its image has the layout
#                          the boot ROM needs (below), which ld.lld 16 with ESP's linker script has not
#   ESP_BOOT_ADDRESS       the address the boot ROM jumps to, when it is not DRAM_BASE_ADDR of socgen/esp/esplink.h
#   DESIGN_PATH, DRIVERS, CPU_ARCH, CACHELINE_WIDTH, EXTRA_CFLAGS   as in ESP's makefiles, when given
#   ESP_LINK_DRY_RUN=1     print the make command and the executable path, and stop
#
# The link is what ESP's own <app>-baremetal target runs (utils/make/soft_common.mk): make in the application
# directory with common_bare.mk, the processor, the design path and the cache-line width of the SoC. The default
# build directory is esp-app/build, so nothing is written into the ESP checkout. Every call removes the outputs
# of an earlier call first, rebuilds all objects, and keeps the executable only if it has no undefined symbol and
# the flat binary begins with the instructions at _start, loaded at the address the boot ROM jumps to. It is meant
# to be run on every request: nothing of an earlier call is reused.

set -e -o pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: $0 <kernel_riscv.o> <output.riscv>" >&2
  exit 1
fi

OUTPUT="$2"
APP_DIR="$(cd "$(dirname "$1")" && pwd)/esp-app"
fail() { echo "Error: $*" >&2; exit 1; }
# Whatever happens below, a previous executable must not be left looking like the result of this call.
[ "${ESP_LINK_DRY_RUN:-0}" = 1 ] || rm -f "$OUTPUT" "${OUTPUT%.*}.bin"

[ -d "$APP_DIR" ] || fail "$APP_DIR not found; build the 'object' stage first"

# The design path (generated headers and .esp_config) and the ESP checkout. Three spellings are accepted:
#   ESP_ROOT=<esp>/socs/<board>                          the configured SoC directory
#   ESP_SOC_DIR (or ESP_SOC)=<esp>/socs/<board>          the same; ESP_ROOT may then be the checkout
#   ESP_ROOT=<esp> DESIGN_PATH=<soc>/socgen/esp          the checkout and the design path, as ESP's makefiles name them
has_drivers() { [ -f "$1/soft/common/drivers/baremetal/common_bare.mk" ]; }
SOC="${ESP_SOC_DIR:-${ESP_SOC:-}}"
if [ -z "$SOC" ] && [ -z "${DESIGN_PATH:-}" ] && [ -n "${ESP_ROOT:-}" ]; then SOC=$ESP_ROOT; fi
if [ -z "$SOC" ] && [ -z "${DESIGN_PATH:-}" ]; then
  cat >&2 <<MSG
Error: ESP_ROOT is not set.

  The binary stage links the application for one configured ESP SoC. Set ESP_ROOT to the SoC directory
  (<esp>/socs/<board>, with socgen/esp/ generated) and SODAP_ESP_DEVICE_ID and SODAP_ESP_DEVICE_NAME to the
  accelerator of that SoC, and have the RISC-V toolchain on PATH. docs/ESPFlow.md describes the stage.
  The staged application is $APP_DIR
MSG
  exit 1
fi
if [ -z "${DESIGN_PATH:-}" ]; then
  [ -d "$SOC" ] || fail "the SoC directory $SOC does not exist"
  SOC="$(cd "$SOC" && pwd)"; DESIGN_PATH="$SOC/socgen/esp"; what="$SOC is not a configured SoC directory: socgen/esp/"
else
  [ -d "$DESIGN_PATH" ] || fail "DESIGN_PATH=$DESIGN_PATH does not exist"
  DESIGN_PATH="$(cd "$DESIGN_PATH" && pwd)"; what="DESIGN_PATH=$DESIGN_PATH is not the socgen/esp directory of a configured SoC: "
fi
# .esp_config gives the processor and the cache-line width; it is not needed when both are given.
required=(soc_defs.h esplink.h)
if [ -z "${CPU_ARCH:-}" ] || [ -z "${CACHELINE_WIDTH:-}" ]; then required=(.esp_config "${required[@]}"); fi
for f in "${required[@]}"; do
  [ -f "$DESIGN_PATH/$f" ] || fail "${what}$f is missing.
  ESP_ROOT must be <esp>/socs/<board> after the SoC was configured (ESP writes socgen/esp/ then), not the ESP checkout itself."
done
if [ -z "${DRIVERS:-}" ]; then
  for esp in "${ESP_ROOT:-}" "${SOC:+$SOC/../..}" "$DESIGN_PATH/../../../.."; do
    if [ -n "$esp" ] && has_drivers "$esp"; then DRIVERS="$(cd "$esp" && pwd)/soft/common/drivers/baremetal"; break; fi
  done
fi
[ -n "${DRIVERS:-}" ] && [ -f "$DRIVERS/common_bare.mk" ] ||
  fail "soft/common/drivers/baremetal/common_bare.mk not found: the SoC directory is not inside an ESP checkout (expected <esp>/socs/<board>); set ESP_ROOT to the checkout or DRIVERS to that directory"

config() { [ -f "$DESIGN_PATH/.esp_config" ] && sed -n "s/^$1 *= *//p" "$DESIGN_PATH/.esp_config" | head -n 1; }
CPU_ARCH="${CPU_ARCH:-$(config CPU_ARCH)}"
CACHELINE_WIDTH="${CACHELINE_WIDTH:-$(config CONFIG_CACHE_LINE_SIZE)}"
[ "$CPU_ARCH" = ariane ] || fail "the SoC processor is '$CPU_ARCH'; the generated host is built for ariane (RV64)"
[ -n "$CACHELINE_WIDTH" ] || fail "CONFIG_CACHE_LINE_SIZE not found in $DESIGN_PATH/.esp_config"
CROSS_COMPILE="${CROSS_COMPILE:-riscv64-unknown-elf-}"

APP_NAME=$(sed -n 's/^APPNAME *:= *//p' "$APP_DIR/Makefile")
if grep -q '^ESP_REQUIRE_DEVICE := 1' "$APP_DIR/Makefile"; then
  [ -n "${SODAP_ESP_DEVICE_ID:-}" ] && [ -n "${SODAP_ESP_DEVICE_NAME:-}" ] ||
    fail "set SODAP_ESP_DEVICE_ID and SODAP_ESP_DEVICE_NAME to the accelerator of the SoC (for example 0x07a and sld,sqr_bambu; the name is in $DESIGN_PATH/riscv.dts)"
fi
# ESP's makefiles write the executable to $(BUILD_PATH) and the support libraries to
# $(BUILD_PATH)/../../{probe,monitors,utils/baremetal}. BUILD_PATH from the environment is used as given (ESP's own
# soft-build tree, for example); the default keeps everything inside esp-app/build.
BUILD_PATH="${BUILD_PATH:-$APP_DIR/build/$APP_NAME/baremetal}"
BUILD_PATH="$(realpath -m "$BUILD_PATH")"; BUILD_ROOT="$(realpath -m "$BUILD_PATH/../..")"
# ESP_LD=<linker> links with that linker instead of the toolchain's ld (ld.lld, where the SoC environment has it):
# gcc finds it as "ld" in a directory given with -B. EXTRA_CFLAGS is ESP's variable for additional compiler flags.
if [ -n "${ESP_LD:-}" ]; then
  linker=$(command -v "$ESP_LD") || fail "ESP_LD=$ESP_LD is not an executable"
  EXTRA_CFLAGS="${EXTRA_CFLAGS:+$EXTRA_CFLAGS }-B$BUILD_ROOT/linker/"
fi
# As ESP does, the variables are in the environment of make, not on its command line: common_bare.mk runs
# sub-makes with another BUILD_PATH, which a command-line variable would override.
COMMAND=(env "CROSS_COMPILE=$CROSS_COMPILE" "CPU_ARCH=$CPU_ARCH" "DRIVERS=$DRIVERS"
  "DESIGN_PATH=$DESIGN_PATH" "BUILD_PATH=$BUILD_PATH" "CACHELINE_WIDTH=$CACHELINE_WIDTH")
[ -n "${EXTRA_CFLAGS:-}" ] && COMMAND+=("EXTRA_CFLAGS=$EXTRA_CFLAGS")
[ -n "${SODAP_ESP_DEVICE_ID:-}" ] && COMMAND+=("SODAP_ESP_DEVICE_ID=$SODAP_ESP_DEVICE_ID")
[ -n "${SODAP_ESP_DEVICE_NAME:-}" ] && COMMAND+=("SODAP_ESP_DEVICE_NAME=$SODAP_ESP_DEVICE_NAME")
# MAKEFLAGS of an outer make would carry its command-line variables (ESP_ROOT, ...) into ESP's makefiles.
COMMAND+=(MAKEFLAGS= MAKEOVERRIDES= make -C "$APP_DIR")
echo "[link_esp_app] ${COMMAND[*]}"
# The executable is where ESP's makefile says it is: the staged Makefile prints its $(EXE) and $(BIN).
EXE=$("${COMMAND[@]}" -s --no-print-directory soda-print-exe 2>/dev/null) || EXE="$BUILD_PATH/$APP_NAME.exe"
BIN=$("${COMMAND[@]}" -s --no-print-directory soda-print-bin 2>/dev/null) || BIN=
[ -n "$EXE" ] || EXE="$BUILD_PATH/$APP_NAME.exe"
[ -n "$BIN" ] || BIN="${EXE%.exe}.bin"
echo "[link_esp_app] executable: $EXE"
[ "${ESP_LINK_DRY_RUN:-0}" = 1 ] && exit 0

command -v "${CROSS_COMPILE}gcc" > /dev/null || fail "${CROSS_COMPILE}gcc is not on PATH (set CROSS_COMPILE or PATH to the RISC-V toolchain of the ESP checkout)"
mkdir -p "$BUILD_PATH" "$BUILD_ROOT/probe" "$BUILD_ROOT/monitors" "$BUILD_ROOT/utils/baremetal"
if [ -n "${ESP_LD:-}" ]; then mkdir -p "$BUILD_ROOT/linker"; ln -sf "$linker" "$BUILD_ROOT/linker/ld"; fi
rm -f "$EXE" "$BIN"
# -B: every object is rebuilt. The application and the support libraries are compiled with the device, the
# design path and the cache-line width of this call; objects left by a call for another device or SoC are up to
# date as far as their rules can tell, and would be linked as they are.
"${COMMAND[@]}" -B
[ -s "$EXE" ] || fail "the link did not produce $EXE"
discard() { rm -f "$EXE" "$BIN"; fail "$@"; }
undefined=$("${CROSS_COMPILE}nm" --undefined-only "$EXE")
[ -z "$undefined" ] || discard "undefined symbols in $EXE: $undefined"
# The boot ROM jumps to the DRAM base of the SoC, where the flat binary is loaded, so the first bytes of the flat
# binary must be the instructions at _start, whichever linker made the image. This is checked on the two files the
# stage exports, not on the addresses the ELF claims alone:
#   - the ELF entry point and _start are the boot address;
#   - _start is loaded at the boot address (the physical address of its segment, which is where the flat binary
#     puts it, not only its virtual address), and no file-backed segment is loaded below it;
#   - the flat binary begins with the bytes the ELF holds for _start.
# ESP's linker script gives this layout with the GNU linker of ESP's toolchain, with which the stage is qualified.
BOOT="${ESP_BOOT_ADDRESS:-$(sed -n 's/^[[:space:]]*#[[:space:]]*define[[:space:]]\{1,\}DRAM_BASE_ADDR[[:space:]]\{1,\}\(0[xX][0-9a-fA-F]\{1,\}\).*/\1/p' "$DESIGN_PATH/esplink.h" | head -n 1)}"
[ -n "$BOOT" ] || discard "DRAM_BASE_ADDR not found in $DESIGN_PATH/esplink.h; set ESP_BOOT_ADDRESS to the address the boot ROM jumps to"
[ -s "$BIN" ] || discard "the link did not produce the flat binary $BIN"
entry=$("${CROSS_COMPILE}readelf" -h "$EXE" | sed -n 's/.*Entry point address:[[:space:]]*//p')
start=$("${CROSS_COMPILE}nm" "$EXE" | awk '$3 == "_start" { print $1 }')
[ -n "$entry" ] && [ -n "$start" ] || discard "cannot read the entry point and _start of $EXE"
start=$((16#$start)); first_loaded=; start_loaded=; start_offset=; start_bytes=0
# Program headers with file contents: offset, virtual address, physical (load) address, size in the file.
while read -r type offset vaddr paddr filesz _; do
  [ "$type" = LOAD ] && [ $((filesz)) -gt 0 ] || continue
  if [ -z "$first_loaded" ] || [ $((paddr)) -lt "$first_loaded" ]; then first_loaded=$((paddr)); fi
  if [ "$start" -ge $((vaddr)) ] && [ "$start" -lt $((vaddr + filesz)) ]; then
    start_loaded=$((paddr + start - vaddr)); start_offset=$((offset + start - vaddr)); start_bytes=$((vaddr + filesz - start))
  fi
done < <("${CROSS_COMPILE}readelf" -lW "$EXE")
[ -n "$first_loaded" ] && [ -n "$start_loaded" ] || discard "cannot find the loaded segment of _start in $EXE"
[ "$start_bytes" -le 64 ] || start_bytes=64
layout=$(printf '_start at 0x%x, loaded at 0x%x; ELF entry point %s; first loaded byte at 0x%x' "$start" "$start_loaded" "$entry" "$first_loaded")
refuse() {
  discard "the linked image would not boot and was discarded: $1.
  The boot ROM jumps to $BOOT (DRAM_BASE_ADDR of the SoC), where the flat binary is loaded. This image has
  $layout.
  The binary stage is qualified with the GNU linker of ESP's RISC-V toolchain${ESP_LD:+; ESP_LD=$ESP_LD does not give the required layout with the linker script of ESP}."
}
[ $((entry)) -eq $((BOOT)) ] && [ "$start" -eq $((BOOT)) ] || refuse "its entry is not at the boot address"
[ "$start_loaded" -eq $((BOOT)) ] && [ "$first_loaded" -eq $((BOOT)) ] || refuse "the code at _start is not what is loaded at the boot address"
[ "$start_bytes" -ge 16 ] && cmp -s <(tail -c +$((start_offset + 1)) "$EXE" | head -c "$start_bytes") <(head -c "$start_bytes" "$BIN") ||
  refuse "the flat binary does not begin with the instructions at _start"
mkdir -p "$(dirname "$OUTPUT")"
cp "$EXE" "$OUTPUT"
cp "$BIN" "${OUTPUT%.*}.bin"
echo "[link_esp_app] wrote: $OUTPUT and ${OUTPUT%.*}.bin"
