"""A directory tree with the files link_esp_app.sh requires of a configured ESP SoC, and stand-ins for ESP's
common_bare.mk and the cross tools, so that the wrapper can be run to the end without ESP.
usage: fake_soc.py <esp root> <board> [unconfigured]
The stand-in common_bare.mk defines EXE and BIN as ESP's does, but one directory below BUILD_PATH, so a wrapper
that assumes where the executable is cannot find it. <esp root>/tools holds fake-gcc, fake-g++, fake-objcopy,
fake-nm and fake-readelf: the first three write their command line into their last argument; nm and readelf report
a bootable layout unless the environment says otherwise."""
import sys
from pathlib import Path
esp, board = Path(sys.argv[1]), sys.argv[2]
(esp/'soft/common/drivers/baremetal').mkdir(parents=True)
(esp/'soft/common/drivers/baremetal/common_bare.mk').write_text('''EXE := $(BUILD_PATH)/bin/$(APPNAME).exe
BIN := $(BUILD_PATH)/bin/$(APPNAME).bin
all: $(EXE)
$(EXE):
\tmkdir -p $(dir $@)
\techo "executable of $(APPNAME) for $(CPU_ARCH), cache line $(CACHELINE_WIDTH), $(notdir $(DESIGN_PATH)), flags $(EXTRA_CFLAGS)" > $@
\tcat $(BUILD_PATH)/EspRuntime.o >> $@
\t{ printf '%s' "$(FAKE_BIN_PREFIX)"; cat $@; } > $(BIN)
''')
tools = esp/'tools'; tools.mkdir()
# Each "compiler" writes its command line into its output, so the output shows what it was built with.
for name in ('gcc', 'g++', 'objcopy'):
    (tools/f'fake-{name}').write_text('#!/bin/sh\nfor a in "$@"; do last=$a; done\necho "built: $*" > "$last"\n'); (tools/f'fake-{name}').chmod(0o755)
# nm and readelf report the layout of a bootable image (one segment at file offset 0, loaded where it runs, with
# _start first) unless FAKE_START, FAKE_ENTRY or FAKE_LOADS (program header lines separated by ';') say otherwise.
# The stand-in makefile writes the flat binary as a copy of the executable, after FAKE_BIN_PREFIX when given.
(tools/'fake-nm').write_text('#!/bin/sh\ncase "$1" in --undefined-only) exit 0 ;; esac\necho "${FAKE_START:-0000000080000000} T _start"\n'); (tools/'fake-nm').chmod(0o755)
(tools/'fake-readelf').write_text('#!/bin/sh\ncase "$1" in\n  -h) echo "  Entry point address:               ${FAKE_ENTRY:-0x80000000}" ;;\n'
                                  '  *) echo "${FAKE_LOADS:-  LOAD 0x000000 0x0000000080000000 0x0000000080000000 0x000040 0x000040 R E 0x1000}" | tr ";" "\\n" ;;\nesac\n'); (tools/'fake-readelf').chmod(0o755)
soc = esp/'socs'/board/'socgen/esp'
if len(sys.argv) > 3: (esp/'socs'/board).mkdir(parents=True); sys.exit(0)
soc.mkdir(parents=True)
(soc/'.esp_config').write_text('CPU_ARCH = ariane\nNCPU_TILE = 1\nCONFIG_CACHE_LINE_SIZE = 128\n')
(soc/'soc_defs.h').write_text(''); (soc/'esplink.h').write_text('#define DRAM_BASE_ADDR 0x80000000\n')
