# ESP host and accelerator generation. Final linking needs an ESP checkout.
ESP_APP_NAME ?= $(notdir $(patsubst %/,%,$(CURDIR)))
ESP_FLOW ?= baseline
# The two plugins the scripts load, resolved here as the scripts resolve them and exported, so that make depends on
# the files that are actually loaded: MLIR_PLUGIN_PATH (default: the documented build directory) and
# SODAP_TOSA_PLUGIN (default: SODATosaPlugin.so beside the first). Both are prerequisites of the generated
# hardware, so a rebuilt plugin makes the outputs stale and a missing one is an error of make.
ifeq ($(strip $(MLIR_PLUGIN_PATH)),)
MLIR_PLUGIN_PATH := $(abspath $(SCRIPTS_DIR)/../build/plugin/lib/SODAPlugin.so)
endif
ifeq ($(strip $(SODAP_TOSA_PLUGIN)),)
SODAP_TOSA_PLUGIN := $(dir $(MLIR_PLUGIN_PATH))SODATosaPlugin.so
endif
export MLIR_PLUGIN_PATH SODAP_TOSA_PLUGIN
LCS_PLUGINS = $(MLIR_PLUGIN_PATH) $(SODAP_TOSA_PLUGIN)
# Only reached when a library does not exist: an existing file without prerequisites is up to date.
$(LCS_PLUGINS):
	$(error SODA plugin $@ not found: build the plugin (docs/ESPFlow.md) or set MLIR_PLUGIN_PATH / SODAP_TOSA_PLUGIN)
# The transform library the lowering uses: LCS_TRANSFORM when given, else the script's default.
LCS_TRANSFORM_FILE = $(if $(strip $(LCS_TRANSFORM)),$(LCS_TRANSFORM),$(SCRIPTS_DIR)/lcs/transform.mlir)

# Options of scripts/tosa_to_lcs.sh, as option:variable. A variable that is
# empty is not passed, so every default is the script's (scripts/lcs/options.sh)
# and is written in that one place. docs/ESPFlow.md describes the options.
#   LCS_SCHEDULE              overlap | serial-tasks
#   LCS_COMPUTE_LANES         multiply-add units of the single-kernel accelerator
#   LCS_PLM_BYTES             local storage budget, LCS_REUSE_BUFFER_BUDGET the part for reused data
#   LCS_PROFILE               true | false: profiling counters in the host and the CPU baseline (single-kernel
#                             mode only; true is an error in reusable mode)
#   LCS_CONV_LANES, LCS_GEMM_LANES, LCS_ADD_LANES   units of the reusable engines
#   LCS_TILE_SIZES            tile sizes instead of the compiler's search (single-kernel mode), as
#                             tile_sizes.txt reports them: make LCS_TILE_SIZES='[[4, 5, 10], [4, 5]]'
#   LCS_GEMM_TILE_SIZES, LCS_CONV_TILE_SIZES, LCS_ADD_TILE_SIZES   the same per reusable engine
#   LCS_FOLD_CONV_AFFINE      true | false: fold batch normalization into the convolutions (reusable mode;
#                             reassociates FP32, off by default)
LCS_OPTION_MAP = schedule:LCS_SCHEDULE compute-lanes:LCS_COMPUTE_LANES plm-bytes:LCS_PLM_BYTES \
  reuse-bytes:LCS_REUSE_BUFFER_BUDGET dma-width:LCS_DMA_DATA_WIDTH request-cycles:LCS_DMA_REQUEST_CYCLES \
  word-cycles:LCS_DMA_WORD_CYCLES profile:LCS_PROFILE transform-file:LCS_TRANSFORM \
  conv-lanes:LCS_CONV_LANES gemm-lanes:LCS_GEMM_LANES add-lanes:LCS_ADD_LANES \
  tile-sizes:LCS_TILE_SIZES gemm-tile-sizes:LCS_GEMM_TILE_SIZES conv-tile-sizes:LCS_CONV_TILE_SIZES \
  add-tile-sizes:LCS_ADD_TILE_SIZES fold-conv-affine:LCS_FOLD_CONV_AFFINE
lcs_option = $(firstword $(subst :, ,$(1)))
lcs_variable = $(lastword $(subst :, ,$(1)))
LCS_OPTIONS = $(strip $(foreach m,$(LCS_OPTION_MAP),$(if $($(call lcs_variable,$(m))),--$(call lcs_option,$(m)) '$($(call lcs_variable,$(m)))')))
# The script takes options only: it rejects LCS_* variables in its environment,
# which Make would otherwise pass on from its command line or its own environment.
unexport $(foreach m,$(LCS_OPTION_MAP),$(call lcs_variable,$(m)))
# The scripts the lowering runs, by name (other files in scripts/lcs do not make the outputs stale), the transform
# library it is given and the plugins it loads.
LCS_SOURCES = $(SCRIPTS_DIR)/tosa_to_lcs.sh $(addprefix $(SCRIPTS_DIR)/lcs/,options.sh graph.sh graph_host.sh \
  native_host.sh check_host_mode.sh native_dma_contract.py) $(LCS_TRANSFORM_FILE) $(LCS_PLUGINS)
.PHONY: lcs-options cpu-baseline-object
lcs-options:

# Stable timestamp unless an option value, the transform library or a plugin path changes: the same files under
# another path are other inputs.
$(ODIR)/esp/lcs-options: lcs-options
	mkdir -p $(dir $@)
	@printf '%s\n' "$(LCS_OPTIONS)" 'transform=$(abspath $(LCS_TRANSFORM_FILE))' 'plugin=$(abspath $(MLIR_PLUGIN_PATH))' 'tosa-plugin=$(abspath $(SODAP_TOSA_PLUGIN))' > $@.tmp
	@cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@

# The mode follows from the target: these are the outputs of the single-kernel
# mode, LCS_REUSABLE_OUTPUTS below those of the reusable mode.
LCS_OUTPUTS = $(addprefix $(ODIR)/esp/%/,05_hw_acc.ll 05_kernel_riscv.ll 05_cpu_baseline.ll architecture.xml argument_order.txt host.mlir outlined.mlir layout.txt)
# Multiple targets in one pattern rule share one lowering invocation.
$(LCS_OUTPUTS): $(ODIR)/01_tosa.mlir $(LCS_SOURCES) $(ODIR)/esp/lcs-options
	$(SCRIPTS_DIR)/tosa_to_lcs.sh $< $(@D) --mode single-kernel $(LCS_OPTIONS)

# Reusable mode: the host of the whole program and one engine per operator
# family, each in engines/<name>/ with its own 05_hw_acc.ll and architecture.xml.
LCS_REUSABLE_OUTPUTS = $(addprefix $(ODIR)/esp/%/reusable/,host.ll graph.json engines.tsv compilation.json parameters.bin host-riscv.o)
$(LCS_REUSABLE_OUTPUTS): $(ODIR)/01_tosa.mlir $(LCS_SOURCES) $(ODIR)/esp/lcs-options
	$(SCRIPTS_DIR)/tosa_to_lcs.sh $< $(@D) --mode reusable $(LCS_OPTIONS)

# Two outputs are made again on every request instead of being tracked, because what they depend on is outside
# what make can see reliably (the runtime and its headers for the native host library; the configured SoC, its
# headers, linker script and toolchain for the executable). Both are cheap: a fraction of a second and a few
# seconds. Their scripts remove the previous output first, so a failure leaves none.
.PHONY: esp-always
$(ODIR)/esp/%/reusable/native.so: $(ODIR)/esp/%/reusable/host.ll esp-always
	$(SCRIPTS_DIR)/lcs/native_host.sh $(@D)

$(ODIR)/esp/%/testdata.h: $(FILE_PATH) $(ODIR)/esp/%/argument_order.txt
	python $< --emit-testdata $@ --arg-order "$$(cat $(word 2,$^))"

# ll_to_riscv.sh stages the runtime sources and every runtime header they include, so all of them are prerequisites.
ESP_STAGED_SOURCES = $(SCRIPTS_DIR)/ll_to_riscv.sh $(SCRIPTS_DIR)/lib/soda_testbench_main.c $(wildcard $(SODAP_DIR)/lib/sodap/ExecutionEngine/EspRuntime.cpp $(SODAP_DIR)/lib/sodap/ExecutionEngine/ReusableGemmRuntime.cpp $(SODAP_DIR)/lib/sodap/ExecutionEngine/esp_prof.c $(SODAP_DIR)/include/sodap/ExecutionEngine/*.h)

$(ODIR)/esp/%/06_kernel_riscv.o: $(ODIR)/esp/%/05_kernel_riscv.ll $(ODIR)/esp/%/testdata.h $(ESP_STAGED_SOURCES)
	ESP_REQUIRE_DEVICE=1 ESP_APP_NAME=$(ESP_APP_NAME) TESTDATA_DIR=$(@D) $(SCRIPTS_DIR)/ll_to_riscv.sh $< $@

$(ODIR)/esp/%/cpu-baseline/06_kernel_riscv.o: $(ODIR)/esp/%/05_cpu_baseline.ll $(ODIR)/esp/%/testdata.h $(ESP_STAGED_SOURCES)
	ESP_APP_NAME=$(ESP_APP_NAME)_cpu TESTDATA_DIR=$(dir $<) $(SCRIPTS_DIR)/ll_to_riscv.sh $< $@

cpu-baseline-object: $(ODIR)/esp/$(ESP_FLOW)/cpu-baseline/06_kernel_riscv.o

$(ODIR)/esp/bambu-options: lcs-options
	mkdir -p $(dir $@)
	@printf '%s\n' 'device=$(BAMBU_DEVICE)' 'clock=$(BAMBU_CLOCK_PERIOD)' > $@.tmp
	@cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@

$(ODIR)/esp/%/06_verilog.v: $(ODIR)/esp/%/05_hw_acc.ll $(ODIR)/esp/%/architecture.xml $(SCRIPTS_DIR)/ll_to_verilog_esp_version.sh $(ODIR)/esp/bambu-options
	BAMBU_DEVICE=$(BAMBU_DEVICE) BAMBU_CLOCK_PERIOD=$(BAMBU_CLOCK_PERIOD) $(SCRIPTS_DIR)/ll_to_verilog_esp_version.sh $< forward_kernel
	cp $(@D)/bambu_syn/forward_kernel.v $@

# One HLS run per reusable engine; the target lists the RTL they produced.
$(ODIR)/esp/%/reusable/06_verilog.txt: $(ODIR)/esp/%/reusable/engines.tsv $(SCRIPTS_DIR)/ll_to_verilog_esp_version.sh $(ODIR)/esp/bambu-options
	@rm -f $@.tmp
	while read -r name rest; do \
	  BAMBU_DEVICE=$(BAMBU_DEVICE) BAMBU_CLOCK_PERIOD=$(BAMBU_CLOCK_PERIOD) $(SCRIPTS_DIR)/ll_to_verilog_esp_version.sh $(@D)/engines/$$name/05_hw_acc.ll forward_kernel || exit 1; \
	  echo engines/$$name/bambu_syn/forward_kernel.v >> $@.tmp; \
	done < $<
	mv $@.tmp $@

# Preserve inputs to validation/deployment rather than deleting intermediates.
.PRECIOUS: $(LCS_OUTPUTS) $(LCS_REUSABLE_OUTPUTS) $(ODIR)/esp/%/testdata.h $(ODIR)/esp/%/06_kernel_riscv.o $(ODIR)/esp/%/cpu-baseline/06_kernel_riscv.o

# The binary stage: the executable and the flat binary come from one link, redone on every request (see above).
$(ODIR)/esp/%/07_kernel.riscv $(ODIR)/esp/%/07_kernel.bin: $(ODIR)/esp/%/06_kernel_riscv.o esp-always
	$(SCRIPTS_DIR)/link_esp_app.sh $< $(@D)/07_kernel.riscv
