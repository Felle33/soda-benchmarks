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
# The lowering's options, ESP_LOWERING_OPTIONS (the mode among them) and ESP_TRANSFORM_FILE, and Bambu's,
# ESP_HLS_OPTIONS, are fixed in the experiment's Makefile by sb-cli init: another value is another experiment.
# The scripts the lowering runs, by name (other files in scripts/lcs do not make the outputs stale), the transform
# library it is given and the plugins it loads.
LCS_SOURCES = $(SCRIPTS_DIR)/tosa_to_lcs.sh $(addprefix $(SCRIPTS_DIR)/lcs/,options.sh graph.sh graph_host.sh \
  native_host.sh check_host_mode.sh native_dma_contract.py) $(ESP_TRANSFORM_FILE) $(LCS_PLUGINS)
.PHONY: cpu-baseline-object

# The mode follows from the target: these are the outputs of the single-kernel
# mode, LCS_REUSABLE_OUTPUTS below those of the reusable mode.
LCS_OUTPUTS = $(addprefix $(ODIR)/esp/%/,05_hw_acc.ll 05_kernel_riscv.ll 05_cpu_baseline.ll architecture.xml argument_order.txt host.mlir outlined.mlir layout.txt)
# Multiple targets in one pattern rule share one lowering invocation.
$(LCS_OUTPUTS): $(ODIR)/01_tosa.mlir $(LCS_SOURCES)
	$(SCRIPTS_DIR)/tosa_to_lcs.sh $< $(@D) $(ESP_LOWERING_OPTIONS) --transform-file $(ESP_TRANSFORM_FILE)

# Reusable mode: the host of the whole program and one engine per operator
# family, each in engines/<name>/ with its own 05_hw_acc.ll and architecture.xml.
LCS_REUSABLE_OUTPUTS = $(addprefix $(ODIR)/esp/%/reusable/,host.ll graph.json engines.tsv compilation.json parameters.bin host-riscv.o)
$(LCS_REUSABLE_OUTPUTS): $(ODIR)/01_tosa.mlir $(LCS_SOURCES)
	$(SCRIPTS_DIR)/tosa_to_lcs.sh $< $(@D) $(ESP_LOWERING_OPTIONS) --transform-file $(ESP_TRANSFORM_FILE)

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

$(ODIR)/esp/%/06_verilog.v: $(ODIR)/esp/%/05_hw_acc.ll $(ODIR)/esp/%/architecture.xml $(SCRIPTS_DIR)/ll_to_verilog_esp_version.sh
	$(SCRIPTS_DIR)/ll_to_verilog_esp_version.sh $< forward_kernel $(ESP_HLS_OPTIONS)
	cp $(@D)/bambu_syn/forward_kernel.v $@

# One HLS run per reusable engine; the target lists the RTL they produced.
$(ODIR)/esp/%/reusable/06_verilog.txt: $(ODIR)/esp/%/reusable/engines.tsv $(SCRIPTS_DIR)/ll_to_verilog_esp_version.sh
	@rm -f $@.tmp
	while read -r name rest; do \
	  $(SCRIPTS_DIR)/ll_to_verilog_esp_version.sh $(@D)/engines/$$name/05_hw_acc.ll forward_kernel $(ESP_HLS_OPTIONS) || exit 1; \
	  echo engines/$$name/bambu_syn/forward_kernel.v >> $@.tmp; \
	done < $<
	mv $@.tmp $@

# Preserve inputs to validation/deployment rather than deleting intermediates.
.PRECIOUS: $(LCS_OUTPUTS) $(LCS_REUSABLE_OUTPUTS) $(ODIR)/esp/%/testdata.h $(ODIR)/esp/%/06_kernel_riscv.o $(ODIR)/esp/%/cpu-baseline/06_kernel_riscv.o

# The binary stage: the executable and the flat binary come from one link, redone on every request (see above).
$(ODIR)/esp/%/07_kernel.riscv $(ODIR)/esp/%/07_kernel.bin: $(ODIR)/esp/%/06_kernel_riscv.o esp-always
	$(SCRIPTS_DIR)/link_esp_app.sh $< $(@D)/07_kernel.riscv
