"""Flow configuration dataclass and target resolution for sb-cli.

A build target is described by three orthogonal axes rather than a single
opaque name:

* **flow** — how the MLIR is optimized (baseline, optimized, transformed)
* **backend** — what consumes the LLVM IR (bambu, cpu, esp)
* **stage** — how far down the compilation path to go (llvm, object, binary,
  verilog, simulation, gds)

`resolve_target` turns a triple into the Makefile TARGET path, which mirrors
the directory layout the mkinc rules already use (`<backend>/<flow>/<artifact>`).
Not every backend reaches every stage; a pair with no entry in
`_TARGET_TEMPLATES` is rejected rather than silently falling back.

**builder** is a fourth axis, and orthogonal to those three: it selects which
build script the experiment is scaffolded with, not what is built. It is not
part of `resolve_target`, whose result is a Makefile path.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field

from sb_cli.recipes import NONE_RECIPE, Recipe
from sb_cli.schedules import SIMPLE_SCHEDULE

FLOWS: tuple[str, ...] = ("baseline", "optimized", "transformed")

# What consumes the LLVM IR. "bambu" synthesizes it; "cpu" links it into a native
# executable and runs it; "esp" compiles it for the Ariane RISC-V core an ESP SoC
# is built around. "gpu" is still reserved.
BACKENDS: tuple[str, ...] = ("bambu", "cpu", "esp")

# Ordered by depth, which is also the order `_supported_stages` reports them in.
# "object" and "binary" are the two compile-and-link stages the cpu/esp backends
# add; the rest are Bambu's.
STAGES: tuple[str, ...] = (
    "llvm",
    "object",
    "binary",
    "verilog",
    "simulation",
    "gds",
)

# How the esp backend maps the kernel to hardware. "single-kernel" generates one
# accelerator for the whole kernel; "reusable" generates one run-time-configurable
# engine per operator family and a host that invokes them. See docs/ESPFlow.md.
# There is no default: --backend esp requires --esp_mode.
ESP_MODES: tuple[str, ...] = ("single-kernel", "reusable")

# Tile schedule of the esp backend, in either mode. Not selecting one leaves the
# choice to scripts/tosa_to_lcs.sh, the one place its default is written.
ESP_SCHEDULES: tuple[str, ...] = ("overlap", "serial-tasks")

# The compiler options sb-cli init accepts for the esp backend, as
# (sb-cli option, scripts/tosa_to_lcs.sh option, mode it belongs to, help).
# The mode is None for an option of both modes. sb-cli writes the given ones
# into the experiment's Makefile; an option not given is not passed, so its
# default is the compiler's. --esp_schedule and --esp_transform_file are
# handled apart (choices, and a path the Makefile depends on).
ESP_OPTIONS: tuple[tuple[str, str, str | None, str], ...] = (
    ("esp_plm_bytes", "plm-bytes", None, "local tile memory budget in bytes (default 327680)"),
    ("esp_reuse_bytes", "reuse-bytes", None, "part of the budget for data reused across tiles (default 262144)"),
    ("esp_compute_lanes", "compute-lanes", "single-kernel", "FP32 multiply-add units (default 64)"),
    ("esp_tile_sizes", "tile-sizes", "single-kernel",
     "tile sizes instead of the search, as tile_sizes.txt reports them, e.g. '[[4, 5, 10], [4, 5]]'"),
    ("esp_dma_request_cycles", "request-cycles", "single-kernel", "cost of one DMA request, ranks tiles (default 64)"),
    ("esp_dma_word_cycles", "word-cycles", "single-kernel", "cost of one DMA word, ranks tiles (default 1)"),
    ("esp_gemm_lanes", "gemm-lanes", "reusable",
     "multiply-add units of the GEMM engine (default 16 with a convolution, else 64)"),
    ("esp_conv_lanes", "conv-lanes", "reusable", "multiply-add units of the convolution engine (default 64)"),
    ("esp_add_lanes", "add-lanes", "reusable", "adders of the addition engine (default 4)"),
    ("esp_gemm_tile_sizes", "gemm-tile-sizes", "reusable", "GEMM engine tile '[[M, N, K]]'"),
    ("esp_conv_tile_sizes", "conv-tile-sizes", "reusable", "convolution engine tile '[[1, M, N, K]]'"),
    ("esp_add_tile_sizes", "add-tile-sizes", "reusable", "addition engine tile '[[1, C]]'"),
)
# Flags: given means "true".
ESP_FLAGS: tuple[tuple[str, str, str, str], ...] = (
    ("esp_profile", "profile", "single-kernel",
     "profiling counters in the host and the CPU baseline (the hardware does not change)"),
    ("esp_fold_conv_affine", "fold-conv-affine", "reusable",
     "fold per-channel constants after a convolution (batch normalization) into it; reassociates FP32"),
)

# Build script scaffolded into the experiment. "make" is the generated Makefile
# that chains the scripts/ wrappers and finishes in OpenROAD-flow-scripts;
# "siliconcompiler" additionally writes sc_flow.py, which drives the same tools
# as one SiliconCompiler job. It is not a `backend` value: SiliconCompiler still
# has Bambu consume the LLVM IR, so the two axes are independent.
BUILDERS: tuple[str, ...] = ("make", "siliconcompiler")

# Devices scripts/ll_to_verilog.sh writes OpenROAD scripts for. Every other
# device reaches verilog and simulation but has no synthesis path in this repo:
# scripts/to_copy/ carries no other PDK, and there is no Vivado here. Kept in
# sync with the `case "$BAMBU_DEVICE"` near the end of that script.
_OPENROAD_DEVICES: tuple[str, ...] = (
    "asap7-BC",
    "asap7-TC",
    "asap7-WC",
    "nangate45",
)

# Default Bambu top function name. It is also baked into ll_to_verilog.sh and
# the soda_to_llvm_*.sh scripts, so it is a default here rather than a knob.
DEFAULT_TOP_FNAME = "forward_kernel"

# Makefile TARGET path per (backend, stage). The $(ODIR) prefix is not expanded
# here; it is substituted literally into the Makefile template, where ODIR is
# defined. Only the gds path uses {platform} and {top_fname}.
_TARGET_TEMPLATES: dict[tuple[str, str], str] = {
    ("bambu", "llvm"): "$(ODIR)/05_llvm_{flow}.ll",
    ("bambu", "verilog"): "$(ODIR)/bambu/{flow}/06_verilog.v",
    ("bambu", "simulation"): "$(ODIR)/bambu/{flow}/07_results.txt",
    ("bambu", "gds"): (
        "$(ODIR)/bambu/{flow}/HLS_output/Synthesis/bash_flow"
        "/openroad/results/{platform}/{top_fname}/base/6_final.gds"
    ),
    # cpu: link the IR into a host executable and run it. "simulation" keeps the
    # meaning it has for bambu -- run the thing and capture what it printed.
    ("cpu", "llvm"): "$(ODIR)/05_llvm_{flow}.ll",
    ("cpu", "binary"): "$(ODIR)/cpu/{flow}/06_kernel",
    ("cpu", "simulation"): "$(ODIR)/cpu/{flow}/07_results.txt",
    # esp: "llvm" is the kernel as a load/compute/store accelerator for Bambu and
    # the host code that drives it, from tosa_to_lcs.sh. The other stages
    # cross-compile for the SoC's RISC-V core. "object" is as far as this
    # container can go -- the final link needs an ESP checkout, see ll_to_riscv.sh.
    ("esp", "llvm"): "$(ODIR)/esp/{flow}/05_kernel_riscv.ll $(ODIR)/esp/{flow}/05_hw_acc.ll",
    ("esp", "object"): "$(ODIR)/esp/{flow}/06_kernel_riscv.o $(ODIR)/esp/{flow}/06_verilog.v",
    ("esp", "binary"): "$(ODIR)/esp/{flow}/07_kernel.riscv $(ODIR)/esp/{flow}/07_kernel.bin",
    ("esp", "verilog"): "$(ODIR)/esp/{flow}/06_verilog.v",
}

# TARGET path per stage for the esp backend in reusable mode. The engines of a
# program are only known once it is lowered, so "llvm" names the host and the
# plan that lists them, and "verilog" the list of the RTL files Bambu wrote.
# There is no "object": scripts/ll_to_riscv.sh stages a single-kernel application.
_ESP_REUSABLE_TARGET_TEMPLATES: dict[str, str] = {
    # Everything the stage produces for the host is requested, so that a missing file is made again; the
    # engines are listed in engines.tsv, which the verilog stage reads.
    "llvm": " ".join(
        "$(ODIR)/esp/{flow}/reusable/" + name
        for name in ("host.ll", "graph.json", "parameters.bin", "host-riscv.o", "native.so")
    ),
    "verilog": "$(ODIR)/esp/{flow}/reusable/06_verilog.txt",
}


def _target_template(backend: str, stage: str, esp_mode: str | None) -> str | None:
    """Return the TARGET template of a (backend, stage) pair, or None if it has none."""
    if backend == "esp" and esp_mode == "reusable":
        return _ESP_REUSABLE_TARGET_TEMPLATES.get(stage)
    return _TARGET_TEMPLATES.get((backend, stage))


def gds_platform(device: str) -> str:
    """Return the OpenROAD PDK directory name for a Bambu device.

    Bambu device names may carry a corner suffix (`asap7-BC`) that the OpenROAD
    results directory does not use, so the suffix is stripped.

    Args:
        device: Bambu device name, e.g. `nangate45` or `asap7-BC`.

    Returns:
        The bare PDK name used as a path component under `openroad/results/`.
    """
    return device.split("-")[0]


def _supported_stages(backend: str, esp_mode: str | None = None) -> list[str]:
    """Return the stages `backend` has a target template for, in STAGES order."""
    return [s for s in STAGES if _target_template(backend, s, esp_mode) is not None]


def resolve_target(
    flow: str,
    backend: str,
    stage: str,
    *,
    device: str,
    top_fname: str = DEFAULT_TOP_FNAME,
    esp_mode: str | None = None,
) -> str:
    """Return the Makefile TARGET path for a (flow, backend, stage) triple.

    Args:
        flow: One of FLOWS.
        backend: One of BACKENDS.
        stage: One of STAGES.
        device: Bambu device name, used to derive the gds PDK directory.
        top_fname: Bambu top function name, used in the gds path.
        esp_mode: One of ESP_MODES. Required by the esp backend, ignored by
            the others.

    Returns:
        The TARGET path, with `$(ODIR)` left unexpanded.

    Raises:
        ValueError: If an axis value is unknown, if the esp backend has no
            mode, or if the backend does not support the requested stage.
    """
    if flow not in FLOWS:
        raise ValueError(f"Unknown flow: '{flow}'. Choose from {list(FLOWS)}")
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend: '{backend}'. Choose from {list(BACKENDS)}")
    if stage not in STAGES:
        raise ValueError(f"Unknown stage: '{stage}'. Choose from {list(STAGES)}")
    if backend == "esp" and esp_mode is None:
        raise ValueError(f"--backend esp needs --esp_mode, one of {list(ESP_MODES)}")
    if esp_mode is not None and esp_mode not in ESP_MODES:
        raise ValueError(
            f"Unknown esp mode: '{esp_mode}'. Choose from {list(ESP_MODES)}"
        )

    template = _target_template(backend, stage, esp_mode)
    if template is None and backend == "esp":
        raise ValueError(
            f"Backend 'esp' in {esp_mode} mode does not support stage '{stage}'. "
            f"Supported stages: {_supported_stages(backend, esp_mode)}"
        )
    if template is None:
        raise ValueError(
            f"Backend '{backend}' does not support stage '{stage}'. "
            f"Supported stages for '{backend}': {_supported_stages(backend)}"
        )
    return template.format(
        flow=flow, platform=gds_platform(device), top_fname=top_fname
    )


@dataclass
class ExperimentConfig:
    """All parameters for a single hardware synthesis experiment."""

    benchmark_name: str | None
    dataset: str
    dtype: str
    device: str
    clock_period: float
    memory_policy: str
    flow: str
    backend: str
    stage: str
    instrumentation: str = NONE_RECIPE  # recipe name; "none" = no instrumentation
    builder: str = "make"  # one of BUILDERS; "make" scaffolds the Makefile only
    default_ts: str = SIMPLE_SCHEDULE
    esp_mode: str | None = None  # one of ESP_MODES; required by the esp backend only
    esp_schedule: str | None = None  # one of ESP_SCHEDULES; None = the script's default
    # Values of ESP_OPTIONS and ESP_FLAGS by sb-cli option name; only those given.
    esp_options: dict[str, object] = field(default_factory=dict)
    esp_transform_file: str | None = None  # None = scripts/lcs/transform.mlir

    @property
    def target_name(self) -> str:
        """Return the human-readable target triple, e.g. `bambu/baseline/verilog`."""
        return f"{self.backend}/{self.flow}/{self.stage}"

    def target_path(self) -> str:
        """Return the Makefile TARGET path for this config."""
        return resolve_target(
            self.flow,
            self.backend,
            self.stage,
            device=self.device,
            esp_mode=self.esp_mode,
        )

# TODO: adjust to pick a path such as xilinx tools mounted in the container
def stage_targets_block(
    flow: str,
    backend: str,
    *,
    device: str,
    top_fname: str = DEFAULT_TOP_FNAME,
    esp_mode: str | None = None,
) -> str:
    """Render `.PHONY` stage aliases for every stage `backend` can reach.

    `make simulation` and `make gds` then name the same artifacts TARGET would,
    so a driver script never has to re-spell them -- the paths come from
    `_TARGET_TEMPLATES`, the same source TARGET itself is resolved from.

    Only the stages the backend actually supports get an alias, so a cpu or esp
    experiment carries no `gds:` line pointing at a path it can never build.

    Returns:
        The Makefile fragment, with `$(ODIR)` left unexpanded.
    """
    stages = _supported_stages(backend, esp_mode)
    lines = [f".PHONY: all {' '.join(stages)}", ""]
    for stage in stages:
        if stage == "gds" and device not in _OPENROAD_DEVICES:
            # The path would resolve to a PDK directory OpenROAD never creates,
            # so make would report a missing rule for a 100-character artifact.
            # Say why instead.
            lines.append(
                f"gds:\n"
                f"\t@echo 'No synthesis path for device {device}: only "
                f"{', '.join(_OPENROAD_DEVICES)} get OpenROAD scripts.' >&2; exit 1"
            )
            continue
        path = resolve_target(
            flow,
            backend,
            stage,
            device=device,
            top_fname=top_fname,
            esp_mode=esp_mode,
        )
        lines.append(f"{stage}: {path}")
    return "\n".join(lines) + "\n"


def check_esp_options(config: ExperimentConfig) -> None:
    """Reject esp options that do not fit the backend or the mode.

    This is the one place the combinations are checked: the scripts below
    sb-cli trust what they are given.

    Raises:
        ValueError: With the option at fault and why.
    """
    given = [name for name, value in config.esp_options.items() if value not in (None, False)]
    if config.backend != "esp":
        if config.esp_mode or config.esp_schedule or config.esp_transform_file or given:
            raise ValueError("--esp_mode, --esp_schedule and the other --esp_* options need --backend esp")
        return
    if config.esp_mode is None:
        raise ValueError(f"--backend esp needs --esp_mode, one of {list(ESP_MODES)}")
    modes = {name: mode for name, _, mode, _ in (*ESP_OPTIONS, *ESP_FLAGS)}
    for name in given:
        if name not in modes:
            raise ValueError(f"Unknown esp option: --{name}")
        if modes[name] not in (None, config.esp_mode):
            raise ValueError(
                f"--{name} is a {modes[name]} option; this experiment is {config.esp_mode}"
            )


def esp_options_block(config: ExperimentConfig, *, transform_file: str | None) -> str:
    """Render the Makefile lines that fix the esp backend's options.

    The values are written as they were given to sb-cli init. `override` makes
    them immune to the environment and to the make command line: another value
    is another experiment. Empty for the other backends.

    Args:
        config: The experiment, already checked by check_esp_options.
        transform_file: Absolute path of --esp_transform_file, or None for the
            library in scripts/lcs.
    """
    if config.backend != "esp":
        return ""

    def word(value: object) -> str:
        return shlex.quote(str(value)).replace("$", "$$")

    lowering = ["--mode", config.esp_mode]
    if config.esp_schedule:
        lowering += ["--schedule", config.esp_schedule]
    for name, option, _, _ in ESP_OPTIONS:
        if config.esp_options.get(name) is not None:
            lowering += [f"--{option}", word(config.esp_options[name])]
    for name, option, _, _ in ESP_FLAGS:
        if config.esp_options.get(name):
            lowering += [f"--{option}", "true"]
    transform = word(transform_file) if transform_file else "$(SCRIPTS_DIR)/lcs/transform.mlir"
    return (
        "# Options of the esp backend, fixed by sb-cli init (docs/ESPFlow.md). Neither the\n"
        "# environment nor the make command line changes them: another value is another experiment.\n"
        f"override ESP_LOWERING_OPTIONS := {' '.join(lowering)}\n"
        f"override ESP_TRANSFORM_FILE := {transform}\n"
        f"override ESP_HLS_OPTIONS := --device {word(config.device)} --clock-period {word(config.clock_period)}\n"
    )


def ip_integration_block(recipe: Recipe | None) -> str:
    """Render the Bambu IP-integration Makefile block for a recipe.

    Returns an empty string for ``None`` (the ``none`` recipe), so a
    non-instrumented experiment's Makefile carries no IP wiring. Otherwise it
    emits the ``BAMBU_IP_INTEGRATION`` / ``IP_*`` / ``EXTRA_VERILOG_DEPS``
    variables consumed by ``scripts/mkinc/llvm_to_verilog.mk`` and
    ``scripts/ll_to_verilog.sh``, referencing the IP files copied into the
    experiment's ``IPs/`` directory. Paths use ``$(IPDIR)`` so the block is
    relocatable with the experiment folder.

    A recipe that carries no ``IPs/`` at all -- ``esp`` is one; it only swaps a
    pass into the schedule -- gets an empty string too. Emitting
    ``BAMBU_IP_INTEGRATION=true`` with every ``IP_*`` empty would make
    ``ll_to_verilog.sh`` abort on the first unset variable.
    """
    if recipe is None:
        return ""
    if not (
        recipe.verilog_inputs
        or recipe.c_excludes
        or recipe.module_lib
        or recipe.constraints
    ):
        return ""

    # Comma-separated lists (full paths, per llvm_to_verilog.mk convention).
    verilog = ",".join(f"$(IPDIR)/{p.name}" for p in recipe.verilog_inputs)
    c_exclude = ",".join(f"$(IPDIR)/{p.name}" for p in recipe.c_excludes)
    module_lib = "$(IPDIR)/module_lib.xml" if recipe.module_lib else ""
    constraints = "$(IPDIR)/constraints_STD.xml" if recipe.constraints else ""

    return (
        f"# IP integration flow (instrumentation recipe: {recipe.name})\n"
        "EXP_CWD:=$(CURDIR)\n"
        "IPDIR=$(EXP_CWD)/IPs\n"
        "BAMBU_IP_INTEGRATION=true\n"
        "# Comma-separated lists of files, with full paths.\n"
        f"IP_C_EXCLUDE={c_exclude}\n"
        f"IP_VERILOG_INPUTS={verilog}\n"
        f"IP_MODULE_LIB={module_lib}\n"
        f"IP_CONSTRAINTS={constraints}\n"
        "# Space-separated list for Makefile dependencies.\n"
        "IP_INTEGRATION_FILES := \\\n"
        "  $(IP_C_EXCLUDE) \\\n"
        "  $(IP_VERILOG_INPUTS) \\\n"
        "  $(IP_MODULE_LIB) \\\n"
        "  $(IP_CONSTRAINTS)\n"
        "EXTRA_VERILOG_DEPS := $(IP_INTEGRATION_FILES)\n"
    )
