"""Tests for sb-cli: init, fork, and collect commands.

Uses pytest tmp_path fixtures — no real synthesis runs or torch-mlir required.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_base_dir(tmp_path: Path) -> Path:
    """Set up a minimal base directory structure for testing."""
    (tmp_path / "experiments").mkdir()
    return tmp_path


def _run_scaffold(
    tmp_path: Path,
    output_dir: str | None = "test_exp",
    benchmark_name: str | None = None,
    dataset: str = "MINI",
    dtype: str = "float32",
    device: str = "nangate45",
    clock_period: float = 5.0,
    memory_policy: str = "",
    flow: str = "baseline",
    backend: str = "bambu",
    stage: str = "verilog",
    instrumentation: str = "none",
    builder: str = "make",
    default_ts: str = "simple",
    esp_mode: str | None = None,
    esp_schedule: str | None = None,
    esp_options: dict[str, object] | None = None,
    esp_transform_file: str | None = None,
) -> Path:
    """Run scaffold() with given args and return the experiment dir.

    The esp backend requires a mode; it defaults to single-kernel here.
    """
    if backend == "esp" and esp_mode is None:
        esp_mode = "single-kernel"
    from sb_cli.flow import ExperimentConfig
    from sb_cli.init import scaffold

    config = ExperimentConfig(
        benchmark_name=benchmark_name,
        dataset=dataset,
        dtype=dtype,
        device=device,
        clock_period=clock_period,
        memory_policy=memory_policy,
        flow=flow,
        backend=backend,
        stage=stage,
        instrumentation=instrumentation,
        builder=builder,
        default_ts=default_ts,
        esp_mode=esp_mode,
        esp_schedule=esp_schedule,
        esp_options=esp_options or {},
        esp_transform_file=esp_transform_file,
    )
    return scaffold(config, output_dir, tmp_path)


def _stand_in_plugin(exp_dir: Path) -> Path:
    """Create empty files where the two plugin libraries would be; return the first."""
    lib = exp_dir / "stand-in-plugin"
    lib.mkdir(exist_ok=True)
    for name in ("SODAPlugin.so", "SODATosaPlugin.so"):
        (lib / name).touch()
    return lib / "SODAPlugin.so"


_PLUGIN_VARIABLES = ("MLIR_PLUGIN_PATH", "SODAP_TOSA_PLUGIN", "SODAP_LIB_DIR")
_LCS_SIBLINGS = ("05_kernel_riscv.ll", "05_cpu_baseline.ll", "architecture.xml", "argument_order.txt",
                 "host.mlir", "outlined.mlir", "layout.txt", "05_hw_acc.ll", "host.ll", "graph.json",
                 "engines.tsv", "compilation.json", "parameters.bin", "host-riscv.o", "native.so")
_LCS_OUTPUT = {
    "single-kernel": "output/esp/baseline/05_hw_acc.ll",
    "reusable": "output/esp/baseline/reusable/host.ll",
}


def _private_scripts(tmp_path: Path) -> Path:
    """A copy of scripts/ with stand-in plugins where the Make fragment looks by default.

    The fragment resolves the default plugin relative to SCRIPTS_DIR, so a copy
    gives the tests a default location they may create and re-date files in.
    """
    from benches import REPO_ROOT

    root = tmp_path / "checkout"
    shutil.copytree(REPO_ROOT / "scripts", root / "scripts", symlinks=True)
    lib = root / "build" / "plugin" / "lib"
    lib.mkdir(parents=True)
    for name in ("SODAPlugin.so", "SODATosaPlugin.so"):
        (lib / name).touch()
    return root / "scripts"


def _regenerated_when_newer(exp_dir: Path, output: str, dependency: Path, *args: str,
                            default_plugin: bool = False) -> tuple[bool, bool]:
    """Whether make would rerun the lowering with `dependency` older, then newer, than the outputs.

    The outputs are created empty; the TOSA input is declared old (-o), so only
    the dependency can make the outputs stale.
    """
    target = exp_dir / output
    target.parent.mkdir(parents=True, exist_ok=True)
    for sibling in _LCS_SIBLINGS:
        (target.parent / sibling).touch()
    old = ["-o", "output/01_tosa.mlir"]
    now = target.stat().st_mtime
    os.utime(dependency, (now - 100, now - 100))
    fresh = _make_dry_run(exp_dir, *old, output, *args, default_plugin=default_plugin)
    os.utime(dependency, (now + 100, now + 100))
    stale = _make_dry_run(exp_dir, *old, output, *args, default_plugin=default_plugin)
    return "tosa_to_lcs.sh" in fresh, "tosa_to_lcs.sh" in stale


def _make_dry_run(exp_dir: Path, *args: str, env: dict[str, str] | None = None,
                  default_plugin: bool = False) -> str:
    """Return what `make -n` would run in a scaffolded experiment.

    Nothing is built: make only prints the recipes, so this needs neither the
    plugin nor torch-mlir. The plugin libraries are prerequisites of the lowering,
    so two empty stand-ins take their place unless the caller names a plugin or
    asks for the default resolution (`default_plugin`). An LCS_* variable or a
    plugin variable of the calling shell would become a Make variable, so the
    environment is cleaned of them first.
    """
    clean = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("LCS_") and k not in _PLUGIN_VARIABLES
    }
    clean.update(env or {})
    if default_plugin:
        pass
    elif not any(a.startswith("MLIR_PLUGIN_PATH=") for a in args):
        args = (*args, f"MLIR_PLUGIN_PATH={_stand_in_plugin(exp_dir)}")
    result = subprocess.run(
        ["make", "-n", *args],
        cwd=exp_dir,
        env=clean,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout


def _lowering_command(dry_run: str) -> list[str]:
    """Return the one tosa_to_lcs.sh command of a `make -n` output, as the shell splits it."""
    lines = [line for line in dry_run.splitlines() if "tosa_to_lcs.sh" in line]
    assert len(lines) == 1, dry_run
    assert not lines[0].lstrip().startswith("LCS_"), lines[0]
    return shlex.split(lines[0])


def _load_sc_flow(exp_dir: Path) -> dict:
    """Execute a generated sc_flow.py and return its module namespace.

    The script's module body is only constants and function definitions -- main()
    runs under ``if __name__ == "__main__"`` -- so loading it is how a single
    function of it can be exercised. Its imports are real, though: siliconcompiler
    lives outside the default pixi environment, hence the `sc` marker on every
    caller and this second guard for a run that ignores markers.
    """
    pytest.importorskip("siliconcompiler")
    path = exp_dir / "sc_flow.py"
    namespace: dict = {"__name__": "sc_flow", "__file__": str(path)}
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    return namespace


# ---------------------------------------------------------------------------
# Target resolution: flow x backend x stage
# ---------------------------------------------------------------------------


_GDS_TAIL = "HLS_output/Synthesis/bash_flow/openroad/results/nangate45"


class TestResolveTarget:
    @pytest.mark.parametrize("flow", ["baseline", "optimized", "transformed"])
    @pytest.mark.parametrize(
        ("stage", "expected"),
        [
            ("llvm", "$(ODIR)/05_llvm_{flow}.ll"),
            ("verilog", "$(ODIR)/bambu/{flow}/06_verilog.v"),
            ("simulation", "$(ODIR)/bambu/{flow}/07_results.txt"),
            (
                "gds",
                "$(ODIR)/bambu/{flow}/"
                + _GDS_TAIL
                + "/forward_kernel/base/6_final.gds",
            ),
        ],
    )
    def test_every_flow_stage_pair(self, flow: str, stage: str, expected: str) -> None:
        """All 12 (flow, stage) combinations resolve to the mkinc rule paths."""
        from sb_cli.flow import resolve_target

        got = resolve_target(flow, "bambu", stage, device="nangate45")
        assert got == expected.format(flow=flow)

    def test_gds_platform_strips_corner_suffix(self) -> None:
        """Bambu corner suffixes are not part of the OpenROAD results path."""
        from sb_cli.flow import gds_platform

        assert gds_platform("asap7-BC") == "asap7"
        assert gds_platform("nangate45") == "nangate45"

    def test_gds_path_uses_device_platform(self) -> None:
        """The gds target follows --device rather than hardcoding nangate45."""
        from sb_cli.flow import resolve_target

        got = resolve_target("baseline", "bambu", "gds", device="asap7-BC")
        assert "/openroad/results/asap7/" in got

    @pytest.mark.parametrize(
        ("flow", "backend", "stage"),
        [
            ("nonsense", "bambu", "verilog"),
            ("baseline", "nonsense", "verilog"),
            ("baseline", "bambu", "nonsense"),
        ],
    )
    def test_unknown_axis_value_raises(
        self, flow: str, backend: str, stage: str
    ) -> None:
        """An unknown value on any axis is rejected with the legal choices."""
        from sb_cli.flow import resolve_target

        with pytest.raises(ValueError, match="nonsense"):
            resolve_target(flow, backend, stage, device="nangate45")

    def test_removed_target_flag_errors(self, capsys: pytest.CaptureFixture) -> None:
        """The removed --target flag fails loudly and names its replacements."""
        import sys
        from unittest.mock import patch

        from sb_cli.__main__ import main

        argv = ["sb-cli", "init", "--output_dir", "x", "--target", "transformed"]
        with patch.object(sys, "argv", argv), pytest.raises(SystemExit) as exc:
            main()

        assert exc.value.code != 0
        err = capsys.readouterr().err
        assert "--flow" in err and "--stage" in err

    @pytest.mark.parametrize(
        ("backend", "stage"),
        [
            ("cpu", "gds"),
            ("cpu", "verilog"),
            ("cpu", "object"),
            ("esp", "gds"),
            ("esp", "simulation"),
            ("bambu", "binary"),
        ],
    )
    def test_unsupported_pair_raises(self, backend: str, stage: str) -> None:
        """A legal backend with no template for a legal stage is rejected.

        Not every backend reaches every stage -- the cpu backend has no RTL and
        the esp backend never runs here -- and the error has to name what the
        backend does support rather than fail somewhere in make.
        """
        from sb_cli.flow import _supported_stages, resolve_target

        mode = "single-kernel" if backend == "esp" else None
        with pytest.raises(ValueError, match=f"does not support stage '{stage}'"):
            resolve_target("baseline", backend, stage, device="nangate45", esp_mode=mode)

        assert stage not in _supported_stages(backend, mode)

    def test_esp_needs_a_mode(self) -> None:
        """The esp backend has no default mode."""
        from sb_cli.flow import resolve_target

        with pytest.raises(ValueError, match="needs --esp_mode"):
            resolve_target("baseline", "esp", "llvm", device="nangate45")


# ---------------------------------------------------------------------------
# The cpu and esp backends
# ---------------------------------------------------------------------------


class TestCpuAndEspBackends:
    @pytest.mark.parametrize("flow", ["baseline", "optimized", "transformed"])
    @pytest.mark.parametrize(
        ("backend", "stage", "expected"),
        [
            ("cpu", "llvm", "$(ODIR)/05_llvm_{flow}.ll"),
            ("cpu", "binary", "$(ODIR)/cpu/{flow}/06_kernel"),
            ("cpu", "simulation", "$(ODIR)/cpu/{flow}/07_results.txt"),
            ("esp", "llvm", "$(ODIR)/esp/{flow}/05_kernel_riscv.ll $(ODIR)/esp/{flow}/05_hw_acc.ll"),
            ("esp", "object", "$(ODIR)/esp/{flow}/06_kernel_riscv.o $(ODIR)/esp/{flow}/06_verilog.v"),
            ("esp", "binary", "$(ODIR)/esp/{flow}/07_kernel.riscv $(ODIR)/esp/{flow}/07_kernel.bin"),
            ("esp", "verilog", "$(ODIR)/esp/{flow}/06_verilog.v"),
        ],
    )
    def test_target_paths(
        self, flow: str, backend: str, stage: str, expected: str
    ) -> None:
        """Each cpu/esp target resolves to the path its mkinc rule builds."""
        from sb_cli.flow import resolve_target

        mode = "single-kernel" if backend == "esp" else None
        got = resolve_target(flow, backend, stage, device="nangate45", esp_mode=mode)
        assert got == expected.format(flow=flow)

    def test_esp_backend_selects_generated_lcs(self, tmp_path: Path) -> None:
        """The generated ESP path must not silently select the legacy FFN pass."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="esp_exp",
            backend="esp",
            flow="transformed",
            stage="object",
        )

        schedule = (exp_dir / "transform.mlir").read_text()
        assert "sodap-linalg-batch-matmul-to-esp" not in schedule
        assert "TARGET=$(ODIR)/esp/transformed/06_kernel_riscv.o $(ODIR)/esp/transformed/06_verilog.v" in (exp_dir / "Makefile").read_text()

    def test_explicit_instrumentation_overrides_the_esp_default(
        self, tmp_path: Path
    ) -> None:
        """An --instrumentation the user asked for wins over the backend default."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="esp_hw",
            backend="esp",
            flow="transformed",
            stage="object",
            instrumentation="hw-counters",
        )

        schedule = (exp_dir / "transform.mlir").read_text()
        assert "sodap-linalg-batch-matmul-to-esp" not in schedule
        assert (exp_dir / "IPs").is_dir()

    def test_cpu_backend_keeps_the_noop_schedule(self, tmp_path: Path) -> None:
        """Only --backend esp implies the ESP schedule; cpu is asked explicitly."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="cpu_exp",
            backend="cpu",
            flow="transformed",
            stage="simulation",
        )

        assert (
            "sodap-linalg-batch-matmul-to-esp"
            not in (exp_dir / "transform.mlir").read_text()
        )

    def test_esp_recipe_is_discoverable(self) -> None:
        """The recipe is a directory, so it needs no registration -- check that."""
        from sb_cli.recipes import available_recipes, resolve_recipe

        assert "esp" in available_recipes()
        recipe = resolve_recipe("esp")
        assert recipe is not None
        assert not recipe.ip_dir.is_dir()

    def test_esp_recipe_emits_no_bambu_ip_block(self) -> None:
        """A schedule-only recipe must not turn on Bambu IP integration.

        ll_to_verilog.sh aborts on the first unset IP_* variable, so emitting the
        block with every entry empty would break an unrelated Bambu build.
        """
        from sb_cli.flow import ip_integration_block
        from sb_cli.recipes import resolve_recipe

        assert ip_integration_block(resolve_recipe("esp")) == ""
        assert ip_integration_block(resolve_recipe("hw-counters")) != ""

    def test_makefile_includes_the_backend_rules(self, tmp_path: Path) -> None:
        """Every experiment carries the cpu/esp rules, as it does the gds ones.

        They only define rules, so including them unconditionally costs a Bambu
        experiment nothing and keeps one Makefile able to build any backend.
        """
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="mk_exp")

        makefile = (exp_dir / "Makefile").read_text()
        assert "mkinc/ll_to_binary.mk" in makefile
        assert "mkinc/ll_to_riscv.mk" in makefile

    def test_makefile_names_the_esp_application_after_the_experiment(
        self, tmp_path: Path
    ) -> None:
        """The staged baremetal app takes the experiment's name, not a timestamp."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="named_exp")

        assert "ESP_APP_NAME?=named_exp" in (exp_dir / "Makefile").read_text()


# ---------------------------------------------------------------------------
# The esp backend: modes, schedules, and the options make passes on
# ---------------------------------------------------------------------------

_needs_make = pytest.mark.skipif(shutil.which("make") is None, reason="needs make")


class TestEspModes:
    @pytest.mark.parametrize("flow", ["baseline", "optimized", "transformed"])
    @pytest.mark.parametrize(
        ("stage", "expected"),
        [
            (
                "llvm",
                " ".join(
                    "$(ODIR)/esp/{flow}/reusable/" + name
                    for name in ("host.ll", "graph.json", "parameters.bin", "host-riscv.o", "native.so")
                ),
            ),
            ("verilog", "$(ODIR)/esp/{flow}/reusable/06_verilog.txt"),
        ],
    )
    def test_reusable_target_paths(self, flow: str, stage: str, expected: str) -> None:
        """Each reusable-mode target resolves to the path its mkinc rule builds."""
        from sb_cli.flow import resolve_target

        got = resolve_target(
            flow, "esp", stage, device="nangate45", esp_mode="reusable"
        )
        assert got == expected.format(flow=flow)

    @pytest.mark.parametrize("stage", ["object", "binary", "simulation", "gds"])
    def test_reusable_mode_rejects_other_stages(self, stage: str) -> None:
        """The reusable mode stops at verilog, and the error says so."""
        from sb_cli.flow import _supported_stages, resolve_target

        with pytest.raises(ValueError, match="in reusable mode does not support"):
            resolve_target(
                "baseline", "esp", stage, device="nangate45", esp_mode="reusable"
            )

        assert _supported_stages("esp", "reusable") == ["llvm", "verilog"]

    def test_unknown_mode_raises(self) -> None:
        from sb_cli.flow import resolve_target

        with pytest.raises(ValueError, match="Unknown esp mode"):
            resolve_target(
                "baseline", "esp", "llvm", device="nangate45", esp_mode="network"
            )

    def test_mode_only_changes_the_esp_backend(self) -> None:
        """The other backends resolve to the same path whatever the mode says."""
        from sb_cli.flow import resolve_target

        for backend, stage in (("bambu", "verilog"), ("cpu", "binary")):
            assert resolve_target(
                "baseline", backend, stage, device="nangate45", esp_mode="reusable"
            ) == resolve_target("baseline", backend, stage, device="nangate45")

    @pytest.mark.parametrize(
        "kwargs",
        [{"esp_mode": "reusable"}, {"esp_schedule": "serial-tasks"}],
    )
    def test_esp_options_need_the_esp_backend(
        self, tmp_path: Path, kwargs: dict[str, str]
    ) -> None:
        """An esp option on another backend is a usage error, not a silent no-op."""
        base = _make_base_dir(tmp_path)

        with pytest.raises(ValueError, match="need --backend esp"):
            _run_scaffold(base, output_dir="not_esp", backend="bambu", **kwargs)

        assert not list((base / "experiments").iterdir())

    def test_esp_backend_requires_a_mode(self, tmp_path: Path) -> None:
        """--backend esp without --esp_mode is a usage error, and creates nothing."""
        from sb_cli.flow import ExperimentConfig
        from sb_cli.init import scaffold

        base = _make_base_dir(tmp_path)
        config = ExperimentConfig(
            benchmark_name=None, dataset="MINI", dtype="float32", device="nangate45",
            clock_period=5.0, memory_policy="", flow="baseline", backend="esp", stage="llvm",
        )
        with pytest.raises(ValueError, match="needs --esp_mode"):
            scaffold(config, "e", base)
        assert not list((base / "experiments").iterdir())

    @pytest.mark.parametrize(
        ("esp_mode", "option"),
        [
            ("reusable", "esp_profile"),
            ("reusable", "esp_tile_sizes"),
            ("reusable", "esp_compute_lanes"),
            ("single-kernel", "esp_gemm_lanes"),
            ("single-kernel", "esp_gemm_tile_sizes"),
            ("single-kernel", "esp_fold_conv_affine"),
        ],
    )
    def test_an_option_of_the_other_mode_is_rejected(
        self, tmp_path: Path, esp_mode: str, option: str
    ) -> None:
        """sb-cli is the one place that checks which option belongs to which mode."""
        base = _make_base_dir(tmp_path)
        with pytest.raises(ValueError, match=f"--{option} is a .* option; this experiment is {esp_mode}"):
            _run_scaffold(
                base, output_dir="e", backend="esp", stage="llvm", esp_mode=esp_mode,
                esp_options={option: True},
            )
        assert not list((base / "experiments").iterdir())

    def test_makefile_fixes_the_options(self, tmp_path: Path) -> None:
        """The options given to init are written into the Makefile, behind `override`."""
        base = _make_base_dir(tmp_path)
        default = _run_scaffold(base, output_dir="d", backend="esp", stage="llvm")
        serial = _run_scaffold(
            base, output_dir="s", backend="esp", stage="llvm", esp_schedule="serial-tasks",
            device="xc7vx485t-2ffg1761", clock_period=20.0,
        )

        default_mk = (default / "Makefile").read_text()
        assert "override ESP_LOWERING_OPTIONS := --mode single-kernel\n" in default_mk
        assert "override ESP_TRANSFORM_FILE := $(SCRIPTS_DIR)/lcs/transform.mlir\n" in default_mk
        serial_mk = (serial / "Makefile").read_text()
        assert "override ESP_LOWERING_OPTIONS := --mode single-kernel --schedule serial-tasks\n" in serial_mk
        assert "override ESP_HLS_OPTIONS := --device xc7vx485t-2ffg1761 --clock-period 20.0\n" in serial_mk

    def test_other_backends_carry_no_esp_options(self, tmp_path: Path) -> None:
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="b", backend="bambu")
        assert "ESP_LOWERING_OPTIONS" not in (exp_dir / "Makefile").read_text()

    @_needs_make
    @pytest.mark.parametrize(
        ("esp_mode", "directory", "targets"),
        [
            ("single-kernel", "output/esp/baseline", ["05_kernel_riscv.ll", "05_hw_acc.ll"]),
            (
                "reusable",
                "output/esp/baseline/reusable",
                ["host.ll", "graph.json", "parameters.bin", "host-riscv.o", "native.so"],
            ),
        ],
    )
    def test_make_passes_the_mode_as_an_option(
        self, tmp_path: Path, esp_mode: str, directory: str, targets: list[str]
    ) -> None:
        """make runs tosa_to_lcs.sh once, with the mode and the transform library as explicit options.

        With nothing else given to init it passes nothing else, so every other
        default is the script's own.
        """
        from benches import REPO_ROOT

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="e", backend="esp", stage="llvm", esp_mode=esp_mode
        )

        makefile = (exp_dir / "Makefile").read_text()
        target = " ".join(f"$(ODIR)/{directory[len('output/'):]}/{t}" for t in targets)
        assert f"TARGET={target}\n" in makefile

        command = _lowering_command(_make_dry_run(exp_dir))
        assert command[1:] == [
            "output/01_tosa.mlir", directory, "--mode", esp_mode,
            "--transform-file", str(REPO_ROOT / "scripts/lcs/transform.mlir"),
        ]

    @_needs_make
    def test_a_missing_plugin_is_an_error(self, tmp_path: Path) -> None:
        """The plugin is a real prerequisite: without it make stops and names it."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="e", backend="esp", stage="llvm")
        missing = exp_dir / "nowhere" / "SODAPlugin.so"

        result = subprocess.run(
            ["make", "-n", f"MLIR_PLUGIN_PATH={missing}"],
            cwd=exp_dir,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "SODAPlugin.so" in result.stderr

    @_needs_make
    @pytest.mark.parametrize(
        ("esp_mode", "output"),
        [
            ("single-kernel", "output/esp/baseline/05_hw_acc.ll"),
            ("reusable", "output/esp/baseline/reusable/host.ll"),
        ],
    )
    @pytest.mark.parametrize("library", ["SODAPlugin.so", "SODATosaPlugin.so"])
    def test_a_rebuilt_plugin_makes_the_hardware_stale(
        self, tmp_path: Path, esp_mode: str, output: str, library: str
    ) -> None:
        """Generated hardware older than either plugin library is regenerated.

        The TOSA input and the recorded options are declared old, so only the
        plugin can make the output stale.
        """
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="e", backend="esp", stage="llvm", esp_mode=esp_mode
        )
        plugin = _stand_in_plugin(exp_dir)
        fresh, stale = _regenerated_when_newer(
            exp_dir, output, plugin.parent / library, f"MLIR_PLUGIN_PATH={plugin}"
        )
        assert not fresh
        assert stale

    @_needs_make
    @pytest.mark.parametrize("esp_mode", ["single-kernel", "reusable"])
    @pytest.mark.parametrize("library", ["SODAPlugin.so", "SODATosaPlugin.so"])
    def test_the_default_plugins_are_prerequisites(
        self, tmp_path: Path, esp_mode: str, library: str
    ) -> None:
        """Without any plugin variable make depends on the plugins it will load.

        The default is build/plugin/lib beside SCRIPTS_DIR, so the test gives make
        a private copy of scripts/ and re-dates the stand-in libraries there.
        """
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="e", backend="esp", stage="llvm", esp_mode=esp_mode
        )
        scripts = _private_scripts(tmp_path)
        fresh, stale = _regenerated_when_newer(
            exp_dir, _LCS_OUTPUT[esp_mode], scripts.parent / "build/plugin/lib" / library,
            f"SCRIPTS_DIR={scripts}", default_plugin=True,
        )
        assert not fresh
        assert stale

    @_needs_make
    def test_a_missing_default_plugin_is_an_error(self, tmp_path: Path) -> None:
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="e", backend="esp", stage="llvm")
        scripts = _private_scripts(tmp_path)
        (scripts.parent / "build/plugin/lib/SODATosaPlugin.so").unlink()
        with pytest.raises(subprocess.CalledProcessError) as error:
            _make_dry_run(exp_dir, f"SCRIPTS_DIR={scripts}", default_plugin=True)
        assert "SODATosaPlugin.so not found" in error.value.stderr

    @_needs_make
    @pytest.mark.parametrize("esp_mode", ["single-kernel", "reusable"])
    @pytest.mark.parametrize("how", ["command line", "environment"])
    def test_an_overridden_tosa_plugin_is_the_prerequisite(
        self, tmp_path: Path, esp_mode: str, how: str
    ) -> None:
        """SODAP_TOSA_PLUGIN names the library the scripts load, so make depends on that file."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="e", backend="esp", stage="llvm", esp_mode=esp_mode
        )
        other = tmp_path / "elsewhere" / "tosa.so"
        other.parent.mkdir()
        other.touch()
        args = [f"MLIR_PLUGIN_PATH={_stand_in_plugin(exp_dir)}"]
        env = {}
        if how == "command line":
            args.append(f"SODAP_TOSA_PLUGIN={other}")
        else:
            env["SODAP_TOSA_PLUGIN"] = str(other)
        target = exp_dir / _LCS_OUTPUT[esp_mode]
        target.parent.mkdir(parents=True, exist_ok=True)
        for sibling in _LCS_SIBLINGS:
            (target.parent / sibling).touch()
        old = ["-o", "output/01_tosa.mlir"]
        now = target.stat().st_mtime
        os.utime(other, (now - 100, now - 100))
        fresh = _make_dry_run(exp_dir, *old, _LCS_OUTPUT[esp_mode], *args, env=env)
        os.utime(other, (now + 100, now + 100))
        stale = _make_dry_run(exp_dir, *old, _LCS_OUTPUT[esp_mode], *args, env=env)
        assert "tosa_to_lcs.sh" not in fresh
        assert "tosa_to_lcs.sh" in stale

    @_needs_make
    @pytest.mark.parametrize("esp_mode", ["single-kernel", "reusable"])
    @pytest.mark.parametrize("selected", ["default", "given"])
    def test_the_transform_library_in_use_is_a_prerequisite(
        self, tmp_path: Path, esp_mode: str, selected: str
    ) -> None:
        """An edited transform library regenerates the hardware: the default one, or the one given to init."""
        scripts = _private_scripts(tmp_path)
        library = scripts / "lcs" / "transform.mlir"
        given = None
        if selected == "given":
            given = tmp_path / "custom-transform.mlir"
            shutil.copy(library, given)
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="e", backend="esp", stage="llvm", esp_mode=esp_mode,
            esp_transform_file=str(given) if given else None,
        )
        args = [f"SCRIPTS_DIR={scripts}"]
        fresh, stale = _regenerated_when_newer(
            exp_dir, _LCS_OUTPUT[esp_mode], given or library, *args, default_plugin=True
        )
        assert not fresh
        assert stale
        if given:
            assert f"--transform-file {given}" in _make_dry_run(exp_dir, *args, default_plugin=True)
            # The default library is then not an input: re-dating it changes nothing.
            os.utime(given, (0, 0))
            fresh, stale = _regenerated_when_newer(
                exp_dir, _LCS_OUTPUT[esp_mode], library, *args, default_plugin=True,
            )
            assert not fresh
            assert not stale

    def test_a_missing_transform_library_is_an_error(self, tmp_path: Path) -> None:
        base = _make_base_dir(tmp_path)
        with pytest.raises(ValueError, match="does not exist"):
            _run_scaffold(
                base, output_dir="e", backend="esp", stage="llvm",
                esp_transform_file=str(tmp_path / "missing.mlir"),
            )

    @_needs_make
    def test_the_binary_stage_links_on_every_request(self, tmp_path: Path) -> None:
        """make links again whenever the binary is asked for, so the executable cannot be stale.

        What the link depends on (the configured SoC, its headers and linker script,
        the toolchain) is outside what make can track, so nothing is tracked. The
        link script is replaced by a stand-in that behaves as the real one does at
        its edges: it removes both outputs first, fails for a SoC directory that
        does not exist, and otherwise writes both, here from a file of the SoC and
        the device. make is run for real; the kernel object is declared up to date.
        """
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="e", backend="esp", stage="binary")
        scripts = _private_scripts(tmp_path)
        log = tmp_path / "links.log"
        (scripts / "link_esp_app.sh").write_text(
            "#!/bin/sh\n"
            'rm -f "$2" "${2%.*}.bin"\n'
            f'echo "$ESP_ROOT $SODAP_ESP_DEVICE_NAME" >> {log}\n'
            '[ -f "$ESP_ROOT/esplink.h" ] || { echo "no such SoC" >&2; exit 1; }\n'
            'for f in "$2" "${2%.*}.bin"; do { cat "$ESP_ROOT/esplink.h"; echo "$SODAP_ESP_DEVICE_NAME"; } > "$f"; done\n'
        )
        out = exp_dir / "output/esp/baseline"
        out.mkdir(parents=True)
        (out / "06_kernel_riscv.o").touch()
        elf, raw = out / "07_kernel.riscv", out / "07_kernel.bin"
        soc = tmp_path / "soc"
        soc.mkdir()
        (soc / "esplink.h").write_text("0x80000000\n")
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith(("LCS_", "ESP_", "SODAP_ESP_")) and k not in _PLUGIN_VARIABLES}

        def make(root: Path, device: str) -> int:
            return subprocess.run(
                ["make", "-o", "output/esp/baseline/06_kernel_riscv.o", f"SCRIPTS_DIR={scripts}",
                 f"ESP_ROOT={root}", "SODAP_ESP_DEVICE_ID=0x07a", f"SODAP_ESP_DEVICE_NAME={device}"],
                cwd=exp_dir, env=clean, capture_output=True, text=True,
            ).returncode

        def links() -> int:
            return len(log.read_text().splitlines()) if log.exists() else 0

        assert make(soc, "sld,first") == 0 and links() == 1
        assert elf.read_text() == raw.read_text() == "0x80000000\nsld,first\n"
        assert make(soc, "sld,first") == 0 and links() == 2, "an unchanged request links again"
        # The fourth review's case: the SoC is reconfigured in place, same path, same variables.
        (soc / "esplink.h").write_text("0x90000000\n")
        assert make(soc, "sld,first") == 0 and links() == 3
        assert elf.read_text() == raw.read_text() == "0x90000000\nsld,first\n"
        raw.unlink()
        assert make(soc, "sld,first") == 0 and links() == 4 and raw.exists()
        assert make(soc, "sld,second") == 0 and links() == 5
        assert elf.read_text() == raw.read_text() == "0x90000000\nsld,second\n"
        # An invalid SoC must fail and leave no executable from the earlier link.
        assert make(tmp_path / "no-such-soc", "sld,third") != 0 and links() == 6
        assert not elf.exists() and not raw.exists()
        assert make(soc, "sld,third") == 0 and elf.read_text() == "0x90000000\nsld,third\n"
        assert "link-options" not in (scripts / "mkinc/ll_to_riscv.mk").read_text()

    @_needs_make
    def test_the_native_host_is_rebuilt_on_every_request(self, tmp_path: Path) -> None:
        """native.so is compiled again whenever it is asked for, with the runtime as it is then.

        make does not track the runtime and its headers; scripts/lcs/native_host.sh
        compiles on every request and removes the previous library first. The
        compiler is a stand-in that fails when a quoted include of its sources is
        missing and otherwise writes its inputs to its output. make is run for real
        on a private copy of scripts/ with a private runtime beside it.
        """
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="e", backend="esp", stage="llvm", esp_mode="reusable")
        scripts = _private_scripts(tmp_path)
        plugins = scripts.parent / "examples/soda-plugins"
        source = plugins / "lib/sodap/ExecutionEngine/ReusableOperatorRuntime.cpp"
        header = plugins / "include/sodap/ExecutionEngine/DmaTransport.h"
        for file in (source, header):
            file.parent.mkdir(parents=True)
        source.write_text('#include "sodap/ExecutionEngine/DmaTransport.h"\nruntime one\n')
        header.write_text("transport\n")
        compiler = tmp_path / "compiler.py"
        compiler.write_text(
            "#!/usr/bin/env python3\n"
            "import re, sys\nfrom pathlib import Path\n"
            "a = sys.argv[1:]; out = a[a.index('-o') + 1]\n"
            "dirs = [Path(x[2:]) for x in a if x.startswith('-I')]\n"
            "text = ''\n"
            "for f in [x for x in a if x.endswith(('.ll', '.cpp'))]:\n"
            "    t = Path(f).read_text(); text += t\n"
            "    for inc in re.findall(r'#include \"([^\"]+)\"', t):\n"
            "        if not any((d / inc).is_file() for d in dirs): sys.exit(f'{inc} not found')\n"
            "Path(out).write_text(text)\n"
        )
        compiler.chmod(0o755)
        out = exp_dir / "output/esp/baseline/reusable"
        out.mkdir(parents=True)
        (out / "host.ll").write_text("host\n")
        library = out / "native.so"
        clean = {k: v for k, v in os.environ.items()
                 if not k.startswith("LCS_") and k not in (*_PLUGIN_VARIABLES, "SODAP_DIR", "CLANG")}

        def make() -> int:
            return subprocess.run(
                ["make", "-o", "output/esp/baseline/reusable/host.ll", f"SCRIPTS_DIR={scripts}",
                 f"CLANG={compiler}", "output/esp/baseline/reusable/native.so"],
                cwd=exp_dir, env=clean, capture_output=True, text=True,
            ).returncode

        assert make() == 0 and "runtime one" in library.read_text()
        source.write_text(source.read_text().replace("runtime one", "runtime two"))
        os.utime(source, (0, 0))  # not newer than anything: the rebuild does not rely on dates
        assert make() == 0 and "runtime two" in library.read_text()
        library.unlink()
        assert make() == 0 and library.exists()
        header.unlink()
        assert make() != 0, "a runtime that no longer compiles is an error"
        assert not library.exists(), "and leaves no library from the earlier build"
        fragment = (scripts / "mkinc/ll_to_riscv.mk").read_text()
        assert "runtime-sources" not in fragment and "$(wildcard $(sort" not in fragment

    def test_the_native_host_needs_a_host(self, tmp_path: Path) -> None:
        """Without host.ll the script stops and says so, and writes no library."""
        from benches import REPO_ROOT

        result = subprocess.run(
            ["bash", str(REPO_ROOT / "scripts/lcs/native_host.sh"), str(tmp_path)],
            capture_output=True, text=True,
        )
        assert result.returncode != 0
        assert "host.ll not found" in result.stderr
        assert not (tmp_path / "native.so").exists()

    @_needs_make
    @pytest.mark.parametrize("esp_mode", ["single-kernel", "reusable"])
    def test_make_passes_the_options_given_to_init(
        self, tmp_path: Path, esp_mode: str
    ) -> None:
        """Each option given to init reaches the script as an option, values as given."""
        options = (
            {"esp_compute_lanes": 32, "esp_profile": True, "esp_tile_sizes": "[[40, 220, 30], [40, 220]]"}
            if esp_mode == "single-kernel"
            else {"esp_gemm_lanes": 16, "esp_fold_conv_affine": True, "esp_gemm_tile_sizes": "[[128, 64, 64]]"}
        )
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="e", backend="esp", stage="llvm", esp_mode=esp_mode,
            esp_schedule="serial-tasks", esp_options={"esp_plm_bytes": 65536, **options},
        )

        command = _lowering_command(_make_dry_run(exp_dir))
        expected = ["--mode", esp_mode, "--schedule", "serial-tasks", "--plm-bytes", "65536"]
        if esp_mode == "single-kernel":
            expected += ["--compute-lanes", "32", "--tile-sizes", "[[40, 220, 30], [40, 220]]", "--profile", "true"]
        else:
            expected += ["--gemm-lanes", "16", "--gemm-tile-sizes", "[[128, 64, 64]]", "--fold-conv-affine", "true"]
        assert command[3:-2] == expected

    @_needs_make
    def test_neither_the_environment_nor_the_command_line_changes_the_options(
        self, tmp_path: Path
    ) -> None:
        """Another option is another experiment: make cannot be told otherwise."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="e", backend="esp", stage="verilog",
            device="xc7vx485t-2ffg1761", clock_period=20.0,
        )
        tried = {
            "ESP_LOWERING_OPTIONS": "--mode reusable",
            "LCS_SCHEDULE": "serial-tasks",
            "ESP_HLS_OPTIONS": "--device other",
            "BAMBU_DEVICE": "other",
            "BAMBU_CLOCK_PERIOD": "3",
        }
        plain = _make_dry_run(exp_dir, "output/esp/baseline/06_verilog.v")
        from_environment = _make_dry_run(exp_dir, "output/esp/baseline/06_verilog.v", env=tried)
        from_command_line = _make_dry_run(
            exp_dir, "output/esp/baseline/06_verilog.v", *(f"{k}={v}" for k, v in tried.items())
        )
        assert from_environment == plain
        assert from_command_line == plain
        assert "--mode single-kernel" in plain
        assert "forward_kernel --device xc7vx485t-2ffg1761 --clock-period 20.0" in plain

    def test_removed_variables_are_gone(self) -> None:
        """The fragment and the template name no option variable: the options are fixed by init."""
        from benches import REPO_ROOT

        fragment = (REPO_ROOT / "scripts" / "mkinc" / "ll_to_riscv.mk").read_text()
        template = (REPO_ROOT / "sb_cli" / "templates" / "Makefile.tmpl").read_text()
        for name in (
            "LCS_OPTION",
            "LCS_SCHEDULE",
            "LCS_PROFILE",
            "LCS_TILE_SIZES",
            "LCS_TRANSFORM",
            "lcs-options",
            "bambu-options",
            "BAMBU_DEVICE=",
            "unexport",
        ):
            assert name not in fragment
            assert name not in template


# ---------------------------------------------------------------------------
# T015: init tests
# ---------------------------------------------------------------------------


class TestInit:
    def test_init_default_no_benchmark(self, tmp_path: Path) -> None:
        """Scaffold without benchmark_name uses default torchscript template."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="my_exp")

        # All six files present
        for fname in [
            "torchscript.py",
            "flow.py",
            "Makefile",
            "transform.mlir",
            "README.md",
            ".gitignore",
        ]:
            assert (exp_dir / fname).exists(), f"Missing: {fname}"

        # Symlink exists and resolves
        symlink = base / "experiments" / "my_exp"
        assert symlink.is_symlink()
        assert symlink.resolve() == exp_dir.resolve()

        # Registry entry exists
        registry_path = base / "experiments" / "registry.py"
        assert registry_path.exists()
        content = registry_path.read_text()
        assert '"my_exp"' in content

        # torchscript.py uses default MM class (no benchmark import)
        ts_content = (exp_dir / "torchscript.py").read_text()
        assert "class MM" in ts_content
        assert "torch_mlir" in ts_content

    def test_init_generates_correct_makefile(self, tmp_path: Path) -> None:
        """Makefile has correct SCRIPTS_DIR and device defaults."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="mk_exp", device="nangate45", clock_period=5.0
        )

        mk = (exp_dir / "Makefile").read_text()
        # Absolute, so the experiment builds under any --base_dir. The path
        # itself is checked by test_scripts_dir_points_at_real_mkinc_files.
        assert "SCRIPTS_DIR?=" in mk
        assert "BAMBU_DEVICE?=nangate45" in mk
        assert "BAMBU_CLOCK_PERIOD?=5.0" in mk
        assert "tosa_to_llvm.mk" in mk
        assert "soda_to_llvm.mk" in mk
        assert "llvm_to_verilog.mk" in mk
        assert "verilog_to_gds.mk" in mk

    def test_init_target_verilog(self, tmp_path: Path) -> None:
        """TARGET in Makefile matches the verilog target path."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="vlog_exp", stage="verilog")

        mk = (exp_dir / "Makefile").read_text()
        assert "bambu/baseline/06_verilog.v" in mk

        flow = (exp_dir / "flow.py").read_text()
        assert "bambu/baseline/06_verilog.v" in flow

    def test_init_target_gds(self, tmp_path: Path) -> None:
        """TARGET in Makefile matches the gds target path."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="gds_exp", stage="gds")

        mk = (exp_dir / "Makefile").read_text()
        assert "6_final.gds" in mk

    def test_init_gds_honors_flow(self, tmp_path: Path) -> None:
        """The gds TARGET follows --flow instead of being pinned to baseline.

        Regression test: the old TARGET_MAP["gds"] hardcoded bambu/baseline,
        so a transformed experiment silently synthesized the baseline design.
        """
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="gds_xfm", flow="transformed", stage="gds"
        )

        mk = (exp_dir / "Makefile").read_text()
        assert "bambu/transformed/" in mk
        assert "bambu/baseline/" not in mk

    def test_init_stage_llvm_is_flow_aware(self, tmp_path: Path) -> None:
        """--stage llvm resolves to 05_llvm_<flow>.ll, never the tosa 04_llvm.ll."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="llvm_opt", flow="optimized", stage="llvm"
        )

        mk = (exp_dir / "Makefile").read_text()
        assert "TARGET=$(ODIR)/05_llvm_optimized.ll" in mk
        assert "04_llvm.ll" not in mk

    def test_init_stage_simulation(self, tmp_path: Path) -> None:
        """--stage simulation reaches the 07_results.txt rule."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="sim_exp", flow="transformed", stage="simulation"
        )

        mk = (exp_dir / "Makefile").read_text()
        assert "bambu/transformed/07_results.txt" in mk

        flow = (exp_dir / "flow.py").read_text()
        assert "bambu/transformed/07_results.txt" in flow

    def test_init_transform_mlir_is_noop(self, tmp_path: Path) -> None:
        """transform.mlir is generated as a no-op boilerplate."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="xfm_exp")

        xfm = (exp_dir / "transform.mlir").read_text()
        assert "transform.with_named_sequence" in xfm
        assert "transform.yield" in xfm

    def test_init_gitignore_ignores_output(self, tmp_path: Path) -> None:
        """.gitignore inside experiment ignores output/."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="gi_exp")

        gi = (exp_dir / ".gitignore").read_text()
        assert "output/" in gi

    def test_init_timestamped_dir_created(self, tmp_path: Path) -> None:
        """A timestamped directory is created under experiments/."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="ts_exp")

        # The actual experiment dir name is a timestamp
        assert exp_dir.parent == base / "experiments"
        # Timestamp dirs match YYYY_MM_DD_HH_MM_SS pattern
        import re

        assert re.match(r"\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}", exp_dir.name)

    def test_init_registry_appended(self, tmp_path: Path) -> None:
        """Multiple init calls append distinct entries to registry."""
        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir="exp_a")
        _run_scaffold(base, output_dir="exp_b")

        from sb_cli.registry import Registry

        reg = Registry(base)
        experiments = reg.load()
        assert "exp_a" in experiments
        assert "exp_b" in experiments
        assert experiments["exp_a"] != experiments["exp_b"]

    def test_init_memory_policy_in_flow(self, tmp_path: Path) -> None:
        """memory_policy is reflected in generated flow.py."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="mp_exp", memory_policy="NO_BRAM")

        flow = (exp_dir / "flow.py").read_text()
        assert "NO_BRAM" in flow

    def test_init_readme_contains_config(self, tmp_path: Path) -> None:
        """README.md contains experiment name and device."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="readme_exp", device="asap7-BC", dataset="MEDIUM"
        )

        readme = (exp_dir / "README.md").read_text()
        assert "readme_exp" in readme
        assert "asap7-BC" in readme
        assert "MEDIUM" in readme

    def test_init_with_benchmark_name(self, tmp_path: Path) -> None:
        """Scaffold with benchmark_name imports from the specified module."""
        base = _make_base_dir(tmp_path)
        # Use a real PolyBench module that we know exists
        exp_dir = _run_scaffold(
            base,
            output_dir="gemm_exp",
            benchmark_name="PolyBenchPyTorch.linear_algebra.blas.gemm",
        )

        ts = (exp_dir / "torchscript.py").read_text()
        # Should import from the benchmark module, not define MM class
        assert "PolyBenchPyTorch.linear_algebra.blas.gemm" in ts
        assert "generate_mlir" in ts
        assert "class MM" not in ts

    def test_init_benchmark_name_imports_kernel_submodule(self, tmp_path: Path) -> None:
        """The generated import targets the kernel's implementation submodule.

        Kernel packages (e.g. `...blas.gemm`) have an empty `__init__.py`;
        the `nn.Module` subclass and `init_array` live in the same-named
        submodule (`...blas.gemm.gemm`). The generated torchscript.py must
        import from that submodule, not the package, or it fails at runtime
        with `ImportError: cannot import name 'Gemm'`.
        """
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="gemm_exp",
            benchmark_name="PolyBenchPyTorch.linear_algebra.blas.gemm",
        )

        ts = (exp_dir / "torchscript.py").read_text()
        assert (
            "from benches.PolyBenchPyTorch.linear_algebra.blas.gemm.gemm "
            "import Gemm, init_array" in ts
        )

    def test_init_accepts_short_benchmark_name(self, tmp_path: Path) -> None:
        """A catalog short name resolves to the same kernel as the long path."""
        base = _make_base_dir(tmp_path)
        short = _run_scaffold(base, output_dir="short_exp", benchmark_name="gemm")
        long = _run_scaffold(
            base,
            output_dir="long_exp",
            benchmark_name="PolyBenchPyTorch.linear_algebra.blas.gemm",
        )

        short_ts = (short / "torchscript.py").read_text()
        assert "import Gemm, init_array" in short_ts
        # Only the docstring header differs (it echoes benchmark_name verbatim)
        assert "from benches.PolyBenchPyTorch" in short_ts
        assert "from benches.PolyBenchPyTorch" in (long / "torchscript.py").read_text()

    def test_generated_torchscript_imports_resolve_from_any_cwd(
        self, tmp_path: Path
    ) -> None:
        """The generated torchscript.py imports must not depend on the cwd.

        It is executed from experiments/<name>/ by the generated Makefile, so a
        kernel path that only resolves inside benches/ fails at runtime with
        ModuleNotFoundError. Runs the file's own import statements in a
        subprocess from an unrelated directory.
        """
        import ast
        import subprocess
        import sys

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="cwd_exp",
            benchmark_name="PolyBenchPyTorch.linear_algebra.blas.gemm",
        )

        source = (exp_dir / "torchscript.py").read_text()
        tree = ast.parse(source)
        imports = "\n".join(
            ast.unparse(node)
            for node in tree.body
            if isinstance(node, ast.Import | ast.ImportFrom)
        )
        assert "benches" in imports, "generated imports are not fully qualified"

        # Inherits the real environment (the repo is installed editable), so a
        # failure here means the imports were cwd-dependent, nothing else.
        result = subprocess.run(
            [sys.executable, "-c", imports],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, (
            f"generated imports failed from cwd={tmp_path}:\n{result.stderr}"
        )

    def test_init_duplicate_output_dir_exits(self, tmp_path: Path) -> None:
        """Second init with same output_dir raises SystemExit."""
        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir="dup_exp")

        with pytest.raises(SystemExit):
            _run_scaffold(base, output_dir="dup_exp")

    def test_init_bad_benchmark_name_exits(self, tmp_path: Path) -> None:
        """Non-importable benchmark_name raises SystemExit."""
        base = _make_base_dir(tmp_path)
        with pytest.raises(SystemExit):
            _run_scaffold(
                base, output_dir="bad_exp", benchmark_name="no.such.module.Xyz"
            )


# ---------------------------------------------------------------------------
# Auto-naming: --output_dir is optional for init and fork
# ---------------------------------------------------------------------------


class TestInitAutoName:
    def test_init_auto_name_from_benchmark(self, tmp_path: Path) -> None:
        """Omitting output_dir names the experiment <bench>-<dataset>-<dtype>."""
        from sb_cli.registry import Registry

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir=None, benchmark_name="gemm")

        symlink = base / "experiments" / "gemm-MINI-float32"
        assert symlink.is_symlink()
        assert symlink.resolve() == exp_dir.resolve()
        assert "gemm-MINI-float32" in Registry(base).load()

    def test_init_auto_name_uses_dataset_and_dtype(self, tmp_path: Path) -> None:
        """dataset and dtype are part of the auto-generated name."""
        base = _make_base_dir(tmp_path)
        _run_scaffold(
            base,
            output_dir=None,
            benchmark_name="gemm",
            dataset="MEDIUM",
            dtype="float16",
        )

        assert (base / "experiments" / "gemm-MEDIUM-float16").is_symlink()

    def test_init_auto_name_collision_appends_suffix(self, tmp_path: Path) -> None:
        """Repeated auto-named inits fall back to an incrementing -NNN counter."""
        from sb_cli.registry import Registry

        base = _make_base_dir(tmp_path)
        dirs = [
            _run_scaffold(base, output_dir=None, benchmark_name="gemm")
            for _ in range(3)
        ]

        names = ["gemm-MINI-float32", "gemm-MINI-float32-000", "gemm-MINI-float32-001"]
        experiments = Registry(base).load()
        for name, exp_dir in zip(names, dirs, strict=True):
            symlink = base / "experiments" / name
            assert symlink.is_symlink(), f"Missing symlink: {name}"
            assert symlink.resolve() == exp_dir.resolve()
            assert name in experiments
        # Each run got its own timestamped directory
        assert len({d.name for d in dirs}) == 3

    def test_init_auto_name_requires_benchmark(self, tmp_path: Path) -> None:
        """Without benchmark_name there is nothing to derive a name from."""
        base = _make_base_dir(tmp_path)
        with pytest.raises(SystemExit):
            _run_scaffold(base, output_dir=None, benchmark_name=None)

    def test_next_available_name_fills_gap(self, tmp_path: Path) -> None:
        """next_available_name returns the first free counter, not the last + 1."""
        from sb_cli.init import next_available_name

        base = _make_base_dir(tmp_path)
        (base / "experiments" / "foo-000").mkdir()
        (base / "experiments" / "foo-002").mkdir()

        assert next_available_name("foo", base) == "foo-001"

    def test_next_available_name_strips_existing_counter(self, tmp_path: Path) -> None:
        """A stem that already ends in -NNN continues the series, not nests."""
        from sb_cli.init import next_available_name

        base = _make_base_dir(tmp_path)
        (base / "experiments" / "foo-000").mkdir()

        assert next_available_name("foo-000", base) == "foo-001"

    def test_next_available_name_skips_registry_only_entry(
        self, tmp_path: Path
    ) -> None:
        """A registered name with no directory on disk still counts as taken."""
        from sb_cli.init import next_available_name
        from sb_cli.registry import Registry

        base = _make_base_dir(tmp_path)
        Registry(base).append("foo-000", "experiments/2026_01_01_00_00_00")

        assert next_available_name("foo", base) == "foo-001"


# ---------------------------------------------------------------------------
# Instrumentation recipe tests
# ---------------------------------------------------------------------------


class TestInstrumentation:
    def test_none_recipe_no_ip_block(self, tmp_path: Path) -> None:
        """Default (none) recipe: no IP integration, no-op transform, no IPs/."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="plain_exp")

        mk = (exp_dir / "Makefile").read_text()
        assert "BAMBU_IP_INTEGRATION" not in mk
        assert not (exp_dir / "IPs").exists()

        xfm = (exp_dir / "transform.mlir").read_text()
        assert "transform.yield" in xfm
        assert "apply_registered_pass" not in xfm

    def test_hw_counters_recipe_wires_ip_and_transform(self, tmp_path: Path) -> None:
        """hw-counters recipe copies IPs, transform, and wires the Makefile."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="hwc_exp", instrumentation="hw-counters"
        )

        # IP files copied into the experiment
        ips = exp_dir / "IPs"
        assert (ips / "sodaInstrHWCounters.v").exists()
        assert (ips / "module_lib.xml").exists()
        assert (ips / "constraints_STD.xml").exists()

        # Makefile wires Bambu IP integration referencing IPs/
        mk = (exp_dir / "Makefile").read_text()
        assert "BAMBU_IP_INTEGRATION=true" in mk
        assert "IP_VERILOG_INPUTS=$(IPDIR)/sodaInstrHWCounters.v" in mk
        assert "IP_MODULE_LIB=$(IPDIR)/module_lib.xml" in mk
        assert "EXTRA_VERILOG_DEPS" in mk

        # transform.mlir is the recipe's schedule invoking the counter pass
        xfm = (exp_dir / "transform.mlir").read_text()
        assert "soda-instr-hw-counters-at-loop-bounds" in xfm

        # flow.py records the recipe for provenance
        flow = (exp_dir / "flow.py").read_text()
        assert 'instrumentation: str = "hw-counters"' in flow

    def test_assert_recipe_wires_assert_ip(self, tmp_path: Path) -> None:
        """assert recipe copies the assertion IP and its schedule."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="assert_exp", instrumentation="assert")

        assert (exp_dir / "IPs" / "sodaInstrAssertLessThen.v").exists()
        xfm = (exp_dir / "transform.mlir").read_text()
        assert "soda-instr-scf-for-assert-bounds" in xfm

    def test_change_location_exposed_ports_recipe(self, tmp_path: Path) -> None:
        """The exposed-ports recipe ships the IP with top-level ports."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="clx_exp",
            instrumentation="change-location-exposed-ports",
        )

        ips = exp_dir / "IPs"
        assert (ips / "sodaInstrChangeLocation.v").exists()

        # The pass name is unchanged: the SODA plugin hardcodes the callee
        # name, so this recipe must reuse the original IP/function names.
        xfm = (exp_dir / "transform.mlir").read_text()
        assert "soda-instr-change-location" in xfm

        # The feature under test: is_global/is_extern is what makes Bambu
        # hoist these two ports onto the generated top module.
        lib = (ips / "module_lib.xml").read_text()
        assert 'id="target_location" dir="IN" is_global="1" is_extern="1"' in lib
        assert 'id="final_result" dir="OUT" is_global="1" is_extern="1"' in lib

        # Fixed-width ports must stay out of NP_functionality LIBRARY, which
        # names only ports whose width Bambu has to specialize; listing them
        # would emit BITSIZE_* parameters the provided .v does not declare.
        assert 'LIBRARY="sodaInstrChangeLocation "' in lib

        verilog = (ips / "sodaInstrChangeLocation.v").read_text()
        assert "target_location" in verilog
        assert "final_result" in verilog

        # The testbench patch hook must stay executable through copytree, or
        # ll_to_verilog.sh silently skips it.
        hook = ips / "patch_tb.sh"
        assert hook.exists() and os.access(hook, os.X_OK)

        mk = (exp_dir / "Makefile").read_text()
        assert "IP_VERILOG_INPUTS=$(IPDIR)/sodaInstrChangeLocation.v" in mk

    def test_unknown_recipe_raises(self, tmp_path: Path) -> None:
        """An unknown recipe name is rejected."""
        base = _make_base_dir(tmp_path)
        with pytest.raises(ValueError):
            _run_scaffold(base, output_dir="bad_recipe", instrumentation="nope")

    def test_available_recipes_includes_seeded(self, tmp_path: Path) -> None:
        """The recipe library exposes the seeded recipes plus the none sentinel."""
        from sb_cli.recipes import available_recipes

        recipes = available_recipes()
        assert "none" in recipes
        assert "hw-counters" in recipes
        assert "assert" in recipes
        assert "change-location" in recipes
        assert "change-location-exposed-ports" in recipes


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_registry_created_on_first_append(self, tmp_path: Path) -> None:
        """Registry file is created automatically on first append."""
        from sb_cli.registry import Registry

        (tmp_path / "experiments").mkdir()
        reg = Registry(tmp_path)
        assert not (tmp_path / "experiments" / "registry.py").exists()

        reg.append("foo", "experiments/2026_01_01_00_00_00")
        assert (tmp_path / "experiments" / "registry.py").exists()

    def test_registry_load_returns_dict(self, tmp_path: Path) -> None:
        """load() returns a dict after appending entries."""
        from sb_cli.registry import Registry

        (tmp_path / "experiments").mkdir()
        reg = Registry(tmp_path)
        reg.append("a", "experiments/ts_a")
        reg.append("b", "experiments/ts_b")

        data = reg.load()
        assert data["a"] == "experiments/ts_a"
        assert data["b"] == "experiments/ts_b"

    def test_registry_resolve_by_name(self, tmp_path: Path) -> None:
        """resolve() finds an experiment by registered name."""
        from sb_cli.registry import Registry

        (tmp_path / "experiments").mkdir()
        ts_dir = tmp_path / "experiments" / "2026_01_01_00_00_00"
        ts_dir.mkdir()

        reg = Registry(tmp_path)
        reg.append("myexp", "experiments/2026_01_01_00_00_00")

        resolved = reg.resolve("myexp", tmp_path)
        assert resolved == ts_dir.resolve()

    def test_registry_resolve_by_path(self, tmp_path: Path) -> None:
        """resolve() falls back to direct path when name not in registry."""
        from sb_cli.registry import Registry

        (tmp_path / "experiments").mkdir()
        ts_dir = tmp_path / "experiments" / "2026_01_01_00_00_00"
        ts_dir.mkdir()

        reg = Registry(tmp_path)
        resolved = reg.resolve(str(ts_dir), tmp_path)
        assert resolved == ts_dir.resolve()

    def test_registry_resolve_missing_exits(self, tmp_path: Path) -> None:
        """resolve() raises SystemExit when name not in registry and path missing."""
        from sb_cli.registry import Registry

        (tmp_path / "experiments").mkdir()
        reg = Registry(tmp_path)

        with pytest.raises(SystemExit):
            reg.resolve("nonexistent", tmp_path)


# ---------------------------------------------------------------------------
# T018: flow.py template test — generated flow.py sets correct env vars
# ---------------------------------------------------------------------------


class TestGeneratedFlow:
    def test_flow_run_sets_env_vars(self, tmp_path: Path) -> None:
        """Generated flow.py invokes make with correct BAMBU_* env vars."""
        import importlib.util
        import subprocess
        from unittest.mock import patch

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="flow_test",
            device="asap7-BC",
            clock_period=3.5,
            memory_policy="NO_BRAM",
            stage="verilog",
        )

        # Dynamically import the generated flow.py
        spec = importlib.util.spec_from_file_location("gen_flow", exp_dir / "flow.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]

        captured_env: dict = {}

        def fake_run(cmd, env, check, cwd):  # noqa: ANN001
            captured_env.update(env)

        with patch.object(subprocess, "run", side_effect=fake_run):
            mod.Flow().run()

        assert captured_env["BAMBU_DEVICE"] == "asap7-BC"
        assert captured_env["BAMBU_CLOCK_PERIOD"] == "3.5"
        assert captured_env["BAMBU_MEMPOLICY"] == "NO_BRAM"

    def test_flow_run_no_memory_policy(self, tmp_path: Path) -> None:
        """Generated flow.py omits BAMBU_MEMPOLICY when memory_policy is empty."""
        import importlib.util
        import subprocess
        from unittest.mock import patch

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="flow_nopol",
            memory_policy="",
        )

        spec = importlib.util.spec_from_file_location("gen_flow2", exp_dir / "flow.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]

        captured_env: dict = {}

        def fake_run(cmd, env, check, cwd):  # noqa: ANN001
            captured_env.update(env)

        with patch.object(subprocess, "run", side_effect=fake_run):
            mod.Flow().run()

        policy = captured_env.get("BAMBU_MEMPOLICY", "")
        assert policy == ""


# ---------------------------------------------------------------------------
# T022: fork tests
# ---------------------------------------------------------------------------


class TestFork:
    def test_fork_copies_files(self, tmp_path: Path) -> None:
        """Fork hard-copies all six tracked files into new directory."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir="source_exp")

        fork_experiment("source_exp", "forked_exp", base)

        symlink = base / "experiments" / "forked_exp"
        assert symlink.is_symlink()
        fork_dir = symlink.resolve()

        for fname in [
            "torchscript.py",
            "flow.py",
            "Makefile",
            "transform.mlir",
            "README.md",
            ".gitignore",
        ]:
            assert (fork_dir / fname).exists(), f"Missing in fork: {fname}"

    def test_fork_carries_instrumentation_ips(self, tmp_path: Path) -> None:
        """Forking an instrumented experiment copies its IPs/ directory."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir="instr_src", instrumentation="hw-counters")

        fork_experiment("instr_src", "instr_fork", base)

        fork_dir = (base / "experiments" / "instr_fork").resolve()
        assert (fork_dir / "IPs" / "sodaInstrHWCounters.v").exists()
        assert (fork_dir / "IPs" / "module_lib.xml").exists()

    def test_fork_no_output_dir(self, tmp_path: Path) -> None:
        """Forked experiment has no output/ directory."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir="src_exp2")

        fork_dir = fork_experiment("src_exp2", "fork_exp2", base)
        assert not (fork_dir / "output").exists()

    def test_fork_source_unchanged(self, tmp_path: Path) -> None:
        """Editing transform.mlir in the fork does not affect the source."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        src_dir = _run_scaffold(base, output_dir="src_exp3")
        fork_dir = fork_experiment("src_exp3", "fork_exp3", base)

        original = (src_dir / "transform.mlir").read_text()
        (fork_dir / "transform.mlir").write_text("// EDITED\n", encoding="utf-8")

        assert (src_dir / "transform.mlir").read_text() == original
        assert (fork_dir / "transform.mlir").read_text() == "// EDITED\n"

    def test_fork_from_path(self, tmp_path: Path) -> None:
        """fork_experiment accepts a direct filesystem path as source."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        src_dir = _run_scaffold(base, output_dir="path_src")

        # Use direct path (not registry name)
        fork_dir = fork_experiment(str(src_dir), "path_fork", base)
        assert (fork_dir / "Makefile").exists()

    def test_fork_registered(self, tmp_path: Path) -> None:
        """Forked experiment is registered in registry.py."""
        from sb_cli.fork import fork_experiment
        from sb_cli.registry import Registry

        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir="reg_src")
        fork_experiment("reg_src", "reg_fork", base)

        experiments = Registry(base).load()
        assert "reg_src" in experiments
        assert "reg_fork" in experiments

    def test_fork_unresolved_source_exits(self, tmp_path: Path) -> None:
        """fork_experiment raises SystemExit when source is not found."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        with pytest.raises(SystemExit):
            fork_experiment("no_such_name", "irrelevant", base)


class TestForkAutoName:
    def test_fork_auto_name_series(self, tmp_path: Path) -> None:
        """Repeated forks of one source produce -000, -001, ..."""
        from sb_cli.fork import fork_experiment
        from sb_cli.registry import Registry

        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir=None, benchmark_name="gemm")

        first = fork_experiment("gemm-MINI-float32", None, base)
        second = fork_experiment("gemm-MINI-float32", None, base)

        experiments = Registry(base).load()
        for name, fork_dir in [
            ("gemm-MINI-float32-000", first),
            ("gemm-MINI-float32-001", second),
        ]:
            symlink = base / "experiments" / name
            assert symlink.is_symlink(), f"Missing symlink: {name}"
            assert symlink.resolve() == fork_dir.resolve()
            assert name in experiments
            assert (fork_dir / "Makefile").exists()

    def test_fork_auto_name_continues_series(self, tmp_path: Path) -> None:
        """Forking a fork continues the flat series instead of nesting -000-000."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir=None, benchmark_name="gemm")
        fork_experiment("gemm-MINI-float32", None, base)

        fork_experiment("gemm-MINI-float32-000", None, base)

        assert (base / "experiments" / "gemm-MINI-float32-001").is_symlink()
        assert not (base / "experiments" / "gemm-MINI-float32-000-000").exists()

    def test_fork_auto_name_from_path(self, tmp_path: Path) -> None:
        """A path source falls back to the source directory's name as the stem."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        src_dir = _run_scaffold(base, output_dir="path_src")

        fork_dir = fork_experiment(str(src_dir), None, base)

        symlink = base / "experiments" / f"{src_dir.name}-000"
        assert symlink.is_symlink()
        assert symlink.resolve() == fork_dir.resolve()
        assert (fork_dir / "Makefile").exists()

    def test_fork_auto_name_unresolved_source_creates_nothing(
        self, tmp_path: Path
    ) -> None:
        """A missing source exits before any directory is created."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        with pytest.raises(SystemExit):
            fork_experiment("no_such_name", None, base)

        # Resolving reads registry.py (and byte-compiles it); no experiment
        # directory or symlink may have been left behind.
        leftovers = {
            p.name
            for p in (base / "experiments").iterdir()
            if p.name not in {"registry.py", "__pycache__"}
        }
        assert leftovers == set()


# ---------------------------------------------------------------------------
# T029: collect tests
# ---------------------------------------------------------------------------


class TestCollect:
    def _make_experiment_with_output(self, base: Path, name: str) -> Path:
        """Create a scaffolded experiment with synthetic output files."""
        exp_dir = _run_scaffold(base, output_dir=name)
        out = exp_dir / "output"
        out.mkdir()
        # Synthetic .ll file
        ll_file = out / "05_llvm_baseline.ll"
        ll_file.write_text("line1\nline2\nline3\n", encoding="utf-8")
        # Synthetic .v file
        v_dir = out / "bambu" / "baseline"
        v_dir.mkdir(parents=True)
        v_file = v_dir / "06_verilog.v"
        v_file.write_text("wire a;\nwire b;\n", encoding="utf-8")
        return exp_dir

    def test_collect_single(self, tmp_path: Path) -> None:
        """collect_command writes metrics.json for a single experiment."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_dir = self._make_experiment_with_output(base, "coll_exp")

        collect_command("coll_exp", base)

        metrics_path = exp_dir / "output" / "metrics.json"
        assert metrics_path.exists()
        data = _json.loads(metrics_path.read_text())
        assert "metrics" in data
        assert "ll_line_count" in data["metrics"]
        assert "v_line_count" in data["metrics"]
        assert "file_inventory" in data["metrics"]

        # Verify line counts
        ll_results = data["metrics"]["ll_line_count"]
        assert len(ll_results) == 1
        ll_count = next(iter(ll_results.values()))
        assert ll_count == 3

    def test_collect_correct_v_count(self, tmp_path: Path) -> None:
        """v_line_count collector counts lines in .v files."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_dir = self._make_experiment_with_output(base, "v_count_exp")

        collect_command("v_count_exp", base)

        data = _json.loads((exp_dir / "output" / "metrics.json").read_text())
        v_results = data["metrics"]["v_line_count"]
        assert len(v_results) == 1
        assert next(iter(v_results.values())) == 2

    def test_collect_all(self, tmp_path: Path) -> None:
        """collect_command with no arg collects from all registered experiments."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_a = self._make_experiment_with_output(base, "all_a")
        exp_b = self._make_experiment_with_output(base, "all_b")

        collect_command(None, base)

        for exp_dir in [exp_a, exp_b]:
            metrics_path = exp_dir / "output" / "metrics.json"
            assert metrics_path.exists()
            data = _json.loads(metrics_path.read_text())
            assert "metrics" in data

    def test_collect_empty_output(self, tmp_path: Path) -> None:
        """collect_command handles experiment with no output files gracefully."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="empty_exp")
        # No output/ directory created

        collect_command("empty_exp", base)

        metrics_path = exp_dir / "output" / "metrics.json"
        assert metrics_path.exists()
        data = _json.loads(metrics_path.read_text())
        # All collectors return empty results
        for key in ["ll_line_count", "v_line_count", "file_inventory"]:
            assert data["metrics"][key] == {}

    def test_collect_from_path(self, tmp_path: Path) -> None:
        """collect_command accepts a direct filesystem path."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_dir = self._make_experiment_with_output(base, "path_coll")

        collect_command(str(exp_dir), base)

        metrics_path = exp_dir / "output" / "metrics.json"
        assert metrics_path.exists()
        data = _json.loads(metrics_path.read_text())
        assert data["experiment"] == exp_dir.name

    def test_collect_metrics_json_structure(self, tmp_path: Path) -> None:
        """metrics.json has collected_at, experiment, and metrics keys."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="struct_exp")

        collect_command("struct_exp", base)

        data = _json.loads((exp_dir / "output" / "metrics.json").read_text())
        assert "collected_at" in data
        assert "experiment" in data
        assert "metrics" in data
        assert data["experiment"] == exp_dir.name

    # -- fixture bambu-log, modeled on hwCounters/output/bambu/transformed/
    # bambu-log under examples/soda-plugins/examples/instrumentation/
    _FIXTURE_BAMBU_LOG = """\
  Total number of flip-flops in function __internal_malloc: 824
    Total estimated area: 136374
  Total number of flip-flops in function forward_kernel: 9911

  Summary of resources:
     - MUX_GATE: 470
  Total cells    : 4334
[SW] HW counter STARTED at loc: 4
[SW] HW counter STOPED at loc: 4
[HW] sodaInstrHWCounters: location 0000000000000004 count         99
[HW] sodaInstrHWCounters: location 0000000000000004 count        106
[HW] sodaInstrHWCounters: location 0000000000000005 count         51
sodaInstrAssertLessThen: 0000000000000003 < 000000000000000a ? true
sodaInstrAssertLessThen: 000000000000000a < 0000000000000003 ? false
Sim: Testbench returned: 0
Run 1 execution time 14028 cycles;
  Total cycles             : 14028 cycles
  Number of executions     : 1
  Average execution        : 14028 cycles
"""

    def _make_experiment_with_bambu_log(self, base: Path, name: str) -> Path:
        """Create a scaffolded experiment with a synthetic bambu-log fixture."""
        exp_dir = _run_scaffold(base, output_dir=name)
        log_dir = exp_dir / "output" / "bambu" / "transformed"
        log_dir.mkdir(parents=True)
        (log_dir / "bambu-log").write_text(self._FIXTURE_BAMBU_LOG, encoding="utf-8")
        return exp_dir

    def test_collect_simulation_cycles(self, tmp_path: Path) -> None:
        """simulation_cycles collector extracts the Bambu 'Total cycles' line."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_dir = self._make_experiment_with_bambu_log(base, "cycles_exp")

        collect_command("cycles_exp", base)

        data = _json.loads((exp_dir / "output" / "metrics.json").read_text())
        cycles = data["metrics"]["simulation_cycles"]
        assert len(cycles) == 1
        assert next(iter(cycles.values())) == 14028

    def test_collect_resource_usage(self, tmp_path: Path) -> None:
        """resource_usage collector extracts flip-flops/area/cells from the log."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_dir = self._make_experiment_with_bambu_log(base, "resource_exp")

        collect_command("resource_exp", base)

        data = _json.loads((exp_dir / "output" / "metrics.json").read_text())
        resources = next(iter(data["metrics"]["resource_usage"].values()))
        assert resources["top_function"] == "forward_kernel"
        assert resources["top_function_flip_flops"] == 9911
        assert resources["flip_flops_by_function"]["__internal_malloc"] == 824
        assert resources["total_cells"] == 4334

    def test_collect_instrumentation_events(self, tmp_path: Path) -> None:
        """instrumentation_events collector summarizes counter/assertion prints."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_dir = self._make_experiment_with_bambu_log(base, "events_exp")

        collect_command("events_exp", base)

        data = _json.loads((exp_dir / "output" / "metrics.json").read_text())
        events = next(iter(data["metrics"]["instrumentation_events"].values()))
        assert events["hw_counter_final_count_by_location"]["4"] == 106
        assert events["hw_counter_final_count_by_location"]["5"] == 51
        assert events["sw_counter_event_counts"] == {"STARTED": 1, "STOPED": 1}
        assert events["assertion_results"] == {"true": 1, "false": 1}
        assert events["assertion_total"] == 2

    def test_collect_change_location_events(self, tmp_path: Path) -> None:
        """Change-location counts and the exposed-port read-back are parsed."""
        from sb_cli.collect import _parse_instrumentation_events

        log = tmp_path / "bambu-log"
        log.write_text(
            "[HW] sodaInstrChangeLocation: FINAL location 0 count     174239\n"
            "[HW] sodaInstrChangeLocation: FINAL location 1 count         20\n"
            "[HW] sodaInstrChangeLocation: FINAL location 2 count          0\n"
            "[HW] sodaInstrChangeLocation: SELECTED location 1 "
            "final_result         20\n"
        )

        events = _parse_instrumentation_events(log)

        assert events["change_location_final_count_by_location"] == {
            "0": 174239,
            "1": 20,
            "2": 0,
        }
        # The read-back must agree with the dump for the selected location;
        # that equality is what proves the exposed top-level ports work.
        assert events["change_location_selected"] == {"1": 20}

    def test_collect_change_location_selected_absent_for_plain_recipe(
        self, tmp_path: Path
    ) -> None:
        """The plain change-location recipe emits no SELECTED read-back."""
        from sb_cli.collect import _parse_instrumentation_events

        log = tmp_path / "bambu-log"
        log.write_text(
            "[HW] sodaInstrChangeLocation: FINAL location 0 count     174239\n"
        )

        events = _parse_instrumentation_events(log)

        assert events["change_location_final_count_by_location"] == {"0": 174239}
        assert events["change_location_selected"] == {}

    def test_collect_bambu_log_missing_returns_empty(self, tmp_path: Path) -> None:
        """New Bambu-log collectors are empty (not raising) when no log exists."""
        import json as _json

        from sb_cli.collect import collect_command

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="no_log_exp")

        collect_command("no_log_exp", base)

        data = _json.loads((exp_dir / "output" / "metrics.json").read_text())
        for key in ["simulation_cycles", "resource_usage", "instrumentation_events"]:
            assert data["metrics"][key] == {}


# ---------------------------------------------------------------------------
# SiliconCompiler builder: sc_flow.py beside the Makefile
# ---------------------------------------------------------------------------


class TestSiliconCompilerBuilder:
    def test_default_builder_writes_no_sc_flow(self, tmp_path: Path) -> None:
        """The default builder is unchanged: a Makefile and no sc_flow.py."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="make_exp")

        assert (exp_dir / "Makefile").exists()
        assert not (exp_dir / "sc_flow.py").exists()

    def test_sc_builder_adds_sc_flow_beside_an_identical_makefile(
        self, tmp_path: Path
    ) -> None:
        """The builder is additive: same Makefile, plus a runnable sc_flow.py.

        The two backends have to be comparable against each other, which they
        are not if selecting one changes what the other builds.
        """
        base = _make_base_dir(tmp_path)
        mk_dir = _run_scaffold(base, output_dir="a_exp", flow="optimized", stage="gds")
        sc_dir = _run_scaffold(
            base,
            output_dir="b_exp",
            flow="optimized",
            stage="gds",
            builder="siliconcompiler",
        )

        # The experiment name is in the header comment of every generated file,
        # so it is the one difference allowed here.
        mk = (mk_dir / "Makefile").read_text().replace("a_exp", "")
        assert (sc_dir / "Makefile").read_text().replace("b_exp", "") == mk

        sc_flow = sc_dir / "sc_flow.py"
        assert sc_flow.exists()
        assert sc_flow.stat().st_mode & 0o111, "sc_flow.py is not executable"
        compile(sc_flow.read_text(), str(sc_flow), "exec")

    def test_sc_flow_leaves_no_placeholder_unsubstituted(self, tmp_path: Path) -> None:
        """Every $placeholder in the template is a key of the render context.

        render() substitutes safely, so a placeholder with no context key
        survives into the generated script as literal text rather than failing.
        The only identifier left in it is the Tcl variable the script writes
        into the SDC.
        """
        from string import Template

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="ph_exp", builder="siliconcompiler")

        text = (exp_dir / "sc_flow.py").read_text()
        assert set(Template(text).get_identifiers()) == {"non_clock_inputs"}

    def test_sc_flow_records_the_configuration(self, tmp_path: Path) -> None:
        """The generated script carries the axes sb-cli was asked for."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="cfg_exp",
            flow="transformed",
            stage="simulation",
            device="asap7-BC",
            clock_period=3.5,
            memory_policy="ALL_BRAM",
            instrumentation="hw-counters",
            builder="siliconcompiler",
        )

        text = (exp_dir / "sc_flow.py").read_text()
        assert 'STRATEGY = "transformed"' in text
        assert 'STAGE = "simulation"' in text
        assert 'DEVICE = "asap7-BC"' in text
        assert "CLOCK_PERIOD = 3.5" in text
        assert 'MEMORY_POLICY = "ALL_BRAM"' in text
        assert 'INSTRUMENTATION = "hw-counters"' in text

    def test_sc_flow_benchmark_name_is_a_python_literal(self, tmp_path: Path) -> None:
        """A missing benchmark reaches the script as None, not as "None".

        The context spells `benchmark_name` for humans (`None`) and
        `benchmark_name_repr` for Python, and a generated Python file that
        quoted the first would name its design after the string "None".
        """
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="lit_exp", builder="siliconcompiler")

        text = (exp_dir / "sc_flow.py").read_text()
        assert "BENCHMARK = None" in text
        assert 'BENCHMARK = "None"' not in text

    def test_fork_carries_sc_flow(self, tmp_path: Path) -> None:
        """A fork of a SiliconCompiler experiment stays buildable by it."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir="sc_src", builder="siliconcompiler")

        new_dir = fork_experiment("sc_src", "sc_fork", base)

        sc_flow = new_dir / "sc_flow.py"
        assert sc_flow.exists()
        assert sc_flow.stat().st_mode & 0o111, "the fork lost the +x bit"

    def test_fork_of_a_make_experiment_is_quiet(
        self, tmp_path: Path, capsys: pytest.CaptureFixture
    ) -> None:
        """sc_flow.py is optional, so its absence is not worth warning about."""
        from sb_cli.fork import fork_experiment

        base = _make_base_dir(tmp_path)
        _run_scaffold(base, output_dir="mk_src")

        new_dir = fork_experiment("mk_src", "mk_fork", base)

        assert not (new_dir / "sc_flow.py").exists()
        assert "sc_flow.py" not in capsys.readouterr().out

    def test_builder_flag_reaches_the_config(self, tmp_path: Path) -> None:
        """The --builder flag is what a user types, so it is what is tested.

        Every other test here builds an ExperimentConfig directly, which would
        stay green if the argparse wiring dropped the flag on the floor.
        """
        import sys
        from unittest.mock import patch

        from sb_cli.__main__ import main

        base = _make_base_dir(tmp_path)
        argv = [
            "sb-cli",
            "init",
            "--output_dir",
            "cli_exp",
            "--builder",
            "siliconcompiler",
            "--base_dir",
            str(base),
        ]
        with patch.object(sys, "argv", argv):
            main()

        exp_dir = base / "experiments" / "cli_exp"
        assert (exp_dir / "sc_flow.py").exists()
        assert (exp_dir / "Makefile").exists()

    @pytest.mark.sc
    def test_sdc_is_rewritten_when_the_clock_period_changes(
        self, tmp_path: Path
    ) -> None:
        """A stale SDC would hold high-level synthesis, synthesis and
        place-and-route to a period nobody asked for, so it is rewritten -- and
        an edit made against the period still in force is not."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="sdc_exp", clock_period=5.0, builder="siliconcompiler"
        )

        namespace = _load_sc_flow(exp_dir)
        namespace["write_constraints"](1.0)
        sdc = exp_dir / namespace["SDC"]
        assert "-period 5.0" in sdc.read_text()

        # An edit survives a rerun at the same period.
        sdc.write_text(sdc.read_text() + "# hand edit\n")
        namespace["write_constraints"](1.0)
        assert "# hand edit" in sdc.read_text()

        # A different period does not.
        namespace["CLOCK_PERIOD"] = 2.0
        namespace["write_constraints"](1.0)
        text = sdc.read_text()
        assert "-period 2.0" in text
        assert "-period 5.0" not in text


# ---------------------------------------------------------------------------
# Stage alias targets
# ---------------------------------------------------------------------------


class TestStageTargets:
    def test_makefile_declares_phony_stage_aliases(self, tmp_path: Path) -> None:
        """Bambu experiments get an alias for every stage bambu can reach."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="alias_exp")

        mk = (exp_dir / "Makefile").read_text()
        assert ".PHONY: all llvm verilog simulation gds" in mk

    @pytest.mark.parametrize("stage", ["llvm", "verilog", "simulation", "gds"])
    def test_stage_alias_matches_resolve_target(
        self, tmp_path: Path, stage: str
    ) -> None:
        """Aliases come from the same source as TARGET, never hand-copied."""
        from sb_cli.flow import resolve_target

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir=f"alias_{stage}", flow="transformed", device="nangate45"
        )

        expected = resolve_target("transformed", "bambu", stage, device="nangate45")
        assert f"{stage}: {expected}" in (exp_dir / "Makefile").read_text()

    def test_cpu_backend_gets_no_gds_alias(self, tmp_path: Path) -> None:
        """A backend that cannot reach gds never advertises it."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="cpu_alias", backend="cpu", stage="binary"
        )

        mk = (exp_dir / "Makefile").read_text()
        assert "binary: " in mk
        assert "gds: " not in mk

    def test_gds_alias_explains_itself_for_a_device_without_openroad(
        self, tmp_path: Path
    ) -> None:
        """xcu280 has no OpenROAD scripts, so `make gds` should say so."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="xcu_alias", device="xcu280-2Lfsvh2892-VVD"
        )

        mk = (exp_dir / "Makefile").read_text()
        assert "No synthesis path for device xcu280-2Lfsvh2892-VVD" in mk
        assert "6_final.gds" not in mk

    def test_scripts_dir_points_at_real_mkinc_files(self, tmp_path: Path) -> None:
        """SCRIPTS_DIR must resolve from any base_dir, not just benches/."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="scripts_exp")

        line = next(
            ln
            for ln in (exp_dir / "Makefile").read_text().splitlines()
            if ln.startswith("SCRIPTS_DIR")
        )
        scripts = Path(line.split("=", 1)[1].strip())
        assert (scripts / "mkinc" / "soda_to_llvm.mk").is_file()


# ---------------------------------------------------------------------------
# Transform schedule libraries (--default_ts)
# ---------------------------------------------------------------------------


class TestTransformSchedules:
    def test_available_schedules_lists_simple_and_alo_soda(self) -> None:
        from sb_cli.schedules import available_schedules

        assert available_schedules() == ["simple", "alo_soda"]

    def test_simple_none_is_still_the_noop_template(self, tmp_path: Path) -> None:
        """The default path is untouched by the schedule library."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(base, output_dir="simple_none")

        xfm = (exp_dir / "transform.mlir").read_text()
        assert "transform.yield" in xfm
        assert "apply_registered_pass" not in xfm

    def test_simple_recipe_still_copies_the_recipe_schedule(
        self, tmp_path: Path
    ) -> None:
        """--default_ts simple keeps using the recipe's own schedule verbatim."""
        from sb_cli.recipes import resolve_recipe

        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base, output_dir="simple_hwc", instrumentation="hw-counters"
        )

        recipe = resolve_recipe("hw-counters")
        assert recipe is not None
        assert (exp_dir / "transform.mlir").read_text() == (
            recipe.transform_mlir.read_text()
        )

    def test_alo_soda_none_copies_the_bare_schedule(self, tmp_path: Path) -> None:
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="alo_none",
            benchmark_name="gemm",
            flow="transformed",
            default_ts="alo_soda",
        )

        xfm = (exp_dir / "transform.mlir").read_text()
        assert "tile_using_for" in xfm
        assert "convert-linalg-to-affine-loops" in xfm
        assert "soda-instr" not in xfm

    def test_alo_soda_splices_instrumentation_after_tiling(
        self, tmp_path: Path
    ) -> None:
        """The load-bearing invariant: instrumentation runs last.

        The instrumentation passes walk scf::ForOp only, and the loops they are
        meant to annotate are the scf.for tile loops `tile_using_for` produces.
        Those survive the rest of the schedule -- the affine lowering rewrites
        only linalg ops, and the unrolls target affine.for -- so the pass has to
        come after tiling but is free to come last.

        It must also come last: the pass declares a `func.func private` for the
        IP call, so a `match ops{["func.func"]}` running after it binds two
        funcs, and `apply_registered_pass` then sets its results twice and
        aborts soda-opt. Moving this splice earlier crashes the build.
        """
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="alo_hwc",
            benchmark_name="gemm",
            flow="transformed",
            instrumentation="hw-counters",
            default_ts="alo_soda",
        )

        # Comments are stripped: the spliced block explains itself by naming
        # the very ops this asserts on, which would otherwise match first.
        code = [
            ln
            for ln in (exp_dir / "transform.mlir").read_text().splitlines()
            if not ln.lstrip().startswith("//")
        ]
        joined = "\n".join(code)
        instr = joined.index("soda-instr-hw-counters-at-loop-bounds")
        assert instr > joined.rindex("tile_using_for"), "must run after tiling"
        # Nothing may re-match func.func after the instrumentation pass.
        assert 'match ops{["func.func"]}' not in joined[instr:]

    def test_alo_soda_still_wires_the_recipe_ips(self, tmp_path: Path) -> None:
        """IPs come from the recipe whichever schedule was selected."""
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="alo_ips",
            benchmark_name="gemm",
            flow="transformed",
            instrumentation="hw-counters",
            default_ts="alo_soda",
        )

        assert (exp_dir / "IPs" / "sodaInstrHWCounters.v").is_file()
        assert "BAMBU_IP_INTEGRATION=true" in (exp_dir / "Makefile").read_text()

    def test_polybench_kernels_have_a_full_alo_soda_mini_set(self) -> None:
        """65 files: 13 bare schedules plus one per instrumentation recipe."""
        from benches import catalog
        from sb_cli.schedules import resolve_schedule

        recipes = [
            "none",
            "assert",
            "change-location",
            "change-location-exposed-ports",
            "hw-counters",
        ]
        # The schedules cover the PolyBench suite; the other suites have none.
        kernels = [
            name for name, bench in catalog.available().items()
            if ".PolyBenchPyTorch." in bench.package
        ]
        assert len(kernels) == 13
        for kernel in kernels:
            for recipe in recipes:
                path = resolve_schedule(
                    "alo_soda",
                    benchmark=kernel,
                    dataset="MINI",
                    instrumentation=recipe,
                )
                assert path is not None and path.is_file(), f"{kernel}+{recipe}"

    def test_every_merged_schedule_names_its_pass(self) -> None:
        from sb_cli.schedules import resolve_schedule

        passes = {
            "assert": "soda-instr-scf-for-assert-bounds",
            "change-location": "soda-instr-change-location",
            "change-location-exposed-ports": "soda-instr-change-location",
            "hw-counters": "soda-instr-hw-counters-at-loop-bounds",
        }
        for recipe, pass_name in passes.items():
            path = resolve_schedule(
                "alo_soda",
                benchmark="gemm",
                dataset="MINI",
                instrumentation=recipe,
            )
            assert path is not None
            assert pass_name in path.read_text()

    def test_alo_soda_rejects_a_dataset_it_has_no_schedules_for(
        self, tmp_path: Path
    ) -> None:
        base = _make_base_dir(tmp_path)
        with pytest.raises(ValueError, match="MINI"):
            _run_scaffold(
                base,
                output_dir="alo_large",
                benchmark_name="gemm",
                dataset="LARGE",
                flow="transformed",
                default_ts="alo_soda",
            )

    def test_alo_soda_rejects_a_recipe_with_no_merged_variant(
        self, tmp_path: Path
    ) -> None:
        """esp and vector-dot anchor on builtin.module, so they are not merged."""
        base = _make_base_dir(tmp_path)
        with pytest.raises(ValueError, match="vector-dot"):
            _run_scaffold(
                base,
                output_dir="alo_vdot",
                benchmark_name="gemm",
                flow="transformed",
                instrumentation="vector-dot",
                default_ts="alo_soda",
            )

    def test_alo_soda_requires_a_benchmark_name(self, tmp_path: Path) -> None:
        base = _make_base_dir(tmp_path)
        with pytest.raises(ValueError, match="--benchmark_name"):
            _run_scaffold(
                base,
                output_dir="alo_nobench",
                benchmark_name=None,
                flow="transformed",
                default_ts="alo_soda",
            )

    def test_flow_py_records_the_schedule(self, tmp_path: Path) -> None:
        base = _make_base_dir(tmp_path)
        exp_dir = _run_scaffold(
            base,
            output_dir="alo_flowpy",
            benchmark_name="gemm",
            flow="transformed",
            default_ts="alo_soda",
        )

        assert 'default_ts: str = "alo_soda"' in (exp_dir / "flow.py").read_text()


class TestLcsArtifacts:
    @pytest.mark.parametrize("kernel", ["bicg", "mvt"])
    def test_multiple_results_get_distinct_destinations(self, tmp_path: Path, kernel: str) -> None:
        import subprocess
        import sys

        base = _make_base_dir(tmp_path)
        exp = _run_scaffold(base, output_dir="multi", benchmark_name=kernel)
        header = exp / "testdata.h"
        subprocess.run(
            [sys.executable, str(exp / "torchscript.py"), "--emit-testdata", str(header)],
            check=True, capture_output=True, text=True,
        )
        text = header.read_text()
        assert "#define TD_OUT_N   80" in text
        assert "td_out, (td_out + " in text
        assert "single-output kernels only" not in text

    def test_fixture_holds_the_inputs_and_the_result(self, tmp_path: Path) -> None:
        """--emit-fixture writes what examples/esp-validation/native-dma/capture.py reads."""
        import json
        import sys

        import numpy as np

        base = _make_base_dir(tmp_path)
        exp = _run_scaffold(base, output_dir="fixture", benchmark_name="gemm")
        out = tmp_path / "fixture"
        subprocess.run(
            [sys.executable, str(exp / "torchscript.py"), "--emit-fixture", str(out)],
            check=True, capture_output=True, text=True,
        )
        spec = json.loads((out / "fixture.json").read_text())
        args = [np.fromfile(out / a["file"], dtype="<f4") for a in spec["arguments"]]
        assert [a.size for a in args] == [a["elements"] for a in spec["arguments"]]
        alpha, beta, c, a, b = args
        expected = alpha[0] * a.reshape(20, 30) @ b.reshape(30, 25) + beta[0] * c.reshape(20, 25)
        reference = np.fromfile(out / "reference.bin", dtype="<f4")
        assert spec["outputs"] == reference.size == 500
        np.testing.assert_allclose(reference, expected.ravel(), rtol=1e-5)
