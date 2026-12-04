# The `cpu` and `esp` backends for `sb-cli`

## Generated load/compute/store accelerators

The `esp` backend now builds the matching host and accelerator from the same
outlined kernel. Shapes and DMA offsets remain compile-time constants. Each
benchmark needs its own generated IP and matching ESP SoC/bitstream.

`--backend esp` requires `--esp_mode`: `single-kernel`, described below, keeps
fixed shapes and offsets; `reusable` generates one run-time-configurable engine
per operator family and a host that invokes them. [ESPFlow.md](ESPFlow.md) is
the guide to both modes and their `sb-cli init` options;
[ESPReusableOperators.md](ESPReusableOperators.md) records the design of the
invocation mechanism.

```sh
sb-cli init --benchmark_name gemm --dataset MINI --dtype float32 \
  --flow transformed --backend esp --esp_mode single-kernel --esp_profile --stage object \
  --device xc7vx485t-2ffg1761 --clock_period 20 --output_dir gemm_lcs
make -C benches/experiments/gemm_lcs object cpu-baseline-object
```

The container needs the plugin built and `MLIR_PLUGIN_PATH`/`SODAP_DIR` set as
described in [ESPFlow.md](ESPFlow.md). Bambu must support the dataflow
architecture XML and `ac_channel` operations used by this pipeline. The local
validation used `agostini01/soda-trixie:v19.03`; each HLS output records
`bambu-version.txt`, the command and input checksums.

The `object` stage builds both `06_kernel_riscv.o` and `06_verilog.v`; the
`verilog` alias can also request just RTL. All generated artifacts are under
`output/esp/<flow>/` (`transformed` in the example; the CLI default is `baseline`):

| Artifact | Purpose |
|---|---|
| `outlined.mlir`, `kernel.mlir`, `argument_order.txt` | Common kernel and the actual argument permutation used by both builds |
| `05_hw_acc.ll`, `architecture.xml` | Bambu inputs |
| `05_kernel_riscv.ll`, `06_kernel_riscv.o`, `esp-app/` | Offload host and staged baremetal application |
| `05_cpu_baseline.ll`, `cpu-baseline/06_kernel_riscv.o`, `cpu-baseline/esp-app/` | The same tiled/fused kernel executed on the RISC-V processor |
| `testdata.h` | Inputs and PyTorch golden results; all returned tensors are checked |
| `layout.txt` | Selected physical word stride and profiling mode |
| `bambu_syn/` | Generated RTL, support modules and memory initialization files; see `rtl-files.txt` and `rtl.sha256` |

The CPU baseline uses the same outlined function and argument order. It measures
the generated CPU implementation, not a tuned BLAS library. The generated HLS
C testbench precedes DMA conversion and does not have the stream-top ABI, so the
new HLS target deliberately does not pass it to `--generate-tb`.

`--esp_profile` inserts whole-function calls to `esp_prof_begin/end(7)` in
both host variants, and measures allocation (5), packing (1), accelerator
start/wait (2) and unpacking (3) in the offload. The application retains its
outer timer (0); it does not nest the same profiler ID. The whole offload
includes cleanup and profiling overhead. Start/wait includes runtime launch
work such as cache handling, where applicable. Compare region 7, or the outer
region 0, between the two applications on the same ESP processor/clock/cache
configuration. Comparing just region 2 against the CPU excludes offload overhead.
Native runs report nanoseconds; RISC-V runs report cycles. Native times are not
FPGA speedup measurements. Profiling on and off are two experiments.

The DMA layout is the packed 64-bit one: two 32-bit values per beat, with
beat-aligned row strides. The host and the accelerator are generated together
with the same layout. Never mix a host and an accelerator from different runs.

The host conservatively copies all arguments in, including outputs, before
launch. This preserves read/write arguments and untouched portions of partial
outputs. Removing output copies requires a proof of complete overwrite.

When building the staged offload application inside ESP, supply
`SODAP_ESP_DEVICE_ID` and `SODAP_ESP_DEVICE_NAME` from the generated socket's XML
as Make variables. The application rejects an unspecified device. For the existing validation socket these were
`0x07a` and `sld,sqr_bambu`; another socket may use different values. The
`binary` stage still requires ESP's SoC build environment and RISC-V support
libraries. An object or successful HLS run does not establish full-system
correctness.

## The cpu backend: the numeric check

```bash
pixi run sb-cli init --benchmark_name PolyBenchPyTorch.linear_algebra.blas.gemm \
    --dataset MINI --dtype float32 --flow baseline \
    --backend cpu --stage simulation --output_dir cpu_gemm_mini_ref
cd benches/experiments/cpu_gemm_mini_ref && pixi run make && pixi run make check
```

```
kernel=gemm dataset=MINI dtype=float32 elements=500 tol=0.001
TEST PASSED (max error: 1.90735e-06)
```

This validates the whole path — torch, TOSA, linalg, soda-opt, LLVM, native
code — against PyTorch's own answer for the same inputs. It works for any
`--flow`.

## What each stage builds

| `--stage` | `bambu` | `cpu` | `esp` |
|---|---|---|---|
| `llvm` | `output/05_llvm_<flow>.ll` | same | `output/esp/<flow>/05_kernel_riscv.ll` + `05_hw_acc.ll` |
| `object` | — | — | `output/esp/<flow>/06_kernel_riscv.o` + `esp-app/` + `06_verilog.v` |
| `binary` | — | `output/cpu/<flow>/06_kernel` | `output/esp/<flow>/07_kernel.riscv` |
| `verilog` | `output/bambu/<flow>/06_verilog.v` | — | `output/esp/<flow>/06_verilog.v` |
| `simulation` | `output/bambu/<flow>/07_results.txt` | `output/cpu/<flow>/07_results.txt` | — |
| `gds` | ORFS `6_final.gds` | — | — |

The `esp` column is the single-kernel mode; [ESPFlow.md](ESPFlow.md) lists the
reusable-mode targets. A pair with no entry is rejected by
`sb_cli.flow.resolve_target`, naming the stages that backend does reach.

## The test data

The driver is one fixed file, `scripts/lib/soda_testbench_main.c`. Everything
kernel-specific is in the `output/testdata.h` that `torchscript.py
--emit-testdata` generates: the inputs from the kernel's own `init_array`, the
golden from running the PyTorch model on them, and the macros `TD_CALL` and
`TD_DECL` that spell the call, since C cannot express a variable arity.

`TD_CALL` is where a subtlety lives. `-soda-outline-bambu-code` orders
`forward_kernel`'s parameters **by first use inside the outlined region**, not by
`@forward`'s signature — for gemm it turns `(alpha, beta, C, A, B, out)` into
`(A, B, alpha, beta, C, out)`. Calling in signature order compiles, runs, and
quietly computes something else. `scripts/kernel_arg_order.sh` reads the
permutation off the `soda.launch_func` the outliner leaves behind, and the
Makefile rule hands it to `--emit-testdata`.

This needs a benchmark, so an experiment scaffolded without `--benchmark_name`
cannot use either backend — `torchscript_default.py` has no `init_array` to draw
inputs from.

`--dtype float16` is rejected: it has no portable C spelling and the kernel is
compiled as-is rather than through a half-float library. `float32` and `float64`
both work.

## Toolchain

| | Provided by |
|---|---|
| host compile and link (`cpu`) | `clang` on `PATH`; override with `CC` |
| RISC-V object (`esp`) | the same `clang` — `--target=riscv64-unknown-elf -march=rv64imafdc -mabi=lp64d`, overridable as `RISCV_TARGET` / `RISCV_MARCH` / `RISCV_MABI` |
| the ESP runtime | an ESP checkout: `esp_accelerator.h`, `esp_probe.h`, `probe()`, `aligned_malloc()`, `common_bare.mk` |

Only the third is missing from this container, which is why `object` is the
deepest `esp` stage that can be built here.

## Not covered

`sb-cli collect`'s collectors all read `output/bambu/**`, so they find nothing
for a cpu or esp run. Collecting the max error, the pass/fail and the launch
count is a natural next step.
