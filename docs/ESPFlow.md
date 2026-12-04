# ESP flow: accelerators and host code from PyTorch

This flow compiles a PyTorch program into streaming accelerators (through Bambu HLS) and the host code that
invokes them on a tiled ESP SoC. Every accelerator is a set of concurrent load, compute and store processes that
exchange tiles through local memories and issue their own DMA requests.

There are two modes:

| Mode | Name | What is generated | Host |
|---|---|---|---|
| Single kernel | `single-kernel` | One accelerator for the complete computation, with tensor shapes fixed at compile time | One launch per run |
| Reusable | `reusable` | One engine per operator family present (GEMM, 2D convolution, element-wise addition); shapes and addresses are run-time parameters | One launch per operator instance; reshape, transpose, pooling, concatenation and ReLU run on the CPU; any other operation is a compile-time error |

`sb-cli` with `--backend esp` is the one entry point. `sb-cli init` scaffolds an experiment directory with a
Makefile, and `make` runs the compiler script (`scripts/tosa_to_lcs.sh`), Bambu and the RISC-V build. The models
are the kernels of the benches catalog (`sb-cli list`): the PolyBench kernels and the CNNs of `benches/cnn`.

The mode and every compiler option are arguments of `sb-cli init`. They are written into the experiment's
Makefile and fixed there: neither the environment nor the `make` command line changes them, and another value is
another experiment. The defaults of the compiler options are those of `scripts/lcs/options.sh`; `sb-cli` passes
on only the options it is given.

## Prerequisites

- LLVM/MLIR 19 with `mlir-opt`, `soda-opt` and torch-mlir. The `agostini01/soda-trixie:v19.03` image provides
  them, and `examples/esp-validation/emilia/container.sh <command>` runs a command in it with this checkout at
  `/workspace` and the environment this guide assumes. The image does not contain the Bambu below (its own
  Bambu lacks the patches): the wrapper mounts the installation on the host at `/opt/bambu`, from
  `SODA_BAMBU_ROOT` (default `/opt/bambu`), and stops if there is none. `ESP_HANDOFF_ROOT/dependencies/python`
  must hold the `lit` Python package, which the image lacks. The header of the wrapper lists its variables.
- `sb-cli`: this repository installed in a Python environment (`pip install -e .` in a virtual environment, or
  `pixi install`), with `sb-cli` on `PATH`.
- Bambu with the patches this flow needs: fork `WilliamBaisi/PandA-bambu`, branch `esp-lcs-2026.11`
  (eight commits on upstream tag `2026.11`). Build it with Bambu's own CMake:

  ```bash
  git clone https://github.com/WilliamBaisi/PandA-bambu.git && cd PandA-bambu
  git checkout esp-lcs-2026.11 && git submodule update --init --recursive
  cmake -S . -B build -G Ninja -DPANDA_ENABLE_RELEASE=OFF -DPANDA_ENABLE_ASSERTS=ON \
    -DCMAKE_INSTALL_PREFIX=/opt/bambu -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 \
    -DPANDA_MIN_CLANG_VERSION=19.0.0 -DPANDA_MAX_CLANG_VERSION=20.0.0
  cmake --build build && cmake --install build
  ```

  Bambu needs its Clang 19.1.7 distribution, `clang+llvm-19.1.7-x86_64-linux-gnu-compat.tar.xz` from
  `https://release.bambuhls.eu/compiler/` (Bambu's `share/panda/compiler-download.sh` fetches it). Unpack it as
  `/opt/bambu/compilers/clang-19/` with the `clang-19/bin` launcher links, and have `clang-19/bin` on `PATH`
  when configuring Bambu.
- `SODAP_BAMBU_ROOT` (CMake option of the plugin) names the Bambu root, `/opt/bambu` in this guide. The plugin
  uses `<root>/include/panda` and `<root>/compilers/clang-19/bin/clang++-19`.

Install Bambu at `/opt/bambu` (the container wrapper mounts it there) to reproduce reference outputs exactly: the
generated hardware LLVM and `architecture.xml` contain the absolute path of Bambu's `ac_channel.h`. Installations
at other paths produce outputs that differ in that path, and only in that path.

## Build and test

```bash
cmake -G Ninja -S examples/soda-plugins -B build/plugin -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang-19 -DCMAKE_CXX_COMPILER=clang++ \
  -DMLIR_DIR=<llvm>/lib/cmake/mlir -DLLVM_DIR=<llvm>/lib/cmake/llvm -DSODAP_BAMBU_ROOT=/opt/bambu
cmake --build build/plugin
python3 -c 'from lit.main import main; main()' -sv build/plugin/test
```

The drivers load two plugin libraries: `MLIR_PLUGIN_PATH` (default `build/plugin/lib/SODAPlugin.so`) and
`SODAP_TOSA_PLUGIN` (default `SODATosaPlugin.so` beside the first). In an sb-cli experiment `make` resolves the
same two paths and depends on those files and on the transform library, so a rebuilt plugin or an edited library
regenerates the hardware. Work in a Git clone: the lowering records the commit of the compiler
(`git rev-parse HEAD`) and fails in an exported tree.

## Experiments with sb-cli

```bash
sb-cli init --benchmark_name gemm --dataset MINI --backend esp --esp_mode single-kernel --stage llvm \
  --device xc7vx485t-2ffg1761 --clock_period 20 --output_dir gemm_esp
make -C benches/experiments/gemm_esp
```

`sb-cli init` writes `benches/experiments/gemm_esp/` (`--base_dir` selects another place) and `make` builds the
stage chosen at `init`. Every stage is also a Make target, so `make -C <experiment> verilog` works in an
experiment scaffolded for `llvm`. `--device` and `--clock_period` are Bambu's device and clock period (ns).

| `sb-cli init` option | Default | Meaning |
|---|---|---|
| `--esp_mode` | required | `single-kernel` or `reusable` |
| `--esp_schedule` | `overlap` | `overlap` or `serial-tasks` |
| `--stage` | `verilog` | `llvm`: hardware LLVM and host. `verilog`: Bambu RTL. `object`: RTL and the RISC-V object of the host (single-kernel only). `binary`: the bare-metal executable for a configured ESP SoC (single-kernel only; see "The binary stage") |

| Stage | Single-kernel output, in `output/esp/<flow>/` | Reusable output, in `output/esp/<flow>/reusable/` |
|---|---|---|
| `llvm` | `05_hw_acc.ll`, `architecture.xml`, `05_kernel_riscv.ll`, `05_cpu_baseline.ll` | `host.ll`, `graph.json`, `parameters.bin`, `host-riscv.o`, `native.so` (the host with the runtime, for native checks; compiled again on every `make`), `engines/<name>/05_hw_acc.ll` and `architecture.xml` |
| `verilog` | `06_verilog.v` | `06_verilog.txt`, the list of `engines/<name>/bambu_syn/forward_kernel.v` |
| `object` | `06_kernel_riscv.o`, `06_verilog.v` | not available |
| `binary` | `07_kernel.riscv`, `07_kernel.bin` | not available |

The compiler options are options of `sb-cli init`, grouped by mode in `sb-cli init --help`. An option of the
other mode is an error of `sb-cli init`, which then creates nothing. A value is written into the Makefile as it
is given:

```make
override ESP_LOWERING_OPTIONS := --mode single-kernel --schedule serial-tasks --tile-sizes '[[4, 5, 10], [4, 5]]'
override ESP_TRANSFORM_FILE := $(SCRIPTS_DIR)/lcs/transform.mlir
override ESP_HLS_OPTIONS := --device xc7vx485t-2ffg1761 --clock-period 20.0
```

| `sb-cli init` option | Compiler option | Mode | Default |
|---|---|---|---|
| `--esp_schedule` | `--schedule` | both | `overlap` |
| `--esp_plm_bytes` | `--plm-bytes` | both | 327680 |
| `--esp_reuse_bytes` | `--reuse-bytes` | both | 262144 |
| `--esp_transform_file` | `--transform-file` | both | `scripts/lcs/transform.mlir` |
| `--esp_compute_lanes` | `--compute-lanes` | single-kernel | 64 |
| `--esp_tile_sizes` | `--tile-sizes` | single-kernel | the compiler's search |
| `--esp_profile` | `--profile true` | single-kernel | off |
| `--esp_dma_request_cycles`, `--esp_dma_word_cycles` | `--request-cycles`, `--word-cycles` | single-kernel | 64, 1 |
| `--esp_gemm_lanes`, `--esp_conv_lanes`, `--esp_add_lanes` | `--gemm-lanes`, `--conv-lanes`, `--add-lanes` | reusable | automatic, 64, 4 |
| `--esp_gemm_tile_sizes`, `--esp_conv_tile_sizes`, `--esp_add_tile_sizes` | `--gemm-tile-sizes`, `--conv-tile-sizes`, `--add-tile-sizes` | reusable | the compiler's selection |
| `--esp_fold_conv_affine` | `--fold-conv-affine true` | reusable | off |

```bash
sb-cli init --benchmark_name gemm --backend esp --esp_mode single-kernel --esp_schedule serial-tasks \
  --esp_profile --stage llvm --output_dir gemm_serial
sb-cli init --benchmark_name gemm --backend esp --esp_mode single-kernel \
  --esp_tile_sizes '[[4, 5, 10], [4, 5]]' --stage llvm --output_dir gemm_tiles
```

`scripts/run_polybench.sh <dataset>` scaffolds and builds the PolyBench kernels in single-kernel mode, one
experiment per schedule (`<kernel>-<dataset>-esp-<stage>-<schedule>`). The esp backend lowers ten of the
thirteen PolyBench kernels: atax, doitgen, gemm, gesummv, symm, syr2k, syrk, threemm, trmm and twomm. It does not
lower bicg, gemver and mvt (no tile candidate is accepted, or the kernel needs a transpose inside the accelerator);
the script skips these three and lists them.

`benches/operator_reuse` holds two kernels where one operator's result feeds the next: `twomm_mm` (`(A @ B) @ C`)
and `gemmreuse` (`H = A @ B; Y = H @ W`, both returned). The single-kernel mode does not lower `gemmreuse`.

### Models

A model is a catalog kernel: a directory `benches/<suite>/.../<kernel>/` holding `<kernel>.py`, with an
`nn.Module` whose constructor takes the dataset dimensions and an `init_array(**dims, dtype)` that returns the
inputs, and a `utils.py` of the suite with `generate_mlir`, `get_dataset_dimensions` and `resolve_dtype`. Inputs
are contiguous FP32 tensors and the model returns one FP32 tensor. `--dataset` selects the dimensions.

`benches/cnn` holds `resnet18`, `resnet34` and `squeezenet1_1` (torchvision, seeded random weights; `--dataset`
TEST, MINI, SMALL, MEDIUM and LARGE are 32, 64, 112, 160 and 224 pixel images) and `residual`, a small network with
two convolutions, a shortcut, pooling and a classifier (TEST and MINI 5x7, SMALL 16x16). The generated
`torchscript.py` of an experiment writes the TOSA input of the flow, and on request the test data of the binary
stage (`--emit-testdata`) and the inputs, the PyTorch result and `fixture.json` of the RTL test
(`--emit-fixture <directory>`).

## Single-kernel mode

```bash
sb-cli init --benchmark_name gemm --dataset MINI --backend esp --esp_mode single-kernel \
  --esp_schedule overlap --stage llvm --output_dir gemm_single
make -C benches/experiments/gemm_single
```

| Option | Default | Meaning |
|---|---|---|
| `--esp_schedule` | `overlap` | `overlap`: double-buffered tiles, transfers overlap computation. `serial-tasks`: one tile slot, load, compute and store take turns |
| `--esp_compute_lanes` | 64 | FP32 multiply-add units, divided among the kernel's contractions |
| `--esp_profile` | off | Add profiling counters: `esp_prof_begin`/`esp_prof_end` calls around the phases of the host and around the kernel of the CPU baseline. The hardware LLVM and `architecture.xml` are the same with and without it |
| `--esp_plm_bytes` | 327680 | Budget for local tile memory |
| `--esp_reuse_bytes` | 262144 | Budget for buffers that keep an intermediate result across tiles |
| `--esp_dma_request_cycles`, `--esp_dma_word_cycles` | 64, 1 | Cost model of one DMA request and one word, used only to rank tiles |

Tile selection: the compiler evaluates a small set of candidate tile sizes that divide the tensor dimensions
and fit the budgets, and takes the one with the lowest estimated DMA cycles, then the fewest compute iterations,
then the least storage. `tile_search.json` in the output directory lists every candidate.
`tile_sizes.txt` holds the selection: one list per tiled operation, one size per loop, 0 for a loop that is not
tiled.

`--esp_tile_sizes` gives the tile sizes instead, in that same notation, so a reported selection can be passed back
as it is. The search is then not run. Giving the sizes the search selects reproduces its output byte for byte.

```bash
sb-cli init --benchmark_name gemm --dataset MINI --backend esp --esp_mode single-kernel \
  --esp_tile_sizes '[[4, 5, 10], [4, 5]]' --stage llvm --output_dir gemm_4x5
```

GEMM MINI computes a 20x25 result from a 20x30 and a 30x25 matrix. The first list tiles the product (rows,
columns, reduction), the second the scaling and addition that follows it. The search selects
`[[10, 0, 0], [10, 0]]`: ten rows at a time, whole columns and reduction. The sizes above cut 4x5 blocks and
the reduction in three steps; the accelerator needs less local memory (1,593 bytes against 18,823) and more transfers (37,146 cycles
against 9,090 in RTL simulation).

Given sizes go through the same checks as a candidate of the search, and the compiler stops with the reason if
they fail; it does not fall back to the search:

- the number of lists and the number of sizes in each must match the kernel's tiled operations and their loops;
- every size must divide its loop range (single-kernel mode has no partial tiles);
- tiles that meet in a buffer between two tasks must agree;
- the scheduled local storage must fit `--esp_plm_bytes`.

Buffers that keep an intermediate result across tiles (`--esp_reuse_bytes`) are decided after tiling, for the
given tiles. The transform file (`--esp_transform_file`) defines how operations are grouped into tasks; sizes
written in it are replaced by the selection or by `--esp_tile_sizes`.

Output, in `output/esp/<flow>/`: `05_hw_acc.ll` and `architecture.xml` (the input to Bambu),
`05_kernel_riscv.ll` (host), `05_cpu_baseline.ll` (the same program for the CPU, without tasks or tiling),
`compute_plan.json`, `compute_storage.json`, `tile_sizes.txt` and the intermediate MLIR.

## Reusable mode

```bash
sb-cli init --benchmark_name twomm --dataset MINI --backend esp --esp_mode reusable --stage llvm --output_dir twomm_reusable
sb-cli init --benchmark_name residual --dataset MINI --backend esp --esp_mode reusable --stage llvm --output_dir residual
sb-cli init --benchmark_name resnet18 --dataset LARGE --backend esp --esp_mode reusable --esp_fold_conv_affine \
  --stage llvm --output_dir resnet18
```

What a reusable-mode program may contain:

| Operation | Runs on | Conditions |
|---|---|---|
| Matrix product, `alpha*A*B + beta*C` | GEMM engine | Two-dimensional operands (batch of one) |
| 2D convolution with bias | Convolution engine | Dense (no groups), constant weights and bias, any kernel size, stride, padding and dilation |
| Addition of two tensors | Addition engine | Both operands have the shape of the result: no broadcasting |
| ReLU | Merged into the convolution or addition it follows directly; otherwise CPU | |
| Reshape, transpose (layout conversion) | CPU | Constant permutation |
| Max pooling, average pooling | CPU | Average pooling without padding |
| Concatenation | CPU | Two operands |

There is no general fallback to the CPU: any other operation (a multiplication, a subtraction, a sigmoid, ...)
stops the compilation with `error: operation has no ESP graph lowering`, at the operation.

A constant combined with a tensor is the usual case that needs attention, because PyTorch broadcasts it:

- `y + k` with `k` a scalar or one value per channel is a broadcast, which the addition engine does not do:
  `error: addition offload requires equal shapes; normalize broadcasting first`. A constant with the full shape of
  `y` is an ordinary addition and works.
- `conv(x) * k`, `conv(x) - k` and `conv(x) + k`, with `k` a scalar or one value per channel, are folded into the
  weights and bias of the convolution with `--esp_fold_conv_affine` (below), and only then. The constant must be
  applied directly to the convolution result, which has no other use: after a ReLU, or on a tensor that is not a
  convolution result, nothing is folded and the errors above remain.
- The fold works on the exported TOSA graph. torch-mlir turns the layout conversion around a convolution with a
  single channel into reshapes that stay between the convolution and the constant; such a constant is not folded
  either. With more than one channel the conversion is moved out of the way.

| Option | Default | Meaning |
|---|---|---|
| `--esp_schedule` | `overlap` | As in single-kernel mode: `overlap` uses two slots per tile buffer, `serial-tasks` one, with about half the local memory |
| `--esp_gemm_lanes` | automatic: 16 when the program has a convolution, otherwise 64 | Multiply-add units of the GEMM engine |
| `--esp_conv_lanes` | 64 | Multiply-add units of the convolution engine |
| `--esp_add_lanes` | 4 | Adders of the addition engine |
| `--esp_plm_bytes` | 327680 | Local memory budget of each engine |
| `--esp_fold_conv_affine` | off | Fold a constant per-channel multiply, subtract or add that follows a convolution into its weights and bias. This is what removes batch normalization from an inference graph. It reassociates FP32 arithmetic, see below |

FP32 semantics: by default the compiled program performs the operations of the PyTorch program in the same
order: nothing is folded, and a constant applied to a convolution result is one of the cases above. With
`--esp_fold_conv_affine` the compiler rewrites `conv(x, w, b) * s + c` into `conv(x, w*s, b*s + c)`. The two round
differently, and when the bias and the convolution sum cancel the results can differ by more than the usual
tolerance, so the option is a choice of the user and its results must be validated with the tolerances of the
model. A network with batch normalization, such as the ResNets, needs it: without the option the compiler stops
at the unfolded multiply and says so. The CNN results of the accompanying paper were obtained with it.

Tile selection: shapes are unknown at compile time, so each engine gets one tile from its budgets alone. For GEMM
and convolution the lanes form a near-square register block, and among power-of-two tiles from 8 to 128 that
fit the memory budget the compiler takes the one with the most multiply-adds per loaded value (ties: longer
reduction, then less storage). 64 lanes and 327680 bytes give a 128x64x64 tile. Addition uses one row of up to
4096 elements. Partial tiles at the edges of a tensor are handled at run time. Each engine reports its tile in
`engines/<name>/tile_sizes.txt`: `[[128, 64, 64]]` (M, N, K) for GEMM, `[[1, 128, 64, 64]]` for convolution,
`[[1, 4096]]` for addition.

`--esp_gemm_tile_sizes`, `--esp_conv_tile_sizes` and `--esp_add_tile_sizes` give an engine's tile instead, in that
notation. Giving the selected tile reproduces the engine byte for byte. The host does not depend on the tiles.

```bash
sb-cli init --benchmark_name gemm --dataset MINI --backend esp --esp_mode reusable \
  --esp_gemm_tile_sizes '[[64, 64, 64]]' --stage llvm --output_dir gemm_64
```

A given tile passes the same admission as the compiler's selection, so the tile an engine reports is always
accepted and reproduces it. A tile is rejected, with the reason, if it has the wrong form for its family, if M or
N is not a multiple of the register block of the lanes (8x8 for 64 lanes), if its storage exceeds
`--esp_plm_bytes`, if a size exceeds 2^20, if an addition row exceeds 4096 elements, or if the program has no
engine of that family. An addition row need not be a multiple of the lanes. A given tile can be smaller than
every tile the selection considers: 8x8x1 fits a budget of 6000 bytes, under which the selection itself finds
nothing.

Output, in `output/esp/<flow>/reusable/`: `engines/<name>/05_hw_acc.ll` and `architecture.xml` for each engine,
`host.ll` and `host-riscv.o`, `graph.json` (the ordered launches and buffers) and `parameters.bin`.

## Host side and the layout contract

Host and hardware are generated from the same program and share one contract:

- Arguments keep the order of the PyTorch `forward` signature.
- FP32 values are packed two per 64-bit DMA beat. Every row starts on a beat boundary.
- A single-kernel host allocates the buffers, packs the inputs, launches the accelerator once and unpacks.
- A reusable-mode host keeps all tensors in one shared arena. Before each launch it writes a descriptor
  (dimensions, addresses, row pitch, optional coefficients) that the engine reads through DMA. Intermediate
  results stay in memory between launches.

The run-time library is in `examples/soda-plugins/lib/sodap/ExecutionEngine`.

## HLS

`make verilog` runs Bambu with the device and clock period given to `sb-cli init`. By hand:

```bash
bash scripts/ll_to_verilog_esp_version.sh <output>/05_hw_acc.ll forward_kernel \
  --device xc7vx485t-2ffg1761 --clock-period 20
```

This runs Bambu on the hardware LLVM and its `architecture.xml` and writes `bambu_syn/` next to them. For a
reusable engine pass `engines/<name>/05_hw_acc.ll`. Without `--clock-period` the script uses Bambu's default of
10 ns; without `--device`, Bambu's default device. `BAMBU_BIN` selects the Bambu binary.
The arithmetic budget reaches Bambu from `bambu_fp_constraints.txt`, which the compiler writes beside the
hardware LLVM (one `-C=` argument per line). The script refuses a design whose file is missing or empty; the
earlier generators in `scripts/reusable_nn`, which have no budget, write the single line `# unbudgeted`.
Bambu's RTL text is not identical from run to run (internal names and their order vary). Compare designs by the
hardware LLVM, and check RTL by simulation.

## RTL test of a single-kernel accelerator

`examples/esp-validation/native-dma` tests one accelerator in RTL against the PyTorch result. `capture.py`
executes the generated host natively, with the tiled kernel in place of the accelerator, compares the output with
the PyTorch reference and records the DMA memory before and after. `run-component.py` then simulates the Bambu
RTL behind the DMA adapter on that memory image, without stalls and with the DMA held for 50000 cycles, and
compares every output word.

```bash
sb-cli init --benchmark_name gemm --dataset MINI --backend esp --esp_mode single-kernel --esp_schedule overlap \
  --stage verilog --device xc7vx485t-2ffg1761 --clock_period 20 --output_dir gemm_rtl
exp=benches/experiments/gemm_rtl root=/tmp/gemm-rtl
make -C $exp
mkdir -p $root && ln -s $(realpath $exp/output/esp/baseline) $root/overlap
(cd $exp && python torchscript.py --emit-fixture $root/src)
python3 examples/esp-validation/native-dma/capture.py $root $root/src
python3 examples/esp-validation/native-dma/run-component.py $root --variant overlap --wrapper thin
```

The harness looks for the design in `$root/overlap` whatever its schedule: for the serial schedule change only
`--esp_schedule serial-tasks`. The results are `$root/capture/result.json` and
`$root/components/overlap/thin/result.json`, with the cycle counts. `run-component.py` uses Icarus Verilog
(`iverilog`, `vvp`), which the container image does not have; run that last command where it is installed.
The other commands need the container.

## RTL tests of the reusable engines

`examples/esp-validation/networks` holds a Verilator harness that drives one generated engine through the
unchanged DMA adapter (`examples/esp-validation/native-dma/packed_dma64.sv`), with several invocations of
different shapes on the same RTL. Each test runs twice: without stalls, and with the DMA held for 50000
cycles before each invocation (`--stalls` changes this).

```bash
sb-cli init --benchmark_name residual --dataset MINI --backend esp --esp_mode reusable --stage verilog \
  --device xc7vx485t-2ffg1761 --clock_period 20 --output_dir residual_rtl
make -C benches/experiments/residual_rtl
engines=benches/experiments/residual_rtl/output/esp/baseline/reusable/engines out=/tmp/residual

# Addition: four invocations (odd rows, a tile boundary, ReLU, IEEE special values)
python3 examples/esp-validation/networks/add_capture.py $out/add-capture
python3 examples/esp-validation/networks/operator_rtl.py $engines/add_default $out/add-capture $out/add-rtl

# Convolution: nine invocations (kernel, stride, padding, channels and activation change)
python3 examples/esp-validation/networks/conv_capture.py $out/conv-capture
python3 examples/esp-validation/networks/conv_rtl.py $engines/conv_default $out/conv-capture $out/conv-rtl
```

The capture scripts write the DMA memory image before each invocation, the expected image and a mask of the
words the engine must write; expected values come from NumPy and PyTorch, not from the compiler. Each run
writes `result.json` with the status and the cycle count of every invocation. `operator_rtl.py` accepts any
capture in this format, so it also tests the GEMM engine; the tree has no generator of GEMM captures.

`baremetal_main.c` in the same directory is the entry point of a reusable-mode program on the board.

## The binary stage

`--stage binary` links the host of a single-kernel accelerator, the run-time library and a test driver into a
bare-metal executable for one configured ESP SoC. The reusable mode has no `binary` stage.

```bash
sb-cli init --benchmark_name gemm --dataset MINI --backend esp --esp_mode single-kernel --stage binary \
  --device xc7vx485t-2ffg1761 --clock_period 20 --output_dir gemm_binary
make -C benches/experiments/gemm_binary ESP_ROOT=<esp>/socs/<board> \
  SODAP_ESP_DEVICE_ID=0x07a SODAP_ESP_DEVICE_NAME=sld,sqr_bambu
```

- `ESP_ROOT` is the SoC directory of an ESP checkout, `<esp>/socs/<board>`, after the SoC was configured, not the
  checkout itself. The link reads `socgen/esp/.esp_config` (the processor, which must be Ariane, and the
  cache-line width) and compiles against the generated headers in `socgen/esp/` (`soc_defs.h`, `soc_locs.h`,
  `esplink.h`). From the checkout, `<esp>` = `ESP_ROOT/../..`, it uses
  `soft/common/drivers/baremetal/common_bare.mk`, the `probe`, `utils` and `monitors` driver sources, and
  `soft/ariane` (start-up code, linker script). Without these the stage stops with an error that names the
  missing file.
- `SODAP_ESP_DEVICE_ID` and `SODAP_ESP_DEVICE_NAME` identify the accelerator in that SoC: the ID is in
  `socketgen/sld_devices.vhd`, the name is the `compatible` string in `socgen/esp/riscv.dts`.
- The RISC-V GNU toolchain of the ESP checkout must be on `PATH` (`riscv64-unknown-elf-gcc` and `g++`;
  `CROSS_COMPILE` selects another prefix). The container image does not have it.
- ESP's own variables are used when given: `DESIGN_PATH` (then `ESP_ROOT` may be the ESP checkout),
  `BUILD_PATH`, `CPU_ARCH`, `CACHELINE_WIDTH`, `EXTRA_CFLAGS`.
- The stage is qualified with the GNU linker of ESP's RISC-V toolchain (the staged Makefile removes the ISA
  attribute section of the Clang-compiled kernel object, which the linker of ESP's GCC 8 rejects). The boot ROM
  jumps to the DRAM base of the SoC (`DRAM_BASE_ADDR` in `socgen/esp/esplink.h`, 0x80000000), where the flat
  binary is loaded, so the flat binary must begin with the instructions at `_start`. Every link is checked on
  the two files it exports: the ELF entry point and `_start` are the boot address; `_start` is loaded at the boot
  address (its physical address, not only its virtual one) and nothing is loaded below it; and the first bytes of
  `07_kernel.bin` are the bytes the ELF holds for `_start`. An image that fails is deleted and the stage fails.
  `ESP_LD=<linker>` selects another linker, but it is accepted only if it gives that image: `ld.lld` 16 with
  ESP's linker script puts data first and is refused. The check is about where the code is; it does not execute
  the image.

The outputs are `output/esp/<flow>/07_kernel.riscv` (ELF) and `07_kernel.bin`, copied from where ESP's makefile
wrote them. The build directory is `output/esp/<flow>/esp-app/build` unless `BUILD_PATH` names another; by
default nothing is written in the ESP checkout. `make` links again every time the binary is requested (about a
second for this kernel): the link depends on the configured SoC, its headers and linker script and on the
toolchain, which `make` cannot track, so nothing is assumed to be up to date. Every link removes the outputs of
the previous one first and rebuilds all objects; a link that fails leaves no executable. The executable calls the
kernel on the
inputs in `testdata.h`, compares the result with the PyTorch result and prints `TEST PASSED` or `TEST FAILED`.

ESP's `probe` driver allocates the DMA buffers from `0xa0100000`. For a full-system RTL simulation with a small
memory model, add ESP's own override to the `make` command, for 16 MiB:
`EXTRA_CFLAGS='-DOVERRIDE_DRAM_SIZE=16777216 -DDRAM_BASE=0x80000000'`.

## Known limitations

- Transfer-bound kernels (ATAX, GESUMMV) are limited by the rate of the generated load path, which accepts
  less than one DMA beat per cycle.
- In chains of products mapped to one accelerator (3MM), an intermediate that does not fit the reuse budget is
  recomputed for every tile that needs it.
- Single-kernel mode has no partial tiles: tile sizes must divide the tensor dimensions.
- The addition engine's tile is one row of at most 4096 elements.
- Only the 64-bit DMA width is qualified on FPGA.
- Four catalog kernels are not lowered in single-kernel mode: bicg, gemmreuse, gemver, mvt. For bicg and mvt,
  Bambu (`agostini01/soda-trixie:v19.03`) fails before generating RTL, with an `absl` hash-map `at` exception in
  `BuildVirtualPhi::InternalExec()`. gemver SMALL produced RTL but failed the numerical check (76 of 120 outputs,
  maximum absolute error 0.094 against a 1e-3 tolerance).
- ESP's native DMA socket serves one transaction at a time: once it accepts a write request it waits for that
  write's data before serving reads. A store therefore publishes its DMA request only after its producer's output
  is ready (`store-dma-admission.mlir`); a write published earlier deadlocks against the reads that compute its data.
- The `binary` stage exists for the single-kernel mode only and needs a configured ESP SoC and its RISC-V
  toolchain. The tests run the link wrapper with stand-in tools; a real link needs ESP.
- Reusable mode has no general CPU fallback and no broadcast addition; see the table in "Reusable mode".
- FP32 only.
