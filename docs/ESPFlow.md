# ESP flow: accelerators and host code from PyTorch

This flow compiles a PyTorch program into streaming accelerators (through Bambu HLS) and the host code that
invokes them on a tiled ESP SoC. Every accelerator is a set of concurrent load, compute and store processes that
exchange tiles through local memories and issue their own DMA requests.

There are two modes:

| Mode | Name | What is generated | Host |
|---|---|---|---|
| Single kernel | `single-kernel` | One accelerator for the complete computation, with tensor shapes fixed at compile time | One launch per run |
| Reusable | `reusable` | One engine per operator family present (GEMM, 2D convolution, element-wise addition); shapes and addresses are run-time parameters | One launch per operator instance; reshape, transpose, pooling, concatenation and ReLU run on the CPU; any other operation is a compile-time error |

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
same two paths, depends on those files and on the transform library in use (`LCS_TRANSFORM`, or the default),
and records the paths with the option values, so a rebuilt plugin, an edited library or a changed path
regenerates the hardware. Work in a
Git clone: the lowering records the commit of the compiler (`git rev-parse HEAD`) and fails in an exported tree.

## Single-kernel mode

```bash
python3 scripts/pytorch_to_esp.py \
  examples/esp-validation/reusable-gemm/operators/polybench_models.py \
  --model-options '{"kernel":"gemm","dataset":"MINI"}' \
  --mode single-kernel --schedule overlap --output <new directory>
```

The model file exports `create_model(**options) -> (torch.nn.Module, inputs)`. Inputs are contiguous FP32
tensors and the model returns one FP32 tensor. The output directory must not exist.

| Option | Default | Meaning |
|---|---|---|
| `--schedule` | `overlap` | `overlap`: double-buffered tiles, transfers overlap computation. `serial-tasks`: one tile slot, load, compute and store take turns |
| `--compute-lanes` | 64 | FP32 multiply-add units, divided among the kernel's contractions |
| `--profile` | off | Add profiling counters: `esp_prof_begin`/`esp_prof_end` calls around the phases of the host and around the kernel of the CPU baseline. The hardware LLVM and `architecture.xml` are the same with and without it. Single-kernel mode only |
| `--plm-bytes` | 327680 | Budget for local tile memory |
| `--reuse-bytes` | 262144 | Budget for buffers that keep an intermediate result across tiles |
| `--dma-request-cycles`, `--dma-word-cycles` | 64, 1 | Cost model of one DMA request and one word, used only to rank tiles |
| `--dma-width` | 64 | DMA data width in bits |

Tile selection: the compiler evaluates a small set of candidate tile sizes that divide the tensor dimensions
and fit the budgets, and takes the one with the lowest estimated DMA cycles, then the fewest compute iterations,
then the least storage. `generated/tile_search.json` lists every candidate.
`generated/tile_sizes.txt` holds the selection: one list per tiled operation, one size per loop, 0 for a loop
that is not tiled.

`--tile-sizes` gives the tile sizes instead, in that same notation, so a reported selection can be passed back
as it is. The search is then not run. Giving the sizes the search selects reproduces its output byte for byte.

```bash
python3 scripts/pytorch_to_esp.py \
  examples/esp-validation/reusable-gemm/operators/polybench_models.py \
  --model-options '{"kernel":"gemm","dataset":"MINI"}' \
  --mode single-kernel --tile-sizes '[[4, 5, 10], [4, 5]]' --output <new directory>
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
- the scheduled local storage must fit `--plm-bytes`.

Buffers that keep an intermediate result across tiles (`--reuse-bytes`) are decided after tiling, for the given
tiles. The transform file (`--transform-file` of `scripts/tosa_to_lcs.sh`) defines how operations are grouped
into tasks; sizes written in it are replaced by the selection or by `--tile-sizes`.

Output, under `<directory>/generated/`: `05_hw_acc.ll` and `architecture.xml` (the input to Bambu),
`05_kernel_riscv.ll` (host), `05_cpu_baseline.ll` (the same program for the CPU, without tasks or tiling),
`compute_plan.json`, `compute_storage.json`, `tile_sizes.txt` and the intermediate MLIR. The parent directory
holds the input fixtures (`arg*.bin`), the PyTorch reference output (`reference.bin`) and `fixture.json`.

## Reusable mode

```bash
python3 scripts/pytorch_to_esp.py \
  examples/esp-validation/reusable-gemm/operators/polybench_models.py \
  --model-options '{"kernel":"twomm","dataset":"MINI"}' --output <new directory>

python3 scripts/pytorch_to_esp.py examples/esp-validation/networks/smoke.py \
  --model-options '{"case":"residual"}' --output <new directory>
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
  weights and bias of the convolution with `--fold-conv-affine` (below), and only then. The constant must be
  applied directly to the convolution result, which has no other use: after a ReLU, or on a tensor that is not a
  convolution result, nothing is folded and the errors above remain.
- The fold works on the exported TOSA graph. torch-mlir turns the layout conversion around a convolution with a
  single channel into reshapes that stay between the convolution and the constant; such a constant is not folded
  either. With more than one channel the conversion is moved out of the way.

| Option | Default | Meaning |
|---|---|---|
| `--schedule` | `overlap` | As in single-kernel mode: `overlap` uses two slots per tile buffer, `serial-tasks` one, with about half the local memory |
| `--gemm-lanes` | automatic: 16 when the program has a convolution, otherwise 64 | Multiply-add units of the GEMM engine (`--compute-lanes` is accepted as a synonym) |
| `--conv-lanes` | 64 | Multiply-add units of the convolution engine |
| `--add-lanes` | 4 | Adders of the addition engine |
| `--plm-bytes` | 327680 | Local memory budget of each engine |
| `--conv-instance`, `--gemm-instance`, `--add-instance` | 0 | Device index of each engine on the SoC |
| `--graph-host-only` | off | Generate only the host of the program, no engines |
| `--fold-conv-affine` | off | Fold a constant per-channel multiply, subtract or add that follows a convolution into its weights and bias. This is what removes batch normalization from an inference graph. It reassociates FP32 arithmetic, see below |

FP32 semantics: by default the compiled program performs the operations of the PyTorch program in the same
order: nothing is folded, and a constant applied to a convolution result is one of the cases above. With
`--fold-conv-affine` the compiler rewrites `conv(x, w, b) * s + c` into `conv(x, w*s, b*s + c)`. The two round
differently, and when the bias and the convolution sum cancel the results can differ by more than the usual
tolerance, so the option is a choice of the user and its results must be validated with the tolerances of the
model. A network with batch normalization, such as the ResNets, needs it: without the option the compiler stops
at the unfolded multiply and says so. The CNN results of the accompanying paper were obtained with it.

Tile selection: shapes are unknown at compile time, so each engine gets one tile from its budgets alone. For GEMM
and convolution the lanes form a near-square register block, and among power-of-two tiles from 8 to 128 that
fit the memory budget the compiler takes the one with the most multiply-adds per loaded value (ties: longer
reduction, then less storage). 64 lanes and 327680 bytes give a 128x64x64 tile. Addition uses one row of up to
4096 elements. Partial tiles at the edges of a tensor are handled at run time. Each engine reports its tile in
`generated/engines/<name>/tile_sizes.txt`: `[[128, 64, 64]]` (M, N, K) for GEMM, `[[1, 128, 64, 64]]` for
convolution, `[[1, 4096]]` for addition.

`--gemm-tile-sizes`, `--conv-tile-sizes` and `--add-tile-sizes` give an engine's tile instead, in that
notation. Giving the selected tile reproduces the engine byte for byte. The host does not depend on the tiles.

```bash
python3 scripts/pytorch_to_esp.py \
  examples/esp-validation/reusable-gemm/operators/polybench_models.py \
  --model-options '{"kernel":"gemm","dataset":"MINI"}' \
  --gemm-tile-sizes '[[64, 64, 64]]' --output <new directory>
```

A given tile passes the same admission as the compiler's selection, so the tile an engine reports is always
accepted and reproduces it. A tile is rejected, with the reason, if it has the wrong form for its family, if M or
N is not a multiple of the register block of the lanes (8x8 for 64 lanes), if its storage exceeds `--plm-bytes`,
if a size exceeds 2^20, if an addition row exceeds 4096 elements, or if the program has no engine of that
family. An addition row need not be a multiple of the lanes. A given tile can be smaller than every tile the
selection considers: 8x8x1 fits a budget of 6000 bytes, under which the selection itself finds nothing.

Output, under `<directory>/generated/`: `engines/<name>/05_hw_acc.ll` and `architecture.xml` for each engine,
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

```bash
BAMBU_DEVICE=xc7vx485t-2ffg1761 BAMBU_CLOCK_PERIOD=20 \
  bash scripts/ll_to_verilog_esp_version.sh <directory>/generated/05_hw_acc.ll forward_kernel
```

This runs Bambu on the hardware LLVM and its `architecture.xml` and writes `bambu_syn/` next to them. For a
reusable engine pass `generated/engines/<name>/05_hw_acc.ll`. `BAMBU_BIN` selects the Bambu binary.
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
root=/tmp/gemm-rtl
python3 scripts/pytorch_to_esp.py \
  examples/esp-validation/reusable-gemm/operators/polybench_models.py \
  --model-options '{"kernel":"gemm","dataset":"MINI"}' \
  --mode single-kernel --schedule overlap --output $root/src
ln -s src/generated $root/overlap
BAMBU_DEVICE=xc7vx485t-2ffg1761 BAMBU_CLOCK_PERIOD=20 \
  bash scripts/ll_to_verilog_esp_version.sh $root/overlap/05_hw_acc.ll forward_kernel
python3 examples/esp-validation/native-dma/capture.py $root $root/src
python3 examples/esp-validation/native-dma/run-component.py $root --variant overlap --wrapper thin
```

The harness looks for the design in `$root/overlap` whatever its schedule: for the serial schedule change only
`--schedule serial-tasks`. The results are `$root/capture/result.json` and
`$root/components/overlap/thin/result.json`, with the cycle counts. `run-component.py` uses Icarus Verilog
(`iverilog`, `vvp`), which the container image does not have; run that last command where it is installed.
The other commands need the container.

## RTL tests of the reusable engines

`examples/esp-validation/networks` holds a Verilator harness that drives one generated engine through the
unchanged DMA adapter (`examples/esp-validation/native-dma/packed_dma64.sv`), with several invocations of
different shapes on the same RTL. Each test runs twice: without stalls, and with the DMA held for 50000
cycles before each invocation (`--stalls` changes this).

```bash
out=/tmp/residual
python3 scripts/pytorch_to_esp.py examples/esp-validation/networks/smoke.py \
  --model-options '{"case":"residual"}' --output $out
for engine in add conv; do
  BAMBU_DEVICE=xc7vx485t-2ffg1761 BAMBU_CLOCK_PERIOD=20 \
    bash scripts/ll_to_verilog_esp_version.sh $out/generated/engines/${engine}_default/05_hw_acc.ll forward_kernel
done

# Addition: four invocations (odd rows, a tile boundary, ReLU, IEEE special values)
python3 examples/esp-validation/networks/add_capture.py $out/add-capture
python3 examples/esp-validation/networks/operator_rtl.py \
  $out/generated/engines/add_default $out/add-capture $out/add-rtl

# Convolution: nine invocations (kernel, stride, padding, channels and activation change)
python3 examples/esp-validation/networks/conv_capture.py $out/conv-capture
python3 examples/esp-validation/networks/conv_rtl.py \
  $out/generated/engines/conv_default $out/conv-capture $out/conv-rtl
```

The capture scripts write the DMA memory image before each invocation, the expected image and a mask of the
words the engine must write; expected values come from NumPy and PyTorch, not from the compiler. Each run
writes `result.json` with the status and the cycle count of every invocation. `operator_rtl.py` accepts any
capture in this format, so it also tests the GEMM engine; the tree has no generator of GEMM captures.

`baremetal_main.c` in the same directory is the entry point of a reusable-mode program on the board.

## Known limitations

- Transfer-bound kernels (ATAX, GESUMMV) are limited by the rate of the generated load path, which accepts
  less than one DMA beat per cycle.
- In chains of products mapped to one accelerator (3MM), an intermediate that does not fit the reuse budget is
  recomputed for every tile that needs it.
- Single-kernel mode has no partial tiles: tile sizes must divide the tensor dimensions.
- The addition engine's tile is one row of at most 4096 elements.
- Only the 64-bit DMA width is qualified on FPGA.
- Four catalog kernels are not lowered by the esp backend: bicg, gemmreuse, gemver, mvt.
- The `binary` stage exists for the single-kernel mode only and needs a configured ESP SoC and its RISC-V
  toolchain. The tests run the link wrapper with stand-in tools; a real link needs ESP.
- Reusable mode has no general CPU fallback and no broadcast addition; see the table in "Reusable mode".
- FP32 only.
