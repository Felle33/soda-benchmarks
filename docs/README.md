# Documentation

## sb-cli

- [SiliconCompilerBackend.md](SiliconCompilerBackend.md): the `--builder` option and the SiliconCompiler build script.
- [Intrumentation.md](Intrumentation.md): custom IPs and their instantiation from MLIR transform recipes.
- [AgenticPolybenchRunner.md](AgenticPolybenchRunner.md): the Claude Code plugin that runs PolyBench synthesis experiments.

## ESP

Start with [ESPFlow.md](ESPFlow.md).

- [ESPFlow.md](ESPFlow.md): PyTorch to ESP accelerators and host code, in the single-kernel and reusable modes:
  `sb-cli` options, tile selection, HLS, RTL tests, the binary stage and known limitations.
- [ESPBackend.md](ESPBackend.md): the `cpu` and `esp` backends of `sb-cli`: artifacts, profiling regions, stage
  targets, test data and toolchain.
- [ESPReusableOperators.md](ESPReusableOperators.md): the design of the reusable invocation, where one accelerator
  runs with different shapes and operand addresses.

### Results

These were measured on revisions before this branch; each records its own revisions and evidence.

- [ESPReuseLCSIntegration.md](ESPReuseLCSIntegration.md): ResNet-18 with reusable engines on VC707, 1.32× faster
  than the sequential engines (7 November 2026).
- [ESPFinalIntegration.md](ESPFinalIntegration.md): ten PolyBench kernels in both modes through component and
  full-system RTL simulation, no FPGA runs (12 November 2026); data in
  [ESPFinalIntegrationResults.json](ESPFinalIntegrationResults.json).
