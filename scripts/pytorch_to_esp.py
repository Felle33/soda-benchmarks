#!/usr/bin/env python3
"""Import a PyTorch factory and invoke the common ESP compiler pipeline.

The factory returns (nn.Module, tuple[Tensor, ...]). This driver exports input
fixtures/reference data and invokes tools; all architecture selection and IR
transformations belong to the compiler passes. No archived TOSA is consumed.
"""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', type=Path)
    p.add_argument('--factory', default='create_model')
    p.add_argument('--model-options', default='{}', help='JSON passed to the factory')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--compute-lanes', type=int, default=None,
                   help='FP32 multiply-add units of the single-kernel accelerator (default 64). In reusable '
                        'mode it is accepted as a synonym of --gemm-lanes')
    p.add_argument('--gemm-lanes', type=int, default=None,
                   help='Reusable mode: multiply-add units of the GEMM engine (default 16 when the program '
                        'has a convolution, otherwise 64)')
    p.add_argument('--plm-bytes', type=int, default=None, help='Local storage budget in bytes (default 327680)')
    p.add_argument('--reuse-bytes', type=int, default=None,
                   help='Part of the budget for data reused across tiles (default 262144)')
    p.add_argument('--dma-request-cycles', type=int, default=None)
    p.add_argument('--dma-word-cycles', type=int, default=None)
    p.add_argument('--conv-instance', type=int, default=None)
    p.add_argument('--gemm-instance', type=int, default=None)
    p.add_argument('--add-instance', type=int, default=None)
    p.add_argument('--dma-width', type=int, choices=[64], default=None)
    p.add_argument('--graph-host-only', '--network-host-only', dest='graph_host_only', action='store_true',
                   help='Reusable mode: generate only the host of the program graph, no engines. '
                        '--network-host-only is a deprecated alias')
    p.add_argument('--mode', choices=['single-kernel','reusable','kernel','network'], default=None,
                   help="single-kernel: one accelerator for the whole computation; reusable (default): one "
                        "run-time-configurable engine per operator family. 'kernel' and 'network' are "
                        "deprecated aliases")
    p.add_argument('--schedule', choices=['overlap','serial-tasks'], default=None,
                   help='overlap (default): double-buffered tiles, transfers overlap computation; '
                        'serial-tasks: one tile slot, load, compute and store take turns')
    p.add_argument('--network', action='store_true', help='Deprecated alias for --mode reusable')
    p.add_argument('--conv-lanes', type=int, default=None,
                   help='Reusable mode: multiply-add units of the convolution engine (default 64)')
    p.add_argument('--add-lanes', type=int, default=None,
                   help='Reusable mode: adders of the addition engine (default 4)')
    p.add_argument('--profile', action='store_true',
                   help='Single-kernel mode: add profiling counters to the host and the CPU baseline '
                        '(the hardware does not change)')
    p.add_argument('--fold-conv-affine', action='store_true',
                   help='Reusable mode: fold constant per-channel multiply/add operations that follow a '
                        'convolution (batch normalization) into its weights and bias. This reassociates '
                        'FP32 arithmetic, so results can differ from PyTorch beyond rounding; off by default')
    p.add_argument('--tile-sizes', default=None,
                   help="Single-kernel mode: tile sizes to use instead of the compiler's search, as "
                        "generated/tile_sizes.txt reports them, e.g. '[[40, 220, 30], [40, 220]]'")
    for family, form in (('gemm','[[M, N, K]]'),('conv','[[1, M, N, K]]'),('add','[[1, C]]')):
        p.add_argument(f'--{family}-tile-sizes', default=None,
                       help=f"Reusable mode: tile of the {family} engine instead of the compiler's selection, "
                            f"as its tile_sizes.txt reports it: '{form}'")
    p.add_argument('--atol', type=float, default=0.001)
    p.add_argument('--rtol', type=float, default=0.0001)
    a = p.parse_args()
    a.mode = {'kernel':'single-kernel','network':'reusable'}.get(a.mode, a.mode)
    if a.network and a.mode == 'single-kernel':
        p.error('--network conflicts with --mode single-kernel')
    a.mode = a.mode or 'reusable'  # The default of the original operator driver.
    if a.mode == 'single-kernel' and a.graph_host_only:
        p.error('--graph-host-only is only valid in --mode reusable')
    if a.mode == 'single-kernel' and a.gemm_lanes is not None:
        p.error('--gemm-lanes is only valid in --mode reusable; use --compute-lanes')
    if a.gemm_lanes is not None and a.compute_lanes is not None:
        p.error('give --gemm-lanes or --compute-lanes, not both')
    if a.mode == 'single-kernel' and (a.gemm_tile_sizes or a.conv_tile_sizes or a.add_tile_sizes):
        p.error('per-engine tile sizes are only valid in --mode reusable; use --tile-sizes')
    if a.mode == 'reusable' and a.tile_sizes:
        p.error('--mode reusable takes --gemm-tile-sizes, --conv-tile-sizes and --add-tile-sizes')
    if a.graph_host_only and (a.gemm_tile_sizes or a.conv_tile_sizes or a.add_tile_sizes):
        p.error('tile sizes have no effect with --graph-host-only: the host does not depend on them')
    if a.mode == 'reusable' and a.profile:
        p.error('--profile is only valid in --mode single-kernel')
    if a.mode == 'single-kernel' and a.fold_conv_affine:
        p.error('--fold-conv-affine is only valid in --mode reusable')
    import torch
    from torch_mlir import torchscript
    repo = Path(__file__).resolve().parents[1]
    model_path = a.model.resolve()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    options = json.loads(a.model_options)
    spec = importlib.util.spec_from_file_location('esp_input_model', model_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model, inputs = getattr(module, a.factory)(**options)
    model.eval()
    inputs = tuple(inputs)
    if any(x.dtype != torch.float32 or not x.is_contiguous() for x in inputs):
        raise ValueError('This ESP target requires contiguous FP32 inputs')
    with torch.no_grad():
        reference = model(*inputs)
    if not isinstance(reference, torch.Tensor) or reference.dtype != torch.float32:
        raise ValueError('This target supports one FP32 tensor result')
    reference = reference.detach().cpu().contiguous()
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    names = list(inspect.signature(model.forward).parameters)
    arguments = []
    for i, x in enumerate(inputs):
        path = out/f'arg{i}.bin'
        path.write_bytes(x.detach().cpu().numpy().astype('<f4').tobytes())
        arguments.append(dict(name=names[i], shape=list(x.shape), elements=x.numel(),
                              file=path.name, sha256=sha(path)))
    (out/'reference.bin').write_bytes(reference.numpy().astype('<f4').tobytes())
    ir = torchscript.compile(model, inputs, output_type='tosa', use_tracing=True)
    (out/'01_tosa.mlir').write_text(str(ir))
    sources = {str(model_path): sha(model_path)}
    implementation = Path(inspect.getfile(type(model))).resolve()
    sources[str(implementation)] = sha(implementation)
    fixture = dict(kernel=options.get('kernel', type(model).__name__),
                   dataset=options.get('dataset', 'CUSTOM'), arguments=arguments,
                   outputs=reference.numel(), output_shape=list(reference.shape),
                   atol=a.atol, rtol=a.rtol, reference_sha256=sha(out/'reference.bin'),
                   reference_method='PyTorch execution of the input model',
                   model_options=options, model_sources=sources,
                   frontend=dict(torch_version=torch.__version__,
                                 torch_mlir_module=torchscript.__file__),
                   tosa_sha256=sha(out/'01_tosa.mlir'))
    (out/'fixture.json').write_text(json.dumps(fixture, indent=2)+'\n')
    # Behavior is explicit in command-line/pass options. Only dumping and tool
    # paths remain environmental; inherited experiments cannot alter this flow.
    env = {k:v for k,v in os.environ.items() if not k.startswith(('LCS_','_LCS_'))}
    env['LCS_DUMP_IR'] = os.environ.get('LCS_DUMP_IR','false')
    # Only what was given is passed on: every default is that of scripts/lcs/options.sh.
    given = {'--plm-bytes':a.plm_bytes,'--dma-width':a.dma_width,'--reuse-bytes':a.reuse_bytes,
             '--schedule':a.schedule}
    if a.mode == 'single-kernel':
        given.update({'--profile':'true' if a.profile else None,'--request-cycles':a.dma_request_cycles,
                      '--word-cycles':a.dma_word_cycles,'--compute-lanes':a.compute_lanes,
                      '--tile-sizes':a.tile_sizes})
    else:
        # --compute-lanes is passed as given: scripts/lcs/options.sh reads it as the GEMM engine's units.
        given.update({'--gemm-lanes':a.gemm_lanes,'--compute-lanes':a.compute_lanes,
                      '--conv-lanes':a.conv_lanes,'--add-lanes':a.add_lanes,'--conv-instance':a.conv_instance,
                      '--gemm-instance':a.gemm_instance,'--add-instance':a.add_instance,
                      '--gemm-tile-sizes':a.gemm_tile_sizes,'--conv-tile-sizes':a.conv_tile_sizes,
                      '--add-tile-sizes':a.add_tile_sizes,
                      '--fold-conv-affine':'true' if a.fold_conv_affine else None})
    options = ['--mode',a.mode]
    for name, value in given.items():
        if value is not None: options += [name,str(value)]
    (out/'lowering-options.json').write_text(json.dumps(options,indent=2)+'\n')
    driver = 'scripts/lcs/graph_host.sh' if a.graph_host_only else 'scripts/tosa_to_lcs.sh'
    with (out/'compile.log').open('w') as log:
        subprocess.run(['bash',str(repo/driver),str(out/'01_tosa.mlir'),str(out/'generated'),*options],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if a.mode == 'single-kernel':
        result = dict(status='KERNEL_LOWERED_NOT_HARDWARE_VALIDATED',
                      schedule=a.schedule or 'overlap',
                      accelerator_sha256=sha(out/'generated/05_hw_acc.ll'),
                      architecture_sha256=sha(out/'generated/architecture.xml'),
                      host_sha256=sha(out/'generated/05_kernel_riscv.ll'),
                      fixture_sha256=sha(out/'fixture.json'))
    elif a.graph_host_only:
        result = dict(status='GRAPH_HOST_LOWERED_NOT_HARDWARE_VALIDATED',
                      host_sha256=sha(out/'generated/host.ll'),
                      parameter_sha256=sha(out/'generated/parameters.bin'),
                      fixture_sha256=sha(out/'fixture.json'),
                      invocation_manifest_sha256=sha(out/'generated/graph.json'))
    else:
        result = dict(status='OPERATOR_LOWERED_NOT_HARDWARE_VALIDATED',
                      compilation_sha256=sha(out/'generated/compilation.json'),
                      fixture_sha256=sha(out/'fixture.json'))
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
