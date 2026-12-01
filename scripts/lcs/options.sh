#!/usr/bin/env bash
# Explicit tool options. Defaults mirror registered compiler pipeline defaults.
# This parser does not select tiles, banks, blocks, operators or schedules.
mode=single-kernel
schedule=overlap
family=
lanes=64
lanes_given=false
gemm_lanes_given=false
plm_bytes=327680
reuse_bytes=262144
dma_width=64
request_cycles=64
word_cycles=1
profile=false
conv_lanes=64
gemm_lanes=0
add_lanes=4
conv_instance=0
gemm_instance=0
add_instance=0
# Fold constant per-channel affine operations (batch normalization) into the convolutions. Reassociates FP32.
fold_conv_affine=false
transform_file="$repo/scripts/lcs/transform.mlir"
# Tile sizes instead of the compiler's selection, as tile_sizes.txt reports them. Empty: select.
tile_sizes=
gemm_tile_sizes=
conv_tile_sizes=
add_tile_sizes=
for name in ${!LCS_@} ${!_LCS_@}; do
  [[ $name == LCS_DUMP_IR ]] && continue
  echo "$name is no longer a compiler option; use explicit driver/pass options" >&2
  exit 1
done
while (($#)); do
  [[ $# -ge 2 ]] || { echo "Missing option value: $1" >&2; exit 1; }
  case "$1" in
    --mode) mode=$2 ;; --schedule) schedule=$2 ;; --hardware-family) family=$2 ;;
    --compute-lanes) lanes=$2; lanes_given=true ;; --plm-bytes) plm_bytes=$2 ;; --reuse-bytes) reuse_bytes=$2 ;;
    --dma-width) dma_width=$2 ;; --request-cycles) request_cycles=$2 ;; --word-cycles) word_cycles=$2 ;;
    --profile) profile=$2 ;; --transform-file) transform_file=$2 ;;
    --conv-lanes) conv_lanes=$2 ;; --gemm-lanes) gemm_lanes=$2; gemm_lanes_given=true ;; --add-lanes) add_lanes=$2 ;;
    --tile-sizes) tile_sizes=${2//[[:space:]]/} ;; --gemm-tile-sizes) gemm_tile_sizes=${2//[[:space:]]/} ;;
    --conv-tile-sizes) conv_tile_sizes=${2//[[:space:]]/} ;; --add-tile-sizes) add_tile_sizes=${2//[[:space:]]/} ;;
    --fold-conv-affine) fold_conv_affine=$2 ;;
    --conv-instance) conv_instance=$2 ;; --gemm-instance) gemm_instance=$2 ;; --add-instance) add_instance=$2 ;;
    *) echo "Unknown compiler tool option: $1" >&2; exit 1 ;;
  esac
  shift 2
done
case $mode in kernel) mode=single-kernel ;; network) mode=reusable ;; esac   # deprecated spellings
[[ $mode == single-kernel || $mode == reusable ]] || { echo 'mode must be single-kernel or reusable' >&2; exit 1; }
[[ $schedule == overlap || $schedule == serial-tasks ]] || { echo 'schedule must be overlap or serial-tasks' >&2; exit 1; }
[[ $profile == true || $profile == false ]] || { echo 'profile must be true or false' >&2; exit 1; }
[[ $fold_conv_affine == true || $fold_conv_affine == false ]] || { echo 'fold-conv-affine must be true or false' >&2; exit 1; }
[[ $dma_width == 64 ]] || { echo 'Bambu backend supports DMA64; wider layouts require direct MLIR tests' >&2; exit 1; }
[[ -z $family || $family == gemm || $family == conv || $family == add ]] || { echo 'Unsupported hardware family' >&2; exit 1; }
for value in "$lanes" "$plm_bytes" "$reuse_bytes" "$request_cycles" "$word_cycles" "$conv_lanes" "$gemm_lanes" "$add_lanes" "$conv_instance" "$gemm_instance" "$add_instance"; do
  [[ $value =~ ^[0-9]+$ ]] || { echo 'Compiler budgets/instances must be unsigned integers' >&2; exit 1; }
done
for value in "$tile_sizes" "$gemm_tile_sizes" "$conv_tile_sizes" "$add_tile_sizes"; do
  [[ -z $value || $value =~ ^\[(\[[0-9]+(,[0-9]+)*\],?)+\]$ ]] || { echo "Tile sizes must be a list of lists of integers, such as [[40, 220, 30], [40, 220]]; got $value" >&2; exit 1; }
done
# In reusable mode --compute-lanes names the GEMM engine's units, as --gemm-lanes does. This is the one place
# where the two spellings meet: make, the driver and a direct call all reach it. With a hardware family the
# script generates one engine and --compute-lanes is that engine's.
if [[ $mode == reusable && -z $family ]]; then
  if [[ $lanes_given == true && $gemm_lanes_given == true ]]; then
    echo 'Give --gemm-lanes or --compute-lanes in reusable mode, not both' >&2; exit 1
  fi
  [[ $lanes_given == true ]] && gemm_lanes=$lanes
fi
# Profiling counters exist in the single-kernel host and its CPU baseline only. Every entry point reaches this
# check, so make LCS_PROFILE=true in a reusable experiment fails like the driver's --profile does.
if [[ $mode == reusable && $profile == true ]]; then
  echo '--profile is only valid in --mode single-kernel: the reusable-mode host has no profiling counters' >&2; exit 1
fi
if [[ $mode == single-kernel && $gemm_lanes_given == true ]]; then
  echo '--gemm-lanes is only valid in reusable mode; use --compute-lanes' >&2; exit 1
fi
if [[ $mode == single-kernel && -n $gemm_tile_sizes$conv_tile_sizes$add_tile_sizes ]]; then
  echo 'Per-engine tile sizes are only valid in reusable mode; use --tile-sizes' >&2; exit 1
fi
if [[ $mode == single-kernel && $fold_conv_affine == true ]]; then
  echo '--fold-conv-affine is only valid in reusable mode' >&2; exit 1
fi
if [[ $mode == reusable && -z $family && -n $tile_sizes ]]; then
  echo 'Reusable mode takes tile sizes per engine: --gemm-tile-sizes, --conv-tile-sizes, --add-tile-sizes' >&2; exit 1
fi
