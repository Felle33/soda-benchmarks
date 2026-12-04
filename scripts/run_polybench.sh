#!/bin/bash
# Scaffold and build every PolyBench kernel for one dataset, then print which
# ones built. Run it in the devcontainer.
#
# Usage: scripts/run_polybench.sh <dataset> [backend] [stage]
#   dataset       TEST, MINI, SMALL, MEDIUM, LARGE or EXTRALARGE
#   backend       default esp
#   stage         default llvm
#
# The esp backend builds each kernel in single-kernel mode with both schedules,
# as two experiments, benches/experiments/<kernel>-<dataset>-esp-<stage>-<schedule>:
# the schedule is an option of sb-cli init, fixed in the experiment's Makefile
# (docs/ESPFlow.md). Another backend gets one experiment per kernel,
# <kernel>-<dataset>-<backend>-<stage>. An experiment that already exists is
# rebuilt rather than scaffolded again; make only redoes what is stale. The make
# output goes to make.log in the experiment directory.

set -u -o pipefail

if [ "$#" -lt 1 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 <dataset> [backend] [stage]" >&2
  exit 1
fi

DATASET=$1
BACKEND=${2:-esp}
STAGE=${3:-llvm}

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIXI="pixi run --manifest-path $REPO_DIR/pixi.toml"
EXPERIMENTS="$REPO_DIR/benches/experiments"

# PolyBench kernels only: the catalog also holds benches/cnn and benches/operator_reuse.
KERNELS=$($PIXI sb-cli list | awk '$2 ~ /PolyBenchPyTorch/ {print $1}')
[ -n "$KERNELS" ] || { echo "sb-cli list returned no kernels" >&2; exit 1; }

# Catalog kernels the esp backend does not lower (docs/ESPFlow.md, "Known limitations"). They are skipped and
# listed, so that a failure in the summary is a regression.
ESP_UNSUPPORTED="bicg gemver mvt"
if [ "$BACKEND" = esp ]; then SCHEDULES="overlap serial-tasks"; else SCHEDULES="-"; fi

PASSED=()
FAILED=()
SKIPPED=()
for KERNEL in $KERNELS; do
  if [ "$BACKEND" = esp ] && [[ " $ESP_UNSUPPORTED " == *" $KERNEL "* ]]; then
    echo "=== $KERNEL: skipped, not supported by the esp backend"
    SKIPPED+=("$KERNEL")
    continue
  fi
  for SCHEDULE in $SCHEDULES; do
    NAME="$KERNEL-$DATASET-$BACKEND-$STAGE"
    ESP_ARGS=()
    if [ "$SCHEDULE" != - ]; then
      NAME="$NAME-$SCHEDULE"
      ESP_ARGS=(--esp_mode single-kernel --esp_schedule "$SCHEDULE")
    fi
    DIR="$EXPERIMENTS/$NAME"
    echo "=== $NAME"
    if [ ! -e "$DIR" ] && ! $PIXI sb-cli init --benchmark_name "$KERNEL" \
        --dataset "$DATASET" --backend "$BACKEND" --stage "$STAGE" "${ESP_ARGS[@]}" \
        --output_dir "$NAME" --device xc7vx485t-2ffg1761 --clock_period 20.0; then
      FAILED+=("$NAME (init)")
      continue
    fi
    if (cd "$DIR" && $PIXI make > make.log 2>&1); then
      PASSED+=("$NAME")
    else
      tail -5 "$DIR/make.log" >&2
      FAILED+=("$NAME")
    fi
  done
done

echo
echo "Passed (${#PASSED[@]}): ${PASSED[*]:-}"
echo "Failed (${#FAILED[@]}): ${FAILED[*]:-}"
echo "Skipped, not supported by the esp backend (${#SKIPPED[@]}): ${SKIPPED[*]:-}"
[ "${#FAILED[@]}" -eq 0 ]
