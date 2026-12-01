#!/bin/bash
# Scaffold and build every PolyBench kernel for one dataset, then print which
# ones built. Run it in the devcontainer.
#
# Usage: scripts/run_polybench.sh <dataset> [backend] [stage]
#   dataset       TEST, MINI, SMALL, MEDIUM, LARGE or EXTRALARGE
#   backend       default esp
#   stage         default llvm
#
# Each kernel gets benches/experiments/<kernel>-<dataset>-<backend>-<stage>.
# An experiment that already exists is rebuilt rather than scaffolded again.
# Each kernel is built with both schedules (LCS_SCHEDULE, see docs/ESPFlow.md).
# Each run builds in output/esp, then moves it to output/esp_overlap or
# output/esp_serial_tasks; a second run moves that back first, so make only
# redoes what is stale. The make output of each run goes to make.log
# in its experiment directory.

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

KERNELS=$($PIXI sb-cli list | awk '{print $1}')
[ -n "$KERNELS" ] || { echo "sb-cli list returned no kernels" >&2; exit 1; }

# Catalog kernels the esp backend does not lower (docs/ESPFlow.md, "Known limitations"). They are skipped and
# listed, so that a failure in the summary is a regression. RUN_POLYBENCH_ALL=1 builds them anyway.
ESP_UNSUPPORTED="bicg gemmreuse gemver mvt"
SKIPPED=()

# Build $DIR with the environment "$@" into output/$1.
build() {
  local out="$DIR/output/$1" esp="$DIR/output/esp"
  shift
  [ -d "$out" ] && [ ! -e "$esp" ] && mv -T "$out" "$esp"
  if ! (cd "$DIR" && env "$@" $PIXI make > make.log 2>&1); then
    tail -5 "$DIR/make.log" >&2
    return 1
  fi
  # A leftover output/esp (a failed run) kept the old $out in place.
  mv -T "$esp" "$out" || { echo "built, but $out is in the way: the build is in $esp" >&2; return 1; }
}

PASSED=()
PASSED_SERIAL=()
FAILED=()
FAILED_SERIAL=()
for KERNEL in $KERNELS; do
  NAME="$KERNEL-$DATASET-$BACKEND-$STAGE"
  DIR="$EXPERIMENTS/$NAME"
  if [ "$BACKEND" = esp ] && [ "${RUN_POLYBENCH_ALL:-0}" != 1 ] && [[ " $ESP_UNSUPPORTED " == *" $KERNEL "* ]]; then
    echo "=== $NAME: skipped, not supported by the esp backend"
    SKIPPED+=("$KERNEL")
    continue
  fi
  echo "=== $NAME"

  if [ ! -e "$DIR" ] && ! $PIXI sb-cli init --benchmark_name "$KERNEL" \
      --dataset "$DATASET" --backend "$BACKEND" --stage "$STAGE" \
      --output_dir "$NAME" --device xc7vx485t-2ffg1761 --clock_period 20.0 ; then
    FAILED+=("$KERNEL (init)")
    continue
  fi

  echo "===   Running LCS_SCHEDULE=overlap"
  if build esp_overlap LCS_SCHEDULE=overlap; then
    PASSED+=("$KERNEL")
  else
    FAILED+=("$KERNEL")
  fi

  echo "===   Running LCS_SCHEDULE=serial-tasks"
  if build esp_serial_tasks LCS_SCHEDULE=serial-tasks; then
    PASSED_SERIAL+=("$KERNEL")
  else
    FAILED_SERIAL+=("$KERNEL")
  fi
done

echo
echo "Passed overlap (${#PASSED[@]}): ${PASSED[*]:-}"
echo "Failed overlap (${#FAILED[@]}): ${FAILED[*]:-}"
echo
echo "Passed serial-tasks (${#PASSED_SERIAL[@]}): ${PASSED_SERIAL[*]:-}"
echo "Failed serial-tasks (${#FAILED_SERIAL[@]}): ${FAILED_SERIAL[*]:-}"
echo
echo "Skipped, not supported by the esp backend (${#SKIPPED[@]}): ${SKIPPED[*]:-}"
[ "${#FAILED[@]}" -eq 0 ] && [ "${#FAILED_SERIAL[@]}" -eq 0 ]
