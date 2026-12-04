#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
set -euo pipefail

usage="Usage: $0 <input.ll> <top-fname> [--device <bambu device>] [--clock-period <ns>]"
[ "$#" -ge 2 ] || { echo "$usage" >&2; exit 1; }
INPUT=$(realpath "$1")
DIRNAME_INPUT="$(dirname "${INPUT}")"
TOP_FNAME="$2"
shift 2
device=; clock_period=10  # Bambu's own default clock period
while (($#)); do
  [[ $# -ge 2 ]] || { echo "$usage" >&2; exit 1; }
  case $1 in
    --device) device=$2 ;;
    --clock-period) clock_period=$2 ;;
    *) echo "Unknown option: $1"$'\n'"$usage" >&2; exit 1 ;;
  esac
  shift 2
done
BAMBU=${BAMBU_BIN:-bambu}
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
source "$SCRIPT_DIR/check_docker.sh"

mkdir -p "$DIRNAME_INPUT"/bambu_syn
cd "$DIRNAME_INPUT"/bambu_syn

cp "$INPUT" accelerator.ll
cp "$DIRNAME_INPUT/architecture.xml" architecture.xml
args=(accelerator.ll --architecture-xml=architecture.xml
  --top-fname="$TOP_FNAME" --compiler=I386_CLANG19
  --generate-interface=INFER --generate-components=separate
  --clock-period="$clock_period" --no-clean -v3)
if [[ -n $device ]]; then args+=(--device="$device"); fi
# The compiler emits complete Bambu constraint arguments, one per line (-C=...), in bambu_fp_constraints.txt.
# Do not recompute a hardware budget in shell or Python. The file must exist and must say what it means:
#   - one or more -C= lines: the arithmetic budget of the design;
#   - the single line "# unbudgeted": a flow without a budget (scripts/reusable_nn), Bambu allocates the units.
# An empty file is an error, and so is the unbudgeted marker beside a compute configuration that declares a budget:
# a budgeted design must never reach HLS without its constraints.
constraints="$DIRNAME_INPUT/bambu_fp_constraints.txt"
[[ -f $constraints ]] || {
  echo 'Missing compiler-emitted bambu_fp_constraints.txt; use the registered backend (or the archived HLS script for historical artifacts)' >&2; exit 1;
}
fp_constraints=(); unbudgeted=false
while IFS= read -r line || [[ -n $line ]]; do
  # An argument is passed to Bambu exactly as written, so it may hold printable non-blank characters only: a
  # carriage return (a file saved with CRLF line ends) or a blank would become part of the last resource limit.
  if [[ $line == -C=* && ! $line =~ ^-C=[[:graph:]]+$ ]]; then
    printf 'Constraint argument in %s contains a blank, a carriage return or another non-printing character: %q\n' "$constraints" "$line" >&2
    exit 1
  fi
  case $line in
    -C=?*) fp_constraints+=("$line") ;;
    '# unbudgeted') unbudgeted=true ;;
    '') ;;
    *) printf "Unexpected line in %s: %q (expected -C=... lines, or the single line '# unbudgeted')\n" "$constraints" "$line" >&2; exit 1 ;;
  esac
done < "$constraints"
# The budget the compiler declared, read from compute_config.json as JSON: however the file is formatted, a declared
# budget is found, and a file that cannot be read as the compiler wrote it is an error, never "no budget".
budget=
if [[ -f "$DIRNAME_INPUT/compute_config.json" ]]; then
  budget=$(python3 - "$DIRNAME_INPUT/compute_config.json" <<'PY'
import json, sys
try:
    config = json.load(open(sys.argv[1]))
    units = config["fp_units_per_task"]
    assert isinstance(config, dict) and isinstance(units, int) and not isinstance(units, bool) and units >= 0
except Exception as error:
    sys.exit(f"{sys.argv[1]} is not a compute configuration with an integer fp_units_per_task: {error!r}")
print(units)
PY
  ) || { echo "Cannot tell whether the design has an arithmetic budget; regenerate it" >&2; exit 1; }
fi
if [[ $unbudgeted == true ]]; then
  [[ ${#fp_constraints[@]} -eq 0 ]] || { echo "$constraints has both '# unbudgeted' and constraint arguments" >&2; exit 1; }
  [[ -z $budget || $budget == 0 ]] || {
    echo "$constraints says '# unbudgeted', but compute_config.json declares a budget of $budget units per task; regenerate the design" >&2; exit 1; }
elif [[ ${#fp_constraints[@]} -eq 0 ]]; then
  echo "$constraints has no constraint arguments${budget:+, but compute_config.json declares a budget of $budget units per task}." >&2
  echo "A budgeted design must not reach HLS without them: regenerate the design. A flow without a budget writes the single line '# unbudgeted'." >&2
  exit 1
fi
args+=("${fp_constraints[@]}")
cp "$DIRNAME_INPUT/bambu_fp_constraints.txt" .
[[ ! -f "$DIRNAME_INPUT/compute_config.json" ]] || cp "$DIRNAME_INPUT/compute_config.json" .
printf '%q ' "$BAMBU" "${args[@]}" > command.txt
printf '\n' >> command.txt
$DOCKER_RUN "$BAMBU" --version > bambu-version.txt 2>&1
sha256sum accelerator.ll architecture.xml > inputs.sha256
$DOCKER_RUN "$BAMBU" "${args[@]}" > bambu.log 2>&1 || {
  tail -40 bambu.log >&2
  exit 1
}
test -s "$TOP_FNAME.v"
# The top can depend on technology RTL and initialized memories beside it.
find . -maxdepth 1 -type f \( -name '*.v' -o -name '*.mem' \) -print | sort > rtl-files.txt
while IFS= read -r file; do sha256sum "$file"; done < rtl-files.txt > rtl.sha256
echo "Bambu RTL and dependencies: $PWD (see rtl-files.txt)"
