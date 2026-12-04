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
# The compiler emits complete Bambu constraint arguments, one per line (-C=...), in bambu_fp_constraints.txt: the
# arithmetic budget of the design. Do not recompute it in shell or Python. A design must never reach HLS without it.
constraints="$DIRNAME_INPUT/bambu_fp_constraints.txt"
[[ -f $constraints ]] || { echo 'Missing compiler-emitted bambu_fp_constraints.txt; regenerate the design' >&2; exit 1; }
fp_constraints=()
while IFS= read -r line || [[ -n $line ]]; do
  # An argument is passed to Bambu exactly as written, so it may hold printable non-blank characters only: a
  # carriage return (a file saved with CRLF line ends) or a blank would become part of the last resource limit.
  if [[ $line == -C=* && ! $line =~ ^-C=[[:graph:]]+$ ]]; then
    printf 'Constraint argument in %s contains a blank, a carriage return or another non-printing character: %q\n' "$constraints" "$line" >&2
    exit 1
  fi
  case $line in
    -C=?*) fp_constraints+=("$line") ;;
    '') ;;
    *) printf 'Unexpected line in %s: %q (expected -C=... lines)\n' "$constraints" "$line" >&2; exit 1 ;;
  esac
done < "$constraints"
[[ ${#fp_constraints[@]} -gt 0 ]] || { echo "$constraints has no constraint arguments; regenerate the design" >&2; exit 1; }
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
