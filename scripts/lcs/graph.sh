#!/usr/bin/env bash
# Reusable mode: the host of the program graph and its engines. Python here only reads a compiler manifest
# and hashes artifacts; it does not recognize operators or choose a schedule.
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
input=$(realpath "${1:?input TOSA}")
mkdir -p "${2:?output directory}"
out=$(realpath "$2")
source "$repo/scripts/lcs/options.sh" "${@:3}"
bash "$repo/scripts/lcs/graph_host.sh" "$input" "$out" "${@:3}"
python3 - "$out/graph.json" > "$out/engines.tsv" <<'PY'
import json,sys
for engine in json.load(open(sys.argv[1]))['engines']:
    print(engine['name'],engine['operator'],engine['lanes'],engine['plm_bytes'],sep='\t')
PY
for family in gemm conv add; do
  given=${family}_tile_sizes
  if [[ -n ${!given} ]] && ! cut -f2 "$out/engines.tsv" | grep -qx "$family"; then
    echo "--$family-tile-sizes given, but the program has no $family engine" >&2; exit 1
  fi
done
while IFS=$'\t' read -r name family lanes storage; do
  given=${family}_tile_sizes; tile=()
  [[ -n ${!given} ]] && tile=(--tile-sizes "${!given}")
  bash "$repo/scripts/tosa_to_lcs.sh" "$out/source.mlir" "$out/engines/$name" \
    --mode reusable --schedule "$schedule" --hardware-family "$family" --compute-lanes "$lanes" \
    --plm-bytes "$storage" --reuse-bytes "$reuse_bytes" --dma-width "$dma_width" \
    --transform-file "$transform_file" "${tile[@]}" \
    > "$out/engine-$name.log" 2>&1 || {
      grep -a 'error: ' "$out/engine-$name.log" | head -5 >&2
      echo "Engine $name failed; see $out/engine-$name.log" >&2; exit 1; }
done < "$out/engines.tsv"
python3 - "$out" <<'PY'
import hashlib,json,sys
from pathlib import Path
out=Path(sys.argv[1]);plan=json.loads((out/'graph.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
artifacts={str(p.relative_to(out)):sha(p) for p in (out/'host.ll',out/'host-riscv.o',out/'parameters.bin',out/'graph.json')}
for engine in plan['engines']:
    folder=out/'engines'/engine['name']
    for name in ('05_hw_acc.ll','architecture.xml','native_dma_contract.json'):
        artifacts[str((folder/name).relative_to(out))]=sha(folder/name)
(out/'compilation.json').write_text(json.dumps(dict(status='LOWERED_NOT_HARDWARE_VALIDATED',
    source='PyTorch/TOSA to compiler host and common LCS operator backend',
    engines=plan['engines'],sha256=artifacts),indent=2)+'\n')
PY
