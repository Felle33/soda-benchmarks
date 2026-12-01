#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Run a command (default: a shell) in the container image, with this checkout at /workspace and the environment the
# guide (docs/ESPFlow.md) assumes.
#
#   ESP_HANDOFF_ROOT       a directory whose dependencies/python holds the Python packages the image lacks (lit);
#                          see env.sh for the default
#   SODA_IMAGE             the image, agostini01/soda-trixie:v19.03 by default
#   SODA_BAMBU_ROOT        the Bambu installation with the patches of this flow, /opt/bambu by default. It is
#                          mounted at /opt/bambu, the path the reference outputs contain, and its bambu is BAMBU_BIN.
#                          The image's own Bambu (/opt/panda) does not have the patches, so a missing directory is
#                          an error; SODA_BAMBU_ROOT=image uses the image's Bambu anyway (HLS of this flow's
#                          designs is then not expected to work)
#   SODA_BAMBU_COMPILERS   the directory with Bambu's clang-19, when it is not $SODA_BAMBU_ROOT/compilers; mounted at
#                          /opt/bambu/compilers
#   SODA_MOUNTS            further host directories, separated by colons, mounted at the same path (outputs the host
#                          reads, an ESP checkout, the RISC-V toolchain); host=container mounts at another path
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
source "$here/env.sh"
test -d "$ESP_HANDOFF_ROOT/dependencies/python" || {
  echo "Missing Python dependencies: $ESP_HANDOFF_ROOT/dependencies/python" >&2
  exit 1
}
mounts=()
bambu=${SODA_BAMBU_ROOT:-/opt/bambu}
if [[ $bambu != image ]]; then
  [[ -x $bambu/bin/bambu ]] || {
    echo "Bambu with the patches of this flow was not found at $bambu (no bin/bambu)." >&2
    echo "Build it as docs/ESPFlow.md describes and set SODA_BAMBU_ROOT to its installation directory." >&2
    exit 1
  }
  for part in bin include lib share; do
    mounts+=(--mount "type=bind,src=$bambu/$part,dst=/opt/bambu/$part,readonly")
  done
  [[ ! -f $bambu/settings.sh ]] || mounts+=(--mount "type=bind,src=$bambu/settings.sh,dst=/opt/bambu/settings.sh,readonly")
  compilers=${SODA_BAMBU_COMPILERS:-$bambu/compilers}
  [[ -d $compilers/clang-19 ]] || { echo "Bambu's clang-19 was not found in $compilers (SODA_BAMBU_COMPILERS)" >&2; exit 1; }
  mounts+=(--mount "type=bind,src=$compilers,dst=/opt/bambu/compilers,readonly")
fi
IFS=: read -r -a extra <<< "${SODA_MOUNTS:-}"
for m in "${extra[@]}"; do
  [[ -n $m ]] || continue
  [[ -e ${m%%=*} ]] || { echo "SODA_MOUNTS: ${m%%=*} does not exist" >&2; exit 1; }
  mounts+=(--mount "type=bind,src=${m%%=*},dst=${m##*=}")
done
if (($# == 0)); then set -- bash; fi
interactive=()
if [[ -t 0 && -t 1 ]]; then interactive=(-it); fi
exec docker run --rm "${interactive[@]}" --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$repo,dst=/workspace" \
  --mount "type=bind,src=$ESP_HANDOFF_ROOT/dependencies,dst=/handoff-deps,readonly" \
  "${mounts[@]}" \
  -w /workspace "${SODA_IMAGE:-agostini01/soda-trixie:v19.03}" \
  bash -c '
    set -eo pipefail
    source /opt/panda/settings.sh
    export PATH=/workspace/scripts:/opt/soda-opt/bin:/opt/llvm-project/bin:/opt/tensorflow/bin:/opt/torch-mlir/bin:/opt/openroad/OpenROAD/bin:/opt/openroad/yosys/bin:$PATH
    if [ -x /opt/bambu/bin/bambu ]; then
      if [ -f /opt/bambu/settings.sh ]; then source /opt/bambu/settings.sh; fi
      export PATH=/opt/bambu/compilers/clang-19/bin:/opt/bambu/bin:$PATH
      export BAMBU_BIN=/opt/bambu/bin/bambu SODAP_BAMBU_ROOT=/opt/bambu
    fi
    export PYTHONPATH=/handoff-deps/python:/opt/llvm-project/python_packages/mlir_core:/opt/torch-mlir/python_packages/torch_mlir:/opt/soda-opt/python_packages/soda:/workspace
    export TORCH_HOME=/workspace/build/torch-cache
    export MLIR_PLUGIN_PATH=/workspace/build/plugin/lib/SODAPlugin.so
    export SODAP_LIB_DIR=/workspace/build/plugin/lib SODAP_DIR=/workspace/examples/soda-plugins
    export RISCV_CLANG=/usr/bin/clang-19 CLANG=/usr/bin/clang-19 CC=/usr/bin/clang-19
    exec "$@"
  ' emilia "$@"
