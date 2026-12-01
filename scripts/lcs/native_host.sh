#!/usr/bin/env bash
# The native library of a reusable-mode host: the generated host.ll linked with the runtime, for running the
# program on the build machine (the engines are emulated by the runtime; host and numerical evidence, not RTL).
# Usage: native_host.sh <directory with host.ll>      writes <directory>/native.so
# It is compiled from scratch on every call and the previous library is removed first, so the library never
# outlives a change of the runtime, and a runtime that does not compile leaves none. SODAP_DIR names another
# copy of examples/soda-plugins.
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/../.." && pwd)
out=$(realpath "${1:?directory with host.ll}")
sodap=${SODAP_DIR:-$repo/examples/soda-plugins}
rm -f "$out/native.so"
[[ -f "$out/host.ll" ]] || { echo "$out/host.ll not found: generate the reusable host first" >&2; exit 1; }
"${CLANG:-clang-19}" -O3 -ffp-contract=off -fPIC -shared "$out/host.ll" \
  "$sodap/lib/sodap/ExecutionEngine/ReusableOperatorRuntime.cpp" \
  -I"$sodap/include" -o "$out/native.so.tmp" || { rm -f "$out/native.so.tmp"; echo "The native host library of $out could not be built" >&2; exit 1; }
mv "$out/native.so.tmp" "$out/native.so"
