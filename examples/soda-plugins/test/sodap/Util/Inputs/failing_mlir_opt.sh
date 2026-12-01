#!/bin/bash
# Stand-in for mlir-opt that fails for one configuration (FAIL_FOR, a substring of an argument) with an error that
# has nothing to do with the storage budget, and runs the real mlir-opt (REAL_MLIR_OPT) otherwise.
for x in "$@"; do
  if [[ $x == *"$FAIL_FOR"* ]]; then echo 'unrelated lowering failure' >&2; exit 70; fi
done
exec "$REAL_MLIR_OPT" "$@"
