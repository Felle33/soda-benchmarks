#!/usr/bin/env bash
# The launch host is valid only for the single-kernel pipeline.
if [[ ${1:?compilation mode} != single-kernel ]]; then
  echo 'Reusable mode must use sodap-tosa-graph-host; refusing sodap-launches-to-esp' >&2
  exit 1
fi
