#!/bin/sh
# Stand-in for Bambu in tests of scripts/ll_to_verilog_esp_version.sh: writes the RTL file of the top function.
for a in "$@"; do
  case $a in --version) echo "fake bambu"; exit 0 ;; --top-fname=*) top=${a#--top-fname=} ;; esac
done
echo "module $top(); endmodule" > "$top.v"
