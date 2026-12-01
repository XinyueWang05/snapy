#!/bin/bash
# run_bitwise.sh <base> <head> : final hydro_u after 1 and after 12 cycles (no warm-up), both builds, then compare
HERE=$(cd "$(dirname "$0")" && pwd)
for x in $1 $2; do for n in 1 12; do "$HERE/run_one.sh" $x 0 $n bw_${x}_c$n; done; done
for n in 1 12; do python3 "$HERE/compare.py" bitwise "$HERE/runs/bw_$1_c$n" "$HERE/runs/bw_$2_c$n"; done
