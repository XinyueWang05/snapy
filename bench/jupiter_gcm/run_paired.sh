#!/bin/bash
# run_paired.sh <tag> <nrounds> <base> <head> : alternating paired timing, 2 warm + 10 timed cycles per run,
#   order base,head in odd rounds and head,base in even rounds; then python compare.py timing ...
HERE=$(cd "$(dirname "$0")" && pwd); tag=$1; n=$2; a=$3; b=$4
for r in $(seq 1 $n); do
  if (( r % 2 == 1 )); then order="$a $b"; else order="$b $a"; fi
  for x in $order; do "$HERE/run_one.sh" $x 2 10 ${tag}_${x}_rep$r; done
done
python3 "$HERE/compare.py" timing "$HERE/runs" $tag $n $a $b
