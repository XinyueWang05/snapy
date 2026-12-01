#!/bin/bash
# run_one.sh <name> <nwarm> <ntimed> <tag> : one 2-rank run of ./gcm_bench.<name> on the deck, from ./runs
#   writes runs/<tag>.log, runs/<tag>.r<rank>.times (per-cycle ms) and runs/<tag>.r<rank>.b<i>.bin (final hydro_u per block)
#   VENV (optional) is exported as VIRTUAL_ENV so kintera's C++ library finds its nasa9.dat
HERE=$(cd "$(dirname "$0")" && pwd); mkdir -p "$HERE/runs"; cd "$HERE/runs"
export BACKEND=ucx DEVICE=cuda UCX_TLS='^cuda_ipc,gdr_copy' CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
[ -n "$VENV" ] && export VIRTUAL_ENV=$VENV PATH=$VENV/bin:$PATH
for i in $(seq 1 120); do [ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)" = 0 ] && break; sleep 5; done
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
torchrun --standalone --no-python --nproc-per-node=2 ../gcm_bench.$1 ../jupiter_gcm_2r.yaml $2 $3 -0.9 $4 > $4.log 2>&1
rc=$?; echo "UCX_TLS=$UCX_TLS" >> $4.log
echo "$4 exit=$rc gpu_procs_before=$busy UCX_TLS=$UCX_TLS $(grep -h '^rank 0 blocks' $4.log)"
