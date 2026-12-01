# jupiter_gcm 2-rank benchmark deck and driver

This is the deck and driver used for the V3 slowdown attribution on 2026-11-29 (chengcli/snapy `3c891cb` vs main `1ee179e0`, production UCX). The same files were used for the PR C (#395) bitwise and timing evidence. Use them unchanged for paired timing and bitwise checks of a snapy change against main.

## Files

| file | what |
|---|---|
| `jupiter_gcm_2r.yaml` | The deck. It equals `examples/jupiter_gcm.yaml` (the same at 3c891cb, 1ee179e0 and 2f4da591) with `outputs` removed and `distribute.blocks_per_process: 3`. Ideal-moist with the EOS limiter on, HLLC, WENO5, implicit-scheme 9, sedimentation, cubed sphere at 100×48×48 per panel: 6 blocks, 3 per rank on 2 ranks. Numbers are written in PyYAML's format; the values are the example's. |
| `gcm_bench.cpp` | The C++ Mesh driver (byte-identical to the one used on 11-29). It builds the run_hydro adiabat (Ts 600 K, Ps 100 bar, Tmin 110 K) plus a seeded 0.01 m/s noise per block, and sets `dt = 0.9 ×` the initial CFL step (`-0.9` argument). It syncs the device around every cycle, writes the per-cycle wall times and the final raw `hydro_u` of every block, and prints `Mesh::execution_report()` when built with `-DHAVE_EXEC` (any main since V3). Kinetics is not stepped. |
| `build_driver.sh` | Compiles the driver against one snapy CUDA build (`SNAPY_SRC`, `SNAPY_BUILD`, `PYTHON`, `CUDA_HOME`, `NETCDF_LIB`). |
| `run_one.sh` | One 2-rank run (production UCX, waits for idle GPUs). |
| `run_paired.sh`, `run_bitwise.sh`, `compare.py` | Paired timing and the bitwise check, as below. |

## Build (identical flags for base and head)

1. **Python env.** torch 2.10.0, kintera ≥ 2.6.14, pyharp, pydisort, commux, pinc. On 11-29: torch 2.10.0+cu128, kintera 2.6.14, pyharp 2.8.2, pydisort 1.8.16, commux 0.2.1, pinc 0.2.0.
2. **Each snapy tree** (main and your head), libs only:

   ```
   cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DNETCDF=ON -DCUDA=ON \
         -DCMAKE_CUDA_ARCHITECTURES=<75 on RTX 4000; 61 on 1080 Ti> \
         -DPython3_EXECUTABLE=$(which python) \
         -DCMAKE_PREFIX_PATH=$(python -c "import torch;print(torch.utils.cmake_prefix_path)")
   cmake --build build --parallel 5 --target snap_release snap_cuda_release
   ```

3. **The two drivers**, from this directory:

   ```
   SNAPY_SRC=/path/to/main PYTHON=$VENV/bin/python ./build_driver.sh main
   SNAPY_SRC=/path/to/head PYTHON=$VENV/bin/python ./build_driver.sh head
   ```

## Launch line (one run)

`run_one.sh <name> <nwarm> <ntimed> <tag>` runs, from `./runs`:

```
BACKEND=ucx DEVICE=cuda UCX_TLS='^cuda_ipc,gdr_copy' CUDA_VISIBLE_DEVICES=0,1 VIRTUAL_ENV=$VENV \
torchrun --standalone --no-python --nproc-per-node=2 ../gcm_bench.<name> ../jupiter_gcm_2r.yaml <nwarm> <ntimed> -0.9 <tag>
```

- It records `UCX_TLS` in `<tag>.log`.
- Outputs:
  - `<tag>.r<rank>.times`: per-cycle ms, plus a `# redo … usedMiB` line
  - `<tag>.r<rank>.b<i>.bin`: the final `hydro_u` of block i, raw FP64
- 2 ranks × 3 blocks.
- `UCX_TLS=^cuda_ipc,gdr_copy` is the production setting. Keep it: `cuda_ipc` delivered wrong data on two hosts.

## Paired timing (head vs main)

```
VENV=$VENV ./run_paired.sh T 3 main head
```

- Each round runs both builds with 2 warm + 10 timed cycles. The order is main,head in odd rounds and head,main in even rounds, and each run waits until no GPU process is listed.
- The script then reports, from rank 0's `.times`:
  - per build: the median of the run medians [range] and the minimum cycle;
  - the paired per-round difference main − head [range].
- The 11-29 attribution used 5 rounds (`run_paired.sh P 5 pre v3`), and PR C used 5. For head vs main use 3 rounds, as agreed.
- Keep the two GPUs free of other jobs.

## Bitwise check

```
VENV=$VENV ./run_bitwise.sh main head
```

- Runs each build with 0 warm and 1 timed cycle, then 0 warm and 12 timed cycles. It compares the raw `hydro_u` of all 6 blocks (both ranks): 25,964,064 FP64 values per run, about 208 MB of `.bin` per run.
- Same deck, same dt (0.9 × the initial step, which is deterministic), same UCX setting. Main against itself is bitwise reproducible on the RTX 4000 pair.

## Input data

- The deck needs no input files. The initial state is built in the driver.
- The only data file is kintera's `nasa9.dat` (106,001 bytes). It ships inside the kintera wheel at `site-packages/kintera/data/nasa9.dat`. kintera 2.6.14's C++ library finds it only through `$VIRTUAL_ENV` (or a copy in the working directory), so `run_one.sh` exports `VIRTUAL_ENV=$VENV`. Without it the run stops with `Resource nasa9.dat not found in directories '.' '/project/data'`.
- Nothing large is committed. `runs/` (logs, `.times`, `.bin`) is produced locally.

## Reference numbers (2× Quadro RTX 4000, sm_75; for orientation only)

- Memory: about 5.1 GB per GPU.
- 11-29, 5 rounds: pre-V3 3c891cb 1209.8 ms per cycle, main 1ee179e0 1479.7 ms.
- PR C on a0cf9e65: base 1429.3 ms, head 1400.6 ms (bitwise 0/25,964,064 at 1 and 12 cycles).
