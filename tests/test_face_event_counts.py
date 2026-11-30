#!/usr/bin/env python3
"""dynamics/face-event-counts: the C5 counters are opt-in, off by default.

The FaceFloor counts (face_floor.rho, .p, .species), the Riemann events
(riemann.pstar_clamp, riemann.llf) and the well-balanced x1 fallback counts
are formed only with dynamics/face-event-counts: true. Off (the default) no
count mask is formed and the five counters read 0; on, they count. The state
is the same either way, bit for bit.

The deck is test_fp32_face_floor_counts's (the anomaly-storage column, hllc,
perturbation-flux) with the pressure floor raised to 5e4 Pa, so the floors
fire; FP64 and FP32, two rk3 steps, on the CPU and on CUDA when present. The
off arm also dispatches fewer operators than the on arm (the count masks).
"""
import sys

import torch
from snapy import kIV1

from test_anomaly_storage import initial_state
from test_fp32_face_floor_counts import block

# HydroImpl::reset's counter order: the seven ef.* names, then these five
FIRST, NAMES = 7, ("face_floor.rho", "face_floor.p", "face_floor.species",
                   "riemann.pstar_clamp", "riemann.llf")
KEYS = ("hydro_u", "hydro_w")


def run(precision, device, counts):
    b = block(precision, 5.0e4, device, counts)
    w = initial_state(b)["hydro_w"]
    w[5:].zero_()
    w[kIV1:kIV1 + 3].zero_()
    state, _ = b.initialize({"hydro_w": w})
    total = torch.zeros(len(NAMES), dtype=torch.int64)
    cpu = torch.profiler.ProfilerActivity.CPU
    with torch.profiler.profile(activities=[cpu]) as prof:
        for _ in range(2):
            for stage in range(len(b.intg.stages)):
                b.forward(state, 0.01, stage)
            c = dict(b.named_buffers())["hydro.monitor_counters"].cpu()
            total += c[FIRST:FIRST + len(NAMES)].to(torch.int64)
    ops = sum(e.count for e in prof.key_averages())
    return total, {k: state[k].clone() for k in KEYS}, ops


def check(precision, device):
    where = f"{precision} {device}"
    off, s_off, ops_off = run(precision, device, None)  # the default
    print(f"{where}: counts with the default deck {off.tolist()}")
    if off.abs().sum() != 0:
        named = dict(zip(NAMES, off.tolist()))
        return [f"{where}: the default deck counts {named}"]
    try:
        on, s_on, ops_on = run(precision, device, True)
    except RuntimeError as e:
        return [f"{where}: face-event-counts: true: {str(e).splitlines()[0]}"]
    print(f"{where}: counts off {off.tolist()}, on {on.tolist()}; "
          f"ops off {ops_off}, on {ops_on}")
    failures = []
    if on[NAMES.index("face_floor.p")] <= 0:
        failures.append(f"{where}: face-event-counts on counts no floored face")
    for k in KEYS:
        if not torch.equal(s_off[k], s_on[k]):
            failures.append(f"{where}: {k} differs between counts off and on")
    if ops_off >= ops_on:
        failures.append(f"{where}: counts off dispatches {ops_off} ops, "
                        f"on {ops_on}")
    return failures


def main():
    torch.set_num_threads(1)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    failures = []
    for device in devices:
        for precision in ("float64", "float32"):
            failures += check(precision, device)
    for f in failures:
        print("FAIL:", f)
    print("PASS" if not failures else f"FAILED ({len(failures)})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
