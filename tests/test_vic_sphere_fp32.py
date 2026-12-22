#!/usr/bin/env python3
"""R2-4 (#444): the vertical implicit correction (VIC) on the cubed sphere
under dynamics.perturbation with precision: float32, scored against the
key-on FP64 run of the same discrete problem.

Deck: the lane-5 sphere deck of test_pert_sphere.py (six gnomonic-equiangle
panels, 8 x 8 lateral cells, nx1 = 16 over 24 km, isothermal 250 K reference
column, HLLC/WENO5, reflecting radial walls, closed sphere) with the VIC on.
dt = 20 s puts the vertical acoustic Courant number near 4, so the run needs
the correction. The initial state is the key's own reference column plus a
localized pressure pulse on panel 1 (Gaussian in all three directions, peak
1e-3 of the local pressure), so radial and lateral momentum both develop.

Arms, identical except for dynamics.precision:
  P32  precision float32, implicit-precision auto (the FP64 column solve the
       policy selects on the sphere under the key)
  P64  precision float64 (the pinned reference)

Acceptance, as proposed before any run in the design note #419 ("FP32 error
budget and proposed acceptance", row "Dry moving flow and closed-domain
budgets"):
  - per scored field, relative L2 error <= 2e-4 and normalized Linf error
    <= 1e-3 versus P64. Scored fields: the stored departures rho', E' and
    the momentum rows. The momentum rows share one scale: their Linf error
    is divided by max |rho u| of the P64 run over all three rows and their
    L2 error by the L2 norm of all three P64 rows, so a small row is scored
    on the momentum scale.
  - closed-sphere mass residual <= 1e-6 per accepted step and <= 1e-5 over
    the window, normalized by the initial total mass.
The gas-plus-potential energy residual is printed for both arms, not
asserted: its discrete definition on the sphere (corrected potential work)
is not yet pinned, and the P64 control line shows whether the printed
definition closes.

  python test_vic_sphere_fp32.py [--scheme 9|1] [--steps N] [--device cpu|cuda]
With no --device the test runs on CPU and, in a CUDA build, on CUDA.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cuda_build import build_has_cuda  # noqa: E402
from snapy import kIDN, kIPR  # noqa: E402
from test_pert_sphere import (  # noqa: E402
    DEPTH, GRAV, NG, R0, buf, build_or_red, deck, interior, rest_state, step)

DT = 20.0
L2_TOL, LINF_TOL = 2.0e-4, 1.0e-3
MASS_STEP_TOL, MASS_WINDOW_TOL = 1.0e-6, 1.0e-5
ROWS = {"rho'": [kIDN], "rho u1": [1], "rho u2": [2], "rho u3": [3], "E'": [kIPR]}


def make(device, precision, scheme):
    cfg = deck(**{"dynamics/precision": precision,
                  "geometry/cells/nx1": 16,
                  "integration/implicit-scheme": scheme,
                  "integration/implicit-precision": "auto"})
    mesh = build_or_red(cfg, device, f"the key-on {precision} VIC sphere deck")
    panels = iter(range(len(mesh.blocks)))

    def pulse(block, w):
        if next(panels) != 1:
            return
        r = buf(block, "coord.x1v").double().view(1, 1, -1)
        y = buf(block, "coord.x2v").double().view(1, -1, 1)
        z = buf(block, "coord.x3v").double().view(-1, 1, 1)
        g = torch.exp(-((r - R0 - 0.4 * DEPTH) / 3.0e3) ** 2
                      - (y / 0.12) ** 2 - (z / 0.12) ** 2)
        w[kIPR] *= 1.0 + 1.0e-3 * g

    return mesh, rest_state(mesh, pulse)


def stored(mesh, state):
    return torch.stack([interior(b, v["hydro_u"]).double()
                        for b, v in zip(mesh.blocks, state)])


def inventories(mesh, state):
    """closed-sphere mass and gas-plus-potential energy, as the FP64 sums of
    the stored departures (the reference is fixed in time, so it cancels from
    every change exactly; forming the FP32 total first would round each cell
    at u32 of the total and swamp the residual), plus the FP64 totals for
    normalization"""
    dm = de = m = e = 0.0
    for b, v in zip(mesh.blocks, state):
        d = interior(b, v["hydro_u"]).double()
        u = interior(b, b.total_u(v)).double()
        vol = interior(b, b.module("coord").cell_volume()).double()
        phi = GRAV * (buf(b, "coord.x1v").double()[NG:-NG] - R0).view(1, 1, -1)
        dm += float((vol * d[kIDN]).sum())
        de += float((vol * (d[kIPR] + d[kIDN] * phi)).sum())
        m += float((vol * u[kIDN]).sum())
        e += float((vol * (u[kIPR] + u[kIDN] * phi)).sum())
    return dm, de, m, e


def run(device, precision, scheme, steps):
    mesh, state = make(device, precision, scheme)
    dm0, de0, m0, e0 = inventories(mesh, state)
    worst_step, prev = 0.0, dm0
    for cycle in range(1, steps + 1):
        mesh.set_cycle(cycle)
        step(mesh, state, DT)
        dm = inventories(mesh, state)[0]
        worst_step = max(worst_step, abs(dm - prev) / m0)
        prev = dm
    dm, de, _, _ = inventories(mesh, state)
    u = stored(mesh, state)
    assert torch.isfinite(u).all(), (device, precision, scheme)
    return u, worst_step, abs(dm - dm0) / m0, abs(de - de0) / abs(e0)


def check(device, scheme, steps):
    p32, s32, w32, e32 = run(device, "float32", scheme, steps)
    p64, s64, w64, e64 = run(device, "float64", scheme, steps)
    mom = p64[:, 1:4].abs().max().item()
    failures = []
    print(f"{device} VIC={scheme} dt={DT} steps={steps}  P32 vs key-on P64", flush=True)
    for name, rows in ROWS.items():
        a, b = p32[:, rows], p64[:, rows]
        diff = (a - b)
        own = b.abs().max().item()
        scale = mom if name.startswith("rho u") else own
        l2 = (diff.norm() / (b.norm() if name in ("rho'", "E'") else
                             p64[:, 1:4].norm())).item()
        linf = diff.abs().max().item() / scale
        ok = l2 <= L2_TOL and linf <= LINF_TOL
        failures += [] if ok else [name]
        print(f"  {name:7s} relL2 {l2:.3e}  normLinf {linf:.3e}  "
              f"(max|P64| {own:.3e}, scale {scale:.3e}) {'ok' if ok else 'FAIL'}",
              flush=True)
    for tag, s, w, e in (("P32", s32, w32, e32), ("P64", s64, w64, e64)):
        ok = s <= MASS_STEP_TOL and w <= MASS_WINDOW_TOL
        failures += [] if ok or tag == "P64" else [f"{tag} mass"]
        print(f"  {tag} mass residual per step max {s:.3e}, window {w:.3e} "
              f"{'ok' if ok else 'FAIL'}; gas+PE energy residual {e:.3e} "
              "(printed, not asserted)", flush=True)
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", type=int, nargs="*", default=[9, 1])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--device", nargs="*")
    a = ap.parse_args()
    devices = a.device or (["cpu"] + (["cuda"] if build_has_cuda() else []))
    failed = []
    for device in devices:
        for scheme in a.scheme:
            failed += [f"{device} VIC={scheme} {f}"
                       for f in check(device, scheme, a.steps)]
    if failed:
        print("FAIL:", "; ".join(failed), flush=True)
        sys.exit(1)
    print("PASS all arms within the #419 dry moving-flow gate", flush=True)


if __name__ == "__main__":
    main()
