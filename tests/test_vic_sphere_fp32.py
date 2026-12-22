#!/usr/bin/env python3
"""R2-4 (#444): the vertical implicit correction (VIC) on the cubed sphere
under dynamics.perturbation with precision: float32
(docs/derivations/vic-sphere-perturbation.md).

--case gate     With the FP64 column solve that implicit-precision: auto
                selects on the sphere, the key-on FP32 run (P32) reproduces
                the key-on FP64 run (P64) within the #419 row "Dry moving flow
                and closed-domain budgets": per scored field relative L2 <=
                2e-4 and normalized Linf <= 1e-3; P32 mass and E + P
                residuals <= 1e-6 per step and <= 1e-5 over the window,
                normalized by the initial totals. Mass and P count dry air
                and all water; P is the corrected potential energy the x1
                gravity work keeps exact (test_pert_sphere.corrected_pe).
                Momentum rows share the momentum scale. Arms: dry VIC 9 and 1, moist VIC 9 (H2O vapor
                and cloud, LMARS, limiter on), and dry VIC 9 with P32 on two
                ranks under torchrun (Gloo; UCX on two CUDA devices); CPU and,
                in a CUDA build, CUDA.
--case refusal  An FP32 column solve is refused on the sphere.

Deck: the lane-5 sphere deck of test_pert_sphere.py, nx1 = 16, filter off,
dt = 20 s (vertical acoustic Courant number about 4), 20 steps, from the
key's column plus a 1e-3 pressure pulse on panel 1.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cuda_build import build_has_cuda  # noqa: E402
import yaml  # noqa: E402
from snapy import Mesh, MeshOptions, kICY, kIDN, kIPR  # noqa: E402
from test_pert_sphere import (  # noqa: E402
    DEPTH, R0, buf, build_or_red, column_of, coord, corrected_pe, deck,
    interior, step)

DT, STEPS = 20.0, 20
L2_TOL, LINF_TOL = 2.0e-4, 1.0e-3
STEP_TOL, WINDOW_TOL = 1.0e-6, 1.0e-5
ROWS = {"rho'": [kIDN], "rho u1": [1], "rho u2": [2], "rho u3": [3], "E'": [kIPR]}
MOIST_ROWS = {**ROWS, "rho_v'": [kICY], "rho_c'": [kICY + 1]}


def make_deck(precision, scheme, moist=False, solve="auto"):
    edits = {"dynamics/precision": precision, "geometry/cells/nx1": 16,
             "integration/implicit-scheme": scheme,
             "integration/implicit-precision": solve}
    if moist:
        m = yaml.safe_load(
            Path(__file__).with_name("test_reference_column.yaml").read_text())
        edits.update({"species": m["species"], "reactions": m["reactions"],
                      "dynamics/riemann-solver/type": "lmars",
                      "dynamics/equation-of-state/limiter": True,
                      "dynamics/reference-column/mass-fractions":
                          {"H2O": [0.001, 0.001]}})
    return deck(**edits)


def panel_of(block):
    layout = block.get_layout()
    return int(layout.loc_of(layout.options.rank())[2])


def initialize(mesh, columns, moist):
    """the key's column, vapor 1e-3 and cloud 2e-4 when moist, and a
    localized 1e-3 pressure pulse on panel 1"""
    state = []
    for block in mesh.blocks:
        cells = columns[panel_of(block)].double()
        w = buf(block, "hydro.D").double().clone().zero_()
        w[kIDN], w[kIPR] = cells[0].view(1, 1, -1), cells[1].view(1, 1, -1)
        if moist:
            w[kICY], w[kICY + 1] = 0.001, 0.0002
        if panel_of(block) == 1:
            r = buf(block, "coord.x1v").double().view(1, 1, -1)
            y = buf(block, "coord.x2v").double().view(1, -1, 1)
            z = buf(block, "coord.x3v").double().view(-1, 1, 1)
            w[kIPR] *= 1.0 + 1.0e-3 * torch.exp(
                -((r - R0 - 0.4 * DEPTH) / 3.0e3) ** 2
                - (y / 0.12) ** 2 - (z / 0.12) ** 2)
        state.append({"hydro_w": w})
    return mesh.initialize(state)[0]


def sums(mesh, state):
    """FP64 [mass change, E + P change, mass, E + P] of the gas, dry air plus
    all water: the changes sum the stored departures (the reference is fixed,
    so it cancels exactly), the totals normalize"""
    out = torch.zeros(4, dtype=torch.float64)
    for b, v in zip(mesh.blocks, state):
        vol = interior(b, coord(b).cell_volume()).double()
        for k, u in enumerate((v["hydro_u"], b.total_u(v))):
            u = interior(b, u).double()
            rho = u[kIDN] + u[kICY:].sum(0)
            out[2 * k] += float((vol * rho).sum())
            out[2 * k + 1] += float(
                (vol * (u[kIPR] + corrected_pe(b, rho))).sum())
    return out


def evolve(mesh, state):
    """{panel: stored departures} after STEPS steps, and the sums at the
    start and after every step"""
    history = [sums(mesh, state)]
    for cycle in range(1, STEPS + 1):
        mesh.set_cycle(cycle)
        step(mesh, state, DT)
        history.append(sums(mesh, state))
    return ({panel_of(b): interior(b, v["hydro_u"]).double().cpu()
             for b, v in zip(mesh.blocks, state)}, torch.stack(history))


def run(device, precision, scheme, moist):
    cfg = make_deck(precision, scheme, moist)
    mesh = build_or_red(cfg, device)
    columns = [cells for cells, _ in column_of(cfg, device)]  # block i = panel i
    return evolve(mesh, initialize(mesh, columns, moist))


def worker(a):
    """one of two ranks of the dry VIC 9 P32 run, three panels each"""
    rank = int(os.environ["RANK"])
    device = torch.device("cpu")
    if a.device == "cuda":
        device = torch.device("cuda", rank % torch.cuda.device_count())
        os.environ["DEVICE_ID"] = str(device.index)
    os.environ["DEVICE"] = a.device
    cfg = make_deck("float32", 9)
    cfg["distribute"]["blocks_per_process"] = 3
    path = os.path.join(a.out, f"deck{rank}.yaml")
    Path(path).write_text(yaml.safe_dump(cfg))
    mesh = Mesh(MeshOptions.from_yaml(path))
    for block in mesh.blocks:
        block.to(device)
    columns = torch.load(os.path.join(a.out, "columns.pt"))
    torch.save(evolve(mesh, initialize(mesh, columns, False)),
               os.path.join(a.out, f"rank{rank}.pt"))


def run_two_ranks(device):
    with tempfile.TemporaryDirectory(dir=os.getcwd()) as out:
        torch.save([c.cpu() for c, _ in column_of(make_deck("float32", 9), device)],
                   os.path.join(out, "columns.pt"))
        env = {**os.environ, "BACKEND": "ucx" if device == "cuda" else "gloo"}
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               "--nproc-per-node=2", __file__, "--worker", "--out", out,
               "--device", device]
        proc = subprocess.run(cmd, env=env, text=True, timeout=600,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        assert proc.returncode == 0, proc.stdout[-4000:]
        parts = [torch.load(os.path.join(out, f"rank{r}.pt")) for r in (0, 1)]
    assert sorted(parts[0][0]) == [0, 1, 3], sorted(parts[0][0])
    return {**parts[0][0], **parts[1][0]}, parts[0][1] + parts[1][1]


def residuals(history):
    """(mass per step, mass window, E + P per step, E + P window)"""
    out = []
    for k, total in ((0, history[0, 2].abs()), (1, history[0, 3].abs())):
        d = history[:, k]
        out += [((d[1:] - d[:-1]).abs().max() / total).item(),
                ((d[-1] - d[0]).abs() / total).item()]
    return out[0], out[1], out[2], out[3]


def score(tag, p32, h32, p64, h64, rows):
    p32 = torch.stack([p32[k] for k in range(6)])
    p64 = torch.stack([p64[k] for k in range(6)])
    assert torch.isfinite(p32).all() and torch.isfinite(p64).all(), tag
    failures = []
    print(tag, flush=True)
    for name, idx in rows.items():
        mom = name.startswith("rho u")
        ref = p64[:, 1:4] if mom else p64[:, idx]
        diff = p32[:, idx] - p64[:, idx]
        l2 = (diff.norm() / ref.norm()).item()
        linf = (diff.abs().max() / ref.abs().max()).item()
        ok = l2 <= L2_TOL and linf <= LINF_TOL
        failures += [] if ok else [f"{tag} {name}"]
        print(f"  {name:7s} relL2 {l2:.3e} normLinf {linf:.3e} "
              f"{'ok' if ok else 'FAIL'}", flush=True)
    for arm, history in (("P32", h32), ("P64", h64)):
        ms, mw, es, ew = residuals(history)
        ok = max(ms, es) <= STEP_TOL and max(mw, ew) <= WINDOW_TOL
        failures += [] if ok or arm == "P64" else [f"{tag} {arm} budget"]
        print(f"  {arm} mass {ms:.3e}/step {mw:.3e}/window; E+P {es:.3e}/step "
              f"{ew:.3e}/window {'ok' if ok else 'FAIL'}", flush=True)
    return failures


def gate(devices):
    failed = []
    for device in devices:
        for scheme, moist in ((9, False), (1, False), (9, True)):
            p64 = run(device, "float64", scheme, moist)
            tag = f"{device} VIC {scheme} {'moist' if moist else 'dry'}"
            failed += score(tag, *run(device, "float32", scheme, moist), *p64,
                            MOIST_ROWS if moist else ROWS)
            if scheme != 9 or moist:
                continue
            if device == "cuda" and torch.cuda.device_count() < 2:
                print(f"SKIP {tag} two ranks: needs two visible CUDA devices, "
                      f"found {torch.cuda.device_count()}", flush=True)
                continue
            failed += score(f"{tag} two ranks", *run_two_ranks(device), *p64,
                            ROWS)
    assert not failed, "; ".join(failed)


def refusal():
    cfg = make_deck("float32", 9, solve="float32")
    mesh = build_or_red(cfg)
    columns = [cells for cells, _ in column_of(cfg)]
    try:
        step(mesh, initialize(mesh, columns, False), DT)
    except RuntimeError as exc:
        assert "requires Cartesian ideal-moist" in str(exc), exc
        print("refused: an FP32 column solve on the sphere", flush=True)
        return
    raise AssertionError("an FP32 column solve on the sphere ran")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=["gate", "refusal"], default="gate")
    ap.add_argument("--device", nargs="*")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.worker:
        a.device = a.device[0]
        return worker(a)
    if a.case == "refusal":
        return refusal()
    if not a.device and not build_has_cuda():
        print("SKIP cuda arms: no CUDA build or no visible CUDA device",
              flush=True)
    gate(a.device or (["cpu"] + (["cuda"] if build_has_cuda() else [])))
    print("PASS", flush=True)


if __name__ == "__main__":
    sys.exit(main())
