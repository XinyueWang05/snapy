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

Cases, each P32 against P64:
  dry       VIC 9 and VIC 1, one process
  moist     VIC 9 on the coupled_sphere moist deck of test_acoustic_sphere.py
            (H2O vapor and cloud from test_reference_column.yaml, LMARS, EOS
            limiter on, vapor mass fraction 1e-3 in the reference column,
            initial vapor 1e-3 and cloud 2e-4), acoustic filter off, the same
            pulse, two more scored rows rho_v' and rho_c'
  two-rank  dry VIC 9 with P32 on two ranks under torchrun, three panels per
            rank (Gloo between CPU ranks; UCX through commux between two CUDA
            devices, one rank each), against the one-process P64 run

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
  - closed-sphere mass and gas-plus-potential energy residuals of P32 <= 1e-6
    per accepted step and <= 1e-5 over the window, normalized by the initial
    totals. The energy is E + P with P the corrected potential energy that
    the shared x1 gravity work keeps exact (test_pert_sphere.corrected_pe:
    the r^2 centroid potential plus the slope term). The P64 residuals are
    printed as the control.

  python test_vic_sphere_fp32.py [--scheme 9 1] [--steps N] [--device cpu cuda]
                                 [--no-moist] [--no-two-rank]
With no --device the test runs on CPU and, in a CUDA build, on CUDA; the
two-rank CUDA arm needs two devices and a commux built with CUDA.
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
    DEPTH, R0, analytic_state, buf, build_or_red, column_of, coord,
    corrected_pe, deck, interior, rest_state, step)

DT = 20.0
L2_TOL, LINF_TOL = 2.0e-4, 1.0e-3
STEP_TOL, WINDOW_TOL = 1.0e-6, 1.0e-5
PULSE_PANEL = 1
ROWS = {"rho'": [kIDN], "rho u1": [1], "rho u2": [2], "rho u3": [3], "E'": [kIPR]}
MOIST_ROWS = {**ROWS, "rho_v'": [kICY], "rho_c'": [kICY + 1]}
MOIST = Path(__file__).with_name("test_reference_column.yaml")
TWO_RANK_TIMEOUT = 600  # seconds per torchrun: a hang fails here


def dry_deck(precision, scheme):
    return deck(**{"dynamics/precision": precision,
                   "geometry/cells/nx1": 16,
                   "integration/implicit-scheme": scheme,
                   "integration/implicit-precision": "auto"})


def pulse(block, w):
    """localized 1e-3 pressure pulse in the lower column of one panel"""
    r = buf(block, "coord.x1v").double().view(1, 1, -1)
    y = buf(block, "coord.x2v").double().view(1, -1, 1)
    z = buf(block, "coord.x3v").double().view(-1, 1, 1)
    g = torch.exp(-((r - R0 - 0.4 * DEPTH) / 3.0e3) ** 2
                  - (y / 0.12) ** 2 - (z / 0.12) ** 2)
    w[kIPR] *= 1.0 + 1.0e-3 * g


def panel_of(block):
    layout = block.get_layout()
    return int(layout.loc_of(layout.options.rank())[2])


def make(device, precision, scheme):
    mesh = build_or_red(dry_deck(precision, scheme), device,
                        f"the key-on {precision} VIC sphere deck")

    def pulse_one(block, w):
        if panel_of(block) == PULSE_PANEL:
            pulse(block, w)

    return mesh, rest_state(mesh, pulse_one)


def make_moist(device, precision, scheme):
    """the coupled_sphere moist deck (H2O vapor + cloud, lmars, limiter on)
    with the acoustic filter off, the same pulse on the same panel"""
    moist = yaml.safe_load(MOIST.read_text())
    cfg = deck(**{"species": moist["species"],
                  "reactions": moist["reactions"],
                  "dynamics/precision": precision,
                  "geometry/cells/nx1": 16,
                  "dynamics/riemann-solver/type": "lmars",
                  "dynamics/equation-of-state/limiter": True,
                  "dynamics/reference-column/mass-fractions":
                      {"H2O": [0.001, 0.001]},
                  "integration/implicit-scheme": scheme,
                  "integration/implicit-precision": "auto"})
    mesh = build_or_red(cfg, device,
                        f"the key-on {precision} moist VIC sphere deck")
    state = analytic_state(mesh)
    for b, v in zip(mesh.blocks, state):
        w = v["hydro_w"]
        w[kICY], w[kICY + 1] = 0.001, 0.0002
        if panel_of(b) == PULSE_PANEL:
            pulse(b, w)
    state, _ = mesh.initialize(state)
    return mesh, state


def block_sums(block, v):
    """this block's FP64 [mass change, energy change, mass, energy]: the
    changes are the sums of the stored departures (the reference is fixed in
    time, so it cancels from every change exactly; forming the FP32 total
    first would round each cell at u32 of the total and swamp the residual),
    the totals normalize. Energy is E + P, P linear in rho"""
    d = interior(block, v["hydro_u"]).double()
    u = interior(block, block.total_u(v)).double()
    vol = interior(block, coord(block).cell_volume()).double()
    return torch.tensor([
        float((vol * d[kIDN]).sum()),
        float((vol * (d[kIPR] + corrected_pe(block, d[kIDN]))).sum()),
        float((vol * u[kIDN]).sum()),
        float((vol * (u[kIPR] + corrected_pe(block, u[kIDN]))).sum())],
        dtype=torch.float64)


def mesh_sums(mesh, state):
    return sum(block_sums(b, v) for b, v in zip(mesh.blocks, state))


def advance(mesh, state, steps):
    """runs `steps` steps of DT; returns the sums at the start and after
    each step"""
    sums = [mesh_sums(mesh, state)]
    for cycle in range(1, steps + 1):
        mesh.set_cycle(cycle)
        step(mesh, state, DT)
        sums.append(mesh_sums(mesh, state))
    return torch.stack(sums)


def stored(mesh, state):
    """{panel: interior stored departures, FP64 on the CPU}"""
    return {panel_of(b): interior(b, v["hydro_u"]).double().cpu()
            for b, v in zip(mesh.blocks, state)}


def run(device, precision, scheme, steps, moist=False):
    mesh, state = (make_moist if moist else make)(device, precision, scheme)
    sums = advance(mesh, state, steps)
    return stored(mesh, state), sums


def residuals(sums):
    """(mass per step, mass window, energy per step, energy window), each
    normalized by the initial total"""
    m0, e0 = sums[0, 2].item(), abs(sums[0, 3].item())
    dm, de = sums[:, 0], sums[:, 1]
    return ((dm[1:] - dm[:-1]).abs().max().item() / m0,
            abs(dm[-1] - dm[0]).item() / m0,
            (de[1:] - de[:-1]).abs().max().item() / e0,
            abs(de[-1] - de[0]).item() / e0)


def score(tag, p32, s32, p64, s64, rows):
    """prints and returns the failures of P32 against P64"""
    assert sorted(p32) == sorted(p64) == list(range(6)), (sorted(p32), sorted(p64))
    p32 = torch.stack([p32[k] for k in range(6)])
    p64 = torch.stack([p64[k] for k in range(6)])
    assert torch.isfinite(p32).all() and torch.isfinite(p64).all(), tag
    mom = p64[:, 1:4].abs().max().item()
    failures = []
    print(f"{tag}  P32 vs key-on P64", flush=True)
    for name, idx in rows.items():
        a, b = p32[:, idx], p64[:, idx]
        diff = a - b
        own = b.abs().max().item()
        scale = mom if name.startswith("rho u") else own
        l2 = (diff.norm() / (p64[:, 1:4].norm() if name.startswith("rho u")
                             else b.norm())).item()
        linf = diff.abs().max().item() / scale
        ok = l2 <= L2_TOL and linf <= LINF_TOL
        failures += [] if ok else [name]
        print(f"  {name:7s} relL2 {l2:.3e}  normLinf {linf:.3e}  "
              f"(max|P64| {own:.3e}, scale {scale:.3e}) {'ok' if ok else 'FAIL'}",
              flush=True)
    for arm, sums in (("P32", s32), ("P64", s64)):
        ms, mw, es, ew = residuals(sums)
        ok = max(ms, es) <= STEP_TOL and max(mw, ew) <= WINDOW_TOL
        if arm == "P32" and not ok:
            failures.append("P32 budget")
        print(f"  {arm} mass residual per step {ms:.3e}, window {mw:.3e}; "
              f"E+P energy residual per step {es:.3e}, window {ew:.3e} "
              f"{'ok' if ok else ('FAIL' if arm == 'P32' else '(control)')}",
              flush=True)
    return failures


def check(device, scheme, steps, moist=False):
    p32, s32 = run(device, "float32", scheme, steps, moist)
    p64, s64 = run(device, "float64", scheme, steps, moist)
    tag = f"{device} VIC={scheme} dt={DT} steps={steps} {'moist' if moist else 'dry'}"
    return score(tag, p32, s32, p64, s64, MOIST_ROWS if moist else ROWS)


# --- two ranks ------------------------------------------------------------

def worker(a):
    """one rank of the two-rank P32 run: three panels, the key's column read
    from the parent (the same deck's column, per panel), the same pulse"""
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    device = torch.device("cpu")
    if a.device == "cuda":
        device = torch.device("cuda", local % torch.cuda.device_count())
        os.environ["DEVICE_ID"] = str(device.index)
    os.environ["DEVICE"] = a.device
    cfg = dry_deck("float32", a.scheme)
    cfg["distribute"]["blocks_per_process"] = 3
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                     dir=a.out) as f:
        yaml.safe_dump(cfg, f)
    try:
        opts = MeshOptions.from_yaml(f.name)
        opts.blocks_per_process(3)
        mesh = Mesh(opts)
    finally:
        os.unlink(f.name)
    for block in mesh.blocks:
        block.to(device)
    columns = torch.load(os.path.join(a.out, "column.pt"))
    state = []
    for block in mesh.blocks:
        cells = columns[panel_of(block)].to(device)
        w = buf(block, "hydro.D").double().clone().zero_()
        w[kIDN] = cells[0].view(1, 1, -1)
        w[kIPR] = cells[1].view(1, 1, -1)
        if panel_of(block) == PULSE_PANEL:
            pulse(block, w)
        state.append({"hydro_w": w})
    state, _ = mesh.initialize(state)
    assert all(v["hydro_u"].dtype == torch.float32 for v in state)
    sums = advance(mesh, state, a.steps)
    torch.save({"u": stored(mesh, state), "sums": sums},
               os.path.join(a.out, f"rank{rank}.pt"))
    print(f"rank {rank} on {device}: panels {sorted(stored(mesh, state))}",
          flush=True)
    return 0


def two_rank_backend(device):
    return "ucx" if device == "cuda" else "gloo"


def launch_two_rank(device, scheme, steps, out):
    """the two-rank P32 run; returns ({panel: stored}, summed budgets)"""
    # the one-process column helper holds block i = panel i
    torch.save({i: cells.double().cpu() for i, (cells, _) in
                enumerate(column_of(dry_deck("float32", scheme), device))},
               os.path.join(out, "column.pt"))
    env = os.environ.copy()
    env["BACKEND"] = two_rank_backend(device)
    env.pop("DEVICE_ID", None)
    env.pop("RANK", None)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
           "--nproc-per-node=2", str(Path(__file__).resolve()), "--worker",
           "--out", out, "--device", device, "--scheme", str(scheme),
           "--steps", str(steps)]
    print("+", " ".join(cmd[1:]), f"(BACKEND={env['BACKEND']})", flush=True)
    proc = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=TWO_RANK_TIMEOUT)
    print("\n".join(line for line in proc.stdout.splitlines()
                    if line.startswith("rank ")) if proc.returncode == 0
          else proc.stdout[-4000:], flush=True)
    assert proc.returncode == 0, ("two-rank run exited with", proc.returncode)
    parts = [torch.load(os.path.join(out, f"rank{r}.pt")) for r in range(2)]
    u = {**parts[0]["u"], **parts[1]["u"]}
    assert sorted(parts[0]["u"]) == [0, 1, 3], sorted(parts[0]["u"])
    return u, parts[0]["sums"] + parts[1]["sums"]


def check_two_rank(device, steps):
    with tempfile.TemporaryDirectory(dir=os.getcwd()) as out:
        p32, s32 = launch_two_rank(device, 9, steps, out)
    p64, s64 = run(device, "float64", 9, steps)
    one, _ = run(device, "float32", 9, steps)
    same = all(torch.equal(p32[k], one[k]) for k in range(6))
    gap = max((p32[k] - one[k]).abs().max().item() for k in range(6))
    print(f"{device} two-rank P32 against one-process P32: "
          f"{'bitwise equal' if same else f'max |diff| {gap:.3e}'} "
          "(printed, not asserted)", flush=True)
    tag = (f"{device} two ranks ({two_rank_backend(device)}) VIC=9 dt={DT} "
           f"steps={steps} dry")
    return score(tag, p32, s32, p64, s64, ROWS)


def two_gpu_ready():
    if not build_has_cuda() or torch.cuda.device_count() < 2:
        return False
    from run_exchange_backend import commux_has_cuda_support
    return commux_has_cuda_support()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", type=int, nargs="*", default=[9, 1])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--device", nargs="*")
    ap.add_argument("--no-moist", action="store_true",
                    help="skip the moist VIC 9 case")
    ap.add_argument("--no-two-rank", action="store_true",
                    help="skip the two-rank case")
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.worker:
        a.device, a.scheme = a.device[0], a.scheme[0]
        return worker(a)
    devices = a.device or (["cpu"] + (["cuda"] if build_has_cuda() else []))
    failed = []
    for device in devices:
        for scheme in a.scheme:
            failed += [f"{device} VIC={scheme} {f}"
                       for f in check(device, scheme, a.steps)]
        if not a.no_moist:
            failed += [f"{device} moist VIC=9 {f}"
                       for f in check(device, 9, a.steps, moist=True)]
        if a.no_two_rank:
            continue
        if device == "cuda" and not two_gpu_ready():
            print("cuda two ranks: not run (needs two CUDA devices and a "
                  "commux built with CUDA)", flush=True)
            continue
        failed += [f"{device} two ranks {f}"
                   for f in check_two_rank(device, a.steps)]
    if failed:
        print("FAIL:", "; ".join(failed), flush=True)
        sys.exit(1)
    print("PASS all cases within the #419 moving-flow gate", flush=True)


if __name__ == "__main__":
    sys.exit(main())
