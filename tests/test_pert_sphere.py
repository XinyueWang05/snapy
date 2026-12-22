#!/usr/bin/env python3
"""Lane 5 (perturbation form on the cubed sphere, #436; design note #419
"Lane 5 - cubed sphere"): one case per lane-5 promise.

The deck is six gnomonic-equiangle panels in one process (cubed-sphere layout),
a dry one-species ideal-moist gas, constant radial gravity and an isothermal
250 K reference column given in radius (dynamics/reference-column height is
x1 = r on this grid). With `dynamics.perturbation: true`, hydro_u stores the
departures rho', rho*u, E' about that column.

RED before lane 5: HydroImpl refuses the key on any non-Cartesian grid
("lane 1 covers Cartesian grids only; radial columns are lane 5"), so every
case that needs a key-on sphere block exits 1 and prints RED with the reason.

  python test_pert_sphere.py --case
      admission | reference | rest | seam | x1face | cache | gravity_work |
      total_sources

Case -> promise (#419 Lane 5):
  admission      L5.5  the key builds on gnomonic + cubed-sphere; each refusal
                       names its own reason (one-cell radial block, anomaly,
                       perturbation-flux, axial transport/exact, other layout)
  reference      L5.1  one FP64 global radial column, bitwise identical on all
                       six panels; p at faces and centres within 1e-14 of
                       the isothermal column's exact solution
  rest           L5.2+L5.3  exact rest: zero tendency on every stage and zero
                       departures after 100 RK3 steps, FP32/FP64, LMARS/HLLC,
                       interpolation orders 2/4, CPU and CUDA (signed zero ok)
  seam           L5.3  lateral faces carry departures with the shared cell
                       reference: one FP32 step of a p' bubble on a panel edge
                       stays within 8 eps32 max|p'| of FP64 at the seam cells
                       (total-pressure companions would round at eps32*p_h)
  x1face         L5.3  x1 keeps p'* in its own face array: one FP32 step of a
                       horizontally uniform radial p' stays within
                       8 eps32 max|p'| of FP64 and leaves lateral velocity zero
  cache          L5.4  metric/rotation products are cast once from FP64: every
                       FP32 coord buffer `<name>_f32` equals `<name>`.float()
                       bitwise, for at least the four lateral metric factors
  gravity_work   L5.2 energy  the face-mass work with A1*F: sum((E' + rho' Phi_c) V)
                       is conserved to round-off over 10 FP64 steps
  total_sources  L5.2 table  centrifugal, x1 mass source and Coriolis act on
                       totals: the key-on FP64 momentum tendency equals the
                       key-off one on the same total state within 1e-9 of its max
"""
import argparse
import copy
import os
import sys
import tempfile

import torch
import yaml
from torch.utils._python_dispatch import TorchDispatchMode

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from snapy import Mesh, MeshOptions, kIDN, kIPR, kIV1, kIV2, kIV3  # noqa: E402

R0 = 6.371e6
DEPTH = 2.4e4
GRAV = 9.8
T0 = 250.0
RD = 8.31446261815324 / 29.0e-3
EPS32 = 2.0 ** -23

BASE = {
    "reference-state": {"Tref": 0.0, "Pref": 1.0e5},
    "species": [{"name": "dry", "composition": {"O": 0.42, "N": 1.56, "Ar": 0.01},
                 "cv_R": 2.5}],
    "geometry": {
        "type": "gnomonic-equiangle",
        "bounds": {"x1min": R0, "x1max": R0 + DEPTH, "x2min_pi": -0.25,
                   "x2max_pi": 0.25, "x3min_pi": -0.25, "x3max_pi": 0.25},
        "cells": {"nx1": 8, "nx2": 8, "nx3": 8, "nghost": 3},
    },
    "distribute": {"layout": "cubed-sphere", "nb2": 1, "nb3": 1,
                   "blocks_per_process": 6, "verbose": False},
    "dynamics": {
        "perturbation": True,
        "reference-column": {"pressure": 1.0e5, "height": [R0, R0 + DEPTH],
                             "temperature": [T0, T0]},
        "equation-of-state": {"type": "ideal-moist", "limiter": False,
                              "density-floor": 1.0e-10, "pressure-floor": 1.0e-10},
        "reconstruct": {"vertical": {"type": "weno5", "scale": False, "shock": False},
                        "horizontal": {"type": "weno5", "scale": False, "shock": False}},
        "riemann-solver": {"type": "hllc"},
    },
    "boundary-condition": {"external": {
        "x1-inner": "reflecting", "x1-outer": "reflecting", "x2-inner": "custom",
        "x2-outer": "custom", "x3-inner": "custom", "x3-outer": "custom"}},
    "integration": {"type": "rk3", "cfl": 0.5, "implicit-scheme": 0,
                    "nlim": -1, "tlim": 1.0e12, "ncycle_out": 0},
    "forcing": {"const-gravity": {"grav1": -GRAV}},
}


def red(msg):
    print("RED:", msg, flush=True)
    sys.exit(1)


def deck(**edits):
    cfg = copy.deepcopy(BASE)
    for path, value in edits.items():
        node = cfg
        keys = path.split("/")
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        if value is None:
            node.pop(keys[-1], None)
        else:
            node[keys[-1]] = value
    return cfg


def build(cfg, device="cpu"):
    os.environ["DEVICE"] = device
    os.environ["DEVICE_ID"] = "0"
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False,
                                     dir=os.getcwd()) as f:
        yaml.safe_dump(cfg, f)
    try:
        mesh = Mesh(MeshOptions.from_yaml(f.name))
    finally:
        os.unlink(f.name)
    if device != "cpu":  # as examples/jw06.py: each block moves itself
        for block in mesh.blocks:
            block.to(torch.device(device))
    return mesh


DECKS = {}  # id(mesh) -> (cfg, device): the column helper rebuilds the deck


def build_or_red(cfg, device="cpu", what="the key-on sphere deck"):
    try:
        # the helper mesh is built and initialized before this one: a second
        # mesh cannot initialize while a built one waits uninitialized
        if cfg["dynamics"].get("perturbation"):
            column_of(cfg, device)
        mesh = build(cfg, device)
    except Exception as exc:  # RED until lane 5 admits the key on the sphere
        red(f"{what} cannot be built: {str(exc).splitlines()[0]}")
    DECKS[id(mesh)] = (cfg, device)
    return mesh


def analytic_state(mesh):
    """an isothermal hydrostatic guess; the key builds its column from the
    deck's reference-column during initialize, never from this state"""
    state = []
    for block in mesh.blocks:
        r = buf(block, "coord.x1v").double().view(1, 1, -1)
        w = buf(block, "hydro.D").double().clone().zero_()
        w[kIPR] = 1.0e5 * torch.exp(-GRAV * (r - R0) / (RD * T0))
        w[kIDN] = w[kIPR] / (RD * T0)
        state.append({"hydro_w": w})
    return state


_COLUMNS = {}


def column_of(cfg, device="cpu"):
    """per block (cells, faces) of the key's reference column: the column
    exists only after initialize, so a helper mesh of the same deck is
    initialized once and its column read"""
    key = (yaml.safe_dump(cfg), device)
    if key not in _COLUMNS:
        mesh = build(cfg, device)
        mesh.initialize(analytic_state(mesh))
        _COLUMNS[key] = [(buf(b, "hydro.ref.column_cells").clone(),
                          buf(b, "hydro.ref.column_faces").clone())
                         for b in mesh.blocks]
    return _COLUMNS[key]


def buf(block, name):
    return dict(block.named_buffers())[name]


def coord(block):
    return block.module("coord")


def rest_state(mesh, perturb=None):
    """the reference column at rest on every block; perturb(block, w) may add a
    departure to the primitive rows before initialize"""
    state = []
    for block, (cells, _) in zip(mesh.blocks, column_of(*DECKS[id(mesh)])):
        cells = cells.double()  # rho, p, T, y...
        w = buf(block, "hydro.D").double().clone().zero_()
        w[kIDN] = cells[0].view(1, 1, -1)
        w[kIPR] = cells[1].view(1, 1, -1)
        if perturb:
            perturb(block, w)
        state.append({"hydro_w": w})
    state, _ = mesh.initialize(state)
    return state


def step(mesh, state, dt, on_stage=None):
    nst = len(mesh.blocks[0].module("intg").stages)
    for s in range(nst):
        mesh.forward(state, dt, s)
        if on_stage:
            on_stage(s)
    assert mesh.check_redo(state) == 0


NG = BASE["geometry"]["cells"]["nghost"]


def interior(block, t):
    """the (k, j, i) interior of a cell array with nghost ghosts on each side"""
    return t[..., NG:-NG, NG:-NG, NG:-NG]


# --------------------------------------------------------------------------
def case_admission():
    build_or_red(deck(), what="gnomonic + cubed-sphere with the key")
    refusals = {
        "nx1": deck(**{"geometry/cells/nx1": 1}),
        "anomaly": deck(**{"dynamics/anomaly": True}),
        "perturbation-flux": deck(**{"dynamics/perturbation-flux": True}),
        "conserve-axial-momentum (transport)":
            deck(**{"dynamics/conserve-axial-momentum": "transport"}),
        "conserve-axial-momentum (exact)":
            deck(**{"dynamics/conserve-axial-momentum": "exact"}),
        "cubed-sphere": deck(**{"distribute/layout": "slab",
                                "distribute/blocks_per_process": 1}),
    }
    bad = []
    for reason, cfg in refusals.items():
        word = reason.split(" ")[0]
        try:
            build(cfg)
            bad.append(f"{reason}: built, expected a refusal")
        except Exception as exc:
            msg = str(exc)
            if "lane 1 covers Cartesian" in msg or word not in msg:
                bad.append(f"{reason}: refusal does not name it: {msg.splitlines()[0]}")
    if bad:
        red("; ".join(bad))
    print("admission and the named refusals hold")


def case_reference():
    mesh = build_or_red(deck())
    mesh.initialize(analytic_state(mesh))
    cells = [buf(b, "hydro.ref.column_cells") for b in mesh.blocks]
    faces = [buf(b, "hydro.ref.column_faces") for b in mesh.blocks]
    for n in range(1, 6):
        assert torch.equal(cells[n], cells[0]) and torch.equal(faces[n], faces[0]), n
    # the isothermal column's exact solution, p = p_b exp(-g (r - r_b) / (R T0)),
    # at the faces and the cell centres (R from the column's own rho, p, T)
    b = mesh.blocks[0]
    x1f = buf(b, "coord.x1f").double()
    pf = faces[0].double()
    rho, pc, tc = (cells[0][k].double() for k in range(3))
    nc = rho.numel()
    gas = (pc / (rho * tc)).mean().item()
    assert ((pc / (rho * tc) - gas).abs() / gas).max().item() <= 1.0e-14
    exact = lambda r: 1.0e5 * torch.exp(-GRAV * (r - R0) / (gas * T0))  # noqa: E731
    xc = 0.5 * (x1f[1:nc + 1] + x1f[:nc])
    ef = ((pf[:nc + 1] - exact(x1f[:nc + 1])).abs() / exact(x1f[:nc + 1])).max().item()
    ec = ((pc - exact(xc)).abs() / exact(xc)).max().item()
    assert ef <= 1.0e-14 and ec <= 1.0e-14, f"column vs exact: faces {ef:.3e}, centres {ec:.3e}"
    print(f"shared column bitwise on 6 panels; p vs the exact column: faces {ef:.2e}, "
          f"centres {ec:.2e} (relative)")


def case_rest():
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    combos = [(prec, rs, order) for prec in ("float64", "float32")
              for rs in ("hllc", "lmars") for order in (2, 4)]
    for device in devices:
        for prec, rs, order in combos:
            cfg = deck(**{"dynamics/precision": prec,
                          "dynamics/riemann-solver/type": rs,
                          "geometry/cells/interp_order": order})
            mesh = build_or_red(cfg, device, f"rest deck {device}/{prec}/{rs}/o{order}")
            state = rest_state(mesh)

            def zero_tendency(s):
                # the tendency of the interior cells: hydro.D's ghost cells
                # are never written (uninitialized memory on CUDA)
                for n, b in enumerate(mesh.blocks):
                    d = interior(b, buf(b, "hydro.D"))
                    nz = int(torch.count_nonzero(d))
                    assert nz == 0, (device, prec, rs, order, s, n, nz,
                                     d.abs().max().item())

            for _ in range(100):
                step(mesh, state, 10.0, zero_tendency)
            for v in state:
                assert torch.count_nonzero(v["hydro_u"]) == 0, (device, prec, rs, order)
            print(f"exact rest {device} {prec} {rs} order {order}: 100 steps")


def bubble_runs(perturb, steps=1, dt=5.0):
    out = {}
    for prec in ("float64", "float32"):
        mesh = build_or_red(deck(**{"dynamics/precision": prec}), what=f"{prec} deck")
        state = rest_state(mesh, perturb)
        for _ in range(steps):
            step(mesh, state, dt)
        out[prec] = (mesh, state)
    return out


def departure_rows(runs, cells=lambda e: [e]):
    """the stored departure rows rho' and E' (hydro_u under the key) after
    the step: FP32 against FP64, per row, |u32 - u64| over the selected
    interior cells and 8 eps32 max|u64| over all of them (the fp32-label
    one-step rule). Totals formed in FP32 carry eps32*p_h by construction,
    so the comparison reads the stored rows, not hydro_w"""
    out = {}
    for row, name in ((kIDN, "rho'"), (kIPR, "E'")):
        worst, top = 0.0, 0.0
        for v64, v32, b in zip(runs["float64"][1], runs["float32"][1],
                               runs["float64"][0].blocks):
            a = interior(b, v64["hydro_u"][row].double())
            e = a - interior(b, v32["hydro_u"][row].double())
            top = max(top, a.abs().max().item())
            worst = max([worst] + [c.abs().max().item() for c in cells(e)])
        out[name] = (worst, 8 * EPS32 * top)
    return out


def check_rows(rows, where):
    bad = [f"{n}: {w:.3e} > {b:.3e}" for n, (w, b) in rows.items() if not w <= b]
    assert not bad, f"{where}: " + "; ".join(bad)
    return "; ".join(f"{n} {w:.3e} <= {b:.3e}" for n, (w, b) in rows.items())


def case_seam():
    amp = 100.0

    def edge_bubble(block, w):
        a = buf(block, "coord.x2v").double().view(1, -1, 1)
        w[kIPR] += amp * torch.exp(-((a - 0.25 * torch.pi) / 0.1) ** 2)
        w[kIDN] = w[kIPR] / (RD * T0)

    # (k, j, i) interior: the seam cells are the first and last two columns
    # along each panel direction
    seam = lambda e: [e[:2], e[-2:], e[:, :2], e[:, -2:]]  # noqa: E731
    msg = check_rows(departure_rows(bubble_runs(edge_bubble), seam), "seam cells")
    print("seam cells within 8 eps32 max|departure|:", msg)


def case_x1face():
    amp = 100.0

    def radial(block, w):
        r = buf(block, "coord.x1v").double().view(1, 1, -1)
        w[kIPR] += amp * torch.sin(torch.pi * (r - R0) / DEPTH)
        w[kIDN] = w[kIPR] / (RD * T0)

    runs = bubble_runs(radial)
    msg = check_rows(departure_rows(runs), "x1 p'*")
    # lateral momentum of a horizontally uniform p': zero analytically, the
    # lateral flux and metric terms cancelling at rounding (FP64 ~1e-18 m/s);
    # under the fp32 one-step rule on the momentum rows, interior cells (the
    # first draft read ghosts too and asked for exact zero, which FP64 fails)
    worst = top = 0.0
    for v64, v32, b in zip(runs["float64"][1], runs["float32"][1], runs["float64"][0].blocks):
        m64 = interior(b, v64["hydro_u"][kIV1:kIV3 + 1].double())
        m32 = interior(b, v32["hydro_u"][kIV1:kIV3 + 1].double())
        top = max(top, m64.abs().max().item())
        worst = max(worst, (m32[1:] - m64[1:]).abs().max().item())
    assert worst <= 8 * EPS32 * top, \
        f"lateral momentum {worst:.3e} > 8 eps32 max|rho u| {8 * EPS32 * top:.3e}"
    print(f"x1 p'*: {msg}; lateral momentum {worst:.3e} <= {8 * EPS32 * top:.3e}")


class CastProbe(TorchDispatchMode):
    """records ops whose output dtype is not every floating input's dtype
    (as tests/test_perturbation_no_cast.py)"""

    def __init__(self):
        super().__init__()
        self.casts = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        ins = [a for a in list(args) + list(kwargs.values())
               if isinstance(a, torch.Tensor) and a.is_floating_point()]
        outs = [o for o in (out if isinstance(out, (tuple, list)) else (out,))
                if isinstance(o, torch.Tensor) and o.is_floating_point()]
        convert = str(func.overloadpacket) in ("aten._to_copy", "aten.copy_", "aten.to")
        big = [t for t in ins + outs if convert or t.numel() > 1]
        if len({t.dtype for t in big}) > 1:
            self.casts.append((str(func), sorted(str(t.dtype) for t in big),
                               [tuple(t.shape) for t in big][:4]))
        return out


def metric_inputs(block, dtype):
    """a moving total state and zero fluxes and departures on one panel, in
    `dtype`, for forward_perturbation (the split metric terms alone)"""
    w = buf(block, "hydro.D").double().clone().zero_()
    r = buf(block, "coord.x1v").double().view(1, 1, -1)
    w[kIPR] = 1.0e5 * torch.exp(-GRAV * (r - R0) / (RD * T0))
    w[kIDN] = w[kIPR] / (RD * T0)
    w[kIV2], w[kIV3], w[kIV1] = 20.0, -10.0, 0.1
    w = w.to(dtype)
    # face arrays are cell-shaped (face i of cell i, as hydro.F1/P1)
    z = torch.zeros_like(w)
    return w, z, z.clone(), z.clone(), z[0].clone(), z[0].clone()


def case_cache():
    """the metric products are cast once (L5.4): on FP32 inputs the
    sphere's perturbation metric terms (GnomonicEquiangle.
    forward_perturbation) perform no cross-dtype op once the first call has
    converted the FP64 masters, and return FP32. The probe runs on the
    calling thread, so it calls the operator directly: the mesh's block
    workers run outside a Python dispatch mode, and the private cast caches
    are never registered buffers (utils/tensor_cast_cache.hpp)"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mesh = build_or_red(deck(**{"dynamics/precision": "float32"}), device)
    rest_state(mesh)
    c = coord(mesh.blocks[0])
    args = metric_inputs(mesh.blocks[0], torch.float32)
    c.forward_perturbation(*args)
    probe = CastProbe()
    with probe:
        out = c.forward_perturbation(*args)
    assert out.dtype == torch.float32, out.dtype
    assert not probe.casts, f"{len(probe.casts)} cross-dtype ops: " + \
        "; ".join(map(str, probe.casts[:12]))
    print(f"metric cache ({device}): no cross-dtype op in the FP32 metric terms")


def corrected_pe(block, rho1):
    """the potential energy the shared x1 work keeps exact with E'
    (src/hydro/gravity_work.hpp, corrected_pe_work): P = sum V [rho'
    phi(r_c) - grav1 <(r - r_c)^2> d rho'/dr], r_c the r^2 centroid
    (radial_mid on gnomonic-equiangle), the slope the three-point
    quadratic one (one-sided at the x1 walls)"""
    xf = buf(block, "coord.x1f").double()[NG:-NG]
    xv = buf(block, "coord.x1v").double()[NG:-NG]
    h = xf[1:] - xf[:-1]
    rb = 0.5 * (xf[1:] + xf[:-1])
    vol = rb * rb * h + h ** 3 / 12.0
    shift = rb * h ** 3 / (6.0 * vol)
    var = (rb * rb * h ** 3 / 12.0 + h ** 5 / 80.0) / vol - shift * shift
    rc = rb + shift
    n = xv.numel()
    j = torch.arange(n).clamp(1, n - 2) - 1
    a, b_, c = xv[j], xv[j + 1], xv[j + 2]
    x = xv
    # derivative at x of the quadratic through (a, b_, c)
    w0 = (2 * x - b_ - c) / ((a - b_) * (a - c))
    w1 = (2 * x - a - c) / ((b_ - a) * (b_ - c))
    w2 = (2 * x - a - b_) / ((c - a) * (c - b_))
    slope = w0 * rho1[..., j] + w1 * rho1[..., j + 1] + w2 * rho1[..., j + 2]
    # phi gauged to zero at the inner wall: sum(rho' V) changes only by
    # rounding, and g R0 times that rounding is not the work's error
    return GRAV * (rho1 * (rc - R0) + var * slope)


def case_gravity_work():
    def lift(block, w):
        r = buf(block, "coord.x1v").double().view(1, 1, -1)
        w[kIV1] = 0.5 * torch.sin(torch.pi * (r - R0) / DEPTH)

    mesh = build_or_red(deck())
    state = rest_state(mesh, lift)

    def budget():
        """sum((E' + P') V) and sum((|E'| + |P'|) V), the round-off scale"""
        tot = size = 0.0
        for b, v in zip(mesh.blocks, state):
            u = interior(b, v["hydro_u"].double())
            vol = interior(b, coord(b).cell_volume().double())
            pe = corrected_pe(b, u[kIDN])
            tot += ((u[kIPR] + pe) * vol).sum().item()
            size += ((u[kIPR].abs() + pe.abs()) * vol).sum().item()
        return tot, size

    e0, s0 = budget()
    scale = s0
    for _ in range(10):
        step(mesh, state, 5.0)
        scale = max(scale, budget()[1])
    drift = abs(budget()[0] - e0) / scale
    assert drift <= 1.0e-12, f"sum((E' + P') V) drift {drift:.3e} of sum(|E'| + |P'|) V"
    print(f"face-mass work: energy budget drift {drift:.3e}")


def case_total_sources():
    """the velocity-dependent momentum sources act on totals (L5.2 table).
    (a) centrifugal and lateral kinetic metrics: forward_perturbation on a
    moving total state with zero fluxes and departures equals the formulas on
    the total density; (b) Coriolis, the hypothesis: the key-on Coriolis
    increment over one stage equals the key-off one on the same total state.
    Both within 1e-9 of their max. (The first draft compared whole key-on
    and key-off stages; the two schemes reconstruct different variables, so
    their advection differs at truncation, not round-off.)"""
    column_of(deck())  # before any mesh of this case is built
    mesh = build_or_red(deck())
    rest_state(mesh)
    worst = []
    for b in mesh.blocks:
        w, f1, f2, f3, dpf, dpc = metric_inputs(b, torch.float64)
        div = coord(b).forward_perturbation(w, f1, f2, f3, dpf, dpc)
        cos = buf(b, "coord.cosine_cell_kj").double()
        sin2 = buf(b, "coord.sine_cell_kj").double() ** 2
        r = buf(b, "coord.x1v").double().view(1, 1, -1)
        rho, v2, v3 = w[kIDN], w[kIV2], w[kIV3]
        want = torch.stack([
            -rho * (v2 * (v2 + v3 * cos) + v3 * (v3 + v2 * cos)) / r,
            -buf(b, "coord.x_ov_rD_kji").double() * rho * v3 * v3 * sin2,
            -buf(b, "coord.y_ov_rC_kji").double() * rho * v2 * v2 * sin2])
        got = div[kIV1:kIV3 + 1]
        worst.append(max(((interior(b, got[k]) - interior(b, want[k])).abs().max()
                          / interior(b, want[k]).abs().max()).item() for k in range(3)))
    assert max(worst) <= 1.0e-9, f"metric sources on totals: {max(worst):.3e}"

    coriolis = {"type": "xyz", "traditional": True, "omega1": 7.29212e-5}

    def wind(block, w):
        w[kIV2], w[kIV3], w[kIV1] = 20.0, -10.0, 0.1

    change = {}
    for key in (False, True):
        for cor in (False, True):
            cfg = deck(**({"forcing/coriolis": coriolis} if cor else {}))
            if not key:
                cfg["dynamics"].pop("perturbation")
                cfg["dynamics"].pop("reference-column")
            m = build_or_red(cfg, what=f"key {'on' if key else 'off'} deck")
            state = []
            for b, (cells, _) in zip(m.blocks, column_of(deck())):
                w = buf(b, "hydro.D").double().clone().zero_()
                w[kIDN] = cells[0].double().view(1, 1, -1)
                w[kIPR] = cells[1].double().view(1, 1, -1)
                wind(b, w)
                state.append({"hydro_w": w})
            state, _ = m.initialize(state)
            before = [v["hydro_u"][kIV1:kIV3 + 1].double().clone() for v in state]
            m.forward(state, 1.0, 0)
            change[key, cor] = [interior(b, v["hydro_u"][kIV1:kIV3 + 1].double() - u0)
                                for b, v, u0 in zip(m.blocks, state, before)]
    inc = {k: [a - b for a, b in zip(change[k, True], change[k, False])] for k in (False, True)}
    scale = max(t.abs().max().item() for t in inc[False])
    diff = max((a - b).abs().max().item() for a, b in zip(inc[False], inc[True]))
    assert diff <= 1.0e-9 * scale, f"Coriolis key on vs off {diff:.3e} (max {scale:.3e})"
    # (c) the FP32 key-on Coriolis increment against the FP64 one, under the
    # fp32 one-step rule on the momentum rows (8 eps32 max|rho u|)
    change32, top = {}, 0.0
    for cor in (False, True):
        cfg = deck(**({"forcing/coriolis": coriolis} if cor else {}),
                   **{"dynamics/precision": "float32"})
        m = build_or_red(cfg, what="FP32 key-on deck")
        state = []
        for b, (cells, _) in zip(m.blocks, column_of(cfg)):
            w = buf(b, "hydro.D").double().clone().zero_()
            w[kIDN] = cells[0].double().view(1, 1, -1)
            w[kIPR] = cells[1].double().view(1, 1, -1)
            wind(b, w)
            state.append({"hydro_w": w})
        state, _ = m.initialize(state)
        before = [v["hydro_u"][kIV1:kIV3 + 1].double().clone() for v in state]
        top = max(top, max(interior(b, u0).abs().max().item()
                           for b, u0 in zip(m.blocks, before)))
        m.forward(state, 1.0, 0)
        change32[cor] = [interior(b, v["hydro_u"][kIV1:kIV3 + 1].double() - u0)
                         for b, v, u0 in zip(m.blocks, state, before)]
    inc32 = [a - b for a, b in zip(change32[True], change32[False])]
    diff32 = max((a - b).abs().max().item() for a, b in zip(inc32, inc[True]))
    assert diff32 <= 8 * EPS32 * top, \
        f"FP32 Coriolis {diff32:.3e} > 8 eps32 max|rho u| {8 * EPS32 * top:.3e}"
    print(f"total-momentum sources: metric {max(worst):.3e}; Coriolis {diff:.3e} "
          f"<= 1e-9 * {scale:.3e}; FP32 Coriolis {diff32:.3e} <= {8 * EPS32 * top:.3e}")


def case_graph():
    """an FP32 key-on sphere under strict cuda-graph captures each stage once:
    after four steps the executor reports 3 captures per block (one per RK3
    stage) and replays every stage, as the FP64 key-on sphere does. A buffer
    that a stage re-allocates moves the store generation in the graph key
    and recaptures every replay (JW06 C24 P32 did: captures == replays)"""
    if not torch.cuda.is_available():
        print("graph: skipped, no CUDA device")
        return
    for prec in ("float64", "float32"):
        cfg = deck(**{"dynamics/precision": prec,
                      "integration/execution": "cuda-graph",
                      "integration/execution-strict": True})
        mesh = build_or_red(cfg, "cuda", f"{prec} cuda-graph deck")
        state = rest_state(mesh, lambda b, w: w.__setitem__(kIV2, 10.0))
        nst = len(mesh.blocks[0].module("intg").stages)
        for cycle in range(1, 5):
            mesh.set_cycle(cycle)
            step(mesh, state, 5.0)
        rep = dict(mesh.execution_report())
        nb = len(mesh.blocks)
        assert rep["eager"] == 0 and rep["replays"] == 4 * nst * nb, (prec, rep)
        assert rep["captures"] == nst * nb, \
            f"{prec}: {rep['captures']} captures for {nb} blocks x {nst} stages " \
            f"(want {nst} per block); replays {rep['replays']}"
        print(f"graph {prec}: {rep['captures'] // nb} captures per block, "
              f"{rep['replays']} replays")


CASES = {f.__name__[5:]: f for f in [case_admission, case_reference, case_rest,
                                     case_seam, case_x1face, case_cache,
                                     case_gravity_work, case_total_sources,
                                     case_graph]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, choices=sorted(CASES))
    CASES[ap.parse_args().case]()
