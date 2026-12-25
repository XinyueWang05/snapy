"""Regression for dynamics/reconstruct/vertical/consistent-temperature.

An isothermal composition contact carried at a uniform speed through a closed
column (snapy#494 study, part 3): with density and mass fractions reconstructed
separately the face temperature drifts once the contact smears, and the cells
below the contact heat or cool by a few K. The consistent-temperature closure
derives the face density from the reconstructed temperature wherever the
stencil composition varies and the face carries transport.

usage: python test_consistent_temperature.py [--cuda]
"""
import os
import sys
import tempfile
from pathlib import Path

import torch
import yaml
import snapy
from cuda_build import build_has_cuda, skip

KEY = "consistent-temperature"

DECK = """
reference-state: {Tref: 0., Pref: 100000.}
species:
- {name: H2, composition: {H: 2}, cv_R: 2.5, phase: gas}
- {name: He, composition: {He: 1}, cv_R: 1.5, phase: gas}
- {name: H2O, composition: {H: 2, O: 1}, cv_R: 3., phase: gas}
geometry:
  type: cartesian
  bounds: {x1min: 0., x1max: 192000., x2min: 0., x2max: 6400000., x3min: 0., x3max: 1.}
  cells: {nx1: 384, nx2: 1, nx3: 1, nghost: 3}
distribute: {layout: slab, backend: gloo, nb2: 1, nb3: 1, blocks_per_process: 1}
dynamics:
  precision: float64
  equation-of-state: {type: ideal-moist, density-floor: 1.e-10, pressure-floor: 1.e-10, limiter: true}
  reconstruct:
    vertical: {type: weno5, scale: true, shock: true}
    horizontal: {type: weno5, scale: true, shock: true}
  riemann-solver: {type: hllc}
boundary-condition:
  external: {x1-inner: reflecting, x1-outer: reflecting, x2-inner: periodic, x2-outer: periodic, x3-inner: periodic, x3-outer: periodic}
integration: {type: rk3, cfl: 0.3, implicit-scheme: 0, nlim: -1, tlim: 1.e9, ncycle_out: 0, execution: eager}
forcing: {const-gravity: {grav1: 0.}}
outputs: []
"""

RU = 8.314462618
MU = torch.tensor([0.002016, 0.004002602, 0.018015], dtype=torch.float64)
T0 = 348.0


def make_mesh(cfg):
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as deck:
        yaml.safe_dump(cfg, deck)
        deck.flush()
        return snapy.Mesh(snapy.MeshOptions.from_yaml(deck.name))


def column(n, uniform, g):
    """Primitive state of the isothermal column: vapour 0.65 below / 0.05 above
    (or 0.05 everywhere), dry gas 85 % H2 / 15 % He by mole, 1e5 Pa, 348 K."""
    w = torch.zeros(7, 1, 1, n, dtype=torch.float64)
    w[6] = 0.05
    if not uniform:
        w[6, ..., : n // 2] = 0.65
    w[5] = (1 - w[6]) * (0.15 * MU[1] / (0.85 * MU[0] + 0.15 * MU[1]))
    R = (RU / MU * torch.stack((1 - w[5] - w[6], w[5], w[6]), -1)).sum(-1)[0, 0]
    dz = 500.0
    w[4] = 1.0e5
    w[0] = w[4] / (R * T0)
    if g:
        p = 1.0e5 * torch.exp(torch.cumsum(g * dz / (R * T0), 0))
        w[4, 0, 0] = p
        w[0, 0, 0] = p / (R * T0)
        w = snapy.balance_column(
            w, torch.full((n,), dz, dtype=torch.float64), -g, rtol=1e-13, max_iter=2000
        )[0]
    return w


@torch.no_grad()
def run(device, key, uniform=False, g=0.0, dt=0.3125, steps=80, wind=-40.0):
    cfg = yaml.safe_load(DECK)
    cfg["forcing"]["const-gravity"]["grav1"] = g
    if key is not None:
        cfg["dynamics"]["reconstruct"]["vertical"][KEY] = key
    mesh = make_mesh(cfg)
    block = mesh.blocks[0]
    block.to(torch.device(device))
    assert block.module("hydro.recon1").options.consistent_temperature() == bool(key)
    sl = tuple(block.part((0, 0, 0), False))
    n = cfg["geometry"]["cells"]["nx1"]
    w = column(n, uniform, g)
    w[1] = wind
    seed = torch.nn.functional.pad(w, (3, 3, 0, 0, 0, 0), mode="replicate").to(device)
    state = mesh.initialize([{"hydro_w": seed}])[0]
    eos = block.module("hydro.eos")
    peak = 0.0
    for step in range(steps):
        mesh.set_cycle(step + 1)
        for stage in range(3):
            mesh.forward(state, dt, stage)
        assert not mesh.check_redo(state)
        prim = eos.compute("U->W", (state[0]["hydro_u"].clone(),))
        temp = eos.compute("W->T", (prim,))[sl[1:]]
        assert torch.isfinite(temp).all()
        # the 32 layers around the contact; the ends see the walls
        mid = (temp - T0)[..., n // 2 - 16 : n // 2 + 16]
        peak = max(peak, float(mid.abs().max()))
    return state[0]["hydro_u"].clone(), peak


def test_moving_contact(device):
    _, off = run(device, False)
    _, on = run(device, True)
    print(device, "moving contact, peak |T - 348| (K): key off", off, "key on", on)
    # the baseline error of the separate reconstruction, and its removal
    assert 3.0 < off < 4.0, off
    assert on < 1.0e-6, on


def test_key_off_default(device):
    u_default, _ = run(device, None, steps=20)
    u_off, _ = run(device, False, steps=20)
    assert torch.equal(u_default, u_off)


def test_uniform_composition_bitwise(device):
    # faces with uniform composition are untouched: plain path (g = 0) and
    # the gravity-balanced path (g < 0), key on vs off
    for g in (0.0, -1.0e-3):
        u_off, _ = run(device, False, uniform=True, g=g, steps=20)
        u_on, _ = run(device, True, uniform=True, g=g, steps=20)
        assert torch.equal(u_off, u_on), g


def test_at_rest_bitwise(device):
    # a contact at rest (below the speed gate) is untouched, plain path
    u_off, _ = run(device, False, g=0.0, steps=20, wind=0.0)
    u_on, _ = run(device, True, g=0.0, steps=20, wind=0.0)
    assert torch.equal(u_off, u_on)


def _refused_only_with_key(cfg, phrase, absent=None):
    """The deck must build with the key off (so a refusal with the key on is the
    guard's) and must be refused with the key on, with the guard's own message."""
    make_mesh(cfg)
    cfg["dynamics"]["reconstruct"]["vertical"][KEY] = True
    try:
        make_mesh(cfg)
    except RuntimeError as err:
        assert phrase in str(err), err
        assert absent is None or absent not in str(err), err
    else:
        raise AssertionError("key accepted: " + phrase)


def test_refuses_perturbation():
    # a deck with a valid reference column (the perturbation path needs one;
    # without it the mesh is refused earlier for that reason, not by the guard)
    cfg = yaml.safe_load(Path(__file__).with_name("test_reference_column.yaml").read_text())
    _refused_only_with_key(cfg, "not available with dynamics/perturbation", "perturbation-flux")


def test_refuses_perturbation_flux_and_fp32():
    cfg = yaml.safe_load(DECK)
    cfg["dynamics"]["anomaly"] = True
    cfg["dynamics"]["perturbation-flux"] = True
    _refused_only_with_key(cfg, "not available with dynamics/perturbation-flux")
    cfg = yaml.safe_load(DECK)
    cfg["dynamics"]["precision"] = "float32"
    _refused_only_with_key(cfg, "requires dynamics/precision float64")


def test_refuses_column_solve():
    cfg = yaml.safe_load(DECK)
    cfg["integration"]["implicit-scheme"] = 1
    _refused_only_with_key(cfg, "requires integration/implicit-scheme 0")


if __name__ == "__main__":
    torch.set_num_threads(1)
    device = "cuda" if "--cuda" in sys.argv else os.environ.get("DEVICE", "cpu")
    if device.startswith("cuda") and not build_has_cuda():
        skip("requires a CUDA build and device")
    test_moving_contact(device)
    test_key_off_default(device)
    test_uniform_composition_bitwise(device)
    test_at_rest_bitwise(device)
    test_refuses_column_solve()
    test_refuses_perturbation()
    test_refuses_perturbation_flux_and_fp32()
    print("OK", device)
