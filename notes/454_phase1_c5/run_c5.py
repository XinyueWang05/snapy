#!/usr/bin/env python
"""DRAFT driver for the C5 runs of the #454 study, phase 1.

It builds a deck's starting state, steps one build (the C5 base or the design A
prototype) and saves raw states, fluxes and the floor record. It computes no
score. compare_c5.py compares two saved runs. README.md has the commands, the
file format, the sources of every setting and questions Q1 to Q9, agreed.

The saved names and shapes are those of ../454_phase1_contacts/run.py, with
[variables, nx3, nx2, nx1] in place of its [7, 1, nx2, 384].

R  = rule-text-454.md at cshsgy/snapy 272b87be6bb6137ce28731823648c3c8c08a05b5.
P2 = prototype-plan-454-v2.md at jihenghu/snapy bce276513c5b7e7e091d7e7ae89e55ce84e82fca.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, "..", "..", "examples")
BUILDS = {"base": "60bed3261eb080b9b4762d4e997666da01e91250",  # R 30
          "prototype": "f3ced0af4fbdfe593174af89bb7ae1f2b8123c47"}
RULES = {"off": "off", "D": "donor", "P": "flux-recon", "B": "recon"}
STEPS = 20  # R 29
NG = 3
RGAS = 8.31446261815324
FLOORS = ("counts", "sizes", "amounts", "cells", "steps", "partial")
TOTALS = ("totals", "size_totals", "amount_totals", "cell_totals", "step_totals", "partial_totals", "attempts", "reference")
RK3 = ((0.0, 1.0, 1.0), (0.75, 0.25, 0.25), (1 / 3, 2 / 3, 2 / 3))

# dt None: snapy's own max_time_step, with its own smaller step after a rejection, as the example's loop does
# keyon: may run with the design A key (R 33). closure: the closure with the key off is asked for (R 32)
# filter: the base accepts dynamics/acoustic-filter with this deck (README, trials)
DECKS = {
    "straka":                dict(file="../../examples/straka.yaml", ranks=2, dt=None, keyon=False, closure=True, filter=False),
    "straka_single":         dict(file="../../examples/straka_single.yaml", ranks=1, dt=None, keyon=False, closure=True, filter=False),
    "c1_uniform":            dict(file="decks/c1_uniform.yaml", ranks=1, dt=0.3125, keyon=False, closure=True, filter=False),
    "straka_key":            dict(file="decks/straka_key.yaml", ranks=2, dt=None, keyon=True, closure=False, filter=True),
    "straka_single_key":     dict(file="decks/straka_single_key.yaml", ranks=1, dt=None, keyon=True, closure=False, filter=True),
    "counterflow_uniform":   dict(file="decks/counterflow_uniform.yaml", ranks=1, dt=110.0, keyon=True, closure=False, filter=False),
    "jupiter_crm_dry_small": dict(file="decks/jupiter_crm_dry_small.yaml", ranks=1, dt=None, keyon=True, closure=False, filter=True),
    "scheme9_rest":          dict(file="decks/scheme9_rest.yaml", ranks=1, dt=None, keyon=False, closure=False, filter=True),
    "cubed_sphere":          dict(file="decks/cubed_sphere.yaml", ranks=1, dt=1.0, keyon=False, closure=False, filter=True),
    "fp32_chemistry":        dict(file="decks/fp32_chemistry.yaml", ranks=1, dt=0.1, keyon=False, closure=False, filter=True),
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def deck_path(name):
    return os.path.normpath(os.path.join(HERE, DECKS[name]["file"]))


def deck_for(name, build, rule, closure, filt):
    """The deck with the arm set. Nothing else is changed."""
    with open(deck_path(name)) as f:
        cfg = yaml.safe_load(f)
    vertical = cfg["dynamics"]["reconstruct"]["vertical"]
    if rule != "off":
        cfg["integration"]["vic-net-flux"] = RULES[rule]
        vertical["consistent-temperature-umin"] = 0.0  # snapy asks for 0 with the key on, closure on or off
    if closure == "on":
        vertical["consistent-temperature"] = True
    if filt == "on":
        cfg["dynamics"]["acoustic-filter"] = True
    if build == "prototype":  # R 64: the prototype's run adds the recording key; the base has no record
        cfg["dynamics"]["face-event-counts"] = True
    if "vic-cancel-counterflow" in cfg["integration"]:
        sys.exit("R 33: #454's key is left out")
    return cfg


# ---------------------------------------------------------------- starting states

def straka(cfg, block):
    """examples/straka.cpp:54-114, same order of operations. YAML reads 1.e5 as text, hence float()."""
    p, eos, buf = {k: float(v) for k, v in cfg["problem"].items()}, block.module("hydro.eos"), dict(block.named_buffers())
    grav = -cfg["forcing"]["const-gravity"]["grav1"]
    rd = RGAS / eos.species_weight()
    cp = eos.species_cv_ref() + rd
    x3, x2, x1 = torch.meshgrid(buf["coord.x3v"].double(), buf["coord.x2v"].double(), buf["coord.x1v"].double(), indexing="ij")
    w = torch.zeros_like(buf["hydro.D"], dtype=torch.float64)
    temp = p["Ts"] - grav * x1 / cp
    w[4] = p["p0"] * torch.pow(temp / p["Ts"], cp / rd)
    L = torch.sqrt(((x2 - p["xc"]) / p["xr"]).square() + ((x1 - p["zc"]) / p["zr"]).square())
    temp += torch.where(L <= 1, p["dT"] * (torch.cos(L * torch.pi) + 1.0) / 2.0, 0.0)
    w[0] = w[4] / (rd * temp)
    out = {"hydro_w": w}
    if "scalar" in cfg:
        b = {k: float(v) for k, v in cfg["geometry"]["bounds"].items()}
        out["scalar_r"] = ((x1 - b["x1min"]) / (b["x1max"] - b["x1min"])).clamp(0.0, 1.0)[None].clone()
    return out


def jupiter(cfg, block, path, seed):
    """examples/run_hydro.cpp:63-136: a dry adiabat up to Tmin, isothermal above, 0.01 m/s noise in x1 and x2 velocity."""
    import kintera

    p, buf = {k: float(v) for k, v in cfg["problem"].items()}, dict(block.named_buffers())
    grav = -cfg["forcing"]["const-gravity"]["grav1"]
    tx = kintera.ThermoX(kintera.ThermoOptions.from_yaml(path))
    x1f, x1v = buf["coord.dx1f"], buf["coord.dx1v"]
    w = torch.zeros_like(buf["hydro.D"], dtype=torch.float64)
    n3, n2, n1 = w.shape[1:]
    temp = p["Ts"] * torch.ones((n3, n2), dtype=torch.float64)
    pres = p["Ps"] * torch.ones((n3, n2), dtype=torch.float64)
    x = torch.ones((n3, n2, 1), dtype=torch.float64)
    first, last = NG, n1 - NG - 1

    def put(i):
        w[4, :, :, i] = pres
        w[0, :, :, i] = tx.compute("V->D", (tx.compute("TPX->V", (temp, pres, x)),))

    tx.extrapolate_dz(temp, pres, x, dz=x1f[first].item() / 2.0, grav=grav, ds_dz=0.0)
    i = first
    while i <= last:
        put(i)
        if (temp < p["Tmin"]).any():
            break
        tx.extrapolate_dz(temp, pres, x, dz=x1v[i + 1].item(), grav=grav, ds_dz=0.0)
        i += 1
    mu = 1.0 / dict(block.named_buffers())["hydro.eos.thermo.inv_mu"][0].item()
    while i <= last:  # as the example: it starts again at the layer where the adiabat stopped
        pres = pres * torch.exp(-grav * mu * x1v[i] / (RGAS * temp))
        put(i)
        i += 1
    gen = torch.Generator().manual_seed(seed)
    for k in (1, 2):
        w[k] += 0.01 * torch.rand(w[k].shape, dtype=torch.float64, generator=gen)
    return {"hydro_w": w}


def contact_gas(w, vapour):
    """Uniform vapour, 15 % He by mole of the dry gas, 1e5 Pa (the two contact tests)."""
    w[6] = vapour
    w[5] = (1 - w[6]) * (0.15 * 0.004002602 / (0.85 * 0.002016 + 0.15 * 0.004002602))
    w[4] = 1.0e5


def counterflow(cfg, block):
    """tests/test_vic_counterflow.py:70-88 and 95-98 at b495250d, vapour 0.05 in every layer (P2 357)."""
    s = tuple(block.part((0, 0, 0), False))
    w = torch.zeros_like(dict(block.named_buffers())["hydro.D"])[s].contiguous()
    contact_gas(w, 0.05)
    w[0] = 1.0
    w[0] = block.module("hydro.eos").compute("W->T", (w,)) / 348.0
    w[1:4] = 5.0e-5 * torch.randn(w[1:4].shape, dtype=w.dtype, generator=torch.Generator().manual_seed(12))
    return {"hydro_w": torch.nn.functional.pad(w, (3, 3, 3, 3, 0, 0), mode="replicate")}


def c1(cfg):
    """tests/test_consistent_temperature.py:61-80 and 95-97, uniform=True, g = 0, wind -40 m/s (R 21)."""
    ru, mu = 8.314462618, torch.tensor([0.002016, 0.004002602, 0.018015], dtype=torch.float64)
    w = torch.zeros(7, 1, 1, cfg["geometry"]["cells"]["nx1"], dtype=torch.float64)
    w[6] = 0.05
    w[5] = (1 - w[6]) * (0.15 * mu[1] / (0.85 * mu[0] + 0.15 * mu[1]))
    r = (ru / mu * torch.stack((1 - w[5] - w[6], w[5], w[6]), -1)).sum(-1)[0, 0]
    w[4] = 1.0e5
    w[0] = w[4] / (r * 348.0)
    w[1] = -40.0
    return {"hydro_w": torch.nn.functional.pad(w, (3, 3, 0, 0, 0, 0), mode="replicate")}


def rest(block):
    """tests/test_acoustic_filter_rest.py:114-144, run: isothermal 250 K, 1e-7 K noise, seed 0."""
    grav, rd = 9.80616, 287.0
    z = block.module("coord").buffer("x1v").double()
    p = 1.0e5 * torch.exp(-grav * z / (rd * 250.0))
    rho = p / (rd * 250.0)
    w = torch.zeros(block.module("hydro").buffer("D").shape, dtype=torch.float64)
    dT = 1.0e-7 * torch.randn(w[0].shape, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    w[4] = p
    w[0] = rho * (1.0 - dT * rho * rd / p)
    return {"hydro_w": w}


def sphere(block, panel):
    """tests/test_pert_sphere.py, analytic_state, and tests/test_acoustic_sphere.py:62-66: a 100 Pa pulse on panel 1."""
    rd = RGAS / 29.0e-3
    r = dict(block.named_buffers())["coord.x1v"].double().view(1, 1, -1)
    w = torch.zeros_like(dict(block.named_buffers())["hydro.D"], dtype=torch.float64)
    w[4] = 1.0e5 * torch.exp(-9.8 * (r - 6.371e6) / (rd * 250.0))
    w[0] = w[4] / (rd * 250.0)
    if panel == 1:
        w[4, NG + 0, NG + 2, NG + 4] += 100.0
    return {"hydro_w": w}


def fp32(block):
    """tests/test_sk4_mesh_chemistry.py, fill, and tests/test_perturbation_kinetics.py:51: pressure x 1.001 at x2 index 5."""
    w = block.module("hydro").buffer("D").clone().zero_()
    z = block.module("coord").buffer("x1v")
    temp = (400.0 - 1.0e-3 * z).clamp_min(150.0)
    rd = RGAS * block.module("hydro.eos.thermo").buffer("inv_mu")[0]
    pressure = 1.0e7 * (temp / 400.0) ** (24.79 / (rd * 0.001))
    w[4] = pressure
    w[0] = pressure / (rd * temp)
    for row, y in ((5, 0.01), (6, 0.001), (8, 1.0e-5), (10, 1.0e-6)):
        w[row].fill_(y)
    w[1] = 0.01 * torch.sin(torch.pi * z / 2.0e5)
    w[4, :, 5, :] *= 1.001
    return {"hydro_w": w, "scalar_r": torch.full_like(w[:1], 0.001)}


def start(name, cfg, path, blocks, seed):
    if name.startswith("straka"):
        return [straka(cfg, b) for b in blocks]
    if name == "jupiter_crm_dry_small":
        return [jupiter(cfg, blocks[0], path, seed)]
    if name == "counterflow_uniform":
        return [counterflow(cfg, blocks[0])]
    if name == "c1_uniform":
        return [c1(cfg)]
    if name == "scheme9_rest":
        return [rest(blocks[0])]
    if name == "cubed_sphere":
        return [sphere(b, i) for i, b in enumerate(blocks)]
    return [fp32(blocks[0])]


# ------------------------------------------------------------------------- the run

class Model:
    """A Mesh, or for the FP32 deck one MeshBlock with chemistry, as its test does."""

    def __init__(self, name, path, test_only):
        import snapy

        self.single = name == "fp32_chemistry"
        if self.single:
            import kintera

            self.obj = snapy.MeshBlock(snapy.MeshBlockOptions.from_yaml(path))
            self.obj.set_chemistry(kintera.KineticsOptions.from_yaml(path))
            self.blocks = [self.obj]
        else:
            opts = snapy.MeshOptions.from_yaml(path)
            if test_only:  # R 12: only by an explicit call, never from a deck
                opts.block().hydro().icorr().test_only_closure_off(True)
            self.obj = snapy.Mesh(opts)
            self.blocks = list(self.obj.blocks)

    def initialize(self, w):
        self.state = [self.obj.initialize(w[0])[0]] if self.single else self.obj.initialize(w)[0]

    def arg(self):
        return self.state[0] if self.single else self.state

    def max_time_step(self):
        return float(self.obj.max_time_step(self.arg()))

    def set_cycle(self, cycle):
        if not self.single:
            self.obj.set_cycle(cycle)

    def forward(self, dt, stage):
        self.obj.forward(self.arg(), dt, stage)

    def check_redo(self):
        return int(self.obj.check_redo(self.arg()))


class Saver:
    """Reads one block. Names as in the contact driver."""

    def __init__(self, block, state, cfg):
        self.block, self.state = block, state
        self.eos, self.buf = block.module("hydro.eos"), dict(block.named_buffers())
        self.cells = tuple(block.part((0, 0, 0), False))
        self.total = not cfg["dynamics"].get("perturbation")
        self.cartesian = cfg["geometry"]["type"] == "cartesian"
        self.n = tuple(self.get("hydro_u").shape[1:])  # nx3, nx2, nx1
        self.floors = "floor_counts" in self.buf
        self.key = "hydro.icorr.net_flux_stats" in self.buf
        self.rows = {}

    def get(self, key):
        return self.state[key][self.cells].numpy().copy()

    def add(self, key, value):
        self.rows.setdefault(key, []).append(value)

    def faces(self):
        s = self.cells
        return self.buf["hydro.F1"][s[0], s[1], s[2], NG : NG + self.n[2] + 1].numpy().copy()

    def side_ends(self, axis):
        """The x2 or x3 flux on the block's two end faces, for K1's horizontal exports."""
        q, s = self.buf[f"hydro.F{axis}"], list(self.cells)
        dim, n = (2, self.n[1]) if axis == 2 else (1, self.n[0])
        parts = []
        for face in (NG, NG + n):
            s[dim] = slice(face, face + 1)
            parts.append(q[tuple(s)])
        return torch.cat(parts, dim).numpy().copy()

    def net_flux_stats(self):
        return self.buf["hydro.icorr.net_flux_stats"].numpy().copy() if self.key else np.full(4, np.nan)

    def solve_transfers(self):
        n3, n2, n1 = self.n
        if not self.key:
            return np.full((2, n3, n2, n1 + 1), np.nan)
        s = self.cells
        q = [self.buf["hydro.K_vic_mass_" + k + "_1"][0, s[1], s[2], NG : NG + n1 + 1] for k in ("dry", "total")]
        return torch.stack(q).numpy().copy()

    def temperature(self):
        """From the conserved state, as the contact driver. The perturbation form keeps
        departures in hydro_u, so there the primitive state of the step is used."""
        w = self.eos.compute("U->W", (self.state["hydro_u"].clone(),)) if self.total else self.state["hydro_w"].clone()
        return self.eos.compute("W->T", (w,))[self.cells[1:]].numpy().copy()

    def stage(self):
        out = {"stage_u": self.get("hydro_u"), "stage_f1": self.faces(), "stage_f1_solve": self.solve_transfers(),
               "stage_net_flux_stats": self.net_flux_stats()}
        for axis, n in ((2, self.n[1]), (3, self.n[0])):
            if self.cartesian and n > 1:
                out[f"stage_f{axis}_ends"] = self.side_ends(axis)
        if "scalar_s" in self.state and self.state["scalar_s"].numel():
            out["stage_s"] = self.get("scalar_s") if self.state["scalar_s"].dim() == 4 else self.state["scalar_s"].numpy().copy()
        return out

    def attempt(self, stages):
        for key in stages[0]:
            self.add(key, np.stack([q[key] for q in stages]))
        self.add("u", self.get("hydro_u"))
        self.add("w", self.get("hydro_w"))
        self.add("temperature", self.temperature())
        for key in FLOORS if self.floors else ():
            self.add("floor_" + key, self.buf["floor_" + key].numpy().copy())

    def grid(self):
        out = {}
        for axis, n in zip((1, 2, 3), self.n[::-1]):
            out[f"x{axis}f"] = self.buf[f"coord.x{axis}f"][NG : NG + n + 1].numpy().copy() if n > 1 else self.buf[f"coord.x{axis}f"].numpy().copy()
        thermo = {k: self.buf.get("hydro.eos.thermo." + k) for k in ("inv_mu", "cv0", "u0")}
        out.update({"gas_" + k: q.numpy().copy() for k, q in thermo.items() if q is not None})
        return out

    def totals(self):
        return {"floor_" + k: self.buf["floor_" + k].numpy().copy() for k in TOTALS} if self.floors else {}


def package():
    import snapy

    root, libs = os.path.dirname(snapy.__file__), {}
    for top, _, names in os.walk(root):
        for name in names:
            if ".so" in name:
                libs[os.path.relpath(os.path.join(top, name), root)] = sha256(os.path.join(top, name))
    v = importlib.metadata.version
    return dict(snapy=v("snapy"), kintera=v("kintera"), pyharp=v("pyharp"), torch=torch.__version__, numpy=np.__version__,
                python=platform.python_version(), libraries_sha256=libs)


def check_build(build):
    pack = package()
    local, want = pack["snapy"].partition("+")[2], BUILDS[build]
    if len(local) < 8 or local != "g" + want[: len(local) - 1]:
        sys.exit(f"installed snapy {pack['snapy']} is not a clean build of the {build}, {want}")
    return pack


@torch.no_grad()
def march(args):
    pack = check_build(args.build)
    deck = DECKS[args.deck]
    rank, world = int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    if world != deck["ranks"]:
        sys.exit(f"{args.deck} runs in {deck['ranks']} process(es): torchrun --standalone --nproc-per-node={deck['ranks']}")
    cfg = deck_for(args.deck, args.build, args.rule, args.closure, args.filter)
    used = os.path.join(args.out, "deck-used.yaml" if world == 1 else f"deck-used-{rank}.yaml")
    with open(used, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    test_only = args.rule != "off" and args.closure == "off"
    meta = dict(status="", label="TEST ONLY" if test_only else "", build=args.build, build_sha=BUILDS[args.build], build_options=args.record_build,
                package=pack, deck=args.deck, deck_file=DECKS[args.deck]["file"], deck_sha256=sha256(deck_path(args.deck)),
                deck_used_sha256=sha256(used), driver_sha256=sha256(__file__), rule=args.rule, closure=args.closure, filter=args.filter,
                settings={k: v for k, v in vars(args).items() if k not in ("out", "list", "record_build")}, changed_value=args.change_one_value,
                threads=torch.get_num_threads(), rank=rank, ranks=world, rk3_weights=RK3)
    n = STEPS if args.full else args.steps
    kind = "FULL length" if args.full else "SHORT run"

    def finish(ended, done, tries):
        text = f"DRAFT. {kind}, {done} of {n} steps accepted" + ("" if args.full else ": unscored")
        meta.update(status=text, ended=ended, steps_asked=n, steps_accepted=done, attempts=tries)
        return meta

    try:
        m = Model(args.deck, used, test_only)
        first = start(args.deck, cfg, used, m.blocks, args.noise_seed)
        if args.change_one_value:  # for the trials: one start value moved by one unit in the last place
            q = first[0]["hydro_w"][4]
            i = tuple(k // 2 for k in q.shape)
            # one FP64 unit does not survive the FP32 departures, so there a relative 1e-6
            q[i] = q[i] * (1 + 1e-6) if cfg["dynamics"].get("perturbation") else torch.nextafter(q[i], q[i] + 1)
        m.initialize(first)
        savers = [Saver(b, s, cfg) for b, s in zip(m.blocks, m.state)]
        starts = [dict(start_u=s.get("hydro_u"), start_w=s.get("hydro_w"), **s.grid()) for s in savers]
        rows, done, clock, tries, ended = [], 0, 0.0, 0, "all steps taken"
        while done < n:
            tries += 1
            m.set_cycle(done + 1)
            dt = deck["dt"] or m.max_time_step()
            stages = [[] for _ in savers]
            for stage in range(3):
                m.forward(dt, stage)
                for q, s in zip(stages, savers):
                    q.append(s.stage())
            redo = m.check_redo()
            for q, s in zip(stages, savers):
                s.attempt(q)
            if redo == 0:
                done, clock = done + 1, clock + dt
            rows.append((done + (redo != 0), 1 + (rows[-1][1] if rows and rows[-1][4] else 0), dt, clock, redo))
            if redo and (deck["dt"] or redo < 0 or tries >= n + 40):
                ended = f"rejected at step {rows[-1][0]}, attempt {rows[-1][1]}"
                break
    except RuntimeError as err:  # a refusal by snapy, at the build or in the first stage
        text = str(err).split("\n")[0]
        return finish("refused by snapy: " + (text if "/" not in text else text.rsplit("/", 1)[-1]), 0, 0)
    for i, (s, one) in enumerate(zip(savers, starts)):
        out = {**one, **{k: np.stack(v) for k, v in s.rows.items()}, **s.totals()}
        for j, k in enumerate(("step", "attempt", "dt", "time", "redo")):
            out[k] = np.array([r[j] for r in rows], dtype=np.float64 if k in ("dt", "time") else np.int64)
        block = rank * len(savers) + i
        np.savez(os.path.join(args.out, "run.npz" if world * len(savers) == 1 else f"run-block{block}.npz"), **out)
    meta["floor_record"] = "recorded" if savers[0].floors else "no floor record in this build (R 49)"
    meta["blocks"] = world * len(savers)
    return finish(ended, done, tries)


# ----------------------------------------------------------------- the list of runs

def name_of(deck, build, rule="off", closure="off", filt="off"):
    return f"{deck}-{build}-{rule}-closure_{closure}-filter_{filt}"


def plan():
    """Runs and comparisons that R 29-33 asks for: [(what, run A, run B)]."""
    pairs = []
    for d, c in DECKS.items():
        for f in ("off", "on") if c["filter"] else ("off",):
            pairs.append(("R 30, keys off" + (", filter on" if f == "on" else ""), (d, "base", "off", "off", f), (d, "prototype", "off", "off", f)))
        if c["closure"]:
            pairs.append(("R 32, closure on, key off", (d, "base", "off", "on", "off"), (d, "prototype", "off", "on", "off")))
            pairs.append(("R 32, REPORTED ONLY: the same against the base with the closure off", (d, "base", "off", "off", "off"), (d, "prototype", "off", "on", "off")))
        if c["keyon"]:
            for r in "DPB":
                pairs.append((f"R 31, key on, rule {r}: closure off against on", (d, "prototype", r, "off", "off"), (d, "prototype", r, "on", "off")))
                pairs.append((f"R 33, REPORTED ONLY: key on, rule {r}, against the base", (d, "base", "off", "off", "off"), (d, "prototype", r, "on", "off")))
    return pairs


def listing(what, only):
    pairs = [p for p in plan() if only in (None, p[1][0])]
    if what == "compare":
        for text, a, b in pairs:
            print(f"python compare_c5.py OUT/{name_of(*a)} OUT/{name_of(*b)}  # {text}")
        return
    seen = []
    for _, a, b in pairs:
        seen += [q for q in (a, b) if q not in seen]
    for d, build, r, c, f in sorted(seen, key=lambda q: (q[1], q[0])):
        launch = "python" if DECKS[d]["ranks"] == 1 else f"torchrun --standalone --nproc-per-node={DECKS[d]['ranks']}"
        print(f"{launch} run_c5.py --deck {d} --build {build} --rule {r} --closure {c} --filter {f} --full --out OUT/{name_of(d, build, r, c, f)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deck", choices=DECKS)
    p.add_argument("--build", choices=BUILDS, help="which build is installed; checked against the package version")
    p.add_argument("--rule", choices=RULES, default="off", help="design A key: off, or face rule D, P or B")
    p.add_argument("--closure", choices=("on", "off"), default="off", help="off with the key on is TEST ONLY (R 12)")
    p.add_argument("--filter", choices=("on", "off"), default="off", help="dynamics/acoustic-filter")
    p.add_argument("--steps", type=int, help="take this many accepted steps only: an unscored trial")
    p.add_argument("--full", action="store_true", help=f"{STEPS} accepted steps; only after the rule is fixed (R 74)")
    p.add_argument("--noise-seed", type=int, default=1, help="Q2, agreed: jupiter_crm_dry_small only. The example draws from an unseeded generator")
    p.add_argument("--change-one-value", action="store_true", help="trials only: move one start pressure by one unit in the last place (FP32 deck: by 1e-6 of itself)")
    p.add_argument("--out", help="new directory for the files")
    p.add_argument("--record-build", default="", help="build options, saved as text")
    p.add_argument("--list", choices=("runs", "compare"), help="print the full set of commands and stop")
    args = p.parse_args()
    if args.list:
        return listing(args.list, args.deck)
    if not (args.deck and args.build and args.out):
        p.error("--deck, --build and --out are needed")
    if args.full == (args.steps is not None):
        p.error("give --steps N for a trial, or --full")
    if args.full and args.change_one_value:
        p.error("--change-one-value is for trials only")
    if args.rule != "off" and (args.build == "base" or not DECKS[args.deck]["keyon"] or args.filter == "on"):
        p.error("the design A key runs on the prototype, on the decks of R 33, with the filter off (R 16)")
    rank = int(os.environ.get("RANK", "0"))
    os.makedirs(args.out, exist_ok="WORLD_SIZE" in os.environ)
    if any(q.startswith(f"meta-{rank}") or q == "meta.json" for q in os.listdir(args.out)):
        sys.exit("the output directory holds a run already")
    torch.set_num_threads(1)
    meta = march(args)
    with open(os.path.join(args.out, "meta.json" if meta["ranks"] == 1 else f"meta-{rank}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{args.deck} {args.build} rule {args.rule} closure {args.closure} filter {args.filter} {meta['label']}: {meta['ended']}. {meta['status']}", flush=True)
    if meta["ranks"] > 1:
        os._exit(0)  # the process group has no clean end in this loop


if __name__ == "__main__":
    main()
