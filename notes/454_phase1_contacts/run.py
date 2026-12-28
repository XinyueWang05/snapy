#!/usr/bin/env python
"""DRAFT driver for the phase 1 contact cases C2, C3, C4 and C7 of the #454 study.

It builds the starting state, steps the prototype and saves raw states and the
floor record. It computes no score and prints none. README.md has the commands,
the file format and questions Q1 to Q10, agreed; a setting that the rule text does
not fix is an option below, marked with its question.

R = notes/454_net_flux_solve/rule-text-454.md at
cshsgy/snapy 272b87be6bb6137ce28731823648c3c8c08a05b5.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOTYPE = "f3ced0af4fbdfe593174af89bb7ae1f2b8123c47"
RULES = {"D": "donor", "P": "flux-recon", "B": "recon", "off": "off"}
RULE_ROUNDS, RULE_WARM = 20, 10  # C7: R line 37, DR line 202
NG, DZ, T0, P0 = 3, 500.0, 348.0, 1.0e5
# as in the C1 deck's starting state, tests/test_consistent_temperature.py:57-59
RU = 8.314462618
MU = torch.tensor([0.002016, 0.004002602, 0.018015], dtype=torch.float64)
RK3 = ((0.0, 1.0, 1.0), (0.75, 0.25, 0.25), (1 / 3, 2 / 3, 2 / 3))
FLOORS = ("counts", "sizes", "amounts", "cells", "steps", "partial")
TOTALS = ("totals", "size_totals", "amount_totals", "cell_totals", "step_totals", "partial_totals", "attempts", "reference")

# the values of R lines 23, 25, 27 and 37
CASES = {
    "C2": dict(deck="c2.yaml", lower=[0.65], g=[0.0], wind=[-4.0, -40.0], dt=[27.5, 110.0], seed=[None], time=2200.0),
    "C3": dict(deck="c3.yaml", lower=[0.80, 0.90], g=[-1.0e-6, -10.0], wind=[0.0], dt=[110.0], seed=[1, 2, 3], time=2200.0),
    "C4": dict(deck="c4.yaml", lower=[0.80], g=[-10.0], wind=[-0.1], dt=[27.5, 110.0], seed=[1], time=2200.0),
    "C7": dict(deck="c7.yaml", lower=[0.65], g=[0.0], wind=[-4.0], dt=[27.5], seed=[None], time=None),
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def arm_text(rule, closure):
    return f"rule {rule}, closure {closure}" if rule != "off" else "main (design A key off, closure off)"


def deck_for(args, closure):
    """The deck file with the arm and the gravity set."""
    with open(args.deck) as f:
        cfg = yaml.safe_load(f)
    cfg["forcing"]["const-gravity"]["grav1"] = args.g
    if args.rule == "off":
        del cfg["integration"]["vic-net-flux"]
    else:
        cfg["integration"]["vic-net-flux"] = RULES[args.rule]
    if closure == "off":
        for side in cfg["dynamics"]["reconstruct"].values():
            side.pop("consistent-temperature", None)
            if args.rule == "off":  # with the key on, snapy asks for umin 0 on this path too
                side.pop("consistent-temperature-umin", None)
    if cfg["dynamics"].get("acoustic-filter") or "vic-cancel-counterflow" in cfg["integration"]:
        sys.exit("R lines 16 and 39: no acoustic filter and no vic-cancel-counterflow in C2 to C4 and C7")
    return cfg


def build(cfg, path, test_only):
    import snapy

    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    opts = snapy.MeshOptions.from_yaml(path)
    if test_only:  # R line 12: only by an explicit call, never from a deck
        opts.block().hydro().icorr().test_only_closure_off(True)
    return snapy.Mesh(opts)


def start(cfg, args):
    """Primitive starting state, interior cells [7, 1, nx2, nx1]."""
    import snapy

    n, nx2 = cfg["geometry"]["cells"]["nx1"], cfg["geometry"]["cells"]["nx2"]
    w = torch.zeros(7, 1, 1, n, dtype=torch.float64)
    w[6] = 0.05
    w[6, ..., : n // 2] = args.lower
    w[5] = (1 - w[6]) * (0.15 * MU[1] / (0.85 * MU[0] + 0.15 * MU[1]))
    R = (RU / MU * torch.stack((1 - w[5] - w[6], w[5], w[6]), -1)).sum(-1)[0, 0]
    w[4] = P0
    if args.g:
        w[4, 0, 0] = P0 * torch.exp(torch.cumsum(args.g * DZ / (R * T0), 0))
    w[0] = w[4] / (R * T0)
    if args.g:
        w = snapy.balance_column(w, torch.full((n,), DZ, dtype=torch.float64), -args.g, rtol=1e-13, max_iter=2000)[0]
    w = w.expand(7, 1, nx2, n).clone()
    w[1] = args.wind
    if args.seed is not None and args.noise:
        gen = torch.Generator().manual_seed(args.seed)
        shape = (1, nx2, n)
        if args.noise_kind == "uniform":
            q = 2 * torch.rand(shape, dtype=torch.float64, generator=gen) - 1
        else:
            q = torch.randn(shape, dtype=torch.float64, generator=gen)
        w[1] = w[1] + args.noise * q
    return w


class Column:
    """One block with its ends."""

    def __init__(self, cfg, path, test_only, w, args):
        self.mesh = build(cfg, path, test_only)
        self.block = self.mesh.blocks[0]
        self.eos = self.block.module("hydro.eos")
        self.buf = dict(self.block.named_buffers())
        self.cells = tuple(self.block.part((0, 0, 0), False))
        side = NG if w.shape[2] > 1 else 0
        full = torch.nn.functional.pad(w, (NG, NG, side, side), mode="replicate")
        self.start = {"hydro_w": full.clone(), "hydro_u": self.eos.compute("W->U", (full.clone(),)).clone()}
        self.state = self.mesh.initialize([{"hydro_w": full}])[0]
        self.ends = args.ends if cfg["boundary-condition"]["external"]["x1-inner"] == "custom" else None

    def fill(self):
        """Write the three cells beyond each driver-filled x1 end, before every stage."""
        for key in ("hydro_u", "hydro_w") if self.ends else ():
            q = self.state[0][key]
            if self.ends == "hold":  # the starting state, unchanged in time
                q[..., :NG], q[..., -NG:] = self.start[key][..., :NG], self.start[key][..., -NG:]
            else:  # copy: the end cell of the current state
                q[..., :NG], q[..., -NG:] = q[..., NG : NG + 1].clone(), q[..., -NG - 1 : -NG].clone()

    def stage(self, dt, stage):
        self.fill()
        self.mesh.forward(self.state, dt, stage)

    def get(self, key):
        return self.state[0][key][self.cells].numpy().copy()

    def faces(self):
        """The register's x1 flux of the stage on the faces of the interior cells."""
        s = self.cells
        q = self.buf["hydro.F1"][s[0], s[1], s[2]]
        return q[..., NG : NG + self.get("hydro_u").shape[-1] + 1].numpy().copy()

    def net_flux_stats(self):
        """Four counters of design A's solve, summed by snapy from the start of
        the step; README.md defines them. NaN with the key off: main's solve has
        no such counters, and zero would read as "no cut"."""
        q = self.buf.get("hydro.icorr.net_flux_stats")
        return np.full(4, np.nan) if q is None else q.numpy().copy()

    def solve_transfers(self):
        """What design A's solve added to stage_f1 on the same faces: row 0 the dry
        gas (H2), row 1 the sum over all gases. stage_f1 minus this is the explicit
        transfer. NaN with the key off. snapy keeps no such part for He and H2O."""
        n = self.get("hydro_u").shape[-1] + 1
        s = self.cells
        if "hydro.icorr.net_flux_stats" not in self.buf:
            return np.full((2,) + self.get("hydro_u").shape[1:3] + (n,), np.nan)
        q = [self.buf["hydro.K_vic_mass_" + k + "_1"][0, s[1], s[2], NG : NG + n] for k in ("dry", "total")]
        return torch.stack(q).numpy().copy()

    def temperature(self):
        w = self.eos.compute("U->W", (self.state[0]["hydro_u"].clone(),))
        return self.eos.compute("W->T", (w,))[self.cells[1:]].numpy().copy()


def package():
    import snapy

    root = os.path.dirname(snapy.__file__)
    libs = {}
    for top, _, names in os.walk(root):
        for name in names:
            if ".so" in name:
                libs[os.path.relpath(os.path.join(top, name), root)] = sha256(os.path.join(top, name))
    version = importlib.metadata.version("snapy")
    return dict(snapy=version, kintera=importlib.metadata.version("kintera"), torch=torch.__version__,
                numpy=np.__version__, python=platform.python_version(), libraries_sha256=libs)


def status(full, length, ended, done):
    """Says how long the run was. No run is called scored here: this driver
    computes no score, and whether a run counts is decided elsewhere."""
    if not full:
        return f"DRAFT. SHORT run, {length}: unscored"
    if ended != done:
        return f"DRAFT. FULL length asked, {length}, but it ended early: no score computed by the driver"
    return f"DRAFT. FULL length, {length}: no score computed by the driver"


def metadata(args, decks):
    pack = package()
    local = pack["snapy"].partition("+")[2]
    if local != "g" + PROTOTYPE[: len(local) - 1] or len(local) < 8:
        text = f"installed snapy {pack['snapy']} is not a clean build of the prototype {PROTOTYPE}"
        if not args.other_build:
            sys.exit(text + "; --other-build overrides")
        print("WARNING:", text)
    settings = {k: v for k, v in vars(args).items() if k not in ("out", "deck", "list", "record_build")}
    return dict(status="", label="TEST ONLY" if args.rule != "off" and args.closure == "off" else "",
                arm=arm_text(args.rule, args.closure), prototype=PROTOTYPE, build_options=args.record_build,
                package=pack, deck=os.path.basename(args.deck), deck_sha256=sha256(args.deck),
                deck_used={k: sha256(v) for k, v in decks.items()}, driver_sha256=sha256(__file__),
                acoustic_filter="absent", settings=settings, threads=torch.get_num_threads(),
                grid=dict(dx1_m=DZ, ghost_cells=NG), rk3_weights=RK3,
                variables=["rho_or_dry", "x1", "x2", "x3", "energy_or_pressure", "He", "H2O"])


@torch.no_grad()
def march(args):
    cfg = deck_for(args, args.closure)
    used = os.path.join(args.out, "deck-used.yaml")
    c = Column(cfg, used, args.rule != "off" and args.closure == "off", start(cfg, args), args)
    meta = metadata(args, {"deck-used.yaml": used})
    n = round(args.time / args.dt) if args.full else args.steps
    rows, keep = [], {k: [] for k in ("stage_u", "stage_f1", "stage_f1_solve", "stage_net_flux_stats", "u", "w", "temperature")}
    keep.update({"floor_" + k: [] for k in FLOORS})
    first = {"start_u": c.get("hydro_u"), "start_w": c.start["hydro_w"][c.cells].numpy().copy()}
    first.update({"ends_" + k[-1]: torch.cat((q[..., :NG], q[..., -NG:]), -1).numpy() for k, q in c.start.items()})
    ended, cycle, clock = "all steps taken", 0, 0.0
    for step in range(1, n + 1):
        left, dt, attempt = args.dt, args.dt, 0
        while left > 0:
            attempt += 1
            c.mesh.set_cycle(cycle + 1)
            u, f, added, stats = [], [], [], []
            for s in range(3):
                c.stage(dt, s)
                u.append(c.get("hydro_u"))
                f.append(c.faces())
                added.append(c.solve_transfers())
                stats.append(c.net_flux_stats())
            redo = int(c.mesh.check_redo(c.state))
            for key, q in (("stage_u", np.stack(u)), ("stage_f1", np.stack(f)), ("stage_f1_solve", np.stack(added)), ("stage_net_flux_stats", np.stack(stats)), ("u", c.get("hydro_u")),
                           ("w", c.get("hydro_w")), ("temperature", c.temperature())):
                keep[key].append(q)
            for key in FLOORS:
                keep["floor_" + key].append(c.buf["floor_" + key].numpy().copy())
            if not redo:
                cycle, clock, left = cycle + 1, clock + dt, left - dt
            rows.append((step, attempt, dt, clock, redo))
            if redo and (args.on_reject == "stop" or redo < 0 or attempt >= 40):
                ended = f"rejected at step {step}, attempt {attempt}"
                break
            if redo:
                dt *= 0.5
        if ended.startswith("rejected"):
            break
    out = {k: np.stack(v) for k, v in keep.items()}
    out.update({"floor_" + k: c.buf["floor_" + k].numpy().copy() for k in TOTALS})
    for i, k in enumerate(("step", "attempt", "dt", "time", "redo")):
        out[k] = np.array([r[i] for r in rows], dtype=np.float64 if k in ("dt", "time") else np.int64)
    np.savez(os.path.join(args.out, "run.npz"), **first, **out)
    meta.update(status=status(args.full, f"{n} steps", ended, "all steps taken"), ended=ended, steps_asked=n, attempts=len(rows))
    return meta


@torch.no_grad()
def cost(args):
    """C7: raw times of one stage; no median, no ratio."""
    cols, decks = {}, {}
    for name, closure in (("on", "on"), ("off_1", "off"), ("off_2", "off")):
        cfg = deck_for(args, closure)
        decks[f"deck-used-{name}.yaml"] = path = os.path.join(args.out, f"deck-used-{name}.yaml")
        if not cols:
            w = start(cfg, args)
        cols[name] = Column(cfg, path, closure == "off", w, args)
    meta = metadata(args, decks)
    names = list(cols)

    def step(c, cycle, state=None):
        c.mesh.set_cycle(cycle)
        if state is not None:
            for key, q in state.items():
                c.state[0][key].copy_(q)
        c.fill()
        t = time.perf_counter_ns()
        c.mesh.forward(c.state, args.dt, 0)
        t = time.perf_counter_ns() - t
        for s in (1, 2):  # the rest of the step, not timed
            c.stage(args.dt, s)
        return t, int(c.mesh.check_redo(c.state))

    warm = [step(cols[args.warm_arm], k + 1)[1] for k in range(args.warm)]
    if any(warm):
        sys.exit("a warm-up step was rejected")
    saved = {k: cols[args.warm_arm].state[0][k].clone() for k in ("hydro_u", "hydro_w")}
    for name in names:  # one untimed step each, so that no arm pays the first call
        step(cols[name], args.warm + 1, saved)
    ns, redo, load = np.zeros((args.rounds, 3), np.int64), np.zeros((args.rounds, 3), np.int64), []
    for r in range(args.rounds):
        load.append(os.getloadavg())
        for i in range(3):
            k = (r + i) % 3
            ns[r, k], redo[r, k] = step(cols[names[k]], args.warm + 1, saved)
    out = dict(stage_ns=ns, redo=redo, load=np.array(load), saved_u=saved["hydro_u"].numpy(), saved_w=saved["hydro_w"].numpy())
    for name, c in cols.items():
        out.update({f"floor_{k}_{name}": c.buf["floor_" + k].numpy().copy() for k in TOTALS})
    np.savez(os.path.join(args.out, "cost.npz"), **out)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    full = args.rounds >= RULE_ROUNDS and args.warm == RULE_WARM
    length = f"{args.rounds} rounds after {args.warm} warm-up steps"
    meta.update(status=status(full, length, "", ""), ended="all rounds taken", columns=names, label="TEST ONLY for off_1 and off_2", pinned_cpus=affinity,
                arm=f"rule {args.rule}, closure on against closure off", cpus=os.cpu_count())
    if affinity and len(affinity) > 1:
        print("WARNING: the process is not pinned to one CPU (R line 37); start it with taskset -c N")
    return meta


def commands(case):
    c = CASES[case]
    if case == "C7":
        base = "taskset -c N python run.py --case C7 --rule D --rounds 20 --out OUT/"
        return [base + "C7", base + "C7-slab --deck decks/c7_slab.yaml"]
    out = []
    for rule in RULES:
        for closure in ("on", "off") if rule != "off" else ("off",):
            for lower in c["lower"]:
                for g in c["g"]:
                    for wind in c["wind"]:
                        for dt in c["dt"]:
                            for seed in c["seed"]:
                                name = f"{case}-{rule}-{closure}-{lower:g}-g{g:g}-u{wind:g}-dt{dt:g}" + (f"-s{seed}" if seed else "")
                                line = f"python run.py --case {case} --rule {rule} --closure {closure} --lower {lower:g} --g={g:g} --wind={wind:g} --dt {dt:g}"
                                out.append(line + (f" --seed {seed}" if seed else "") + f" --full --out OUT/{name}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case", choices=CASES)
    p.add_argument("--rule", choices=RULES, default="D", help="face rule of design A; off: the key off, which stands for main")
    p.add_argument("--closure", choices=("on", "off"), default="on", help="off with the key on is TEST ONLY (R line 12)")
    p.add_argument("--lower", type=float, help="vapour mass fraction below the contact")
    p.add_argument("--g", type=float, help="grav1, m/s2")
    p.add_argument("--wind", type=float, help="starting x1 velocity, m/s, upward positive")
    p.add_argument("--dt", type=float, help="step, s")
    p.add_argument("--seed", type=int, help="noise seed (C3, C4)")
    p.add_argument("--steps", type=int, help="take this many steps only")
    p.add_argument("--full", action="store_true", help="the case's full length; only after the rule is fixed (R line 74)")
    p.add_argument("--ends", choices=("hold", "copy"), default="hold", help="Q1, agreed: what the driver writes beyond the ends")
    p.add_argument("--noise", type=float, default=5.0e-5, help="noise amplitude, m/s")
    p.add_argument("--noise-kind", choices=("uniform", "normal"), default="uniform", help="Q3, agreed")
    p.add_argument("--on-reject", choices=("stop", "halve"), default="stop", help="Q5, agreed")
    p.add_argument("--rounds", type=int, default=20, help="C7")
    p.add_argument("--warm", type=int, default=10, help="C7: warm-up steps")
    p.add_argument("--warm-arm", choices=("on", "off_1"), default="on", help="Q8, agreed: which arm makes C7's saved state")
    p.add_argument("--deck", help="default: the case's deck in decks/")
    p.add_argument("--out", help="new directory for the files")
    p.add_argument("--record-build", default="CMAKE_BUILD_TYPE=Release CUDA=OFF NETCDF=ON BUILD_TESTS=OFF", help="build options, saved as text")
    p.add_argument("--other-build", action="store_true", help="accept another snapy build; the version is recorded")
    p.add_argument("--list", choices=(*CASES, "all"), help="print the full set of commands and stop")
    args = p.parse_args()
    if args.list:
        for case in CASES if args.list == "all" else (args.list,):
            print("\n".join(commands(case)))
        return
    if not args.case or not args.out:
        p.error("--case and --out are needed")
    c = CASES[args.case]
    for key in ("lower", "g", "wind", "dt", "seed"):
        given = getattr(args, key)
        if given is None:
            if len(c[key]) > 1:
                p.error(f"{args.case} needs --{key}, one of {c[key]}")
            setattr(args, key, c[key][0])
        elif given not in c[key]:
            p.error(f"{args.case}: --{key} {given} is not in the rule, {c[key]}")
    if args.rule == "off" and args.closure == "on":
        p.error("the closure with implicit-scheme 1 and the design A key off is refused by snapy (R line 11)")
    if args.case == "C7" and args.rule == "off":
        p.error("C7 has the design A key on in both arms (R line 37)")
    if args.full == (args.steps is not None) and args.case != "C7":
        p.error("give --steps N for a trial, or --full")
    args.time = c["time"]
    args.deck = os.path.abspath(args.deck or os.path.join(HERE, "decks", c["deck"]))
    os.makedirs(args.out)  # never into an existing directory
    torch.set_num_threads(1)
    meta = (cost if args.case == "C7" else march)(args)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{args.case} {meta['arm']} {meta['label']}: {meta['ended']}; saved. {meta['status']}")


if __name__ == "__main__":
    main()
