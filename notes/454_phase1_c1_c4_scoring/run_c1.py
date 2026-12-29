#!/usr/bin/env python
"""Driver for C1 of the #454 study. It steps the run and saves raw states and the floor record.
It computes no score and prints none.

R = notes/454_net_flux_solve/rule-text-454.md at cshsgy/snapy ae3ac6e2e5a21eef3dceb389e402932ffe7aac5c.

Set-up (R 21): the deck and the starting column are taken from tests/test_consistent_temperature.py (DECK, column),
not copied. Two keys are added: the closure (R 21) and dynamics/face-event-counts (R 49, 64). The design A key, the
acoustic filter (R 16) and vic-cancel-counterflow stay absent. consistent-temperature-umin stays absent too, so the
explicit path keeps its default of 0.01 m/s (R 11, README A3); the value is read back from the loaded options and saved.

Stepping, saved arrays and meta.json are those of ../454_phase1_contacts/run.py, whose functions are used here.
Arrays: README.md there. snapy's own outputs are not used (outputs: []).

usage: python run_c1.py --full --out DIR     the 80 steps of R 21; only after the texts are confirmed (R 74)
       python run_c1.py --load-only          builds and initializes the block, takes no step, saves nothing
       python run_c1.py --smoke --out DIR    another, made-up column (SMOKE below); never a C1 result
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CONTACTS = os.path.join(os.path.dirname(HERE), "454_phase1_contacts", "run.py")
TEST = os.path.join(ROOT, "tests", "test_consistent_temperature.py")
RULE = dict(cells=384, lower=0.65, upper=0.05, wind=-40.0, dt=0.3125, steps=80)  # R 21
SMOKE = dict(cells=64, lower=0.30, upper=0.10, wind=7.0, dt=0.25, steps=6)  # made up, not a case of R


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


contacts = load(CONTACTS, "contacts_run")


def test_file():
    sys.path.insert(0, os.path.dirname(TEST))  # it imports cuda_build from its own folder
    try:
        return load(TEST, "c1_test")
    finally:
        sys.path.pop(0)


def deck(test, setup):
    cfg = yaml.safe_load(test.DECK)
    cfg["dynamics"]["reconstruct"]["vertical"][test.KEY] = True  # R 21: closure on
    cfg["dynamics"]["face-event-counts"] = True  # R 49, 64
    if setup is SMOKE:
        cfg["geometry"]["cells"]["nx1"] = setup["cells"]
        cfg["geometry"]["bounds"]["x1max"] = setup["cells"] * contacts.DZ
    return cfg


def start(test, setup):
    """Primitive starting state. R 21: the test file's column with the wind."""
    n = setup["cells"]
    w = test.column(n, False, 0.0)
    if setup is SMOKE:  # the same formulas with the made-up vapour
        w[6] = setup["upper"]
        w[6, ..., : n // 2] = setup["lower"]
        mu = test.MU
        w[5] = (1 - w[6]) * (0.15 * mu[1] / (0.85 * mu[0] + 0.15 * mu[1]))
        gas = (test.RU / mu * torch.stack((1 - w[5] - w[6], w[5], w[6]), -1)).sum(-1)
        w[0] = w[4] / (gas * test.T0)
    w[1] = setup["wind"]
    return w


def gate(c):
    """consistent-temperature-umin, m/s, as snapy holds it after loading the deck."""
    return c.block.module("hydro.recon1").options.consistent_temperature_umin()


def column(test, setup, path):
    cfg = deck(test, setup)
    c = contacts.Column(cfg, path, False, start(test, setup), argparse.Namespace(ends="hold"))
    assert c.block.module("hydro.recon1").options.consistent_temperature()
    assert gate(c) == 0.01, f"the gate is {gate(c)}, not the default of 0.01 m/s (README, A3)"
    assert all("floor_" + k in c.buf for k in contacts.FLOORS + contacts.TOTALS), "this build has no floor record (R 49)"
    return cfg, c


def metadata(args, setup, used):
    package = contacts.package()
    local = package["snapy"].partition("+")[2]
    if local != "g" + contacts.PROTOTYPE[: len(local) - 1] or len(local) < 8:
        text = f"installed snapy {package['snapy']} is not a clean build of the prototype {contacts.PROTOTYPE}"
        if not args.other_build:
            sys.exit(text + "; --other-build overrides")
        print("WARNING:", text)
    settings = dict(case="SMOKE" if args.smoke else "C1", rule="off", closure="on", g=0.0, seed=None, full=args.full,
                    on_reject="stop", other_build=args.other_build, time=setup["steps"] * setup["dt"], **setup)
    return dict(label="", arm="design A key off, closure on", prototype=contacts.PROTOTYPE, package=package,
                build_options=args.record_build, deck="tests/test_consistent_temperature.py: DECK",
                deck_sha256=contacts.sha256(TEST), deck_used={"deck-used.yaml": contacts.sha256(used)},
                driver_sha256=contacts.sha256(__file__), contacts_run_sha256=contacts.sha256(CONTACTS),
                acoustic_filter="absent", settings=settings, threads=torch.get_num_threads(),
                grid=dict(dx1_m=contacts.DZ, ghost_cells=contacts.NG), rk3_weights=contacts.RK3,
                variables=["rho_or_dry", "x1", "x2", "x3", "energy_or_pressure", "He", "H2O"])


@torch.no_grad()
def march(c, setup):
    """The arrays of the contact driver's march(), fixed steps, stop at the first rejected one."""
    names = ("stage_u", "stage_f1", "stage_f1_solve", "stage_net_flux_stats")
    keep = {k: [] for k in names + ("u", "w", "temperature") + tuple("floor_" + k for k in contacts.FLOORS)}
    first = {"start_u": c.get("hydro_u"), "start_w": c.start["hydro_w"][c.cells].numpy().copy()}
    rows, clock, ended = [], 0.0, "all steps taken"
    for step in range(1, setup["steps"] + 1):
        c.mesh.set_cycle(step)
        stages = {k: [] for k in names}
        for s in range(3):
            c.stage(setup["dt"], s)
            for k, q in zip(names, (c.get("hydro_u"), c.faces(), c.solve_transfers(), c.net_flux_stats())):
                stages[k].append(q)
        redo = int(c.mesh.check_redo(c.state))
        for k, q in stages.items():
            keep[k].append(np.stack(q))
        for k, q in (("u", c.get("hydro_u")), ("w", c.get("hydro_w")), ("temperature", c.temperature())):
            keep[k].append(q)
        for k in contacts.FLOORS:
            keep["floor_" + k].append(c.buf["floor_" + k].numpy().copy())
        clock += 0.0 if redo else setup["dt"]
        rows.append((step, 1, setup["dt"], clock, redo))
        if redo:
            ended = f"rejected at step {step}, attempt 1"
            break
    out = {k: np.stack(v) for k, v in keep.items()}
    out.update({"floor_" + k: c.buf["floor_" + k].numpy().copy() for k in contacts.TOTALS})
    for i, k in enumerate(("step", "attempt", "dt", "time", "redo")):
        out[k] = np.array([r[i] for r in rows], dtype=np.float64 if k in ("dt", "time") else np.int64)
    return {**first, **out}, ended


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--full", action="store_true")
    what.add_argument("--load-only", action="store_true")
    what.add_argument("--smoke", action="store_true")
    p.add_argument("--out", help="new directory for the files")
    p.add_argument("--record-build", default="CMAKE_BUILD_TYPE=Release CUDA=OFF NETCDF=ON BUILD_TESTS=OFF", help="build options, saved as text")
    p.add_argument("--other-build", action="store_true", help="accept another snapy build; the version is recorded")
    args = p.parse_args()
    torch.set_num_threads(1)
    test, setup = test_file(), SMOKE if args.smoke else RULE
    if args.load_only:
        with tempfile.TemporaryDirectory() as tmp:
            _, c = column(test, setup, os.path.join(tmp, "deck.yaml"))
        print(f"C1 loads on snapy {contacts.package()['snapy']}: closure on, gate {gate(c)} m/s, face-event-counts on, design A key absent. No step taken.")
        return
    if not args.out:
        p.error("--out is needed")
    os.makedirs(args.out)  # never into an existing directory
    used = os.path.join(args.out, "deck-used.yaml")
    _, c = column(test, setup, used)
    meta = metadata(args, setup, used)
    meta["consistent_temperature_umin"] = gate(c)
    arrays, ended = march(c, setup)
    np.savez(os.path.join(args.out, "run.npz"), **arrays)
    kind = "SMOKE, made-up set-up: never scored" if args.smoke else "FULL length: no score computed by the driver"
    meta.update(status=kind, ended=ended, steps_asked=setup["steps"], attempts=len(arrays["step"]))
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"{meta['settings']['case']} {meta['arm']}: {ended}; saved. {kind}")


if __name__ == "__main__":
    main()
