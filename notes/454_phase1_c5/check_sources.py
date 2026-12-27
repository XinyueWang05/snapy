#!/usr/bin/env python
"""DRAFT. Compares the C5 decks and starting states with the files they come from.
Takes no time step. Run with either build installed.

usage: python check_sources.py COUNTERFLOW_TEST
COUNTERFLOW_TEST: tests/test_vic_counterflow.py of b495250d46ffa780a8ea830daa4243a84991971e
(git show b495250d46ffa780a8ea830daa4243a84991971e:tests/test_vic_counterflow.py > FILE)
"""
import copy
import os
import re
import sys
import tempfile

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "tests")]
import run_c5  # noqa: E402
from compare_c5 import flat  # noqa: E402

GONE = "(absent)"
# the only differences from the source that may be there: {deck: {key: value in the deck}}
KEY = {"reference-state.Tref": 0.0, "reference-state.Pref": 1.0e5, "species": None, "dynamics.equation-of-state.type": "ideal-moist",
       "dynamics.equation-of-state.gammad": GONE, "dynamics.equation-of-state.weight": GONE,
       "dynamics.riemann-solver.type": "hllc", "integration.implicit-scheme": 1, "outputs": GONE}
NAMED = {
    "straka_single_key": KEY,
    "straka_key": {**KEY, "scalar.nvar": GONE, "scalar.names": GONE},
    "jupiter_crm_dry_small": {"geometry.cells.nx1": 60, "geometry.cells.nx2": 24, "geometry.cells.nx3": 1, "distribute.nb2": 1, "distribute.nb3": 1, "outputs": []},
    "c1_uniform": {}, "counterflow_uniform": {}, "cubed_sphere": {}, "fp32_chemistry": {}, "scheme9_rest": {"dynamics.acoustic-filter": False},
}


def number(v):
    """The tests write some numbers as text; snapy reads both alike."""
    if isinstance(v, str) and re.fullmatch(r"[-+]?[\d.]+[eE][-+]?\d+", v):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [number(q) for q in v]
    if isinstance(v, dict):
        return {k: number(q) for k, q in v.items()}
    return v


class Caught(Exception):
    pass


def captured(call):
    """The first deck and the first starting state that a test hands to snapy."""
    import snapy

    decks, states, dump = [], [], yaml.safe_dump

    def keep(cfg, *a, **k):
        decks.append(copy.deepcopy(cfg))
        return dump(cfg, *a, **k)

    class Hook:
        def __init__(self, cls):
            self.cls = cls

        def __call__(self, *a):
            obj = self.cls(*a)

            class Proxy:
                def __getattr__(self, k):
                    return getattr(obj, k)

                def initialize(self, w):
                    states.append([{k: q.clone() for k, q in v.items()} for v in (w if isinstance(w, list) else [w])])
                    raise Caught

            return Proxy()

    yaml.safe_dump = keep
    try:
        call(Hook, snapy)
    except Caught:
        pass
    finally:
        yaml.safe_dump = dump
    return decks[0], states[0] if states else None


def sources(counterflow):
    import test_acoustic_filter_rest as a
    import test_acoustic_sphere as s
    import test_consistent_temperature as c
    import test_pert_sphere as ps
    import test_perturbation_kinetics as k

    def sphere(hook, snapy):
        ps.Mesh = hook(snapy.Mesh)
        s.start("cpu", "hllc", "weno5", False, True, 1, hydro_precision="float64", perturbation=False)

    def rest(hook, snapy):
        a.Mesh = hook(snapy.Mesh)
        a.run(12, 20, (20,), "cpu", cfl=0.9)

    def fp32(hook, snapy):
        k.MeshBlock = hook(snapy.MeshBlock)
        k.run("cpu", "float32", False, True)

    def c1(hook, snapy):
        c.snapy = type("S", (), dict(Mesh=hook(snapy.Mesh), MeshOptions=snapy.MeshOptions, balance_column=snapy.balance_column))
        c.run("cpu", None, uniform=True)

    ex = lambda f: (yaml.safe_load(open(os.path.join(ROOT, "examples", f))), None)
    text = open(counterflow).read()
    case = yaml.safe_load(re.search(r'CASE = """(.*?)"""', text, re.S)[1])
    return {"straka_single_key": ex("straka_single.yaml"), "straka_key": ex("straka.yaml"), "jupiter_crm_dry_small": ex("jupiter_crm_dry.yaml"),
            "counterflow_uniform": (case, None), "c1_uniform": captured(c1), "cubed_sphere": captured(sphere),
            "scheme9_rest": captured(rest), "fp32_chemistry": captured(fp32)}


def main(counterflow):
    bad = 0
    for name, (cfg, state) in sources(counterflow).items():
        mine = flat(number(yaml.safe_load(open(run_c5.deck_path(name)))))
        theirs, named = flat(number(cfg)), NAMED[name]
        diff = {k: mine.get(k, GONE) for k in mine.keys() | theirs.keys() if mine.get(k, GONE) != theirs.get(k, GONE)}
        wrong = {k: v for k, v in diff.items() if k not in named or named[k] not in (None, v)}
        missing = [k for k in named if k not in diff]
        print(f"{name}: deck {'OK' if not wrong and not missing else 'WRONG'}, named changes {sorted(diff) or 'none'}", *([wrong, missing] if wrong or missing else []))
        bad += bool(wrong or missing)
        if state is None:
            continue
        own = run_c5.deck_for(name, "base", "off", "off", "off")
        with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
            yaml.safe_dump(own, f)
            f.flush()
            model = run_c5.Model(name, f.name, False)
            first = run_c5.start(name, own, f.name, model.blocks, 0)
        same = len(first) == len(state) and all(p.keys() == q.keys() and all(torch.equal(p[k], q[k]) for k in p) for p, q in zip(first, state))
        print(f"{name}: starting state {'bitwise the same as the test' if same else 'DIFFERENT from the test'}, {len(first)} block(s)")
        bad += not same
    print("ALL OK" if not bad else f"{bad} WRONG")
    return bad


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(1 if main(sys.argv[1]) else 0)
