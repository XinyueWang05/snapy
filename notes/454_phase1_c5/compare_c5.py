#!/usr/bin/env python
"""DRAFT. Compares two runs saved by run_c5.py as C5 asks: torch.equal on
hydro_u after 20 steps (R 29). It says which line of R the pair belongs to,
refuses a pair that is not one, and names the first difference.

usage: python compare_c5.py DIR_A DIR_B

exit: 0 equal and not marked, 1 different, 2 no valid or complete pair, 3 marked,
4 reported only, different. The first that holds, in the order 2, 3, then 1 or 4, then 0.
"""
import glob
import json
import os
import sys
import traceback

import numpy as np
import torch
import yaml

COUNT = "dynamics.face-event-counts"
CLOSURE = "dynamics.reconstruct.vertical.consistent-temperature"
COLUMNS = ("nan density temperature species species_roundoff w_density w_pressure w_species forcing dry_clamp "
           "face_density face_pressure face_species species_clamp").split()


def flat(node, head=""):
    if not isinstance(node, dict):
        return {head[:-1]: node}
    out = {}
    for k, v in node.items():
        out.update(flat(v, f"{head}{k}."))
    return out


def load(path):
    metas = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(path, "meta*.json")))]
    decks = [flat(yaml.safe_load(open(f))) for f in sorted(glob.glob(os.path.join(path, "deck-used*.yaml")))]
    runs = sorted(glob.glob(os.path.join(path, "run*.npz")))
    def bad(why):
        sys.exit(stop(f"{os.path.basename(os.path.normpath(path))}: {why}"))
    if not metas or not len(metas) == len(decks) == metas[0]["ranks"]:
        bad("files are missing")
    for m, d in zip(metas, decks):
        if m["ended"].startswith("refused"):
            bad(m["ended"])
        if {**m, "rank": 0} != {**metas[0], "rank": 0} or d != decks[0]:
            bad("its processes differ in libraries, settings or steps")
    data = [np.load(f) for f in runs]
    need = {"start_u", "u", "stage_u", "step", "dt", "redo"} | ({"floor_totals"} if metas[0]["build"] == "prototype" else set())
    if len(runs) != metas[0]["blocks"] or any(need - set(q.files) for q in data):
        bad("a block file, an array or the floor record is missing")
    return metas[0], decks[0], data, [os.path.basename(f) for f in runs]


def stop(text):
    print("NO RESULT:", text)
    return 2


def kind(a, b):
    """Which comparison of R this pair is, and which deck keys may differ."""
    arm = lambda m: (m["rule"], m["closure"])
    if a["build"] == "base" and b["build"] == "prototype" and a["rule"] == "off":
        if arm(b) == arm(a):
            line = "R 30, keys off" if a["closure"] == "off" else "R 32, closure on, key off"
            return line, {COUNT}, True
        if arm(b) == ("off", "on"):
            return "R 32, closure on, key off, against the base with it off: reported only", {COUNT, CLOSURE}, False
        if b["rule"] != "off" and arm(a) == ("off", "off"):
            return "R 33, key on against the base: reported only", {COUNT, CLOSURE, CLOSURE + "-umin", "integration.vic-net-flux"}, False
    if a["build"] == b["build"] == "prototype" and a["rule"] == b["rule"] != "off" and (a["closure"], b["closure"]) == ("off", "on"):
        return f"R 31, key on, rule {a['rule']}, closure off against on", {CLOSURE}, True
    return None, set(), False


def floors(runs):
    """Floors and clamps in accepted steps, by name (F2, R 51)."""
    total = sum(a["floor_totals"][0].sum(0) for a in runs)
    return {k: int(v) for k, v in zip(COLUMNS, total) if v}


def first_difference(a, b):
    for i in range(min(len(a["step"]), len(b["step"]))):
        for key in ("dt", "redo"):
            if a[key][i].tobytes() != b[key][i].tobytes():
                return f"attempt {i + 1}: {key} {a[key][i]!r} against {b[key][i]!r}"
        for s in range(3):
            p, q = a["stage_u"][i, s], b["stage_u"][i, s]
            if not torch.equal(torch.from_numpy(p), torch.from_numpy(q)):
                bad = np.argwhere(~(p == q))
                return f"attempt {i + 1}, stage {s + 1}: {len(bad)} of {p.size} values of hydro_u, first at [variable, k, j, i] {bad[0].tolist()}, largest |difference| {np.nanmax(np.abs(p.astype(float) - q)):.3e}"
        if not np.array_equal(a["u"][i], b["u"][i]):
            return f"attempt {i + 1}: hydro_u after the accept or reject decision"
    return "no stage state differs"


def main(one, two):
    (a, deck_a, run_a, files_a), (b, deck_b, run_b, files_b) = load(one), load(two)
    line, allowed, required = kind(a, b)
    if line is None:
        return stop("this pair is not in R 30 to 33; order: base before prototype, closure off before on")
    for m in (a, b):
        if m["ended"].startswith("refused"):
            return stop(f"{m['build']}: {m['ended']}")
    same = [k for k in ("deck", "deck_sha256", "filter", "steps_asked", "ranks", "driver_sha256") if a[k] != b[k]]
    other = {k for k in deck_a.keys() | deck_b.keys() if deck_a.get(k) != deck_b.get(k)} - allowed
    if same or other or files_a != files_b:
        return stop(f"the runs differ in {sorted(same) + sorted(other) or 'their number of blocks'}")
    lib = [k for k in ("kintera", "pyharp", "torch", "numpy") if a["package"][k] != b["package"][k]]
    if lib:
        return stop(f"different versions of {lib}")
    text = f"{a['deck']}, filter {a['filter']}: {line}"
    trial = a["steps_asked"] != 20 or a["changed_value"] or b["changed_value"] or not (a["settings"]["full"] and b["settings"]["full"])
    if trial:
        text = "UNSCORED TRIAL. " + text
    if any(not np.isfinite(r["u"]).all() for r in run_a + run_b):
        return stop(text + ": a state is not finite")
    early = [m["build"] + " " + m["ended"] for m in (a, b) if m["steps_accepted"] != m["steps_asked"]]
    starts = all(torch.equal(torch.from_numpy(p["start_u"]), torch.from_numpy(q["start_u"])) for p, q in zip(run_a, run_b))
    if early:
        return stop(f"{text}: {'; '.join(early)}")
    equal = starts and all(torch.equal(torch.from_numpy(p["u"][-1]), torch.from_numpy(q["u"][-1])) for p, q in zip(run_a, run_b))
    steps = all(p[k].tobytes() == q[k].tobytes() for p, q in zip(run_a, run_b) for k in ("dt", "redo"))
    print(f"{text}\n  {'EQUAL' if equal else 'DIFFERENT'}: hydro_u after {a['steps_accepted']} accepted steps"
          f"{'' if required else ' (no bitwise requirement)'}; steps and rejections {'equal' if steps else 'DIFFERENT'}; start {'equal' if starts else 'DIFFERENT'}")
    if not equal:
        for name, p, q in zip(files_a, run_a, run_b):
            print(f"  first difference, {name}: {first_difference(p, q)}")
        if not required:
            print("  reported only, different")
    marked = {f"{m['build']}, closure {m['closure']}": hit for m, r in ((a, run_a), (b, run_b)) if m["build"] == "prototype" and (hit := floors(r))}
    print(f"  floors: {'MARKED, not a pass (R 49, 51): ' + str(marked) if marked else 'none in accepted steps'}; a base run has no record and is exempt (R 49)")
    return 3 if marked else 0 if equal else 1 if required else 4


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    try:
        code = main(*sys.argv[1:])
    except Exception:
        traceback.print_exc()
        code = stop("the script failed on these files, see the error above")
    sys.exit(code)
