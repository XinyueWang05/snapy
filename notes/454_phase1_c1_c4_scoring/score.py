#!/usr/bin/env python
"""Scores C1, C2, C3 or C4 of the #454 study from saved runs. Reads files only; it never steps snapy.

R  = notes/454_net_flux_solve/rule-text-454.md at cshsgy/snapy ae3ac6e2e5a21eef3dceb389e402932ffe7aac5c.
DR = notes/454_net_flux_solve/rule-draft-454-v2.md at jihenghu/snapy 9a08bef3d3da0d1d30e7eb6effd1753f9e9a3c2b.
"R 21" is line 21 of R. C1: R 21. C2: R 23. C3: R 25. C4: R 27. Floors: R 49-66. Runs that end early: DR 22.
Deciding runs: closure on (C3: on and off), face rule D (DR 26). All other runs of the case found in RUNS are reported.

A1 to A6 are the agreed answers and G1, G2, G3a, G3b the agreed readings in README.md. G1 and G2 are added readings, not
rule text.

usage: python -I score.py C1|C2|C3|C4 RUNS [--prototype SHA]
       RUNS: directory with one directory per run, as written by run_c1.py or ../454_phase1_contacts/run.py
       SHA:  the scored commit; only the agreed one is accepted (A4)
exit:  0 the line passes, 1 it does not pass, 2 NO VERDICT: neither of the two, and a caller must not turn it into either.
       The last line names each case that applies, with the directories:
         duplicate scored runs             two or more runs that can be scored for one row that decides
         no scored run                     no run that can be scored for a row that decides
         unreadable run beside a pass      a run that cannot be read or is refused, whatever row its record claims, beside a row that passes
         duplicate closure-off runs        C2 and C4: two or more closure-off runs that can be used beside one deciding run
       C2 and C4: the last line also says if the result may not be posted yet (A5)
"""
import argparse
import glob
import hashlib
import itertools
import json
import math
import os
import re
import sys

import numpy as np
import yaml

N, T0 = 384, 348.0  # R 21, 23; C3 and C4: the agreed decks (contacts README, Q4)
W0, GUARD, RATIO = 1.0e-9, 1.0e-6, 1.01  # R 25
WINDOW, CENTRE = 8000.0, 96000.0  # R 23
F3_LIMIT = 1.0e-13  # R 54, 56, 57
SCORED = "f3ced0af4fbdfe593174af89bb7ae1f2b8123c47"  # A4
GATE = 0.01  # m/s, C1: R 11, A3
# SHA-256 of the file each case's deck is taken from: tests/test_consistent_temperature.py for C1, else decks/c2.yaml to
# c4.yaml of the contact driver; and of C1's driver, run_c1.py
DECKS = {"C1": "e4b72323850f14c701c3be6ae8dec3c866a391253af145d4364f65cb54dc30e0",
         "C2": "ed17116f9b277dc2d321383ca1a26ec05743b4ef8947b12de7b49d4e356b309e",
         "C3": "1b3ab8664fded6421d9a14268dd7281f9590744005d39113f78b2ccf4c54fee9",
         "C4": "4080eb5f7977474e84982670f961ac73686c738d2ac0740d68240693e29cdde1"}
C1_DRIVER = "5f169dac8438b691632fca2d5a64b43fb40503815ef7c4265994c8f2265710e4"
KELVIN = {"C2": 1.0, "C4": 1.0}  # R 23, 27; C1's two limits are in c1()

# The set-ups of the rule. lower: vapour below the contact; steps: number of steps for each step length
CASES = {
    "C1": dict(lower=[0.65], g=[0.0], wind=[-40.0], steps={0.3125: 80}, seed=[None]),  # R 21
    "C2": dict(lower=[0.65], g=[0.0], wind=[-4.0, -40.0], steps={27.5: 80, 110.0: 20}, seed=[None]),  # R 23: 2200 s
    "C3": dict(lower=[0.80, 0.90], g=[-1.0e-6, -10.0], wind=[0.0], steps={110.0: 20}, seed=[1, 2, 3]),  # R 25
    "C4": dict(lower=[0.80], g=[-10.0], wind=[-0.1], steps={27.5: 80, 110.0: 20}, seed=[1]),  # R 27: 2200 s
}
ADDED = {"C3": "max |w| is taken over the whole column; R 25 says 'whole column' only for the peak (G1)",
         "C4": "the limit must hold at both step lengths; R 27 does not say so (G2)"}
FACE_RULE = {"D": "donor", "P": "flux-recon", "B": "recon", "off": None}

FLOORS = ("nan density temperature species species_roundoff w_density w_pressure w_species forcing dry_clamp "
          "face_density face_pressure face_species species_clamp").split()
# F3 (R 53-62), the floor types that can be exempt: columns, table and entries with the largest per-step ratio in one cell
# or face side and with the cells that have no scale, entry of floor_reference for the run total (None: faces, R 56).
# Never exempt (R 60): nan, temperature, forcing, dry_clamp, species_clamp
F3 = {"partial densities": (("density", "species", "species_roundoff", "w_species"), "floor_partial", 1, 2, 0),  # R 60, 61
      "w_density": (("w_density",), "floor_steps", 2, 4, 0),
      "w_pressure": (("w_pressure",), "floor_steps", 2, 4, 2),
      "face_density": (("face_density",), "floor_steps", 2, 4, None),
      "face_pressure": (("face_pressure",), "floor_steps", 2, 4, None),
      "face_species": (("face_species",), "floor_steps", 1, 3, None)}


class Bad(Exception):
    """Files that are missing or damaged, or not those of a run of the rule. Never used for what a run produced (A6)."""


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def need(ok, text):
    if not ok:
        raise Bad(text)


def key_of(s):
    return s["rule"], s["closure"], s["lower"], s["g"], s["wind"], s["dt"], s["seed"]


def unshown(path, s):
    """Why the files do not show if the closure is on, or ''. The drivers leave the deck's key out when it is off, so a deck
    without the key shows that only together with a record that says off."""
    if s.get("closure") not in ("on", "off"):
        return f"meta.json has closure {s.get('closure')!r}"
    try:
        with open(os.path.join(path, "deck-used.yaml")) as f:
            at = yaml.safe_load(f)
    except (OSError, ValueError, yaml.YAMLError):
        return ""  # a damaged file: Run says so
    for k in ("dynamics", "reconstruct", "vertical"):
        at = at.get(k) if isinstance(at, dict) else None
    if not isinstance(at, dict):
        return "deck-used.yaml has no dynamics/reconstruct/vertical"
    if "consistent-temperature" not in at:
        return "" if s["closure"] == "off" else "meta.json says on, deck-used.yaml has no consistent-temperature"
    return "" if isinstance(at["consistent-temperature"], bool) else f"deck-used.yaml has consistent-temperature {at['consistent-temperature']!r}"


def name_of(key):
    rule, closure, lower, g, wind, dt, seed = key
    arm = "main (key off)" if (rule, closure) == ("off", "off") else f"rule {rule}, closure {closure}"
    return f"{arm}, {lower:g}/0.05, g {g:g}, u {wind:g} m/s, dt {dt:g} s" + (f", seed {seed}" if seed else "")


class Run:
    def __init__(self, path, meta, case, prototype):
        self.path, self.key, s = path, key_of(meta["settings"]), meta["settings"]
        rule, closure, lower, g, wind, dt, seed = self.key
        c = CASES[case]
        need(lower in c["lower"] and g in c["g"] and wind in c["wind"] and dt in c["steps"] and seed in c["seed"],
             "not a set-up of the rule")
        need(s["full"] is True and meta["steps_asked"] == c["steps"][dt], "not a full-length run")
        # agreed options of the contact driver, Q1, Q3 and Q5 of its README
        need(s["on_reject"] == "stop", "on_reject is not 'stop' (Q5)")
        need(case != "C2" or s["ends"] == "hold", "ends is not 'hold' (Q1)")
        self.noise = 0.0 if seed is None else s["noise"]
        need(seed is None or (s["noise"] == 5.0e-5 and s["noise_kind"] == "uniform"), "not the noise of R 25 and 27 (Q3)")
        self.test_only = rule != "off" and closure == "off"
        need(meta["label"] == ("TEST ONLY" if self.test_only else ""), "TEST ONLY label is wrong (R 12)")
        # the build: the driver writes a fixed SHA in "prototype", so the package version is what counts
        built = re.fullmatch(r"[^+]+\+g([0-9a-f]{7,40})", meta["package"]["snapy"])
        need(built and prototype.startswith(built[1]), f"snapy {meta['package']['snapy']} is not a clean build of {prototype}")
        self.libs = meta["package"]["libraries_sha256"]
        if case == "C1":
            gate = meta.get("consistent_temperature_umin")
            need(gate == GATE, f"the gate read back from the loaded options is {gate}, not {GATE} m/s (A3)")
            need(meta.get("driver_sha256") == C1_DRIVER, "driver_sha256 is not that of run_c1.py")
        need(meta.get("deck_sha256") == DECKS[case], "deck_sha256 is not that of the case's deck")
        self.contacts_run = str(meta.get("contacts_run_sha256" if case == "C1" else "driver_sha256"))  # printed only
        self.recording = self.deck(meta, case)
        self.arrays(case, c["steps"][dt], meta["ended"])

    def deck(self, meta, case):
        """The deck that was used is the arm it claims. Returns whether face-event-counts is on (R 49)."""
        rule, closure, _, g = self.key[:4]
        path = os.path.join(self.path, "deck-used.yaml")
        need(sha256(path) == meta["deck_used"]["deck-used.yaml"], "deck-used.yaml is not the recorded one")
        with open(path) as f:
            cfg = yaml.safe_load(f)
        dyn, intg = cfg["dynamics"], cfg["integration"]
        need(not dyn.get("acoustic-filter"), "the acoustic filter is on: not scored (R 16)")
        need("vic-cancel-counterflow" not in intg, "vic-cancel-counterflow is set (R 39)")
        need(intg.get("vic-net-flux") == FACE_RULE[rule] and intg["implicit-scheme"] == (0 if case == "C1" else 1), "the deck is another arm")
        vert = dyn["reconstruct"]["vertical"]
        need(bool(vert.get("consistent-temperature")) == (closure == "on"), "the deck has another closure setting")
        need(rule == "off" or closure == "off" or vert.get("consistent-temperature-umin") == 0, "gate is not 0 (R 11)")
        need(cfg["forcing"]["const-gravity"]["grav1"] == g, "the deck has another gravity")
        geo = cfg["geometry"]
        need(geo["cells"]["nx1"] == N and geo["bounds"]["x1min"] == 0 and geo["bounds"]["x1max"] == 192000, "not 384 x 500 m")
        self.z = (np.arange(N) + 0.5) * 500.0  # layer centres
        return dyn.get("face-event-counts") is True

    def arrays(self, case, asked, ended):
        with np.load(os.path.join(self.path, "run.npz")) as f:
            a = {k: f[k] for k in f.files if k in ("step", "attempt", "dt", "time", "redo", "temperature", "u", "w", "start_w") or k.startswith("floor_")}
        for k in ("step", "attempt", "dt", "time", "redo", "temperature", "u", "w", "start_w"):
            need(k in a, f"{k} is missing in run.npz")
        n = len(a["redo"])
        want = dict(step=(n,), attempt=(n,), dt=(n,), time=(n,), redo=(n,), temperature=(n, 1, 1, N), u=(n, 7, 1, 1, N), w=(n, 7, 1, 1, N), start_w=(7, 1, 1, N))
        for k, shape in want.items():
            need(a[k].shape == shape, f"{k} has shape {a[k].shape}, not {shape}")
        need(all(a[k].dtype == np.float64 for k in ("temperature", "u", "w", "time")), "not FP64")
        # accepted steps 1, 2, ... of the set length, then at most one rejected attempt, the last row (Q5: stop)
        ok = a["redo"] == 0
        self.taken, self.rejected = int(ok.sum()), int((~ok).sum())
        need(0 < n <= asked and ok[: n - 1].all() and np.array_equal(a["step"], np.arange(1, n + 1)) and (a["attempt"] == 1).all(), "the steps are not 1, 2, 3, ...")
        dt = self.key[5]
        need((a["dt"] == dt).all() and np.array_equal(a["time"][ok], dt * np.arange(1, self.taken + 1)), "the step length or the time is not the set one")
        self.early = self.taken < asked
        need((ended == "all steps taken") == (not self.early), f"the record says '{ended}', the file has {self.taken} of {asked} steps")
        self.ended, self.last = ended, n
        w, lower, wind = a["start_w"][:, 0, 0], self.key[2], self.key[4]
        need((w[6] == np.where(np.arange(N) < N // 2, lower, 0.05)).all(), "the start is not the contact of the rule")
        need((abs(w[1] - wind) <= self.noise * (1 + 1e-9)).all() and (self.noise == 0 or np.any(w[1] != wind)), "the start has another wind or noise")
        self.time, self.temp, self.speed = a["time"][ok], a["temperature"][ok][:, 0, 0], abs(a["w"][ok][:, 1, 0, 0]).max(-1)  # whole column: G1
        self.floors(a, ok)
        # A6: the state after an accepted step is not finite, and no floor that marks acted in that step (G3a: then "marked")
        bad = np.array([not all(np.isfinite(a[k][i]).all() for k in ("temperature", "u", "w")) for i in np.flatnonzero(ok)], bool)
        if self.marks:
            bad &= ~a["floor_counts"][ok][:, :, [FLOORS.index(k) for k in self.marks]].any((1, 2))
        self.unfinite = f"not finite at step {np.argmax(bad) + 1}" if bad.any() else ""

    # floors, R 49-66 -------------------------------------------------------------------------------------------------
    def floors(self, a, ok):
        """Sets marks {floor: text} (None: not recorded) and the text for the table."""
        if not self.recording or "floor_counts" not in a or "floor_totals" not in a:  # R 49
            self.marks, self.floor_text = None, "floors not recorded"
            return
        counts, total = a["floor_counts"], a["floor_totals"]
        need(counts.shape == (len(ok), 4, 14) and total.shape == (2, 4, 14), "a floor table has the wrong shape")
        need((counts >= 0).all() and np.array_equal(counts[ok].sum(0), total[0]) and np.array_equal(counts[~ok].sum(0), total[1]),
             "the floor counts of the steps and of the run differ")
        show = lambda q: {k: {("input" if s == 0 else f"stage {s}"): int(v) for s, v in enumerate(q[:, i]) if v} for i, k in enumerate(FLOORS) if q[:, i].any()}
        self.marks, exempt, notes = show(total[0]), {}, []
        for kind, (names, *how) in F3.items():
            if any(k in self.marks for k in names):
                good, text = self.exempt(a, ok, [FLOORS.index(k) for k in names], *how)
                notes.append(f"{kind}: {text}: {'exempt' if good else 'NOT exempt'}")
                if good:
                    exempt.update({k: self.marks.pop(k) for k in names if k in self.marks})
        self.floor_text = (f"floors that mark (cells by state): {self.marks or 'none'}; exempt under F3: {exempt or 'none'}"
                           + (f" [{'; '.join(notes)}]" if notes else "") + f"; in the rejected attempt: {show(total[1]) or 'none'}")

    def exempt(self, a, ok, cols, table, at, none, ref):
        """R 53-61 for one floor type: (exempt?, text). A record that is incomplete or contradicts itself stores no size (R 53)."""
        if not all(k in a for k in (table, "floor_steps", "floor_amounts", "floor_reference")):
            return False, "the record does not store its size"  # R 53
        for k, shape in {"floor_partial": (len(ok), 3), "floor_steps": (len(ok), 14, 5), "floor_amounts": (len(ok), 4, 14), "floor_reference": (3,)}.items():
            need(k not in a or a[k].shape == shape, "a floor table has the wrong shape")
        good, worst, counts, own = True, 0.0, a["floor_counts"][ok][:, :, cols], a["floor_steps"][ok][:, cols]
        # The record leaves a zero only where the step's input shows again what the step before ended with (R 60, once only)
        again = np.zeros(counts.shape, bool)
        again[1:, 0] = (counts[1:, 0] > 0) & (counts[:-1, -1] > 0)
        for k in np.flatnonzero(counts.any((1, 2))):
            acted = counts[k].any(0)
            repeat = again[k, 0] & ~counts[k, 1:].any(0)
            # each floor's own largest sum, then for partial densities that of the four together: (row, all of it a repeat?)
            sums = [(own[k, j], repeat[j]) for j in np.flatnonzero(acted)]
            good = good and all((row[3:] >= 0).all() for row, _ in sums)  # -1: not recorded
            if table == "floor_partial":
                sums = [(row[[0, 1, 3]], r) for row, r in sums] + [(a[table][ok][k], repeat[acted].all())]
            for row, r in sums:
                ratio = float(row[at]) if math.isfinite(row[at]) else math.inf
                worst = max(worst, ratio)
                good = good and row[none] == 0 and (0 < ratio <= F3_LIMIT or (ratio == 0 and bool(r)))  # R 54-56
        text = f"largest per step {worst!r}"
        if ref is not None:  # R 57; R 56: faces have no run total
            amounts, whole = a["floor_amounts"][ok][:, :, cols], float(a["floor_reference"][ref])
            sized = (amounts >= 0).all() and ((amounts > 0) | again)[counts > 0].all()  # a floor that acted has an amount
            amount = math.fsum(amounts.ravel()) if np.isfinite(amounts).all() else math.inf
            total = amount / whole if 0 < whole < math.inf else math.inf
            good = good and bool(sized) and total <= F3_LIMIT * int(ok.sum())
            text += f", run total {total!r}" + ("" if sized else ", a floor without an amount")
        return bool(good), text

    def blocked(self):
        """Why this run cannot be a pass whatever its errors are, or ''."""
        out = []
        if self.marks is None:
            out.append("FLOORS NOT RECORDED")  # R 49
        elif self.marks:
            out.append("MARKED")  # R 51, 66; G3a: `nan` is never exempt (R 60)
        if self.unfinite:
            out.append(f"NO PASS, {self.unfinite}")  # A6
        if self.early:
            out.append(f"NO PASS, {self.ended}")  # C2 to C4: DR 22; C1: A2
        return "; ".join(out)

    # measured values -------------------------------------------------------------------------------------------------
    def peak(self, cells=None):
        """max |T - 348 K| over the steps taken; cells: [step, layer] mask or a slice of layers."""
        d = abs(self.temp - T0)
        d = d if cells is None else d[:, cells] if isinstance(cells, slice) else d[cells]
        return float(d.max()) if d.size else math.nan

    def window(self):
        """R 23: layers centred within 8 km of 96 km + u t; a layer at exactly 8 km counts (A1)."""
        return self.peak(abs(self.z - (CENTRE + self.key[4] * self.time[:, None])) <= WINDOW)

    def growth(self):
        """R 25: (max(W20, w0) / max(W10, w0))^(1/10)."""
        return float((max(self.speed[19], W0) / max(self.speed[9], W0)) ** 0.1)


def required(case):
    """The set-ups that the line needs. C2 (-4 m/s only) and C4: the run at each step length; both must pass, C2: R 23, C4: G2."""
    c = CASES[case]
    if case == "C1":
        return [("off", "on", 0.65, 0.0, -40.0, 0.3125, None)]
    if case == "C3":
        return [("D", x, low, g, 0.0, 110.0, seed) for low in c["lower"] for g in c["g"] for seed in c["seed"] for x in ("on", "off")]
    return [("D", "on", c["lower"][0], c["g"][0], c["wind"][0], dt, c["seed"][0]) for dt in c["steps"]]


def claims_of(case, runs):
    """{required set-up: [(directory, run or why it is not used)]}. Runs of other set-ups, and C2 to C4's other arms and step
    lengths, are other rows and no duplicates. C1 has one row: every run in RUNS is for it, unless its files show that the
    closure is off (R 21)."""
    if case == "C1":
        return {required(case)[0]: [q for k in ordered(case, runs, required(case)) for q in runs.get(k, []) if isinstance(q[1], str) or k[1] != "off"]}
    return {k: runs.get(k, []) for k in required(case)}


def usable(claims, key):
    """The candidates of a row: its runs that can be scored. A damaged or refused run is none."""
    return [(name, run) for name, run in claims.get(key, []) if isinstance(run, Run)]


# the four lines: each yields (decides, name, values, outcome). decides: SETTLES, or DECIDES if the row alone cannot make the
# line NOT PASSED because it has more than one candidate or is not the rule's set-up, or False -------------------------------
DECIDES, SETTLES = 1, 2


def tag(name, among):
    """Names the directory where a row has more than one run."""
    return f" [{name}]" if len(among) > 1 else ""


def reported(run):
    return "reported" + (", TEST ONLY" if run.test_only else "") + (f"; {run.blocked()}" if run.blocked() else "")


def c1(runs, get, claims):
    scored = required("C1")[0]
    for key, name, run in [(k, *q) for k in ordered("C1", runs, [scored]) for q in get(k)]:
        label = name_of(key) + (tag(name, claims[scored]) if (name, run) in claims[scored] else tag(name, get(key)))
        if isinstance(run, str):
            yield DECIDES, label, "-", run
            continue
        p = run.peak(slice(N // 2 - 16, N // 2 + 16))  # R 21: the 32 middle layers
        out = run.blocked() or ("PASS" if p < 0.35 else "PARTIAL" if p <= 1.75 else "FAIL")  # A2
        # R 21: scored with the closure on. A run is only reported if its files show that the closure is off
        decides = key[1] != "off" and (SETTLES if key == scored and len(usable(claims, scored)) == 1 else DECIDES)
        if not decides:
            out = reported(run)
        yield decides, label, f"peak |T - 348 K| {p!r} K; gate {GATE} m/s, read back", out  # A3


def limit(case, run):
    """C2 and C4: (values, outcome) of one run."""
    p = run.window() if case == "C2" else run.peak()
    return f"peak |T - 348 K| {p!r} K", run.blocked() or ("PASS" if p < KELVIN[case] else "FAIL")


def c2_c4(case, runs, get, claims):
    decide = required(case)
    for key, name, run in [(k, *q) for k in ordered(case, runs, decide) for q in get(k)]:
        text, out = ("-", run) if isinstance(run, str) else limit(case, run)
        if key not in decide and not isinstance(run, str):
            out = reported(run)
        decides = key in decide and (SETTLES if len(usable(claims, key)) == 1 else DECIDES)
        yield decides, name_of(key) + tag(name, get(key)), text, out


def c3(runs, get, claims):
    decide = required("C3")
    for key, name, run in [(k, *q) for k in ordered("C3", runs, decide) for q in get(k)]:
        if isinstance(run, str):
            if key not in decide:  # not in the comparisons below
                yield False, name_of(key) + tag(name, get(key)), "-", run
        else:  # R 25: max |w| after every step is reported for both arms
            text = f"peak |T - 348 K| {run.peak()!r} K; max |w| after each step [m/s]: {[float(q) for q in run.speed]}"
            yield False, name_of(key) + tag(name, get(key)), text, reported(run)
    for rule in "DPB":
        for key in [(rule, *k[1:]) for k in decide if k[1] == "on"]:
            pair = key, (rule, "off", *key[2:])
            if rule != "D" and not any(k in runs for k in pair):
                continue
            decides = rule == "D" and (SETTLES if all(len(usable(claims, k)) == 1 for k in pair) else DECIDES)
            for (a, on), (b, off) in itertools.product(*map(get, pair)):  # every run of the pair, so that none is hidden
                text, out = compare(on, off)
                yield decides, name_of(key) + tag(a, get(pair[0])) + " against closure off" + tag(b, get(pair[1])), text, out if rule == "D" else f"reported; {out}"


OTHER_BUILD = "BAD INPUT: the two arms come from different builds (DR 18)"


def compare(on, off):
    """R 25, one contact, gravity and seed."""
    if isinstance(on, str) or isinstance(off, str):
        return "-", on if isinstance(on, str) else off
    if on.libs != off.libs:
        return "-", OTHER_BUILD
    text = [f"peak on {on.peak()!r} K, off {off.peak()!r} K"]
    if not on.early and not off.early:
        g_on, g_off, tail = on.growth(), off.growth(), on.speed[14:20]
        ratio, guard = g_on <= RATIO * g_off, bool((tail < GUARD).all() and on.speed[19] <= on.speed[9])
        text.append(f"growth per step on {g_on!r}, off {g_off!r}; growth test: ratio {'yes' if ratio else 'no'}, guard {'yes' if guard else 'no'}")
        good = on.peak() <= RATIO * off.peak() and (ratio or guard)
    out = []
    for arm, run in (("on", on), ("off", off)):  # R 49, 51: either arm
        if not run.marks and run.marks is not None:
            continue
        out.append(f"{'MARKED' if run.marks else 'FLOORS NOT RECORDED'} (closure {arm})")
    if off.unfinite:  # G3b
        out.append(f"not scorable, closure-off arm {off.unfinite}")
    if off.early:  # DR 22, A6
        out.append(f"not scorable, closure-off arm rejected at step {off.last}")
    if on.unfinite:  # A6
        out.append(f"NO PASS, closure-on arm {on.unfinite}")
    if on.early:  # R 25, DR 22
        out.append(f"NO PASS, closure-on arm {on.ended}")
    return "; ".join(text), "; ".join(out) or ("PASS" if good else "FAIL")


def ordered(case, runs, decide):
    return decide + sorted((k for k in runs if k not in decide), key=lambda k: ("DPB".find(str(k[0])) % 4, str(k)))


def verdict(rows):
    """The line from its deciding rows. A row with one candidate that is certainly no pass settles it; otherwise all must pass."""
    if any(d == SETTLES and out.startswith(("FAIL", "PARTIAL", "MARKED", "NO PASS", "not scorable", "FLOORS")) for d, _, _, out in rows):
        return 1, "NOT PASSED"
    if all(d == SETTLES and out == "PASS" for d, _, _, out in rows if d):
        return 0, "PASSED"
    return 2, "NO VERDICT"


def closure_off(runs, beside):
    """A5's closure-off runs, C2 and C4: [set-up: directories, if more than one can be used]."""
    among = {k: runs.get(k, []) for k in beside}
    return [f"{name_of(k)}: {', '.join(name for name, _ in usable(among, k))}" for k in among if len(usable(among, k)) > 1]


def why_none(claims, unread, rows, off_twice):
    """The cases of a line without a verdict, each with its set-ups and directories. unread: {directory that cannot be read or is
    refused: why it is refused, or ''}; off_twice: from closure_off()."""
    twice, none, named = [], [], set()  # named: with the row that has no scored run, so not a second time
    for key, among in claims.items():
        good, bad = usable(claims, key), [(name, run) for name, run in among if isinstance(run, str)]
        if len(good) > 1:
            twice.append(f"{name_of(key)}: {', '.join(name for name, _ in good)}")
        if not any(run.key == key for _, run in good):
            none.append(name_of(key) + (f" (not usable: {', '.join(f'{name}, {run}' for name, run in bad)})" if bad else ""))
            named.update(name for name, _ in bad)
    # C3: both runs are there, but they cannot be compared
    none += [f"{name}: {out}" for d, name, _, out in rows if d and out.startswith(OTHER_BUILD)]
    beside = [name + (f" ({why})" if why else "") for name, why in unread.items() if name not in named]
    if not any(d and out == "PASS" for d, _, _, out in rows):
        beside = []
    return "; ".join(f"{case}: {'; '.join(q)}" for case, q in (("duplicate scored runs", twice), ("no scored run", none), ("unreadable run beside a pass", beside),
                                                         ("duplicate closure-off runs", off_twice)) if q)


def misplaced(meta, case):
    """Is this run of another case one with this case's deck? run_c1.py --smoke is excepted: made-up column, C1's deck file, never scored."""
    s = meta["settings"]
    smoke = s["case"] == "SMOKE" and s.get("full") is False
    return meta.get("deck_sha256") == DECKS[case] and not smoke


def mistyped(s, case):
    """The first of the eight fields that say which run this is with a value of a type that the drivers never write, or ''.
    They write a null only for the seed of C1 and C2, which have no noise."""
    for k in ("case", "rule", "closure", "lower", "g", "wind", "dt", "seed"):
        v = s.get(k, "")
        number = isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < math.inf
        if k in ("case", "rule", "closure"):
            good, want = isinstance(v, str), "a string"
        elif k == "seed":
            none = CASES[case]["seed"] == [None]
            good, want = isinstance(v, int) and number or none and v is None, "an integer" + " or null" * none
        else:
            good, want = number, "a finite number"
        if k in s and not good:  # a field that is not there: see key_of()
            return f"{k} is {json.dumps(v)[:40]}, not {want}"
    return ""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", choices=CASES)
    p.add_argument("runs")
    p.add_argument("--prototype", default=SCORED)
    args = p.parse_args()
    if args.prototype != SCORED:
        p.error(f"the scored commit is {SCORED} (A4)")
    print(f"{args.case} | prototype {args.prototype} | score.py SHA-256 {sha256(os.path.abspath(__file__))}")
    # A5: each deciding run has its closure-off run beside it
    beside = [(k[0], "off", *k[2:]) for k in required(args.case)] if args.case in ("C2", "C4") else []
    runs, files, unread = {}, [], {}  # unread: {directory that could not be read or is refused: why refused, or ''}; none may stand beside a pass
    elsewhere = []  # runs with this case's deck whose record names another case: named, but they change nothing
    untyped = {}  # those of unread that are refused for a field of the wrong type; they have no row
    for path in sorted(q for q in glob.glob(os.path.join(args.runs, "*")) if os.path.isdir(q) or not os.path.exists(q)):
        name = os.path.basename(path)
        try:
            with open(os.path.join(path, "meta.json")) as f:
                meta = json.load(f)
            why = mistyped(meta["settings"], args.case)
            if isinstance(meta["settings"]["case"], str) and meta["settings"]["case"] != args.case:
                meta["settings"]["case"].encode()  # text that cannot be printed is no name: the record is damaged
                print(f"  {name}: case {meta['settings']['case']}, not read")
                if misplaced(meta, args.case):
                    elsewhere.append(f"{name} (case {meta['settings']['case']})")
                continue
            if why:
                print(f"  {name}: BAD INPUT, {why}")
                unread[name] = untyped[name] = f"BAD INPUT: {why}"
                continue
            why = unshown(path, meta["settings"])
            need(not why, f"closure state not shown: {why}")
            key = key_of(meta["settings"])
            hash(key), name_of(key)
        except Bad as err:  # nor can it be told here; so it has no row and is not used for one
            print(f"  {name}: BAD INPUT, {err}")
            unread[name] = ""
            continue
        except Exception as err:  # it cannot be told which run this is
            print(f"  {name}: BAD INPUT, meta.json: {type(err).__name__}: {err}")
            unread[name] = ""
            continue
        try:
            run = Run(path, meta, args.case, args.prototype)
            files += [f"  {sha256(os.path.join(path, q))}  {name}/{q}" for q in ("meta.json", "deck-used.yaml", "run.npz")]
            files.append(f"    {name}: {run.taken} steps taken, {run.rejected} rejected; {run.ended}; {run.floor_text}")
        except Bad as err:
            run = unread[name] = f"BAD INPUT: {err}"  # whatever row its record claims: a refused run's record cannot be trusted
        except Exception as err:  # a file that is missing or cannot be read
            run = f"BAD INPUT: {type(err).__name__}: {err}"
            unread[name] = ""
        runs.setdefault(key, []).append((name, run))  # no choice between two runs, and no rerun in place of a run (R 51)
    every = [r for q in runs.values() for _, r in q if isinstance(r, Run)]
    if len({json.dumps(r.libs, sort_keys=True) for r in every}) > 1:
        print("  the runs come from more than one build of the prototype (libraries_sha256 differ)")
    for q in sorted({r.contacts_run for r in every}):
        print(f"  not checked here, compare by hand with the agreed contact driver run.py: SHA-256 {q}")
    get, claims = lambda key: runs.get(key, [("", "MISSING")]), claims_of(args.case, runs)
    rows = list({"C1": c1, "C3": c3}.get(args.case, lambda *q: c2_c4(args.case, *q))(runs, get, claims))
    print("files read and floors (R 51):", *files, sep="\n")
    print("decides | run | values | outcome")
    for deciding, name, text, out in rows:
        print(f"{'yes' if deciding else 'no'} | {name} | {text} | {out}")
    for case, text in ADDED.items():
        if case == args.case:
            print(f"added reading, not rule text: {text}")
    alone = [name_of(k) + (" (more than one run)" if len(get(k)) > 1 else "") for k in beside if len(get(k)) > 1 or isinstance(get(k)[0][1], str)]
    outs = [out for deciding, _, _, out in rows if deciding]
    code, text = verdict(rows)
    off_twice = closure_off(runs, beside)
    if code == 0 and (unread or off_twice):
        code, text = 2, "NO VERDICT"
    cut = [name for name, why in unread.items() if not why]
    note = f" ({why_none(claims, unread, rows, off_twice)})" if code == 2 else ""
    if code == 1:  # R 21
        note = "".join(f" ({t.split(';')[0]}, in the band 0.35-1.75 K: PARTIAL is not a pass)" for _, _, t, out in rows if out == "PARTIAL")
    refused = [q for q in (f"{name} ({why})" for name, why in untyped.items()) if q not in note]
    print(f"{args.case}: {text}{note}, {outs.count('PASS')} of {len(outs)} deciding rows pass"
          + (f"; NOT TO BE POSTED (A5), closure-off run missing or its files not usable: {'; '.join(alone)}" if alone else "")
          + (f"; could not be read: {', '.join(cut)}" if cut else "")
          + (f"; refused: {', '.join(refused)}" if refused else "")
          + (f"; not read, recorded as another case but with {args.case}'s deck: {', '.join(elsewhere)}" if elsewhere else ""))
    return code


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")  # a record may hold text that cannot be printed
    sys.exit(main())
