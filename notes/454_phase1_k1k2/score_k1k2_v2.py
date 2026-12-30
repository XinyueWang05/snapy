#!/usr/bin/env python
"""K1 and K2 on the saved C2, C3, C4 and key-on C5 runs (#454 study, phase 1), K1's vertical momentum (m1) included.
Reads files only; it never steps snapy. Successor of notes/454_phase1_c5/score_k1k2.py at 224fa71e1f04681171ae43a60c25ee580e00acb8.

DR = rule-draft-454-v2.md at jihenghu/snapy (sections 1, 2, 5 and 11). README.md here names its commit and SHA-256.
R  = rule-text-454.md at cshsgy/snapy ae3ac6e2e5a21eef3dceb389e402932ffe7aac5c (K1: line 43, K2: line 45, floors: 47-62).

What is scored (R 43, R 45):   K1                                        K2 (H2O)
  C2, open ends                reported                                  key on, closure on, -4 m/s
  C3                           key on, closure on and off                key on, closure on and off
  C4                           key on, closure on                        key on, closure on
  C5, four key-on decks        key on, closure on and off: m1 only, or   with --c5-rows all: counterflow_uniform
                               every row with --c5-rows all
Only face rule D is scored (DR 26). P, B and all other runs in the folders are reported and decide nothing. m1 with the key off: "not run" (DR 57).

Scales. "M c" = initial total mass x smallest initial sound speed. The own scale of m1 is one number per step, "own"
(agreed text for the end of DR 280): the sum of |m1_i| dz before the step, plus for each wall the absolute value of its
impulse over the whole step, plus the absolute value of the gravity impulse over the whole step. Each impulse is first
summed with its signs over stages and columns, a wall's explicit and implicit parts together; the walls are never netted.
The own scale of mass, E+P and K2 is one number per step too (agreed): the absolute values of the row's own quantity in the
cells before the step, E and P added in each cell first, plus the absolute value of the export through the bottom end, plus
that through the top end. Each export is first summed with its signs over stages and columns; the ends are never netted.
The two sums used for these rows and for m1 before are printed as information only and decide nothing.
Horizontal momentum that is not zero at the start keeps R's own scale read in two ways, "own, smallest" and "own, largest":
R does not say which cell values count (before or after the step) or how exports add up inside a step. Inside the limit on
one only: OPEN, not a pass (the detail agreed for C5).

usage: python -I score_k1k2_v2.py --check-only [--c2 RUNS LIST] [--c3 RUNS LIST] [--c4 RUNS LIST] [--c5 RUNS LIST]
       python -I score_k1k2_v2.py --scored ... [--c5-rows m1|all]
LIST has "sha256  run/file" lines. --check-only stops before any conserved quantity is formed.
exit:  0 every scored row passes, 1 a row misses, 2 none misses but a run is missing, ended early or not finite, 3 none of
       these but a row is open, marked or not determined, 4 stopped: a wrong file, hash, record or gas constant
"""
import argparse
import collections
import glob
import hashlib
import io
import json
import math
import os
import sys

import numpy as np
import yaml

LIMIT = 1.0e-13  # R 43, R 45: relative residual per step, FP64
F3_LIMIT = 1.0e-13  # R 54, 56, 57
RU = 8.31446261815324  # DR 303
KINTERA = "2.7.8"  # DR 305: the source of the gas constants
PROTOTYPE = "f3ced0af4fbdfe593174af89bb7ae1f2b8123c47"
LIB = "lib/libsnap_release.so"
CONTACT = dict(driver="ac7f2806f506c067ff249587871e505abb73f00fc62e8a32e0afd35dabdbca58",
               lib="f9b22068f6b3d65830efa1ba9452cbc3378966e08b2aa372a8d0787027bdb6f0")
C5 = dict(driver="154884926d1c5553398d8911a1d6999f741e30d085c175ce0dd9cb571629752a",
          lib="5001131a2f85d79e7dc6f9a4d17cef0535fa25dfad3cc2c869989aea21caef53")
EXPECTED = {"C2": 28, "C3": 84, "C4": 14, "C5": 24}  # runs in each set
RK3 = ((0.0, 1.0, 1.0), (0.75, 0.25, 0.25), (1 / 3, 2 / 3, 2 / 3))  # w0, w1, w2 (DR 59)
_DRY = {"gas_inv_mu": [34.48275862068965], "gas_cv0": [716.7640188063137], "gas_u0": [0.0]}
GAS = {  # DR 293-300, compared exactly
    "straka_key": _DRY, "straka_single_key": _DRY,
    "jupiter_crm_dry_small": {"gas_inv_mu": [473.39736411400867], "gas_cv0": [9840.111718645509], "gas_u0": [0.0]},
    "counterflow_uniform": {"gas_inv_mu": [496.031746031746, 249.83748071879236, 55.50929780738274],
                            "gas_cv0": [10310.593524495585, 3115.89659107497, 1384.589944738258], "gas_u0": [0.0, 0.0, 0.0]}}
# C2 to C4: the files hold no gas constants. Their decks must list exactly these gases, those of counterflow_uniform
CONTACT_SPECIES = [("H2", {"H": 2}, 2.5), ("He", {"He": 1}, 1.5), ("H2O", {"H": 2, "O": 1}, 3.0)]
M1_SCALE = {"C3": "M c", "C4": "own", "counterflow_uniform": "M c", "straka_key": "M c", "straka_single_key": "M c",
            "jupiter_crm_dry_small": "own", "C2": "own"}  # DR 279, 284-288; C2 is reported only
C5_SCALE = {("counterflow_uniform", "m2"): "M c", ("counterflow_uniform", "m3"): "M c",
            ("jupiter_crm_dry_small", "m2"): "both"}  # agreed for C5 before; "both" is judged by DR 280
VAPOUR = 6  # row of H2O in C2, C3, C4 and counterflow_uniform
INFO = "information only, "
CLOSED_END = "OPEN, gas crosses a closed end: no export of P is defined"
FLOORS = ("nan density temperature species species_roundoff w_density w_pressure w_species forcing dry_clamp "
          "face_density face_pressure face_species species_clamp").split()
# the floor types that F3 can exempt: columns, table, entry of the largest per-step ratio, entry with the cells that have
# no scale, what the run total is divided by (None: faces, R 56). The others are never exempt (R 60)
F3 = {"partial densities": (("density", "species", "species_roundoff", "w_species"), "floor_partial", 1, 2, 0),
      "w_density": (("w_density",), "floor_steps", 2, 4, 0),
      "w_pressure": (("w_pressure",), "floor_steps", 2, 4, 2),
      "face_density": (("face_density",), "floor_steps", 2, 4, None),
      "face_pressure": (("face_pressure",), "floor_steps", 2, 4, None),
      "face_species": (("face_species",), "floor_steps", 1, 3, None)}
fsum = lambda *q: math.fsum(np.concatenate([np.ravel(x) for x in q])) if q else 0.0


class Stop(Exception):
    """The whole script stops: nothing is scored with a wrong file."""


def need(ok, text):
    if not ok:
        raise Stop(text)


def read(path, name, shas):
    """The bytes of run/file, after its SHA-256 was compared with the saved list."""
    need(name in shas, f"{name}: not in the saved SHA-256 list")
    try:
        with open(os.path.join(path, os.path.basename(name)), "rb") as f:
            data = f.read()
    except OSError as err:
        raise Stop(f"{name}: cannot be read ({type(err).__name__})")
    got = hashlib.sha256(data).hexdigest()
    need(got == shas[name], f"{name}: SHA-256 {got} is not the listed {shas[name]}")
    return data


def slope(q, x):
    """centroid_slope_stencil of src/hydro/gravity_work.hpp: three points, one-sided at the two walls."""
    out = np.empty_like(q)
    hm, hp = x[1:-1] - x[:-2], x[2:] - x[1:-1]
    out[..., 1:-1] = -hp / (hm * (hm + hp)) * q[..., :-2] + (hp - hm) / (hm * hp) * q[..., 1:-1] + hm / (hp * (hm + hp)) * q[..., 2:]
    a, b, c, d = x[1] - x[0], x[2] - x[1], x[-2] - x[-3], x[-1] - x[-2]
    out[..., 0] = -(2 * a + b) / (a * (a + b)) * q[..., 0] + (a + b) / (a * b) * q[..., 1] - a / ((a + b) * b) * q[..., 2]
    out[..., -1] = d / (c * (c + d)) * q[..., -3] - (c + d) / (c * d) * q[..., -2] + (c + 2 * d) / ((c + d) * d) * q[..., -1]
    return out


def gases(u):
    return np.concatenate([u[:1], u[5:]])


def implicit_wall(u_in, X, h, side, gas):
    """W_b (side +1) or W_t (side -1) of DR 61-65, per unit area, for every column. u_in, X: [variables, columns] in the end
    cell; X is the stage's increment for the full step, h = w2 dt."""
    R, c, e0 = RU * np.array(gas["gas_inv_mu"]), np.array(gas["gas_cv0"]), np.array(gas["gas_u0"])
    r, dr = gases(u_in), gases(X)
    rho, drho = r.sum(0), dr.sum(0)
    v = u_in[1:4] / rho
    K = 0.5 * (v * v).sum(0)
    T = (u_in[4] - rho * K - e0 @ r) / (c @ r)  # DR 69
    p, k = T * (R @ r), (R @ r) / (c @ r)
    Z = np.sqrt((1 + k) * p * rho)
    dE = X[4] - e0 @ dr  # DR 71
    dv = (X[1] - v[0] * drho) / rho
    dp = k * (dE - (v * X[1:4]).sum(0) + K * drho) + T * (R @ dr - k * (c @ dr))
    return side * h * (dp - side * Z * dv)


class Run:
    def __init__(self, line, path, shas):
        """Checks the record, the hashes and the gas constants. Forms no conserved quantity."""
        self.line, self.path, self.shas, self.name = line, path, shas, os.path.basename(path)
        files = sorted(os.path.basename(f) for f in glob.glob(os.path.join(path, "*")))
        pick = lambda a, b: [f for f in files if f.startswith(a) and f.endswith(b)]
        self.meta = [json.loads(read(path, f"{self.name}/{f}", shas)) for f in pick("meta", ".json")]
        need(self.meta, f"{self.name}: meta.json is missing")
        self.npz, decks = pick("run", ".npz"), pick("deck-used", ".yaml")
        need(decks, f"{self.name}: deck-used.yaml is missing")
        m = self.meta[0]
        try:
            (self.record_c5 if line == "C5" else self.record_contact)(m, decks)
        except (KeyError, TypeError, AttributeError) as err:
            raise Stop(f"{self.name}: meta or deck lacks a field, {type(err).__name__} {err}")
        self.key = self.rule != "off"
        self.label = "TEST ONLY" if self.key and not self.closure else ""
        for q in self.meta:
            need((q["label"] or "") == self.label, f"{self.name}: the TEST ONLY label is wrong (R 12)")
            need(np.array_equal(q["rk3_weights"], RK3), f"{self.name}: other Runge-Kutta weights")
        bc = self.cfg["boundary-condition"]["external"]
        self.closed = bc["x1-inner"] == bc["x1-outer"] == "reflecting"
        need(self.closed or line == "C2", f"{self.name}: not a closed column (R 43)")
        self.x2_walls = bc["x2-inner"] == bc["x2-outer"] == "reflecting"
        self.g = float(self.cfg["forcing"]["const-gravity"]["grav1"]) if "forcing" in self.cfg else 0.0
        need(self.closed or self.g == 0, f"{self.name}: open ends with gravity: no export of P is defined (DR 80)")
        for f in self.npz:
            self.check_file(f"{self.name}/{f}", np.load(io.BytesIO(read(path, f"{self.name}/{f}", shas))))
        self.scored = {"K1": self.key and self.closed and (self.closure or line in ("C3", "C5")),
                       "K2": self.key and (self.closure or line in ("C3", "C5")) and not self.fast}

    def record_contact(self, m, decks):
        s, n = m["settings"], self.name
        need(s["case"] == self.line, f"{n}: recorded as case {s['case']}")
        need(s["full"] is True and m["status"].startswith("DRAFT. FULL length"), f"{n}: not a full-length run")
        need(m["prototype"] == PROTOTYPE and m["driver_sha256"] == CONTACT["driver"]
             and m["package"]["libraries_sha256"][LIB] == CONTACT["lib"], f"{n}: another build, driver or library")
        self.deck, self.rule, self.closure = self.line, s["rule"], s["closure"] == "on"
        need(self.npz == ["run.npz"], f"{n}: not exactly one run.npz")
        raw = read(self.path, f"{n}/{decks[0]}", self.shas)
        need(hashlib.sha256(raw).hexdigest() == m["deck_used"]["deck-used.yaml"], f"{n}: the deck used is not the recorded one")
        self.cfg = yaml.safe_load(raw)
        got = [(q["name"], q["composition"], q["cv_R"]) for q in self.cfg["species"]]
        need(got == CONTACT_SPECIES, f"{n}/{decks[0]}: other species: the gas constants of DR 298-300 do not fit")
        for q in self.cfg["species"]:  # kintera 2.7.8 reads u0_R only here, src/species.cpp:178
            need("u0_R" not in q, f"{n}/{decks[0]}: species {q['name']} sets u0_R: gas_u0 = 0 does not fit")
        self.versions = {k: m["package"].get(k) for k in ("kintera", "pyharp")}  # None: no version was saved
        need(self.versions["kintera"] in (None, KINTERA), f"{n}/meta.json: package.kintera is {self.versions['kintera']!r}, not {KINTERA}")
        ref = self.cfg.get("reference-state")
        tref = ref.get("Tref") if isinstance(ref, dict) else None
        need(type(tref) in (int, float) and float(tref) == 0.0,  # gas_u0 = 0 needs it
             f"{n}/{decks[0]}: reference-state Tref is {'missing' if tref is None else repr(tref)}, not 0: gas_u0 = 0 does not fit")
        self.gas = GAS["counterflow_uniform"]  # inferred from the deck: the run files hold no gas constants
        self.fast, self.asked = abs(s["wind"]) > 4, m["steps_asked"]  # 40 m/s: reported only (R 45)
        self.ended = m["ended"]

    def record_c5(self, m, decks):
        n = self.name
        self.deck, self.rule, self.closure, self.fast = m["deck"], m["rule"], m["closure"] == "on", False
        need(self.deck in GAS, f"{n}: deck {self.deck!r} is not a key-on C5 deck")
        need(n == f"{self.deck}-prototype-{self.rule}-closure_{m['closure']}-filter_off", f"{n}: its record names another run")
        need(len(self.meta) == m["ranks"] and len(self.npz) == m["blocks"] == (2 if self.deck == "straka_key" else 1),
             f"{n}: {len(self.meta)} records and {len(self.npz)} run files")
        for q in self.meta:
            need((q["deck"], q["rule"], q["closure"], q["filter"], q["build"], q["build_sha"]) ==
                 (self.deck, self.rule, m["closure"], "off", "prototype", PROTOTYPE), f"{n}: the records differ, or filter on")
            need(q["driver_sha256"] == C5["driver"] and q["package"]["libraries_sha256"][LIB] == C5["lib"], f"{n}: another driver or library")
            need(q["steps_asked"] == 20 and q["status"].startswith("DRAFT. FULL length") and q["changed_value"] is False,
                 f"{n}: not a 20-step run of the scored set")
        with open(os.path.join(self.path, decks[0]), "rb") as f:
            raw = f.read()
        need(hashlib.sha256(raw).hexdigest() == m["deck_used_sha256"], f"{n}: the deck used is not the recorded one")
        self.cfg, self.gas = yaml.safe_load(raw), GAS[self.deck]
        self.asked = 20
        self.ended = next((q["ended"] for q in self.meta if q["ended"] != "all steps taken"), "all steps taken")

    def check_file(self, name, q):
        want = {"start_u", "start_w", "stage_u", "stage_f1", "u", "dt", "redo", "stage_net_flux_stats", "floor_counts", "floor_steps",
                "floor_partial", "floor_amounts", "floor_reference"} | ({"x1f", "x2f", "x3f", *GAS[self.deck]} if self.line == "C5" else set())
        want |= {"stage_f2_ends"} if self.x2_walls else set()
        want |= {"w", "stage_f1_solve", "time"} if self.line != "C5" else set()  # for the finite test
        need(want <= set(q.files), f"{name}: arrays are missing: {sorted(want - set(q.files))}")
        if self.line == "C5":  # DR 291: equal exactly, not within a tolerance
            for field, value in GAS[self.deck].items():
                got = q[field]
                need(got.dtype == np.float64 and np.array_equal(got, np.array(value)),
                     f"{name}: {field} is {got.tolist()}, the table for {self.deck} has {value}")

    # ------------------------------------------------------------------------------------------------- the numbers

    def load(self):
        b = [np.load(io.BytesIO(read(self.path, f"{self.name}/{f}", self.shas))) for f in self.npz]
        b = [{k: q[k] for k in q.files if not k.startswith(("floor_cell", "ends_", "temp"))} for q in b]
        self.dt, self.redo = b[0]["dt"], b[0]["redo"]
        same_nan = self.line != "C5"  # C2 to C4 have one block: a nan in dt is no difference, the finite test below sees it
        need(all(np.array_equal(q["dt"], self.dt, equal_nan=same_nan) and np.array_equal(q["redo"], self.redo) for q in b), f"{self.name}: the blocks differ in steps")
        need(b[0]["u"].dtype == b[0]["stage_u"].dtype == np.float64, f"{self.name}: not FP64")
        self.ok = np.flatnonzero(self.redo == 0)
        self.early = self.ended != "all steps taken" or len(self.ok) != self.asked
        join = lambda key: np.concatenate([q[key] for q in b], -2)[..., 0, :, :]  # blocks lie side by side in x2; one cell in x3
        need(b[0]["u"].shape[-3] == 1, f"{self.name}: cells in x3 are not covered")
        self.start_u, self.start_w, self.u, self.stage_u = (join(k) for k in ("start_u", "start_w", "u", "stage_u"))
        self.f1 = join("stage_f1")[..., [0, -1]]  # [K, 3, variables, nx2, 2]
        self.crossed = self.closed and bool(np.any(self.f1[self.ok][:, :, [0, *range(5, self.f1.shape[2])]]))
        saved = [self.start_u, self.start_w, self.dt[self.ok], self.u[self.ok], self.stage_u[self.ok], self.f1[self.ok]]
        if self.line != "C5":  # DR 280: any value of an accepted step, also where K1 and K2 do not use it
            # with the key off the recorder has no solve to save and fills stage_f1_solve with NaN (454_phase1_contacts/run.py 164-165)
            saved += [join(k)[self.ok] for k in ("w", "stage_f1", "stage_f1_solve") if self.key or k != "stage_f1_solve"]
            saved += [b[0]["time"][self.ok], b[0]["floor_reference"]]  # one block; the other floor records use inf and NaN as marks
        self.finite = all(bool(np.isfinite(q).all()) for q in saved)
        self.f2 = None
        if "stage_f2_ends" in b[0]:  # the two outer ends: [K, 3, variables, 2, nx1]
            self.f2 = np.concatenate([b[0]["stage_f2_ends"][..., 0, :1, :], b[-1]["stage_f2_ends"][..., 0, 1:, :]], -2)
        if self.line == "C5":
            x1, x3 = b[0]["x1f"], b[0]["x3f"]
            need(all(p["x2f"][-1] == q["x2f"][0] for p, q in zip(b, b[1:])), f"{self.name}: the blocks are not in x2 order")
            x2 = np.concatenate([b[0]["x2f"]] + [q["x2f"][1:] for q in b[1:]])
            w3, w2 = x3[1] - x3[0], np.diff(x2)
        else:  # one column, per unit area
            geo = self.cfg["geometry"]
            x1 = np.linspace(geo["bounds"]["x1min"], geo["bounds"]["x1max"], geo["cells"]["nx1"] + 1)
            need(x1[1] - x1[0] == self.meta[0]["grid"]["dx1_m"] and len(x1) == self.u.shape[-1] + 1, f"{self.name}: another grid")
            w3, w2 = 1.0, np.ones(1)
        self.dx1, self.z = np.diff(x1), 0.5 * (x1[1:] + x1[:-1])
        self.a1, self.a2 = w3 * w2, w3 * self.dx1  # areas of the x1 faces by column, of the x2 faces by level
        self.vol = self.a1[:, None] * self.dx1
        self.rk = np.zeros(3)  # the weight of each stage's Q in the step: 1/6, 1/6, 2/3 (DR 67)
        for s, (_, w1, w2) in enumerate(RK3):
            self.rk *= w1
            self.rk[s] = w2
        y = np.concatenate([1 - self.start_w[5:].sum(0, keepdims=True), self.start_w[5:]])
        gamma = 1 + np.tensordot(RU * np.array(self.gas["gas_inv_mu"]), y, 1) / np.tensordot(self.gas["gas_cv0"], y, 1)
        self.mass0 = self.mc = math.nan
        if not self.no_value():
            self.mass0 = fsum(gases(self.start_u).sum(0) * self.vol)
            self.mc = self.mass0 * float(np.sqrt(gamma * self.start_w[4] / self.start_w[0]).min())
        stats = np.stack([q["stage_net_flux_stats"][:, -1] for q in b])  # after stage 3, every block (DR 74, 281)
        need(not self.key or np.isfinite(stats[:, self.ok]).all(), f"{self.name}: key on, but the cut counters are not recorded")
        self.cut = {int(k) for k in self.ok if self.key and (stats[:, k, 2:4] > 0).any()}
        self.judge_floors(b)

    def judge_floors(self, b):
        """Sets marks and exempt {floor: count}, and floored: the accepted steps with a floor that F3 does not exempt."""
        counts = sum(q["floor_counts"] for q in b)[self.ok]
        lost = sum(q["floor_counts"] for q in b)[self.redo != 0].sum((0, 1))
        self.floors_rejected = {k: int(v) for k, v in zip(FLOORS, lost) if v}  # R 51: information only
        self.marks = {k: int(v) for k, v in zip(FLOORS, counts.sum((0, 1))) if v}
        self.exempt, self.floored = {}, set()
        for names, tab, at, none, ref in F3.values():
            cols = [FLOORS.index(k) for k in names]
            if not any(k in self.marks for k in names):
                continue
            bad = set()
            for q in b:
                for n, k in enumerate(self.ok):
                    c = q["floor_counts"][k][:, cols]
                    if not c.any():
                        continue
                    row = q[tab][k] if tab == "floor_partial" else q[tab][k][cols[0]]
                    # the recorder leaves a zero only where the step's input repeats what the step before ended with (R 60)
                    repeat = row[at] == 0 and n > 0 and not c[1:].any() and q["floor_counts"][self.ok[n - 1]][-1, cols].any()
                    if not (row[none] == 0 and (repeat or 0 < row[at] <= F3_LIMIT)):
                        bad.add(int(k))
            if ref is not None:  # R 57
                whole = self.mass0 if ref == 0 and self.line == "C5" else sum(float(q["floor_reference"][ref]) for q in b)
                amount = self.fsum(*(q["floor_amounts"][self.ok][:, :, cols] for q in b))
                if not (whole > 0 and amount / whole <= F3_LIMIT * len(self.ok)):
                    bad |= {int(k) for n, k in enumerate(self.ok) if counts[n][:, cols].any()}
            if bad:
                self.floored |= bad
            else:
                self.exempt.update({k: self.marks.pop(k) for k in names if k in self.marks})
        hard = [FLOORS.index(k) for k in self.marks if not any(k in q[0] for q in F3.values())]
        self.floored |= {int(k) for n, k in enumerate(self.ok) if counts[n][:, hard].any()}

    def no_value(self):
        """C2 to C4, agreed text for DR 280: nothing is summed for a run that is not finite, and no scored row of it passes."""
        return self.line != "C5" and not self.finite

    def fsum(self, *q):
        """fsum; in C2 to C4 a sum in which +inf and -inf meet is nan, not an error. Such a run is not finite."""
        try:
            return fsum(*q)
        except ValueError:
            if self.line == "C5":
                raise
            return math.nan

    def largest_crossing(self):
        """The largest |flux| of one gas or of all gases together at an end, kg/(m2 s), accepted steps. For information only."""
        f = self.f1[self.ok][:, :, [0, *range(5, self.f1.shape[2])]]
        return float(max(np.abs(f).max(), np.abs(f.sum(2)).max()))

    def pe(self, rho, corrected):
        """rho |g| z - g1 (h^2/12) d rho/dz, g1 = -|g| (R 43, DR 50)."""
        g = abs(self.g)
        return rho * g * self.z + (g * self.dx1**2 / 12 * slope(rho, self.z) if corrected else 0.0)

    def parts(self, what, u):
        if what == "mass":
            return [gases(u).sum(0)]
        if what in ("m2", "m3"):
            return [u[int(what[1])]]
        if what.startswith("E"):
            return [u[4], self.pe(gases(u).sum(0), what == "E+P")]
        return [u[VAPOUR]]

    def plain(self, what):
        """[(step, residual, {reading: scale})] of every row but m1."""
        out, before, fsum = [], self.start_u, self.fsum
        for k in self.ok:
            p0, p1 = ([q * self.vol for q in self.parts(what, u)] for u in (before, self.u[k]))
            ex, ends = [], [[], []]
            for s in range(3):
                f = self.f1[k, s]
                q = f[4] if what.startswith("E") else self.parts(what, f)[0]
                ex.append(self.dt[k] * self.rk[s] * self.a1[:, None] * q * np.array([-1.0, 1.0]))
                for i in (0, 1):  # bottom, top
                    ends[i].append(ex[-1][:, i])
                if self.f2 is not None:
                    ex += [self.dt[k] * self.rk[s] * self.a2 * q * np.array([[-1.0], [1.0]]) for q in self.parts(what, self.f2[k, s])]
            res = fsum(*p1, *(-q for q in p0), *ex)
            cells = [fsum(abs(sum(q))) for q in (p0, p1)] + [fsum(*(abs(x) for x in q)) for q in (p0, p1)]
            own = {"own, smallest": min(cells) + abs(fsum(*ex)), "own, largest": max(cells) + fsum(*(abs(q) for q in ex))}
            if what not in ("m2", "m3"):  # one scale: cells before the step, each end's signed sum over the step, ends not netted
                one = {"own": cells[0] + sum(abs(fsum(*q)) for q in ends)}
                out.append((int(k), res, {**one, **{INFO + "two sums, " + q: own["own, " + q] for q in ("smallest", "largest")}}))
                before = self.u[k]
                continue
            mode = C5_SCALE.get((self.deck, what), "own")
            if what in ("m2", "m3") and (self.line == "C3" or not np.any(self.parts(what, self.start_u)[0])):  # R 43
                mode = "only M c"
            out.append((int(k), res, self.readings(mode, own)))
            before = self.u[k]
        return out

    def readings(self, mode, own):
        if mode == "own":
            return own
        info = {} if mode != "M c" else {INFO + k: v for k, v in own.items()}
        return {"M c": self.mc, **info, **(own if mode == "both" else {})}

    def m1(self):
        """The same for vertical momentum, DR 59-67 and section 11. Summed over all columns and blocks."""
        out, before, fsum = [], self.start_u, self.fsum
        for k in self.ok:
            dt, u_in, gravity, bottom, top, sides = self.dt[k], before, [], [], [], []
            for s, (w0, w1, w2) in enumerate(RK3):
                u_out, h, rk = self.stage_u[k, s], w2 * dt, self.rk[s]
                X = (u_out - w0 * before - w1 * u_in) / w2
                gravity += [rk * self.g * dt * gases(u_in).sum(0) * self.vol, rk * self.g * h * gases(X).sum(0) * self.vol]
                # DR 279: explicit and implicit part of one wall, with their signs in Q, before any absolute value
                bottom.append(rk * self.a1 * (dt * self.f1[k, s, 1, :, 0] + implicit_wall(u_in[..., 0], X[..., 0], h, 1.0, self.gas)))
                top.append(rk * self.a1 * (-dt * self.f1[k, s, 1, :, 1] + implicit_wall(u_in[..., -1], X[..., -1], h, -1.0, self.gas)))
                if self.x2_walls:  # DR 281; a periodic side is no boundary
                    sides.append(rk * dt * self.a2 * self.f2[k, s, 1] * np.array([[1.0], [-1.0]]))
                u_in = u_out
            m0, m1 = before[1] * self.vol, self.u[k][1] * self.vol
            res = fsum(m1, -m0, *(-q for q in gravity + bottom + top + sides))
            cells = [fsum(abs(m0)), fsum(abs(m1))]
            walls = [bottom, top] + ([[q[0] for q in sides], [q[1] for q in sides]] if sides else [])
            impulses = sum(abs(fsum(*w)) for w in walls) + abs(fsum(*gravity))  # signed sums over the whole step, walls not netted
            own = {"own": cells[0] + impulses}  # DR 280, agreed text: |m1| before the step
            info = {INFO + "two sums, smallest": min(cells) + impulses,
                    INFO + "two sums, largest": max(cells) + sum(fsum(*(abs(q) for q in w)) for w in walls) + fsum(*(abs(q) for q in gravity))}
            info.update({INFO + "M c": self.mc} if M1_SCALE[self.deck] == "own" else {})
            out.append((int(k), res, {**self.readings(M1_SCALE[self.deck], own), **info}))
            before = self.u[k]
        return out

    @staticmethod
    def two_sums(rows):
        """The rows as they were judged before the single scale. For information only."""
        return [(k, res, {"own, " + q: s[INFO + "two sums, " + q] for q in ("smallest", "largest")}) for k, res, s in rows]


def decide(ok):
    """pass, OPEN or MISS from {reading: inside the limit}; readings for information are left out before."""
    own = [v for k, v in ok.items() if k != "M c"]
    if "M c" in ok:  # DR 280
        return "MISS" if not ok["M c"] else "pass" if all(own) else "OPEN"
    return "pass" if all(own) else "OPEN" if any(own) else "MISS"


def judge(run, rows, scored, what=""):
    """({reading: (worst ratio, step)}, outcome, number of steps not determined)"""
    if run.no_value():  # main() has formed no value; this holds for any other caller too (DR 22, 280)
        return {}, ("MARKED+" if run.marks else "") + "NO PASS, not finite" if scored else "reported, not finite", 0
    undetermined = (run.cut | run.floored) if what == "m1" else set()
    worst, bad = {}, False
    for k, res, scales in rows:
        if k in undetermined:
            continue
        for reading, s in scales.items():
            r = abs(res) / s if s > 0 else (0.0 if res == 0 else math.inf)
            if not math.isfinite(r):
                r, bad = math.inf, True
            if reading not in worst or r > worst[reading][0]:
                worst[reading] = (r, k + 1)
    n = len(undetermined)
    if not rows:
        return worst, "NO PASS, no accepted step" if scored else "reported, no accepted step", n
    state = decide({k: v <= LIMIT for k, (v, _) in worst.items() if not k.startswith(INFO)}) if worst else "pass"
    if not scored:
        return worst, "reported" + (f", {n} steps not determined" if n else ""), n
    if state == "MISS" and bad and run.line == "C3" and not run.closure:
        state = "NO PASS, not finite"  # DR 22
    elif what == "E+P" and run.crossed and run.line != "C5" and not bad:  # C2 to C4, agreed text for DR 280
        state = "NO PASS, ended early" if run.early else CLOSED_END
    elif state != "MISS":
        if n:
            state = f"NOT DETERMINED, {n} steps"  # DR 73-75
        elif run.early:
            state = "NO PASS, ended early"  # DR 22
        elif what == "E+P" and run.crossed:  # C5
            state = CLOSED_END  # DR 80
    if run.marks:  # R 51, 66
        state = "MARKED" if state == "pass" else "MARKED+" + state
    return worst, state, n


def sha_list(path):
    out = {}
    with open(path) as f:
        for q in f:
            if q.strip():
                h, name = q.split()
                need(len(h) == 64 and out.get(name, h) == h, f"{os.path.basename(path)}: a bad or double line for {name}")
                out[name] = h
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--scored", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    for c in ("c2", "c3", "c4", "c5"):
        p.add_argument("--" + c, nargs=2, metavar=("RUNS", "LIST"))
    p.add_argument("--c5-rows", choices=("m1", "all"), default="m1")
    args = p.parse_args()
    sets = [(c.upper(), *getattr(args, c)) for c in ("c2", "c3", "c4", "c5") if getattr(args, c)]
    if not sets:
        p.error("give at least one of --c2, --c3, --c4, --c5")
    with open(os.path.abspath(__file__), "rb") as f:
        print("CHECK ONLY, nothing is scored" if args.check_only else "SCORED", f"| script SHA-256 {hashlib.sha256(f.read()).hexdigest()} | limit {LIMIT} per step")
    # every file of every set is checked before the first quantity is formed (DR 291)
    runs, missing = [], []
    for line, root, path in sets:
        shas = sha_list(path)
        if line == "C5":
            names = [f"{d}-prototype-{r}-closure_{c}-filter_off" for d in GAS for r in "DPB" for c in ("on", "off")]
        else:
            names = sorted({q.split("/")[0] for q in shas})
            extra = sorted(set(os.listdir(root)) - set(names))
            need(not extra, f"{line}: run folders that are not in the list: {extra}")
        here = [n for n in names if os.path.isdir(os.path.join(root, n))]
        missing += [f"{line} {n}" for n in names if n not in here]
        if len(names) != EXPECTED[line]:
            missing.append(f"{line}: the list names {len(names)} of {EXPECTED[line]} runs")
        runs += [Run(line, os.path.join(root, n), shas) for n in here]
        print(f"{line}: {len(here)} of {EXPECTED[line]} runs; every file has its listed SHA-256"
              + ("; gas_inv_mu, gas_cv0, gas_u0 equal the table exactly" if line == "C5" else ""))
        if line != "C5":
            print(f"{line}: gas constants inferred from the deck's species list and Tref = 0, not read from the run files")
            for k in ("kintera", "pyharp"):
                saved = collections.Counter(q.versions[k] for q in runs if q.line == line)
                print(f"{line}: {k} (package.{k} in meta.json): " + "; ".join(
                    f"{v or 'no version saved'} in {c} of {len(here)} runs" for v, c in sorted(saved.items(), key=lambda q: q[0] is None)))
    for q in missing:
        print("NO RUN:", q)
    if args.check_only:
        print("stopped before any conserved quantity was formed")
        return 2 if missing else 0
    print("P used: sum V [rho |g| z - g1 (h^2/12) d rho/dz], g1 = -|g|, main's three-point slope (R 43)")
    print("line | case | run | quantity | worst relative residual, by reading of the scale (step) | outcome")
    count, by_rule = collections.Counter(), collections.defaultdict(collections.Counter)
    for run in runs:
        run.load()
        every = run.line != "C5" or args.c5_rows == "all"
        rows = [("K1", q) for q in (("mass", "m1", "m2", "m3", "E+P", "E+rho|g|z") if every else ("m1",))]
        rows += [("K2", "H2O")] if every and run.key and len(run.gas["gas_u0"]) == 3 else []
        for line, what in rows:
            head = f"{line} | {run.line} | {run.name} | {what}"
            if what == "m1" and not run.key:
                print(f"{head} | - | not run (key off, DR 57)")
                continue
            counted = run.scored[line] and what != "E+rho|g|z"
            scored = counted and run.rule == "D"  # DR 26: P and B are reported only
            skip = run.no_value()  # tested before any residual, scale or sum is formed
            values = [] if skip else run.m1() if what == "m1" else run.plain(what)
            worst, out, _ = judge(run, values, scored, what)
            print(f"{head} | " + ("; ".join(f"{k}: {v!r} ({i})" for k, (v, i) in worst.items()) or "-") + f" | {out}")
            if not skip and (what in ("mass", "E+P", "H2O") or (what == "m1" and M1_SCALE[run.deck] == "own")):
                print(f"    information only: on the two sums {what} would read {judge(run, run.two_sums(values), True, what)[1]}")
            if scored and out.endswith(CLOSED_END) and run.line != "C5":
                print(f"    information only: largest gas flux at a closed end in an accepted step: {run.largest_crossing()!r} kg/(m2 s)")
            if scored:
                count[out] += 1
            if counted:  # the tally shows all three rules
                by_rule[line, run.line, run.rule][judge(run, values, True, what)[1]] += 1
        print(f"  {run.name}: {len(run.ok)} of {run.asked} steps accepted; ended: {run.ended}; floors that mark: {run.marks or 'none'}; "
              f"exempt under F3: {run.exempt or 'none'}; accepted steps with a cut or short cell: {len(run.cut)}; "
              f"floors in rejected attempts (information only, R 51): {run.floors_rejected or 'none'}")
    if any(q.line == "C5" for q in runs) and args.c5_rows == "m1":
        print("C5: mass, m2, m3, E+P and K2 are not computed here; their record is k1k2-scored-454.txt at 224fa71e1f04681171ae43a60c25ee580e00acb8")
    print("\nrows by line, case and face rule. Only D is scored; P and B are reported beside it (DR 26):")
    for (line, case, rule), c in sorted(by_rule.items()):
        gap = any(q.startswith(case) for q in missing)
        print(f"{line} | {case} | {rule} | {c['pass']} of {sum(c.values())} rows pass | {dict(c)}" + (" | INCOMPLETE" if gap else ""))
    n = sum(count.values())
    print(f"scored rows {n}: {dict(count)}; not a pass: {n - count['pass']}; missing: {len(missing)}")
    if any("MISS" in k for k in count):
        return 1
    if missing or n == 0 or any("NO PASS" in k for k in count):
        return 2
    return 0 if n == count["pass"] else 3


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Stop as err:
        print("STOPPED:", err)
        sys.exit(4)
