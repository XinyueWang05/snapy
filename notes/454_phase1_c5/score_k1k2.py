#!/usr/bin/env python
"""K1 and K2 of R on saved C5 runs (#454 study, phase 1). Reads files only; it never steps snapy.

R  = rule-text-454.md at cshsgy/snapy 272b87be6bb6137ce28731823648c3c8c08a05b5 (K1: line 43, K2: line 45).
DR = rule-draft-454-v2.md at jihenghu/snapy bce276513c5b7e7e091d7e7ae89e55ce84e82fca, section 2.
README = notes/454_phase1_c5/README.md at jihenghu/snapy 04253071dc96c288b1d8708df6e1c89e68d34127.

K1's vertical momentum (m1) is NOT computed: nothing here reads row 1 of any array. Its rows say "not run", on every
C5 deck, until Sihe, Jiheng and Xinyue all confirm it. The scale of counterflow_uniform's m1 is recorded as open.

Agreed scales (thread 1798470106.842029), M c = initial total mass x smallest initial sound speed:
  counterflow_uniform m2, m3: M c. The result on their own scale is printed for information only; it decides nothing.
  jupiter_crm_dry_small m2: passes only if it passes on both, its own scale and M c. It misses if either one misses.

Elsewhere, where the texts leave the scale open, the residual is divided by the scale of every reading.
A row passes or misses only if all readings agree; otherwise it is OPEN. The script chooses none.

usage: python -I score_k1k2.py --trial  RUNS [--only TEXT]            short runs, UNSCORED
       python -I score_k1k2.py --scored RUNS --sha256 LIST            20-step runs; LIST: "sha256  run/file" lines
exit:  0 every scored row passes, 1 a row misses, 2 none misses but a run is missing, refused, stopped early or not
       the right one, 3 none of these but a row is marked or open
"""
import argparse
import collections
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np
import yaml

LIMIT = 1.0e-13  # R 43, R 45: relative residual per step, FP64
STEPS = 20  # R 29
PROTOTYPE = "f3ced0af4fbdfe593174af89bb7ae1f2b8123c47"
BASE = "60bed3261eb080b9b4762d4e997666da01e91250"
LIBS = {PROTOTYPE: "5001131a2f85d79e7dc6f9a4d17cef0535fa25dfad3cc2c869989aea21caef53",
        BASE: "492af190771f2a2b56c8902b6135cdc3e93f5f63b00f16dcf3d65d95cdfbb7ab"}
# C5 README, table of the builds; why they differ from the libraries of the scored runs is untested
README_LIBS = {PROTOTYPE: "a7a30376f674a568df5dd058f20859e8add7046e2885b4703d1ff1231255600e",
               BASE: "944617dffbdeeb21745f0f2720dcbd6bf6ba433ee70cbd43a0b214396e80e80b"}
DRIVER = "154884926d1c5553398d8911a1d6999f741e30d085c175ce0dd9cb571629752a"
KEYON = ("straka_key", "straka_single_key", "counterflow_uniform", "jupiter_crm_dry_small")  # README, "K1 and K2"
CLOSURE_KEYOFF = ("straka", "straka_single", "c1_uniform")  # key off only (R 32): reported rows
CONDENSABLE = {"counterflow_uniform": {"H2O": 6}}  # README, "K1 and K2"
MC_ONLY = {("counterflow_uniform", "m2"), ("counterflow_uniform", "m3")}  # agreed: judged on M c, own scale is information
BOTH = {("jupiter_crm_dry_small", "m2")}  # agreed: must pass on its own scale and on M c
INFO = "information only, "
FLOORS = ("nan density temperature species species_roundoff w_density w_pressure w_species forcing dry_clamp "
          "face_density face_pressure face_species species_clamp").split()
M2, M3, EN = 2, 3, 4  # rows of hydro_u; row 0 is the dry gas, rows 5 and up the other gases
fsum = lambda *q: math.fsum(np.concatenate([np.ravel(x) for x in q]))


class Bad(Exception):
    """A run that cannot be used."""


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def name_of(deck, build, rule, closure):
    return f"{deck}-{build}-{rule}-closure_{closure}-filter_off"


def slope(q, x):
    """centroid_slope_stencil of src/hydro/gravity_work.hpp: three points, one-sided at the two walls."""
    out = np.empty_like(q)
    hm, hp = x[1:-1] - x[:-2], x[2:] - x[1:-1]
    out[..., 1:-1] = -hp / (hm * (hm + hp)) * q[..., :-2] + (hp - hm) / (hm * hp) * q[..., 1:-1] + hm / (hp * (hm + hp)) * q[..., 2:]
    a, b, c, d = x[1] - x[0], x[2] - x[1], x[-2] - x[-3], x[-1] - x[-2]
    out[..., 0] = -(2 * a + b) / (a * (a + b)) * q[..., 0] + (a + b) / (a * b) * q[..., 1] - a / ((a + b) * b) * q[..., 2]
    out[..., -1] = d / (c * (c + d)) * q[..., -3] - (c + d) / (c * d) * q[..., -2] + (c + 2 * d) / ((c + d) * d) * q[..., -1]
    return out


class Run:
    def __init__(self, path, want, scored, shas):
        deck, build, rule, closure = want
        self.deck = deck
        metas = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(path, "meta*.json")))]
        if not metas:
            raise Bad("no run: meta.json is missing")
        # snapy's refusal and an early stop both exit 0: only the record shows them
        for m in metas:
            if m["steps_accepted"] == 0:
                raise Bad(f"NOT A RUN: {m['ended']}")
            got = (m["deck"], m["build"], m["rule"], m["closure"], m["filter"], m["build_sha"])
            if got != (deck, build, rule, closure, "off", PROTOTYPE if build == "prototype" else BASE):
                raise Bad(f"another run: {got}")
            if m["driver_sha256"] != DRIVER or m["package"]["libraries_sha256"]["lib/libsnap_release.so"] != LIBS[m["build_sha"]]:
                raise Bad("another driver or library")
            if (m["label"] == "TEST ONLY") != (rule != "off" and closure == "off"):
                raise Bad("TEST ONLY label is wrong (R 12)")
            if scored and not (m["steps_asked"] == STEPS and m["status"].startswith("DRAFT. FULL length") and m["changed_value"] is False):
                raise Bad("not a 20-step run of the scored set")
            if not scored and m["status"].startswith("DRAFT. FULL length"):
                raise Bad("a full-length run is not read as a trial")
        if len(metas) != metas[0]["ranks"]:
            raise Bad(f"{len(metas)} of {metas[0]['ranks']} run records")
        self.label = metas[0]["label"]
        self.build_sha, self.lib = metas[0]["build_sha"], metas[0]["package"]["libraries_sha256"]["lib/libsnap_release.so"]
        self.early = any(m["ended"] != "all steps taken" or m["steps_accepted"] != m["steps_asked"] for m in metas)
        self.ended = metas[0]["ended"]
        files = sorted(glob.glob(os.path.join(path, "run*.npz")))
        if len(files) != metas[0]["blocks"]:
            raise Bad(f"{len(files)} of {metas[0]['blocks']} run files")
        if shas is not None:
            for f in files + sorted(glob.glob(os.path.join(path, "meta*.json"))):
                if shas.get(os.path.join(os.path.basename(path), os.path.basename(f))) != sha256(f):
                    raise Bad(f"{os.path.basename(f)}: SHA-256 is not the listed one")
        b = [np.load(f) for f in files]
        self.redo, self.dt = b[0]["redo"], b[0]["dt"]
        for q in b[1:]:
            if not (np.array_equal(q["dt"], self.dt) and np.array_equal(q["redo"], self.redo)):
                raise Bad("the blocks differ in steps")
        self.ok = np.flatnonzero(self.redo == 0)
        if len(self.ok) != metas[0]["steps_accepted"]:
            raise Bad("accepted steps of file and record differ")
        # blocks lie side by side in x2 (deck: nb2): join them, keep the two outer ends
        join = lambda key, ax: np.concatenate([q[key] for q in b], ax)
        self.u, self.start_u, self.start_w = join("u", -2), join("start_u", -2), join("start_w", -2)
        self.f1 = join("stage_f1", -2)[..., [0, -1]]  # [K, 3, variables, nx3, nx2, 2]
        f2 = [q["stage_f2_ends"] for q in b] if "stage_f2_ends" in b[0] else None
        self.f2 = None if f2 is None else np.concatenate([f2[0][..., :1, :], f2[-1][..., 1:, :]], -2)
        if self.u.dtype != np.float64:
            raise Bad("not FP64")
        x1, x3 = b[0]["x1f"], b[0]["x3f"]
        x2 = np.concatenate([b[0]["x2f"]] + [q["x2f"][1:] for q in b[1:]])
        if self.u.shape[2] != 1 or len(x3) != 2:
            raise Bad("a deck with cells in x3 is not covered")
        used = sorted(glob.glob(os.path.join(path, "deck-used*.yaml")))
        cfg = yaml.safe_load(open(used[0]))
        if sha256(used[0]) != metas[0]["deck_used_sha256"]:
            raise Bad("the deck used is not the recorded one")
        bc = cfg["boundary-condition"]["external"]
        if bc["x1-inner"] != "reflecting" or bc["x1-outer"] != "reflecting":
            raise Bad("not a closed column (R 43)")
        self.g = abs(float(cfg["forcing"]["const-gravity"]["grav1"]))
        self.dx1, self.z = np.diff(x1), 0.5 * (x1[1:] + x1[:-1])
        w3 = x3[1] - x3[0]
        self.vol = w3 * np.diff(x2)[:, None] * self.dx1  # [nx2, nx1]
        self.a1, self.a2 = w3 * np.diff(x2)[:, None], w3 * self.dx1
        # the weight of each stage's flux in the step: S <- w1 S + w2 q (DR section 2: 1/6, 1/6, 2/3)
        rk = np.zeros(3)
        for s, (_, w1, w2) in enumerate(metas[0]["rk3_weights"]):
            rk *= w1
            rk[s] = w2
        self.rk = rk
        w = self.start_w
        if "gas_inv_mu" in b[0].files:
            y = np.concatenate([1 - w[5:].sum(0, keepdims=True), w[5:]])
            r = np.tensordot(8.31446261815324 * b[0]["gas_inv_mu"], y, 1)
            cv = np.tensordot(b[0]["gas_cv0"], y, 1)
            gamma = 1 + r / cv
        else:
            gamma = float(cfg["dynamics"]["equation-of-state"]["gammad"])
        self.cs = float(np.sqrt(gamma * w[4] / w[0]).min())
        self.mass0 = fsum(self.rho(self.start_u) * self.vol)
        # floors: R 49-61. Any count in an accepted step marks the run; F3's exemption is not evaluated here
        has = "floor_totals" in b[0].files
        tot = sum(q["floor_totals"].sum(1) for q in b) if has else None
        self.floors = {k: int(v) for k, v in zip(FLOORS, tot[0]) if v} if has else None
        self.floors_rejected = {k: int(v) for k, v in zip(FLOORS, tot[1]) if v} if has else None
        stats = sum(q["stage_net_flux_stats"][:, -1] for q in b)
        self.cut_steps = int((stats[self.ok, 2] > 0).sum())

    @staticmethod
    def rho(u):
        return u[0] + u[5:].sum(0)

    def pe(self, rho, corrected=True):
        """V [rho |g| z - g1 (h^2/12) d rho/dz] per cell without V, g1 = -|g| (R 43); linear in rho."""
        out = rho * self.g * self.z
        return out + self.g * self.dx1**2 / 12 * slope(rho, self.z) if corrected else out

    def parts(self, what, u):
        """The density of the quantity, as a list of terms that are added. Also right for a flux."""
        if what == "mass":
            return [self.rho(u)]
        if what in ("m2", "m3"):
            return [u[{"m2": M2, "m3": M3}[what]]]
        if what in ("E+P", "E+rho|g|z"):
            return [u[EN], self.pe(self.rho(u), what == "E+P")]
        return [u[CONDENSABLE[self.deck][what]]]

    def exports(self, what, k):
        """All boundary terms of step k [quantity x dt], positive out: x1 ends, then x2 ends. x3 has one cell
        between equal ends, so nothing leaves there."""
        out = []
        for s, wt in enumerate(self.rk):
            f = self.f1[k, s][:, 0]  # [variables, nx2, 2]
            if np.any(f[0]) or np.any(f[5:]):
                raise Bad("mass crosses an x1 end: not a closed column (R 43)")
            q = f[EN] if what.startswith("E") else sum(self.parts(what, f))
            out.append(self.dt[k] * wt * self.a1 * q * np.array([-1.0, 1.0]))
            if self.f2 is not None:
                f = self.f2[k, s][:, 0]  # [variables, 2, nx1]
                for q in self.parts(what, f):
                    out.append(self.dt[k] * wt * self.a2 * q * np.array([[-1.0], [1.0]]))
        return out

    def rows(self, what):
        """Per accepted step: residual and the scale of each reading."""
        out, before = [], self.start_u
        zero = what in ("m2", "m3") and not np.any(self.parts(what, self.start_u)[0])
        for k in self.ok:
            p0, p1 = ([q[0] * self.vol for q in self.parts(what, u)] for u in (before, self.u[k]))
            ex = self.exports(what, k)
            res = fsum(*p1, *(-q for q in p0), *ex)
            cells = [fsum(abs(sum(q))) for q in (p0, p1)] + [fsum(*(abs(x) for x in q)) for q in (p0, p1)]
            low, high = min(cells) + abs(fsum(*ex)), max(cells) + fsum(*(abs(q) for q in ex))
            mc = self.mass0 * self.cs
            scales = {"own, smallest": low, "own, largest": high}
            if zero:  # R 43 names this case
                scales = {"M c": mc}
            elif (self.deck, what) in MC_ONLY:
                scales = {"M c": mc, **{INFO + k: s for k, s in scales.items()}}
            elif what in ("m2", "m3"):  # small noise at the start: is it an "at-rest case"? Open
                scales["M c"] = mc
            out.append((res, scales))
            before = self.u[k]
        return out


def judge(ratio):
    """True only for a finite value within the limit. A plain bool, so that nothing depends on numpy's."""
    return bool(math.isfinite(float(ratio)) and float(ratio) <= LIMIT)


def score(run, what, reported):
    rows = run.rows(what)
    worst = {}
    for i, (res, scales) in enumerate(rows):
        for reading, s in scales.items():
            r = abs(res) / s if s > 0 else (0.0 if res == 0 else math.inf)
            r = r if math.isfinite(r) else math.inf
            if reading not in worst or r > worst[reading][0]:
                worst[reading] = (r, i + 1)
    ok = {k: judge(r) for k, (r, _) in worst.items() if not k.startswith(INFO)}
    oks = list(ok.values())
    miss = not any(oks)
    if (run.deck, what) in BOTH:  # a miss on either scale is a miss
        miss = not ok["M c"] or not any(v for k, v in ok.items() if k != "M c")
    if reported:
        out = "reported"
    elif miss:
        out = "MARKED+MISS" if run.floors else "MISS"  # R 51, 66: marked, with its error shown
    elif run.floors or run.floors is None:  # None: no floor record (R 49)
        out = "MARKED"
    elif not all(oks):
        out = "OPEN"
    elif run.early:
        out = "NO PASS"  # DR 22 (written for C2, C3 and C4)
    else:
        out = "pass"
    return worst, out


def table():
    """[(deck, build, rule, closure, reported only)]"""
    rows = [(d, "prototype", r, c, False) for d in KEYON for r in "DPB" for c in ("on", "off")]
    # R 43: key off, reported only
    rows += [(d, b, "off", "off", True) for d in KEYON + CLOSURE_KEYOFF for b in ("base", "prototype")]
    rows += [(d, b, "off", "on", True) for d in CLOSURE_KEYOFF for b in ("base", "prototype")]
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trial", metavar="RUNS")
    p.add_argument("--scored", metavar="RUNS")
    p.add_argument("--sha256", metavar="LIST")
    p.add_argument("--only", default="", help="trials: only runs whose name has this text")
    args = p.parse_args()
    if bool(args.trial) == bool(args.scored):
        p.error("give --trial RUNS or --scored RUNS")
    if args.scored and (args.only or not args.sha256):
        p.error("--scored needs --sha256 LIST and takes the whole set")
    root, shas = args.scored or args.trial, None
    if args.sha256:
        shas = {n: h for h, n in (q.split() for q in open(args.sha256) if q.strip())}
    print("SCORED" if args.scored else "UNSCORED TRIAL", f"| script SHA-256 {sha256(os.path.abspath(__file__))} | limit {LIMIT} per step")
    print("P used: sum V [rho |g| z - g1 (h^2/12) d rho/dz], g1 = -|g|, main's three-point slope (R 43)")
    print("Vertical momentum (K1, m1): not read, not scored, 'not run' on every C5 deck until Sihe, Jiheng and Xinyue all confirm it; "
          "counterflow_uniform m1 scale: open")
    for build, sha in (("base", BASE), ("prototype", PROTOTYPE)):
        print(f"libsnap_release.so of the scored C5 runs, {build} {sha}: SHA-256 {LIBS[sha]} | README: {README_LIBS[sha]} | differ, cause untested")
    print("line | deck | face rule | closure | quantity | worst relative residual, by reading of the scale (step) | limit | outcome")
    count, by_rule, bad = collections.Counter(), collections.defaultdict(collections.Counter), 0
    for deck, build, rule, closure, reported in table():
        name = name_of(deck, build, rule, closure)
        if args.only not in name:
            continue
        head = f"{deck} | {rule if rule != 'off' else 'key off, ' + build} | {closure}"
        lines = [("K1", q) for q in ("mass", "m2", "m3", "E+P")] + [("K2", q) for q in CONDENSABLE.get(deck, {}) if not reported]
        try:
            run = Run(os.path.join(root, name), (deck, build, rule, closure), bool(args.scored), shas)
            got = [(line, what, *score(run, what, reported)) for line, what in lines]
            extra = score(run, "E+rho|g|z", True)[0]
        except (Bad, KeyError, ValueError, OSError) as err:
            bad += 1
            for line, what in lines:
                print(f"{line} | {head} | {what} | - | {LIMIT} | NO RUN: {type(err).__name__ if not isinstance(err, Bad) else ''}{err}")
                if not reported:
                    count["NO RUN"] += 1
                    by_rule[rule]["NO RUN"] += 1
            continue
        for line, what, worst, out in got:
            text = "; ".join(f"{k}: {v!r} ({i})" for k, (v, i) in worst.items())
            print(f"{line} | {head} | {what} | {text} | {LIMIT if not reported else 'none'} | {out}")
            count[out] += 1
            if not reported:
                by_rule[rule][out] += 1
        scale = "; scale: open" if deck == "counterflow_uniform" else ""
        print(f"K1 | {head} | m1 | not read, not computed{scale} | - | not run (until Sihe, Jiheng and Xinyue all confirm it)")
        print(f"K1 | {head} | E+rho|g|z | " + "; ".join(f"{k}: {v!r} ({i})" for k, (v, i) in extra.items()) + " | none | reported")
        fl = "not recorded" if run.floors is None else run.floors or "none"
        print(f"  {name}: {run.label or 'no label'}; {len(run.ok)} accepted, {int((run.redo != 0).sum())} rejected; ended: {run.ended}; "
              f"floors in accepted steps: {fl}; in rejected attempts: {run.floors_rejected or 'none'}; steps with a cut transfer: {run.cut_steps}; "
              f"libsnap_release.so SHA-256 {run.lib}, README {README_LIBS[run.build_sha]}")
    print("\nscored rows by face rule:", {k: dict(v) for k, v in by_rule.items()})
    scored = {k: v for k, v in count.items() if k != "reported"}
    n, good = sum(scored.values()), scored.get("pass", 0)
    print(f"scored rows {n}: {dict(scored)}; rows that are not a pass: {n - good}; runs not usable: {bad}; reported rows: {count['reported']}")
    if scored.get("MISS") or scored.get("MARKED+MISS"):
        return 1
    if bad or n == 0 or scored.get("NO PASS"):
        return 2
    return 0 if n == good else 3


if __name__ == "__main__":
    sys.exit(main())
