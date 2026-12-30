"""Tests of score_k1k2_v2.py on made-up numbers only. No file here comes from a run.

usage: python -m pytest -q test_score_k1k2_v2.py
"""
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "score_k1k2_v2.py")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = load(SCRIPT, "score_k1k2_v2")
RK = [(0.0, 1.0, 1.0), (0.75, 0.25, 0.25), (1 / 3, 2 / 3, 2 / 3)]
CP = "counterflow_uniform"


def wall(u, X, h, side, gas):
    """DR 61-71 for one column, written a second time with plain loops."""
    ids = [0] + list(range(5, len(u)))
    R = [8.31446261815324 * q for q in gas["gas_inv_mu"]]
    c, e0 = gas["gas_cv0"], gas["gas_u0"]
    r, d = [float(u[i]) for i in ids], [float(X[i]) for i in ids]
    rho, drho = sum(r), sum(d)
    v = [float(u[i]) / rho for i in (1, 2, 3)]
    K = sum(q * q for q in v) / 2
    heat, Rr = sum(a * b for a, b in zip(c, r)), sum(a * b for a, b in zip(R, r))
    T = (float(u[4]) - rho * K - sum(a * b for a, b in zip(e0, r))) / heat
    k = Rr / heat
    Z = math.sqrt((1 + k) * T * Rr * rho)
    dv = (float(X[1]) - v[0] * drho) / rho
    dE = float(X[4]) - sum(a * b for a, b in zip(e0, d))
    dp = k * (dE - sum(a * float(X[i]) for a, i in zip(v, (1, 2, 3))) + K * drho) + T * sum((a - k * b) * q for a, b, q in zip(R, c, d))
    return h * (dp - Z * dv) if side > 0 else -h * (dp + Z * dv)


def fake(root, line="C4", deck=None, rule="D", closure="on", steps=20, taken=None, g=-10.0, wind=-0.1, m2=0.0, end_dE=None,
         side=0.0, swap=0.0, inject=(), cut=None, floor=None, gas=None, edit=None, seed=0,
         reference={"Tref": 0.0, "Pref": 100000.0}, edit_deck=None, swing=None,
         flow=(), minus=False):
    """Writes a run that conserves everything by construction.
    end_dE: in step 7 the implicit wall part is this times the explicit one, or one factor per stage;
    flow: (row, bottom, top) in step 7, upward flux through the open ends in each stage, times dt as a part of the row's column sum;
    minus: E is negative in the middle cells, -0.9 P;
    swing: "ends" or "starts" in step 7, an up and down motion of neighbouring cells, 60 m/s, with no net momentum; side: x2 wall flux of m1; swap: m1 moved from block 0 to 1 each stage;
    inject: (step, row, amount) added to a middle cell after the step; cut: (block, step, entry); floor: (step, name, ratio)."""
    rng = np.random.default_rng(seed)
    deck = deck or line
    table = S.GAS[deck if line == "C5" else CP]
    nv = 7 if len(table["gas_u0"]) == 3 else 5
    nx2, nb = {"straka_key": (4, 2), "straka_single_key": (4, 1), "jupiter_crm_dry_small": (3, 1), CP: (3, 1)}.get(deck, (1, 1))
    nx2 *= nb
    n1, dz = (384, 500.0) if line != "C5" else (16, 100.0)
    dy, dt = (1.0, 27.5 if steps == 80 else 110.0) if line != "C5" else (250.0, 0.5)
    z = (np.arange(n1) + 0.5) * dz
    ids = [0] + list(range(5, nv))
    R, c = 8.31446261815324 * np.array(table["gas_inv_mu"]), np.array(table["gas_cv0"])
    w, u = np.zeros((nv, nx2, n1)), np.zeros((nv, nx2, n1))
    w[0] = 0.1 + 0.02 * rng.random((nx2, n1))
    w[5:] = 0.05 * rng.random((nv - 5, nx2, n1))
    y = np.concatenate([1 - w[5:].sum(0, keepdims=True), w[5:]])
    w[1] = 0.0 if line == "C3" else wind
    w[2] = m2
    beat = 60.0 * 0.12 * (-1.0) ** np.arange(n1)  # momentum per volume
    if swing == "ends":
        w[1] += beat / w[0]
    T = 300.0
    w[4] = w[0] * np.tensordot(R, y, 1) * T
    u[ids] = w[0] * y
    u[1], u[2] = w[0] * w[1], w[0] * w[2]
    u[4] = w[0] * np.tensordot(c, y, 1) * T + 0.5 * w[0] * (w[1] ** 2 + w[2] ** 2)
    pot = lambda rho: abs(g) * (rho * z + dz**2 / 12 * S.slope(rho, z))
    if minus:
        u[4, :, n1 // 4 : 3 * n1 // 4] = -0.9 * pot(u[ids].sum(0))[:, n1 // 4 : 3 * n1 // 4]
    done = steps if taken is None else taken
    K = done + (done < steps)
    stage_u, f1, f2 = np.zeros((K, 3, nv, nx2, n1)), np.zeros((K, 3, nv, nx2, n1 + 1)), np.zeros((K, 3, nv, nx2 + 1, n1))
    ends, start, mid = [], u.copy(), n1 // 2
    for k in range(K):
        u0, uin = u.copy(), u.copy()
        for s, (w0, w1, w2) in enumerate(RK):
            h = w2 * dt
            X = np.zeros_like(u)
            for i in ids:
                X[i] = 1e-4 * u0[i] * (rng.random((nx2, n1)) - 0.5)
                X[i, :, mid] -= X[i].sum(-1)
            X[1] = 1e-3 * (rng.random((nx2, n1)) - 0.5)
            X[4] = 1e-3 * u0[4] * (rng.random((nx2, n1)) - 0.5)
            if swing and k == 6:  # the three stages take the state to 0, 0 and 0, or to 1, 1 and 1, times beat
                X[1] += beat * ({"ends": (-1, -3, -0.5), "starts": (1, 3, 0.5)}[swing][s])
            if m2:
                X[2] = 1e-3 * (rng.random((nx2, n1)) - 0.5)
                X[2, :, mid] -= X[2].sum(-1)
            p = uin[4] * 0.4
            if end_dE is not None and k == 6:  # step 7: h dp = end_dE x dt p at both walls
                part = end_dE[s] if isinstance(end_dE, tuple) else end_dE
                X[4, :, 0], X[4, :, -1] = part * uin[4, :, 0] / w2, part * uin[4, :, -1] / w2
            X[4, :, mid] -= (X[4] + pot(X[ids].sum(0))).sum(-1)
            F = np.zeros((nv, nx2, n1 + 1))
            F[1, :, 0], F[1, :, -1] = p[:, 0], p[:, -1]
            for i, low, high in flow if k == 6 else ():
                F[i, :, 0], F[i, :, -1] = (q[s] * np.abs(start[i]).sum(-1) * dz / dt for q in (low, high))
                X[i, :, 1:-1] += (dt / dz / (n1 - 2) * (F[i, :, 0] - F[i, :, -1]))[:, None]
            G = np.zeros((nv, nx2 + 1, n1))
            G[1, 0], G[1, -1] = side, -2 * side
            if swap:
                G[1, nx2 // 2] = swap
            for j in range(nx2):
                Q = dt * (F[1, j, 0] - F[1, j, -1]) + g * dz * (dt * uin[ids][:, j].sum() + h * X[ids][:, j].sum())
                Q += wall(uin[:, j, 0], X[:, j, 0], h, 1, table) + wall(uin[:, j, -1], X[:, j, -1], h, -1, table)
                Q += dt * dz / dy * (G[1, j] - G[1, j + 1]).sum()
                X[1, j, mid] += Q / dz - X[1, j].sum()
            out = w0 * u0 + w1 * uin + w2 * X
            stage_u[k, s], f1[k, s], f2[k, s] = out, F, G
            uin = out
        for step, row, amount in inject:
            if step == k + 1:
                stage_u[k, 2, row, -1, mid] += amount
        ends.append(stage_u[k, 2].copy())
        if k < done:
            u = ends[-1].copy()
    step = np.arange(1, K + 1)
    redo = (step > done).astype(np.int64)
    a = dict(step=step, attempt=np.ones(K, np.int64), dt=np.full(K, dt), time=dt * step, redo=redo)
    name = (f"{deck}-prototype-{rule}-closure_{closure}-filter_off" if line == "C5"
            else f"{line}-{rule}-{closure}-0.8-g{g:g}-u{wind:g}-dt{dt:g}-s{seed}")
    path = os.path.join(root, line, name)
    os.makedirs(path)
    blocks = []
    for b in range(nb):
        cols = slice(b * nx2 // nb, (b + 1) * nx2 // nb)
        faces = [cols.start, cols.stop]
        q = dict(a, start_u=start[:, None, cols], start_w=w[:, None, cols], u=np.stack(ends)[:, :, None, cols],
                 stage_u=stage_u[:, :, :, None, cols], stage_f1=f1[:, :, :, None, cols], stage_f2_ends=f2[:, :, :, None][..., faces, :])
        stats = np.full((K, 3, 4), np.nan if rule == "off" else 0.0)
        if cut and cut[0] == b:
            stats[cut[1] - 1, 2, cut[2]] = 1
        counts, table14 = np.zeros((K, 4, 14), np.int64), np.zeros((K, 14, 5))
        amounts = np.zeros((K, 4, 14))
        if floor:
            i = S.FLOORS.index(floor[1])
            counts[floor[0] - 1, 3, i], table14[floor[0] - 1, i, 2], amounts[floor[0] - 1, 3, i] = 1, floor[2], floor[2]
        q.update(stage_net_flux_stats=stats, floor_counts=counts, floor_steps=table14, floor_amounts=amounts,
                 floor_partial=np.zeros((K, 3)), floor_reference=np.ones(3))
        if line == "C5":
            q.update({k: np.array(v) for k, v in (gas or {} if b == nb - 1 else {}).items()})
            q = {**{k: np.array(v) for k, v in table.items()}, **q}
            q.update(x1f=np.arange(n1 + 1) * dz, x2f=np.arange(cols.start, cols.stop + 1) * dy, x3f=np.array([0.0, 1.0]))
        else:
            q.pop("stage_f2_ends")
            solve = np.full((K, 3, 2, 1, nx2, n1 + 1), np.nan if rule == "off" else 0.0)  # as the recorder leaves it with the key off
            q.update(w=np.repeat(w[None, :, None], K, 0), stage_f1_solve=solve)
        np.savez(os.path.join(path, "run.npz" if nb == 1 else f"run-block{b}.npz"), **q)
        blocks.append(q)
    walls2 = "reflecting" if deck.startswith("straka") else "periodic"
    end1 = "custom" if line == "C2" else "reflecting"
    cfg = {"boundary-condition": {"external": {"x1-inner": end1, "x1-outer": end1, "x2-inner": walls2, "x2-outer": walls2}},
           "forcing": {"const-gravity": {"grav1": g}}, "species": [dict(name=a, composition=b, cv_R=c) for a, b, c in S.CONTACT_SPECIES],
           "geometry": {"bounds": {"x1min": 0.0, "x1max": n1 * dz}, "cells": {"nx1": n1}}}
    if reference is not None:
        cfg["reference-state"] = reference
    if edit_deck:
        edit_deck(cfg)
    raw = yaml.safe_dump(cfg).encode()
    deck_sha = hashlib.sha256(raw).hexdigest()
    ended = "all steps taken" if done == steps else f"rejected at step {done + 1}, attempt 1"
    ids_ = S.C5 if line == "C5" else S.CONTACT
    meta = dict(status=f"DRAFT. FULL length, {done} steps", label="TEST ONLY" if rule != "off" and closure == "off" else "", rk3_weights=RK, ended=ended,
                steps_asked=steps, driver_sha256=ids_["driver"], package={"libraries_sha256": {S.LIB: ids_["lib"]}})
    if line == "C5":
        meta.update(deck=deck, rule=rule, closure=closure, filter="off", build="prototype", build_sha=S.PROTOTYPE, ranks=nb, blocks=nb,
                    changed_value=False, steps_accepted=done, deck_used_sha256=deck_sha)
    else:
        meta.update(prototype=S.PROTOTYPE, deck_used={"deck-used.yaml": deck_sha}, grid={"dx1_m": dz},
                    settings=dict(case=line, rule=rule, closure=closure, wind=wind, full=True))
    if edit:
        edit(meta)
    for b in range(nb):
        tail = "" if nb == 1 else f"-{b}"
        with open(os.path.join(path, f"meta{tail}.json"), "w") as f:
            json.dump(meta, f)
        with open(os.path.join(path, f"deck-used{tail}.yaml"), "wb") as f:
            f.write(raw)
    return path


def listing(root, line):
    """The saved SHA-256 list of a set."""
    top, out = os.path.join(root, line), os.path.join(root, line + ".txt")
    with open(out, "w") as f:
        for run in sorted(os.listdir(top)):
            for name in sorted(os.listdir(os.path.join(top, run))):
                with open(os.path.join(top, run, name), "rb") as q:
                    f.write(f"{hashlib.sha256(q.read()).hexdigest()}  {run}/{name}\n")
    return [f"--{line.lower()}", top, out]


def call(*args):
    q = subprocess.run([sys.executable, "-I", SCRIPT, *map(str, args)], capture_output=True, text=True, timeout=120)
    assert not q.stderr, q.stderr
    return q.returncode, q.stdout


def score(path, mod=S):
    """{quantity: outcome} of one run, by the functions that main() uses; and the run."""
    root, line = os.path.dirname(os.path.dirname(path)), os.path.basename(os.path.dirname(path))
    run = mod.Run(line, path, mod.sha_list(listing(root, line)[2]))
    run.load()
    out = {q: mod.judge(run, run.plain(q), run.scored["K1"], q)[1] for q in ("mass", "m2", "m3", "E+P")}
    out["m1"] = mod.judge(run, run.m1(), run.scored["K1"], "m1")[1]
    if len(run.gas["gas_u0"]) == 3:
        out["H2O"] = mod.judge(run, run.plain("H2O"), run.scored["K2"])[1]
    return out, run


def only(out, **changed):
    assert out == {**{k: "pass" for k in out}, **changed}


CASES = [("C3", None, dict(wind=0.0)), ("C4", None, {}), ("C5", "straka_key", dict(side=30.0, wind=0.5, g=-9.8)),
         ("C5", "straka_single_key", dict(side=30.0, wind=0.5, g=-9.8)), ("C5", "jupiter_crm_dry_small", dict(g=-22.0, m2=0.02)),
         ("C5", CP, dict(g=0.0, wind=1.0, m2=3.0))]
IDS = [q[1] or q[0] for q in CASES]


@pytest.mark.parametrize("line,deck,kw", CASES, ids=IDS)
def test_exact_conservation_passes(tmp_path, line, deck, kw):
    only(score(fake(tmp_path, line, deck, **kw))[0])


# size of an error as a multiple of the limit on the scale of its row
@pytest.mark.parametrize("line,deck,kw", CASES, ids=IDS)
@pytest.mark.parametrize("row,what", [(0, "mass"), (1, "m1"), (4, "E+P")])
def test_injected_error_misses_on_its_row(tmp_path, line, deck, kw, row, what):
    good, run = score(fake(tmp_path / "a", line, deck, **kw))
    only(good)
    rows = run.m1() if what == "m1" else run.plain(what)
    top = max(v for k, v in rows[6][2].items() if not k.startswith(S.INFO))
    amount = 30 * S.LIMIT * top / run.vol[0, 0]
    inject = [(7, row, amount)]
    if what == "mass":  # new mass also has potential energy and feels gravity in its stage: give both back, so only mass is wrong
        inject += [(7, 1, amount * run.g * run.dt[6] * 2 / 3), (7, 4, -amount * abs(run.g) * run.z[len(run.z) // 2])]
    out, bad = score(fake(tmp_path / "b", line, deck, inject=inject, **kw))
    only(out, **{what: "MISS"})
    worst = S.judge(bad, bad.m1() if what == "m1" else bad.plain(what), True, what)[0]
    assert {v[1] for v in worst.values()} == {7}


def test_mass_from_nothing_also_shows_in_momentum_and_energy(tmp_path):
    only(score(fake(tmp_path, "C4", inject=[(7, 0, 1e-8)]))[0], mass="MISS", m1="MISS", **{"E+P": "MISS"})


def test_injected_vapour_misses_in_k2(tmp_path):
    out, _ = score(fake(tmp_path, "C4", inject=[(3, 6, 1e-9)]))
    assert out["H2O"] == "MISS"


def test_injected_horizontal_momentum_misses(tmp_path):
    only(score(fake(tmp_path, "C4", inject=[(3, 2, 1e-7)]))[0], m2="MISS")


def test_formula_equals_the_agreed_wall_script():
    """implicit_wall against notes/454_phase1_contacts/wall.py (agreed, for e0 = 0) and against the loops here."""
    W = load(os.path.join(HERE, "..", "454_phase1_contacts", "wall.py"), "wall")
    rng = np.random.default_rng(3)
    u = np.array([0.1, 0.2, -0.1, 0.3, 3e5, 0.02, 0.01])[:, None] * (1 + 0.1 * rng.random((7, 384)))
    X = 1e-2 * u * (rng.random((7, 384)) - 0.5)
    gas = S.GAS[CP]
    mine = [float(S.implicit_wall(u[:, [i]], X[:, [i]], 27.5, side, gas)[0]) for i, side in ((0, 1.0), (-1, -1.0))]
    assert mine == pytest.approx(list(W.wall_term(u, X, 27.5)), rel=1e-10)
    odd = {**gas, "gas_u0": [1e4, -2e4, 5e5]}
    for i, side in ((0, 1.0), (-1, -1.0)):
        assert float(S.implicit_wall(u[:, [i]], X[:, [i]], 27.5, side, odd)[0]) == pytest.approx(wall(u[:, i], X[:, i], 27.5, side, odd), rel=1e-10)


def test_wrong_wall_sign_fails(tmp_path, monkeypatch):
    path = fake(tmp_path, "C4")
    only(score(path)[0])
    right = S.implicit_wall
    monkeypatch.setattr(S, "implicit_wall", lambda u, X, h, side, gas: -right(u, X, h, side, gas))
    only(score(path)[0], m1="MISS")
    monkeypatch.setattr(S, "implicit_wall", lambda u, X, h, side, gas: side * right(u, X, h, side, gas))
    only(score(path)[0], m1="MISS")


def scale_by(run, k, how="rule", when="before"):
    """The single scale of step k (all columns, x1 walls only), or a wrong one with its parts added in another way."""
    before, parts, grav = run.start_u if k == 0 else run.u[k - 1], [], []
    u_in = before
    for s, (w0, w1, w2) in enumerate(RK):
        X = (run.stage_u[k, s] - w0 * before - w1 * u_in) / w2
        dt, a = run.dt[k], (1 / 6, 1 / 6, 2 / 3)[s] * run.a1
        parts.append([[[a[j] * sg * dt * run.f1[k, s, 1, j, i], a[j] * wall(u_in[:, j, i], X[:, j, i], w2 * dt, sg, run.gas)]
                       for i, sg in ((0, 1), (-1, -1))] for j in range(len(a))])
        grav.append((1 / 6, 1 / 6, 2 / 3)[s] * run.g * ((dt * S.gases(u_in) + w2 * dt * S.gases(X)).sum(0) * run.vol).sum())
        u_in = run.stage_u[k, s]
    parts = np.array(parts).sum(1)  # [stage, wall, explicit or implicit], summed over the columns
    walls = {"rule": np.abs(parts.sum((0, 2))).sum(), "apart": np.abs(parts.sum(0)).sum(), "net": abs(parts.sum()),
             "stages": np.abs(parts.sum(2)).sum()}[how]
    return (np.abs((before if when == "before" else run.u[k])[1]) * run.vol).sum() + abs(sum(grav)) + walls


def old_outcome(run):
    """What the two sums give. They are printed for information only."""
    return S.judge(run, run.two_sums(run.m1()), True, "m1")[1]


def between(tmp_path, low, high, run, line="C4", deck=None, **kw):
    """The run again, with an error in step 7 that is over the limit on scale low and inside it on scale high."""
    assert high > 1.02 * low
    return score(fake(tmp_path / "b", line, deck, inject=[(7, 1, S.LIMIT * math.sqrt(low * high) / run.vol[0, 0])], **kw))


@pytest.mark.parametrize("line,deck,kw", [("C4", None, {}), ("C4", None, dict(end_dE=(-0.6, -1.5, -0.5))), ("C5", "jupiter_crm_dry_small", dict(g=-22.0, swing="ends")),
                                          ("C5", "jupiter_crm_dry_small", dict(g=-22.0, swing="starts"))])
def test_the_single_scale_is_the_agreed_sum(tmp_path, line, deck, kw):
    _, run = score(fake(tmp_path, line, deck, **kw))
    for k, _, scales in run.m1():
        assert scales["own"] == pytest.approx(scale_by(run, k), rel=1e-12)
        low, high = (scales[S.INFO + "two sums, " + q] for q in ("smallest", "largest"))
        assert low <= scales["own"] * (1 + 1e-15) and scales["own"] <= high * (1 + 1e-15)


def test_wall_parts_are_combined_before_the_absolute_value(tmp_path):
    """The implicit part takes back most of the explicit one, so |explicit| + |implicit| is a far wider scale."""
    kw = dict(g=-1e-6, end_dE=-0.75)
    good, run = score(fake(tmp_path / "a", "C4", **kw))
    only(good)
    right, wide = scale_by(run, 6), scale_by(run, 6, "apart")
    assert wide > 3 * right
    only(between(tmp_path, right, wide, run, **kw)[0], m1="MISS")  # the wide scale would let it pass


def test_bottom_and_top_are_added_not_netted(tmp_path):
    kw = dict(g=-1e-6)
    good, run = score(fake(tmp_path / "a", "C4", **kw))
    only(good)
    right, net = scale_by(run, 6), scale_by(run, 6, "net")
    assert right > 5 * net
    only(between(tmp_path, net, right, run, **kw)[0])  # the net would call it a miss


def test_stages_are_summed_with_their_signs(tmp_path):
    """The wall impulse changes sign in stage 2: the sum of absolute values is wider. OPEN on the two sums is a miss."""
    kw = dict(g=-1e-6, end_dE=(-0.6, -1.5, -0.5))
    good, run = score(fake(tmp_path / "a", "C4", **kw))
    only(good)
    right, wide = scale_by(run, 6), scale_by(run, 6, "stages")
    assert wide > 1.2 * right
    out, bad = between(tmp_path, right, wide, run, **kw)
    only(out, m1="MISS")
    assert old_outcome(bad) == "OPEN"


@pytest.mark.parametrize("swing,want", [("ends", "pass"), ("starts", "MISS")])
def test_m1_before_the_step_counts(tmp_path, swing, want):
    """|m1| falls or rises in step 7. Both runs are OPEN on the two sums; the state before the step decides them."""
    kw = dict(line="C5", deck="jupiter_crm_dry_small", g=-22.0, swing=swing)
    good, run = score(fake(tmp_path / "a", **kw))
    only(good)
    right, after = scale_by(run, 6), scale_by(run, 6, when="after")
    assert (after < right) == (swing == "ends")
    out, bad = between(tmp_path, min(right, after), max(right, after), run, **kw)
    only(out, m1=want)
    assert old_outcome(bad) == "OPEN"


def test_two_sums_are_printed_and_decide_nothing(tmp_path):
    kw = dict(line="C5", deck="jupiter_crm_dry_small", g=-22.0, swing="ends")
    _, run = score(fake(tmp_path / "a", **kw))
    between(tmp_path, scale_by(run, 6, when="after"), scale_by(run, 6), run, **kw)
    code, text = call("--scored", *listing(tmp_path / "b", "C5"))
    row = next(q for q in text.splitlines() if q.startswith("K1 | C5 | jupiter"))
    assert row.endswith("| pass") and "| own: " in row and "information only, two sums, smallest: " in row and "information only, two sums, largest: " in row
    assert "    information only: on the two sums m1 would read OPEN\n" in text
    assert "scored rows 1: {'pass': 1}; not a pass: 0" in text and "| D | 1 of 1 rows pass | {'pass': 1}" in text and code == 2  # 23 runs are missing


def other_scale(run, k, what, cells="before", how="ends"):
    """The single scale of mass, E+P and H2O at step k, written a second time; or a wrong one."""
    u = {"before": run.start_u if k == 0 else run.u[k - 1], "after": run.u[k]}[cells]
    rho, z, g = S.gases(u).sum(0), run.z, abs(run.g)
    q = {"mass": [rho], "H2O": [u[-1]], "E+P": [u[4], g * rho * z + g * run.dx1**2 / 12 * S.slope(rho, z)]}[what]
    total = sum((np.abs(q) if how == "apart" else np.abs(sum(q))[None]).sum(0).ravel() * run.vol.ravel())
    out = np.zeros((3, 2))  # [stage, end]
    for s in range(3):
        for i, sign in ((0, -1), (-1, 1)):
            f = run.f1[k, s, ..., i]
            f = {"mass": S.gases(f).sum(0), "H2O": f[-1], "E+P": f[4]}[what]
            out[s, i] = sign * (1 / 6, 1 / 6, 2 / 3)[s] * run.dt[k] * (f * run.a1).sum()
    return total + {"net": abs(out.sum()), "stages": np.abs(out).sum()}.get(how, np.abs(out.sum(0)).sum())


ROW = {"mass": 0, "E+P": 4, "H2O": 6}
THROUGH = lambda row, a=0.5: [(row, (a, a, a), (a, a, a))]  # in at the bottom, out at the top
FILL, DRAIN = (lambda row: [(row, (0.2, 0.2, 0.2), (0, 0, 0))]), (lambda row: [(row, (0, 0, 0), (0.2, 0.2, 0.2))])
SIGNS = lambda row: [(row, (0.8, 0.0, -0.2), (0, 0, 0))]  # stage weights 1/6, 1/6, 2/3: the sum over the stages is zero


def outcomes(run, what):
    """The outcome of a row, scored as in main(), and what the two sums give."""
    rows = run.plain(what)
    new = S.judge(run, rows, True, what)[1]
    old = run.two_sums(rows) if "own" in rows[0][2] else rows
    return new, S.judge(run, old, True, what)[1]


def other_between(tmp_path, what, low, high, run, **kw):
    assert high > 1.02 * low
    row, amount = ROW[what], S.LIMIT * math.sqrt(low * high) / run.vol[0, 0]
    return outcomes(score(fake(tmp_path / "b", inject=[(7, row, amount)], **kw))[1], what)


@pytest.mark.parametrize("what", ["mass", "E+P", "H2O"])
@pytest.mark.parametrize("flow", [THROUGH, FILL, DRAIN, SIGNS], ids=["through", "fill", "drain", "signs"])
def test_the_other_rows_have_the_agreed_scale(tmp_path, what, flow):
    _, run = score(fake(tmp_path, "C2", g=0.0, wind=-4.0, flow=flow(ROW[what])))
    for k, res, scales in run.plain(what):
        low, high = (scales[S.INFO + "two sums, " + q] for q in ("smallest", "largest"))
        assert set(scales) == {"own", S.INFO + "two sums, smallest", S.INFO + "two sums, largest"}
        assert scales["own"] == pytest.approx(other_scale(run, k, what), rel=1e-12)
        assert low <= scales["own"] * (1 + 1e-14) and scales["own"] <= high * (1 + 1e-14) and abs(res) < 1e-14 * scales["own"]


@pytest.mark.parametrize("line,deck,kw", CASES, ids=IDS)
def test_the_other_rows_in_closed_columns(tmp_path, line, deck, kw):
    _, run = score(fake(tmp_path, line, deck, **kw))
    for what in ("mass", "E+P") + (("H2O",) if len(run.gas["gas_u0"]) == 3 else ()):
        for k, _, scales in run.plain(what):
            assert scales["own"] == pytest.approx(other_scale(run, k, what), rel=1e-12)


@pytest.mark.parametrize("what", ["mass", "E+P", "H2O"])
def test_the_two_ends_are_added_not_netted(tmp_path, what):
    """The same amount goes in and out: the net is zero. OPEN on the two sums is a pass."""
    kw = dict(line="C2", g=0.0, wind=-4.0, flow=THROUGH(ROW[what]))
    _, run = score(fake(tmp_path / "a", **kw))
    assert other_between(tmp_path, what, other_scale(run, 6, what, how="net"), other_scale(run, 6, what), run, **kw) == ("pass", "OPEN")


@pytest.mark.parametrize("what", ["mass", "E+P", "H2O"])
def test_an_end_is_summed_over_the_stages_with_its_signs(tmp_path, what):
    """In stage 1 in, in stage 3 out again. OPEN on the two sums is a miss."""
    kw = dict(line="C2", g=0.0, wind=-4.0, flow=SIGNS(ROW[what]))
    _, run = score(fake(tmp_path / "a", **kw))
    assert other_between(tmp_path, what, other_scale(run, 6, what), other_scale(run, 6, what, how="stages"), run, **kw) == ("MISS", "OPEN")


@pytest.mark.parametrize("what", ["mass", "E+P", "H2O"])
@pytest.mark.parametrize("flow,want", [(DRAIN, "pass"), (FILL, "MISS")], ids=["drain", "fill"])
def test_the_other_rows_take_the_cells_before_the_step(tmp_path, what, flow, want):
    kw = dict(line="C2", g=0.0, wind=-4.0, flow=flow(ROW[what]))
    _, run = score(fake(tmp_path / "a", **kw))
    right, after = other_scale(run, 6, what), other_scale(run, 6, what, cells="after")
    assert (after < right) == (want == "pass")
    assert other_between(tmp_path, what, min(right, after), max(right, after), run, **kw)[0] == want


def test_e_and_p_are_added_in_each_cell(tmp_path):
    kw = dict(line="C4", minus=True)
    good, run = score(fake(tmp_path / "a", **kw))
    only(good)
    assert other_between(tmp_path, "E+P", other_scale(run, 6, "E+P"), other_scale(run, 6, "E+P", how="apart"), run, **kw) == ("MISS", "OPEN")


def test_horizontal_momentum_keeps_its_scales(tmp_path):
    _, run = score(fake(tmp_path / "a", "C5", "jupiter_crm_dry_small", g=-22.0, m2=0.02))
    assert set(run.plain("m2")[0][2]) == {"M c", "own, smallest", "own, largest"}
    _, run = score(fake(tmp_path / "b", "C4"))
    assert set(run.plain("m2")[0][2]) == {"M c"}


def test_the_two_sums_of_k2_do_not_touch_the_exit_status(tmp_path):
    """All 28 runs of C2. One is OPEN on the two sums and passes on the single scale."""
    kw = dict(line="C2", g=0.0, wind=-4.0, flow=THROUGH(6))
    _, run = score(fake(tmp_path / "a", **kw))
    error = S.LIMIT * math.sqrt(other_scale(run, 6, "H2O", how="net") * other_scale(run, 6, "H2O")) / run.vol[0, 0]
    for seed in range(28):
        fake(tmp_path / "b", inject=[(7, 6, error)] if seed == 0 else (), **{**kw, "seed": seed})
    code, text = call("--scored", *listing(tmp_path / "b", "C2"))
    assert code == 0 and "scored rows 28: {'pass': 28}; not a pass: 0; missing: 0" in text
    assert text.count("information only: on the two sums H2O would read OPEN\n") == 1 and text.count("on the two sums H2O would read pass\n") == 27


STRAKA = dict(line="C5", deck="straka_key", wind=0.5, g=-9.8, side=30.0)


def test_two_blocks_are_summed(tmp_path):
    """Momentum goes from one block to the other: only the sum of both is conserved."""
    path = fake(tmp_path, swap=500.0, **STRAKA)
    out, run = score(path)
    only(out)
    half = S.Run("C5", path, run.shas)
    half.load()
    for k in ("start_u", "u", "stage_u"):  # one block only
        setattr(half, k, getattr(half, k)[..., :4, :])
    half.f1, half.vol, half.a1 = half.f1[..., :4, :], half.vol[:4], half.a1[:4]
    assert S.judge(half, half.m1(), True, "m1")[1] == "MISS"


def test_error_in_the_second_block_is_seen(tmp_path):
    only(score(fake(tmp_path, inject=[(5, 1, 1e-6)], **STRAKA))[0], m1="MISS")  # inject acts in the last column


def test_x2_wall_flux_is_needed(tmp_path):
    out, run = score(fake(tmp_path, **STRAKA))
    only(out)
    run.f2 = 0 * run.f2
    assert S.judge(run, run.m1(), True, "m1")[1] == "MISS"


@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("entry", [2, 3])
def test_a_cut_in_either_block_is_not_determined(tmp_path, block, entry):
    only(score(fake(tmp_path, cut=(block, 4, entry), **STRAKA))[0], m1="NOT DETERMINED, 1 steps")


def test_a_determined_miss_beats_not_determined(tmp_path):
    only(score(fake(tmp_path / "a", "C4", cut=(0, 4, 2), inject=[(9, 1, 1e-4)]))[0], m1="MISS")
    only(score(fake(tmp_path / "b", "C4", cut=(0, 9, 2), inject=[(9, 1, 1e-4)]))[0], m1="NOT DETERMINED, 1 steps")


def test_floors(tmp_path):
    only(score(fake(tmp_path / "a", "C4", floor=(4, "w_pressure", 1e-15)))[0])  # exempt under F3
    out, run = score(fake(tmp_path / "b", "C4", floor=(4, "w_pressure", 1e-9)))
    assert out["m1"] == "MARKED+NOT DETERMINED, 1 steps" and out["mass"] == out["H2O"] == "MARKED" and run.marks == {"w_pressure": 1}
    assert score(fake(tmp_path / "c", "C4", floor=(4, "temperature", 1e-15)))[0]["mass"] == "MARKED"  # never exempt


def test_gas_through_a_closed_end_leaves_e_plus_p_open(tmp_path):
    _, run = score(fake(tmp_path, "C4"))
    assert not run.crossed
    run.crossed = True
    assert S.judge(run, run.plain("E+P"), True, "E+P")[1].startswith("OPEN") and S.judge(run, run.plain("mass"), True, "mass")[1] == "pass"


CLOSED = "OPEN, gas crosses a closed end: no export of P is defined"
LEAK = dict(flow=[(6, (1e-3,) * 3, (0,) * 3)])  # vapour enters through the closed bottom end in step 7: its P has no export
E_ONLY = dict(inject=[(7, 4, 1e3)])  # a large error of E + P without a crossing


def test_a_crossing_with_a_large_residual_is_open(tmp_path):
    """Agreed text for DR 280. Mass, K2 and momentum of the same run are not affected."""
    out, run = score(fake(tmp_path, "C4", **LEAK))
    assert run.crossed and np.isfinite(run.u).all() and S.judge(run, run.plain("E+P"), True)[1] == "MISS"  # the residual alone
    only(out, **{"E+P": CLOSED})


def test_a_large_residual_without_a_crossing_is_a_miss(tmp_path):
    out, run = score(fake(tmp_path, "C4", **E_ONLY))
    assert not run.crossed
    only(out, **{"E+P": "MISS"})


def test_a_crossing_and_a_floor_read_marked_and_open(tmp_path):
    out, _ = score(fake(tmp_path, "C4", floor=(4, "temperature", 1.0), **LEAK))
    assert out["E+P"] == "MARKED+" + CLOSED and out["mass"] == out["H2O"] == "MARKED"


def test_a_crossing_in_a_run_that_ended_early_is_no_pass(tmp_path):
    assert score(fake(tmp_path, "C4", taken=8, **LEAK))[0]["E+P"] == "NO PASS, ended early"


@pytest.mark.parametrize("taken", [None, 8])
def test_a_crossing_in_a_c3_run_that_is_not_finite_is_no_pass(tmp_path, taken):
    out, run = score(fake(tmp_path, "C3", closure="off", wind=0.0, taken=taken, inject=[(5, 4, np.nan)], **LEAK))
    assert run.crossed and run.scored["K1"] and out["E+P"] == "NO PASS, not finite"


NOT_FINITE = "NO PASS, not finite"


@pytest.mark.parametrize("line,row,taken", [("C3", 4, None), ("C4", 4, None), ("C4", 4, 8), ("C4", 2, None)], ids=["c3", "c4", "c4-early", "c4-only-m2"])
def test_a_crossing_in_a_run_that_is_not_finite_is_no_pass(tmp_path, line, row, taken):
    """Agreed text for DR 280: closure on, a value that is not finite after step 5, a crossing in step 7. In the last case only m2 is not finite."""
    out, run = score(fake(tmp_path, line, wind=0.0 if line == "C3" else -0.1, taken=taken, inject=[(5, row, np.nan)], **LEAK))
    assert run.crossed and not run.finite and set(out.values()) == {NOT_FINITE}


def test_a_crossing_and_a_floor_in_a_run_that_is_not_finite(tmp_path):
    out, _ = score(fake(tmp_path, "C4", floor=(4, "temperature", 1.0), inject=[(5, 4, np.nan)], **LEAK))
    assert set(out.values()) == {"MARKED+" + NOT_FINITE}


@pytest.mark.parametrize("line,closure", [("C3", "on"), ("C3", "off"), ("C4", "on")])
@pytest.mark.parametrize("crossing", [True, False], ids=["crossing", "none"])
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_one_value_that_is_not_finite_decides_every_scored_row(tmp_path, line, closure, crossing, value):
    """Only m2 is not finite. The other rows are inside the limit."""
    out, run = score(fake(tmp_path, line, closure=closure, wind=0.0 if line == "C3" else -0.1, inject=[(5, 2, value)], flow=THROUGH(6, 1e-3) if crossing else ()))
    assert run.crossed == crossing and set(out.values()) == {NOT_FINITE}
    res = [abs(r) / s["own"] for _, r, s in run.plain("E+P")]
    assert max(res) <= S.LIMIT


@pytest.mark.parametrize("step", [5, 20])
@pytest.mark.parametrize("inject", [[(6, np.inf)], [(0, -np.inf)], [(0, np.inf), (6, -np.inf)], [(4, np.inf)]], ids=["vapour", "dry", "both", "energy"])
def test_infinite_values_do_not_stop_the_script(tmp_path, step, inject):
    out, _ = score(fake(tmp_path, "C4", inject=[(step, row, value) for row, value in inject]))
    assert set(out.values()) == {NOT_FINITE}


def test_infinite_densities_in_a_full_set(tmp_path):
    """C4 with a D run and a P run that are infinite: the script ends, P stays reported, nothing is a pass that should not be."""
    for seed in (1, 2):
        fake(tmp_path, "C4", rule="off", closure="off", seed=seed, inject=[(5, 6, np.inf)] if seed == 1 else ())
        for rule in "DPB":
            for closure in ("on", "off"):
                fake(tmp_path, "C4", rule=rule, closure=closure, seed=seed, inject=[(5, 6, np.inf)] if seed == 1 and rule != "B" else ())
    q = subprocess.run([sys.executable, "-I", SCRIPT, "--scored", *listing(tmp_path, "C4")], capture_output=True, text=True, timeout=120)
    assert "Traceback" not in q.stderr and q.returncode == 2
    assert "scored rows 12: {'NO PASS, not finite': 6, 'pass': 6}; not a pass: 6; missing: 0" in q.stdout
    rows = [x for x in q.stdout.splitlines() if x.startswith("K") and " | C4-P-on-" in x]
    assert len(rows) == 14 and all(x.split(" | ")[-1].startswith("reported") for x in rows)


def run_main(monkeypatch, capsys, *args):
    """main() in this process: exit code, text and {quantity: outcome} of the D runs' rows."""
    monkeypatch.setattr(sys, "argv", [SCRIPT, *map(str, args)])
    code, text = S.main(), capsys.readouterr().out
    rows = [q.split(" | ") for q in text.splitlines() if q[:4] in ("K1 |", "K2 |") and "-D-" in q]
    return code, text, {q[3]: q[-1] for q in rows if len(q) == 6}


def only_not_finite(text, out, marked=""):
    """Every scored row reads NO PASS, no number of any row is printed, and the row that is not scored stays so."""
    assert out.pop("E+rho|g|z") == "reported, not finite"
    assert set(out) == {"mass", "m1", "m2", "m3", "E+P", "H2O"} and set(out.values()) == {marked + NOT_FINITE}
    assert all(q.split(" | ")[4] == "-" for q in text.splitlines() if q[:4] in ("K1 |", "K2 |") and "-D-" in q)
    assert "information only: on the two sums" not in text and "largest gas flux" not in text


SETS = pytest.mark.parametrize("line,closure", [("C3", "on"), ("C3", "off"), ("C4", "on")])
LENGTH = pytest.mark.parametrize("taken", [None, 8], ids=["full", "early"])


@SETS
@LENGTH
@pytest.mark.parametrize("flow", [LEAK["flow"], THROUGH(6, 1e-3)], ids=["leak", "through"])
def test_main_infinite_density(tmp_path, monkeypatch, capsys, line, closure, taken, flow):
    """The 12 cases of the 72 that stopped the script at 55552154."""
    fake(tmp_path, line, closure=closure, wind=0.0 if line == "C3" else -0.1, taken=taken, inject=[(5, 6, np.inf)], flow=flow)
    code, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, line))
    only_not_finite(text, out)
    assert code == 2


@SETS
@LENGTH
@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_main_horizontal_momentum(tmp_path, monkeypatch, capsys, line, closure, taken, value):
    """Only m2 is not finite, E + P is inside the limit, with a crossing. At 55552154 E + P read OPEN in the 6 full runs of the 72
    and NO PASS, ended early in the 6 early ones."""
    fake(tmp_path, line, closure=closure, wind=0.0 if line == "C3" else -0.1, taken=taken, inject=[(5, 2, value)], flow=THROUGH(6, 1e-3))
    code, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, line))
    only_not_finite(text, out)
    assert code == 2


@pytest.mark.parametrize("floor", [None, (4, "temperature", 1.0)], ids=["plain", "marked"])
@pytest.mark.parametrize("rule", ["D", "P"])
def test_no_value_is_formed_for_a_run_that_is_not_finite(tmp_path, monkeypatch, capsys, rule, floor):
    def never(*args, **kw):
        raise AssertionError("a value was formed")
    for name in ("m1", "plain", "readings", "two_sums", "pe", "largest_crossing", "fsum"):
        assert hasattr(S.Run, name)
        monkeypatch.setattr(S.Run, name, never)
    for name in ("fsum", "decide"):
        monkeypatch.setattr(S, name, never)
    fake(tmp_path, "C4", rule=rule, floor=floor, inject=[(5, 6, np.inf)], **LEAK)
    _, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C4"))
    if rule == "D":
        only_not_finite(text, out, "MARKED+" if floor else "")
    else:
        assert text.count("| reported, not finite") == 7 and "scored rows 0" in text


def test_c2_that_is_not_finite(tmp_path, monkeypatch, capsys):
    """C2, -4 m/s, closure on: only K2 is scored."""
    fake(tmp_path, "C2", wind=-4.0, g=0.0, inject=[(5, 0, np.inf)])
    _, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C2"))
    assert out.pop("H2O") == NOT_FINITE and set(out.values()) == {"reported, not finite"} and len(out) == 6
    assert "scored rows 1: {'NO PASS, not finite': 1}" in text


def edit_run(path, key, value, at=None):
    """Puts one value into a saved array of a one-block run, by default into row 4 (energy or pressure) of a middle cell."""
    name = os.path.join(path, "run.npz")
    with np.load(name) as f:
        q = dict(f)
    q[key][(4, 0, 0, q[key].shape[-1] // 2) if at is None else at] = value
    np.savez(name, **q)


@SETS
@pytest.mark.parametrize("key", ["start_u", "start_w"])
def test_a_starting_state_that_is_not_finite(tmp_path, monkeypatch, capsys, line, closure, key):
    """Agreed text for DR 280: the starting state counts, as conserved (start_u) and as primitive variables (start_w). Every step is finite."""
    path = fake(tmp_path, line, closure=closure, wind=0.0 if line == "C3" else -0.1, cut=(0, 5, 2), flow=THROUGH(6, 1e-3))
    edit_run(path, key, np.nan)
    code, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, line))
    only_not_finite(text, out)
    assert code == 2


def test_c5_with_start_w_that_is_not_finite_is_not_changed(tmp_path, monkeypatch, capsys):
    edit_run(fake(tmp_path, "C5", "jupiter_crm_dry_small", g=-22.0), "start_w", np.nan)
    _, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C5"), "--c5-rows", "all")
    assert "not finite" not in text and set(out.values()) == {"pass", "reported"}


@pytest.mark.parametrize("line,closure", [("C2", "on"), ("C3", "on"), ("C3", "off"), ("C4", "on")])
@pytest.mark.parametrize("flow", [(), THROUGH(6, 1e-3)], ids=["none", "through"])
@pytest.mark.parametrize("floor", [None, (4, "temperature", 1.0)], ids=["plain", "marked"])
def test_a_cut_step_in_a_run_that_is_not_finite(tmp_path, monkeypatch, capsys, line, closure, flow, floor):
    """Agreed text for DR 280: not finite comes before "not determined" (DR 73), and a floor still adds MARKED. In C2 only K2 is scored."""
    fake(tmp_path, line, closure=closure, wind={"C2": -4.0, "C3": 0.0, "C4": -0.1}[line], g=0.0 if line == "C2" else -10.0,
         inject=[(5, 2, np.nan)], cut=(0, 3, 2), flow=flow, floor=floor)
    code, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, line))
    marked = "MARKED+" if floor else ""
    assert code == 2 and "accepted steps with a cut or short cell: 1;" in text and "NOT DETERMINED" not in text
    if line == "C2":
        assert out.pop("H2O") == marked + NOT_FINITE and set(out.values()) == {"reported, not finite"}
    else:
        only_not_finite(text, out, marked)


@pytest.mark.parametrize("line,closure", [("C2", "on"), ("C3", "on"), ("C3", "off"), ("C4", "on")])
@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("floor", [None, (4, "temperature", 1.0)], ids=["plain", "marked"])
def test_a_time_step_that_is_not_finite(tmp_path, monkeypatch, capsys, line, closure, value, floor):
    """Agreed text for DR 280: dt of an accepted step is a value of that step. Everything else in the run is finite."""
    def never(*args, **kw):
        raise AssertionError("a value was formed")
    for name in ("m1", "plain"):
        monkeypatch.setattr(S.Run, name, never)
    path = fake(tmp_path, line, closure=closure, wind={"C2": -4.0, "C3": 0.0, "C4": -0.1}[line], g=0.0 if line == "C2" else -10.0, floor=floor)
    edit_run(path, "dt", value, at=4)
    code, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, line))
    marked = "MARKED+" if floor else ""
    assert code == 2
    if line == "C2":
        assert out.pop("H2O") == marked + NOT_FINITE and set(out.values()) == {"reported, not finite"}
    else:
        only_not_finite(text, out, marked)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_the_time_step_of_a_rejected_attempt_does_not_count(tmp_path, monkeypatch, capsys, value):
    """The run is rejected at step 9: its other rows and numbers are those of the run with a finite dt there."""
    path = fake(tmp_path, "C4", taken=8)
    want = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C4"))
    edit_run(path, "dt", value, at=8)
    assert run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C4")) == want and set(want[2].values()) == {"NO PASS, ended early", "reported"}


@pytest.mark.parametrize("value,error,text", [(np.nan, S.Stop, "the blocks differ in steps"), (np.inf, ValueError, "in fsum")], ids=["nan", "inf"])
def test_c5_with_a_time_step_that_is_not_finite_is_not_changed(tmp_path, monkeypatch, capsys, value, error, text):
    """C5 stops as it did before: nan in the comparison of the blocks, inf in the sum."""
    edit_run(fake(tmp_path, "C5", "jupiter_crm_dry_small", g=-22.0), "dt", value, at=4)
    with pytest.raises(error, match=text):
        run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C5"), "--c5-rows", "all")


SAVED = {"w": (4, 0, 0, 100), "stage_f1": (1, 4, 0, 0, 100), "stage_f1_solve": (1, 0, 0, 0, 100), "time": ()}  # one entry of a step; an inner face


@pytest.mark.parametrize("line,closure", [("C2", "on"), ("C3", "on"), ("C3", "off"), ("C4", "on")])
@pytest.mark.parametrize("key", SAVED)
@pytest.mark.parametrize("step,value,floor", [(5, np.inf, (4, "temperature", 1.0)), (20, np.nan, None)], ids=["step5-marked", "last"])
def test_a_saved_value_that_k1_and_k2_do_not_use(tmp_path, monkeypatch, capsys, line, closure, key, step, value, floor):
    """Agreed reading of DR 280: any value of an accepted step. Everything K1 and K2 use is finite."""
    path = fake(tmp_path, line, closure=closure, wind={"C2": -4.0, "C3": 0.0, "C4": -0.1}[line], g=0.0 if line == "C2" else -10.0, floor=floor)
    edit_run(path, key, value, at=(step - 1, *SAVED[key]))
    code, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, line))
    marked = "MARKED+" if floor else ""
    assert code == 2
    if line == "C2":
        assert out.pop("H2O") == marked + NOT_FINITE and set(out.values()) == {"reported, not finite"}
    else:
        only_not_finite(text, out, marked)


@pytest.mark.parametrize("key", SAVED)
def test_saved_values_of_a_rejected_attempt_do_not_count(tmp_path, monkeypatch, capsys, key):
    path = fake(tmp_path, "C4", taken=8)
    want = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C4"))
    edit_run(path, key, np.nan, at=(8, *SAVED[key]))
    assert run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C4")) == want and set(want[2].values()) == {"NO PASS, ended early", "reported"}


def test_the_solve_that_the_recorder_does_not_fill_does_not_count(tmp_path, monkeypatch, capsys):
    """With the key off every entry of stage_f1_solve is NaN by design. w still counts there."""
    path = fake(tmp_path, "C4", rule="off", closure="off")
    with np.load(os.path.join(path, "run.npz")) as f:
        assert np.isnan(f["stage_f1_solve"]).all()
    assert "not finite" not in run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C4"))[1]
    edit_run(path, "w", np.nan, at=(4, *SAVED["w"]))
    assert "| reported, not finite" in run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C4"))[1]


@SETS
def test_the_reference_of_the_floor_record_is_a_starting_value(tmp_path, monkeypatch, capsys, line, closure):
    """Mass, energy and pressure times volume at the start. No floor acts."""
    edit_run(fake(tmp_path, line, closure=closure, wind=0.0 if line == "C3" else -0.1), "floor_reference", np.nan, at=1)
    only_not_finite(*run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, line))[1:])


def test_marks_in_the_floor_record_do_not_count(tmp_path, monkeypatch, capsys):
    """The recorder writes inf for "no scale" and NaN for "cannot be scaled" there: such a floor is not exempt, so MARKED, as before."""
    path = fake(tmp_path, "C4", floor=(4, "w_pressure", 1e-15))
    i = S.FLOORS.index("w_pressure")
    edit_run(path, "floor_steps", np.nan, at=(3, i, 1))
    edit_run(path, "floor_steps", np.inf, at=(3, i, 2))
    code, text, out = run_main(monkeypatch, capsys, "--scored", *listing(tmp_path, "C4"))
    assert "not finite" not in text and out["mass"] == "MARKED"


def test_c5_does_not_look_at_these_arrays(tmp_path, monkeypatch, capsys):
    path = fake(tmp_path, "C5", "jupiter_crm_dry_small", g=-22.0)
    args = ("--scored", *listing(tmp_path, "C5"), "--c5-rows", "all")
    want = run_main(monkeypatch, capsys, *args)
    edit_run(path, "time", np.nan, at=19)
    edit_run(path, "floor_reference", np.nan, at=1)
    edit_run(path, "stage_f1", np.nan, at=(19, 1, 4, 0, 0, 8))
    listing(tmp_path, "C5")
    assert run_main(monkeypatch, capsys, *args) == want and set(want[2].values()) == {"pass", "reported"}


@pytest.mark.parametrize("key", ["w", "stage_f1_solve", "time"])
def test_a_record_without_these_arrays_stops(tmp_path, monkeypatch, capsys, key):
    name = os.path.join(fake(tmp_path, "C4"), "run.npz")
    with np.load(name) as f:
        q = {k: f[k] for k in f.files if k != key}
    np.savez(name, **q)
    with pytest.raises(S.Stop, match="arrays are missing"):
        run_main(monkeypatch, capsys, "--check-only", *listing(tmp_path, "C4"))


def exit_set(root, first, second=None):
    """A full C4 set, 12 scored rows; what is wrong in the two scored runs."""
    for seed, kw in ((1, first), (2, second or {})):
        fake(root, "C4", rule="off", closure="off", seed=seed)
        for rule in "DPB":
            for closure in ("on", "off"):
                fake(root, "C4", rule=rule, closure=closure, seed=seed, **(kw if rule == "D" and closure == "on" else {}))
    return ["--scored", *listing(root, "C4")]


BAD = dict(inject=[(5, 2, np.nan)])


@pytest.mark.parametrize("first,second,code,not_pass", [
    ({}, None, 0, 0), (E_ONLY, None, 1, 1), (BAD, None, 2, 6), (dict(taken=8), None, 2, 6), (LEAK, None, 3, 1), (BAD, E_ONLY, 1, 7), (BAD, LEAK, 2, 7)],
    ids=["pass", "miss", "not-finite", "early", "open", "not-finite+miss", "not-finite+open"])
def test_no_pass_is_never_a_pass(tmp_path, monkeypatch, capsys, first, second, code, not_pass):
    """NO PASS counts as a row that is not a pass, exactly like MISS, never ends with 0, and is not hidden by an OPEN row."""
    got, text, _ = run_main(monkeypatch, capsys, *exit_set(tmp_path, first, second))
    assert got == code and f"; not a pass: {not_pass}; missing: 0" in text
    tally = [q.split(" | ")[3].split() for q in text.splitlines() if q[:9] in ("K1 | C4 |", "K2 | C4 |") and q.split(" | ")[2] == "D"]
    assert sum(int(q[2]) - int(q[0]) for q in tally) == not_pass


def test_a_script_error_prints_no_result(tmp_path):
    """Python ends with 1 after an error, as after a MISS. The two are told apart by the last line, which an error never reaches."""
    path = fake(tmp_path, "C4")
    with open(os.path.join(path, "run.npz"), "wb") as f:
        f.write(b"not an archive")
    q = subprocess.run([sys.executable, "-I", SCRIPT, "--scored", *listing(tmp_path, "C4")], capture_output=True, text=True, timeout=120)
    assert q.returncode == 1 and "Traceback" in q.stderr and "scored rows" not in q.stdout


def test_c5_runs_that_are_not_finite_are_not_changed(tmp_path):
    out, run = score(fake(tmp_path, "C5", "jupiter_crm_dry_small", g=-22.0, inject=[(5, 4, np.nan)]))
    assert not run.finite and out["E+P"] == "MISS" and out["mass"] == "pass"


def test_c5_rows_with_a_crossing_are_not_changed(tmp_path):
    """C5 keeps the order it was scored with: a miss first."""
    kw = dict(line="C5", deck="jupiter_crm_dry_small", g=-22.0)
    out, run = score(fake(tmp_path / "a", flow=[(0, (1e-3,) * 3, (0,) * 3)], **kw))
    assert run.crossed and out["E+P"] == "MISS"
    out, run = score(fake(tmp_path / "b", flow=THROUGH(0, 1e-3), **kw))
    assert run.crossed and out["E+P"] == CLOSED


def test_the_size_of_a_crossing_is_printed_as_information_only(tmp_path):
    """All 14 runs of C4: one D run and one P run have a crossing."""
    for seed in (1, 2):
        fake(tmp_path, "C4", rule="off", closure="off", seed=seed)
        for rule in "DPB":
            for closure in ("on", "off"):
                leak = LEAK if seed == 1 and rule != "B" and closure == "on" else {}
                path = fake(tmp_path, "C4", rule=rule, closure=closure, seed=seed, **leak)
                if leak and rule == "D":
                    size = np.abs(np.load(os.path.join(path, "run.npz"))["stage_f1"][6, :, 6, 0, 0, 0]).max()
    code, text = call("--scored", *listing(tmp_path, "C4"))
    assert code == 3 and "'pass': 11" in text and f"'{CLOSED}': 1" in text and "not a pass: 1; missing: 0" in text
    assert text.count("largest gas flux at a closed end") == 1
    value = text.split("    information only: largest gas flux at a closed end in an accepted step: ")[1].split(" kg/(m2 s)\n")[0]
    assert float(value) == size > 0


def test_two_scales():
    """DR 280, all combinations; and one scale read two ways."""
    f = lambda mc, low, high: S.decide({"M c": mc, "own, smallest": low, "own, largest": high})
    assert (f(1, 1, 1), f(1, 0, 0), f(1, 0, 1), f(0, 1, 1), f(0, 0, 0)) == ("pass", "OPEN", "OPEN", "MISS", "MISS")
    assert [S.decide({"own, smallest": a, "own, largest": b}) for a, b in ((1, 1), (0, 1), (0, 0))] == ["pass", "OPEN", "MISS"]


@pytest.mark.parametrize("deck,kw,own_decides", [("straka_key", dict(wind=1e-6, g=-9.8), False), ("jupiter_crm_dry_small", dict(g=-22.0), True)])
def test_scale_of_each_deck(tmp_path, deck, kw, own_decides):
    """A second scale printed beside the deciding one changes no outcome."""
    _, run = score(fake(tmp_path, "C5", deck, **kw))
    names = set(run.m1()[0][2])
    two = {S.INFO + "two sums, smallest", S.INFO + "two sums, largest"}
    assert names == two | ({"own", S.INFO + "M c"} if own_decides else {"M c", S.INFO + "own"})
    flip = [(0, 1.0, {k: (1e20 if not k.startswith(S.INFO) else 1e-20) for k in names})]
    assert S.judge(run, flip, True, "m1")[1] == "pass"


def test_early_end_and_no_step_are_no_pass(tmp_path):
    assert set(score(fake(tmp_path / "a", "C4", taken=5))[0].values()) == {"NO PASS, ended early"}
    assert set(score(fake(tmp_path / "b", "C4", taken=0))[0].values()) == {"NO PASS, no accepted step"}


def test_which_runs_are_scored(tmp_path):
    for i, (line, closure, wind, k1, k2) in enumerate([("C2", "on", -4.0, 0, 1), ("C2", "off", -4.0, 0, 0), ("C2", "on", -40.0, 0, 0), ("C3", "off", 0.0, 1, 1),
                                                       ("C4", "on", -0.1, 1, 1), ("C4", "off", -0.1, 0, 0)]):
        path = fake(tmp_path / str(i), line, closure=closure, wind=wind, g=0.0 if line == "C2" else -10.0, steps=20)
        assert score(path)[1].scored == {"K1": bool(k1), "K2": bool(k2)}


# ---------------------------------------------------------------------------------- the script as it is started

@pytest.mark.parametrize("field,block", [("gas_inv_mu", 0), ("gas_cv0", 0), ("gas_u0", 1)])
def test_wrong_gas_constant_stops_and_names_file_and_field(tmp_path, field, block):
    deck = "straka_key" if block else "jupiter_crm_dry_small"
    value = np.nextafter(np.array(S.GAS[deck][field]), np.inf)  # one unit in the last place: not within a tolerance
    path = fake(tmp_path, "C5", deck, gas={field: value})
    code, text = call("--scored", *listing(tmp_path, "C5"))
    name = os.path.basename(path) + ("/run-block1.npz" if block else "/run.npz")
    assert code == 4 and f"STOPPED: {name}: {field} is" in text and "K1 |" not in text


def test_deck_name_comes_from_the_meta_file(tmp_path):
    fake(tmp_path, "C5", "straka_single_key", edit=lambda m: m.update(deck="jupiter_crm_dry_small"))
    code, text = call("--scored", *listing(tmp_path, "C5"))
    assert code == 4 and "names another run" in text


def test_wrong_hash_stops_before_anything_is_scored(tmp_path):
    fake(tmp_path, "C3", wind=0.0)
    path = fake(tmp_path, "C4")
    args = listing(tmp_path, "C3") + listing(tmp_path, "C4")
    with open(os.path.join(path, "run.npz"), "ab") as f:
        f.write(b"x")
    code, text = call("--scored", *args)
    assert code == 4 and f"STOPPED: {os.path.basename(path)}/run.npz: SHA-256" in text and "K1 |" not in text


def test_check_only_forms_no_value_and_missing_runs_block_a_pass(tmp_path):
    fake(tmp_path, "C4")
    args = listing(tmp_path, "C4")
    code, text = call("--check-only", *args)
    assert code == 2 and "stopped before any conserved quantity" in text and "K1" not in text
    code, text = call("--scored", *args)
    assert code == 2 and "names 1 of 14 runs" in text and "INCOMPLETE" in text and text.count("| pass") == 6


def test_key_off_reads_not_run(tmp_path):
    fake(tmp_path, "C4", rule="off", closure="off")
    _, text = call("--scored", *listing(tmp_path, "C4"))
    assert "m1 | - | not run (key off" in text and "scored rows 0" in text


def test_c5_rows(tmp_path):
    fake(tmp_path, **STRAKA)
    args = listing(tmp_path, "C5")
    assert call("--scored", *args)[1].count("\nK1 | C5 | straka_key-") == 1
    assert call("--scored", *args, "--c5-rows", "all")[1].count("\nK1 | C5 | straka_key-") == 6


def full_c4(root, bad=None):
    """All 14 runs of C4; the key-on, closure-on run of rule `bad`, seed 1, misses on m2."""
    for seed in (1, 2):
        fake(root, "C4", rule="off", closure="off", seed=seed)
        for rule in "DPB":
            for closure in ("on", "off"):
                miss = rule == bad and closure == "on" and seed == 1
                fake(root, "C4", rule=rule, closure=closure, seed=seed, inject=[(3, 2, 1e-7)] if miss else ())
    return call("--scored", *listing(root, "C4"))


@pytest.mark.parametrize("bad", [None, "P", "B"])
def test_a_miss_of_p_or_b_is_reported_only(tmp_path, bad):
    """DR 26: D decides. P and B stay in the tally."""
    code, text = full_c4(tmp_path, bad)
    assert code == 0 and "scored rows 12: {'pass': 12}; not a pass: 0; missing: 0" in text
    for rule in "PB":
        rows = [q for q in text.splitlines() if q.startswith("K") and f" | C4-{rule}-on-" in q]
        assert len(rows) == 14 and all(q.endswith("| reported") for q in rows)
        assert f"K1 | C4 | {rule} | {9 if rule == bad else 10} of 10 rows pass" in text and f"K2 | C4 | {rule} | 2 of 2 rows pass" in text
    assert "K1 | C4 | D | 10 of 10 rows pass" in text


def test_a_miss_of_d_decides(tmp_path):
    code, text = full_c4(tmp_path, "D")
    assert code == 1 and "scored rows 12: {'pass': 11, 'MISS': 1}; not a pass: 1; missing: 0" in text


@pytest.mark.parametrize("reference", [{"Tref": 300.0}, {"Pref": 100000.0}, {"Tref": None}, {"Tref": "x"}, None])
def test_reference_temperature_must_be_zero(tmp_path, reference):
    path = fake(tmp_path, "C4", reference=reference)
    code, text = call("--scored", *listing(tmp_path, "C4"))
    assert code == 4 and f"STOPPED: {os.path.basename(path)}/deck-used.yaml: reference-state Tref" in text and "K1 |" not in text


def test_output_says_where_the_gas_constants_come_from(tmp_path):
    fake(tmp_path, "C4")
    assert "C4: gas constants inferred from the deck's species list and Tref = 0, not read from the run files" in call("--check-only", *listing(tmp_path, "C4"))[1]


def test_blocks_out_of_x2_order_stop(tmp_path):
    path = fake(tmp_path, **STRAKA)
    a, b, c = (os.path.join(path, q) for q in ("run-block0.npz", "run-block1.npz", "keep"))
    os.rename(a, c), os.rename(b, a), os.rename(c, b)
    code, text = call("--scored", *listing(tmp_path, "C5"))
    assert code == 4 and f"STOPPED: {os.path.basename(path)}: the blocks are not in x2 order" in text


@pytest.mark.parametrize("i,value", [(0, 0.0), (1, 5.0), (2, -3430.0), (2, None)])
def test_a_deck_that_sets_u0_r_stops(tmp_path, i, value):
    path = fake(tmp_path, "C4", edit_deck=lambda c: c["species"][i].update(u0_R=value))
    code, text = call("--check-only", *listing(tmp_path, "C4"))
    assert code == 4 and f"STOPPED: {os.path.basename(path)}/deck-used.yaml: species {['H2', 'He', 'H2O'][i]} sets u0_R" in text


def test_another_kintera_version_stops(tmp_path):
    path = fake(tmp_path, "C4", edit=lambda m: m["package"].update(kintera="2.7.7"))
    code, text = call("--check-only", *listing(tmp_path, "C4"))
    assert code == 4 and f"STOPPED: {os.path.basename(path)}/meta.json: package.kintera is '2.7.7', not 2.7.8" in text


def test_versions_are_stated(tmp_path):
    fake(tmp_path, "C4", seed=1)
    text = call("--check-only", *listing(tmp_path, "C4"))[1]
    assert "C4: kintera (package.kintera in meta.json): no version saved in 1 of 1 runs\n" in text
    fake(tmp_path, "C4", seed=2, edit=lambda m: m["package"].update(kintera="2.7.8", pyharp="9.9"))
    text = call("--check-only", *listing(tmp_path, "C4"))[1]
    assert "C4: kintera (package.kintera in meta.json): 2.7.8 in 1 of 2 runs; no version saved in 1 of 2 runs\n" in text
    assert "C4: pyharp (package.pyharp in meta.json): 9.9 in 1 of 2 runs; no version saved in 1 of 2 runs\n" in text


def test_floors_of_rejected_attempts_are_information_only(tmp_path):
    """R 51. The run ends with a rejected attempt 6; a floor there changes one printed line and nothing else."""
    out = []
    for name, floor in (("a", None), ("b", (6, "temperature", 1.0))):
        fake(tmp_path / name, "C4", taken=5, floor=floor)
        out.append(call("--scored", *listing(tmp_path / name, "C4")))
    note = "; floors in rejected attempts (information only, R 51): "
    assert note + "none" in out[0][1] and note + "{'temperature': 1}" in out[1][1]
    assert out[0] == (out[1][0], out[1][1].replace(note + "{'temperature': 1}", note + "none"))


def test_floors_of_accepted_steps_are_not_listed_as_rejected(tmp_path):
    fake(tmp_path, "C4", taken=5, floor=(4, "temperature", 1.0))
    text = call("--scored", *listing(tmp_path, "C4"))[1]
    assert "floors that mark: {'temperature': 1}" in text and "floors in rejected attempts (information only, R 51): none" in text
