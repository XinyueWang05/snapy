#!/usr/bin/env python
"""DRAFT. Checks the files run.py saved: names, shapes, types and the starting
state against the rule's values. It reads no temperature or velocity after the
start, and times nothing.

usage: python check.py DIR...        python check.py --same DIR1 DIR2
"""
import json
import os
import sys

import numpy as np

T0, P0, DZ, N = 348.0, 1.0e5, 500.0, 384
RU, MU, CVR = 8.314462618, np.array([0.002016, 0.004002602, 0.018015]), np.array([2.5, 1.5, 3.0])


def shapes(a, nx2):
    k = len(a["step"])
    cell, tail = (7, 1, nx2, N), {"counts": (4, 14), "sizes": (4, 14), "amounts": (4, 14), "cells": (4, 14, 5), "steps": (14, 5), "partial": (3,)}
    want = {"start_u": cell, "start_w": cell, "ends_u": (7, 1, nx2, 6), "ends_w": (7, 1, nx2, 6)}
    want.update({"stage_u": (k, 3) + cell, "stage_f1": (k, 3, 7, 1, nx2, N + 1), "stage_f1_solve": (k, 3, 2, 1, nx2, N + 1), "stage_net_flux_stats": (k, 3, 4), "u": (k,) + cell, "w": (k,) + cell, "temperature": (k,) + cell[1:]})
    want.update({"floor_" + n: (k,) + s for n, s in tail.items()})
    want.update({n: (k,) for n in ("step", "attempt", "dt", "time", "redo")})
    return {**want, **totals("")}


def totals(end):
    s = {"totals": (2, 4, 14), "size_totals": (2, 4, 14), "amount_totals": (2, 4, 14), "cell_totals": (2, 4, 14, 5),
         "step_totals": (2, 14, 5), "partial_totals": (2, 3), "attempts": (2,), "reference": (3,)}
    return {f"floor_{n}{end}": v for n, v in s.items()}


def counters(q, rule):
    """The counters of design A's solve are whole, never fall within a step and
    are NaN exactly with the key off. Prints none of them."""
    if rule == "off":
        assert np.isnan(q).all(), "stage_net_flux_stats must be NaN with the key off"
        return
    assert np.isfinite(q).all() and (q >= 0).all() and (q == np.floor(q)).all(), "stage_net_flux_stats: not whole counts"
    assert (np.diff(q, axis=1) >= 0).all(), "stage_net_flux_stats falls within a step"


def added(q, redo, rule):
    """The solve's added transfers are NaN exactly with the key off and zero on
    the two end faces, which keep the explicit flux. Prints none of them."""
    if rule == "off":
        assert np.isnan(q).all(), "stage_f1_solve must be NaN with the key off"
        return
    q = q[redo == 0]
    assert np.isfinite(q).all() and (q[..., [0, -1]] == 0).all(), "stage_f1_solve: not finite, or not zero on an end face"


def length(meta, s):
    """The status line says short or full as the settings do, and never "scored"."""
    if s["case"] == "C7":
        full, early = s["rounds"] >= 20 and s["warm"] == 10, False
    else:
        full, early = s["full"], meta["ended"] != "all steps taken"
    text = "DRAFT. FULL length" if full else "DRAFT. SHORT run"
    assert meta["status"].startswith(text), meta["status"]
    assert meta["status"].endswith("no score computed by the driver" if full else ": unscored"), meta["status"]
    assert ("ended early" in meta["status"]) == (full and early), meta["status"]


def check(path):
    meta = json.load(open(os.path.join(path, "meta.json")))
    s = meta["settings"]
    length(meta, s)
    if s["case"] == "C7":
        a = np.load(os.path.join(path, "cost.npz"))
        nx2 = 64 if "slab" in meta["deck"] else 1
        side = 6 if nx2 > 1 else 0
        want = {"stage_ns": (s["rounds"], 3), "redo": (s["rounds"], 3), "load": (s["rounds"], 3)}
        want.update({k: (7, 1, nx2 + side, N + 6) for k in ("saved_u", "saved_w")})
        for arm in ("on", "off_1", "off_2"):
            want.update(totals("_" + arm))
        assert (a["stage_ns"] > 0).all() and not a["redo"].any()
        w = None
    else:
        a = np.load(os.path.join(path, "run.npz"))
        want = shapes(a, 1)
        w = a["start_w"][:, 0, 0]
    got = {k: a[k].shape for k in a.files}
    assert got == want, {k: (got.get(k), want.get(k)) for k in got.keys() | want.keys() if got.get(k) != want.get(k)}
    for k in a.files:
        integer = k in ("step", "attempt", "redo", "stage_ns") or k.startswith(("floor_counts", "floor_totals", "floor_attempts"))
        assert a[k].dtype == (np.int64 if integer else np.float64), (k, a[k].dtype)
    if w is not None:
        counters(a["stage_net_flux_stats"], s["rule"])
        added(a["stage_f1_solve"], a["redo"], s["rule"])
        y = np.where(np.arange(N) < N // 2, s["lower"], 0.05)
        assert (w[6] == y).all() and (w[2:4] == 0).all()  # contact on the face below layer 192, no x2 or x3 velocity
        mole = np.array([1 - w[5] - w[6], w[5]]) / MU[:2, None]
        assert abs(mole[1] / mole.sum(0) - 0.15).max() < 1e-14  # 15 % He by mole of the dry gas
        q = np.array([1 - w[5] - w[6], w[5], w[6]])
        T = w[4] / w[0] / (RU / MU @ q)
        assert abs(T - T0).max() < 1e-6, abs(T - T0).max()
        noise = w[1] - s["wind"]
        if s["seed"] is None:
            assert (noise == 0).all()
        elif s["noise_kind"] == "uniform":
            assert 0.9 * s["noise"] < abs(noise).max() <= s["noise"] * (1 + 1e-9)
        if s["g"]:  # hydrostatic between layer centres to the column's own accuracy
            gap = np.diff(w[4]) - s["g"] * DZ * 0.5 * (w[0, 1:] + w[0, :-1])
            assert (np.diff(w[4]) < 0).all() and abs(gap).max() < 0.05 * abs(s["g"]) * DZ * w[0].max(), abs(gap).max()
            print(f"  start: pressure {w[4, 0]:.6e} to {w[4, -1]:.6e} Pa")
        else:
            assert (w[4] == P0).all()
        assert len(set(zip(a["step"], a["attempt"]))) == len(a["step"])
        assert a["floor_attempts"].sum() == len(a["step"]) and a["floor_attempts"][0] == (a["redo"] == 0).sum()
        for i, redo in enumerate(a["redo"]):  # an accepted attempt keeps stage 3, a rejected one restores the step's start
            kept = a["stage_u"][i, 2] if redo == 0 else a["u"][i - 1] if i else a["start_u"]
            assert kept.tobytes() == a["u"][i].tobytes(), (i, redo)
        low = 1 - w[5:7].sum(0)
        print(f"  start: lowest H2 {low.min():.5f}; attempts {len(a['step'])}, accepted {(a['redo'] == 0).sum()}")
    label = meta["label"].startswith("TEST ONLY")
    assert label == (s["case"] == "C7" or (s["rule"] != "off" and s["closure"] == "off"))
    print("OK  ", os.path.basename(os.path.normpath(path)), "|", meta["arm"], meta["label"], "|", meta["ended"], "|", len(a.files), "arrays")


def same(one, two):
    a, b = (np.load(os.path.join(p, "run.npz")) for p in (one, two))
    assert a.files == b.files
    for k in a.files:
        assert a[k].tobytes() == b[k].tobytes(), k
    print("OK   bitwise the same start and steps:", len(a.files), "arrays")


if __name__ == "__main__":
    if sys.argv[1] == "--same":
        same(*sys.argv[2:4])
    else:
        for path in sys.argv[1:]:
            check(path)
