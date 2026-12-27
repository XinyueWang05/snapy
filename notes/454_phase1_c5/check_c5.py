#!/usr/bin/env python
"""DRAFT. Checks the names, shapes and types of the arrays run_c5.py saved against
the contact driver's own list (../454_phase1_contacts/check.py, shapes). It reads
no temperature and no velocity, and compares no two builds.

usage: python check_c5.py DIR...        python check_c5.py --same DIR1 DIR2
"""
import glob
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("contact_check", os.path.join(HERE, "..", "454_phase1_contacts", "check.py"))
contact = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contact)
# beside the contact driver's arrays: grid, gas constants, and what K1's horizontal exports and the scalar need
MORE = {"x1f", "x2f", "x3f", "gas_inv_mu", "gas_cv0", "gas_u0", "stage_f2_ends", "stage_f3_ends", "stage_s"}


def expected(a, floors):
    """The contact driver's shapes, [7, 1, nx2, 384] replaced by this deck's grid."""
    nvar, n3, n2, n1 = a["start_u"].shape
    out = {}
    for name, shape in contact.shapes(a, 1).items():
        if name.startswith("ends_") or (name.startswith("floor_") and not floors):  # ends_*: C2's driver-filled ends only
            continue
        if name.startswith("floor_") or len(shape) < 3 or name == "stage_net_flux_stats":
            out[name] = shape
        elif name == "stage_f1_solve":
            out[name] = shape[:3] + (n3, n2, n1 + 1)
        elif name == "temperature":
            out[name] = shape[:1] + (n3, n2, n1)
        else:
            out[name] = shape[:-4] + (nvar, n3, n2, n1 + (shape[-1] == contact.N + 1))
    return out


def check(path):
    metas = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(path, "meta*.json")))]
    name = os.path.basename(os.path.normpath(path))
    m = metas[0]
    if m["ended"].startswith("refused"):
        print("REFUSED", name, "|", m["ended"])
        return
    files = sorted(glob.glob(os.path.join(path, "run*.npz")))
    assert len(files) == m["blocks"], (len(files), m["blocks"])
    for f in files:
        a = np.load(f)
        floors = m["build"] == "prototype"
        want = expected(a, floors)
        got = {k: a[k].shape for k in a.files if k not in MORE}
        assert got == want, {k: (got.get(k), want.get(k)) for k in got.keys() | want.keys() if got.get(k) != want.get(k)}
        real = np.float32 if m["deck"] == "fp32_chemistry" else np.float64
        for k in want:
            integer = k in ("step", "attempt", "redo") or k.startswith(("floor_counts", "floor_totals", "floor_attempts"))
            state = k in ("start_u", "start_w", "u", "w", "stage_u", "stage_f1", "temperature")
            assert a[k].dtype == (np.int64 if integer else real if state else np.float64), (k, a[k].dtype)
        contact.counters(a["stage_net_flux_stats"], m["rule"])
        contact.added(a["stage_f1_solve"], a["redo"], m["rule"])
        ok = a["redo"] == 0
        assert ok.sum() == m["steps_accepted"] and len(ok) == m["attempts"]
        if real is np.float64:
            assert a["stage_u"][ok, 2].tobytes() == a["u"][ok].tobytes(), "an accepted attempt does not keep stage 3"
        if floors:
            assert a["floor_attempts"].tolist() == [int(ok.sum()), int((~ok).sum())]
    assert (m["label"] == "TEST ONLY") == (m["rule"] != "off" and m["closure"] == "off")
    assert m["status"].endswith("unscored") == (not m["settings"]["full"])
    print("OK     ", name, "|", m["status"], "|", m["ended"], "|", m["attempts"], "attempts |", len(files), "block(s),", len(a.files), "arrays each")


def same(one, two):
    files = [sorted(glob.glob(os.path.join(p, "run*.npz"))) for p in (one, two)]
    assert files[0] and [os.path.basename(f) for f in files[0]] == [os.path.basename(f) for f in files[1]]
    count = 0
    for f, g in zip(*files):
        a, b = np.load(f), np.load(g)
        assert a.files == b.files
        for k in a.files:
            assert a[k].tobytes() == b[k].tobytes(), k
            count += 1
    print("OK      bitwise the same:", count, "arrays")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--same"]:
        same(*sys.argv[2:4])
    elif len(sys.argv) > 1:
        for path in sys.argv[1:]:
            check(path)
    else:
        sys.exit(__doc__)
