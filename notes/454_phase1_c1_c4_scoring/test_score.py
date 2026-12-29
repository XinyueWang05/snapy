"""Tests of score.py on made-up numbers only. No file here comes from a run of a case.

usage: python -m pytest -q test_score.py          (the tests that call driver() need snapy and are skipped without it)
"""
import hashlib
import importlib.util
import itertools
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
N, SHA = 384, "f3ced0af4fbdfe593174af89bb7ae1f2b8123c47"  # the scored commit; the runs here are made up
STEPS = {0.3125: 80, 27.5: 80, 110.0: 20}
RULES = {"D": "donor", "P": "flux-recon", "B": "recon", "off": None}
FLOORS = ("nan density temperature species species_roundoff w_density w_pressure w_species forcing dry_clamp "
          "face_density face_pressure face_species species_clamp").split()


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def fake(root, case, name="", rule=None, closure="on", lower=None, g=None, wind=None, dt=None, seed=None, taken=None,
         temp=None, speed=None, floor=(), change=None, edit=None):
    """Writes a run with invented values. temp(t, z) - 348 and speed(step) are functions; floor: (row, state, floor, size)."""
    base = {"C1": (0.65, 0.0, -40.0, 0.3125, None), "C2": (0.65, 0.0, -4.0, 27.5, None),
            "C3": (0.8, -10.0, 0.0, 110.0, 1), "C4": (0.8, -10.0, -0.1, 27.5, 1)}[case]
    given = (lower, g, wind, dt, seed)
    lower, g, wind, dt, seed = (b if q is None else q for q, b in zip(given, base))
    rule = rule or ("off" if case == "C1" else "D")
    asked = STEPS[dt]
    taken = asked if taken is None else taken
    n = taken + (taken < asked)
    z = (np.arange(N) + 0.5) * 500.0
    step = np.arange(1, n + 1)
    redo = (step > taken).astype(np.int64)
    time = dt * np.minimum(step, taken).astype(float)
    a = dict(step=step, attempt=np.ones(n, np.int64), dt=np.full(n, dt), time=time, redo=redo)
    a["temperature"] = np.stack([348.0 + (temp(t, z) if temp else 0 * z) for t in time])[:, None, None]
    w = np.zeros((n, 7, 1, 1, N))
    w[:, 1, 0, 0, 7] = [-(speed(k) if speed else 1e-4) for k in step]
    a["u"], a["w"], start = np.ones((n, 7, 1, 1, N)), w, np.zeros((7, 1, 1, N))
    start[1], start[6] = wind, np.where(np.arange(N) < N // 2, lower, 0.05)
    if seed:
        start[1, 0, 0] += 5e-5 * np.cos(np.arange(N))
    a["start_w"] = start
    c, cells = np.zeros((n, 4, 14), np.int64), np.zeros((n, 14, 5))
    amount, partial = np.zeros((n, 4, 14)), np.zeros((n, 3))
    for row, state, kind, size in floor:  # one cell; scale 1, volume 1
        i = FLOORS.index(kind)
        c[row, state, i] += 1
        amount[row, state, i] += size
        cells[row, i, :3] += size
        if kind in ("density", "species", "species_roundoff", "w_species"):
            partial[row, :2] += size
    ok = redo == 0
    a.update(floor_counts=c, floor_steps=cells, floor_amounts=amount, floor_partial=partial, floor_reference=np.array([10.0, 20.0, 30.0]),
             floor_totals=np.stack([c[ok].sum(0), c[~ok].sum(0)]))
    deck = dict(geometry=dict(cells=dict(nx1=N), bounds=dict(x1min=0.0, x1max=192000.0)), forcing={"const-gravity": dict(grav1=g)},
                dynamics={"face-event-counts": True, "reconstruct": dict(vertical={})}, integration={"implicit-scheme": 0 if case == "C1" else 1})
    if closure == "on":
        deck["dynamics"]["reconstruct"]["vertical"]["consistent-temperature"] = True
    if RULES[rule]:
        deck["integration"]["vic-net-flux"] = RULES[rule]
        deck["dynamics"]["reconstruct"]["vertical"]["consistent-temperature-umin"] = 0.0
    settings = dict(case=case, rule=rule, closure=closure, lower=lower, g=g, wind=wind, dt=dt, seed=seed, full=True, on_reject="stop",
                    ends="hold", noise=5e-5, noise_kind="uniform")
    meta = dict(settings=settings, steps_asked=asked, ended="all steps taken" if taken == asked else f"rejected at step {n}, attempt 1",
                label="TEST ONLY" if rule != "off" and closure == "off" else "",
                package=dict(snapy=f"9.9.9.dev1+g{SHA[:7]}", libraries_sha256={"lib/x.so": "made up"}))
    # the hashes the drivers save: of the file the deck is taken from and of the driver
    notes, contacts = os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "454_phase1_contacts")
    meta["deck_sha256"] = sha256(os.path.join(os.path.dirname(notes), "tests", "test_consistent_temperature.py") if case == "C1"
                                 else os.path.join(contacts, "decks", case.lower() + ".yaml"))
    meta["driver_sha256"] = sha256(os.path.join(HERE, "run_c1.py") if case == "C1" else os.path.join(contacts, "run.py"))
    if case == "C1":
        meta["consistent_temperature_umin"] = 0.01
        meta["contacts_run_sha256"] = sha256(os.path.join(contacts, "run.py"))
    if edit:
        edit(a, meta, deck)
    path = os.path.join(root, name or f"{case}-{rule}-{closure}-{lower}-{g}-{wind}-{dt}-{seed}")
    os.makedirs(path)
    with open(os.path.join(path, "deck-used.yaml"), "w") as f:
        yaml.safe_dump(deck, f)
    with open(os.path.join(path, "deck-used.yaml"), "rb") as f:
        meta.setdefault("deck_used", {"deck-used.yaml": hashlib.sha256(f.read()).hexdigest()})
    np.savez(os.path.join(path, "run.npz"), **a)
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f)
    return path


def score(root, case, prototype=SHA):
    """(exit code, [outcome of each deciding row], text)"""
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "score.py"), case, str(root), "--prototype", prototype], capture_output=True, text=True)
    assert "Traceback" not in r.stderr, r.stderr
    return r.returncode, [q.split(" | ")[-1] for q in r.stdout.splitlines() if q.startswith("yes | ")], r.stdout


def last(text):
    return text.splitlines()[-1]


def drop(name):
    return lambda a, meta, deck: a.pop(name)


def at(layer, value):  # one layer off by value, at all times
    return lambda t, z: np.where(np.arange(N) == layer, value, 0.0)


# C1 ------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value, out, code", [(0.0, "PASS", 0), (0.34, "PASS", 0), (-0.36, "PARTIAL", 1), (1.74, "PARTIAL", 1), (-1.76, "FAIL", 1), (9.0, "FAIL", 1)])
def test_c1_limits(tmp_path, value, out, code):
    fake(tmp_path, "C1", temp=at(176, value))
    assert score(tmp_path, "C1")[:2] == (code, [out])


def test_c1_middle_layers(tmp_path):
    for layer, out in ((175, "PASS"), (176, "FAIL"), (207, "FAIL"), (208, "PASS")):
        fake(tmp_path / str(layer), "C1", temp=at(layer, 5.0))
        assert score(tmp_path / str(layer), "C1")[1] == [out], layer


def test_c1_one_bad_step_counts(tmp_path):
    fake(tmp_path, "C1", temp=lambda t, z: np.full(N, 2.0 * (t == 0.3125 * 3)))
    assert score(tmp_path, "C1")[1] == ["FAIL"]


@pytest.mark.parametrize("value", [0.0, 1.0, 9.0])  # each of R 21's three ranges
def test_c1_early_end_does_not_pass(tmp_path, value):
    """A2"""
    fake(tmp_path, "C1", taken=5, temp=at(176, value))
    code, outs, text = score(tmp_path, "C1")
    assert (code, outs) == (1, ["NO PASS, rejected at step 6, attempt 1"]) and "C1: NOT PASSED" in text and "PARTIAL" not in text


@pytest.mark.parametrize("value", [0.36, -1.0, 1.75])
def test_c1_partial_prints_peak_and_band(tmp_path, value):
    """R 21 with A2's limit: PARTIAL of a full-length run is not a pass, and the last line shows the peak and the band."""
    fake(tmp_path, "C1", temp=at(176, value))
    code, outs, text = score(tmp_path, "C1")
    assert (code, outs) == (1, ["PARTIAL"])
    peak = abs(348.0 + value - 348.0)
    assert text.splitlines()[-1] == (f"C1: NOT PASSED (peak |T - 348 K| {peak!r} K, in the band 0.35-1.75 K: PARTIAL is not a pass), "
                                     "0 of 1 deciding rows pass")


def early(a, meta, deck):  # ends after the accepted steps, without a rejected attempt
    n = meta["steps_asked"] // 2
    for k in a:
        if k.startswith("floor_") and k not in ("floor_totals", "floor_reference") or k in ("step", "attempt", "dt", "time", "redo", "temperature", "u", "w"):
            a[k] = a[k][:n]
    meta["ended"] = f"stopped after step {n}"


@pytest.mark.parametrize("kw, out", [
    ({"taken": 0}, "NO PASS, rejected at step 1, attempt 1"), ({"taken": 79}, "NO PASS, rejected at step 80, attempt 1"),
    ({"edit": early}, "NO PASS, stopped after step 40")])
def test_c1_partial_only_for_a_full_length_run(tmp_path, kw, out):
    """A2: with a peak in the band, a rejected or early-ended run is NOT PASSED and prints neither PARTIAL nor the band."""
    fake(tmp_path, "C1", temp=at(176, 1.0), **kw)
    code, outs, text = score(tmp_path, "C1")
    assert (code, outs) == (1, [out]) and "PARTIAL" not in text and "0.35-1.75" not in text
    assert text.splitlines()[-1] == "C1: NOT PASSED, 0 of 1 deciding rows pass"


def test_c1_limits_at_the_edges(tmp_path):
    """R 21: below 0.35 PASS, 0.35 to 1.75 PARTIAL, above 1.75 FAIL, at the edges and at the nearest numbers on either side.

    Saved temperatures near 348 K are 5.7e-14 K apart, so no saved one gives a peak of exactly 0.35 K (348.35 - 348 is
    0.35000000000002274). The comparison is therefore also tested directly, with a set peak in place of a run.
    """
    spec = importlib.util.spec_from_file_location("score", os.path.join(HERE, "score.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    key = ("off", "on", 0.65, 0.0, -40.0, 0.3125, None)
    for edge, below, above in ((0.35, "PASS", "PARTIAL"), (1.75, "PARTIAL", "FAIL")):
        for peak, want in ((np.nextafter(edge, 0), below), (edge, "PARTIAL"), (np.nextafter(edge, 9), above)):
            run = SimpleNamespace(peak=lambda cells, p=float(peak): p, blocked=lambda: "")
            one = [("run", run)]
            assert [(bool(row[0]), row[3]) for row in module.c1({key: one}, lambda k: one, {key: one})] == [(True, want)], peak
        # from files: the nearest saved temperatures below, at and above 348 K + edge
        top = 348.0 + edge
        for saved in (np.nextafter(top, 0), top, np.nextafter(top, 999)):
            peak = float(saved - 348.0)
            want = "PASS" if peak < 0.35 else "PARTIAL" if peak <= 1.75 else "FAIL"
            assert want == (below if saved < top else "PARTIAL" if saved == top else above)
            root = tmp_path / repr(float(saved))
            fake(root, "C1", temp=at(176, peak))
            code, outs, text = score(root, "C1")
            assert (code, outs) == (want != "PASS", [want]) and f"{peak!r} K;" in text


OTHER = {"rule": "D"}  # another set-up with the closure on that the script can read; not a run of the rule (R 21: key off only)


@pytest.mark.parametrize("value, out, code", [(0.0, "PASS", 0), (1.0, "PARTIAL", 1), (9.0, "FAIL", 1)])
def test_c1_closure_off_run_is_only_reported(tmp_path, value, out, code):
    """R 21: the closure-on run alone decides, whatever the closure-off run gives, also when that one is rejected or marked."""
    for name, kw in (("full", {}), ("good", {"temp": None}), ("rejected", {"taken": 5}), ("marked", {"floor": [(3, 1, "w_pressure", 1e-3)]})):
        fake(tmp_path / name, "C1", temp=at(176, value))
        alone = score(tmp_path / name, "C1")
        fake(tmp_path / name, "C1", closure="off", **{"temp": at(176, 3.508), **kw})
        got = score(tmp_path / name, "C1")
        assert got[:2] == alone[:2] == (code, [out]) and got[2].splitlines()[-1] == alone[2].splitlines()[-1], name
        row = [q for q in got[2].splitlines() if q.startswith("no | main (key off)")]
        assert len(row) == 1 and row[0].split(" | ")[-1] == {
            "rejected": "reported; NO PASS, rejected at step 6, attempt 1", "marked": "reported; MARKED"}.get(name, "reported"), name


def test_c1_second_run_cannot_make_a_pass(tmp_path):
    """No scored run: no pass. A second run that has the closure on is a second candidate; one that is refused blocks a pass."""
    fake(tmp_path / "none", "C1", closure="off")
    assert score(tmp_path / "none", "C1")[:2] == (2, ["MISSING"])
    for value, outs in ((0.0, ["PASS", "FAIL"]), (9.0, ["FAIL", "PASS"])):
        fake(tmp_path / str(value), "C1", temp=at(176, value))
        fake(tmp_path / str(value), "C1", temp=at(176, 9.0 - value), name="other", **OTHER)
        code, now, text = score(tmp_path / str(value), "C1")
        assert (code, now) == (2, outs) and "NO VERDICT (duplicate scored runs: " in last(text) and ", other)" in last(text)
    # a run of another set-up is not the scored run, whatever it gives
    fake(tmp_path / "only", "C1", temp=at(176, 9.0), **OTHER)
    code, now, text = score(tmp_path / "only", "C1")
    assert (code, now) == (2, ["MISSING", "FAIL"]) and "NO VERDICT (no scored run: rule off, closure on" in last(text)
    label = lambda a, meta, deck: meta["settings"].update(closure="off")  # recorded as closure off, but its deck has it on
    for name, kw, why in (("wind", {"wind": -4.0}, "not a set-up of the rule"), ("label", {"edit": label}, "the deck has another closure setting")):
        for value, code, out in ((0.0, 2, "PASS"), (9.0, 1, "FAIL")):
            root = tmp_path / name / str(value)
            fake(root, "C1", temp=at(176, value))
            fake(root, "C1", temp=at(176, 9.0), name="second", **kw)
            got = score(root, "C1")
            assert got[:2] == (code, [out, f"BAD INPUT: {why}"])
            assert (f"NO VERDICT (unreadable run beside a pass: second (BAD INPUT: {why}))" in last(got[2])) == (code == 2), last(got[2])


@pytest.mark.parametrize("rule", ["D", "P", "B"])
def test_c1_second_closure_on_run_with_a_face_rule_that_passes(tmp_path, rule):
    """Sihe's first test: beside a passing scored run, a second run with the closure on and face rule D that passes too."""
    scored = os.path.basename(fake(tmp_path, "C1"))
    assert score(tmp_path, "C1")[:2] == (0, ["PASS"])
    fake(tmp_path, "C1", name="second", rule=rule)
    code, outs, text = score(tmp_path, "C1")
    assert (code, outs) == (2, ["PASS", "PASS"])
    assert last(text) == ("C1: NO VERDICT (duplicate scored runs: rule off, closure on, 0.65/0.05, g 0, u -40 m/s, dt 0.3125 s: "
                          f"{scored}, second), 2 of 2 deciding rows pass")


def record(value):  # what meta.json says of the closure; DROP: nothing
    return lambda a, meta, deck: meta["settings"].pop("closure") if value is DROP else meta["settings"].update(closure=value)


def deck_key(value):
    def edit(a, meta, deck):
        vert = deck["dynamics"]["reconstruct"]["vertical"]
        vert.pop("consistent-temperature", None) if value is DROP else vert.update({"consistent-temperature": value})
    return edit


def both(*edits):
    return lambda *q: [e(*q) for e in edits]


DROP = object()
UNSHOWN = {
    "deck: key missing": deck_key(DROP), "deck: key null": deck_key(None), "deck: key not true or false": deck_key("unknown"),
    "deck: no vertical": lambda a, meta, deck: deck["dynamics"]["reconstruct"].pop("vertical"),
    "deck: vertical null": lambda a, meta, deck: deck["dynamics"]["reconstruct"].update(vertical=None),
    "deck: no reconstruct": lambda a, meta, deck: deck["dynamics"].pop("reconstruct"),
    "deck: no dynamics": lambda a, meta, deck: deck.pop("dynamics"),
    "record: missing": record(DROP), "record: empty": record(""), "record: unknown": record("unknown"),
    "record: unknown, deck: key missing": both(record("unknown"), deck_key(DROP)),
    "both missing": both(record(DROP), deck_key(DROP)), "record: off, deck: key null": both(record("off"), deck_key(None)),
    "record: off, deck: no vertical": both(record("off"), lambda a, meta, deck: deck["dynamics"]["reconstruct"].pop("vertical"))}


@pytest.mark.parametrize("rule", ["off", "D"])
@pytest.mark.parametrize("how", UNSHOWN)
def test_c1_second_run_that_does_not_show_its_closure_state(tmp_path, how, rule):
    """Sihe's second test: an otherwise readable second run whose files do not show if the closure is on. It has no row that decides."""
    for value, code, out in ((0.0, 2, "PASS"), (9.0, 1, "FAIL")):
        root = tmp_path / out
        fake(root, "C1", temp=at(176, value))
        assert score(root, "C1")[:2] == (value > 0, [out])
        fake(root, "C1", name="second", rule=rule, edit=UNSHOWN[how])
        got = score(root, "C1")
        assert got[:2] == (code, [out]) and "  second: BAD INPUT, closure state not shown: " in got[2] and len(table(got[2])) == 1
        assert last(got[2]) == ("C1: NO VERDICT (unreadable run beside a pass: second), 1 of 1 deciding rows pass; could not be read: second" if code == 2
                                else "C1: NOT PASSED, 0 of 1 deciding rows pass; could not be read: second")


@pytest.mark.parametrize("how", UNSHOWN)
def test_c1_only_run_does_not_show_its_closure_state(tmp_path, how):
    fake(tmp_path, "C1", name="only", edit=UNSHOWN[how])
    code, outs, text = score(tmp_path, "C1")
    assert (code, outs) == (2, ["MISSING"]) and "C1: NO VERDICT (no scored run: " in last(text) and last(text).endswith("could not be read: only")


@pytest.mark.parametrize("case", ["C2", "C3", "C4"])
@pytest.mark.parametrize("how", ["deck: key missing", "record: unknown"])
def test_run_that_does_not_show_its_closure_state_blocks_a_pass(tmp_path, case, how):
    """C2 to C4: it cannot be told which run it is, as with a meta.json that cannot be read."""
    line(tmp_path, case)
    outs = score(tmp_path, case)[1]
    fake(tmp_path, case, name="second", rule="P", edit=UNSHOWN[how])
    code, now, text = score(tmp_path, case)
    assert (code, now) == (2, outs) and f"{case}: NO VERDICT (unreadable run beside a pass: second), " in last(text)


@pytest.mark.parametrize("gate", [0.0, 0.02, None])
def test_c1_gate(tmp_path, gate):
    """A3: the value read back is the default; a record without it or with another value is not used."""
    fake(tmp_path / "ok", "C1")
    code, _, text = score(tmp_path / "ok", "C1")
    assert code == 0 and "gate 0.01 m/s, read back" in text
    fake(tmp_path / "bad", "C1", edit=lambda a, meta, deck: meta.update(consistent_temperature_umin=gate))
    code, outs, _ = score(tmp_path / "bad", "C1")
    assert code == 2 and outs[0].startswith(f"BAD INPUT: the gate read back from the loaded options is {gate}")


# C2 ------------------------------------------------------------------------------------------------------------------
def c2(root, **first):
    fake(root, "C2", **first)
    fake(root, "C2", dt=110.0)


def test_c2_pass_and_reported_runs(tmp_path):
    c2(tmp_path)
    fake(tmp_path, "C2", closure="off", temp=at(150, 50.0))
    fake(tmp_path, "C2", wind=-40.0, taken=0)
    fake(tmp_path, "C2", rule="P", temp=at(190, 50.0))
    code, outs, text = score(tmp_path, "C2")
    assert (code, outs) == (0, ["PASS", "PASS"]), text
    assert "reported; NO PASS, rejected at step 1" in text and "reported, TEST ONLY" in text


def test_c2_fail_and_both_steps_needed(tmp_path):
    c2(tmp_path, temp=at(180, 1.0))  # not below 1 K
    assert score(tmp_path, "C2")[:2] == (1, ["FAIL", "PASS"])
    fake(tmp_path / "one", "C2")
    assert score(tmp_path / "one", "C2")[:2] == (2, ["PASS", "MISSING"])


def test_c2_window_moves(tmp_path):
    inside = lambda t, z: np.where(abs(z - (96000 - 4 * t)) <= 8000, 0.0, 9.0)
    c2(tmp_path, temp=inside)
    assert score(tmp_path, "C2")[1] == ["PASS", "PASS"]
    still = lambda t, z: np.where(abs(z - 96000) <= 8000, 0.0, 9.0)
    c2(tmp_path / "still", temp=still)
    assert score(tmp_path / "still", "C2")[1] == ["FAIL", "PASS"]


def test_c2_layer_at_exactly_8_km_counts(tmp_path):
    """A1"""
    edge = lambda t, z: np.where(abs(z - (96000 - 4 * t)) == 8000, 9.0, 0.0)
    c2(tmp_path / "at", temp=edge)
    assert score(tmp_path / "at", "C2")[:2] == (1, ["FAIL", "PASS"])
    beyond = lambda t, z: np.where(abs(z - (96000 - 4 * t)) > 8000, 9.0, 0.0)
    c2(tmp_path / "beyond", temp=beyond)
    assert score(tmp_path / "beyond", "C2")[:2] == (0, ["PASS", "PASS"])


@pytest.mark.parametrize("case", ["C2", "C4"])
def test_closure_off_run_must_be_there_to_post(tmp_path, case):
    """A5: one closure-off run for each deciding run. The verdict stays, the last line says it may not be posted."""
    last = lambda: score(tmp_path, case)[2].splitlines()[-1]
    fake(tmp_path, case)
    fake(tmp_path, case, dt=110.0)
    assert "PASSED" in last() and "NOT TO BE POSTED" in last() and "dt 27.5 s" in last() and "dt 110 s" in last()
    fake(tmp_path, case, closure="off", temp=at(5, 99.0))
    assert "NOT TO BE POSTED" in last() and "dt 27.5 s" not in last() and "dt 110 s" in last()
    path = fake(tmp_path, case, closure="off", dt=110.0, taken=3)  # rejected: it is there and reported
    assert last() == f"{case}: PASSED, 2 of 2 deciding rows pass"
    os.remove(os.path.join(path, "run.npz"))  # there, but it cannot be read: no verdict
    assert f"{case}: NO VERDICT (unreadable run beside a pass: " in last() and "NOT TO BE POSTED" in last() and "dt 110 s" in last()
    for file in os.listdir(path):
        os.remove(os.path.join(path, file))
    os.rmdir(path)
    assert f"{case}: PASSED" in last() and "NOT TO BE POSTED" in last()  # missing again: the verdict stays
    for name in ("one", "two"):  # not scored, so no duplicate scored runs; but it is not clear which one is to be shown
        fake(tmp_path, case, name, closure="off", dt=110.0)
    assert f"{case}: NO VERDICT (duplicate closure-off runs: " in last() and "NOT TO BE POSTED" in last() and "(more than one run)" in last()


# C3 ------------------------------------------------------------------------------------------------------------------
GROW = lambda rate: lambda k: 1e-3 * rate**k


def c3(root, on={}, off={}):
    """All 24 runs; the first case (0.8, -10, seed 1) takes the given values."""
    for low in (0.8, 0.9):
        for g in (-10.0, -1e-6):
            for seed in (1, 2, 3):
                first = (low, g, seed) == (0.8, -10.0, 1)
                for arm, kw in (("on", on), ("off", off)):
                    fake(root, "C3", closure=arm, lower=low, g=g, seed=seed, **({"temp": at(9, 0.5), "speed": GROW(1.1), **(kw if first else {})}))


def first(outs):  # deciding rows: contact, gravity (-1e-6, -10), seed
    assert len(outs) == 12 and all(q == "PASS" for i, q in enumerate(outs) if i != 3)
    return outs[3]


@pytest.mark.parametrize("on, off, out", [
    ({}, {}, "PASS"),
    ({"temp": at(9, 0.5049)}, {}, "PASS"), ({"temp": at(9, 0.5051)}, {}, "FAIL"),
    ({"speed": GROW(1.110)}, {}, "PASS"), ({"speed": GROW(1.112)}, {}, "FAIL"),
    # guard: below 1e-6 m/s after steps 15 to 20, and no larger after 20 than after 10
    ({"speed": lambda k: 9e-7}, {"speed": lambda k: 1e-3 * 0.5**k}, "PASS"),
    ({"speed": lambda k: 1.1e-6 if k == 15 else 9e-7}, {"speed": lambda k: 1e-3 * 0.5**k}, "FAIL"),
    ({"speed": lambda k: 9e-7 if k > 10 else 8e-7}, {"speed": lambda k: 1e-3 * 0.5**k}, "FAIL"),
    # w0 = 1e-9 is a lower limit: noise below it does not grow
    ({"speed": lambda k: 1e-12 * 1.3**k}, {"speed": lambda k: 1e-12}, "PASS"),
    # the guard does not excuse the peak
    ({"speed": lambda k: 1e-8, "temp": at(9, 0.6)}, {}, "FAIL"),
    ({"taken": 12}, {}, "NO PASS, closure-on arm rejected at step 13, attempt 1"),
    ({}, {"taken": 12}, "not scorable, closure-off arm rejected at step 13")])
def test_c3(tmp_path, on, off, out):
    c3(tmp_path, on, off)
    code, outs, text = score(tmp_path, "C3")
    assert first(outs) == out and code == (out != "PASS"), text


def test_c3_speed_is_over_the_whole_column(tmp_path):
    """G1: growth in one layer only, at either end of the column, fails the case."""
    for layer in (0, 383):
        def edit(a, meta, deck):
            a["w"][:, 1, 0, 0, layer] = [1e-2 * 1.2**k for k in a["step"]]
        c3(tmp_path / str(layer), on={"edit": edit})
        code, outs, text = score(tmp_path / str(layer), "C3")
        assert first(outs) == "FAIL" and code == 1, layer
        assert "added reading, not rule text: max |w| is taken over the whole column" in text


def test_c3_floor_in_either_arm(tmp_path):
    for arm in ("on", "off"):
        c3(tmp_path / arm, **{arm: {"floor": [(4, 1, "w_pressure", 1e-3)]}})
        assert first(score(tmp_path / arm, "C3")[1]) == f"MARKED (closure {arm})"


# C4 ------------------------------------------------------------------------------------------------------------------
def test_c4(tmp_path):
    for name, layer, value, want in (("pass", 0, 0.99, (0, ["PASS", "PASS"])), ("fail", 383, -1.01, (1, ["FAIL", "PASS"]))):
        fake(tmp_path / name, "C4", temp=at(layer, value))
        fake(tmp_path / name, "C4", dt=110.0)
        fake(tmp_path / name, "C4", closure="off", temp=at(5, 99.0))  # reported, does not decide
        assert score(tmp_path / name, "C4")[:2] == want


def test_c4_both_step_lengths(tmp_path):
    """G2: a miss at either step length is enough."""
    for bad, want in ((27.5, ["FAIL", "PASS"]), (110.0, ["PASS", "FAIL"])):
        for dt in (27.5, 110.0):
            fake(tmp_path / str(bad), "C4", dt=dt, temp=at(100, 1.5 * (dt == bad)))
        code, outs, text = score(tmp_path / str(bad), "C4")
        assert (code, outs) == (1, want) and "added reading, not rule text: the limit must hold at both step lengths" in text


def test_c4_rejected_does_not_pass(tmp_path):
    fake(tmp_path, "C4", taken=79)
    fake(tmp_path, "C4", dt=110.0)
    assert score(tmp_path, "C4")[:2] == (1, ["NO PASS, rejected at step 80, attempt 1", "PASS"])


# floors and bad input, all four cases --------------------------------------------------------------------------------------
def one(root, case, **kw):
    """The case with one changed run; returns that run's outcome and the exit code."""
    if case == "C3":
        c3(root, on=kw)
        code, outs, text = score(root, case)
        return first(outs), code, text
    fake(root, case, **kw)
    if case != "C1":
        fake(root, case, dt=110.0)
    code, outs, text = score(root, case)
    return outs[0], code, text


CASES = ("C1", "C2", "C3", "C4")


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("floor, marked", [
    ([(3, 1, "w_pressure", 1e-3)], True),  # stage 1 of an accepted step (R 51)
    ([(3, 2, "face_density", 1e-3)], True),
    ([(3, 3, "species_roundoff", 9e-14)], False),  # F3
    ([(3, 1, "species_roundoff", 6e-14), (3, 2, "w_species", 6e-14)], True),  # one type, summed over the stages (R 54, 61)
    ([(3, 1, "face_species", 6e-14), (3, 2, "w_species", 6e-14)], False),  # two types, not summed (R 61)
    ([(3, 1, "dry_clamp", 1e-20)], True), ([(3, 1, "species_clamp", 1e-20)], True), ([(3, 0, "nan", 0.0)], True),  # never exempt (R 60)
    ([(3, 3, "species", 5e-14), (4, 0, "species", 0.0)], False),  # shown again in the next input (R 60)
    ([(4, 0, "species", 0.0)], True)])  # a size of zero with nothing before it is no size
def test_floors(tmp_path, case, floor, marked):
    out, code, text = one(tmp_path, case, floor=floor)
    assert out.startswith("MARKED") == marked and code == marked and (marked or out == "PASS"), text


def test_floor_run_total_and_no_scale(tmp_path):
    def total(a, meta, deck):
        a["floor_reference"][0] = 1e-3  # 5e-14 / 1e-3 is above 1e-13 x 80
    def scale(a, meta, deck):
        a["floor_partial"][3, 2] = 1  # a cell whose density is no scale (R 55)
    for name, edit in (("total", total), ("scale", scale)):
        assert one(tmp_path / name, "C1", floor=[(3, 3, "species", 5e-14)], edit=edit)[0] == "MARKED"


COL = {name: i for i, name in enumerate(FLOORS)}
KINDS = ("density", "species", "species_roundoff", "w_species", "w_density", "w_pressure", "face_density", "face_pressure", "face_species")


def cells(*changes):
    """Sets entries of the arrays: (array, index, value)."""
    def edit(a, meta, deck):
        for key, index, value in changes:
            a[key][index] = value
    return edit


@pytest.mark.parametrize("kind", KINDS)
def test_floor_of_round_off_size_is_exempt(tmp_path, kind):
    """R 53-61: a complete record, up to the limit; also when the next step's input shows the floor again, with no new size."""
    fake(tmp_path / "at", "C1", floor=[(3, 1, kind, 1e-13)])
    fake(tmp_path / "again", "C1", floor=[(3, 3, kind, 5e-14), (4, 0, kind, 0.0)])
    for name in ("at", "again"):
        code, outs, text = score(tmp_path / name, "C1")
        assert (code, outs) == (0, ["PASS"]) and "floors that mark (cells by state): none" in text, text
    fake(tmp_path / "above", "C1", floor=[(3, 1, kind, 1.01e-13)])
    assert score(tmp_path / "above", "C1")[:2] == (1, ["MARKED"])


@pytest.mark.parametrize("kind", KINDS)
def test_floor_not_recorded_flag_marks(tmp_path, kind):
    """R 53: the floor's own row of floor_steps says not recorded (-1 cells, infinite size), whatever floor_partial says."""
    i = COL[kind]
    for name, edit in (("as saved", cells(("floor_steps", (3, i, slice(0, 3)), np.inf), ("floor_steps", (3, i, slice(3, 5)), -1.0))),
                       ("flag only", cells(("floor_steps", (3, i, slice(3, 5)), -1.0))),
                       ("no size", cells(("floor_steps", (3, i, slice(0, 3)), 0.0))),
                       ("no table", drop("floor_steps"))):
        fake(tmp_path / name, "C1", floor=[(3, 1, kind, 5e-14)], edit=edit)
        assert score(tmp_path / name, "C1")[:2] == (1, ["MARKED"]), name


@pytest.mark.parametrize("value", [np.inf, np.nan, 0.0, -1.0])
def test_floor_reference_must_be_a_size(tmp_path, value):
    """R 57: no run total without a positive, finite initial mass or pressure x volume. R 56: faces have no run total."""
    for kind in KINDS:
        fake(tmp_path / kind, "C1", floor=[(3, 1, kind, 5e-14)], edit=cells(("floor_reference", slice(None), value)))
        face = kind.startswith("face")
        assert score(tmp_path / kind, "C1")[:2] == ((0, ["PASS"]) if face else (1, ["MARKED"])), kind


@pytest.mark.parametrize("value", [0.0, -5e-14, np.nan])
def test_floor_that_acted_has_an_amount(tmp_path, value):
    """R 57: a counted floor whose amount is zero or negative has no size, also if another floor or step has one."""
    for kind in KINDS[:6]:
        for name, more in (("alone", []), ("other step", [(9, 1, kind, 5e-14)]), ("other floor", [(3, 1, "species" if kind != "species" else "density", 1e-14)])):
            root = tmp_path / kind / name
            fake(root, "C1", floor=[(3, 1, kind, 5e-14), *more], edit=cells(("floor_amounts", (3, 1, COL[kind]), value)))
            assert score(root, "C1")[:2] == (1, ["MARKED"]), (kind, name)


@pytest.mark.parametrize("case", ("C2", "C3", "C4"))
def test_incomplete_floor_record_marks_every_case(tmp_path, case):
    i = COL["species"]
    for name, edit in (("flag", cells(("floor_steps", (3, i, slice(3, 5)), -1.0))), ("reference", cells(("floor_reference", 0, np.inf))),
                       ("amount", cells(("floor_amounts", (3, 1, i), 0.0)))):
        out, code, _ = one(tmp_path / name, case, floor=[(3, 1, "species", 5e-14)], edit=edit)
        assert out.startswith("MARKED") and code == 1, name


def test_floor_in_rejected_attempt_does_not_mark(tmp_path):
    out, _, text = one(tmp_path, "C4", taken=9, floor=[(9, 1, "density", 1.0)])
    assert out == "NO PASS, rejected at step 10, attempt 1" and "in the rejected attempt: {'density': {'stage 1': 1}}" in text


@pytest.mark.parametrize("case", CASES)
def test_floors_not_recorded(tmp_path, case):
    def no_key(a, meta, deck):
        del deck["dynamics"]["face-event-counts"]
    for name, edit in (("array", drop("floor_counts")), ("key", no_key)):
        out, code, _ = one(tmp_path / name, case, edit=edit)
        assert out.startswith("FLOORS NOT RECORDED") and code == 1


def put(where, key, value):
    def edit(a, meta, deck):
        {"meta": meta, "settings": meta["settings"], "package": meta["package"], "arrays": a, "dynamics": deck["dynamics"], "integration": deck["integration"]}[where][key] = value
    return edit


def spoil(key, value, row=2):
    def edit(a, meta, deck):
        a[key][row][..., 0, 5] = value  # layer 5: outside C1's middle layers and C2's window
    return edit


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("key, value", [("temperature", np.nan), ("temperature", np.inf), ("w", np.nan), ("u", -np.inf)])
def test_not_finite_does_not_pass(tmp_path, case, key, value):
    """A6: a value that the run produced, in any layer, is a result and not a damaged file."""
    out, code, text = one(tmp_path, case, edit=spoil(key, value))
    assert out == ("NO PASS, closure-on arm not finite at step 3" if case == "C3" else "NO PASS, not finite at step 3") and code == 1
    assert f"{case}: NOT PASSED" in text and "BAD INPUT" not in text


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("edit", [None, spoil("temperature", np.nan)])
def test_floored_not_finite_is_marked(tmp_path, case, edit):
    """G3a, R 51 and 60: the nan floor in an accepted step, with the saved state finite again or not."""
    out, code, text = one(tmp_path, case, floor=[(2, 1, "nan", np.inf)], edit=edit)
    assert out == ("MARKED (closure on)" if case == "C3" else "MARKED") and code == 1 and f"{case}: NOT PASSED" in text


def test_c3_closure_off_arm_not_finite(tmp_path):
    """G3b, and G3a and A6 in the closure-off arm."""
    bad = spoil("w", np.nan)
    for name, off, want in (
            ("no floor", {"edit": bad}, "not scorable, closure-off arm not finite at step 3"),
            ("floor", {"edit": bad, "floor": [(2, 1, "nan", np.inf)]}, "MARKED (closure off)"),
            ("other step", {"edit": bad, "floor": [(9, 1, "nan", np.inf)]}, "MARKED (closure off); not scorable, closure-off arm not finite at step 3"),
            ("exempt floor", {"edit": bad, "floor": [(2, 1, "species", 1e-14)]}, "not scorable, closure-off arm not finite at step 3"),
            ("exempt floor, mark elsewhere", {"edit": bad, "floor": [(2, 1, "species", 1e-14), (9, 1, "nan", np.inf)]}, "MARKED (closure off); not scorable, closure-off arm not finite at step 3"),
            ("rejected attempt", {"taken": 2, "edit": bad}, "not scorable, closure-off arm rejected at step 3")):
        c3(tmp_path / name, off=off)
        code, outs, text = score(tmp_path / name, "C3")
        assert first(outs) == want and code == 1 and "C3: NOT PASSED" in text, name


def test_scored_commit(tmp_path):
    """A4: only f3ced0af is scored; aa1c538a is for the deck load check."""
    other = "aa1c538a1d41b20fee32dccfce22d96be6c023c1"
    fake(tmp_path / "a", "C1", edit=lambda a, meta, deck: meta["package"].update(snapy=f"9.9.9.dev1+g{other[:8]}"))
    code, outs, _ = score(tmp_path / "a", "C1")
    assert code == 2 and "is not a clean build of f3ced0af" in outs[0]
    assert score(tmp_path / "a", "C1", other) == (2, [], "")  # refused, nothing scored
    r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "score.py"), "C1", str(tmp_path)], capture_output=True, text=True)
    assert f"prototype {SHA}" in r.stdout


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("edit, why", [
    (drop("temperature"), "temperature is missing"), (drop("w"), "w is missing"), (drop("u"), "u is missing"),
    (put("arrays", "temperature", np.zeros((3, 1, 1, N))), "shape"),
    (put("arrays", "floor_totals", np.ones((2, 4, 14), np.int64)), "floor counts"),
    (put("settings", "full", False), "not a full-length run"), (put("settings", "on_reject", "halve"), "Q5"),
    (put("package", "snapy", "9.9.9+gfffffff"), "not a clean build"), (put("package", "snapy", f"9.9.9+g{SHA[:7]}.d20261228"), "not a clean build"),
    (put("dynamics", "acoustic-filter", True), "R 16"), (put("integration", "vic-cancel-counterflow", True), "R 39"),
    (put("meta", "deck_used", {"deck-used.yaml": "0"}), "not the recorded one"), (put("meta", "label", "TEST ONLY"), "label")])
def test_bad_input(tmp_path, case, edit, why):
    out, code, _ = one(tmp_path, case, edit=edit)
    assert out.startswith("BAD INPUT") and why in out and code == 2


@pytest.mark.parametrize("case", CASES)
def test_missing_and_broken_files(tmp_path, case):
    assert score(tmp_path, case)[0] == 2  # no run at all
    path = fake(tmp_path, case)
    with open(os.path.join(path, "run.npz"), "wb") as f:
        f.write(b"not an archive")
    code, outs, text = score(tmp_path, case)
    assert code == 2 and "BAD INPUT" in text
    os.remove(os.path.join(path, "meta.json"))
    assert score(tmp_path, case)[0] == 2


def passing(root, case):
    """The runs of a passing line, closure-off runs included."""
    if case == "C3":
        c3(root)
    elif case == "C1":
        fake(root, case)
    else:
        for closure in ("on", "off"):
            for dt in (27.5, 110.0):
                fake(root, case, closure=closure, dt=dt)


def text_file(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


@pytest.mark.parametrize("case", CASES)
def test_unreadable_run_blocks_a_pass(tmp_path, case):
    """A directory whose meta.json cannot be read may hold any run: no pass beside it, exit 2, and the last line names it."""
    passing(tmp_path, case)
    code, outs, text = score(tmp_path, case)
    good = text.splitlines()[-1]
    assert code == 0 and f"{case}: PASSED" in good
    meta = tmp_path / "second" / "meta.json"
    for broken in ("{", "", "[]", "{}", "null", "5", '"text"', '{"settings": null}', '{"settings": []}', '{"settings": "case"}', '{"settings": {}}', None):
        os.remove(meta) if broken is None else text_file(meta, broken)
        code, now, text = score(tmp_path, case)
        assert code == 2 and now == outs and "PASSED" not in text and "second: BAD INPUT, meta.json" in text, broken
        assert last(text) == good.replace("PASSED", "NO VERDICT (unreadable run beside a pass: second)") + "; could not be read: second"
    os.rmdir(tmp_path / "second")
    os.symlink(tmp_path / "gone", tmp_path / "second")  # a link that leads nowhere
    assert score(tmp_path, case)[0] == 2
    os.remove(tmp_path / "second")
    assert score(tmp_path, case)[0] == 0


@pytest.mark.parametrize("case", CASES)
def test_unreadable_run_does_not_hide_a_failure(tmp_path, case):
    if case == "C3":
        c3(tmp_path, on={"temp": at(9, 9.0)})
    else:
        fake(tmp_path, case, temp=at(190, 9.0))
    text_file(tmp_path / "second" / "meta.json", "{")
    code, outs, text = score(tmp_path, case)
    assert code == 1 and "FAIL" in outs and f"{case}: NOT PASSED" in text and text.splitlines()[-1].endswith("could not be read: second")


@pytest.mark.parametrize("case, run", [("C2", {"wind": -40.0}), ("C2", {"rule": "P"}), ("C3", {"rule": "B"}), ("C4", {"rule": "off", "closure": "off"})])
def test_reported_run_that_cannot_be_read_blocks_a_pass(tmp_path, case, run):
    """The same for a run that decides nothing, when its arrays or its deck cannot be read."""
    passing(tmp_path, case)
    path = fake(tmp_path, case, **run)
    if case == "C3":  # reported in pairs
        fake(tmp_path, case, **run, closure="off")
    assert score(tmp_path, case)[0] == 0
    name = os.path.basename(path)
    for file, text in (("run.npz", ""), ("run.npz", "not an archive"), ("run.npz", None), ("deck-used.yaml", None)):
        file = os.path.join(path, file)
        os.remove(file) if text is None else text_file(file, text)
        code, outs, text = score(tmp_path, case)
        assert code == 2 and set(outs) == {"PASS"} and f"{case}: NO VERDICT" in text and text.splitlines()[-1].endswith(f"could not be read: {name}")


@pytest.mark.parametrize("case", ["C2", "C4"])
@pytest.mark.parametrize("file, content", [("run.npz", None), ("run.npz", "not an archive"), ("deck-used.yaml", None)])
def test_closure_off_run_that_cannot_be_read_blocks_a_pass(tmp_path, case, file, content):
    """No exception for A5's closure-off runs: NO VERDICT, exit 2, beside a pass; a failure stays NOT PASSED, exit 1."""
    for bad in (False, True):
        root = tmp_path / str(bad)
        fake(root, case, temp=at(190, 9.0 * bad))
        for closure, dt in (("on", 110.0), ("off", 27.5), ("off", 110.0)):
            path = fake(root, case, closure=closure, dt=dt)
        assert score(root, case)[0] == bad
        file_path, name = os.path.join(path, file), os.path.basename(path)
        os.remove(file_path) if content is None else text_file(file_path, content)
        code, outs, text = score(root, case)
        assert code == (1 if bad else 2) and outs == ["FAIL" if bad else "PASS", "PASS"]
        assert f"{case}: " + ("NOT PASSED" if bad else f"NO VERDICT (unreadable run beside a pass: {name})") in last(text)
        assert "NOT TO BE POSTED" in last(text) and last(text).endswith(f"could not be read: {name}")


REFUSED = {
    "not the recorded one": put("meta", "deck_used", {"deck-used.yaml": "0"}), "not a full-length run": put("settings", "full", False),
    "TEST ONLY label is wrong": put("meta", "label", ""), "another closure setting": deck_key(True), "deck_sha256": put("meta", "deck_sha256", "0" * 64)}


@pytest.mark.parametrize("case", ["C2", "C4"])
@pytest.mark.parametrize("dt", [27.5, 110.0])
@pytest.mark.parametrize("why", REFUSED)
def test_closure_off_run_that_is_refused_blocks_a_pass(tmp_path, case, dt, why):
    """In place of the closure-off run, or as a second one: NO VERDICT, exit 2, beside a pass; a failure stays NOT PASSED, exit 1."""
    for bad in (False, True):
        for second in (False, True):
            root = tmp_path / f"{bad}{second}"
            line(root, case, bad=bad)
            if not second:
                shutil.rmtree([root / q for q in os.listdir(root) if "-off-" in q and f"-{dt}-" in q][0])
            fake(root, case, name="odd", closure="off", dt=dt, edit=REFUSED[why])
            code, outs, text = score(root, case)
            assert code == (1 if bad else 2) and outs == ["FAIL" if bad else "PASS", "PASS"] and (bad or why in last(text))
            assert last(text).startswith(f"{case}: NOT PASSED, " if bad else f"{case}: NO VERDICT (unreadable run beside a pass: odd (BAD INPUT: ")
            assert "NOT TO BE POSTED" in last(text) and "duplicate" not in last(text)


@pytest.mark.parametrize("case", ["C2", "C4"])
@pytest.mark.parametrize("dt", [27.5, 110.0])
@pytest.mark.parametrize("value", [0.0, 9.0])
def test_closure_off_run_that_is_there_twice_blocks_a_pass(tmp_path, case, dt, value):
    """Whatever the closure-off runs give."""
    for bad in (False, True):
        root = tmp_path / str(bad)
        line(root, case, bad=bad)
        name = [q for q in os.listdir(root) if "-off-" in q and f"-{dt}-" in q][0]
        assert score(root, case)[0] == bad
        fake(root, case, name="again", closure="off", dt=dt, temp=at(190, value))
        code, outs, text = score(root, case)
        assert code == (1 if bad else 2) and outs == ["FAIL" if bad else "PASS", "PASS"] and "NOT TO BE POSTED" in last(text)
        assert last(text).startswith(f"{case}: NOT PASSED, " if bad else f"{case}: NO VERDICT (duplicate closure-off runs: rule D, closure off, ")
        assert bad or f": {name}, again), 2 of 2 deciding rows pass; " in last(text)


@pytest.mark.parametrize("case", ["C2", "C4"])
def test_closure_off_run_that_is_missing_keeps_the_verdict(tmp_path, case):
    for bad in (False, True):
        for gone in ((27.5,), (110.0,), (27.5, 110.0)):
            root = tmp_path / f"{bad}{gone}"
            line(root, case, bad=bad)
            for dt in gone:
                shutil.rmtree([root / q for q in os.listdir(root) if "-off-" in q and f"-{dt}-" in q][0])
            code, _, text = score(root, case)
            assert code == bad and last(text).startswith(f"{case}: {'NOT ' * bad}PASSED, ") and "NOT TO BE POSTED" in last(text)


@pytest.mark.parametrize("case", ["C2", "C4"])
def test_other_reported_runs_twice_or_refused_do_not_touch_the_verdict(tmp_path, case):
    """Intact ones do not. A refused one blocks a pass: its record cannot be trusted to say which run it is."""
    line(tmp_path, case)
    for name, kw in (("p1", {"rule": "P"}), ("p2", {"rule": "P"}), ("m1", {"rule": "off"}), ("m2", {"rule": "off"})):
        fake(tmp_path, case, name, closure="off", **kw)
    assert score(tmp_path, case)[0] == 0
    fake(tmp_path, case, "bad", closure="off", rule="B", edit=put("settings", "full", False))
    code, _, text = score(tmp_path, case)
    assert code == 2 and last(text) == f"{case}: NO VERDICT (unreadable run beside a pass: bad (BAD INPUT: not a full-length run)), 2 of 2 deciding rows pass"


ARM, SETUP = "the deck is another arm", "not a set-up of the rule"
MISLABEL = [  # each passed beside a pass before. A record that says another row that decides was blocked already
    ("C2", "rule", "P", ARM), ("C2", "rule", "B", ARM), ("C2", "wind", -40.0, "the start has another wind or noise"), ("C2", "dt", 55.0, SETUP), ("C2", "g", -10.0, SETUP),
    ("C3", "rule", "P", ARM), ("C3", "rule", "B", ARM), ("C3", "wind", -40.0, SETUP), ("C3", "dt", 27.5, SETUP), ("C3", "g", 0.0, SETUP),
    ("C4", "rule", "P", ARM), ("C4", "rule", "B", ARM), ("C4", "wind", -40.0, SETUP), ("C4", "dt", 55.0, SETUP), ("C4", "g", 0.0, SETUP)]


@pytest.mark.parametrize("case, field, value, why", MISLABEL)
def test_mislabelled_run_that_decides_blocks_a_pass(tmp_path, case, field, value, why):
    """The files of a failing run that decides, with a record that says a run which is only reported, or none of the rule."""
    line(tmp_path, case)
    code, outs, text = score(tmp_path, case)
    good = last(text)
    assert code == 0 and set(outs) == {"PASS"}
    first_run(tmp_path, case, name="second", bad=True, edit=put("settings", field, value))
    code, now, text = score(tmp_path, case)
    assert (code, now) == (2, outs)
    assert last(text) == good.replace("PASSED", f"NO VERDICT (unreadable run beside a pass: second (BAD INPUT: {why}))")


@pytest.mark.parametrize("case, field, value, why", MISLABEL)
def test_mislabelled_run_beside_a_failure_stays_not_passed(tmp_path, case, field, value, why):
    line(tmp_path, case, bad=True)
    before = score(tmp_path, case)
    first_run(tmp_path, case, name="second", bad=True, edit=put("settings", field, value))
    code, outs, text = score(tmp_path, case)
    assert code == before[0] == 1 and outs == before[1] and last(text) == last(before[2]) and last(text).startswith(f"{case}: NOT PASSED, ")


NAN, INF = float("nan"), float("inf")
WRONG = {**{k: [None, 5, True, ["D"], {"a": 1}] for k in ("case", "rule", "closure")},
         **{k: [None, "text", True, False, [0.0], {"a": 1}, NAN, INF, -INF] for k in ("lower", "g", "wind", "dt")},
         "seed": [None, "1", True, 1.0, [1], {"a": 1}, NAN]}


def rewrite(path, edit):
    """Changes the record of a run that is there. edit(settings, meta)"""
    with open(os.path.join(path, "meta.json")) as f:
        meta = json.load(f)
    edit(meta["settings"], meta)
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("field", WRONG)
def test_field_that_is_null_or_of_the_wrong_type(tmp_path, case, field):
    """A failing run that decides, with a record that cannot say which run it is: refused, with the folder and the reason in the last line."""
    for bad in (False, True):
        root = tmp_path / str(bad)
        line(root, case, bad=bad)
        code, outs, text = score(root, case)
        good = last(text)
        assert code == bad
        path = first_run(root, case, name="second", bad=True)
        with open(os.path.join(path, "meta.json")) as f:
            own = json.load(f)["settings"][field]
        for value in WRONG[field] + ([str(own)] if field in ("lower", "g", "wind", "dt") else []):
            if field == "seed" and value is None and case in ("C1", "C2"):
                continue  # what the drivers write
            rewrite(path, lambda s, meta: s.update({field: value}))
            code, now, text = score(root, case)
            why = f"second (BAD INPUT: {field} is {json.dumps(value)}, not "
            assert (code, now) == (1 if bad else 2, outs) and last(text).count("second") == 1, value
            assert last(text).startswith(good + "; refused: " + why if bad else f"{case}: NO VERDICT (unreadable run beside a pass: {why}"), value


@pytest.mark.parametrize("case", CASES)
def test_case_of_the_wrong_type_is_refused_whatever_else_the_record_says(tmp_path, case):
    """Also with another deck hash and with the marks of a smoke run. An unknown name that is a string is another case, as before."""
    line(tmp_path, case)
    good = last(score(tmp_path, case)[2])
    path = first_run(tmp_path, case, name="second", bad=True)
    for value in (None, 5, ["SMOKE"]):
        for deck in (None, "0" * 64):
            def edit(s, meta):
                s.update(case=value, full=False)
                meta["deck_sha256"] = deck or meta["deck_sha256"]
            rewrite(path, edit)
            code, _, text = score(tmp_path, case)
            assert code == 2 and f"beside a pass: second (BAD INPUT: case is {json.dumps(value)}, not a string))" in last(text)
    rewrite(path, lambda s, meta: s.update(case="XX"))
    code, _, text = score(tmp_path, case)
    assert code == 0 and last(text) == good and "second: case XX, not read" in text


@pytest.mark.parametrize("case", CASES)
def test_only_run_with_a_field_of_the_wrong_type(tmp_path, case):
    """No scored run; the run is named all the same. False is not 0 and True is not 1."""
    for field, value in (("rule", None), {"C1": ("g", False), "C2": ("g", False), "C3": ("wind", False), "C4": ("seed", True)}[case]):
        root = tmp_path / field
        first_run(root, case, name="only", edit=put("settings", field, value))
        code, outs, text = score(root, case)
        assert code == 2 and set(outs) == {"MISSING"} and f"{case}: NO VERDICT (no scored run: " in last(text)
        assert f"; refused: only (BAD INPUT: {field} is {json.dumps(value)}, not " in last(text)


@pytest.mark.parametrize("case", CASES)
def test_record_with_a_field_missing_or_text_that_cannot_be_printed(tmp_path, case):
    """Neither stops the script: beside a pass NO VERDICT, and the last line names the folder."""
    line(tmp_path, case)
    for field in WRONG:
        path = first_run(tmp_path, case, name="second", bad=True, edit=lambda a, meta, deck: meta["settings"].pop(field))
        code, _, text = score(tmp_path, case)
        assert code == 2 and f"{case}: NO VERDICT (unreadable run beside a pass: second), " in last(text), field
        shutil.rmtree(path)
    for where, key in (("settings", "rule"), ("settings", "closure"), ("settings", "case"), ("meta", "ended"), ("meta", "label"), ("package", "snapy")):
        path = first_run(tmp_path, case, name="second", bad=True, edit=put(where, key, "\ud800"))
        code, _, text = score(tmp_path, case)
        assert code == 2 and f"{case}: NO VERDICT (unreadable run beside a pass: second" in last(text), key
        shutil.rmtree(path)


def test_whole_numbers_without_a_point_are_numbers(tmp_path):
    fake(tmp_path, "C1", edit=lambda a, meta, deck: meta["settings"].update(g=0, wind=-40))
    assert score(tmp_path, "C1")[:2] == (0, ["PASS"])


def test_what_the_drivers_write_is_accepted():
    """Every set-up that run.py lists for C2 to C4, and that of run_c1.py."""
    m = driver()
    spec = importlib.util.spec_from_file_location("score", os.path.join(HERE, "score.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    c1 = dict(case="C1", rule="off", closure="on", g=0.0, seed=None, **m.RULE)  # metadata() of run_c1.py
    assert module.mistyped(json.loads(json.dumps(c1)), "C1") == ""
    for case in ("C2", "C3", "C4"):
        c = m.contacts.CASES[case]
        for lower, g, wind, dt, seed in itertools.product(*(c[k] for k in ("lower", "g", "wind", "dt", "seed"))):
            s = dict(case=case, rule="D", closure="on", lower=lower, g=g, wind=wind, dt=dt, seed=seed)
            assert module.mistyped(json.loads(json.dumps(s)), case) == "", s


@pytest.mark.parametrize("case", CASES)
def test_run_recorded_as_another_case_is_named(tmp_path, case):
    """With this case's deck hash: named in the last line; the verdict and the exit status stay. A run with its own case's deck is not."""
    for bad in (False, True):
        root = tmp_path / str(bad)
        line(root, case, bad=bad)
        before = score(root, case)
        other = CASES[CASES.index(case) - 1]
        fake(root, other, name="of its own case")
        assert score(root, case)[:2] == before[:2] and last(score(root, case)[2]) == last(before[2])
        first_run(root, case, name="second", bad=True, edit=put("settings", "case", other))
        first_run(root, case, name="third", bad=True, edit=put("settings", "case", "SMOKE"))  # a full-length run is no smoke run
        got = score(root, case)
        assert got[:2] == before[:2] and got[0] == bad
        assert last(got[2]) == last(before[2]) + f"; not read, recorded as another case but with {case}'s deck: second (case {other}), third (case SMOKE)"


def test_smoke_run_is_not_named(tmp_path):
    """run_c1.py --smoke saves C1's deck hash with case SMOKE and full false. It is skipped on purpose."""
    fake(tmp_path, "C1")
    good = last(score(tmp_path, "C1")[2])
    smoke = both(put("settings", "case", "SMOKE"), put("settings", "full", False), put("meta", "steps_asked", 6))
    fake(tmp_path, "C1", name="smoke", edit=smoke)
    code, _, text = score(tmp_path, "C1")
    assert code == 0 and "smoke: case SMOKE, not read" in text and last(text) == good == "C1: PASSED, 1 of 1 deciding rows pass"


@pytest.mark.parametrize("case", ("C2", "C3", "C4"))
def test_no_directory_is_named_twice(tmp_path, case):
    """A row without a scored run names the runs that are not used for it; they are not named again as beside a pass."""
    line(tmp_path, case)
    name = os.path.basename(first_run(tmp_path / "other place", case))
    shutil.rmtree(tmp_path / "other place")
    shutil.rmtree(tmp_path / name)
    first_run(tmp_path, case, name="refused", edit=put("settings", "full", False))
    text_file(os.path.join(first_run(tmp_path, case, name="cut"), "run.npz"), "not an archive")  # the error does not show the path
    first_run(tmp_path, case, name="mislabelled", edit=put("settings", "rule", "P"))
    code, _, text = score(tmp_path, case)
    message = last(text).split(" deciding rows pass")[0]
    assert code == 2 and "no scored run: " in message and message.count("refused") == message.count("cut") == message.count("mislabelled") == 1
    assert "unreadable run beside a pass: mislabelled (BAD INPUT: the deck is another arm))" in message


def test_c3_shows_a_run_that_is_not_of_the_rule(tmp_path):
    c3(tmp_path)
    fake(tmp_path, "C3", wind=5.0)
    code, _, text = score(tmp_path, "C3")
    assert code == 2 and "no | rule D, closure on, 0.8/0.05, g -10, u 5 m/s, dt 110 s, seed 1 | - | BAD INPUT: not a set-up of the rule" in text


@pytest.mark.parametrize("case", CASES)
def test_deck_and_driver_hashes(tmp_path, case):
    """The file the deck was taken from is the agreed one; C1's driver too. The contact driver's hash is printed, not checked."""
    for name, value in (("other", "0" * 64), ("none", None)):
        out, code, _ = one(tmp_path / name, case, edit=put("meta", "deck_sha256", value))
        assert (out, code) == ("BAD INPUT: deck_sha256 is not that of the case's deck", 2)
    out, code, text = one(tmp_path / "driver", case, edit=put("meta", "driver_sha256", "0" * 64))
    if case == "C1":
        assert (out, code) == ("BAD INPUT: driver_sha256 is not that of run_c1.py", 2)
        out, code, text = one(tmp_path / "contacts", case, edit=put("meta", "contacts_run_sha256", "0" * 64))
    assert (out, code) == ("PASS", 0) and "compare by hand with the agreed contact driver run.py: SHA-256 " + "0" * 64 in text


# the three cases of NO VERDICT -----------------------------------------------------------------------------------------
BAD9 = {"C1": at(190, 9.0), "C2": at(190, 9.0), "C3": at(9, 9.0), "C4": at(190, 9.0)}  # a failing peak
GOOD = {"C1": None, "C2": None, "C3": at(9, 0.5), "C4": None}


def first_run(root, case, name="", bad=False, **kw):
    """A run of the first row that decides: fake()'s own set-up. In C3 with c3()'s values."""
    more = {"speed": GROW(1.1)} if case == "C3" else {}
    return fake(root, case, name, **{"temp": (BAD9 if bad else GOOD)[case], **more, **kw})


def line(root, case, bad=False):
    """The runs of a line, closure-off runs included; with bad, the first row that decides fails."""
    if case == "C3":
        c3(root, on={"temp": BAD9[case]} if bad else {})
    else:
        first_run(root, case, bad=bad)
        for closure, dt in {"C1": []}.get(case, [("on", 110.0), ("off", 27.5), ("off", 110.0)]):
            fake(root, case, closure=closure, dt=dt)


def table(text, start="yes | "):
    return [q for q in text.splitlines() if q.startswith(start)]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("one, two", [(False, False), (True, True), (False, True), (True, False)])
def test_duplicate_scored_runs(tmp_path, case, one, two):
    """Two runs that can be scored for one row: NO VERDICT, exit 2, whatever they give; both rows are printed with their values."""
    line(tmp_path, case, bad=one)
    name = os.path.basename(first_run(tmp_path / "other place", case))
    shutil.rmtree(tmp_path / "other place")
    before = len(table(score(tmp_path, case)[2]))
    first_run(tmp_path, case, name="again", bad=two)
    code, outs, text = score(tmp_path, case)
    assert code == 2 and "NOT PASSED" not in text and f"{case}: PASSED" not in text
    assert f"{case}: NO VERDICT (duplicate scored runs: " in last(text) and "again" in last(text) and name in last(text)
    assert "no scored run" not in text and "unreadable run" not in text
    rows = table(text)
    assert len(rows) == before + 1
    for folder, bad in ((name, one), ("again", two)):
        mine = [q for q in rows if f"[{folder}]" in q]
        assert len(mine) == 1 and mine[0].endswith("| FAIL" if bad else "| PASS"), folder


@pytest.mark.parametrize("arm", ["on", "off"])
def test_c3_duplicate_in_either_arm(tmp_path, arm):
    c3(tmp_path)
    fake(tmp_path, "C3", name="again", closure=arm, temp=at(9, 9.0), speed=GROW(1.1))
    code, _, text = score(tmp_path, "C3")
    assert code == 2 and f"NO VERDICT (duplicate scored runs: rule D, closure {arm}, 0.8/0.05, g -10" in last(text) and "13 deciding rows" in last(text)


@pytest.mark.parametrize("case", ("C2", "C3", "C4"))
def test_the_runs_that_a_line_needs_are_no_duplicates(tmp_path, case):
    """Arms, step lengths, contacts, gravities, seeds and face rules are other rows. Two reported runs do not touch the verdict."""
    line(tmp_path, case)
    for rule in "PB":
        for closure in ("on", "off"):
            fake(tmp_path, case, rule=rule, closure=closure)
    fake(tmp_path, case, rule="P", name="again")
    if case == "C2":
        fake(tmp_path, case, wind=-40.0)
        fake(tmp_path, case, wind=-40.0, dt=110.0)
    code, outs, text = score(tmp_path, case)
    assert code == 0 and set(outs) == {"PASS"} and f"{case}: PASSED, " in last(text) and "[again]" in text


@pytest.mark.parametrize("case", ("C2", "C3", "C4"))
def test_another_row_that_fails_settles_the_line(tmp_path, case):
    """A row with one candidate that fails: NOT PASSED, whichever of two runs of another row is taken."""
    line(tmp_path, case, bad=True)
    kw = {"lower": 0.9, "temp": at(9, 0.5), "speed": GROW(1.1)} if case == "C3" else {"dt": 110.0}
    fake(tmp_path, case, name="again", **kw)
    code, outs, text = score(tmp_path, case)
    assert code == 1 and "FAIL" in outs and f"{case}: NOT PASSED" in last(text) and "[again]" in text


@pytest.mark.parametrize("case", CASES)
def test_no_scored_run(tmp_path, case):
    """No run for a row that decides: NO VERDICT, exit 2, and the row is named; also if RUNS is empty or the only run is refused."""
    os.makedirs(tmp_path / "empty")
    code, outs, text = score(tmp_path / "empty", case)
    assert code == 2 and set(outs) == {"MISSING"} and f"{case}: NO VERDICT (no scored run: " in last(text)
    line(tmp_path / "gone", case)
    shutil.rmtree(tmp_path / "gone" / os.path.basename(first_run(tmp_path / "name", case)))
    code, outs, text = score(tmp_path / "gone", case)
    assert code == 2 and outs.count("MISSING") == 1 and "NO VERDICT (no scored run: " in last(text) and "duplicate" not in text and "unreadable run" not in text
    first_run(tmp_path / "gone", case, name="refused", edit=put("settings", "full", False))
    code, outs, text = score(tmp_path / "gone", case)
    assert code == 2 and "(not usable: refused, BAD INPUT: not a full-length run))" in last(text)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("file", ["run.npz", "deck-used.yaml", "meta.json"])
def test_second_run_that_cannot_be_read(tmp_path, case, file):
    """It is no candidate: beside a pass NO VERDICT, exit 2; beside the only candidate, which fails, NOT PASSED, exit 1."""
    for bad in (False, True):
        root = tmp_path / str(bad)
        line(root, case, bad=bad)
        os.remove(os.path.join(first_run(root, case, name="again"), file))
        code, outs, text = score(root, case)
        assert code == (1 if bad else 2) and ("FAIL" in outs) == bad and last(text).endswith("could not be read: again")
        assert f"{case}: NOT PASSED" in last(text) if bad else f"{case}: NO VERDICT (unreadable run beside a pass: again), " in last(text)


@pytest.mark.parametrize("case", CASES)
def test_second_run_that_is_refused(tmp_path, case):
    """Its files can be read, but contradict its record or are not those of the rule's run: treated as one that cannot be read."""
    for bad in (False, True):
        root = tmp_path / str(bad)
        line(root, case, bad=bad)
        first_run(root, case, name="again", edit=put("meta", "deck_used", {"deck-used.yaml": "0"}))
        code, outs, text = score(root, case)
        assert code == (1 if bad else 2) and "BAD INPUT: deck-used.yaml is not the recorded one" in outs
        assert ("NO VERDICT (unreadable run beside a pass: again (BAD INPUT: deck-used.yaml is not the recorded one))" in last(text)) != bad


@pytest.mark.parametrize("case", CASES)
def test_all_cases_that_apply_are_named(tmp_path, case):
    line(tmp_path, case)
    first_run(tmp_path, case, name="again")
    text_file(tmp_path / "cut" / "meta.json", "{")
    if case in ("C2", "C4"):  # and one step length without a run
        shutil.rmtree([os.path.join(tmp_path, q) for q in os.listdir(tmp_path) if "-on-" in q and "110.0" in q][0])
    code, _, text = score(tmp_path, case)
    assert code == 2 and "NO VERDICT (duplicate scored runs: " in last(text) and "; unreadable run beside a pass: cut)" in last(text)
    assert ("; no scored run: " in last(text)) == (case in ("C2", "C4"))


def test_c3_arms_from_two_builds_have_no_verdict(tmp_path):
    c3(tmp_path, on={"edit": put("package", "libraries_sha256", {"lib/x.so": "other"})})
    code, _, text = score(tmp_path, "C3")
    assert code == 2 and "NO VERDICT (no scored run: " in last(text) and "the two arms come from different builds" in last(text)


# with snapy: made-up columns of 64 cells, never a case ----------------------------------------------------------------------
def driver():
    pytest.importorskip("snapy")
    spec = importlib.util.spec_from_file_location("run_c1", os.path.join(HERE, "run_c1.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def layout(npz):
    """Names, types and shapes, with the number of steps and of cells taken out."""
    with np.load(npz) as f:
        return {k: (f[k].dtype.str, tuple({len(f["redo"]): "K", 64: "N", 384: "N"}.get(n, n) for n in f[k].shape)) for k in f.files}


def test_driver_smoke_is_bitwise_the_shipped_test(tmp_path):
    """The driver's stepping equals run() of tests/test_consistent_temperature.py on the made-up column."""
    m = driver()
    r = subprocess.run([sys.executable, os.path.join(HERE, "run_c1.py"), "--smoke", "--other-build", "--out", str(tmp_path / "s")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    t, s = m.test_file(), m.SMOKE
    cfg = m.deck(t, s)
    del cfg["dynamics"]["face-event-counts"], cfg["dynamics"]["reconstruct"]["vertical"][t.KEY]
    t.DECK, t.column = yaml.safe_dump(cfg), lambda n, uniform, g, w=m.start(t, s): w.clone()
    u, _ = t.run("cpu", True, dt=s["dt"], steps=s["steps"], wind=s["wind"])
    with np.load(tmp_path / "s" / "run.npz") as f:
        assert np.array_equal(f["u"][-1, :, 0, 0], u[:, 0, 0, 3:-3].numpy()) and not np.array_equal(f["u"][-1], f["start_u"])
        # the velocity that C3 reads belongs to the same state as u
        assert np.allclose(f["w"][-1, 1], f["u"][-1, 1] / f["u"][-1, [0, 5, 6]].sum(0), rtol=1e-13, atol=0)
    code, _, text = score(tmp_path, "C1")
    assert code == 2 and "case SMOKE, not read" in text and "recorded as another case" not in text
    with open(tmp_path / "s" / "meta.json") as f:  # A3
        assert json.load(f)["consistent_temperature_umin"] == 0.01


def test_driver_reads_the_gate_back(tmp_path):
    """A3: the value comes from the loaded options, so another gate in the deck is seen and refused."""
    m = driver()
    t = m.test_file()
    cfg = yaml.safe_load(t.DECK)
    cfg["dynamics"]["reconstruct"]["vertical"]["consistent-temperature-umin"] = 0.005
    t.DECK = yaml.safe_dump(cfg)
    with pytest.raises(AssertionError, match="the gate is 0.005"):
        m.column(t, m.SMOKE, str(tmp_path / "deck.yaml"))


def test_saved_files_have_the_layout_the_tests_use(tmp_path):
    """run.py and run_c1.py save what score.py reads, under the same names, types and shapes as fake()."""
    m = driver()
    assert subprocess.run([sys.executable, os.path.join(HERE, "run_c1.py"), "--smoke", "--other-build", "--out", str(tmp_path / "c1")]).returncode == 0
    contacts = os.path.join(os.path.dirname(HERE), "454_phase1_contacts")
    with open(os.path.join(contacts, "decks", "c3.yaml")) as f:
        cfg = yaml.safe_load(f)
    cfg["geometry"]["cells"]["nx1"], cfg["geometry"]["bounds"]["x1max"] = 64, 32000.0
    os.makedirs(tmp_path / "c3")
    with open(tmp_path / "deck.yaml", "w") as f:
        yaml.safe_dump(cfg, f)
    from argparse import Namespace
    args = Namespace(case="C3", rule="D", closure="off", lower=0.3, g=-3.0, wind=2.0, dt=7.0, seed=9, steps=8, full=False, ends="hold", noise=1e-3, noise_kind="uniform",
                     on_reject="stop", time=0.0, deck=str(tmp_path / "deck.yaml"), out=str(tmp_path / "c3"), record_build="", other_build=True)
    meta = m.contacts.march(args)
    with open(tmp_path / "c1" / "meta.json") as f:
        meta1 = json.load(f)
    made = fake(tmp_path / "fake", "C3", closure="off")
    with open(os.path.join(made, "meta.json")) as f:
        want = json.load(f)
    for got in (meta, meta1):
        assert set(want) <= set(got) and set(want["package"]) <= set(got["package"]) and list(got["deck_used"]) == ["deck-used.yaml"]
    assert set(want["settings"]) <= set(meta["settings"]) and set(want["settings"]) - {"ends", "noise", "noise_kind"} <= set(meta1["settings"])
    assert meta["label"] == want["label"] == "TEST ONLY" and meta1["label"] == ""
    real, real1, mine = layout(tmp_path / "c3" / "run.npz"), layout(tmp_path / "c1" / "run.npz"), layout(os.path.join(made, "run.npz"))
    assert {k: real[k] for k in mine} == mine and {k: real1[k] for k in mine} == mine
    assert {k: v for k, v in real.items() if k not in ("ends_u", "ends_w")} == real1


def test_full_and_load_only_differ_in_nothing_but_the_step():
    """The deck of --load-only and --full is R 21's: the test file's deck plus two keys."""
    m = driver()
    t = m.test_file()
    want = yaml.safe_load(t.DECK)
    want["dynamics"]["face-event-counts"] = want["dynamics"]["reconstruct"]["vertical"]["consistent-temperature"] = True
    assert m.deck(t, m.RULE) == want
    w = m.start(t, m.RULE)
    assert (w[1] == -40.0).all() and (w[6, 0, 0, :192] == 0.65).all() and (w[6, 0, 0, 192:] == 0.05).all()
