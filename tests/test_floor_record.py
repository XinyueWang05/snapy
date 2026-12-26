"""The floor record of a MeshBlock: how many interior cells each floor or clamp
changed in the state each Runge-Kutta stage left, per step and over the run.

  floor_counts [1 + stages, columns]     this attempt; row 0 is the step's input
  floor_totals [2, 1 + stages, columns]  the run; [0] accepted, [1] rejected
  floor_sizes, floor_size_totals         the largest relative change, FP64
  floor_amounts, floor_amount_totals     the volume-weighted sums, kg or J
  floor_reference [2]                    the block's mass and |energy| at the start

It only watches: test_record_changes_nothing compares a run with idle floors
with one without any floor. Each test runs with integration/vic-net-flux on
and off, since comparison runs need the record too.

usage: python test_floor_record.py
"""

import os
import sys
import tempfile

import numpy as np
import torch
from test_vic_net_flux import build, deck, off

NAMES = ("nan", "density", "temperature", "species", "species_roundoff", "w_density", "w_pressure", "w_species",
         "forcing", "dry_clamp", "face_density", "face_pressure", "face_species")
COL = {name: i for i, name in enumerate(NAMES)}
G, N = 3, 16
KEYS = ("off", "donor", "flux-recon", "recon")


def make(key, **entries):
    cfg = deck(**{"integration__vic-net-flux": "donor" if key == "off" else key}, **entries)
    return build(off(cfg) if key == "off" else cfg)


def start(mesh, speed=0.0):
    """A uniform moist gas at 1e5 Pa, which gravity sets falling, plus a flow
    of `speed` that leaves the middle of the column."""
    w = torch.zeros(7, 1, 1, N + 2 * G, dtype=torch.float64)
    w[0], w[4], w[5], w[6] = 0.1, 1.0e5, 0.2, 0.1
    z = torch.arange(N, dtype=torch.float64) + 0.5
    w[1, 0, 0, G:-G] = speed * torch.tanh((z - N / 2) / 1.5) * torch.sin(np.pi * z / N)
    return mesh.initialize([{"hydro_w": w}])[0]


def buffer(mesh, name):
    return dict(mesh.blocks[0].named_buffers())[name]


def counts(mesh):
    return buffer(mesh, "floor_counts").numpy().copy()


def totals(mesh):
    return buffer(mesh, "floor_totals").numpy().copy()


def sizes(mesh, run=False):
    return buffer(mesh, "floor_size_totals" if run else "floor_sizes").numpy().copy()


def amounts(mesh, run=False):
    return buffer(mesh, "floor_amount_totals" if run else "floor_amounts").numpy().copy()


def only(rows):
    """A table that is zero except at {(row, column name): cells}."""
    t = np.zeros((4, len(NAMES)), dtype=np.int64)
    for (row, name), cells in rows.items():
        t[row, COL[name]] = cells
    return t


def attempt(mesh, state, dt, edit=None):
    """One attempt; edit = (stage, function) acts on hydro_u after that stage.
    Returns check_redo's answer and the smallest pressure of the four states."""
    low = []
    for s in range(3):
        mesh.forward(state, dt, s)
        low.append(float(state[0]["hydro_w"][4, 0, 0, G:-G].min()))
        if edit and edit[0] == s + 1:
            edit[1](state[0]["hydro_u"][:, 0, 0])
    err = mesh.check_redo(state)
    low.append(float(state[0]["hydro_w"][4, 0, 0, G:-G].min()))
    return err, low


def printed(call):
    """What the C++ and Python sides write to stdout during call()."""
    sys.stdout.flush()
    keep = os.dup(1)
    with tempfile.TemporaryFile() as f:
        os.dup2(f.fileno(), 1)
        try:
            call()
        finally:
            sys.stdout.flush()
            os.dup2(keep, 1)
            os.close(keep)
        f.seek(0)
        return f.read().decode()


def floor_lines(text):
    return [t for t in text.splitlines() if "cells changed by floors" in t]


def dip(key, final):
    """speed, dt, a pressure floor and the one state whose smallest pressure
    lies below that floor: the final one, or that of stage 1 or 2. Found with
    the floor idle; 0.2 % clear of the final pressure if that must pass the
    redo check (0.1 %)."""
    for speed, dt in ((0.0, 0.5), (0.0, 1.0), (60.0, 1.0), (60.0, 2.0)):
        mesh = make(key)
        err, low = attempt(mesh, start(mesh, speed), dt)
        s = int(np.argmin(low))
        rest = min(p for i, p in enumerate(low) if i != s)
        if err == 0 and (s == 3) == final and s > 0 and low[s] < (0.9999 if final else 0.995) * rest:
            return speed, dt, 0.5 * (low[s] + rest), s
    raise AssertionError(f"{key}: no pressure dip, final {final}")


def test_pressure_floor_in_an_early_stage_only():
    """The case no redo flag sees: accepted, and yet a floor acted."""
    for key in KEYS:
        speed, dt, floor, s = dip(key, False)
        mesh = make(key, **{"dynamics__equation-of-state__pressure-floor": floor})
        state = start(mesh, speed)
        out = []
        text = printed(lambda: out.append(attempt(mesh, state, dt)))
        assert out[0][0] == 0, (key, out)
        got = counts(mesh)
        cells = got[s, COL["w_pressure"]]
        assert cells >= 1, (key, s, got)
        np.testing.assert_array_equal(got, only({(s, "w_pressure"): cells}))
        np.testing.assert_array_equal(totals(mesh), [got, 0 * got])
        (line,) = floor_lines(text)
        assert "accepted" in line and f"stage {s} w_pressure={cells}" in line, line
        print(f"  {key}: dt {dt} s, floor {floor:.0f} Pa, stage {s}: {cells} cells, step accepted")


def test_idle_floors_give_zero():
    for key in KEYS:
        mesh = make(key)
        state = start(mesh, 60.0)

        def run():
            for _ in range(3):
                assert attempt(mesh, state, 1.0)[0] == 0
                assert not counts(mesh).any()

        assert not floor_lines(printed(run)), key
        assert not totals(mesh).any(), key


def test_pressure_floor_in_the_final_stage():
    """Rejected with redo on, and marked so; with redo off it is accepted."""
    for key in KEYS:
        speed, dt, floor, s = dip(key, True)
        for redo in (True, False):
            entries = {"dynamics__equation-of-state__pressure-floor": floor}
            mesh = make(key, **entries, **({} if redo else {"integration__redo": False}))
            state = start(mesh, speed)
            out = []
            text = printed(lambda: out.append(attempt(mesh, state, dt)))
            assert out[0][0] == (1 if redo else 0), (key, redo, out)
            got = counts(mesh)
            cells = got[3, COL["w_pressure"]]
            assert cells >= 1, (key, got)
            np.testing.assert_array_equal(got, only({(3, "w_pressure"): cells}))
            np.testing.assert_array_equal(totals(mesh), [0 * got, got] if redo else [got, 0 * got])
            (line,) = floor_lines(text)
            assert ("rejected" if redo else "accepted") in line, line


def test_each_cell_floor_has_its_own_column():
    """One cell of the state left by stage 1 is set below one floor."""
    c = G + 5

    def density(u):
        u[0, c] = 1.0e-12

    def temperature(u):
        u[4, c] = 0.0

    def species(u):
        u[5, c] = -1.0e-4

    def roundoff(u):
        u[5, c] = -1.0e-300

    def nan(u):
        u[2, c] = float("nan")

    cases = {"density": density, "temperature": temperature, "species": species, "species_roundoff": roundoff, "nan": nan}
    for key in ("off", "donor"):
        for name, edit in cases.items():
            mesh = make(key, **{"dynamics__equation-of-state__temperature-floor": 20.0})
            attempt(mesh, start(mesh), 1.0, (1, edit))
            got = counts(mesh)
            assert got[1, COL[name]] == 1, (key, name, got)
            np.testing.assert_array_equal(got[0], 0 * got[0])
            others = [n for n in ("nan", "density", "temperature", "species", "species_roundoff") if n != name]
            assert not got[1, [COL[n] for n in others]].any(), (key, name, got)


def test_pressure_floor_after_each_early_stage():
    """The state stage 1 or stage 2 left loses heat in one cell and falls below
    the pressure floor; the later stages lift it again and the step passes."""

    def cool(u):
        u[4, G + 5] *= 0.3

    for key in KEYS:
        for s in (1, 2):
            mesh = make(key, **{"dynamics__equation-of-state__pressure-floor": 4.0e4})
            err, low = attempt(mesh, start(mesh), 0.1, (s, cool))
            assert err == 0 and low[3] > 4.1e4, (key, s, err, low)
            np.testing.assert_array_equal(counts(mesh), only({(s, "w_pressure"): 1}))


def test_a_retry_starts_its_own_record():
    """The rejected attempt stays in the run's totals, apart from the retry."""
    speed, dt, floor, _ = dip("donor", True)
    mesh = make("donor", **{"dynamics__equation-of-state__pressure-floor": floor})
    state = start(mesh, speed)
    assert attempt(mesh, state, dt)[0] == 1
    first = counts(mesh)
    assert attempt(mesh, state, dt / 16)[0] == 0
    second = counts(mesh)
    assert first[3].any()
    np.testing.assert_array_equal(totals(mesh), [second, first])


C = G + 5  # the edited cell
VOLUME = 500.0 * 8000.0


def scales(state):
    """The step's start: each cell's total density and energy."""
    u = state[0]["hydro_u"][:, 0, 0]
    return u[[0, 5, 6]].abs().sum(0).numpy().copy(), u[4].abs().numpy().copy()


def test_size_of_an_imposed_change():
    """One cell of the state stage 1 or 2 left is set below one floor by a
    known amount; the size is that amount over the step's start value."""
    for key in ("off", "donor"):
        for s in (1, 2):
            for name, row, value, moved in (
                ("density", 0, 1.0e-12, 1.0e-10 - 1.0e-12),
                ("density", 0, -0.02, 0.02 + 1.0e-10),
                ("species", 5, -1.0e-4, 1.0e-4),
                ("species_roundoff", 6, -1.0e-17, 1.0e-17),
            ):
                mesh = make(key)
                state = start(mesh)
                rho, _ = scales(state)

                def edit(u):
                    u[row, C] = value

                attempt(mesh, state, 0.1, (s, edit))
                got, total = sizes(mesh), amounts(mesh)
                np.testing.assert_allclose(got[s, COL[name]], moved / rho[C], rtol=1e-12, err_msg=f"{key} {name}")
                np.testing.assert_allclose(total[s, COL[name]], moved * VOLUME, rtol=1e-12)
                assert not got[0].any() and not got[s, COL["nan"]], got
                assert np.array_equal(got > 0, counts(mesh) > 0), (key, name, got)
                kept = sizes(mesh, True)[0] + sizes(mesh, True)[1]
                np.testing.assert_array_equal(kept, got)


def test_size_of_a_pressure_and_an_energy_repair():
    """The final state loses heat in one cell. The size is what is missing
    from the floor, over the cell's total energy at the step's start."""

    def cool(u):
        u[4, C] *= 0.3

    for key in ("off", "donor"):
        idle = make(key)
        state = start(idle)
        _, energy = scales(state)
        attempt(idle, state, 0.1, (3, cool))
        low = float(state[0]["hydro_w"][4, 0, 0, C])
        floor = 4.0e4
        assert low < 0.9 * floor
        mesh = make(key, **{"dynamics__equation-of-state__pressure-floor": floor})
        attempt(mesh, start(mesh), 0.1, (3, cool))
        np.testing.assert_allclose(sizes(mesh)[3, COL["w_pressure"]], (floor - low) / energy[C], rtol=1e-12)
        np.testing.assert_allclose(amounts(mesh)[3, COL["w_pressure"]], (floor - low) * VOLUME, rtol=1e-12)

        # the energy that a temperature floor asks for, from two known deficits
        got = []
        for e in (0.0, -1.0e3):

            def drain(u):
                u[4, C] = e

            warm = make(key, **{"dynamics__equation-of-state__temperature-floor": 20.0})
            attempt(warm, start(warm), 0.1, (3, drain))
            got.append(sizes(warm)[3, COL["temperature"]] * energy[C])
        np.testing.assert_allclose(got[1] - got[0], 1.0e3, rtol=1e-9)
        assert got[0] > 0


def test_round_off_and_a_real_repair_differ():
    """Both raise the same column; only the size tells them apart, and the
    larger one is kept."""
    got = {}
    for name, dip_ in (("small", 2.0e-17), ("large", 3.0e-3), ("both", None)):
        mesh = make("donor")

        def edit(u):
            u[5, C] = -(dip_ if dip_ else 2.0e-17)
            if dip_ is None:
                u[5, C + 3] = -3.0e-3

        attempt(mesh, start(mesh), 0.1, (2, edit))
        got[name] = max(sizes(mesh)[2, [COL["species"], COL["species_roundoff"]]])
    eps = 2.0**-52
    assert 0 < got["small"] < 2 * eps and got["large"] > 1e-3 and got["both"] > 1e-3, got


def test_unknown_sizes_are_never_small():
    """A NaN, an infinity and a cell with nothing in it at the start."""
    for key in ("off", "donor"):
        for bad in (float("nan"), float("-inf")):
            mesh = make(key)

            def edit(u):
                u[0, C] = bad
                u[5, C] = -1.0e-18

            attempt(mesh, start(mesh), 0.1, (1, edit))
            got, n = sizes(mesh)[1], counts(mesh)[1]
            assert n[COL["density"]] >= 1 and np.isinf(got[COL["density"]]), (key, bad, got)
            assert not np.isnan(sizes(mesh)).any() and not np.isnan(amounts(mesh)).any()
            if bad != bad:
                assert np.isinf(got[COL["nan"]]) and np.isinf(got[COL["species_roundoff"]]), got
        mesh = make(key)
        state = start(mesh)
        state[0]["hydro_u"][:, 0, 0, C] = 0.0
        attempt(mesh, state, 0.1)
        assert counts(mesh)[0, COL["density"]] == 1
        assert np.isinf(sizes(mesh)[0, COL["density"]]), sizes(mesh)[0]


def test_sizes_keep_attempts_apart():
    """The run keeps the largest size and the sum, rejected attempts apart,
    and prints both."""
    mesh = make("donor")
    state = start(mesh)
    rho, _ = scales(state)
    seen, lines = [], []
    for depth in (1.0e-3, 2.0e-17, 1.0e-17):  # rejected, accepted, accepted

        def edit(u):
            u[5, C] = -depth

        out = []
        lines += floor_lines(printed(lambda: out.append(attempt(mesh, state, 0.1, (3, edit))[0])))
        seen.append((out[0], sizes(mesh), amounts(mesh)))
    assert [s[0] for s in seen] == [1, 0, 0], [s[0] for s in seen]
    np.testing.assert_array_equal(sizes(mesh, True)[0], np.maximum(seen[1][1], seen[2][1]))
    np.testing.assert_array_equal(sizes(mesh, True)[1], seen[0][1])
    np.testing.assert_array_equal(amounts(mesh, True)[0], seen[1][2] + seen[2][2])
    np.testing.assert_array_equal(amounts(mesh, True)[1], seen[0][2])
    np.testing.assert_allclose(seen[0][1][3, COL["species"]], 1.0e-3 / rho[C], rtol=1e-12)
    assert len(lines) == 3 and all("(max " in t and " kg" in t for t in lines), lines
    (end,) = [t for t in printed(lambda: mesh.finalize(state, 0.3)).splitlines() if "floor record of the run" in t]
    # one size and one sum for every count; the edit follows stage 3's repair,
    # so the next step's input finds what the accepted attempt left
    shown = np.count_nonzero(totals(mesh))
    assert shown == 3 and end.count("(max ") == shown and end.count("of the block's") == shown, end
    np.testing.assert_allclose(buffer(mesh, "floor_reference")[0], rho[G:-G].sum() * VOLUME, rtol=1e-12)
    print("  " + end)


def test_dry_clamp_is_counted():
    """Main's dry-gas clamp, key off: a contact at 40 m/s (#454 study)."""
    mesh = make("off", **{"forcing__const-gravity__grav1": 0.0})
    w = torch.zeros(7, 1, 1, N + 2 * G, dtype=torch.float64)
    w[0], w[1], w[4] = 0.1, 40.0, 1.0e5
    w[5], w[6, ..., : G + 8], w[6, ..., G + 8 :] = 0.2, 0.75, 0.05
    state = mesh.initialize([{"hydro_w": w}])[0]
    assert attempt(mesh, state, 60.0)[0] == 1
    got = counts(mesh)
    assert float(buffer(mesh, "hydro.icorr.dry_clamp_step")[0]) >= 0
    assert got[1:, COL["dry_clamp"]].sum() >= 1, got
    # what the clamp withheld is a real part of the cell, in the same stages
    size = sizes(mesh)[:, COL["dry_clamp"]]
    assert np.array_equal(size > 0, got[:, COL["dry_clamp"]] > 0) and np.isfinite(size).all(), size
    assert size.max() > 1e-6, size


def test_face_floors_follow_the_event_counts():
    """The face columns split the step's face_floor.* counts by stage, if the
    deck counts them. No gravity: with it x1 faces have their own fallback."""
    low = {"dynamics__equation-of-state__pressure-floor": 0.98e5, "forcing__const-gravity__grav1": 0.0}
    for key in ("off", "donor"):
        for on in (True, False):
            mesh = make(key, **low, **{"dynamics__face-event-counts": on, "integration__redo": False})
            attempt(mesh, start(mesh, 60.0), 1.0)
            got = counts(mesh)[:, COL["face_density"]:]
            step = buffer(mesh, "hydro.monitor_counters")[7:10].numpy()  # after the seven ef.* counters
            np.testing.assert_array_equal(got.sum(0), step)
            assert bool(got[1:, 1].any()) == on and not got[0].any(), (key, on, got)
            size = sizes(mesh)[:, COL["face_density"]:]
            assert np.array_equal(size > 0, got > 0) and np.isfinite(size).all(), (key, on, size)
            assert size.max() < 1.0, size


def test_run_total_line():
    """finalize always states the run's record, so silence is not a zero."""
    for floor in (False, True):
        speed, dt, p, _ = dip("donor", False) if floor else (0.0, 1.0, 1.0e-10, 0)
        mesh = make("donor", **{"dynamics__equation-of-state__pressure-floor": p})
        state = start(mesh, speed)

        def run():
            assert attempt(mesh, state, dt)[0] == 0
            mesh.finalize(state, dt)

        (line,) = [t for t in printed(run).splitlines() if "floor record of the run" in t]
        assert ("w_pressure=" in line) == floor and ("accepted steps: none" in line) != floor, line
        assert "face floors not counted" in line, line


def test_record_changes_nothing():
    """Idle floors and no floors at all give the same bits."""
    for key in KEYS:
        ends = []
        for limiter in (True, False):
            mesh = make(key, **{"dynamics__equation-of-state__limiter": limiter})
            state = start(mesh, 60.0)
            for _ in range(5):
                attempt(mesh, state, 1.0)
            ends.append(state[0]["hydro_u"].clone())
        assert torch.equal(*ends), key


if __name__ == "__main__":
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and callable(test):
            try:
                test()
                print("PASS", name, flush=True)
            except Exception as err:
                failed += 1
                print("FAIL", name, type(err).__name__, str(err)[:1500], flush=True)
    sys.exit(1 if failed else 0)
