"""The floor record of a MeshBlock: how many interior cells each floor or clamp
changed in the state each Runge-Kutta stage left, per step and over the run.

  floor_counts [1 + stages, columns]     this attempt; row 0 is the step's input
  floor_totals [2, 1 + stages, columns]  the run; [0] accepted, [1] rejected
  floor_sizes, floor_size_totals         the largest relative change, FP64
  floor_amounts, floor_amount_totals     the volume-weighted sums, kg or J
  floor_cells, floor_cell_totals         the largest absolute change with that
                                         cell's value and total density before
                                         the floor, and the smallest of both
  floor_steps, floor_step_totals         one cell's changes added over a step
  floor_partial, floor_partial_totals    one cell's changes added over a step
                                         and over density, species,
                                         species_roundoff and w_species
  floor_reference [3]                    the block's mass, |energy| and pressure
                                         x volume at the start
  floor_attempts [2]                     accepted steps, rejected attempts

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
         "forcing", "dry_clamp", "face_density", "face_pressure", "face_species", "species_clamp")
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


CHANGE, BEFORE, DENSITY, MIN_BEFORE, MIN_DENSITY = range(5)  # floor_cells
BY_DENSITY, BY_BEFORE, NO_DENSITY, NO_BEFORE = range(1, 5)  # floor_steps
EXEMPT = 1.0e-13


def cells(mesh, run=False):
    return buffer(mesh, "floor_cell_totals" if run else "floor_cells").numpy().copy()


def steps(mesh, run=False):
    return buffer(mesh, "floor_step_totals" if run else "floor_steps").numpy().copy()


def edited(mesh, state, dt, edits):
    """One attempt with {stage: function of hydro_u} after those stages."""
    for s in range(3):
        mesh.forward(state, dt, s)
        if s + 1 in edits:
            edits[s + 1](state[0]["hydro_u"][:, 0, 0])
    return mesh.check_redo(state)


def test_a_tiny_negative_species_against_both_scales():
    """-1e-20 set to 0: next to nothing of the cell's density, and all of the
    species' own value, which is no scale."""
    for key in ("off", "donor"):
        mesh, seen = make(key), []

        def edit(u):
            u[5, C] = -1.0e-20
            seen.append(float(u[[0, 5, 6], C].sum()))

        assert edited(mesh, start(mesh), 0.1, {1: edit}) == 0
        f = COL["species_roundoff"]
        np.testing.assert_array_equal(counts(mesh), only({(1, "species_roundoff"): 1}))
        got = cells(mesh)[1, f]
        np.testing.assert_allclose(got[[CHANGE, BEFORE, MIN_BEFORE]], [1e-20, -1e-20, -1e-20], rtol=1e-12)
        np.testing.assert_allclose(got[[DENSITY, MIN_DENSITY]], seen[0], rtol=1e-12)
        step = steps(mesh)[f]
        np.testing.assert_allclose(step[[CHANGE, BY_DENSITY]], [1e-20, 1e-20 / seen[0]], rtol=1e-12)
        assert step[BY_DENSITY] < EXEMPT and np.isinf(step[BY_BEFORE])
        assert step[NO_DENSITY] == 0 and step[NO_BEFORE] == 1, step
        assert not np.delete(steps(mesh), f, axis=0).any()


def test_a_pressure_floor_in_stage_one_only():
    """The change and what the floor found, from a run without the floor."""

    def cool(u):
        u[4, C] *= 0.3

    floor = 4.0e4
    for key in KEYS:
        idle = make(key)
        state = start(idle)
        for s in range(2):  # stage 2 converts the state stage 1 left
            idle.forward(state, 0.1, s)
            if s == 0:
                cool(state[0]["hydro_u"][:, 0, 0])
                rho = float(state[0]["hydro_u"][[0, 5, 6], 0, 0, C].sum())
        p = float(state[0]["hydro_w"][4, 0, 0, C])
        assert 0 < p < floor
        mesh = make(key, **{"dynamics__equation-of-state__pressure-floor": floor})
        assert edited(mesh, start(mesh), 0.1, {1: cool}) == 0
        np.testing.assert_array_equal(counts(mesh), only({(1, "w_pressure"): 1}))
        f = COL["w_pressure"]
        np.testing.assert_allclose(cells(mesh)[1, f], [floor - p, p, rho, p, rho], rtol=1e-12)
        step = steps(mesh)[f]
        np.testing.assert_allclose(step[[CHANGE, BY_BEFORE]], [floor - p, (floor - p) / p], rtol=1e-12)
        assert np.isnan(step[BY_DENSITY]) and not step[[NO_DENSITY, NO_BEFORE]].any(), step
        assert step[BY_BEFORE] > EXEMPT
        # the other states hold no floor
        assert not cells(mesh)[[0, 2, 3], :, CHANGE].any() and np.isinf(cells(mesh)[0, f, MIN_BEFORE])


def test_the_changes_of_one_cell_add_up_over_a_step():
    """Two stages and two species in one cell, and a larger single change in
    another: the sum decides, over the smallest density the cell had."""
    mesh, seen = make("donor"), []

    def first(u):
        u[5, C], u[6, C] = -3.0e-17, -2.0e-17
        u[5, C + 4] = -6.0e-17
        seen.append(float(u[[0, 5, 6], C].sum()))

    def second(u):
        u[5, C] = -4.0e-17
        seen.append(float(u[[0, 5, 6], C].sum()))

    assert edited(mesh, start(mesh), 0.1, {1: first, 2: second}) == 0
    f = COL["species_roundoff"]
    np.testing.assert_allclose(cells(mesh)[1:3, f, CHANGE], [6e-17, 4e-17], rtol=1e-12)
    np.testing.assert_allclose(cells(mesh)[1, f, BEFORE], -6e-17, rtol=1e-12)
    assert abs(seen[0] - seen[1]) > 1e-3 * seen[0] or seen[0] == seen[1], seen
    step = steps(mesh)[f]
    np.testing.assert_allclose(step[[CHANGE, BY_DENSITY]], [9e-17, 9e-17 / min(seen)], rtol=1e-12)
    assert step[NO_BEFORE] == 2


def test_no_scale_is_never_a_small_ratio():
    """A cell whose total density is zero, negative or not a number."""
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        mesh = make("donor")

        def edit(u):
            u[0, C] = bad
            u[6, C] = 0.0
            u[5, C] = -1.0e-30 if bad != bad or bad > 0 else 0.0

        edited(mesh, start(mesh), 0.1, {1: edit})
        n, step = counts(mesh)[1], steps(mesh)
        f = COL["species_roundoff" if bad > 0 else "density"]
        if n[f]:
            assert np.isinf(step[f, BY_DENSITY]) and step[f, NO_DENSITY] >= 1, (bad, step[f])
        assert n[f] or bad > 0, (bad, n)
        acted = np.nonzero(counts(mesh).any(0))[0]
        assert not (step[acted, CHANGE] == 0).any()


def test_two_stages_with_different_scales():
    """The changes add up; the smallest value the floor found is the scale,
    and one that is not positive leaves none, in whichever stage it was."""
    floor, f = 4.0e4, COL["w_pressure"]
    for key in ("off", "donor"):
        for first, second in ((0.3, 0.25), (0.25, 0.3)):
            mesh = make(key, **{"dynamics__equation-of-state__pressure-floor": floor})

            state = start(mesh)
            whole = float(state[0]["hydro_u"][4, 0, 0, C])

            def drain(share):
                def edit(u):
                    u[4, C] = share * whole
                return edit

            assert edited(mesh, state, 0.1, {1: drain(first), 2: drain(second)}) == 0
            np.testing.assert_array_equal(counts(mesh), only({(1, "w_pressure"): 1, (2, "w_pressure"): 1}))
            (a, pa), (b, pb) = cells(mesh)[1:3, f, :2]
            assert pa != pb and (pa > pb) == (first > second), (pa, pb)
            np.testing.assert_allclose([a + pa, b + pb], floor, rtol=1e-12)
            step = steps(mesh)[f]
            np.testing.assert_allclose(step[CHANGE], a + b, rtol=1e-12)
            np.testing.assert_allclose(step[BY_BEFORE], (a + b) / min(pa, pb), rtol=1e-12)
            assert step[NO_BEFORE] == 0

    def tiny(u):
        u[5, C] = -1.0e-20

    def empty(u):  # the vapours take more than the dry gas: a total below zero
        u[5, C], u[6, C] = -1.0e-20, -float(u[0, C]) - 1.0e-3

    f = COL["species"]
    for edits in ({1: tiny, 2: empty}, {1: empty, 2: tiny}):
        mesh = make("donor", **{"integration__redo": False})
        edited(mesh, start(mesh), 0.1, edits)
        step = steps(mesh)[f]
        assert np.isinf(step[BY_DENSITY]) and step[NO_DENSITY] == 1, step


def test_two_species_of_one_cell_make_one_sum():
    """In the cell, in the step and in the run's total."""
    for depth in (3.0e-17, 3.0e-3):  # within round-off, and above it
        mesh, seen = make("donor", **{"integration__redo": False}), []

        def edit(u):
            u[5, C], u[6, C] = -depth, -2.0 * depth
            seen.append(float(u[[0, 5, 6], C].sum()))

        edited(mesh, start(mesh), 0.1, {2: edit})
        f = COL["species" if depth > 1e-10 else "species_roundoff"]
        np.testing.assert_allclose(cells(mesh)[2, f, CHANGE], 3 * depth, rtol=1e-12)
        np.testing.assert_allclose(steps(mesh)[f, [CHANGE, BY_DENSITY]], [3 * depth, 3 * depth / seen[0]], rtol=1e-12)
        np.testing.assert_allclose(amounts(mesh, True)[0, 2, f], 3 * depth * VOLUME, rtol=1e-12)


def test_partial_densities_of_one_cell_make_one_sum():
    """The dry-gas floor and a species repair, in one cell or in two, in one
    state or in two stages: the columns' own largest sums are the same in all
    four, the sum over the names in one cell is not."""
    dry, wet, floor = 3.0e-3, 2.0e-3, 1.0e-10
    off_redo = {"integration__redo": False, "dynamics__equation-of-state__density-floor": floor}
    for key in ("off", "donor"):
        for other in (C, C + 4):
            for stage in (1, 3):
                mesh, rho = make(key, **off_redo), {}

                def wets(u):
                    u[6, other] = -wet
                    rho["wet"] = float(u[[0, 5, 6], other].sum())

                def drys(u):
                    u[0, C] = -dry
                    if stage == 3:
                        wets(u)
                    rho["dry"] = float(u[[0, 5, 6], C].sum())

                edited(mesh, start(mesh), 1.0e-6, {stage: wets, 3: drys})
                got = steps(mesh)[[COL["density"], COL["species"]], CHANGE]
                np.testing.assert_allclose(got, [dry + floor, wet], rtol=1e-9)
                largest, ratio, no_scale = buffer(mesh, "floor_partial").tolist()
                if other == C:
                    np.testing.assert_allclose(largest, dry + floor + wet, rtol=1e-9)
                    np.testing.assert_allclose(ratio, largest / min(rho.values()), rtol=1e-9)
                else:
                    np.testing.assert_allclose(largest, dry + floor, rtol=1e-9)
                    np.testing.assert_allclose(ratio, max(dry / rho["dry"], wet / rho["wet"]), rtol=1e-6)
                assert no_scale == 0
                run = buffer(mesh, "floor_partial_totals").numpy()
                np.testing.assert_array_equal(run, [[largest, ratio, 0], [0, 0, 0]])


def test_the_partial_sum_keeps_attempts_apart():
    """The run holds the largest of the accepted steps and of the rejected
    attempts; the log shows it; no floor of a partial density gives zero."""
    mesh = make("donor")
    state = start(mesh)
    assert edited(mesh, state, 0.1, {}) == 0
    assert not buffer(mesh, "floor_partial").any() and not buffer(mesh, "floor_partial_totals").any()
    lines = []
    for depth in (1.0e-3, 2.0e-17, 1.0e-17):  # rejected, accepted, accepted

        def edit(u):
            u[5, C] = -depth

        lines += floor_lines(printed(lambda: edited(mesh, state, 0.1, {2: edit})))
    run = buffer(mesh, "floor_partial_totals").numpy()
    np.testing.assert_allclose(run[:, 0], [2.0e-17, 1.0e-3], rtol=1e-12)
    assert 0 < run[0, 1] < EXEMPT < run[1, 1] and not run[:, 2].any(), run
    assert len(lines) == 3 and all("and w_species together" in t for t in lines), lines
    (end,) = [t for t in printed(lambda: mesh.finalize(state, 0.3)).splitlines() if "floor record of the run" in t]
    assert end.count("and w_species together") == 2, end


def test_the_state_between_two_steps_counts_once():
    """The last state of a step is the first of the next: its floors belong to
    the step that left it, in the per-cell sums and in the run's total."""
    f, floor = COL["w_pressure"], 4.0e4
    # redo off: the floored final state is accepted
    mesh = make("donor", **{"dynamics__equation-of-state__pressure-floor": floor, "integration__redo": False})
    state = start(mesh)
    whole = float(state[0]["hydro_u"][4, 0, 0, C])

    def drain(u):
        u[4, C] = 0.3 * whole

    edited(mesh, state, 0.1, {3: drain})
    first, moved = steps(mesh)[f], cells(mesh)[3, f, CHANGE]
    np.testing.assert_allclose(first[CHANGE], moved, rtol=1e-12)
    edited(mesh, state, 0.1, {})
    assert counts(mesh)[0, f] == 1  # it still shows as a count
    later = cells(mesh)[1:, f, CHANGE].sum()
    np.testing.assert_allclose(steps(mesh)[f, CHANGE], later, rtol=1e-12, atol=0)
    np.testing.assert_allclose(amounts(mesh, True)[0, :, f].sum(), (moved + later) * VOLUME, rtol=1e-12)

    # a state changed between the steps is a new one, and counts
    mesh = make("donor", **{"dynamics__equation-of-state__pressure-floor": floor, "integration__redo": False})
    state = start(mesh)
    edited(mesh, state, 0.1, {3: drain})
    moved = cells(mesh)[3, f, CHANGE]
    state[0]["hydro_u"][4, 0, 0, C] = 0.2 * whole
    edited(mesh, state, 0.1, {})
    assert cells(mesh)[0, f, CHANGE] > moved
    assert steps(mesh)[f, CHANGE] >= cells(mesh)[0, f, CHANGE]


def test_a_retry_sums_from_zero():
    """A rejected attempt leaves nothing in the retry's sums or in the
    accepted total, which equal those of a run without it."""
    f = COL["species_roundoff"]

    def small(u):
        u[5, C] = -2.0e-17

    def large(u):
        u[5, C] = -1.0e-3

    ends = []
    for rejected in (True, False):
        mesh = make("donor")
        state = start(mesh)
        # a floor on the state both attempts start from
        assert edited(mesh, state, 0.1, {3: small}) == 0
        if rejected:
            assert edited(mesh, state, 0.1, {1: small, 2: large}) == 1
            assert steps(mesh, True)[1, COL["species"], CHANGE] > 1e-4
        assert edited(mesh, state, 0.1, {1: small, 2: small}) == 0
        np.testing.assert_allclose(steps(mesh)[f, CHANGE], 4.0e-17, rtol=1e-12)
        ends.append((steps(mesh), steps(mesh, True)[0], amounts(mesh, True)[0], cells(mesh, True)[0]))
        assert buffer(mesh, "floor_attempts").tolist() == [2, int(rejected)]
        np.testing.assert_allclose(ends[-1][2][:, f].sum(), 6.0e-17 * VOLUME, rtol=1e-12)
    for a, b in zip(*ends):
        np.testing.assert_array_equal(a, b)


def test_steps_and_references_of_the_run():
    """Accepted steps and rejected attempts apart; the run's sums and what
    they are divided by."""
    mesh = make("donor")
    state = start(mesh)
    rho, energy = scales(state)
    p = state[0]["hydro_w"][4, 0, 0, G:-G].numpy().copy()
    seen, lines = [], []
    for depth in (1.0e-3, 2.0e-17, 1.0e-17):  # rejected, accepted, accepted

        def edit(u):
            u[5, C] = -depth

        lines += floor_lines(printed(lambda: edited(mesh, state, 0.1, {2: edit})))
        seen.append((steps(mesh), cells(mesh), amounts(mesh)))
    np.testing.assert_array_equal(buffer(mesh, "floor_attempts").numpy(), [2, 1])
    a, b = COL["species"], COL["species_roundoff"]
    run, worst = steps(mesh, True), cells(mesh, True)
    np.testing.assert_allclose(run[0, b, CHANGE], 2e-17, rtol=1e-12)
    np.testing.assert_allclose(run[1, a, CHANGE], 1e-3, rtol=1e-12)
    assert not run[0, a].any() and not run[1, b].any()
    np.testing.assert_array_equal(run[0, b, :NO_DENSITY], np.maximum(seen[1][0], seen[2][0])[b, :NO_DENSITY])
    assert run[0, b, NO_BEFORE] == 2 and run[1, a, NO_BEFORE] == 1
    np.testing.assert_array_equal(worst[0, 2, b, :MIN_BEFORE], seen[1][1][2, b, :MIN_BEFORE])
    np.testing.assert_array_equal(worst[1, 2, a], seen[0][1][2, a])
    np.testing.assert_allclose(amounts(mesh, True)[0, :, b].sum(), 3e-17 * VOLUME, rtol=1e-12)
    np.testing.assert_allclose(
        buffer(mesh, "floor_reference").numpy(),
        np.array([rho[G:-G].sum(), energy[G:-G].sum(), p.sum()]) * VOLUME,
        rtol=1e-12,
    )
    assert len(lines) == 3 and all("largest sum in one cell over the step: species" in t for t in lines), lines
    (end,) = [t for t in printed(lambda: mesh.finalize(state, 0.3)).splitlines() if "floor record of the run" in t]
    assert "; 2 accepted steps, 1 rejected attempts; initial mass " in end and "of the initial mass" in end, end
    assert "value before no scale in" in end, end
    print("  " + end)


def test_face_floors_hold_the_faces_own_values():
    """The pressure floor on faces, without gravity."""
    low = {"dynamics__equation-of-state__pressure-floor": 0.98e5, "forcing__const-gravity__grav1": 0.0}
    mesh = make("off", **low, **{"dynamics__face-event-counts": True, "integration__redo": False})
    attempt(mesh, start(mesh, 60.0), 1.0)
    f = COL["face_pressure"]
    on = np.nonzero(counts(mesh)[:, f])[0]
    assert len(on)
    for s in on:
        moved, before, rho, least, low_rho = cells(mesh)[s, f]
        np.testing.assert_allclose(before + moved, 0.98e5, rtol=1e-12)
        assert 0 < rho < 1 and least <= before and low_rho <= rho
    step = steps(mesh)[f]
    assert 0 < step[BY_BEFORE] < 1 and step[NO_BEFORE] == 0 and np.isnan(step[BY_DENSITY]), step
    assert step[CHANGE] >= cells(mesh)[:, f, CHANGE].max()


def test_face_fallbacks_under_gravity():
    """x1 faces with gravity: totals below zero fall back to the cell beside
    the face or to the reference, and are no scale; a negative species is
    measured against the face's own total density, not its perturbation."""
    counted = {"dynamics__face-event-counts": True, "integration__redo": False}
    for key in ("off", "donor"):
        mesh = make(key, **counted)
        w = torch.zeros(7, 1, 1, N + 2 * G, dtype=torch.float64)
        w[0], w[4], w[5], w[6] = 0.1, 1.0e5, 0.2, 0.1
        w[[0, 4], ..., G + 6 : G + 8] *= 1.0e-2
        mesh.forward(mesh.initialize([{"hydro_w": w}])[0], 1.0e-6, 0)
        moved, before, rho, _, _ = cells(mesh)[1, COL["face_density"]]
        assert before < 0 and rho == before
        np.testing.assert_allclose(before + moved, 1.0e-3, rtol=1e-9)
        moved, before, rho, _, _ = cells(mesh)[1, COL["face_pressure"]]
        assert before < 0 and rho < 0
        np.testing.assert_allclose(before + moved, 1.0e5, rtol=0.1)
        got = buffer(mesh, "floor_sizes").numpy()
        assert got[1, COL["face_density"]] > 0

        mesh = make(key, **counted)
        w[0], w[4], w[5], w[6] = 0.1, 1.0e5, 0.2, 0.1
        w[0, ..., G + 6 :], w[4, ..., G + 6 :], w[6, ..., G + 6 :] = 1.0e-4, 30.0, 0.0
        w[5, ..., G + 6 : G + 9] = 0.9
        attempt(mesh, mesh.initialize([{"hydro_w": w}])[0], 1.0e-3)
        f = COL["face_species"]
        moved, before, rho, _, _ = cells(mesh)[1, f]
        assert before < 0 and moved == -before
        np.testing.assert_allclose(rho, 1.0e-4, rtol=1e-3)
        step = steps(mesh)[f]
        assert step[NO_DENSITY] == 0 and step[NO_BEFORE] >= 1 and np.isinf(step[BY_BEFORE]), step
        np.testing.assert_allclose(sizes(mesh)[1, f], moved / rho, rtol=1e-9)
        assert step[BY_DENSITY] >= sizes(mesh)[:, f].max() * (1 - 1e-9)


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
    clamp, step = cells(mesh)[1:, COL["dry_clamp"]], steps(mesh)[COL["dry_clamp"]]
    on = clamp[:, CHANGE] > 0
    assert np.array_equal(on, size[1:] > 0) and (clamp[on, BEFORE] == -clamp[on, CHANGE]).all(), clamp
    assert step[CHANGE] >= clamp[:, CHANGE].max() and np.isinf(step[BY_BEFORE]) and step[NO_BEFORE] >= 1, step


def thin_contact(mesh, speed):
    """A vapour contact in a flow that leaves the middle for the upper wall."""
    w = torch.zeros(7, 1, 1, N + 2 * G, dtype=torch.float64)
    z = torch.arange(N + 2 * G, dtype=torch.float64) - G + 0.5
    w[0], w[4], w[5] = 0.1, 1.0e5, 0.1
    w[1], w[2] = speed * torch.sin(np.pi * z / N), 5.0 * torch.sin(z)
    w[6] = torch.where(z < N / 2, 0.65, 0.05)
    return mesh.initialize([{"hydro_w": w}])[0]


def test_species_clamp_is_counted():
    """The clamp on the column solve's species transfers raises no retry: an
    accepted step in which it is the only one that acts has a record, with the
    size of what it withheld. Design A does not pass through that clamp."""
    still, f = {"forcing__const-gravity__grav1": 0.0}, COL["species_clamp"]
    mesh = make("off", **still)
    state = thin_contact(mesh, 40.0)
    rho = state[0]["hydro_u"][[0, 5, 6], 0, 0, G:-G].abs().sum(0).numpy().copy()
    # both clamps act in the rejected attempt, whose record stays apart
    assert attempt(mesh, state, 60.0)[0] == 1
    lost = counts(mesh)
    assert lost[:, f].any() and lost[:, COL["dry_clamp"]].any(), lost
    out = []
    text = printed(lambda: out.append(attempt(mesh, state, 30.0)))
    assert out[0][0] == 0
    assert "accepted, cells changed by floors: " in text and "species_clamp" in text, text
    got = counts(mesh)
    clamped = got[:, COL["species_clamp"]].copy()
    assert clamped[1:].sum() >= 1 and clamped[0] == 0, got
    got[:, COL["species_clamp"]] = 0
    assert not got.any() and float(buffer(mesh, "hydro.icorr.dry_clamp_step")[0]) == 0, got
    np.testing.assert_array_equal(totals(mesh)[0][:, f], clamped)
    np.testing.assert_array_equal(totals(mesh)[1][:, f], lost[:, f])
    # sizes: the withheld density, over the cell's total density at the start
    size, cell, step = sizes(mesh)[:, f], cells(mesh)[:, f], steps(mesh)[f]
    on = clamped > 0
    assert np.array_equal(size > 0, on) and np.isfinite(size).all(), size
    assert (cell[on, CHANGE] > 0).all() and (cell[on, BEFORE] == -cell[on, CHANGE]).all(), cell
    ratio = cell[on, CHANGE] / size[on]
    assert all(np.isclose(rho, r, rtol=1e-12).any() for r in ratio), (ratio, rho)
    assert step[CHANGE] >= cell[:, CHANGE].max() and np.isfinite(step[BY_DENSITY]), step
    assert step[NO_DENSITY] == 0 and np.isinf(step[BY_BEFORE]) and step[NO_BEFORE] >= 1, step
    np.testing.assert_array_equal(steps(mesh, True)[0][f], step)
    np.testing.assert_array_equal(amounts(mesh, True)[0][:, f], amounts(mesh)[:, f])
    assert (amounts(mesh)[on, f] > 0).all()
    run = printed(lambda: mesh.finalize(state, 30.0))
    kept = run.split("largest sum in one cell over an accepted step: ")[1].split("; largest sum")[0]
    assert kept.startswith("species_clamp ") and "run total" in kept, run
    # a small step cuts nothing, and design A never does
    for key, dt in (("off", 1.0), ("donor", 1.0), ("donor", 30.0)):
        mesh = make(key, **still)
        attempt(mesh, thin_contact(mesh, 40.0), dt)
        assert not counts(mesh)[:, COL["species_clamp"]].any(), (key, dt)


def test_face_floors_follow_the_event_counts():
    """The face columns split the step's face_floor.* counts by stage, if the
    deck counts them. No gravity: with it x1 faces have their own fallback."""
    low = {"dynamics__equation-of-state__pressure-floor": 0.98e5, "forcing__const-gravity__grav1": 0.0}
    for key in ("off", "donor"):
        for on in (True, False):
            mesh = make(key, **low, **{"dynamics__face-event-counts": on, "integration__redo": False})
            attempt(mesh, start(mesh, 60.0), 1.0)
            got = counts(mesh)[:, COL["face_density"]:COL["face_species"] + 1]
            step = buffer(mesh, "hydro.monitor_counters")[7:10].numpy()  # after the seven ef.* counters
            np.testing.assert_array_equal(got.sum(0), step)
            assert bool(got[1:, 1].any()) == on and not got[0].any(), (key, on, got)
            size = sizes(mesh)[:, COL["face_density"]:COL["face_species"] + 1]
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
