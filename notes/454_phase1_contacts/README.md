# DRAFT: phase 1 contact cases C2, C3, C4 and C7 (#454 study)

**Preparation only. No scored run has been made with these files, and nothing the rule scores was computed.** The rule is not yet agreed as a whole. A full run waits until it is fixed and its SHA is posted (R 74).

- **R** = [`rule-text-454.md`](https://github.com/cshsgy/snapy/blob/272b87be6bb6137ce28731823648c3c8c08a05b5/notes/454_net_flux_solve/rule-text-454.md) at cshsgy/snapy `272b87be6bb6137ce28731823648c3c8c08a05b5`, SHA-256 `34d7552c402de9d0167482e6bc08432b485794766e6867067e00824d8f0f3f67`. "R 23" is its line 23.
- **P2** = [`prototype-plan-454-v2.md`](https://github.com/jihenghu/snapy/blob/bce276513c5b7e7e091d7e7ae89e55ce84e82fca/notes/454_net_flux_solve/prototype-plan-454-v2.md) and **DR** = [`rule-draft-454-v2.md`](https://github.com/jihenghu/snapy/blob/bce276513c5b7e7e091d7e7ae89e55ce84e82fca/notes/454_net_flux_solve/rule-draft-454-v2.md), both at jihenghu/snapy `bce276513c5b7e7e091d7e7ae89e55ce84e82fca`. Line numbers of P2 and DR are those at 73ad89c81e5656987d78091b051bc6818a88644f; some have moved since.
- **S3** = [`454-part3-moving-contact.md`](https://github.com/cshsgy/snapy/blob/a719fc803cc7f48bcbe1302a8661119093be1f35/notes/454-part3-moving-contact.md) at cshsgy/snapy `a719fc803cc7f48bcbe1302a8661119093be1f35`: Sihe's published set-up of the same contacts. It is a precedent, not part of the rule.
- **Prototype:** jihenghu/snapy `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`, CPU, FP64. This branch adds this directory and `notes/454_phase1_c5` to it. **Final contact decks:** those in the commit that contains this file. Branch `canoe246-phase1-decks` stays at `aee8e3d89d2aabb11ff2a87696a2c8148e9956e2`, without these contact-deck fixes; this commit supersedes it for them.

## Files

| File | Use |
|---|---|
| `decks/c2.yaml`, `c3.yaml`, `c4.yaml`, `c7.yaml`, `c7_slab.yaml` | the decks: the C1 deck with `implicit-scheme: 1`, `face-event-counts: true` and R's values. As written: rule D, closure on |
| `run.py` | sets the arm, builds the starting state, steps, saves. Prints no result |
| `check.py` | checks saved names, shapes, types and the starting state |
| `wall.py` | the wall term for K1's vertical momentum. **AGREED by Sihe, Xinyue and Jiheng for C2, C3, C4 and C7 (plan choice O31).** No script here calls it |

`dynamics/acoustic-filter` (R 16) and `vic-cancel-counterflow` (R 39) are absent in every deck, and `run.py` stops if one is set.

## Build

From a clean checkout of the prototype, so that the package version ends in `+gf3ced0a`. A build from this branch has another version; `run.py` refuses it unless given `--other-build`.

```
git checkout f3ced0af4fbdfe593174af89bb7ae1f2b8123c47
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA=OFF -DNETCDF=ON -DBUILD_TESTS=OFF
cmake --build build --parallel 6
pip install --no-build-isolation --no-deps .
```

All arms use this one build. kintera 2.7.8.

## Arms

| Arm | Options | Status |
|---|---|---|
| closure on, rule D, P or B | `--rule D\|P\|B --closure on` | D is scored in C2 at -4 m/s, C3 and C4; P and B are reported beside it (Q6) |
| closure off, rule D, P or B | `--rule D\|P\|B --closure off` | **TEST ONLY** (R 12), set by an explicit Python call. C3 is judged against it; C2 and C4 report it |
| main | `--rule off --closure off` | the design A key off. It stands for main in the contacts (P2 265, O24). The closure stays off, because snapy refuses it with the key off (R 11) |

**D, P or B.** R does not name the face rules. DR 27: "The three face rules, D, P and B, are run and reported separately." P2 102 calls D "**provisional** (Xi); the final choice is open, O5". For C7, DR 201 says "rule D". So C2 to C4 run all three, and C7 runs D (Q6). D is `vic-net-flux: donor`, P is `flux-recon`, B is `recon`.

## Commands

`python run.py --list C2` (or `C3`, `C4`, `C7`, `all`) prints every command. With `--steps N` instead of `--full` a run is a short trial. One thread; redirect the output to keep the floor messages. `--out` must be a new directory.

| Case | Command | Runs |
|---|---|---|
| C2 | `python run.py --case C2 --rule D --closure on --wind=-4 --dt 27.5 --full --out OUT/NAME` | wind -4 and -40, dt 27.5 and 110 s: 4 in each of 7 arms, 28 |
| C3 | `python run.py --case C3 --rule D --closure on --lower 0.8 --g=-10 --seed 1 --full --out OUT/NAME` | lower 0.8 and 0.9, g -1e-6 and -10, seeds 1 to 3: 12 in each of 7 arms, 84 |
| C4 | `python run.py --case C4 --rule D --closure on --dt 110 --full --out OUT/NAME` | dt 27.5 and 110 s: 2 in each of 7 arms, 14 |
| C7 | `taskset -c N python run.py --case C7 --rule D --rounds 20 --out OUT/C7` | one session; again with `--deck decks/c7_slab.yaml` for the slab |

`run.py` refuses a contrast, gravity, wind, step or seed that is not in the rule.

## Starting state

| | Agreed text | In `run.py` |
|---|---|---|
| Dry gas | P2 397: "85 % H2 and 15 % He by mole" | the same |
| C2 | R 23: "0.65/0.05, g = 0, 384 x 500 m, 2200 s of simulated time, x1 ends driver-filled, scored at u = -4 m/s (downward)"; "The contact starts at mid-column (layer 192 of 384, 96 km)" | the same; 348 K, 1e5 Pa |
| C2, 40 m/s | R 23: "they are reported, not scored, with the step at which they are rejected" | -40 m/s (Q2) |
| C3 | R 25: "0.80/0.05 and 0.90/0.05, g = -1e-6 and g = -10, 5e-5 m/s noise, seeds 1-3, 20 x 110 s" | the same; column and ends from S3 (Q4) |
| C4 | R 27: "0.80/0.05, g = -10, 0.1 m/s drift + 5e-5 m/s noise seed 1, 2200 s"; "at 110 s and 27.5 s" | the same; the drift is downward (Q4) |
| C7 | R 37: "one full phase-1 stage ... on the C2 column with the design A key on in both arms", "both arms started from the same saved state" | C2 at -4 m/s, 27.5 s (Q8) |

**C2's end cells.** R 23 says only "x1 ends driver-filled". What is written there is agreed (Q1). `run.py` writes the three cells beyond each end, in `hydro_u` and `hydro_w`, before every stage. By default it writes the starting state of that end, unchanged in time: 0.65 vapour below, 0.05 above, 348 K, 1e5 Pa, velocity u.

**C3 and C4 noise.** R 25 and 27 give the amplitude and the seeds, and nothing else (Q3). `run.py` uses S3 64: "noise uniform in [-5e-5, +5e-5) m/s with `torch.Generator().manual_seed(seed)`", drawn as `2 * torch.rand((1, 1, 384), dtype=float64, generator=g) - 1`, times 5e-5. It is added to the vertical velocity of all 384 cells, after the column is balanced.

## What is saved

One directory per run: `run.npz` (or `cost.npz`), `meta.json` and the deck used. The `.npz` files are uncompressed NumPy archives, FP64 for values and int64 for counts. K = number of attempted steps, rejected ones included. Variables in order: dry-gas density (`u`) or total density (`w`), x1, x2 and x3 momentum or velocity, total energy or pressure, He, H2O (partial density in `u`, mass fraction in `w`). SI units; interior cells only, layer 0 at the bottom.

| Array | Shape | Content | For |
|---|---|---|---|
| `step`, `attempt`, `dt`, `time`, `redo` | K | nominal step, attempt within it, step length, time after it, snapy's answer (0 accepted) | R 23, 25 |
| `start_u`, `start_w` | 7,1,1,384 | the starting state | |
| `ends_u`, `ends_w` | 7,1,1,6 | starting state of the 3 cells beyond the lower and the upper end; what `hold` writes in C2 | R 23 |
| `u`, `w`, `temperature` | K,7,1,1,384 (`temperature` K,1,1,384) | after the attempt, temperature from snapy's own equation of state. After a rejection, the restored start of the step | R 23, 25, 27 |
| `stage_u` | K,3,7,1,1,384 | after each stage, before the accept or reject decision | R 43, 45 |
| `stage_f1` | K,3,7,1,1,385 | the register's x1 flux of each stage on all faces, per area and second; the first and last are the ends | R 43, 45 |
| `stage_f1_solve` | K,3,2,1,1,385 | the part of `stage_f1` that design A's solve added, same faces and units: row 0 dry gas (H2), row 1 the sum over H2, He and H2O. NaN with the key off, see below | DR section 4 |
| `stage_net_flux_stats` | K,3,4 | four counters of design A's solve after each stage, see below. FP64; NaN in every entry with the key off | Q7 |
| `floor_counts`, `_sizes`, `_amounts`, `_cells`, `_steps`, `_partial` | K first | the floor record of each attempt | R 49-61 |
| `floor_totals`, `_size_totals`, `_amount_totals`, `_cell_totals`, `_step_totals`, `_partial_totals`, `_attempts`, `_reference` | first index: accepted, rejected; `_reference` is mass, energy, pressure x volume at the start | the record over the run, zeros included (P2 257) | R 49-61 |

The columns of the floor arrays are in `docs/user_guide/execution.rst` of the prototype. The step's exports are the stage fluxes at the ends combined with the Runge-Kutta weights in `meta.json`; the gravity impulse follows from the densities of the stage inputs in the same way.

**`stage_net_flux_stats`** is the prototype's buffer `hydro.icorr.net_flux_stats`. Lines below are in `src/implicit/` at `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`: H = `vic_net_flux_impl.h`, C = `vic_net_flux.cpp`.

| Entry | Meaning | Lines |
|---|---|---|
| 0 | largest number of passes any solve needed to settle the donor sides (1 to 29) | H 46, 72, 144; C 409 |
| 1 | solves whose donor sides did not settle; the last pass was kept | H 47, 280-290; C 410 |
| 2 | **cuts:** pairs of cell and gas whose outflow through inner faces exceeded what the cell holds and was reduced | H 48, 320; C 411 |
| 3 | pairs of cell and gas already below zero before the vertical transfer | H 49, 314; C 412 |

- **Cumulative within a step.** snapy sets all four to zero at the start of every attempt (`implicit_hydro.cpp:314`, called at `meshblock_advance.cpp:208`). Entry 0 is a running maximum, entries 1 to 3 are running sums. The cuts of stage s are entry 2 after s minus entry 2 after s - 1.
- **They cannot tell where a cut is.** Entries 1 to 3 are sums over the cells, gases and columns of the block. A cut at an end cell and a cut in mid-column look the same.
- A column whose solve fails is not counted (C 365-368, 381-384). The step is then rejected.
- **Key off:** the buffer does not exist, so the array is NaN. It is not zero, which would read as "no cut". Main's own clamp is in the floor record.

**`stage_f1_solve` and the one-transfer count.** DR section 4 (read at jihenghu/snapy `1da64a77f5219965374c21cd7130ef0aca1c5db1`, lines 93-107) counts faces with two opposing gas transfers. It does not say whether the contact runs are counted: line 93 points to test T6, and line 167 reports T1 to T6 apart from the phase 1 lines. DR section 4 of the version linked above settles it (O35, agreed): the one-transfer row for the key-on C2, C3 and C4 runs is reported only. It cannot fail a run, and no phase 1 line waits on it. It reads "not computed" until the explicit He and H2O transfers and the solve's own net transfer are rebuilt from saved data and checked. Section 4 is scored in T6 only. The count is made in every accepted step, for each face rule. Key-off runs are not counted. The files hold what the driver can read:

- F_n, the final transfer of each gas: rows 0, 5 and 6 of `stage_f1`, times dt.
- The explicit transfer of H2: row 0 of `stage_f1` minus row 0 of `stage_f1_solve`. The explicit sum over the gases: rows 0 + 5 + 6 minus row 1. From the prototype's buffers `hydro.K_vic_mass_dry_1` and `hydro.K_vic_mass_total_1` (C 457, 466).
- **Missing: the explicit transfers of He and H2O one by one,** which the scale X needs. The solve holds them in a private member without a buffer (`_nf_total`, C 205). Also missing is the solve's own net transfer F: `K_vic_mass_total_1` is formed from the gas transfers (C 443), so it is no independent check of their sum.

**PROPOSED:** if the contact runs are to be counted, He and H2O can be recomputed afterwards, without a solver change: one explicit evaluation of each saved stage state in a block with `implicit-scheme: 0`. X only sets the threshold, so the round-off of that rebuild (below) does not matter for it. Not done here, and tested for H2 and the sum only.

`meta.json`: `status` (a short run says SHORT and unscored; a full-length one says FULL and that the driver computed no score), arm, TEST ONLY label, prototype SHA, build options (text given by the user), package versions, SHA-256 of the libraries, deck, deck used and driver, filter state, every setting, and how the run ended.

`cost.npz` (C7): `stage_ns` [rounds, 3] and `redo` [rounds, 3] for closure on, closure off, closure off again; `load` [rounds, 3], the machine's load averages; `saved_u`, `saved_w`, the common state with ghost cells; the floor totals of each arm. Raw times only. The order of the three rotates each round, and each arm takes one untimed step first. The clock covers stage 1 of 3; writing the ends and restoring the state are outside it.

## Questions Q1 to Q10, agreed

Each is a visible setting or a line in `run.py`. **All ten answers are agreed** by Sihe (1798333267.239469), Xinyue (1798334407.732799) and Jiheng.

| | Not settled in the texts | Agreed (the default) | Reason | Setting |
|---|---|---|---|---|
| Q1 | What the driver writes beyond C2's ends | the starting state of each end, constant | With g = 0 it is the exact solution at both ends for the whole run: the contact moves 17.6 layers at 4 m/s and 176 of 192 at 40 m/s. No error of the run feeds back through the inflow. The alternative, copying the end cell, is what the prototype's test does (`tests/test_vic_net_flux_solve.py`, `Pair.fill`) | `--ends hold\|copy` |
| Q2 | Sign of the 40 m/s runs | -40 m/s | same direction as the scored runs. DR 68-77 tried upward flow, and a few downward | `CASES` |
| Q3 | Noise: distribution, generator, field, cells | uniform in +-5e-5 m/s, torch generator, vertical velocity, all cells | S3 64 and 66 state exactly this for the drift and rest runs that R's cases come from | `--noise-kind`, `--noise` |
| Q4 | C3 and C4: number of layers, columns, ends, balance, sign of the drift | 384 x 500 m, one column, reflecting ends, 348 K, balanced by `snapy.balance_column`, drift downward | S3 64 and 66 (384 x 500 m, `balance_column`, `w[1] = -drift + noise`). P2 372 says the decks are built from the C1 deck, which has closed ends. R 43 needs closed columns for K1 | deck, `start()` |
| Q5 | What follows a rejected step | stop, and record the step | R 25: "A run that ends before step 20 does not pass C3". The rule names fixed steps. Halving, as snapy's own loop does, would change them. For main it could be added as a second, labelled run | `--on-reject stop\|halve` |
| Q6 | Whether P and B decide anything | all three are run; the verdict line of each case is D's, P and B are reported beside it | D is provisional (P2 102). If O5 changes the rule, the runs exist already | `--rule` |
| Q7 | How the wall pressure of the implicit solve enters K1's vertical momentum | compute it from the saved stage states with the solve's wall row, and agree the formula before the first scored run | `stage_f1` holds only the explicit part for vertical momentum and energy: the solve books its own part as cell amounts (`src/implicit/vic_net_flux.cpp:467-474` at the prototype), and no buffer gives it at the walls. A formula with its limitation is below, "Wall term": **AGREED by Sihe, Xinyue and Jiheng for C2, C3, C4 and C7 (plan choice O31)**. K1's vertical momentum stays "not run" until all three have confirmed that row (O34). Mass, m2, m3, E + P and K2 do not need it | none |
| Q8 | C7: wind sign, stage, and which arm makes the saved state | -4 m/s, stage 1, closure on for the 10 warm-up steps | R 23 scores downward; DR section 8 says "C2 at -4 m/s" too. Its "after 10 warm-up steps; one full stage timed" does not say which | `--warm-arm`, `--warm` |
| Q9 | Status of the main arm in C2 to C4 | reported, not scored, with the step at which it is rejected | R scores these lines with the key on only. In the trials most main runs were rejected at once (below) | `--rule off` |
| Q10 | Size of the 2-D slab | 384 x 64 cells, 100 km wide each, identical columns | S3 61 timed 384 x 64; the C1 deck's x2 extent is 6400 km | `decks/c7_slab.yaml` |

## Wall term (Q7)

**AGREED by Sihe, Xinyue and Jiheng for C2, C3, C4 and C7 (plan choice O31).** K1's vertical momentum stays "not run" until all three have confirmed that row (O34), and no script here computes, prints or plots it on the contact decks. `wall.py` holds the same formula as functions only. It is for the design A key on, not for main.

Per unit horizontal area of one column, x1 upward, SI units. Each stage has weights w0, w1, w2 (`rk3_weights`) and the implicit step h = w2 dt. u0 = the step's start, u_in = the stage's input, u_out = `stage_u`.

```
X = (u_out - w0 u0 - w1 u_in) / w2          the stage's increment for the full dt

From u_in, in the bottom (b) and top (t) cell:
  gas densities r_s, rho = sum r_s, velocity v, K = |v|^2/2, T, p
  k = sum(R_s r_s) / sum(c_s r_s), c_s = cv of gas s;  Z = sqrt((1+k) p rho)
From X, in the same cell: dr_s, drho = sum dr_s, momentum dm, energy dE

dv  = (dm1 - v1 drho) / rho
dp  = k (dE - v.dm + K drho) + T sum_s (R_s - k c_s) dr_s
W_b = + h (dp_b - Z_b dv_b)                 impulses of the walls [Pa s]
W_t = - h (dp_t + Z_t dv_t)

Q = dt (F_b - F_t) + g dz [dt sum(rho) + h sum(drho)] + W_b + W_t      each stage
change of sum(m1 dz) = Q1/6 + Q2/6 + 2 Q3/3                            one step
```

F = row 1 of `stage_f1` at the end faces, the explicit wall pressure included; g is negative. Wall rows: H 225-233; k, T, Z: H 98-99; pressure row: H 129-137 and 178-181.

T = (E - rho K - sum_s(e0_s r_s)) / sum_s(c_s r_s), from the state the stage starts from; dE = dE_state - sum_s(e0_s dr_s). E is the stored total energy per volume, dE_state is its increment in X, and e0_s is `hydro.eos.u0` in J/kg, not the step's start u0 above. `wall.py` leaves the e0 terms out, so it is exact only for e0 = 0, as in these decks.

**Limitation.** The formula can be wrong in a stage where the transfer limit cuts a transfer near an end: through the first or last inner face and, with gravity, also through the next two. The counts in `stage_net_flux_stats` show that a cut happened, not where. A step is "not determined" if entry 2 or entry 3 is above 0 after the third stage of the accepted attempt; the count restarts with each attempt. A step with a floor that is not exempt under F3 is also "not determined", even if the count is 0.

**Tested** on a separate 32-layer column, never on the decks here:

- Against the solve's own value, taken from a private recording build: at most 6.5e-16 of the explicit wall impulse without a cut (limit 1e-14, set beforehand).
- A cut out of the bottom cell: wrong by up to 7.2e-5. A cut into it from the next cell: up to 5.0e-5. A cut in mid-column: still right, at most 8.4e-17. Entry 2 rose in each of these stages and in no other.

## Checks made

**With the files as they are now** (status text, `stage_net_flux_stats`, `stage_f1_solve`), same build as below, no temperature error, growth, conservation, timing or cut count read:

- Six short runs, 3 steps each (2 rounds for C7), pass `check.py`: C2 `--rule D --closure on --wind=-4 --dt 27.5`; C2 `--rule P --closure off --wind=-4 --dt 110`; C3 `--rule B --closure on --lower 0.8 --g=-10 --seed 1`; C4 `--rule D --closure on --dt 110`; C4 `--rule off --closure off --dt 27.5`; C7 `--rule D --rounds 2`.
- Every array that the `run.py` of `ea348c8f361ed8f6e0d2f4d9991bcb0a58be7294` saved is bitwise the same in all six: 28 of 28 in C2 to C4, 27 of 27 in C7. C7's clock times and machine load were not compared.
- `check.py` refuses eight files made wrong on purpose (wrong status text, wrong `stage_f1_solve`).
- `stage_f1_solve`, on the separate 32-layer column only, rules D, P and B, closure on and off, 3 steps: `stage_f1` minus it equals the explicit flux of a second block without the solve, for H2 and for the sum of the gases, to 6.3e-16 of the largest transfer (limit 1e-12) when that block gets the same input bit for bit. When its input is rebuilt from the saved `stage_u`, the gap is 2.6e-12 to 4.6e-12, above that limit.

**The checks below were made at `ea348c8f361ed8f6e0d2f4d9991bcb0a58be7294`** and not repeated in full.

Clean build of the prototype (package `3.2.18.dev18+gf3ced0a`), kintera 2.7.8, torch 2.10.0, one thread per run, CPU, 2026-12-26. All trials are unscored; no temperature error, growth, conservation or timing was computed or read.

- **All 126 commands of C2, C3 and C4 start**, with `--steps 3` in place of `--full`. C7 ran with 2 rounds, its slab with 1.
- **Files:** names, shapes and types as stated above in all 135 trial directories. An accepted attempt keeps the state of stage 3; a rejected one restores the start of the step.
- **Starting state:** contact below and above layer 192, vapour, 15 % He by mole, 348 K within 1e-6 K, 1e5 Pa (g = 0), wind and noise range as in the table. With g = -10 the pressure at the first layer centre is 9.9e4 Pa, as in the C1 deck's own column. Lowest H2: 0.25919 (C2, C7), 0.14811 and 0.07405 (C3), 0.14811 (C4), as P2 389-391 expects. The seven arms of a case start bitwise the same.
- **Seeds:** C3 at 0.80, g = -10, seeds 1 to 3, and C4 at 110 s, each run twice: start and all three steps bitwise the same. Different seeds differ.
- **Ends:** `hold` and `copy` write what they state, in both arrays. `--noise-kind normal` and `--on-reject halve` run.
- **Label:** the TEST ONLY line is in the log of every closure-off run with the key on, and in no other.

**Seen in the trials, before the rule is fixed:**

- **With the key on,** C3, C4 and C2 at -4 m/s take their 3 steps in every arm. C2 at -40 m/s is rejected at step 1 in all 12 runs, as DR 69 found for upward flow.
- **Main is rejected within 3 steps in 16 of its 18 runs:** all 12 of C3; C4 at 110 s; C2 at -4 m/s and 110 s, and at -40 m/s with both steps. Only C2 at -4 m/s and C4, both at 27.5 s, take 3 steps. **So with fixed steps main gives almost nothing to compare with** (Q5, Q9).

**Not checked:** any full-length run, the C7 session on a quiet machine, another machine or torch version (the noise depends on torch's generator), CUDA, and Q7.
