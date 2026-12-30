# K1 and K2 on the saved runs (#454 study, phase 1)

**K1 and K2 have been scored on the real runs, with the rule at `25cd9e3b964c1ebb8a9c85e58509c0bac6cbd71d` (DR below).** C2 to C4, K1 and K2: 158 of 158 scored rows pass, at `969651be6983241462ca6bc5efd51edfd063a20f` (`k1k2-c2-c4-results-454.md`). C5, K1 (m1 only): 8 of 8 scored rows pass, at `dc89e2ab7a2096d3165786d9317f3a482c31e375` (`k1-c5-results-454.md`); **C5 itself stays NOT PASSED.** The tests use made-up numbers only.

- **DR** = `notes/454_net_flux_solve/rule-draft-454-v2.md` at jihenghu/snapy `25cd9e3b964c1ebb8a9c85e58509c0bac6cbd71d`, SHA-256 `5a8be08fbe79e9d35279de74fcf036aaf38b709e52545b49f665f1d2ed73eb5e`.
- **R** = `notes/454_net_flux_solve/rule-text-454.md` at cshsgy/snapy `ae3ac6e2e5a21eef3dceb389e402932ffe7aac5c`, SHA-256 `64efe95e6309193bcbf81d5d9f9f741ed2af1f49d8b31e589056eb66cf0a9833`.

**Script:** `score_k1k2_v2.py` at XinyueWang05/snapy `9c037bff2dc03cd9b18ebc3925717ce42e560d2f`, SHA-256 `524e6dac6234ff1671569d2e580c3ecb18c00d52a41a880e12b0a679978e2337`. Its head names no DR commit; it refers to this file. Against the DR commit this file named before, `e0aee34c898112956bb964ed35168409912a1fdd`, only lines 24 and 280 changed and no line moved, so every DR line number in the script and here still holds. Sihe read the script diff from `2bfd1b2bb533fedb81c4d9848e9c43e2bc279e7d` to this commit and found nothing to change (1798633365.099569).

| File | Use |
|---|---|
| `score_k1k2_v2.py` | K1 with vertical momentum (m1), and K2, from saved C2, C3, C4 and key-on C5 runs. Its head lists what is scored and the exit status |
| `test_score_k1k2_v2.py` | tests on made-up runs |
| `sha256-c2.txt`, `sha256-c3.txt`, `sha256-c4.txt` | the SHA-256 lists saved when those runs were made |

```
python -m pytest -q test_score_k1k2_v2.py
python -I score_k1k2_v2.py --check-only --c2 C2RUNS sha256-c2.txt --c3 C3RUNS sha256-c3.txt --c4 C4RUNS sha256-c4.txt
python -I score_k1k2_v2.py --scored     --c2 C2RUNS sha256-c2.txt --c3 C3RUNS sha256-c3.txt --c4 C4RUNS sha256-c4.txt
python -I score_k1k2_v2.py --scored     --c5 C5RUNS C5LIST
```

`--check-only` tests hashes, records, array names and gas constants, and stops before any conserved quantity is formed.

**Versions saved with the C2, C3 and C4 runs:** kintera 2.7.8 in all 126 records (`package.kintera` in `meta.json`). **No pyharp version was saved in any of them**; pyharp is the source of the atomic masses (DR 305). The script prints both.

**Floors in rejected attempts (R 51)** are printed for each run, from `floor_counts`, as information only. They change no label, tally or exit status.

## Exit status, and what counts as a result

| Status | Meaning |
|---|---|
| 0 | every scored row passes |
| 1 | a scored row is a MISS. **Python also ends with 1 after a script error** |
| 2 | no MISS, but a scored row reads NO PASS (not finite, ended early, or no accepted step), or a run is missing, or no row is scored. A wrong command line also ends with 2 |
| 3 | none of these, but a scored row is OPEN, MARKED or not determined |
| 4 | stopped: a wrong file, hash, record or gas constant |

NO PASS counts as "not a pass" exactly like a MISS and never ends with 0. **Only an output with the final `scored rows` line is a result.** A 1 without that line is an error, not a MISS.

**A stop gives no result and is never counted as a pass.** With C2 to C4 this includes a record without `w`, `stage_f1_solve` or `time` (script line 222), and, with the key on, a cut counter that is not finite after stage 3 of an accepted step (line 278). The first comes before any row is printed. The second can come after the rows of other runs were printed; those rows are no result either.

## The final rule for the scales

DR line 24, word for word:

> - No tuning between runs. **All three of us agree to a line's texts before any scored run of that line, and those texts do not change after its first scored run** (R section 4). One exception is K1's vertical-momentum row, under the conditions in O34. *(Xinyue 1798335184.)* A second exception, for C2-C4 only: the own (normal) scale of the mass, E + P and K2 rows, as defined in line 280. It was fixed before any K1 or K2 value of C2-C4 was computed. The closed-end E + P sentence in line 280 is also an exception, for C2-C4 only. C5 rows already scored keep their result.

DR line 280, word for word:

> - **Where two scales both decide a row:** pass on both scales is a pass; pass on the sound-speed scale with a miss on the case's own scale is OPEN; a miss on the sound-speed scale is a miss, even if the own scale passes. For vertical momentum, only the one scale named in this section for each case or deck decides; a second scale printed beside it changes no outcome. **The own (normal) scale for vertical momentum is one number per step:** the sum over cells of |m1_i| dz before the step, plus, for each wall, the absolute value of its impulse over the whole step, plus the absolute value of the gravity impulse over the whole step. Each impulse is first summed with its signs over stages (weights 1/6, 1/6 and 2/3) and columns, a wall's explicit and implicit parts together; the walls are never netted. The scales for horizontal momentum do not change. In C2-C4, the other rows judged on their own (normal) scale (mass, E + P and K2) also have one scale per step: the absolute values of the row's own quantity in the cells before the step, plus the export through each column end. For E + P, E and P are added in each cell before the absolute value is taken. Each end's export is summed with its signs over stages and columns before its absolute value is taken; the two ends are added, never netted. In C2-C4, if gas crosses a closed column end in any accepted step of a run, that run's E + P row is OPEN instead of a pass or a miss, whatever its residual, because no export of P is defined there. NO PASS outcomes stay as they are, a floor that marks the run still adds MARKED, and the mass and K2 rows are not affected. This does not apply to a run with a value that is not finite in its starting state or in any accepted step: in C2-C4 all its scored K1 and K2 rows read NO PASS, not finite, with or without a crossing or a cut step, and a floor that marks the run still adds MARKED. No K1 or K2 value is formed or reported for such a run, even where line 22 asks for it. For a closure-on run this outcome counts against the closure exactly as a miss does; for C3's closure-off arm its meaning stays as in line 22. C5 rows already scored are not scored again.

## Runs that are not finite (C2 to C4)

DR line 280 above. The test is `run.finite`, script lines 245-250. `main()` reads it at line 530, before any residual, scale or sum is formed.

**In the test:** `start_u`, `start_w` and `floor_reference` (mass, energy and pressure times volume at the start); and of every accepted step `dt`, `time`, `u`, `w`, `stage_u`, `stage_f1` on all faces and, with the key on, `stage_f1_solve`. Attempts that were rejected do not count.

**Left out.** RUN = `notes/454_phase1_contacts/run.py` at XinyueWang05/snapy `04253071dc96c288b1d8708df6e1c89e68d34127`, the recorder of these runs. EF = `src/eos/ef_status.hpp` at the prototype `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`.

| Left out | Reason | Code |
|---|---|---|
| the solve's own fluxes, `stage_f1_solve`, with the key off | never filled: there is no solve, and the recorder writes NaN everywhere | RUN 164-165 |
| the cut counters, `stage_net_flux_stats` | with the key off never filled, NaN everywhere. With the key on they are sums and a maximum of whole numbers, kept up over the stages; a value that is not finite after stage 3 of an accepted step stops the script | RUN 155-156; script 278 |
| the floor records other than `floor_reference` | +inf and NaN are marks there, such as "no scale" and "not recorded", not values of the run. The script uses these records only to decide whether a floor is exempt | EF 82-83, 125-126, 145-147, 329-339, 345-346, 371-384, 412-416; script 291-314 |

**"Not finite" means any value the script reads from the starting state or an accepted step, except the listed entries the recorder never fills, and the floor records other than `floor_reference` and the cut counters, which have their own handling.**

That handling, as the script does it (R = the rule text named at the top, its lines 51-60 are quoted in DR section 5):

- **Every floor counted in an accepted step marks the run** (script 287), unless its whole floor type is exempt in all accepted steps of the run (309-312). `nan`, `temperature`, `forcing`, `dry_clamp` and `species_clamp` are never exempt (78-83, 313; R 60).
- **These entries decide the exemption** (78-83, 299-308). A NaN, +inf or "not recorded" (-1) there means not exempt, so the run reads MARKED:
  - `density`, `species`, `species_roundoff` and `w_species`, together: `floor_partial` entries 1 and 2;
  - `w_density`, `w_pressure`, `face_density` and `face_pressure`: `floor_steps` entries 2 and 4;
  - `face_species`: `floor_steps` entries 1 and 3;
  - `floor_amounts`, for all of these but the face floors (R 56, 57). They are divided by `floor_reference`, which is itself in the finite test.
- **Marks in other entries do not make the run read MARKED,** because they are not the scale that R names for that floor. Example: `floor_steps` entry 1 is the change divided by the cell's total density. For a pressure that ratio has no meaning, so the recorder writes NaN whenever a pressure floor changed something (EF 125-126, 345-346). R 55 and 60 take the cell's own pressure as the scale, which is entry 2. A pressure floor within 1e-13 there and in the run total is exempt, and the run is not marked. `floor_sizes` and the totals are loaded but never looked at.
- **Cut counters, key off:** NaN, not looked at; no step is "not determined" because of them (278, 279).
- **Cut counters, key on:** only the values after stage 3 of accepted steps are looked at (277-279). One that is not finite stops the script. Entry 2 or 3 above 0 makes the step's vertical momentum "not determined" (DR 74).

**Read or dropped, and not tested:**

| Entry | Saved as | Reason | Code |
|---|---|---|---|
| `temperature` | FP64 | the script drops it by name and never loads it, so it cannot affect a score. It is computed again from the saved `hydro_u` (`u`, which is tested) with the equation of state | script 233; RUN 169-171, 241-242 |
| `ends_u`, `ends_w` | FP64 | dropped in the same way. They are the three ghost cells beyond each end of the starting state: `ends_w` copies the end cells of `start_w`, which is tested, and `ends_u` is computed from it | script 233; RUN 124-125, 226 |
| `floor_cells`, `floor_cell_totals` | FP64 | dropped in the same way. +inf means "none" in them | script 233; EF 117-118, 311-316 |
| `step`, `attempt`, `redo` | int64 | indices and a flag; an integer cannot hold inf or NaN | RUN 258-259 |
| `floor_counts`, `floor_totals`, `floor_attempts` | int64 | counts; an integer cannot hold inf or NaN | `src/mesh/meshblock.cpp` 245-250, 287 at the prototype; RUN 245, 257 |
| `stage_net_flux_stats` | FP64 | these are the cut counters above, with the key on and off; there is no other array of this kind | RUN 151-156, 239, 241 |

**Gravity** is not in the test either. It is a run setting, read from the deck, not a value of the starting state or of a step.

**Order of the work.** The real C2 to C4 files were opened before the final script commit, comparing only whether each run counts as finite with and without `w`, `stage_f1_solve` and the inner faces of `stage_f1`. The two readings agreed in all 126 runs, the exclusions did not change afterwards, and no K1 or K2 value was computed. `time` and `floor_reference` were added to the test after that comparison, from the code.

**Count after the script commit was pushed:** 28 C2, 84 C3 and 14 C4 runs checked; 0 have a value that is not finite in anything the test covers.

## The own scale of vertical momentum (m1)

Agreed by Jiheng, Sihe (1798625812.154999) and Xinyue. The text is in DR line 280 above.

It alone decides m1 of C4 and `jupiter_crm_dry_small`. The two sums used before, and what they would have given, are printed as information only.

## The own scale of mass, E + P and K2

Agreed by Jiheng (1798625967.652629), Sihe (1798626112.328949) and Xinyue. The text is in DR line 280 above.

One number per step alone decides these rows:

- the absolute values of the row's own quantity in the cells **before the step**, times the cell volume. For E + P, E and P are added in each cell first;
- plus the absolute value of the export through the bottom end, plus that through the top end. Each export is first summed with its signs over the stages (weights 1/6, 1/6 and 2/3) and the columns. The two ends are added, never netted.

The two sums used before, and what they would have given, are printed as information only. The horizontal momentum rows are not changed.

**Sihe's note on C5:** with `--c5-rows all` on a C5 deck with more than one column, this scale would miss the exports through the x2 sides. That option is not used, and C5 is not scored again.

## Where the texts leave a choice

DR lines 280 and 281 have since settled points 2 to 5 for m1, mass, E + P and K2, and point 10 for C2 to C4.

| # | Lines | Unclear | What the script does |
|---|---|---|---|
| 1 | DR 26, R 43, R 45 | D gives the verdict, but every key-on run counts as scored, and C5 was scored for D, P and B | scores D only. P and B rows read "reported" and do not count in the exit status or in "not a pass"; the tally by rule still shows how they stand |
| 2 | DR 279, DR 280, R 43 | cell values before or after the step | m1, mass, E + P and K2: before the step (single scales, above). Horizontal momentum that is not zero at the start: computes the smallest and the largest scale; if only one passes, the row is OPEN |
| 3 | DR 279, DR 280, R 43 | absolute exports: per stage or per step, per column or per wall | m1: for each wall, the absolute value of its impulse summed with signs over the stages and columns of the step, explicit and implicit parts together. The walls are never netted. Mass, E + P and K2: the same for the export through each end. Horizontal momentum that is not zero at the start: smallest and largest, as in 2 |
| 4 | DR 279, DR 280, DR 288, R 43 | absolute gravity impulse: of the sum, or cell by cell and stage by stage | m1: the absolute value of the whole sum of the step |
| 5 | DR 281 | named only `straka_key` for the x2 wall fluxes at first; now it names `straka_single_key` too, which has the same walls | adds them for both. A periodic side is no boundary in m1 |
| 6 | DR 280 | pass on M c with a miss on the own scale is OPEN; the C5 script at `224fa71e1f04681171ae43a60c25ee580e00acb8` calls that a miss for m2 of `jupiter_crm_dry_small` | follows DR 280, only used with `--c5-rows all` |
| 7 | DR 282-288 | whether the C5 rows scored before (mass, m2, m3, E + P, K2) are to be repeated | computes only m1 for C5; `--c5-rows all` repeats the others |
| 8 | DR 291 | C2, C3 and C4 files hold no gas constants | uses the `counterflow_uniform` values of DR 298-300, after the deck's species list was found to be exactly those gases and its `reference-state` `Tref` to be 0. **These constants are inferred from the deck, not read from the run files**; the output says so. It stops if a species of the deck sets `u0_R` (kintera 2.7.8 reads the field only there, `src/species.cpp:178`), or if the saved kintera version is not 2.7.8 |
| 9 | DR 75, R 51 | a floor that is not exempt makes the step "not determined" and the run "marked" | prints both |
| 10 | DR 79-80, DR 280 | E + P if gas crosses a closed end | C2 to C4: a run that is not finite reads NO PASS, not finite; then a crossing in a run that ended early reads NO PASS, ended early; any other crossing reads OPEN, whatever the residual. A floor that marks the run adds MARKED in front. Any gas flux at a closed end that is not zero, in an accepted step, is a crossing; there is no threshold. The largest one is printed as information. If all saved values are finite but the ratio of residual to scale is not, the row stays a miss (C3 with the closure off: NO PASS, not finite). C5 tests for a miss first, as before, and only then for a crossing. C2 has open ends and g = 0, so its P is 0; its K1 rows are reported only |
| 11 | R 45 | which gases are condensable | H2O only, as in C5 |
