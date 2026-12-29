# Scoring script for C1 to C4 and the C1 driver (#454 study, phase 1)

**No real C1 to C4 case has been run or scored with these files.** A line is scored only after Sihe, Xinyue and Jiheng have confirmed its texts (R 74).

- **R** = `notes/454_net_flux_solve/rule-text-454.md` at cshsgy/snapy `ae3ac6e2e5a21eef3dceb389e402932ffe7aac5c`. "R 21" is its line 21.
- **DR**, **PLAN** = `rule-draft-454-v2.md`, `prototype-plan-454-v2.md` in the same folder at jihenghu/snapy `9a08bef3d3da0d1d30e7eb6effd1753f9e9a3c2b`.
- **Contact files** = `../454_phase1_contacts/` at jihenghu/snapy `b5e7f6d1bde874696659804cf96f7d3b82bd3413`, unchanged here.

| File | Use |
|---|---|
| `run_c1.py` | runs C1 and saves raw states and the floor record. Computes no score |
| `score.py` | scores one line, C1, C2, C3 or C4, from saved runs. Never steps snapy |
| `test_score.py` | tests of both on made-up numbers |

```
python run_c1.py --load-only                        # build and initialize C1's block, no step
python run_c1.py --full --out RUNS/C1               # the C1 run
python -I score.py C1 RUNS --prototype FULL_SHA     # the same for C2, C3, C4; FULL_SHA can only be A4's
python -m pytest -q test_score.py
```

`score.py` prints every value unrounded, the floors of every run, and the SHA-256 of every file it read. Its exit status:

| Exit | Last line | Meaning |
|---|---|---|
| 0 | PASSED | every deciding row has one run that can be scored, and it passes |
| 1 | NOT PASSED | a deciding row has one run that can be scored, and that run does not pass |
| 2 | NO VERDICT | neither of the two; see below |

## NO VERDICT (exit 2)

**Exit 2 is neither PASSED nor NOT PASSED. A caller must not treat it as either**, for example with `if score.py ...; then ... else ...`, which takes 2 for a failure. Nothing in this folder or in `../454_phase1_contacts/` calls `score.py`, except `test_score.py`, which tests for 0, 1 and 2 separately. Python also ends with 1 if a script crashes, and with 2 after a wrong argument; then there is no last line "C1: ...". So a caller reads the last line together with the exit status.

Agreed by Sihe, Xinyue and Jiheng: these three cases have no verdict. The last line names each one that applies, with the set-up and the directories (418-435). The points under the table say how the script applies them. All three have since agreed to the fourth, `duplicate closure-off runs`, too.

| Printed | When |
|---|---|
| `duplicate scored runs` | two or more runs that can be scored for the same deciding row, whether they pass, fail or differ. Each keeps its row in the table, with its directory, its values and its outcome, so a failure is not hidden |
| `no scored run` | a deciding row has no run that can be scored: none is there, or those that are there are damaged or refused (then they are named). Also if the two arms of a C3 row come from different builds |
| `unreadable run beside a pass` | a row passes, but a directory in RUNS cannot be read, or a run in RUNS is refused, whatever row its record claims |
| `duplicate closure-off runs` | C2 and C4: a deciding run has two or more closure-off runs of A5 that can be used |

- **What a duplicate is** (288-299). Two runs for the same required set-up: arm, contact, gravity, wind, step length and seed. The several runs that C2, C3 and C4 need are different rows, not duplicates. In C3 the closure-off arm is required too. Intact runs that are only reported (40 m/s, rules P and B), one or more, do not touch the verdict.
- **C1 has one row.** Every C1 run in RUNS is for that row, also one with another set-up, unless its files show that the closure is off. Such a run is only reported (325-328).
- **A run whose files do not show if the closure is on** (93-110, 493-500). `meta.json` says neither on nor off; or it says on and `deck-used.yaml` has no `consistent-temperature`; or the deck has the key without true or false, or no section for it. It cannot be told which run this is, so it has no row, never decides, and is treated as a directory that cannot be read: beside a pass NO VERDICT. The same in C1 to C4. The drivers leave the key out when the closure is off, so a record that says off and a deck without the key do show closure off.
- **A damaged or contradictory second run** cannot be scored, so it is no candidate. "Damaged": a file is missing or cannot be read. "Contradictory": its files do not agree with its record, or are not those of a run of the rule. Beside a pass it gives NO VERDICT. Beside the only candidate, if that one fails, the line stays NOT PASSED.
- **A closure-off run of C2 or C4 that is refused or there twice** (412-415, 532-534). Beside a pass: NO VERDICT, as for the other runs. What the closure-off run gives still decides nothing (R 23, 27). A closure-off run that is missing keeps the verdict, with NOT TO BE POSTED (A5). Agreed by Sihe, Xinyue and Jiheng.
- **A refused run blocks a pass, whatever row its record claims** (509-510, 533-534). Its files contradict its record or are not those of a run of the rule, so the record cannot be trusted to say which run it is: a failing run that decides may be recorded as rule P or as 40 m/s. Beside a pass: NO VERDICT, with the directory and the reason. Beside a scored run that fails, the line stays NOT PASSED. A directory is named once: with the row that has no scored run, or else here.
- **A field of the wrong type** (445-460, 482, 489-492, 539, 543). `case`, `rule` and `closure` must be strings, `lower`, `g`, `wind` and `dt` finite numbers, and `seed` an integer. A null, true or false, a number written as text, a list or an object is wrong. The only null that the drivers write is the seed of C1 and C2. Such a run is refused and has no row: beside a pass NO VERDICT; beside a scored run that fails, NOT PASSED. The last line names the directory and the reason. This holds for `case` whatever the deck hash is. Agreed by Sihe, Xinyue and Jiheng. A field that is missing: a directory that cannot be read.
- **A run recorded as another case** (438-442, 483-488, 544). Another case is a name, not a null or a number. It is not read. If its `deck_sha256` is that of the case being scored, the last line names it with "not read, recorded as another case but with C2's deck". The verdict and the exit status stay. The smoke runs of `run_c1.py` (case SMOKE, `full` false) are excepted: they have C1's deck hash and are never scored.
- **A failure of another row stays a failure.** If a row with one candidate fails, the line is NOT PASSED (exit 1), also when another row has two runs or none: no choice there could make the line pass (403-409).

## C1 driver

- **Deck and start** are read from `tests/test_consistent_temperature.py` (`DECK`, `column`), so there is no second copy.
- **Two keys are added:** `consistent-temperature: true` (R 21) and `face-event-counts: true` (R 49, 64). The design A key, the acoustic filter and `vic-cancel-counterflow` are absent.
- **Saved from Python:** the same arrays and `meta.json` fields as the contact driver, whose functions it uses. snapy's own outputs are not used.
- **The gate** is not set in the deck. The driver reads it back from the loaded options, saves it, and stops if it is not 0.01 m/s (A3).
- It stops at the first rejected step.

## Which script line follows which rule line

| Rule | `score.py` |
|---|---|
| R 21: C1's set-up; 32 middle layers; < 0.35 pass, 0.35 to 1.75 partial, else fail | 53; 323; 324. PARTIAL is not a pass: 403-406 |
| R 23: C2's set-up, -4 m/s decides; window within 8 km of 96 km + u t; < 1 K at both steps | 54, 285; 269-271; 49, 335 |
| R 23, 27: closure off and 40 m/s are reported, not scored | 312-313, 342-343 |
| R 25: C3's set-up; peak at most 1.01 times closure off; growth with w0; guard | 55; 382; 273-275, 380; 380 |
| R 25: a run that ends early does not pass; max \|w\| after every step for both arms | 394-395; 350-356 |
| R 27: C4's set-up; whole column, < 1 K (at both steps: G2 below) | 56; 334, 49, 335 |
| R 11, 12, 16, 39: gate 0 with the key on, TEST ONLY label, no filter, no #454 key | 159, 132, 154, 155 |
| R 49, 64: no record or no `face-event-counts`: "floors not recorded", no pass | 164, 199-201, 253 |
| R 51, 66: a floor in an accepted step marks the run; floor, cells and stages shown; rejected attempts reported only | 204-215, 255 |
| R 53-61 (F3): size per cell or face at most 1e-13, scale, run total, types never exempt, once-only input state | 67-72, 217-247 |
| DR 18: both C3 arms from one build | 368, 375-376 |
| DR 22: early end does not pass; "not scorable" if C3's closure-off arm ends early | 258-259; 390-391 |
| DR 26: rule D decides, P and B are reported | 278-285, 357-365 |

The script also refuses a run that is not what its record says: other set-up, short run, other build, missing array or wrong shape. A value that is not finite is a result of the run, not a reason to refuse it (A6).

**Deck and driver hashes** (44-48, 140-142). A run is refused if:

- `deck_sha256` in its `meta.json` is not that of the case's deck: `tests/test_consistent_temperature.py` for C1, `decks/c2.yaml` to `c4.yaml` of the contact files for C2 to C4;
- for C1, `driver_sha256` is not that of `run_c1.py`;
- `deck-used.yaml` is not the file whose hash the run recorded.

In `deck-used.yaml` itself only these are checked: filter, #454 key, face rule, scheme, closure, gate, gravity, and the number and height of the layers. The ends, the reconstruction type, the limiter and `redo` are not compared with the deck; they are right only if the driver changed nothing else. **Compare by hand, before a line is scored:** the SHA-256 of the contact driver `run.py`, which the script prints for every run it used, with that of the agreed version. It is not fixed here because the planned edit of its lines 10 and 28 is still to come.

**A floor is exempt under F3 only with a complete record.** It marks the run if its own row in `floor_steps` says "not recorded" (-1) or has no size, if the initial mass or pressure x volume is not positive and finite, or if it was counted without an amount above zero. A zero is accepted only where a step's input shows again what the step before ended with (R 60). Face floors have no run total (R 56), so their amounts and the initial totals are not used.

**A directory that cannot be read blocks a pass** (477-514, 533-534). If `meta.json` cannot be read, the script cannot tell which run it is. The same holds for a reported run whose arrays or deck cannot be read, the closure-off runs of A5 included. RUNS must therefore hold run directories only; one without a `meta.json` also blocks a pass.

## Agreed answers

Agreed by Sihe, Xinyue and Jiheng in the #454 thread. The rule file is not changed.

| | Where | Answer | `score.py` | Test |
|---|---|---|---|---|
| A1 | R 23, "within 8 km" | A layer centred exactly 8 km from the window's centre is in the window (this happens at 27.5 s, after steps 25 and 75) | 271 | `test_c2_layer_at_exactly_8_km_counts` |
| A2 | R 21 | A C1 run that is rejected or ends early is NOT PASSED, whatever its peak; it is never PARTIAL. Answer 2 applies to rejected or early-ended runs only. A full-length C1 run with a peak in 0.35-1.75 K prints PARTIAL under rule line 21, and the line is NOT PASSED. | 258-259, 324; printed 537-540 | `test_c1_early_end_does_not_pass`, `test_c1_partial_prints_peak_and_band`, `test_c1_partial_only_for_a_full_length_run` |
| A3 | R 11 | C1's gate is the default, 0.01 m/s. `run_c1.py` leaves the key out, reads the value back from the loaded options and saves it as `consistent_temperature_umin` in `meta.json` | 41, 137-139; `run_c1.py` 81-83, 90, 170 | `test_c1_gate`, `test_driver_reads_the_gate_back`, `test_driver_smoke_is_bitwise_the_shipped_test` |
| A4 | DR 23 | The scored commit is `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`. `aa1c538a1d41b20fee32dccfce22d96be6c023c1` is used only for the deck load check (`run_c1.py --load-only`) | 40, 135, 469-470 | `test_scored_commit` |
| A5 | R 23, 27, "reported alongside", "in the same table" | A C2 or C4 result is posted only together with the closure-off run (rule D) of each deciding run. If one is missing, there more than once or its files cannot be used, the last line says NOT TO BE POSTED and names it. If it is missing, the verdict and the exit code stay. If it is there but cannot be read, is refused or is there more than once, a pass becomes NO VERDICT (exit 2), as for any other run | 473, 529, 541; 412-415, 510, 513, 532-534 | `test_closure_off_run_must_be_there_to_post`, `test_closure_off_run_that_cannot_be_read_blocks_a_pass`, `test_closure_off_run_that_is_refused_blocks_a_pass`, `test_closure_off_run_that_is_there_twice_blocks_a_pass`, `test_closure_off_run_that_is_missing_keeps_the_verdict` |
| A6 | R 21 to 27 | A value that is not finite in the saved state (`temperature`, `u`, `w`) after an accepted step means the line is not passed. If C3's closure-off arm is rejected: "not scorable, closure-off arm rejected at step n". A run is unusable only if a file is missing or damaged | 190-194, 256-257, 392-393; rejected arm 390-391 | `test_not_finite_does_not_pass`, `test_c3`, `test_missing_and_broken_files` |

A6 concerns the deciding runs. A closure-off run of C2 or C4 and the 40 m/s runs are reported with what happened to them and decide nothing (R 23, 27). A run that is intact but not a run of the rule (another build, another deck, a filter that is on) is still refused as BAD INPUT.

**"PARTIAL" for a full-length C1 run, settled by Sihe, Xinyue and Jiheng.** Answer 2 ends with "There is no PARTIAL outcome". R 21 says "0.35-1.75 K PARTIAL, else FAIL. PARTIAL is not a pass." Answer 2 applies to rejected or early-ended runs only. A full-length C1 run with a peak in 0.35-1.75 K prints PARTIAL under rule line 21, and the line is NOT PASSED. The last line then shows the peak and the band 0.35-1.75 K beside NOT PASSED.

## Agreed readings

| | Kind | Reading | `score.py` | Test |
|---|---|---|---|---|
| G1 | **Added reading of R 25, not rule text** | C3: max \|w\| is taken over the whole column. R 25 says "whole column" only for the peak | 188; printed 58, 526-528 | `test_c3_speed_is_over_the_whole_column` |
| G2 | **Added reading of R 27, not rule text** | C4: the limit must hold at both step lengths | 285, 407; printed 59, 526-528 | `test_c4_both_step_lengths` |
| G3a | R 51, 60 | A floor replaced a value that is not finite in an accepted step: the run is "marked" and the case is not passed | 192-193, 207, 254-255, 384-387 | `test_floored_not_finite_is_marked` |
| G3b | with A6 | C3's closure-off arm has a value that is not finite after an accepted step without a floor: "not scorable, closure-off arm not finite at step n". "Without a floor" means that no floor that marks acted in that step | 190-194, 388-389 | `test_c3_closure_off_arm_not_finite` |

The script prints G1 and G2 with the result, as added readings.

No field that C1 to C4 need is missing from what the contact driver saves.
