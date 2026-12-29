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

`score.py` ends with 0 (passes), 1 (does not pass) or 2 (no verdict: a deciding run is missing, its files are damaged, or they are not those of the rule's run). It prints every value unrounded, the floors of every run, and the SHA-256 of every file it read.

## C1 driver

- **Deck and start** are read from `tests/test_consistent_temperature.py` (`DECK`, `column`), so there is no second copy.
- **Two keys are added:** `consistent-temperature: true` (R 21) and `face-event-counts: true` (R 49, 64). The design A key, the acoustic filter and `vic-cancel-counterflow` are absent.
- **Saved from Python:** the same arrays and `meta.json` fields as the contact driver, whose functions it uses. snapy's own outputs are not used.
- **The gate** is not set in the deck. The driver reads it back from the loaded options, saves it, and stops if it is not 0.01 m/s (A3).
- It stops at the first rejected step.

## Which script line follows which rule line

| Rule | `score.py` |
|---|---|
| R 21: C1's set-up; 32 middle layers; < 0.35 pass, 0.35 to 1.75 partial, else fail | 41; 243; 244. PARTIAL is not a pass: 324-330 |
| R 23: C2's set-up, -4 m/s decides; window within 8 km of 96 km + u t; < 1 K at both steps | 42, 262; 227-229; 37, 256 |
| R 23, 27: closure off and 40 m/s are reported, not scored | 270-271 |
| R 25: C3's set-up; peak at most 1.01 times closure off; growth with w0; guard | 43; 303; 231-233, 301; 301 |
| R 25: a run that ends early does not pass; max \|w\| after every step for both arms | 315-316; 278-282 |
| R 27: C4's set-up; whole column, < 1 K (at both steps: G2 below) | 44; 255, 37, 256 |
| R 11, 12, 16, 39: gate 0 with the key on, TEST ONLY label, no filter, no #454 key | 125, 101, 120, 121 |
| R 49, 64: no record or no `face-event-counts`: "floors not recorded", no pass | 130, 165-167, 211 |
| R 51, 66: a floor in an accepted step marks the run; floor, cells and stages shown; rejected attempts reported only | 170-181, 213 |
| R 53-61 (F3): size per cell or face at most 1e-13, scale, run total, types never exempt, once-only input state | 55-60, 183-205 |
| DR 18: both C3 arms from one build | 296-297 |
| DR 22: early end does not pass; "not scorable" if C3's closure-off arm ends early | 216-217; 311-312 |
| DR 26: rule D decides, P and B are reported | 262, 277, 284-289 |

The script also refuses a run that is not what its record says: other set-up, short run, other build, changed deck, missing array or wrong shape. A value that is not finite is a result of the run, not a reason to refuse it (A6).

## Agreed answers

Agreed by Sihe, Xinyue and Jiheng in the #454 thread. The rule file is not changed.

| | Where | Answer | `score.py` | Test |
|---|---|---|---|---|
| A1 | R 23, "within 8 km" | A layer centred exactly 8 km from the window's centre is in the window (this happens at 27.5 s, after steps 25 and 75) | 229 | `test_c2_layer_at_exactly_8_km_counts` |
| A2 | R 21 | A C1 run that is rejected or ends early is NOT PASSED, whatever its peak; it is never PARTIAL. Answer 2 applies to rejected or early-ended runs only. A full-length C1 run with a peak in 0.35-1.75 K prints PARTIAL under rule line 21, and the line is NOT PASSED. | 216-217, 244; printed 382-383 | `test_c1_early_end_does_not_pass`, `test_c1_partial_prints_peak_and_band`, `test_c1_partial_only_for_a_full_length_run` |
| A3 | R 11 | C1's gate is the default, 0.01 m/s. `run_c1.py` leaves the key out, reads the value back from the loaded options and saves it as `consistent_temperature_umin` in `meta.json` | 36, 106-108; `run_c1.py` 81-83, 90, 170 | `test_c1_gate`, `test_driver_reads_the_gate_back`, `test_driver_smoke_is_bitwise_the_shipped_test` |
| A4 | DR 23 | The scored commit is `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`. `aa1c538a1d41b20fee32dccfce22d96be6c023c1` is used only for the deck load check (`run_c1.py --load-only`) | 35, 104, 339-340 | `test_scored_commit` |
| A5 | R 23, 27, "reported alongside", "in the same table" | A C2 or C4 result is posted only together with the closure-off run (rule D) of each deciding run. If one is missing or its files cannot be used, the last line says NOT TO BE POSTED and names it. The verdict and the exit code stay | 378-384 | `test_closure_off_run_must_be_there_to_post` |
| A6 | R 21 to 27 | A value that is not finite in the saved state (`temperature`, `u`, `w`) after an accepted step means the line is not passed. If C3's closure-off arm is rejected: "not scorable, closure-off arm rejected at step n". A run is unusable only if a file is missing or damaged | 156-160, 214-215, 313-314; rejected arm 311-312 | `test_not_finite_does_not_pass`, `test_c3`, `test_missing_and_broken_files` |

A6 concerns the deciding runs. A closure-off run of C2 or C4 and the 40 m/s runs are reported with what happened to them and decide nothing (R 23, 27). A run that is intact but not a run of the rule (another build, another deck, a filter that is on) is still refused as BAD INPUT.

**"PARTIAL" for a full-length C1 run, settled by Sihe, Xinyue and Jiheng.** Answer 2 ends with "There is no PARTIAL outcome". R 21 says "0.35-1.75 K PARTIAL, else FAIL. PARTIAL is not a pass." Answer 2 applies to rejected or early-ended runs only. A full-length C1 run with a peak in 0.35-1.75 K prints PARTIAL under rule line 21, and the line is NOT PASSED. The last line then shows the peak and the band 0.35-1.75 K beside NOT PASSED.

## Agreed readings

| | Kind | Reading | `score.py` | Test |
|---|---|---|---|---|
| G1 | **Added reading of R 25, not rule text** | C3: max \|w\| is taken over the whole column. R 25 says "whole column" only for the peak | 154; printed 46, 375-377 | `test_c3_speed_is_over_the_whole_column` |
| G2 | **Added reading of R 27, not rule text** | C4: the limit must hold at both step lengths | 262, 326; printed 47, 375-377 | `test_c4_both_step_lengths` |
| G3a | R 51, 60 | A floor replaced a value that is not finite in an accepted step: the run is "marked" and the case is not passed | 158-159, 173, 212-213, 305-308 | `test_floored_not_finite_is_marked` |
| G3b | with A6 | C3's closure-off arm has a value that is not finite after an accepted step without a floor: "not scorable, closure-off arm not finite at step n". "Without a floor" means that no floor that marks acted in that step | 156-160, 309-310 | `test_c3_closure_off_arm_not_finite` |

The script prints G1 and G2 with the result, as added readings.

No field that C1 to C4 need is missing from what the contact driver saves.
