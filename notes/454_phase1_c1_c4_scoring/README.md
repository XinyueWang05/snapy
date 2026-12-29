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

`score.py` ends with 0 (passes), 1 (does not pass) or 2 (no verdict: a deciding run is missing, its files are damaged, or they are not those of the rule's run; or the line would pass, but a directory in RUNS could not be read). It prints every value unrounded, the floors of every run, and the SHA-256 of every file it read.

## C1 driver

- **Deck and start** are read from `tests/test_consistent_temperature.py` (`DECK`, `column`), so there is no second copy.
- **Two keys are added:** `consistent-temperature: true` (R 21) and `face-event-counts: true` (R 49, 64). The design A key, the acoustic filter and `vic-cancel-counterflow` are absent.
- **Saved from Python:** the same arrays and `meta.json` fields as the contact driver, whose functions it uses. snapy's own outputs are not used.
- **The gate** is not set in the deck. The driver reads it back from the loaded options, saves it, and stops if it is not 0.01 m/s (A3).
- It stops at the first rejected step.

## Which script line follows which rule line

| Rule | `score.py` |
|---|---|
| R 21: C1's set-up; 32 middle layers; < 0.35 pass, 0.35 to 1.75 partial, else fail | 48; 261; 262. PARTIAL is not a pass: 345-351 |
| R 23: C2's set-up, -4 m/s decides; window within 8 km of 96 km + u t; < 1 K at both steps | 49, 280; 245-247; 44, 274 |
| R 23, 27: closure off and 40 m/s are reported, not scored | 288-289 |
| R 25: C3's set-up; peak at most 1.01 times closure off; growth with w0; guard | 50; 324; 249-251, 322; 322 |
| R 25: a run that ends early does not pass; max \|w\| after every step for both arms | 336-337; 296-303 |
| R 27: C4's set-up; whole column, < 1 K (at both steps: G2 below) | 51; 273, 44, 274 |
| R 11, 12, 16, 39: gate 0 with the key on, TEST ONLY label, no filter, no #454 key | 135, 108, 130, 131 |
| R 49, 64: no record or no `face-event-counts`: "floors not recorded", no pass | 140, 175-177, 229 |
| R 51, 66: a floor in an accepted step marks the run; floor, cells and stages shown; rejected attempts reported only | 180-191, 231 |
| R 53-61 (F3): size per cell or face at most 1e-13, scale, run total, types never exempt, once-only input state | 62-67, 193-223 |
| DR 18: both C3 arms from one build | 317-318 |
| DR 22: early end does not pass; "not scorable" if C3's closure-off arm ends early | 234-235; 332-333 |
| DR 26: rule D decides, P and B are reported | 280, 295, 305-310 |

The script also refuses a run that is not what its record says: other set-up, short run, other build, missing array or wrong shape. A value that is not finite is a result of the run, not a reason to refuse it (A6).

**Deck and driver hashes** (39-43, 116-118). A run is refused if:

- `deck_sha256` in its `meta.json` is not that of the case's deck: `tests/test_consistent_temperature.py` for C1, `decks/c2.yaml` to `c4.yaml` of the contact files for C2 to C4;
- for C1, `driver_sha256` is not that of `run_c1.py`;
- `deck-used.yaml` is not the file whose hash the run recorded.

In `deck-used.yaml` itself only these are checked: filter, #454 key, face rule, scheme, closure, gate, gravity, and the number and height of the layers. The ends, the reconstruction type, the limiter and `redo` are not compared with the deck; they are right only if the driver changed nothing else. **Compare by hand, before a line is scored:** the SHA-256 of the contact driver `run.py`, which the script prints for every run it used, with that of the agreed version. It is not fixed here because the planned edit of its lines 10 and 28 is still to come.

**A floor is exempt under F3 only with a complete record.** It marks the run if its own row in `floor_steps` says "not recorded" (-1) or has no size, if the initial mass or pressure x volume is not positive and finite, or if it was counted without an amount above zero. A zero is accepted only where a step's input shows again what the step before ended with (R 60). Face floors have no run total (R 56), so their amounts and the initial totals are not used.

**A directory that cannot be read blocks a pass** (366-380, 390-391, 411-412). If `meta.json` cannot be read, the script cannot tell which run it is. The same holds for a reported run whose arrays or deck cannot be read. A line that would pass is then NO VERDICT (exit 2), and the last line names the directory. A line that does not pass stays NOT PASSED (exit 1). Closure-off runs under A5 keep A5's treatment: the verdict stays and the line is NOT TO BE POSTED. RUNS must therefore hold run directories only; one without a `meta.json` also blocks a pass.

**A second C1 run** is only reported if its files show that the closure is off. Any other C1 run in RUNS keeps deciding (263-265).

## Agreed answers

Agreed by Sihe, Xinyue and Jiheng in the #454 thread. The rule file is not changed.

| | Where | Answer | `score.py` | Test |
|---|---|---|---|---|
| A1 | R 23, "within 8 km" | A layer centred exactly 8 km from the window's centre is in the window (this happens at 27.5 s, after steps 25 and 75) | 247 | `test_c2_layer_at_exactly_8_km_counts` |
| A2 | R 21 | A C1 run that is rejected or ends early is NOT PASSED, whatever its peak; it is never PARTIAL. Answer 2 applies to rejected or early-ended runs only. A full-length C1 run with a peak in 0.35-1.75 K prints PARTIAL under rule line 21, and the line is NOT PASSED. | 234-235, 262; printed 413-414 | `test_c1_early_end_does_not_pass`, `test_c1_partial_prints_peak_and_band`, `test_c1_partial_only_for_a_full_length_run` |
| A3 | R 11 | C1's gate is the default, 0.01 m/s. `run_c1.py` leaves the key out, reads the value back from the loaded options and saves it as `consistent_temperature_umin` in `meta.json` | 36, 113-115; `run_c1.py` 81-83, 90, 170 | `test_c1_gate`, `test_driver_reads_the_gate_back`, `test_driver_smoke_is_bitwise_the_shipped_test` |
| A4 | DR 23 | The scored commit is `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`. `aa1c538a1d41b20fee32dccfce22d96be6c023c1` is used only for the deck load check (`run_c1.py --load-only`) | 35, 111, 360-361 | `test_scored_commit` |
| A5 | R 23, 27, "reported alongside", "in the same table" | A C2 or C4 result is posted only together with the closure-off run (rule D) of each deciding run. If one is missing or its files cannot be used, the last line says NOT TO BE POSTED and names it. The verdict and the exit code stay | 364, 390, 408-415 | `test_closure_off_run_must_be_there_to_post` |
| A6 | R 21 to 27 | A value that is not finite in the saved state (`temperature`, `u`, `w`) after an accepted step means the line is not passed. If C3's closure-off arm is rejected: "not scorable, closure-off arm rejected at step n". A run is unusable only if a file is missing or damaged | 166-170, 232-233, 334-335; rejected arm 332-333 | `test_not_finite_does_not_pass`, `test_c3`, `test_missing_and_broken_files` |

A6 concerns the deciding runs. A closure-off run of C2 or C4 and the 40 m/s runs are reported with what happened to them and decide nothing (R 23, 27). A run that is intact but not a run of the rule (another build, another deck, a filter that is on) is still refused as BAD INPUT.

**"PARTIAL" for a full-length C1 run, settled by Sihe, Xinyue and Jiheng.** Answer 2 ends with "There is no PARTIAL outcome". R 21 says "0.35-1.75 K PARTIAL, else FAIL. PARTIAL is not a pass." Answer 2 applies to rejected or early-ended runs only. A full-length C1 run with a peak in 0.35-1.75 K prints PARTIAL under rule line 21, and the line is NOT PASSED. The last line then shows the peak and the band 0.35-1.75 K beside NOT PASSED.

## Agreed readings

| | Kind | Reading | `score.py` | Test |
|---|---|---|---|---|
| G1 | **Added reading of R 25, not rule text** | C3: max \|w\| is taken over the whole column. R 25 says "whole column" only for the peak | 164; printed 53, 405-407 | `test_c3_speed_is_over_the_whole_column` |
| G2 | **Added reading of R 27, not rule text** | C4: the limit must hold at both step lengths | 280, 347; printed 54, 405-407 | `test_c4_both_step_lengths` |
| G3a | R 51, 60 | A floor replaced a value that is not finite in an accepted step: the run is "marked" and the case is not passed | 168-169, 183, 230-231, 326-329 | `test_floored_not_finite_is_marked` |
| G3b | with A6 | C3's closure-off arm has a value that is not finite after an accepted step without a floor: "not scorable, closure-off arm not finite at step n". "Without a floor" means that no floor that marks acted in that step | 166-170, 330-331 | `test_c3_closure_off_arm_not_finite` |

The script prints G1 and G2 with the result, as added readings.

No field that C1 to C4 need is missing from what the contact driver saves.
