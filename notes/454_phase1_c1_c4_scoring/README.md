# Scoring script for C1 to C4 and the C1 driver (#454 study, phase 1)

**No real C1 to C4 case has been run or scored with these files.** A line is scored only after Sihe, Xinyue and Jiheng have confirmed its texts (R 74).

- **R** = `notes/454_net_flux_solve/rule-text-454.md` at cshsgy/snapy `1c5baffb5b4365cf1d99574cc988b9d203dfab9d`. "R 21" is its line 21.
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
python -I score.py C1 RUNS --prototype FULL_SHA     # the same for C2, C3, C4
python -m pytest -q test_score.py
```

`score.py` ends with 0 (passes), 1 (does not pass) or 2 (no verdict: a deciding run is missing or unusable, or a row is OPEN). It prints every value unrounded, the floors of every run, and the SHA-256 of every file it read.

## C1 driver

- **Deck and start** are read from `tests/test_consistent_temperature.py` (`DECK`, `column`), so there is no second copy.
- **Two keys are added:** `consistent-temperature: true` (R 21) and `face-event-counts: true` (R 49, 64). The design A key, the acoustic filter and `vic-cancel-counterflow` are absent.
- **Saved from Python:** the same arrays and `meta.json` fields as the contact driver, whose functions it uses. snapy's own outputs are not used.
- It stops at the first rejected step.

## Which script line follows which rule line

| Rule | `score.py` |
|---|---|
| R 21: C1's set-up; 32 middle layers; < 0.35 pass, 0.35 to 1.75 partial, else fail | 38; 230; 231. PARTIAL is not a pass: 307-313 |
| R 23: C2's set-up, -4 m/s decides; window within 8 km of 96 km + u t; < 1 K at both steps | 39, 253; 213-216; 34, 247-248 |
| R 23, 27: closure off and 40 m/s are reported, not scored | 257-258 |
| R 25: C3's set-up; peak at most 1.01 times closure off; growth with w0; guard | 40; 290; 218-220, 288; 287-288 |
| R 25: a run that ends early does not pass; max \|w\| after every step for both arms | 298-299; 265-269 |
| R 27: C4's set-up; whole column, < 1 K at both steps | 41; 244, 34, 247-248 |
| R 11, 12, 16, 39: gate 0 with the key on, TEST ONLY label, no filter, no #454 key | 117, 96, 112, 113 |
| R 49, 64: no record or no `face-event-counts`: "floors not recorded", no pass | 122, 153-155, 199 |
| R 51, 66: a floor in an accepted step marks the run; floor, cells and stages shown; rejected attempts reported only | 158-169, 201 |
| R 53-61 (F3): size per cell or face at most 1e-13, scale, run total, types never exempt, once-only input state | 50-55, 171-193 |
| DR 18: both C3 arms from one build | 283-284 |
| DR 22: early end does not pass; "not scorable" if C3's closure-off arm ends early | 202-203; 296-297 |
| DR 26: rule D decides, P and B are reported | 253, 264, 271-276 |

The script also refuses a run that is not what its record says: other set-up, short run, other build, changed deck, missing array, wrong shape, or a value that is not finite.

## Open questions, not decided by the script

| | Where | Question | What the script does until then |
|---|---|---|---|
| 1 | R 23, "within 8 km" | At 27.5 s, after steps 25 and 75, a layer centre lies exactly 8 km from the window's centre on each side. Does it count? | Computes both. If the answer changes the outcome, the row is OPEN |
| 2 | R 21; DR 22 names only C2, C3 and C4 | What is C1 if a step is rejected? | OPEN, not a pass |
| 3 | R 11 | C1's gate: "gate 0", or "the default of 0.01 m/s stays for the explicit path"? | The driver leaves the default, as the test file does |
| 4 | DR 23, "or later"; contacts `run.py:26` and `:208` | Which commit is scored? `run.py` writes the fixed prototype SHA even with `--other-build` | The commit is given with `--prototype` and checked against the package version |
| 5 | R 21-27 | Is a run with a temperature or velocity that is not finite a fail, or unusable? | Unusable, no verdict |
| 6 | R 23, 27, "reported alongside" | Must the closure-off run exist before C2 or C4 gets a verdict? | Gives the verdict and says that the run is missing |

No field that C1 to C4 need is missing from what the contact driver saves.
