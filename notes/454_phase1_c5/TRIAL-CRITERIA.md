# Criteria for the unscored C5 trials

**Written before the first trial.** The trials test the driver, not the prototype. Nothing in them is a C5 result, and equality or difference between the builds in a short run is printed but is not a criterion.

Length: 3 accepted steps per run, except where stated. CPU, one thread per process.

| | Criterion | Met if |
|---|---|---|
| A | Decks and starting states match their sources | `check_sources.py` finds only the deck changes it lists by name, and every starting state it can rebuild from a test is bitwise the same |
| B | Both builds are the right ones | the package versions carry `60bed326` and `f3ced0af`; `run_c5.py` refuses the other one |
| C | Every command of `run_c5.py --list runs` finishes | exit 0, and either all 3 steps are taken or snapy's own refusal is recorded. A refusal or an early end is reported as such, never as a success |
| D | Saved files match the contact driver | `check_c5.py`: every array that the contact driver's `check.py` names is there, with its shape after the change of grid and variables, and its type; the base lacks only the `floor_` arrays |
| E | An accepted attempt keeps the state of stage 3 | bitwise, in every run in FP64 total state |
| F | A repeated run is the same | two runs of one command give bitwise the same arrays |
| G | A changed value is found | the comparison says DIFFERENT (exit 1) for a run whose start has one pressure value moved by one unit in the last place, and for a file with one value of the last `u` moved the same way |
| H | A wrong pair is refused | the comparison says NO RESULT (exit 2) for a pair in the wrong order, for different step counts and for a deck with a changed setting |
| I | The base accepts or refuses the filter as `DECKS` in `run_c5.py` says | one step with `--filter on` on the base for every deck |

**Added after the first prototype trials and before it was computed:**

| | Criterion | Met if |
|---|---|---|
| J | The saved fluxes are enough for K1 (mass, m2) and K2 | in the 3-step key-on trials, the change of the domain sum of mass, m2 and, where there is one, H2O equals the exports rebuilt from `stage_f1` and `stage_f2_ends`, to 1e-13 of the scale of R 43 per step. A test of the files, not a K1 or K2 score. Vertical momentum is not computed (draft rule, section 2, O34); E + P is not tried |
