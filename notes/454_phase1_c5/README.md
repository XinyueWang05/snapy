# DRAFT: phase 1 C5 decks and driver (#454 study)

**Preparation only. No scored run and no 20-step run has been made with these files.** A full run waits until the rule is fixed and its SHA is posted (R 74). `run_c5.py` computes no score; `compare_c5.py` makes the comparison that R asks for and marks every short run "UNSCORED TRIAL".

- **R** = [`rule-text-454.md`](https://github.com/cshsgy/snapy/blob/272b87be6bb6137ce28731823648c3c8c08a05b5/notes/454_net_flux_solve/rule-text-454.md) at cshsgy/snapy `272b87be6bb6137ce28731823648c3c8c08a05b5`, SHA-256 `34d7552c402de9d0167482e6bc08432b485794766e6867067e00824d8f0f3f67`. "R 30" is its line 30.
- **P2** = [`prototype-plan-454-v2.md`](https://github.com/jihenghu/snapy/blob/bce276513c5b7e7e091d7e7ae89e55ce84e82fca/notes/454_net_flux_solve/prototype-plan-454-v2.md) and **DR** = [`rule-draft-454-v2.md`](https://github.com/jihenghu/snapy/blob/bce276513c5b7e7e091d7e7ae89e55ce84e82fca/notes/454_net_flux_solve/rule-draft-454-v2.md), both at jihenghu/snapy `bce276513c5b7e7e091d7e7ae89e55ce84e82fca`. Line numbers of P2 are those at 74d2ebd669284aee9336292ca73384d810b3fbae.
- **Base:** jihenghu/snapy `60bed3261eb080b9b4762d4e997666da01e91250`, named in R 30. It is main `5c9370f02d5034fec7521b1c0c0f11aec6ca56de` plus the closure, and an ancestor of the prototype.
- **Prototype:** jihenghu/snapy `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`.
- This branch adds this directory to `aee8e3d89d2aabb11ff2a87696a2c8148e9956e2`, the contact cases, and corrects texts there: `README.md`, `run.py`, `wall.py` and line 1 of the decks.

## Files

| File | Use |
|---|---|
| `decks/*.yaml` | the decks, both keys off as written, with the source line of each setting |
| `run_c5.py` | sets the arm, builds the starting state, steps one build, saves |
| `compare_c5.py` | compares two saved runs with `torch.equal` on `hydro_u` (R 29) |
| `check_c5.py` | names, shapes and types against the contact driver's `check.py` |
| `check_sources.py` | decks and starting states against the examples and tests they come from |
| `TRIAL-CRITERIA.md` | criteria for the unscored trials, written before them |

## The two builds

Two clean checkouts, installed in two directories; `PYTHONPATH` picks one. `run_c5.py` checks the package version and refuses the other build. Both were built with the same commands and options:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA=OFF -DNETCDF=ON -DBUILD_TESTS=ON -DFULL_TESTS=ON
cmake --build build --parallel 8
pip install --no-index --no-build-isolation --no-deps --target DIR .
```

| | Base | Prototype |
|---|---|---|
| Package | `0.0.1.dev857+g60bed3261` | `0.0.1.dev869+gf3ced0af4` |
| Compiler | GCC 13.3.1, CMake 3.26.5 | the same |
| Flags of the library | `-O3 -funroll-loops -funroll-all-loops -fstrict-aliasing -std=c++17 -fPIC` | the same |
| Libraries | torch 2.10.0+cu128 (CPU only), kintera 2.7.8, pyharp 2.9.0, numpy 2.4.6, commux 0.2.2, pinc 0.2.0, Python 3.11.13 | the same |
| `libsnap_release.so`, SHA-256 | `944617dffbdeeb21745f0f2720dcbd6bf6ba433ee70cbd43a0b214396e80e80b` | `a7a30376f674a568df5dd058f20859e8add7046e2885b4703d1ff1231255600e` |

The number after `dev` depends on the tags in the clone; the commit after `+g` is what is checked.

## Decks

20 accepted steps each (R 29). x1 is the vertical. "Filter" is what the base says to `dynamics/acoustic-filter: true`, tried with one step.

| Name | Deck | Grid x1, x2, x3 | Settings | Step | Key on | Filter |
|---|---|---|---|---|---|---|
| `straka` | [`examples/straka.yaml`](../../examples/straka.yaml), unchanged | 64 x 256 x 1, 2 processes | ideal-gas, LMARS, scheme 0, one scalar | `max_time_step`, cfl 0.9 | no | refused: "requires the ideal-moist EOS" |
| `straka_single` | [`examples/straka_single.yaml`](../../examples/straka_single.yaml), unchanged | 64 x 256 x 1 | the same, no scalar | the same | no | refused, the same |
| `c1_uniform` | the C1 deck, vapour 0.05 everywhere | 384 x 1 x 1 | ideal-moist, HLLC, scheme 0, g = 0, -40 m/s | 0.3125 s (R 21) | no (R 32) | refused: "needs full negative vertical gravity" |
| `straka_key` | `straka` with R 33's smallest change | 64 x 256 x 1, 2 processes | ideal-moist, one dry gas, HLLC, scheme 1, no scalar | `max_time_step`, cfl 0.9 | yes | accepted, no effect at cfl 0.9 |
| `straka_single_key` | `straka_single`, the same change | 64 x 256 x 1 | the same | the same | yes | the same |
| `counterflow_uniform` | deck of #454's test, vapour 0.05 everywhere | 48 x 8 x 1 | ideal-moist, HLLC, scheme 1, g = 0 | 110 s (P2 357) | yes | refused, as `c1_uniform` |
| `jupiter_crm_dry_small` | P2 360-367 | 60 x 24 x 1 | ideal-moist, one dry gas, HLLC, scheme 1 | `max_time_step`, cfl 0.45, about 25 s | yes | accepted, no effect at cfl 0.45 |
| `scheme9_rest` | P2 316 | 26 x 12 x 12 | ideal-moist, HLLC, **scheme 9**, 250 K at rest with 1e-7 K noise | `max_time_step`, **cfl 0.9**, about 548 s | no | accepted, acts |
| `cubed_sphere` | P2 318 | 6 panels of 8 x 8 x 8 | ideal-moist, HLLC, scheme 1, 100 Pa pulse on panel 1 | **1 s**; cfl 1.2 sets only the filter's strength | no | accepted, acts |
| `fp32_chemistry` | P2 319 | 24 x 8 x 4 | FP32, perturbation form, scheme 9, water, ammonia, clouds, chemistry | 0.1 s; cfl 1.0 sets only the filter's strength | no | accepted, acts |

FP64 total state except `fp32_chemistry`. The graph-capture deck (cfl 1.2, filter off and on, P2 317) needs CUDA and belongs to phase 2 (R 33); it is not here. robert and bryan are out of C5 (R 33).

## Arms and comparisons

`run_c5.py` changes only these keys, and `compare_c5.py` refuses a pair that differs in any other:

| Arm | Keys set |
|---|---|
| prototype, always | `dynamics/face-event-counts: true` (R 64). The base runs without it (P2 234) |
| design A key on | `integration/vic-net-flux` = `donor` (rule D), `flux-recon` (P) or `recon` (B), and `consistent-temperature-umin: 0` in `reconstruct/vertical`, which snapy asks for |
| closure on | `consistent-temperature: true` in `reconstruct/vertical` |
| closure off with the key on | TEST ONLY (R 12), by an explicit Python call |
| filter on | `dynamics/acoustic-filter: true` |

| Line of R | Pair | Requirement |
|---|---|---|
| 30 | both keys off, base against prototype; again with the filter on where the base accepts it | bitwise |
| 31 | key on, prototype, closure off against on, rules D, P and B | bitwise |
| 32 | closure on in both builds with the key off, base against prototype: `straka`, `straka_single`, `c1_uniform` | bitwise |
| 33 | key on against the base | reported only |

`python run_c5.py --list runs` prints the 62 runs and `--list compare` the 46 comparisons. A short trial takes `--steps N` instead of `--full`. `straka` and `straka_key` need `torchrun --standalone --nproc-per-node=2`. One thread per process.

```
PYTHONPATH=BASE      python run_c5.py --deck c1_uniform --build base      --full --out OUT/A
PYTHONPATH=PROTOTYPE python run_c5.py --deck c1_uniform --build prototype --full --out OUT/B
python compare_c5.py OUT/A OUT/B        # exit 0 equal and not marked, 1 different, 2 no valid pair, 3 marked, 4 reported only, different
```

**Read exit 1 together with the printed output:** it is a difference only if the output has the line `DIFFERENT: hydro_u after ...`. If Python cannot import torch, numpy or yaml, the script also exits 1 and nothing was compared. Any other crash and wrong arguments exit 2 and print the error.

`compare_c5.py` also says which attempt and stage differ first, and lists the floors in accepted steps of the prototype's run. If a key-off run differs from the base, repeat it without the recording key before the prototype is blamed; the driver has no switch for that, because R 64 fixes the key.

**Time steps and rejections.** Decks with `max_time_step` take snapy's next, smaller step after a rejection, as the examples' own loops do, up to 40 rejected attempts in a run. Decks with a fixed step stop at a rejection, because their tests do. The comparison then says NO RESULT.

## Starting states

| Deck | From | Checked |
|---|---|---|
| the four straka decks | `examples/straka.cpp:54-114`, with the deck's own gas | `straka_single`: bitwise the start that `straka.cpp` writes |
| `jupiter_crm_dry_small` | `examples/run_hydro.cpp:63-136` | density, pressure and x3 velocity bitwise the example's; the x1 and x2 noise is not reproducible there (Q2) |
| `counterflow_uniform` | `tests/test_vic_counterflow.py:59-98` at `b495250d46ffa780a8ea830daa4243a84991971e`, noise seed 12 | bitwise that test's code with 0.05 put in |
| `c1_uniform`, `cubed_sphere`, `scheme9_rest`, `fp32_chemistry` | their tests, named in the decks | bitwise what the test hands to snapy (`check_sources.py`) |

## What is saved

`meta.json`, the deck used and `run.npz`; with more than one block `run-block0.npz` and so on, and one `meta-0.json` and `deck-used-0.yaml` per process. Names, order and meaning are those of the [contact driver](../454_phase1_contacts/README.md), "What is saved", with [variables, nx3, nx2, nx1] in place of its [7, 1, 1, 384]: `step`, `attempt`, `dt`, `time`, `redo`, `start_u`, `start_w`, `u`, `w`, `temperature`, `stage_u`, `stage_f1`, `stage_f1_solve`, `stage_net_flux_stats` and the `floor_` arrays. K counts all attempts, rejected ones included; `redo` is 0 for an accepted one.

Differences:

- **The base has no `floor_` arrays**, because it has no floor record (R 49). `ends_u` and `ends_w` are absent: no deck here has driver-filled ends.
- **Added:** `x1f`, `x2f`, `x3f`, the face positions; `gas_inv_mu`, `gas_cv0`, `gas_u0` (1/kg-mol, J/kg/K, J/kg), snapy's constants of each species, dry gas first (not with ideal-gas); `stage_f2_ends` [K, 3, variables, nx3, 2, nx1] and `stage_f3_ends`, the x2 and x3 fluxes on the block's two end faces, which K1's m2 and m3 need where the ends are walls; `stage_s`, the scalar of `straka`.
- `fp32_chemistry` saves FP32, and `u` holds departures from the reference column.

## K1 and K2

R 43 scores K1 with the key on, in closed columns, and R 45 scores K2 on the key-on runs, the TEST ONLY arms included. So only four decks count. All four have closed ends in x1.

| Deck, key on | K1 mass, m2, m3, E + P | K1 vertical momentum | K2 | `wall.py` |
|---|---|---|---|---|
| `straka_key` | yes; add the two blocks, and take the x2 walls from `stage_f2_ends` | not run (Q5) | nothing to score: no condensable | does not fit: one gas |
| `straka_single_key` | yes, with `stage_f2_ends` | not run (Q5) | nothing to score | does not fit: one gas |
| `counterflow_uniform` | yes | not run (Q5) | H2O | gases fit; one column at a time, 8 columns |
| `jupiter_crm_dry_small` | yes | not run (Q5) | nothing to score | does not fit: one gas |

- **Why `wall.py` does not fit:** it holds the constants of H2, He and H2O and reads rows 0, 5 and 6. A dry deck has row 0 only and its own gas, whose constants are in `gas_*`. The formula itself (DR section 2) is not tied to these gases.
- **Reference energies:** zero in every deck with a species list except `fp32_chemistry`. There snapy uses `gas_u0` = -1.583e6 J/kg for the two water condensates and -2.695e6 J/kg for the two ammonia ones (`u0_R` -3430 and -5520 K). `wall.py` leaves reference energies out, so it would be wrong there. That deck runs with the key off only, so no K1 or K2 score needs it.
- **The key-off runs** measure main and are reported only (R 43). K1 and K2 are not defined here for `cubed_sphere` (curved cells, panel edges) and for `fp32_chemistry` (FP32 departures, heating, settling and reactions). The scheme 9 and filter runs save the vertical transfers, not the horizontal solve's or the filter's own.

## Questions Q1 to Q9, agreed

**All nine are agreed as worded here** by Sihe, Xinyue and Jiheng.

| | Not settled in the texts | Agreed (the default) | Reason | Setting |
|---|---|---|---|---|
| Q1 | How the "one dry species" of R 33 is written for straka | composition N 2.070393374741201, `cv_R: 2.5`, `Tref: 0`, `Pref: 1.e5` | gives the shipped deck's 0.029 kg/mol and gamma 1.4, so the start is the same physical state | `straka*_key.yaml` |
| Q2 | Noise seed of `jupiter_crm_dry_small` | 1 | the example draws from an unseeded generator, two of its runs start differently. Both builds must start alike | `--noise-seed` |
| Q3 | Whether the key-off check (R 30) also covers `straka_key` and `straka_single_key` | yes, filter off and on | they are decks of the C5 list, and R 33 needs their key-off base run anyway. The filter does nothing at cfl 0.9 | `plan()` |
| Q4 | R 32, "closure on with the key off, against the base": is the base's closure on or off? | scored: closure on in both builds, bitwise. Base with the closure off: reported only | the base has the closure too. On uniform decks the closure should change nothing, so the two readings agree if it works | `plan()` |
| Q5 | K1's vertical momentum in C5 | "not run" until agreed. Then the same formula with the deck's own gases, column by column | DR section 2 agrees the formula for C2, C3, C4 and C7 only | none |
| Q6 | `fp32_chemistry` is MARKED: the prototype counts the species clamp in accepted steps, with the filter off and on | keep the mark and report the bitwise result beside it, unless Sihe and Xinyue agree on another reading before the first scored run | R 49: any floor in an accepted step marks the prototype's run. R 60: `species_clamp` is never exempt. By reading, the base's solve has the clamp too (`src/implicit/implicit_hydro.cpp:721-749` at the base), but no record of it. As the text stands **C5 cannot pass on this deck**, even if the builds agree bitwise | none |
| Q7 | Whether R 31 and R 32 test anything on decks with one gas | keep the runs, and say in the score that only `counterflow_uniform` (R 31) and `c1_uniform` (R 32) reach the closure's code | with no second gas the closure returns before it does anything (below) | none |
| Q8 | `consistent-temperature-umin` in R 32 | the default, 0.01 m/s | R 11 keeps the default of 0.01 m/s for the explicit path; the C1 test uses it | `deck_for()` |
| Q9 | What follows a rejected step | as the deck's own loop: retry with snapy's smaller step, or stop with a fixed step. A run that ends before 20 accepted steps does not pass C5; it is reported with the step and the reason. | R 29 says "after 20 steps"; read here as 20 accepted steps | `march()` |

**Q7 in detail**, at `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`: `src/recon/reconstruct.cpp:265` calls the closure only with more than five variables, and `:336-337` returns when there is no second species, which also covers the path with gravity (`well_balanced_x1.cpp:243`). The straka decks and the small dry deck have five. The key-on-against-base rows on the one-gas decks (R 33) also stay, because they exercise the solve itself.

## Unscored trials

3 accepted steps per run, CPU, one thread per process, 2026-12-26. Criteria: `TRIAL-CRITERIA.md`, A to I written before the first trial, J later. **None of this is a C5 result.**

| | Result |
|---|---|
| A | met: 8 of 8 decks differ from their source only in the named changes; the 4 starts that a test hands to snapy are bitwise the same, with either build installed |
| B | met: each build is refused under the other's name |
| C | met: all 62 commands take their 3 steps; no refusal, no rejected step. In the first round every straka and small dry run stopped on an error of the driver (PyYAML reads `1.e5` as text); corrected, then all were run again |
| D, E | D met in all 62 runs; E met in the 58 runs in FP64 total state (not defined for the 4 FP32 ones) |
| F | met: 3 runs repeated, all arrays bitwise the same |
| G | **missed at first on `fp32_chemistry`:** one FP64 unit of pressure did not survive the rounding to FP32 departures, so the start did not change and the comparison rightly said EQUAL. The driver now moves that deck's value by 1e-6 of itself. With this, the change is found in all 3 decks tried, and in a file with one value of the last `u` changed by one unit |
| H | met: wrong order, different step counts and a changed cfl give NO RESULT |
| I | met: refused on `straka`, `straka_single`, `c1_uniform`, `counterflow_uniform`; accepted on the other six |
| J | met: largest residual 2.3e-17 of the scale per step, for mass, m2 and H2O, over the 24 key-on runs |

**What the 46 comparisons printed after 3 steps, unscored:** the 31 pairs that are scored bitwise are EQUAL, and so are the 3 reported-only pairs of R 32 (Q4). The 12 pairs of key on against the base are DIFFERENT, as expected; there the driver's step also differs after the first step on decks with `max_time_step`. The filter changes the state on `scheme9_rest`, `cubed_sphere` and `fp32_chemistry` and on no other deck. No floor acts, except the species clamp on `fp32_chemistry` (8 counts with the filter off, 60 with it on), Q6.

**Not run or not checked:** any 20-step run; CUDA and the graph-capture deck; P in E + P, and K1's vertical momentum; the closure on straka as shipped beyond 3 steps; another machine or torch version; a rejected step, because none occurred.
