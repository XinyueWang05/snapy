# K1 on the real key-on C5 runs (#454 study): results

**C5 stays NOT PASSED, whatever K1 shows.** K1 adds conservation evidence only. No C5 run was rerun, and no C5 row scored before was scored again.

## 1. Outcome

**All 8 scored rows pass. MISS 0, NO PASS 0, OPEN 0, MARKED 0, not determined 0. No run missing, no script stop, exit status 0.** Limit: 1e-13 per step. The only quantity is m1, vertical momentum.

| Deck | Quantity | Rows | pass | not a pass | largest value | limit / largest value | deciding scale |
|---|---|---|---|---|---|---|---|
| `straka_key` | K1, m1 | 2 | 2 | 0 | 3.0747596746759277e-18 | 32523 | M c |
| `straka_single_key` | K1, m1 | 2 | 2 | 0 | 3.0747596746759277e-18 | 32523 | M c |
| `jupiter_crm_dry_small` | K1, m1 | 2 | 2 | 0 | 6.338036644225e-17 | 1578 | own |
| `counterflow_uniform` | K1, m1 | 2 | 2 | 0 | 4.534849940465309e-16 | 221 | M c |

**How much independent evidence this is.** The 8 scored rows are 3 independent measurements: straka (one grid, two decompositions), `jupiter_crm_dry_small` and `counterflow_uniform`. All 8 rows stay the scored set.

- **Each closure on/off pair is one measurement.** The two runs had different closure settings, but their run files are byte-identical (same SHA-256 in the hash list) for every deck and face rule here. The reason depends on the deck (code: `src/recon/reconstruct.cpp` at the prototype `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47`). `straka_key`, `straka_single_key` and `jupiter_crm_dry_small` have one gas, so the closure returns before it does anything (lines 336-337). `counterflow_uniform` has three gases and reaches the closure code, but the closure acts only where a mass fraction varies by more than 1e-14 across a face's stencil (lines 368-374). Here the variation is at most about 5e-16, from the saved states and the stage states rebuilt from them, so it changes nothing. These rows do not show what the closure does to m1 where it acts.
- **`straka_key` and `straka_single_key` are one measurement.** They are the same problem on the same 64 x 256 x 1 grid and differ only in the block/process split: two blocks in two processes, or one block in one. That the states and fluxes behind m1 are equal bit for bit across the split is measured, not guaranteed by the decks.

The final line of the script output is:

```
scored rows 8: {'pass': 8}; not a pass: 0; missing: 0
```

## 2. Sources and command

- **Script:** `score_k1k2_v2.py` at XinyueWang05/snapy `9c037bff2dc03cd9b18ebc3925717ce42e560d2f`, SHA-256 `524e6dac6234ff1671569d2e580c3ecb18c00d52a41a880e12b0a679978e2337`, unchanged.
- **DR**, the draft rule: `notes/454_net_flux_solve/rule-draft-454-v2.md` at jihenghu/snapy `25cd9e3b964c1ebb8a9c85e58509c0bac6cbd71d`, SHA-256 `5a8be08fbe79e9d35279de74fcf036aaf38b709e52545b49f665f1d2ed73eb5e`.
- **R:** `notes/454_net_flux_solve/rule-text-454.md` at cshsgy/snapy `ae3ac6e2e5a21eef3dceb389e402932ffe7aac5c`.
- **Hash list:** `c5-result-sha256.txt` in this folder, added in `252b5d403b4321bd4e59114c314a929ea4007a6b`, SHA-256 `c105fede0816ef21ba722e4b6a93444510240dfe45a94f881e186db301172aa8`. All 250 files matched it before and after the scoring.
- **Raw output:** `k1-c5-raw-output-454.txt` in this folder, SHA-256 `ac1a9d2765b101465aff75b3b663907ca38d04512463d13527de0717d817a7a3`.

`run-04253071` is the folder of the C5 runs made on 2026-12-28.

```
python -I score_k1k2_v2.py --check-only --c5 run-04253071 c5-result-sha256.txt
python -I score_k1k2_v2.py --scored --c5 run-04253071 c5-result-sha256.txt > k1-c5-raw-output-454.txt
```

The check-only run came first: exit status 0, 24 of 24 runs read, no value formed. The scoring ran once, 2026-12-30 12:49:54 to 12:50:06 UTC. `--c5-rows all` was not used.

## 3. Scored rows

The value is the largest relative residual of any accepted step, on the scale that decides the row; the step is in brackets. "M c" is the initial total mass times the smallest initial sound speed (DR 286, 287). "own" is the normal scale (DR 280, 288). All runs: key on, face rule D, filter off.

| Run | Deck | Closure | Quantity | Value (step) | Scale | Limit | Outcome | Raw output line |
|---|---|---|---|---|---|---|---|---|
| `straka_key-prototype-D-closure_on-filter_off` | `straka_key` | on | K1 m1 | 3.0747596746759277e-18 (2) | M c | 1e-13 | pass | 5 |
| `straka_key-prototype-D-closure_off-filter_off` | `straka_key` | off | K1 m1 | 3.0747596746759277e-18 (2) | M c | 1e-13 | pass | 7 |
| `straka_single_key-prototype-D-closure_on-filter_off` | `straka_single_key` | on | K1 m1 | 3.0747596746759277e-18 (2) | M c | 1e-13 | pass | 17 |
| `straka_single_key-prototype-D-closure_off-filter_off` | `straka_single_key` | off | K1 m1 | 3.0747596746759277e-18 (2) | M c | 1e-13 | pass | 19 |
| `jupiter_crm_dry_small-prototype-D-closure_on-filter_off` | `jupiter_crm_dry_small` | on | K1 m1 | 6.338036644225e-17 (1) | own | 1e-13 | pass | 29 |
| `jupiter_crm_dry_small-prototype-D-closure_off-filter_off` | `jupiter_crm_dry_small` | off | K1 m1 | 6.338036644225e-17 (1) | own | 1e-13 | pass | 32 |
| `counterflow_uniform-prototype-D-closure_on-filter_off` | `counterflow_uniform` | on | K1 m1 | 4.534849940465309e-16 (10) | M c | 1e-13 | pass | 47 |
| `counterflow_uniform-prototype-D-closure_off-filter_off` | `counterflow_uniform` | off | K1 m1 | 4.534849940465309e-16 (10) | M c | 1e-13 | pass | 49 |

**Compared with the list written beforehand:** the 8 expected rows were written from DR 26, 280 and 284-288, R 45 and the run names before the script was run on any C5 file. Run names, quantity and scale agree in all 8. No row is missing and none is extra.

## 4. Rows that are not a pass

None.

## 5. Early-ended and not-finite runs

- **Ended early:** none. All 24 runs have 20 of 20 steps accepted.
- **Not finite:** none. This was checked separately, not by the script, which prints no such line for C5: the starting state, and in every accepted step the states, stage states, fluxes, solve fluxes, time and time step.
- **Floors:** none in any accepted or rejected step. **Cut or short cells:** none in any accepted step.

## 6. Reported only

Face rules P and B stand beside D and decide nothing (DR 26). The script's own tally reads 8 of 8 within the limit for each.

| Run | Deck | Face rule | Closure | Value (step) | Scale | Outcome | Raw output line |
|---|---|---|---|---|---|---|---|
| `straka_key-prototype-P-closure_on-filter_off` | `straka_key` | P | on | 2.3019681850363125e-18 (5) | M c | reported | 9 |
| `straka_key-prototype-P-closure_off-filter_off` | `straka_key` | P | off | 2.3019681850363125e-18 (5) | M c | reported | 11 |
| `straka_key-prototype-B-closure_on-filter_off` | `straka_key` | B | on | 2.9724456921322e-18 (5) | M c | reported | 13 |
| `straka_key-prototype-B-closure_off-filter_off` | `straka_key` | B | off | 2.9724456921322e-18 (5) | M c | reported | 15 |
| `straka_single_key-prototype-P-closure_on-filter_off` | `straka_single_key` | P | on | 2.3019681850363125e-18 (5) | M c | reported | 21 |
| `straka_single_key-prototype-P-closure_off-filter_off` | `straka_single_key` | P | off | 2.3019681850363125e-18 (5) | M c | reported | 23 |
| `straka_single_key-prototype-B-closure_on-filter_off` | `straka_single_key` | B | on | 2.9724456921322e-18 (5) | M c | reported | 25 |
| `straka_single_key-prototype-B-closure_off-filter_off` | `straka_single_key` | B | off | 2.9724456921322e-18 (5) | M c | reported | 27 |
| `jupiter_crm_dry_small-prototype-P-closure_on-filter_off` | `jupiter_crm_dry_small` | P | on | 7.019419416342088e-17 (1) | own | reported | 35 |
| `jupiter_crm_dry_small-prototype-P-closure_off-filter_off` | `jupiter_crm_dry_small` | P | off | 7.019419416342088e-17 (1) | own | reported | 38 |
| `jupiter_crm_dry_small-prototype-B-closure_on-filter_off` | `jupiter_crm_dry_small` | B | on | 6.427128469532729e-17 (7) | own | reported | 41 |
| `jupiter_crm_dry_small-prototype-B-closure_off-filter_off` | `jupiter_crm_dry_small` | B | off | 6.427128469532729e-17 (7) | own | reported | 44 |
| `counterflow_uniform-prototype-P-closure_on-filter_off` | `counterflow_uniform` | P | on | 3.802086768650378e-16 (4) | M c | reported | 51 |
| `counterflow_uniform-prototype-P-closure_off-filter_off` | `counterflow_uniform` | P | off | 3.802086768650378e-16 (4) | M c | reported | 53 |
| `counterflow_uniform-prototype-B-closure_on-filter_off` | `counterflow_uniform` | B | on | 4.833122095053724e-16 (12) | M c | reported | 55 |
| `counterflow_uniform-prototype-B-closure_off-filter_off` | `counterflow_uniform` | B | off | 4.833122095053724e-16 (12) | M c | reported | 57 |

The second scale printed beside each scored row decides nothing (DR 280, 287, 288):

| Run | Deciding scale: value | Other scale: value |
|---|---|---|
| `straka_key-prototype-D-closure_on-filter_off` | M c: 3.0747596746759277e-18 | own: 1.0439429481876344e-16 |
| `straka_key-prototype-D-closure_off-filter_off` | M c: 3.0747596746759277e-18 | own: 1.0439429481876344e-16 |
| `straka_single_key-prototype-D-closure_on-filter_off` | M c: 3.0747596746759277e-18 | own: 1.0439429481876344e-16 |
| `straka_single_key-prototype-D-closure_off-filter_off` | M c: 3.0747596746759277e-18 | own: 1.0439429481876344e-16 |
| `jupiter_crm_dry_small-prototype-D-closure_on-filter_off` | own: 6.338036644225e-17 | M c: 8.394082045074442e-17 |
| `jupiter_crm_dry_small-prototype-D-closure_off-filter_off` | own: 6.338036644225e-17 | M c: 8.394082045074442e-17 |
| `counterflow_uniform-prototype-D-closure_on-filter_off` | M c: 4.534849940465309e-16 | own: 5.399691323717432e-17 |
| `counterflow_uniform-prototype-D-closure_off-filter_off` | M c: 4.534849940465309e-16 | own: 5.399691323717432e-17 |

**Not computed here:** mass, m2, m3, E + P and K2 of C5. They were scored on 2026-12-28; their record is `notes/454_phase1_c5/k1k2-scored-454.txt` at XinyueWang05/snapy `224fa71e1f04681171ae43a60c25ee580e00acb8`.

## 7. Versions

The script prints no version lines for C5. These come from `package` in the 30 meta files of the 24 runs:

- snapy: 0.0.1.dev869+gf3ced0af4 in 30 of 30 meta files
- kintera: 2.7.8 in 30 of 30 meta files
- pyharp: 2.9.0 in 30 of 30 meta files
- torch: 2.10.0+cu128 in 30 of 30 meta files
- numpy: 2.4.6 in 30 of 30 meta files
- python: 3.11.13 in 30 of 30 meta files
- prototype build: `f3ced0af4fbdfe593174af89bb7ae1f2b8123c47` in all 30, checked by the script
- scoring environment: Python 3.11.13, numpy 2.4.6, PyYAML 6.0.5
