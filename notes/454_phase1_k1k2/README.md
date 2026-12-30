# K1 and K2 on the saved runs (#454 study, phase 1)

**No K1 or K2 value has been computed from a real run with these files.** The tests use made-up numbers only.

- **DR** = `notes/454_net_flux_solve/rule-draft-454-v2.md` at jihenghu/snapy `e0aee34c898112956bb964ed35168409912a1fdd`, SHA-256 `9dcee2ec0b52945538d5551d6e0d047f8fa8b12ea2af7e8627de3c8882a2440b`.
- **R** = `notes/454_net_flux_solve/rule-text-454.md` at cshsgy/snapy `ae3ac6e2e5a21eef3dceb389e402932ffe7aac5c`, SHA-256 `64efe95e6309193bcbf81d5d9f9f741ed2af1f49d8b31e589056eb66cf0a9833`.

**Script:** `score_k1k2_v2.py` at XinyueWang05/snapy `657c350f93146619ca493804b6a8346cc508f24b`, SHA-256 `575a3e88cf3fc1045e2819d79e2ffb4a28cd51cbbc4f611f6898b0c96a16fe09`. Its head still names the DR commit before, `dddf761131e0b17b4fa3c2871e979a7bb96b843d`. Only DR lines 24, 280 and 281 changed since then, and no line moved, so every line number in the script and here is right for both.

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

## The final rule for the scales

DR line 24, word for word:

> - No tuning between runs. **All three of us agree to a line's texts before any scored run of that line, and those texts do not change after its first scored run** (R section 4). One exception is K1's vertical-momentum row, under the conditions in O34. *(Xinyue 1798335184.)* A second exception, for C2-C4 only: the own (normal) scale of the mass, E + P and K2 rows, as defined in line 280. It was fixed before any K1 or K2 value of C2-C4 was computed. C5 rows already scored keep their result.

DR line 280, word for word:

> - **Where two scales both decide a row:** pass on both scales is a pass; pass on the sound-speed scale with a miss on the case's own scale is OPEN; a miss on the sound-speed scale is a miss, even if the own scale passes. For vertical momentum, only the one scale named in this section for each case or deck decides; a second scale printed beside it changes no outcome. **The own (normal) scale for vertical momentum is one number per step:** the sum over cells of |m1_i| dz before the step, plus, for each wall, the absolute value of its impulse over the whole step, plus the absolute value of the gravity impulse over the whole step. Each impulse is first summed with its signs over stages (weights 1/6, 1/6 and 2/3) and columns, a wall's explicit and implicit parts together; the walls are never netted. The scales for horizontal momentum do not change. In C2-C4, the other rows judged on their own (normal) scale (mass, E + P and K2) also have one scale per step: the absolute values of the row's own quantity in the cells before the step, plus the export through each column end. For E + P, E and P are added in each cell before the absolute value is taken. Each end's export is summed with its signs over stages and columns before its absolute value is taken; the two ends are added, never netted. C5 rows already scored are not scored again.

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

DR lines 280 and 281 have since settled points 2 to 5 for m1, mass, E + P and K2.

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
| 10 | DR 79-80 | E + P if gas crosses a closed end | OPEN. C2 has g = 0, so its P is 0; its K1 rows are reported only |
| 11 | R 45 | which gases are condensable | H2O only, as in C5 |
