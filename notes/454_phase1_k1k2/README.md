# K1 and K2 on the saved runs (#454 study, phase 1)

**No K1 or K2 value has been computed from a real run with these files.** The tests use made-up numbers only.

- **DR** = `rule-draft-454-v2.md` at jihenghu/snapy `dddf761131e0b17b4fa3c2871e979a7bb96b843d`, SHA-256 `df0c42f13cd45522a67e9c894b86848207db35f7f63c03eda454377c6d10d746`.
- **R** = `notes/454_net_flux_solve/rule-text-454.md` at cshsgy/snapy `ae3ac6e2e5a21eef3dceb389e402932ffe7aac5c`, SHA-256 `64efe95e6309193bcbf81d5d9f9f741ed2af1f49d8b31e589056eb66cf0a9833`.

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

## Where the texts leave a choice

| # | Lines | Unclear | What the script does |
|---|---|---|---|
| 1 | DR 26, R 43, R 45 | D gives the verdict, but every key-on run counts as scored, and C5 was scored for D, P and B | scores D only. P and B rows read "reported" and do not count in the exit status or in "not a pass"; the tally by rule still shows how they stand |
| 2 | DR 279, R 43 | cell values before or after the step | computes the smallest and the largest scale; if only one passes, the row is OPEN |
| 3 | DR 279, R 43 | absolute exports: per stage or per step, per column or per wall | same: smallest and largest. The parts of one wall are always combined first, and the walls are never netted |
| 4 | DR 279, 288, R 43 | absolute gravity impulse: of the sum, or cell by cell and stage by stage | same |
| 5 | DR 281 | names only `straka_key` for the x2 wall fluxes; `straka_single_key` has the same walls | adds them for both. A periodic side is no boundary in m1 |
| 6 | DR 280 | pass on M c with a miss on the own scale is OPEN; the C5 script at `224fa71e1f04681171ae43a60c25ee580e00acb8` calls that a miss for m2 of `jupiter_crm_dry_small` | follows DR 280, only used with `--c5-rows all` |
| 7 | DR 282-288 | whether the C5 rows scored before (mass, m2, m3, E + P, K2) are to be repeated | computes only m1 for C5; `--c5-rows all` repeats the others |
| 8 | DR 291 | C2, C3 and C4 files hold no gas constants | uses the `counterflow_uniform` values of DR 298-300, after the deck's species list was found to be exactly those gases and its `reference-state` `Tref` to be 0. **These constants are inferred from the deck, not read from the run files**; the output says so. It stops if a species of the deck sets `u0_R` (kintera 2.7.8 reads the field only there, `src/species.cpp:178`), or if the saved kintera version is not 2.7.8 |
| 9 | DR 75, R 51 | a floor that is not exempt makes the step "not determined" and the run "marked" | prints both |
| 10 | DR 79-80 | E + P if gas crosses a closed end | OPEN. C2 has g = 0, so its P is 0; its K1 rows are reported only |
| 11 | R 45 | which gases are condensable | H2O only, as in C5 |
