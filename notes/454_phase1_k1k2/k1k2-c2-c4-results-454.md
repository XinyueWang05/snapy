# K1 and K2 on the real C2 to C4 runs (#454 study): results

## 1. Outcome

**All 158 scored rows pass. MISS 0, NO PASS 0, OPEN 0, MARKED 0, not determined 0. No run missing, no script stop.** Limit: 1e-13 per step.

- The **80 rows of the agreed list** (mass, E + P, K2) all pass. None is missing.
- The other **78 scored rows** are the momentum rows m1, m2 and m3 of the same 26 C3 and C4 runs (K1, R 43). They belong to the agreed set and all pass too. K1 has 26 runs x 5 = 130 rows and K2 has 28, total 158. The earlier 80 counted only the rows decided by the new single scale (mass, E + P, K2).
- The 52 m2 and m3 rows are exactly 0, so they say little: every step's residual is 0 there.
- The largest value of any scored row is 7.35e-16, m1 of `C3-D-on-0.9-g-10-u0-dt110-s1`, about 1/136 of the limit.

| Deck | Quantity | Rows | pass | MISS | NO PASS | OPEN | MARKED | largest value | in the list of 80 |
|---|---|---|---|---|---|---|---|---|---|
| C2 | K2, H2O | 2 | 2 | 0 | 0 | 0 | 0 | 1.58e-17 | yes |
| C3 | K1, mass | 24 | 24 | 0 | 0 | 0 | 0 | 4.82e-17 | yes |
| C3 | K1, E + P | 24 | 24 | 0 | 0 | 0 | 0 | 2.58e-17 | yes |
| C3 | K2, H2O | 24 | 24 | 0 | 0 | 0 | 0 | 4.02e-17 | yes |
| C3 | K1, m1 | 24 | 24 | 0 | 0 | 0 | 0 | 7.35e-16 | no |
| C3 | K1, m2 | 24 | 24 | 0 | 0 | 0 | 0 | 0 | no |
| C3 | K1, m3 | 24 | 24 | 0 | 0 | 0 | 0 | 0 | no |
| C4 | K1, mass | 2 | 2 | 0 | 0 | 0 | 0 | 3.24e-17 | yes |
| C4 | K1, E + P | 2 | 2 | 0 | 0 | 0 | 0 | 1.71e-17 | yes |
| C4 | K2, H2O | 2 | 2 | 0 | 0 | 0 | 0 | 2.8e-17 | yes |
| C4 | K1, m1 | 2 | 2 | 0 | 0 | 0 | 0 | 1.32e-16 | no |
| C4 | K1, m2 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | no |
| C4 | K1, m3 | 2 | 2 | 0 | 0 | 0 | 0 | 0 | no |

In C2 only K2 is scored; mass and E + P are reported only (R 43, R 45).

## 2. The E + P corner

**Corner rows: 0. Run names: none.** The case is: all saved values finite, gas crosses a closed end, and the E + P ratio itself is not finite. No row was relabelled, so the outcomes below are the script's own.

Looked for in all 126 runs, closure on and off, and separately in a second reading of the files that does not use the script's loader:

- runs with a value that is not finite: 0 of 126;
- runs with gas crossing a closed end in an accepted step: 0 of the 98 runs with closed ends (C3 and C4; C2 has open ends);
- E + P rows whose ratio is not finite: 0.

## 3. Scored rows

The value is the largest relative residual of any accepted step, on the scale that decides the row; the step is in brackets. Every outcome is the script's own output; there is no row where the reported outcome differs. All these runs have key on, face rule D, and all their steps accepted.

| Run | Deck | Closure | Quantity | Value (step) | Scale | Limit | Outcome | In the list of 80 |
|---|---|---|---|---|---|---|---|---|
| `C2-D-on-0.65-g0-u-4-dt110` | C2 | on | K2 H2O | 1.2678491919360594e-17 (16) | own | 1e-13 | pass | yes |
| `C2-D-on-0.65-g0-u-4-dt27.5` | C2 | on | K2 H2O | 1.584117071145434e-17 (47) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 mass | 2.5930431287249897e-17 (1) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m1 | 2.611469003382038e-16 (2) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 E + P | 2.4498988637244405e-17 (6) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-10-u0-dt110-s1` | C3 | off | K2 H2O | 3.5829435080154515e-17 (10) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 mass | 1.9447823465437424e-17 (13) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m1 | 3.3395172891922266e-16 (15) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 E + P | 1.156776832272847e-17 (9) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-10-u0-dt110-s2` | C3 | off | K2 H2O | 2.3378071116129188e-17 (9) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 mass | 2.1962429346496354e-17 (7) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m1 | 3.7736928765538675e-16 (8) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 E + P | 1.7319292072895217e-17 (15) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-10-u0-dt110-s3` | C3 | off | K2 H2O | 2.0259112674951567e-17 (18) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 mass | 2.7241984089043447e-17 (1) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m1 | 1.0226885997892469e-16 (8) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + P | 9.67212104540785e-18 (7) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K2 H2O | 1.6099409876226745e-17 (12) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 mass | 3.2775512107130395e-17 (1) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m1 | 9.829123978171147e-17 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + P | 1.1652216818905314e-17 (13) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K2 H2O | 1.530517232233289e-17 (12) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 mass | 2.4900876081391275e-17 (1) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m1 | 1.01919711055877e-16 (14) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + P | 9.139955846975708e-18 (18) | own | 1e-13 | pass | yes |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K2 H2O | 1.5648626399692396e-17 (14) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 mass | 3.6635834858411264e-17 (8) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m1 | 4.2900291473692927e-16 (20) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 E + P | 2.3437040873370543e-17 (4) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-10-u0-dt110-s1` | C3 | off | K2 H2O | 2.8242674504713973e-17 (13) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 mass | 2.9243307123216616e-17 (20) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m1 | 3.159941060022731e-16 (4) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 E + P | 1.6116947059696126e-17 (8) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-10-u0-dt110-s2` | C3 | off | K2 H2O | 2.8834175325259694e-17 (14) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 mass | 2.6211919987900523e-17 (2) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m1 | 3.592384932462074e-16 (13) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 E + P | 1.8925685587886073e-17 (18) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-10-u0-dt110-s3` | C3 | off | K2 H2O | 2.2616862133613493e-17 (13) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 mass | 1.8562805781765305e-17 (9) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m1 | 1.128799237003107e-16 (20) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + P | 1.3826017726293331e-17 (15) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K2 H2O | 2.043234529440099e-17 (1) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 mass | 1.9376963930088346e-17 (1) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m1 | 9.483541900291367e-17 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + P | 1.3824597173946043e-17 (20) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K2 H2O | 2.62486525617288e-17 (11) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 mass | 1.628316296646079e-17 (15) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m1 | 8.30651543433713e-17 (20) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + P | 1.5393263969689075e-17 (8) | own | 1e-13 | pass | yes |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K2 H2O | 2.6016000271035687e-17 (15) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 mass | 2.0670521737878922e-17 (14) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 m1 | 3.2520801643414496e-16 (7) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 E + P | 1.9347211174604424e-17 (2) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-10-u0-dt110-s1` | C3 | on | K2 H2O | 1.8909509052547008e-17 (7) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 mass | 2.4315546776478105e-17 (12) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 m1 | 3.8567720229304594e-16 (10) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 E + P | 1.499365718816913e-17 (15) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-10-u0-dt110-s2` | C3 | on | K2 H2O | 2.007464802363267e-17 (7) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 mass | 1.3934146350088023e-17 (13) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 m1 | 3.2727617970956347e-16 (13) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 E + P | 1.524391103476303e-17 (5) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-10-u0-dt110-s3` | C3 | on | K2 H2O | 1.7910011809176265e-17 (11) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 mass | 1.8516036060521717e-17 (1) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 m1 | 1.1854147173891684e-16 (16) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + P | 1.1658585026028228e-17 (2) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K2 H2O | 1.2299949145437234e-17 (7) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 mass | 2.106997206886954e-17 (1) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 m1 | 1.3524416283210975e-16 (15) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + P | 8.509746414161681e-18 (19) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K2 H2O | 1.670045451160588e-17 (5) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 mass | 1.9154520062608673e-17 (1) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 m1 | 1.19035368625812e-16 (16) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + P | 8.504921584572297e-18 (10) | own | 1e-13 | pass | yes |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K2 H2O | 1.5927682837546992e-17 (5) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 mass | 2.7981168241598023e-17 (2) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 m1 | 7.345652860761654e-16 (6) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 E + P | 2.582302081896695e-17 (18) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-10-u0-dt110-s1` | C3 | on | K2 H2O | 3.354949751456647e-17 (2) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 mass | 2.1614128347718487e-17 (12) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 m1 | 2.8086956879118736e-16 (13) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 E + P | 2.0616719918260225e-17 (12) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-10-u0-dt110-s2` | C3 | on | K2 H2O | 4.015849627307506e-17 (12) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 mass | 4.816412125033828e-17 (4) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 m1 | 4.753110735994874e-16 (11) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 E + P | 1.5479913579075728e-17 (12) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-10-u0-dt110-s3` | C3 | on | K2 H2O | 2.4210219951752457e-17 (3) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 mass | 2.279642815304511e-17 (8) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 m1 | 1.0397440435352014e-16 (13) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + P | 1.1978344105619784e-17 (16) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K2 H2O | 3.0258483218968913e-17 (8) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 mass | 2.3122091412374327e-17 (13) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 m1 | 9.60132013965243e-17 (16) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + P | 1.3865052555697157e-17 (2) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K2 H2O | 2.7234003439958455e-17 (18) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 mass | 2.4261912820026583e-17 (3) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 m1 | 1.1908787741792915e-16 (14) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + P | 1.7167243836478615e-17 (7) | own | 1e-13 | pass | yes |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K2 H2O | 3.8004435956163134e-17 (3) | own | 1e-13 | pass | yes |
| `C4-D-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 mass | 2.076280085278016e-17 (13) | own | 1e-13 | pass | yes |
| `C4-D-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 m1 | 9.478078970990626e-17 (12) | own | 1e-13 | pass | no |
| `C4-D-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C4-D-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C4-D-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 E + P | 1.7094926494276756e-17 (10) | own | 1e-13 | pass | yes |
| `C4-D-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K2 H2O | 2.6933721384918886e-17 (6) | own | 1e-13 | pass | yes |
| `C4-D-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 mass | 3.241303910906237e-17 (6) | own | 1e-13 | pass | yes |
| `C4-D-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 m1 | 1.3202732651333176e-16 (36) | own | 1e-13 | pass | no |
| `C4-D-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 m2 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C4-D-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 m3 | 0.0 (1) | M c | 1e-13 | pass | no |
| `C4-D-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 E + P | 1.68576168130084e-17 (9) | own | 1e-13 | pass | yes |
| `C4-D-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K2 H2O | 2.7978393644939153e-17 (14) | own | 1e-13 | pass | yes |

## 4. Reported only, NOT scored

706 rows. They decide nothing and are in no count above. They are the face rules P and B, the runs with the key off, C2's K1 rows, C2's K2 rows with closure off or 40 m/s wind, C4 with closure off, and the plain E + rho\|g\|z sum.

Worth knowing:

- **Above 1e-13 outside the plain E + rho\|g\|z rows:** three rows, all E + P of C2 with the key off: `C2-off-off-0.65-g0-u-4-dt110` 4.68e-08; `C2-off-off-0.65-g0-u-4-dt27.5` 2.46e-09; `C2-off-off-0.65-g0-u-40-dt27.5` 8.76e-08. Cause not tested.
- **E + rho\|g\|z**, the sum without the slope term of P, is above 1e-13 in 34 runs, among them both scored C4 runs, whose E + P rows are near 1.7e-17.
- **Ended early:** 28 of 126 runs. None has a scored row. All C2 runs with 40 m/s wind but one took no step, so they have no value.
- **Floors that mark a run:** `species_clamp` in two C2 runs with the key off. No floor marks a scored run.
- **Steps with a cut or short cell:** six C2 runs with 4 m/s wind and dt 110. One of them, `C2-D-on-0.65-g0-u-4-dt110` (1 step), has a scored K2 row; a cut step only affects m1, which is reported only in C2.

| Run that ended early | Steps accepted | End |
|---|---|---|
| `C2-B-off-0.65-g0-u-40-dt110` | 0 of 20 | rejected at step 1, attempt 1 |
| `C2-B-off-0.65-g0-u-40-dt27.5` | 0 of 80 | rejected at step 1, attempt 1 |
| `C2-B-on-0.65-g0-u-40-dt110` | 0 of 20 | rejected at step 1, attempt 1 |
| `C2-B-on-0.65-g0-u-40-dt27.5` | 0 of 80 | rejected at step 1, attempt 1 |
| `C2-D-off-0.65-g0-u-40-dt110` | 0 of 20 | rejected at step 1, attempt 1 |
| `C2-D-off-0.65-g0-u-40-dt27.5` | 0 of 80 | rejected at step 1, attempt 1 |
| `C2-D-on-0.65-g0-u-40-dt110` | 0 of 20 | rejected at step 1, attempt 1 |
| `C2-D-on-0.65-g0-u-40-dt27.5` | 0 of 80 | rejected at step 1, attempt 1 |
| `C2-P-off-0.65-g0-u-40-dt110` | 0 of 20 | rejected at step 1, attempt 1 |
| `C2-P-off-0.65-g0-u-40-dt27.5` | 0 of 80 | rejected at step 1, attempt 1 |
| `C2-P-on-0.65-g0-u-40-dt110` | 0 of 20 | rejected at step 1, attempt 1 |
| `C2-P-on-0.65-g0-u-40-dt27.5` | 0 of 80 | rejected at step 1, attempt 1 |
| `C2-off-off-0.65-g0-u-4-dt110` | 1 of 20 | rejected at step 2, attempt 1 |
| `C2-off-off-0.65-g0-u-40-dt110` | 0 of 20 | rejected at step 1, attempt 1 |
| `C2-off-off-0.65-g0-u-40-dt27.5` | 2 of 80 | rejected at step 3, attempt 1 |
| `C3-off-off-0.8-g-10-u0-dt110-s1` | 2 of 20 | rejected at step 3, attempt 1 |
| `C3-off-off-0.8-g-10-u0-dt110-s2` | 2 of 20 | rejected at step 3, attempt 1 |
| `C3-off-off-0.8-g-10-u0-dt110-s3` | 2 of 20 | rejected at step 3, attempt 1 |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s1` | 2 of 20 | rejected at step 3, attempt 1 |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s2` | 2 of 20 | rejected at step 3, attempt 1 |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s3` | 2 of 20 | rejected at step 3, attempt 1 |
| `C3-off-off-0.9-g-10-u0-dt110-s1` | 1 of 20 | rejected at step 2, attempt 1 |
| `C3-off-off-0.9-g-10-u0-dt110-s2` | 2 of 20 | rejected at step 3, attempt 1 |
| `C3-off-off-0.9-g-10-u0-dt110-s3` | 1 of 20 | rejected at step 2, attempt 1 |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s1` | 1 of 20 | rejected at step 2, attempt 1 |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s2` | 1 of 20 | rejected at step 2, attempt 1 |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s3` | 1 of 20 | rejected at step 2, attempt 1 |
| `C4-off-off-0.8-g-10-u-0.1-dt110-s1` | 1 of 20 | rejected at step 2, attempt 1 |

| Run | Deck | Closure | Quantity | Value (step) | Scale | Script output |
|---|---|---|---|---|---|---|
| `C2-B-off-0.65-g0-u-4-dt110` | C2 | off | K1 mass | 1.3022406836752898e-16 (1) | own | reported |
| `C2-B-off-0.65-g0-u-4-dt110` | C2 | off | K1 m1 | - | - | reported, 20 steps not determined |
| `C2-B-off-0.65-g0-u-4-dt110` | C2 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C2-B-off-0.65-g0-u-4-dt110` | C2 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C2-B-off-0.65-g0-u-4-dt110` | C2 | off | K1 E + P | 9.821473629455622e-18 (3) | own | reported |
| `C2-B-off-0.65-g0-u-4-dt110` | C2 | off | K1 E + rho\|g\|z | 9.821473629455622e-18 (3) | own | reported |
| `C2-B-off-0.65-g0-u-4-dt110` | C2 | off | K2 H2O | 9.229240950588342e-18 (7) | own | reported |
| `C2-B-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 mass | 1.2980937842353632e-16 (1) | own | reported |
| `C2-B-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m1 | 1.3578391801822952e-16 (56) | own | reported |
| `C2-B-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C2-B-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C2-B-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 E + P | 1.4639947232772206e-17 (1) | own | reported |
| `C2-B-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 E + rho\|g\|z | 1.4639947232772206e-17 (1) | own | reported |
| `C2-B-off-0.65-g0-u-4-dt27.5` | C2 | off | K2 H2O | 2.2988290170794667e-17 (80) | own | reported |
| `C2-B-off-0.65-g0-u-40-dt110` | C2 | off | K1 mass | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt110` | C2 | off | K1 m1 | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt110` | C2 | off | K1 m2 | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt110` | C2 | off | K1 m3 | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt110` | C2 | off | K1 E + P | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt110` | C2 | off | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt110` | C2 | off | K2 H2O | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 mass | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m1 | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m2 | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m3 | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 E + P | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-B-off-0.65-g0-u-40-dt27.5` | C2 | off | K2 H2O | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-4-dt110` | C2 | on | K1 mass | 1.1699899249614916e-16 (1) | own | reported |
| `C2-B-on-0.65-g0-u-4-dt110` | C2 | on | K1 m1 | - | - | reported, 20 steps not determined |
| `C2-B-on-0.65-g0-u-4-dt110` | C2 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C2-B-on-0.65-g0-u-4-dt110` | C2 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C2-B-on-0.65-g0-u-4-dt110` | C2 | on | K1 E + P | 9.917195792214989e-18 (17) | own | reported |
| `C2-B-on-0.65-g0-u-4-dt110` | C2 | on | K1 E + rho\|g\|z | 9.917195792214989e-18 (17) | own | reported |
| `C2-B-on-0.65-g0-u-4-dt110` | C2 | on | K2 H2O | 1.1351238816136108e-17 (9) | own | reported |
| `C2-B-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 mass | 1.2130421004168886e-16 (1) | own | reported |
| `C2-B-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 m1 | 1.3757342615959256e-16 (45) | own | reported |
| `C2-B-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C2-B-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C2-B-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 E + P | 1.3118045637661554e-17 (7) | own | reported |
| `C2-B-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 E + rho\|g\|z | 1.3118045637661554e-17 (7) | own | reported |
| `C2-B-on-0.65-g0-u-4-dt27.5` | C2 | on | K2 H2O | 1.8360418379640044e-17 (29) | own | reported |
| `C2-B-on-0.65-g0-u-40-dt110` | C2 | on | K1 mass | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt110` | C2 | on | K1 m1 | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt110` | C2 | on | K1 m2 | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt110` | C2 | on | K1 m3 | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt110` | C2 | on | K1 E + P | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt110` | C2 | on | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt110` | C2 | on | K2 H2O | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 mass | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 m1 | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 m2 | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 m3 | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 E + P | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-B-on-0.65-g0-u-40-dt27.5` | C2 | on | K2 H2O | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-4-dt110` | C2 | off | K1 mass | 1.1387305858353657e-16 (1) | own | reported |
| `C2-D-off-0.65-g0-u-4-dt110` | C2 | off | K1 m1 | 2.7661103092345653e-16 (2) | own | reported, 8 steps not determined |
| `C2-D-off-0.65-g0-u-4-dt110` | C2 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C2-D-off-0.65-g0-u-4-dt110` | C2 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C2-D-off-0.65-g0-u-4-dt110` | C2 | off | K1 E + P | 7.915008820494413e-18 (14) | own | reported |
| `C2-D-off-0.65-g0-u-4-dt110` | C2 | off | K1 E + rho\|g\|z | 7.915008820494413e-18 (14) | own | reported |
| `C2-D-off-0.65-g0-u-4-dt110` | C2 | off | K2 H2O | 1.6917306240027723e-17 (19) | own | reported |
| `C2-D-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 mass | 1.2267434354990465e-16 (1) | own | reported |
| `C2-D-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m1 | 1.5553003487938596e-16 (11) | own | reported |
| `C2-D-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C2-D-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C2-D-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 E + P | 1.7923206639067304e-17 (29) | own | reported |
| `C2-D-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 E + rho\|g\|z | 1.7923206639067304e-17 (29) | own | reported |
| `C2-D-off-0.65-g0-u-4-dt27.5` | C2 | off | K2 H2O | 1.5079087904564284e-17 (4) | own | reported |
| `C2-D-off-0.65-g0-u-40-dt110` | C2 | off | K1 mass | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt110` | C2 | off | K1 m1 | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt110` | C2 | off | K1 m2 | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt110` | C2 | off | K1 m3 | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt110` | C2 | off | K1 E + P | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt110` | C2 | off | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt110` | C2 | off | K2 H2O | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 mass | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m1 | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m2 | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m3 | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 E + P | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-D-off-0.65-g0-u-40-dt27.5` | C2 | off | K2 H2O | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-4-dt110` | C2 | on | K1 mass | 1.1761730145707098e-16 (1) | own | reported |
| `C2-D-on-0.65-g0-u-4-dt110` | C2 | on | K1 m1 | 1.7956915332878953e-16 (14) | own | reported, 1 steps not determined |
| `C2-D-on-0.65-g0-u-4-dt110` | C2 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C2-D-on-0.65-g0-u-4-dt110` | C2 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C2-D-on-0.65-g0-u-4-dt110` | C2 | on | K1 E + P | 1.1744595321456615e-17 (8) | own | reported |
| `C2-D-on-0.65-g0-u-4-dt110` | C2 | on | K1 E + rho\|g\|z | 1.1744595321456615e-17 (8) | own | reported |
| `C2-D-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 mass | 1.1992545934138177e-16 (1) | own | reported |
| `C2-D-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 m1 | 2.0515739890722527e-16 (73) | own | reported |
| `C2-D-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C2-D-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C2-D-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 E + P | 1.4383353999905763e-17 (11) | own | reported |
| `C2-D-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 E + rho\|g\|z | 1.4383353999905763e-17 (11) | own | reported |
| `C2-D-on-0.65-g0-u-40-dt110` | C2 | on | K1 mass | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt110` | C2 | on | K1 m1 | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt110` | C2 | on | K1 m2 | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt110` | C2 | on | K1 m3 | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt110` | C2 | on | K1 E + P | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt110` | C2 | on | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt110` | C2 | on | K2 H2O | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 mass | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 m1 | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 m2 | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 m3 | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 E + P | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-D-on-0.65-g0-u-40-dt27.5` | C2 | on | K2 H2O | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-4-dt110` | C2 | off | K1 mass | 1.1387305858353657e-16 (1) | own | reported |
| `C2-P-off-0.65-g0-u-4-dt110` | C2 | off | K1 m1 | 2.7661103092345653e-16 (2) | own | reported, 8 steps not determined |
| `C2-P-off-0.65-g0-u-4-dt110` | C2 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C2-P-off-0.65-g0-u-4-dt110` | C2 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C2-P-off-0.65-g0-u-4-dt110` | C2 | off | K1 E + P | 7.915008820494413e-18 (14) | own | reported |
| `C2-P-off-0.65-g0-u-4-dt110` | C2 | off | K1 E + rho\|g\|z | 7.915008820494413e-18 (14) | own | reported |
| `C2-P-off-0.65-g0-u-4-dt110` | C2 | off | K2 H2O | 1.6917306240027723e-17 (19) | own | reported |
| `C2-P-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 mass | 1.2267434354990465e-16 (1) | own | reported |
| `C2-P-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m1 | 1.5553003487938596e-16 (11) | own | reported |
| `C2-P-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C2-P-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C2-P-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 E + P | 1.7923206639067304e-17 (29) | own | reported |
| `C2-P-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 E + rho\|g\|z | 1.7923206639067304e-17 (29) | own | reported |
| `C2-P-off-0.65-g0-u-4-dt27.5` | C2 | off | K2 H2O | 1.5079087904564284e-17 (4) | own | reported |
| `C2-P-off-0.65-g0-u-40-dt110` | C2 | off | K1 mass | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt110` | C2 | off | K1 m1 | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt110` | C2 | off | K1 m2 | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt110` | C2 | off | K1 m3 | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt110` | C2 | off | K1 E + P | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt110` | C2 | off | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt110` | C2 | off | K2 H2O | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 mass | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m1 | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m2 | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m3 | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 E + P | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-P-off-0.65-g0-u-40-dt27.5` | C2 | off | K2 H2O | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-4-dt110` | C2 | on | K1 mass | 1.1761730145707098e-16 (1) | own | reported |
| `C2-P-on-0.65-g0-u-4-dt110` | C2 | on | K1 m1 | 1.7956915332878953e-16 (14) | own | reported, 1 steps not determined |
| `C2-P-on-0.65-g0-u-4-dt110` | C2 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C2-P-on-0.65-g0-u-4-dt110` | C2 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C2-P-on-0.65-g0-u-4-dt110` | C2 | on | K1 E + P | 1.1744595321456615e-17 (8) | own | reported |
| `C2-P-on-0.65-g0-u-4-dt110` | C2 | on | K1 E + rho\|g\|z | 1.1744595321456615e-17 (8) | own | reported |
| `C2-P-on-0.65-g0-u-4-dt110` | C2 | on | K2 H2O | 1.2678491919360594e-17 (16) | own | reported |
| `C2-P-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 mass | 1.1992545934138177e-16 (1) | own | reported |
| `C2-P-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 m1 | 2.0515739890722527e-16 (73) | own | reported |
| `C2-P-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C2-P-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C2-P-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 E + P | 1.4383353999905763e-17 (11) | own | reported |
| `C2-P-on-0.65-g0-u-4-dt27.5` | C2 | on | K1 E + rho\|g\|z | 1.4383353999905763e-17 (11) | own | reported |
| `C2-P-on-0.65-g0-u-4-dt27.5` | C2 | on | K2 H2O | 1.584117071145434e-17 (47) | own | reported |
| `C2-P-on-0.65-g0-u-40-dt110` | C2 | on | K1 mass | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt110` | C2 | on | K1 m1 | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt110` | C2 | on | K1 m2 | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt110` | C2 | on | K1 m3 | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt110` | C2 | on | K1 E + P | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt110` | C2 | on | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt110` | C2 | on | K2 H2O | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 mass | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 m1 | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 m2 | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 m3 | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 E + P | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt27.5` | C2 | on | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-P-on-0.65-g0-u-40-dt27.5` | C2 | on | K2 H2O | - | - | reported, no accepted step |
| `C2-off-off-0.65-g0-u-4-dt110` | C2 | off | K1 mass | 1.1761742382601996e-16 (1) | own | reported |
| `C2-off-off-0.65-g0-u-4-dt110` | C2 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C2-off-off-0.65-g0-u-4-dt110` | C2 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C2-off-off-0.65-g0-u-4-dt110` | C2 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C2-off-off-0.65-g0-u-4-dt110` | C2 | off | K1 E + P | 4.6766955572058736e-08 (1) | own | reported |
| `C2-off-off-0.65-g0-u-4-dt110` | C2 | off | K1 E + rho\|g\|z | 4.6766955572058736e-08 (1) | own | reported |
| `C2-off-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 mass | 1.145655519477859e-16 (1) | own | reported |
| `C2-off-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C2-off-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C2-off-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C2-off-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 E + P | 2.45609638236115e-09 (4) | own | reported |
| `C2-off-off-0.65-g0-u-4-dt27.5` | C2 | off | K1 E + rho\|g\|z | 2.45609638236115e-09 (4) | own | reported |
| `C2-off-off-0.65-g0-u-40-dt110` | C2 | off | K1 mass | - | - | reported, no accepted step |
| `C2-off-off-0.65-g0-u-40-dt110` | C2 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C2-off-off-0.65-g0-u-40-dt110` | C2 | off | K1 m2 | - | - | reported, no accepted step |
| `C2-off-off-0.65-g0-u-40-dt110` | C2 | off | K1 m3 | - | - | reported, no accepted step |
| `C2-off-off-0.65-g0-u-40-dt110` | C2 | off | K1 E + P | - | - | reported, no accepted step |
| `C2-off-off-0.65-g0-u-40-dt110` | C2 | off | K1 E + rho\|g\|z | - | - | reported, no accepted step |
| `C2-off-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 mass | 1.1770474756831573e-16 (1) | own | reported |
| `C2-off-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C2-off-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C2-off-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C2-off-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 E + P | 8.758981038897609e-08 (2) | own | reported |
| `C2-off-off-0.65-g0-u-40-dt27.5` | C2 | off | K1 E + rho\|g\|z | 8.758981038897609e-08 (2) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 mass | 2.782215314272542e-17 (9) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m1 | 2.8753555104954556e-16 (17) | M c | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 E + P | 1.4959139416225142e-17 (5) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 7.964084327204303e-14 (1) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s1` | C3 | off | K2 H2O | 2.1704713207736365e-17 (15) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 mass | 2.6414896640481434e-17 (3) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m1 | 2.988800111865464e-16 (12) | M c | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 E + P | 1.649949498922554e-17 (20) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 7.821471274674357e-14 (1) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s2` | C3 | off | K2 H2O | 2.662879002253459e-17 (11) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 mass | 2.2170057355024154e-17 (20) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m1 | 3.634421844108057e-16 (19) | M c | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 E + P | 1.4415484508107355e-17 (11) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 3.3900116866787486e-14 (2) | own | reported |
| `C3-B-off-0.8-g-10-u0-dt110-s3` | C3 | off | K2 H2O | 1.788365971613071e-17 (1) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 mass | 2.319825207582606e-17 (1) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m1 | 1.0112988741076556e-16 (12) | M c | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + P | 9.178685855073552e-18 (1) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 9.180384203375074e-18 (1) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K2 H2O | 1.0711474037649528e-17 (8) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 mass | 2.553936008347823e-17 (1) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m1 | 1.425298057438417e-16 (20) | M c | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + P | 1.3549209372306972e-17 (15) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 1.3549209570728592e-17 (15) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K2 H2O | 1.1677438630223133e-17 (20) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 mass | 2.5326532082782578e-17 (1) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m1 | 1.3286866111694645e-16 (3) | M c | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + P | 6.618530836487915e-18 (17) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 6.61853073668899e-18 (17) | own | reported |
| `C3-B-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K2 H2O | 1.3416174896855621e-17 (8) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 mass | 2.996452934128438e-17 (10) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m1 | 3.339764723535925e-16 (2) | M c | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 E + P | 1.77211131881675e-17 (15) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 1.7700794227155763e-13 (1) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s1` | C3 | off | K2 H2O | 2.1899831253099704e-17 (4) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 mass | 2.3259416532685586e-17 (16) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m1 | 3.6277661675736084e-16 (11) | M c | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 E + P | 1.8989388935948114e-17 (6) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 1.7367161497517751e-13 (1) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s2` | C3 | off | K2 H2O | 2.6419707906000503e-17 (4) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 mass | 3.2398654327263114e-17 (5) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m1 | 3.0442664038380924e-16 (1) | M c | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 E + P | 1.622698011543965e-17 (9) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 7.077841271108971e-14 (2) | own | reported |
| `C3-B-off-0.9-g-10-u0-dt110-s3` | C3 | off | K2 H2O | 2.5204926502891814e-17 (3) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 mass | 1.970262718941756e-17 (5) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m1 | 1.1915863419536678e-16 (17) | M c | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + P | 9.830305831085522e-18 (20) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 9.830306367797818e-18 (20) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K2 H2O | 2.6659215427657827e-17 (4) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 mass | 3.191499941426315e-17 (17) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m1 | 1.0240367077338164e-16 (1) | M c | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + P | 1.4436968764125014e-17 (20) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 1.443696841008114e-17 (20) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K2 H2O | 2.2252507333352985e-17 (17) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 mass | 2.5238902598014228e-17 (4) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m1 | 1.0812933031029908e-16 (9) | M c | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + P | 1.8371556637291283e-17 (3) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 1.83709226171334e-17 (3) | own | reported |
| `C3-B-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K2 H2O | 2.6850811431758033e-17 (13) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 mass | 1.2388471175492165e-17 (9) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 m1 | 2.8977211256855885e-16 (6) | M c | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 E + P | 1.8070053612676924e-17 (19) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 7.965071962978704e-14 (1) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s1` | C3 | on | K2 H2O | 1.8777748587319226e-17 (17) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 mass | 1.9424753686712112e-17 (8) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 m1 | 2.9781015063394595e-16 (11) | M c | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 E + P | 1.1179443388358622e-17 (17) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 7.820605745026716e-14 (1) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s2` | C3 | on | K2 H2O | 1.8295881743057626e-17 (7) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 mass | 1.81789856355453e-17 (19) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 m1 | 3.042249893822251e-16 (19) | M c | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 E + P | 1.5148987161917066e-17 (2) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 3.386661750395461e-14 (2) | own | reported |
| `C3-B-on-0.8-g-10-u0-dt110-s3` | C3 | on | K2 H2O | 2.6263625304617598e-17 (7) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 mass | 2.0857144068173892e-17 (9) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 m1 | 1.0681957175870337e-16 (14) | M c | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + P | 1.0402402340878092e-17 (13) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 1.0402401764981803e-17 (13) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K2 H2O | 1.9920336486851225e-17 (14) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 mass | 1.447230404730433e-17 (8) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 m1 | 1.0565252263185685e-16 (16) | M c | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + P | 1.0345170050515024e-17 (5) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 1.0345040248167722e-17 (5) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K2 H2O | 1.708684034863532e-17 (15) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 mass | 2.4900876081391275e-17 (1) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 m1 | 9.333197506541213e-17 (20) | M c | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + P | 1.1031031345856453e-17 (15) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 1.1031031608853708e-17 (15) | own | reported |
| `C3-B-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K2 H2O | 1.5970614597216932e-17 (17) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 mass | 3.052798419914984e-17 (13) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 m1 | 5.29161770450226e-16 (12) | M c | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 E + P | 1.8479762151451793e-17 (1) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 1.7703011086707743e-13 (1) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s1` | C3 | on | K2 H2O | 1.774661360447271e-17 (11) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 mass | 2.6527454708305173e-17 (2) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 m1 | 5.358445776701602e-16 (10) | M c | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 E + P | 2.0605137491339855e-17 (7) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 1.7365780882791543e-13 (1) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s2` | C3 | on | K2 H2O | 2.2066675003690166e-17 (18) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 mass | 3.7357057076479036e-17 (6) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 m1 | 4.957114273214485e-16 (20) | M c | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 E + P | 3.0062189071822705e-17 (2) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 7.072277694903147e-14 (2) | own | reported |
| `C3-B-on-0.9-g-10-u0-dt110-s3` | C3 | on | K2 H2O | 3.909268250442215e-17 (6) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 mass | 2.0191122078411383e-17 (14) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 m1 | 9.658481795489153e-17 (13) | M c | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + P | 1.4709559469716713e-17 (5) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 1.4709549872384724e-17 (5) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K2 H2O | 2.6002314842171387e-17 (11) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 mass | 2.5076070968349618e-17 (17) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 m1 | 1.2090760829473584e-16 (16) | M c | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + P | 1.2671515950675921e-17 (4) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 1.2670834639077809e-17 (4) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K2 H2O | 2.2799924487925017e-17 (17) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 mass | 2.1493775115728246e-17 (3) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 m1 | 6.67120076483135e-17 (1) | M c | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + P | 1.3839537740589403e-17 (10) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 1.3839539733236733e-17 (10) | own | reported |
| `C3-B-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K2 H2O | 1.8461643537941686e-17 (9) | own | reported |
| `C3-D-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 7.965178536170612e-14 (1) | own | reported |
| `C3-D-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 7.821953658595624e-14 (1) | own | reported |
| `C3-D-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 3.389902524664365e-14 (2) | own | reported |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 9.67211715914004e-18 (7) | own | reported |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 1.1652217120794542e-17 (13) | own | reported |
| `C3-D-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 9.13995612098029e-18 (18) | own | reported |
| `C3-D-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 1.7701463686309915e-13 (1) | own | reported |
| `C3-D-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 1.736723388713217e-13 (1) | own | reported |
| `C3-D-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 7.078294140536778e-14 (2) | own | reported |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 1.3826017524737966e-17 (15) | own | reported |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 1.3824596999712712e-17 (20) | own | reported |
| `C3-D-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 1.5393268546342836e-17 (8) | own | reported |
| `C3-D-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 7.965239373498786e-14 (1) | own | reported |
| `C3-D-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 7.821298255038911e-14 (1) | own | reported |
| `C3-D-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 3.387952278399494e-14 (2) | own | reported |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 1.1657520430282345e-17 (2) | own | reported |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 8.509746319646051e-18 (19) | own | reported |
| `C3-D-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 8.504920360426856e-18 (10) | own | reported |
| `C3-D-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 1.770482951382196e-13 (1) | own | reported |
| `C3-D-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 1.7364773219358823e-13 (1) | own | reported |
| `C3-D-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 7.074614431656607e-14 (2) | own | reported |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 1.1978343993612261e-17 (16) | own | reported |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 1.3866065143978767e-17 (2) | own | reported |
| `C3-D-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 1.7167263874972928e-17 (7) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 mass | 2.5676663721271472e-17 (11) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m1 | 3.8903071623166475e-16 (16) | M c | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 E + P | 1.092918954176472e-17 (20) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 7.965008536828054e-14 (1) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s1` | C3 | off | K2 H2O | 1.768225443356824e-17 (13) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 mass | 2.5307547261666492e-17 (17) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m1 | 3.7735072663334126e-16 (11) | M c | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 E + P | 1.6590104140578502e-17 (17) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 7.821611071088033e-14 (1) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s2` | C3 | off | K2 H2O | 2.2847264670497268e-17 (18) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 mass | 2.6322617525580188e-17 (13) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m1 | 4.628443958298217e-16 (5) | M c | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 E + P | 1.6305332522040616e-17 (5) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 3.39069038963774e-14 (2) | own | reported |
| `C3-P-off-0.8-g-10-u0-dt110-s3` | C3 | off | K2 H2O | 2.2873616763542827e-17 (7) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 mass | 2.873178009391301e-17 (1) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m1 | 1.0926895052310829e-16 (19) | M c | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + P | 1.4812392161767685e-17 (15) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 1.481239235989568e-17 (15) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K2 H2O | 1.365229957504028e-17 (18) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 mass | 2.0644316067478236e-17 (1) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m1 | 1.428283150636611e-16 (14) | M c | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + P | 7.730315447920131e-18 (5) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 7.730445543497173e-18 (5) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K2 H2O | 1.4661195927283824e-17 (3) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 mass | 1.745189605704346e-17 (3) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m1 | 1.014050057292765e-16 (17) | M c | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + P | 1.1346668898019958e-17 (14) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 1.1346668756393387e-17 (14) | own | reported |
| `C3-P-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K2 H2O | 1.732296502681998e-17 (1) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 mass | 2.929965260900316e-17 (8) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m1 | 5.34099452735892e-16 (6) | M c | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 E + P | 2.529022918062989e-17 (17) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 1.7701667535464118e-13 (1) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s1` | C3 | off | K2 H2O | 1.2896227426592694e-17 (20) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 mass | 3.425805535821909e-17 (9) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m1 | 4.2549508508336362e-16 (12) | M c | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 E + P | 1.724623368443229e-17 (13) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 1.7366731792766557e-13 (1) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s2` | C3 | off | K2 H2O | 3.0216992220034504e-17 (9) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 mass | 2.3710180418977942e-17 (15) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m1 | 3.526408129507795e-16 (7) | M c | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 E + P | 1.547412236561554e-17 (19) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 7.076422434666349e-14 (2) | own | reported |
| `C3-P-off-0.9-g-10-u0-dt110-s3` | C3 | off | K2 H2O | 2.764481773176479e-17 (12) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 mass | 3.435747385923227e-17 (10) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m1 | 1.3439799596161673e-16 (8) | M c | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + P | 1.4106563195420244e-17 (3) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 1.4107695481686128e-17 (3) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K2 H2O | 2.939630120051797e-17 (10) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 mass | 1.970262718941756e-17 (12) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m1 | 1.0625650909130669e-16 (7) | M c | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + P | 2.1086937904166072e-17 (7) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 2.1086849416813614e-17 (7) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K2 H2O | 1.988492813982896e-17 (12) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 mass | 1.9539795559752953e-17 (6) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m1 | 1.1112969507181758e-16 (7) | M c | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + P | 1.0032035427097642e-17 (7) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 1.0032016267911791e-17 (7) | own | reported |
| `C3-P-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K2 H2O | 1.966596127800015e-17 (9) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 mass | 2.597657084470052e-17 (12) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 m1 | 2.295281562707511e-16 (18) | M c | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 E + P | 1.360863158891667e-17 (2) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 7.965063333570453e-14 (1) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s1` | C3 | on | K2 H2O | 2.3108903308592435e-17 (16) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 mass | 2.3092848504036607e-17 (1) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 m1 | 2.966111846091887e-16 (16) | M c | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 E + P | 1.8885535974853605e-17 (12) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 7.82122619948001e-14 (1) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s2` | C3 | on | K2 H2O | 1.9728306229319647e-17 (3) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 mass | 1.9470893244162732e-17 (17) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 m1 | 2.5256204924332337e-16 (19) | M c | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 E + P | 2.5366247657337066e-17 (9) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 3.387163981955707e-14 (2) | own | reported |
| `C3-P-on-0.8-g-10-u0-dt110-s3` | C3 | on | K2 H2O | 1.769731277245142e-17 (12) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 mass | 2.319825207582606e-17 (16) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 m1 | 8.934101413487493e-17 (20) | M c | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + P | 1.0402401574631862e-17 (13) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 1.0402401070649123e-17 (13) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s1` | C3 | on | K2 H2O | 1.620673927540159e-17 (8) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 mass | 2.1282800069565193e-17 (1) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 m1 | 1.1696716382451987e-16 (14) | M c | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + P | 8.869971343190971e-18 (8) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 8.869935353099348e-18 (8) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s2` | C3 | on | K2 H2O | 2.2431844427542598e-17 (8) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 mass | 2.319825207582606e-17 (1) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 m1 | 1.0130247424387664e-16 (7) | M c | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + P | 9.13987137291498e-18 (16) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 9.139871212503004e-18 (16) | own | reported |
| `C3-P-on-0.8-g-1e-06-u0-dt110-s3` | C3 | on | K2 H2O | 1.9383689490977e-17 (2) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 mass | 3.184646856655497e-17 (11) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 m1 | 3.6746331596565667e-16 (14) | M c | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 E + P | 1.8560839139894388e-17 (9) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 1.7703958521981266e-13 (1) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s1` | C3 | on | K2 H2O | 2.4794173078819092e-17 (6) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 mass | 3.595968902897273e-17 (2) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 m1 | 4.716270068042303e-16 (10) | M c | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 E + P | 1.6997211505644316e-17 (6) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 1.7364529990254373e-13 (1) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s2` | C3 | on | K2 H2O | 3.917451539161652e-17 (2) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 mass | 3.158727933193687e-17 (7) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 m1 | 5.502029082533859e-16 (1) | M c | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 E + P | 1.7495255863220264e-17 (18) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 7.074093226432787e-14 (2) | own | reported |
| `C3-P-on-0.9-g-10-u0-dt110-s3` | C3 | on | K2 H2O | 2.5962079332952363e-17 (7) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 mass | 1.5957499707131576e-17 (19) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 m1 | 9.189929175061372e-17 (19) | M c | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + P | 1.141079959623853e-17 (8) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K1 E + rho\|g\|z | 1.141079475365651e-17 (8) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s1` | C3 | on | K2 H2O | 2.099344787783732e-17 (18) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 mass | 2.5401734227678833e-17 (15) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 m1 | 7.897013225552856e-17 (11) | M c | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + P | 1.2435003602423447e-17 (1) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K1 E + rho\|g\|z | 1.2431407361416372e-17 (1) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s2` | C3 | on | K2 H2O | 2.4633771955741314e-17 (8) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 mass | 1.8562805781765305e-17 (4) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 m1 | 1.0838944458428829e-16 (1) | M c | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + P | 1.6281439650637488e-17 (15) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K1 E + rho\|g\|z | 1.628143948498669e-17 (15) | own | reported |
| `C3-P-on-0.9-g-1e-06-u0-dt110-s3` | C3 | on | K2 H2O | 2.0692368442822705e-17 (7) | own | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 mass | 1.3818797456461466e-17 (2) | own | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 E + P | 5.2467013354859456e-18 (1) | own | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 4.052810042204391e-13 (2) | own | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 mass | 5.467537557898777e-18 (1) | own | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 E + P | 4.789340857228124e-18 (1) | own | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 1.887905909514782e-13 (2) | own | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 mass | 1.2365401396766855e-17 (1) | own | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 E + P | 3.809899078317508e-18 (1) | own | reported |
| `C3-off-off-0.8-g-10-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 1.9524860709300158e-13 (2) | own | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 mass | 2.3836736077913015e-17 (1) | own | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + P | 7.340574278893066e-18 (2) | own | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 7.233888808961251e-18 (2) | own | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 mass | 1.4685132047999982e-17 (1) | own | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + P | 5.380850530172631e-18 (1) | own | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 5.378764013945035e-18 (1) | own | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 mass | 1.4046648045913025e-17 (1) | own | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + P | 9.609299404268304e-18 (2) | own | reported |
| `C3-off-off-0.8-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 9.560698699976049e-18 (2) | own | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 mass | 1.9157465167425148e-18 (1) | own | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 E + P | 1.9458477226223137e-18 (1) | own | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 1.8310316517918565e-13 (1) | own | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 mass | 2.6076690822012817e-17 (1) | own | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 E + P | 1.4524363358145126e-17 (1) | own | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 7.436623021470289e-13 (2) | own | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 mass | 5.307744761092496e-18 (1) | own | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 E + P | 5.802795887105828e-18 (1) | own | reported |
| `C3-off-off-0.9-g-10-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 2.1968400593353485e-14 (1) | own | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 mass | 1.0421224298534908e-17 (1) | own | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + P | 1.898980810449701e-18 (1) | own | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s1` | C3 | off | K1 E + rho\|g\|z | 1.902297684920734e-18 (1) | own | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 mass | 3.4194642229567665e-18 (1) | own | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + P | 1.1145067111002908e-17 (1) | own | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s2` | C3 | off | K1 E + rho\|g\|z | 1.1148554920572008e-17 (1) | own | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 mass | 5.047780519602846e-18 (1) | own | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + P | 1.8487591656602024e-18 (1) | own | reported |
| `C3-off-off-0.9-g-1e-06-u0-dt110-s3` | C3 | off | K1 E + rho\|g\|z | 1.849041834155321e-18 (1) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 mass | 2.6322617525580188e-17 (5) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m1 | 8.365385214636271e-17 (19) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 E + P | 1.367335236253484e-17 (20) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 E + rho\|g\|z | 1.9658555630176227e-10 (1) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K2 H2O | 3.1564160591495196e-17 (7) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 mass | 3.4696947202868184e-17 (57) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m1 | 1.2676665899633352e-16 (43) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 E + P | 1.947233802843791e-17 (58) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 E + rho\|g\|z | 3.7282954087502165e-10 (1) | own | reported |
| `C4-B-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K2 H2O | 2.7897455073442084e-17 (77) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 mass | 2.2331545806101334e-17 (10) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 m1 | 1.1107320490692508e-16 (8) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 E + P | 1.9045180602154873e-17 (8) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 E + rho\|g\|z | 1.964184161761548e-10 (1) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K2 H2O | 3.0350082019039216e-17 (9) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 mass | 2.9990712342904677e-17 (49) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 m1 | 1.0943891263652678e-16 (38) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 E + P | 2.838223787969523e-17 (2) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 E + rho\|g\|z | 3.728136589238086e-10 (1) | own | reported |
| `C4-B-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K2 H2O | 3.558850165802371e-17 (60) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 mass | 2.8006711372527914e-17 (7) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m1 | 1.1629129425486733e-16 (20) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 E + P | 2.0365485374302446e-17 (5) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 E + rho\|g\|z | 1.9657697678446505e-10 (1) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K2 H2O | 3.280459125699674e-17 (14) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 mass | 3.151331773877522e-17 (32) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m1 | 1.4261288165359757e-16 (13) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 E + P | 2.751929358417394e-17 (19) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 E + rho\|g\|z | 3.7282959310882963e-10 (1) | own | reported |
| `C4-D-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K2 H2O | 2.155036523418382e-17 (68) | own | reported |
| `C4-D-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 E + rho\|g\|z | 1.964187692009304e-10 (1) | own | reported |
| `C4-D-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 E + rho\|g\|z | 3.728137094446791e-10 (1) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 mass | 1.891721855475526e-17 (2) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m1 | 1.2698560939019417e-16 (7) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 E + P | 1.443705806407118e-17 (13) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 E + rho\|g\|z | 1.965855699664302e-10 (1) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K2 H2O | 2.3950287993689838e-17 (13) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 mass | 3.9403182062831686e-17 (43) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m1 | 1.163045191811151e-16 (28) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 E + P | 1.9511170521736367e-17 (65) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 E + rho\|g\|z | 3.7282956017469315e-10 (1) | own | reported |
| `C4-P-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K2 H2O | 2.491402168221303e-17 (68) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 mass | 2.016298660592207e-17 (4) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 m1 | 1.0970397622159062e-16 (3) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 E + P | 1.5696956735532268e-17 (8) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K1 E + rho\|g\|z | 1.964184095746575e-10 (1) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt110-s1` | C4 | on | K2 H2O | 1.7465790812122605e-17 (4) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 mass | 3.095964304936776e-17 (19) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 m1 | 1.5512105474432836e-16 (43) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 m2 | 0.0 (1) | M c | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 m3 | 0.0 (1) | M c | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 E + P | 1.679721071232191e-17 (76) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K1 E + rho\|g\|z | 3.7281367173847985e-10 (1) | own | reported |
| `C4-P-on-0.8-g-10-u-0.1-dt27.5-s1` | C4 | on | K2 H2O | 2.855625739958099e-17 (42) | own | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 mass | 1.2965215643624949e-17 (1) | own | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C4-off-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 E + P | 8.292894679959597e-18 (1) | own | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt110-s1` | C4 | off | K1 E + rho\|g\|z | 1.885069384196654e-10 (1) | own | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 mass | 2.2193127133749465e-17 (10) | own | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m1 | - | - | not run (key off, DR 57) |
| `C4-off-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m2 | 0.0 (1) | M c | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 m3 | 0.0 (1) | M c | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 E + P | 1.8963200894080348e-17 (50) | own | reported |
| `C4-off-off-0.8-g-10-u-0.1-dt27.5-s1` | C4 | off | K1 E + rho\|g\|z | 3.6933478767846797e-10 (1) | own | reported |

## 5. Inputs, commands and output

| Input | Commit | SHA-256 |
|---|---|---|
| Branch head, XinyueWang05/snapy `canoe246-c1-c4-scoring` | `bf2cfc9001e8b41ab4cada6da1bf7d30364a81ea` | |
| `score_k1k2_v2.py` | `9c037bff2dc03cd9b18ebc3925717ce42e560d2f` | `524e6dac6234ff1671569d2e580c3ecb18c00d52a41a880e12b0a679978e2337` |
| `rule-draft-454-v2.md`, jihenghu/snapy | `25cd9e3b964c1ebb8a9c85e58509c0bac6cbd71d` | `5a8be08fbe79e9d35279de74fcf036aaf38b709e52545b49f665f1d2ed73eb5e` |
| `sha256-c2.txt`, hash list of the C2 runs | branch head | `e7fa058e89370e4a84c265bea34eb9715890c96b38e1f4ccf24df633458b71ba` |
| `sha256-c3.txt`, hash list of the C3 runs | branch head | `ca6fad436d16da8476f6f6ba2ab2a3e2a899d01e4f162902771fb05c256a6969` |
| `sha256-c4.txt`, hash list of the C4 runs | branch head | `40d8e1e907bed8afa57d676877c3e9d35062581f7fec37b28fa01f7d22f9f861` |

The rule file is a saved copy; its git blob `1d8b65eaa624748150a84651f20eb572ec060244` is the one GitHub shows for that commit.

**Records:** 28 C2, 84 C3 and 14 C4 runs. Every file the script reads was compared with its recorded SHA-256 before scoring and again when it was loaded; none is without a hash.

Commands, run in `notes/454_phase1_k1k2/` as in the README, with Python's `-I`:

```
python -I score_k1k2_v2.py --check-only --c2 C2RUNS sha256-c2.txt --c3 C3RUNS sha256-c3.txt --c4 C4RUNS sha256-c4.txt
python -I score_k1k2_v2.py --scored     --c2 C2RUNS sha256-c2.txt --c3 C3RUNS sha256-c3.txt --c4 C4RUNS sha256-c4.txt
python -I score_k1k2_v2.py --scored     --c2 C2RUNS sha256-c2.txt
python -I score_k1k2_v2.py --scored     --c3 C3RUNS sha256-c3.txt
python -I score_k1k2_v2.py --scored     --c4 C4RUNS sha256-c4.txt
```

The last three repeat the second command one deck at a time, so that each deck has its own final line. Their rows equal those of the joint run exactly.

| Output | Exit code | Final line | SHA-256 of the raw output |
|---|---|---|---|
| check-only | 0 | stopped before any conserved quantity was formed | `d1e6b65d3ffdcd24585f1189f85a2c6c970d9c20d0eae60909720843d8ce5c34` |
| C2, C3 and C4 together | 0 | `scored rows 158: {'pass': 158}; not a pass: 0; missing: 0` | `3a03265f7caa97529ee4d9b08ff10b826d9847e90f74547de8a9d9fb1249ef86` |
| C2 | 0 | `scored rows 2: {'pass': 2}; not a pass: 0; missing: 0` | `4181a915978c50c3aaa9d935fbca5daa6946a350ed719bf1b9a32a9cb3793413` |
| C3 | 0 | `scored rows 144: {'pass': 144}; not a pass: 0; missing: 0` | `cd130ddb9ec99e91866cf5d131baaf76b59e79a834ecebccf6740af961f1a00d` |
| C4 | 0 | `scored rows 12: {'pass': 12}; not a pass: 0; missing: 0` | `29137b3420d22722396dcd6a3e9e7a90ab713959e20b1daac57db8e59c6e2c91` |

Nothing was written to the error stream in any of them.

## 6. Failed or not checked

- **Nothing failed.**
- **The list file `398cd767df031a7a5a69902a43dbc491d4469512d8bf26330faba9ad68a9540f` is not in the shared workspace on this machine,** so the rows were not compared with that file itself. Instead the 80 rows were written down again before scoring, from the run names and R 43, R 45 and DR 26. The counts equal the agreed ones (mass / E + P / K2: C2 0/0/2, C3 24/24/24, C4 2/2/2). SHA-256 of that rebuilt list: `f1829c63e7a096edf1962315ea0f6de60073dcb281e93353c89e447a8ef37a57`.
- **The gas constants are inferred** from each deck's species list; the run files hold none. No pyharp version was saved in any record.
- C5 was not scored, and the closed C1 to C4 results were not touched.
- The script still differs from DR 280 for the corner in section 2. No row here is affected; aligning it is the agreed follow-up.
