# Hostile audit of the study's own test

Independent reader, 25 December 2026. Reading only: stored cells and stored reference points; no optimizer was run. All figures below are
**numerical, on development data**. "Median" = median over reporting seeds 10 to 19, a seed that fails counted as infinite, reached if at least 6 of 10
seeds reach. Passes have a floor: the first checkpoint is at 1.5 passes and the grid step is half a pass below 8 passes, one pass above.

## 0. Overview

1. **What stands.** At a gap of 1e-3 the candidate reads fewer rows than tuned Adam on 20 of 20 datasets at lam = 1/n (13 development, 7 of stage C) and on
   11 of 12 at 1e-2/n. Where Adam reaches 1e-3 the geometric mean gain is 9.1 at 1/n (14 datasets, range 2.0 to 24.8) and 4.9 at 1e-2/n (9 datasets,
   range 0.76 to 25.9), matrix passes included. **Its untuned default rule** reaches 1e-6 on all 20 and all 12, and at 1/n does so in
   fewer passes than tuned Adam needs for 1e-3 on all 20. This is the strongest honest claim.
2. **What does not stand.** In seconds it is the fastest method on 0 of 13 at 1e-3, 1 of 13 at 1e-6, 1 of 13 at 1e-9 (1/n), and 1, 2, 2 of 12 (1e-2/n).
   The 1/n win is sensorless, where no published method reaches the target. It loses to the fastest published method by a geometric mean of 10.8, 7.3 and
   6.9 (1/n), up to 61 times.
3. **The seconds are not measurements.** Same code, same work, first checkpoint of the two ridge values: up to 3.7 times apart (Section 1.3). They are good for orders of magnitude only.
4. **"Passes" hides two things**: a matrix pass is counted as one gradient pass although it costs d/(2K) of them in arithmetic, and its counting in full
   against the incremental Newton method (`bp_nim*`) is what makes the count 13 of 13. In rows read alone the count at 1e-6 is 9 of 13.
5. **A gap of 1e-6 has no shown use.** The sampling error of the training loss itself is above 1e-3 of the scale on 15 of 16 datasets examined.
6. **The planned fresh list is not a recognized benchmark** and its pass mark (5 of 8) is reached by a fair coin 36 % of the time.

## 1. The recomputation

### 1.1 Method

Own reader, not the study's: first checkpoint within 100 passes whose gap is at or below the target, for each seed. Checked against the medians stored in
the cells: 256 of 256 agree (ct_adam10, Adam, SAGA, `bp_nim_sgd`; largest difference 5e-5 pass). The candidate and the added published methods come from the
evaluator's tree, the first roster from the repository. "Development" = 12 LIBSVM datasets and mnist at 1/n (news20 is left out: only 3 published cells
and no candidate cell), 12 datasets at 1e-2/n (mnist has a single ridge). `x (y)`: rows read / n (the same plus matrix passes).
"Best Adam variant" is taken over: `adamsaga`, `table_adam` (the protocol, Section 6 item 7, calls it the study's own table-fed Adam, although the cell says
"published"), `zm_` adabelief, adan (2 forms), ademamix, adopt (2), amsgrad, lion, nadam, `zp_` adahessian, shampoo, soap, sophia, `sf_` dog, prodigy,
sfadam, `zv_` mars, vradam (2). The nine `zm_` files, like Adam, were run to 1e-3 only. DoG, Shampoo, Lion and MARS are relatives of Adam, not Adam.

### 1.2 Count of wins

| setting | gap | fastest in seconds, against all published | ahead of Adam in seconds, where Adam reaches | best with rows + matrix passes | best with rows only (ties) | geometric mean of seconds / best seconds |
|---|---|---|---|---|---|---|
| 1/n, 13 datasets | 1e-3 | 0 | 3 of 11 | 11 | 7 (+4) | 10.8 |
| 1/n | 1e-6 | 1 (sensorless) | Adam not run | 13 | 9 (+1) | 7.3 |
| 1/n | 1e-9 | 1 (sensorless) | Adam not run | 13 | 7 (+2) | 6.9 |
| 1e-2/n, 12 datasets | 1e-3 | 1 (sensorless) | 4 of 9 (two are ties: 0.99) | 10 | 7 (+3) | 9.5 |
| 1e-2/n | 1e-6 | 2 (w8a, sensorless) | Adam not run | 11 | 7 | 4.9 |
| 1e-2/n | 1e-9 | 2 (sensorless, realsim) | Adam not run | 11 | 6 | 3.7 |

On sensorless (both ridges, 1e-6) no published method reaches. The geometric mean leaves out datasets where one side does not reach. In seconds against
Adam at 1e-3, geometric mean of (candidate / Adam): 1.7 at 1/n (14 datasets, stage C included; 0.11 realsim to 14.5 mushrooms), 1.9 at 1e-2/n (9; 0.18 to 13.3).

*Comparisons that are not complete.* At 1e-2/n realsim has 17 of the 59 published methods (no SAGA cell) and rcv1 41. On the sparse sets the
incremental Newton and subsampled Newton families do not exist at all (45 of 59 at 1/n). On mnist the incremental Newton cells are absent except `bp_nim_pub`,
which is the family that beats the candidate in rows elsewhere. On stage C no published Adam variant other than `adamsaga` and `table_adam` was run, covtype has
13 published cells, and at 1e-2/n Adam itself was not run.

### 1.3 What the stored seconds are worth: an order of magnitude

- Every cell says "loop seconds measured inside a pool of 8 / 16 / 28 workers (indicative; see _timing.json)". The candidate was in pools of 8, the first
  roster in pools of 16 or 28, on other machines with other processors. **ct_adam10 has no entry in any `_timing.json`**: it was never timed alone.
- Five datasets have timings of the first roster alone (three repetitions, 1/n). Ratio pool / alone over methods: median 1.26 codrna, 1.38 ijcnn1, 1.08
  mushrooms, 1.57 phishing, 0.63 shuttle; range 0.33 to 28.
- L-BFGS is the worst treated: phishing at 1e-6, 0.597 s in the pool, 0.051 s alone (candidate, pool: 0.228 s). The sign of the comparison flips. Mushrooms: 0.329 against
  0.046. So "faster than L-BFGS" counts from the pool are void.
- It also flips the other way: Adam on shuttle at 1e-3 takes 0.38 s in the pool, 0.78 s alone on another processor (candidate, pool: 0.506 s).
- Candidate against itself, to the first checkpoint (1.5 passes, nearly the same work at the two ridges): mushrooms 0.349 and 0.102 s, codrna 0.704 and
  0.301, seismic 0.415 and 1.52, sensorless 6.07 and 17.4.
- All of it is numpy: a Python loop with small matrix calls. A row-by-row dual method written in an interpreted loop looks slow for that reason only.
- Consequence: read a factor below about 4 as "unknown". Losses that survive this at 1/n and 1e-6: mushrooms 14, phishing 6.8, codrna 20, ijcnn1 5.4, connect4 25, rcv1 29,
  mnist 24.
- The study's own earlier method `ms_adam_one_v2` is faster than ct_adam10 in the same kind of pool at 1e-6 on 10 of 13 at 1/n (mnist 7.6 s against 92 s). The
  chosen candidate traded seconds for passes, because the score is in passes.

### 1.4 Full tables (`no` = not reached by six seeds; passes / seconds)

**lam = 1/n, relative gap 1e-03**

| dataset | ct_adam10: row passes (+ matrix) / s | tuned Adam | best Adam variant, passes; s | SAGA | L-BFGS | best published, passes (+ matrix) | best published, s | ct s / best s |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 1.51 (1.79) / 0.349 | 6.26 / 0.024 | 2.51 zm_nadam; 0.0118 zm_nadam | 32 / 0.0935 | 11 / 0.309 | 1.5 bp_dcd_lr | 0.0118 zm_nadam | 29.7 |
| phishing | 1.5 (1.89) / 0.13 | 17.5 / 0.0621 | 8 zv_vradam; 0.0246 zv_vradam | 7.01 / 0.0208 | 15 / 0.567 | 3 bp_nim_b1 | 0.019 newton_cg_sub | 6.84 |
| codrna | 1.5 (1.88) / 0.704 | 3.75 / 0.0847 | 2.25 zm_adan2; 0.0561 zm_adan2 | 4.5 / 0.0588 | 24 / 0.416 | 1.5 sketchysaga_nys | 0.0245 newton_cg_sub | 28.7 |
| shuttle | 1.5 (1.88) / 0.506 | 26.5 / 0.38 | 13 zp_soap; 0.247 zp_soap | 85.5 / 1.22 | 59 / 0.841 | 7.5 bp_dcd_me | 0.242 nus_saga | 2.09 |
| ijcnn1 | 1.5 (1.87) / 0.196 | 6 / 0.106 | 2.75 sf_sfadam; 0.0549 adamsaga | 3.5 / 0.0456 | 13 / 0.36 | 2.5 sketchysaga_nys | 0.0322 sketchysaga_ssn | 6.09 |
| protein | 2.5 (5.07) / 8.39 | no | 7.75 zv_vradam_sr; 0.162 zv_vradam_sr | 9 / 0.209 | 16 / 0.639 | 6.02 bp_nim_step | 0.138 lsvrg_sr | 60.7 |
| w8a | 3 (3.66) / 4.69 | 21 / 1.73 | 15.5 zv_vradam_sr; 0.888 zm_nadam | 97 / 8.5 | 27 / 2.14 | 7 bp_nim_sgd | 0.888 zm_nadam | 5.28 |
| seismic | 1.5 (1.87) / 0.473 | 45.5 / 1.61 | 11 zv_vradam; 0.318 zv_vradam_sr | 7.5 / 0.217 | 26 / 0.843 | 4.5 sketchysaga_nys | 0.143 sketchysaga_nys | 3.3 |
| connect4 | 2 (2.5) / 2.83 | 10 / 0.53 | 3.5 zv_vradam_sr; 0.141 zv_vradam_sr | 3.5 / 0.182 | 18 / 0.881 | 3.5 zv_vradam_sr | 0.141 zv_vradam_sr | 20.1 |
| sensorless | 4.5 (5.7) / 18.3 | no | 39 sf_prodigy; 2.62 adamsaga | no | no | 22 nus_saga | 1.14 nus_saga | 16.1 |
| rcv1 | 2 (2) / 2.1 | 47 / 9.71 | 5.5 zv_vradam_sr; 2.21 zv_vradam_sr | 7 / 0.951 | 12 / 0.491 | 2.5 bp_dcd_lr | 0.0818 newton_cg_sub | 25.7 |
| realsim | 2 (2) / 0.813 | 22 / 7.3 | 5.5 zv_vradam_sr; 1.42 zv_vradam_sr | 7 / 1.5 | 14 / 0.975 | 2.5 bp_dcd_lr | 0.33 newton_cg_sub | 2.47 |
| mnist | 2 (3.77) / 26.9 | 42.5 / 7.26 | 9 table_adam; 1.53 table_adam | 11 / 2.89 | 80 / 11.9 | 6.75 sketchysaga_nys | 1.53 table_adam | 17.6 |

**lam = 1/n, relative gap 1e-06**

| dataset | ct_adam10: row passes (+ matrix) / s | tuned Adam | best Adam variant, passes; s | SAGA | L-BFGS | best published, passes (+ matrix) | best published, s | ct s / best s |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 3 (3.75) / 0.617 | not run (stopped at 1e-3) | 23 zv_vradam_sr; 0.0762 zv_vradam_sr | 59.5 / 0.17 | 27 / 0.329 | 5.5 bp_dcd_lr | 0.0442 newton_cg_sub | 14 |
| phishing | 3.01 (3.77) / 0.228 | not run (stopped at 1e-3) | 56 table_adam; 0.256 table_adam | 46 / 0.152 | 37 / 0.597 | 7 bp_nim_b1 | 0.0336 newton_cg_sub | 6.77 |
| codrna | 1.5 (1.88) / 0.706 | not run (stopped at 1e-3) | 12 adamsaga; 0.217 adamsaga | 14.5 / 0.226 | 37 / 0.479 | 4 bp_nim | 0.0352 newton_cg_sub | 20.1 |
| shuttle | 3.5 (4.37) / 1.26 | not run (stopped at 1e-3) | none; none | no | no | 74.6 bp_ssn_bns | 0.591 bp_ssn_bns | 2.14 |
| ijcnn1 | 2 (2.5) / 0.271 | not run (stopped at 1e-3) | 10 table_adam; 0.149 adamsaga | 10 / 0.138 | 17 / 0.381 | 4 bp_nim | 0.0499 newton_cg_sub | 5.44 |
| protein | 4.5 (8.74) / 10.1 | not run (stopped at 1e-3) | none; none | no | no | 16 bp_nim_sgd | 3.03 cov_saga | 3.33 |
| w8a | 5.5 (6.24) / 7.95 | not run (stopped at 1e-3) | 98.5 table_adam; 12.8 table_adam | no | no | 12 bp_nim_sgd | 2.85 bp_ssn_unit | 2.79 |
| seismic | 3.5 (4.37) / 0.983 | not run (stopped at 1e-3) | 62 adamsaga; 2 zv_vradam_sr | 23 / 0.787 | 78 / 1.71 | 10.2 sketchysaga_ssn | 0.311 bp_ssn_unit_c20 | 3.16 |
| connect4 | 3.5 (4.38) / 5.4 | not run (stopped at 1e-3) | 18.5 table_adam; 1.14 table_adam | 10.5 / 0.563 | 32 / 1.31 | 6.08 bp_ssn_unit_c20 | 0.219 bp_ssn_unit_c20 | 24.6 |
| sensorless | 6.5 (8.18) / 27.4 | not run (stopped at 1e-3) | none; none | no | no | none | none | - |
| rcv1 | 4.5 (4.5) / 4.66 | not run (stopped at 1e-3) | 13 zv_vradam_sr; 5.16 zv_vradam | 14 / 2.04 | 19 / 0.626 | 5.5 bp_dcd_lr | 0.163 newton_cg_sub | 28.7 |
| realsim | 3.5 (3.5) / 1.4 | not run (stopped at 1e-3) | 12 zv_vradam_sr; 3.53 zv_vradam_sr | 14 / 3.32 | 23 / 1.51 | 5.5 bp_dcd_lr | 0.688 newton_cg_sub | 2.03 |
| mnist | 3.5 (6.75) / 92.5 | not run (stopped at 1e-3) | 22 table_adam; 3.9 table_adam | 54 / 13.2 | no | 19.2 sketchysaga_ssn | 3.9 table_adam | 23.7 |

**lam = 1/n, relative gap 1e-09**

| dataset | ct_adam10: row passes (+ matrix) / s | tuned Adam | best Adam variant, passes; s | SAGA | L-BFGS | best published, passes (+ matrix) | best published, s | ct s / best s |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 4.01 (5.1) / 0.854 | not run (stopped at 1e-3) | 52 zv_vradam_sr; 0.165 zv_vradam_sr | 79 / 0.229 | 42 / 0.347 | 12 bp_nim_sgd | 0.0813 newton_cg_sub | 10.5 |
| phishing | 4.01 (4.9) / 0.291 | not run (stopped at 1e-3) | none; none | no | 45 / 0.609 | 8 bp_nim_b1 | 0.0494 newton_cg_sub | 5.91 |
| codrna | 2.5 (3.12) / 1.24 | not run (stopped at 1e-3) | 17 zv_vradam_sr; 0.274 zv_vradam_sr | 28 / 0.447 | 40 / 0.493 | 5 bp_nim_b1 | 0.046 newton_cg_sub | 26.9 |
| shuttle | 4.5 (5.61) / 1.62 | not run (stopped at 1e-3) | none; none | no | no | 78.9 bp_ssn_bns | 0.62 bp_ssn_bns | 2.61 |
| ijcnn1 | 3 (3.74) / 0.438 | not run (stopped at 1e-3) | 18 zv_vradam_sr; 0.269 zv_vradam | 16 / 0.207 | 20 / 0.396 | 4.5 bp_nim_b1 | 0.0605 newton_cg_sub | 7.25 |
| protein | 6 (10.4) / 11.3 | not run (stopped at 1e-3) | none; none | no | no | 21 bp_nim_step | 10.1 bp_ssn_uniform | 1.12 |
| w8a | 7.75 (8.5) / 10.1 | not run (stopped at 1e-3) | none; none | no | no | 18 bp_nim_sgd | 3.02 bp_ssn_unit | 3.34 |
| seismic | 5 (6.24) / 1.41 | not run (stopped at 1e-3) | none; none | 44 / 1.48 | no | 14 bp_nim_sgd | 0.44 bp_ssn_unit_c20 | 3.2 |
| connect4 | 5 (6.25) / 7.81 | not run (stopped at 1e-3) | none; none | 18.5 / 0.993 | 46 / 1.75 | 7.91 bp_ssn_unit_c20 | 0.29 bp_ssn_unit_c20 | 26.9 |
| sensorless | 9 (11.3) / 37.3 | not run (stopped at 1e-3) | none; none | no | no | none | none | - |
| rcv1 | 6.5 (6.5) / 6.67 | not run (stopped at 1e-3) | 22 zv_vradam_sr; 9.12 zv_vradam_sr | 21 / 3.06 | 24 / 0.753 | 8 bp_mbsdca | 0.244 newton_cg_sub | 27.4 |
| realsim | 5.5 (5.5) / 2.14 | not run (stopped at 1e-3) | 22 zv_vradam_sr; 6.53 zv_vradam_sr | 21 / 5.13 | 31 / 1.93 | 9 bp_mbsdca | 1.06 newton_cg_sub | 2.02 |
| mnist | 5.25 (8.87) / 150 | not run (stopped at 1e-3) | 38 table_adam; 6.74 table_adam | no | no | 30.9 sketchysaga_ssn | 6.74 table_adam | 22.2 |

**lam = 1e-2/n, relative gap 1e-03**

| dataset | ct_adam10: row passes (+ matrix) / s | tuned Adam | best Adam variant, passes; s | SAGA | L-BFGS | best published, passes (+ matrix) | best published, s | ct s / best s |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 1.5 (2) / 0.102 | 1.51 / 0.0103 | 1.51 zm_adabelief; 0.0305 zm_nadam | 6.76 / 0.0256 | 12 / 0.654 | 1.5 bp_dcd_lr | 0.0066 sgd | 15.5 |
| phishing | 1.51 (1.89) / 0.0768 | 18.5 / 0.0971 | 6.51 table_adam; 0.0358 table_adam | 7.01 / 0.0342 | 15 / 0.612 | 5.02 bp_nim | 0.0228 newton_cg_sub | 3.37 |
| codrna | 1.5 (1.88) / 0.301 | 5.25 / 0.116 | 2.5 zm_adan2; 0.0898 adamsaga | 6 / 0.102 | 24 / 0.45 | 1.5 sketchysaga_nys | 0.0375 sketchysaga_ssn | 8.04 |
| shuttle | 2.5 (3.15) / 1.37 | no | 90 zp_soap; 2.91 zp_soap | no | no | 74.2 bp_ssn_bns_c20 | 1.33 bp_ssn_bns_c20 | 1.03 |
| ijcnn1 | 1.5 (1.87) / 0.259 | 6 / 0.095 | 2.75 sf_sfadam; 0.0726 adamsaga | 3.75 / 0.0639 | 13 / 0.642 | 2.5 sketchysaga_nys | 0.0354 sketchysaga_nys | 7.31 |
| protein | 2.5 (5.04) / 9.38 | no | 17 zv_vradam; 0.452 zv_vradam | 11 / 0.171 | 23 / 0.769 | 6.02 bp_nim_step | 0.171 saga | 54.7 |
| w8a | 3 (3.72) / 4.07 | 21.5 / 1.33 | 22 zm_nadam; 1.27 zm_ademamix | no | 29 / 1.98 | 7 bp_nim_sgd | 0.755 nus_saga | 5.4 |
| seismic | 1.5 (1.87) / 1.52 | 48.5 / 1.54 | 8 zv_vradam_sr; 0.335 zv_vradam_sr | 7.5 / 0.277 | 27 / 0.717 | 5.5 sketchysaga_nys | 0.167 sketchysaga_nys | 9.08 |
| connect4 | 2 (2.5) / 5.66 | 10 / 0.425 | 3.5 zv_vradam_sr; 0.143 zv_vradam_sr | 3.5 / 0.259 | 18 / 0.858 | 3.5 zv_vradam_sr | 0.143 zv_vradam_sr | 39.4 |
| sensorless | 6.5 (8.19) / 56.3 | no | none; none | no | no | none | none | - |
| rcv1 | 8 (8) / 21 | 38.5 / 21.1 | 29 zm_ademamix; 10.5 zm_lion | 42 / 26.2 | 21 / 1.23 | 9 bp_dcd_lr | 0.582 newton_cg_sub | 36 |
| realsim | 4 (4) / 7.17 | 37 / 40.5 | 37 zm_nadam; 16.5 zm_nadam | not run | 30 / 1.57 | 30 lbfgs | 1.57 lbfgs | 4.56 |

**lam = 1e-2/n, relative gap 1e-06**

| dataset | ct_adam10: row passes (+ matrix) / s | tuned Adam | best Adam variant, passes; s | SAGA | L-BFGS | best published, passes (+ matrix) | best published, s | ct s / best s |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 3.26 (4.25) / 0.173 | not run (stopped at 1e-3) | 7.76 zp_soap; 0.107 table_adam | no | 20 / 0.668 | 4 bp_dcd_lr | 0.0666 newton_cg_sub | 2.6 |
| phishing | 3.76 (4.7) / 0.182 | not run (stopped at 1e-3) | 20 table_adam; 0.116 table_adam | no | 41 / 0.663 | 9.51 bp_nim_sgd | 0.0514 newton_cg_sub | 3.54 |
| codrna | 1.75 (2.19) / 0.324 | not run (stopped at 1e-3) | 11 adamsaga; 0.219 adamsaga | 14.5 / 0.249 | 38 / 0.518 | 3 bp_nim_b1 | 0.0535 newton_cg_sub | 6.06 |
| shuttle | 4.5 (5.63) / 2.39 | not run (stopped at 1e-3) | none; none | no | no | 135 bp_ssn_bns | 1.77 bp_ssn_bns | 1.35 |
| ijcnn1 | 2 (2.5) / 0.356 | not run (stopped at 1e-3) | 10 table_adam; 0.172 zv_vradam_sr | 10 / 0.201 | 17 / 0.666 | 3 bp_nim_b1 | 0.0757 newton_cg_sub | 4.71 |
| protein | 6 (10.6) / 13.2 | not run (stopped at 1e-3) | none; none | no | no | 20 bp_nim_sgd | 5.46 bp_ssn_bns | 2.42 |
| w8a | 6 (7.01) / 6.7 | not run (stopped at 1e-3) | none; none | no | no | 16 bp_nim_sgd | 8.58 bp_ssn_bns | 0.781 |
| seismic | 3.5 (4.37) / 3.34 | not run (stopped at 1e-3) | 18 zv_vradam_sr; 0.747 zv_vradam_sr | 27 / 1.1 | 85 / 1.59 | 11.2 sketchysaga_ssn | 0.401 sketchysaga_nys | 8.32 |
| connect4 | 3.5 (4.38) / 9.92 | not run (stopped at 1e-3) | 7.5 zv_vradam_sr; 0.342 zv_vradam_sr | 10.5 / 0.83 | 32 / 1.26 | 6.08 bp_ssn_unit_c20 | 0.342 zv_vradam_sr | 29 |
| sensorless | 11 (13.8) / 91.3 | not run (stopped at 1e-3) | none; none | no | no | none | none | - |
| rcv1 | 45 (45) / 120 | not run (stopped at 1e-3) | none; none | no | 48 / 3.37 | 48 lbfgs | 3.37 lbfgs | 35.5 |
| realsim | 16 (16) / 26.9 | not run (stopped at 1e-3) | none; none | not run | 88 / 4.3 | 88 lbfgs | 4.3 lbfgs | 6.25 |

**lam = 1e-2/n, relative gap 1e-09**

| dataset | ct_adam10: row passes (+ matrix) / s | tuned Adam | best Adam variant, passes; s | SAGA | L-BFGS | best published, passes (+ matrix) | best published, s | ct s / best s |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 5.25 (6.92) / 0.291 | not run (stopped at 1e-3) | 70 table_adam; 0.265 table_adam | no | 46 / 0.715 | 18 bp_nim_pub | 0.144 newton_cg_sub | 2.01 |
| phishing | 5.01 (6.14) / 0.228 | not run (stopped at 1e-3) | none; none | no | 52 / 0.685 | 12.5 bp_nim_sgd | 0.0761 newton_cg_sub | 3 |
| codrna | 2.5 (3.12) / 0.529 | not run (stopped at 1e-3) | 20 table_adam; 0.59 table_adam | 25.5 / 0.402 | 41 / 0.531 | 4 bp_nim_b1 | 0.0645 newton_cg_sub | 8.2 |
| shuttle | 7 (8.73) / 3.72 | not run (stopped at 1e-3) | none; none | no | no | 145 bp_ssn_bns | 1.83 bp_ssn_bns | 2.03 |
| ijcnn1 | 3 (3.74) / 0.517 | not run (stopped at 1e-3) | 18 zv_vradam_sr; 0.283 zv_vradam | 16 / 0.308 | 20 / 0.679 | 4 bp_nim_b1 | 0.0943 newton_cg_sub | 5.48 |
| protein | 9 (13.6) / 15.7 | not run (stopped at 1e-3) | none; none | no | no | 30 bp_nim_sgd | 10.2 bp_ssn_bns | 1.53 |
| w8a | 9 (10) / 9.94 | not run (stopped at 1e-3) | none; none | no | no | 24 bp_nim_sgd | 9.94 bp_ssn_bns | 1 |
| seismic | 5 (6.25) / 4.41 | not run (stopped at 1e-3) | none; none | 52 / 2.07 | no | 14 bp_nim_sgd | 0.655 sketchysaga_nys | 6.73 |
| connect4 | 5 (6.25) / 14.1 | not run (stopped at 1e-3) | none; none | 18.5 / 1.59 | 47 / 1.59 | 7.91 bp_ssn_unit_c20 | 0.587 bp_ssn_unit_c20 | 24 |
| sensorless | 18.5 (21.7) / 125 | not run (stopped at 1e-3) | none; none | no | no | none | none | - |
| rcv1 | no | not run (stopped at 1e-3) | none; none | no | 78 / 5.6 | 78 lbfgs | 5.6 lbfgs | - |
| realsim | 55 (55) / 88.5 | not run (stopped at 1e-3) | none; none | not run | no | none | none | - |
## 2. In which cases is it better than Adam?

**Setting where everything below holds:** a convex model linear in its parameters, a finite set of rows that is revisited, a ridge, and memory for a table
(the cells record 48 million floats on mnist and 5.8 million on sensorless, that is more than the dataset itself: 47.0 and 2.8 million).

| measurable quantity | in rows read | in seconds (indicative) |
|---|---|---|
| precision asked | 1e-1: not better (Adam below or equal on 18 of 20, but 1.5 passes is the floor of the grid). 1e-2: better on 17 of 20 at 1/n (not mushrooms, codrna, ijcnn1), 8 of 12 at 1e-2/n (not mushrooms, phishing, codrna, ijcnn1). 1e-3: 20 of 20 and 11 of 12 | 1e-1: 0 of 20. 1e-2: 2 of 20 (realsim, covtype). 1e-3: 10 of 20, 6 of them only because Adam misses 1e-3 in 100 passes |
| difficulty for Adam (its own passes to 1e-3) | gain is 2 to 4 where Adam needs less than 11 passes (codrna, ijcnn1, mushrooms, connect4), 6 to 25 where it needs 17 to 73 | needed gain is the ratio of the cost of a pass, next line |
| D = (K-1) d, dense | no clear link | one pass of the candidate costs 4 to 23 passes of Adam for D up to 324 (except mushrooms 41), 50 to 118 for letter, usps, sensorless, protein, mnist (D = 400 to 7056) |
| sparse, d much larger than the non-zeros of a row | gain 11 (realsim), 23 (rcv1) at 1/n; 9 and 5 at 1e-2/n | the clearest case: a pass costs 1.1 to 2.6 of Adam at 1/n; seconds to 1e-3 are 0.11 and 0.22 of Adam's; at 1e-2/n 0.18 and 0.99 |
| condition number of the loss at the optimum (11 datasets, D <= 400) | weak: rank correlation with the gain 0.44, p = 0.17 | not examined |

Where it is **worse than Adam even in passes** at 1e-3: mushrooms at 1e-2/n only (2.0 with matrix passes against 1.51; in rows alone 1.5 against 1.51, a tie at the
floor of the grid). At 1e-2 the four datasets named above. These have small D and need few Adam passes.

**Break-even cost of reading a row** (derived from the stored medians, so as uncertain as the seconds): the extra time per row read, over what numpy spends in memory, above which the candidate reaches 1e-3 before
Adam. At 1/n: already ahead on seismic, rcv1, realsim, a9a; 0.1 to 0.4 microseconds for shuttle, pendigits, phishing, ijcnn1; 3 to 5 for w8a, letter, connect4, codrna; 8 for mnist and
mushrooms. At 1e-2/n the largest is 10 (connect4), and mushrooms never. So **if obtaining a row costs more than about 10 microseconds** (rows on a slow disk or
a network, rows produced by a simulation or by a frozen network), the gain in passes becomes a gain in time. No such experiment exists in the study; it can be made.
Against the best published method the same argument fails on protein, seismic and connect4, where the incremental Newton method reads fewer rows.

**A second specific case: no tuning.** With kappa = 1 the candidate reaches 1e-3 in fewer passes than *tuned* Adam on 20 of 20 (1/n) and 11 of 12
(1e-2/n). Adam's default step with the protocol's decay reaches 1e-3 within 100 passes on 1 of 20 and 1 of 12 (connect4). That
default is partly a straw man: 1e-3 decayed like 1/(1 + passes) is not how Adam is used.

## 3. Choices that could favour the candidate

| choice | how serious | evidence | change that removes the doubt |
|---|---|---|---|
| Passes as the unit | **high** | 13 of 13 in passes, 1 of 13 in seconds at 1e-6 | seconds as a co-primary measure, all methods alone on the same processor, plus time as a function of a stated cost per row |
| A matrix pass counts as one pass | **high** | protocol Section 4: "each costs about `d/K` times a gradient pass". With d/(2K) per matrix pass (dense sets), the candidate beats Adam at 1e-3 on 14 of 18 instead of 18 at 1/n (loses mushrooms, w8a, connect4, mnist), and the best published method at 1e-6 on 7 of 11 development sets | print three columns: rows read, matrix passes, arithmetic; claim only what holds in the stated unit |
| Counting that charge in full against `bp_nim*` | **high for the claim "best published"**, none for "better than Adam" | rows alone at 1e-6: 9 of 13, behind on protein (4.5 / 4), seismic (3.5 / 3), connect4 (3.5 / 2), level on codrna | never say "fewest passes over the data" without this line |
| Back-projections that are free | medium | the docstring: "A row read uses up to three of them in both dense shapes", "not charged". The products with the D x D matrix are not charged either | count arithmetic, or rely on seconds |
| Adam tuned for 1e-3, one schedule, stopped there | **high** | `adam.py`: step lr0/(1 + passes), `"targets": [1e-3]`. On protein and sensorless its best gap after 100 passes is 1.09e-3 in the median: a near miss counted as a failure. beta1, beta2 and the schedule were not tuned. (In Adam's favour: it is tuned at 1e-3 while the candidate is tuned at 1e-6) | two hyperparameters for Adam (step and decay), three schedules, run to 1e-6; code for this exists in the private copy `adam_fair`, no result was read |
| Adam variants stopped at 1e-3 | medium | nine `zm_` files | same treatment for the best two |
| Batch 128 for all | medium | Adam and SAGA usually have their own best batch; the study's own note `v3_speed.md` finds batch 1024 to 2048 much faster for its other family | batch as a tuned choice for each method when seconds are compared; 32, 128, 1024 in passes |
| No intercept, features scaled but not centred | medium | the leading eigenvector of the second moment of the features carries up to 95 % of the trace (codrna), 71 % (pendigits), 69 % (shuttle). Standardizing lowers its condition number on 12 of 14 dense sets (codrna 3200 to 36), raises it on ijcnn1. A diagonal step cannot correct a common direction, a D x D matrix can | standardized features with an unpenalized intercept as the main track, for dense data |
| Start at zero | low | same for all; standard for a convex problem | one random start as a check |
| Ridge 1/n and 1e-2/n | medium | chosen in advance, no selection by validation. Small ridges favour second-order methods, and the table stores exactly this curvature | add the ridge selected by validation, with its value printed |
| Training objective only | **high for usefulness** | Section 3.1 | test loss and test accuracy against passes and seconds |
| Development on the same datasets | **high** | 66 candidate names in the evaluator's tree, about ten versions of ct_adam alone, some fifty fixed constants; choices read on seeds 10 to 19, which are also the reporting seeds | only fresh data count; new seeds |
| Only linear convex models | **high** | the method is defined for nothing else, and Adam's reputation rests on networks | say it in the title of the claim; or test the last layer of a frozen network |
| "Better" = strictly below | low | a tie at the grid step can be a win | require 10 % and a paired test over seeds |

### 3.1 Is a gap of 1e-6 useful?

No test accuracy is stored anywhere, so the question "what accuracy at 1e-2, 1e-3" **cannot be answered from the cells**. What the stored optimum gives (numerical, one evaluation): the
standard error of the mean training loss at the optimum, divided by F(0) - F_ref, which is the unit of the gap.

| dataset | standard error / scale | d_eff/(2n) / scale | training error at the optimum |
|---|---|---|---|
| mushrooms | 0.00003 | 0.0048 | 0.0 % |
| phishing | 0.0073 | 0.0032 | 5.9 % |
| codrna | 0.0049 | 0.0001 | 6.6 % |
| ijcnn1 | 0.0045 | 0.0004 | 7.5 % |
| shuttle | 0.0015 | 0.0002 | 3.9 % |
| w8a | 0.0039 | 0.0038 | 1.4 % |
| seismic | 0.0062 | 0.0014 | 28.7 % |
| connect4 | 0.0059 | 0.0024 | 24.2 % |
| protein | 0.013 | - | 29.8 % |
| sensorless | 0.0024 | - | 8.3 % |
| mnist | 0.0016 | - | 6.7 % |
| rcv1 / realsim | 0.0024 / 0.0012 | - | 1.6 % / 1.4 % |
| a9a / pendigits / satimage | 0.0079 / 0.0031 / 0.0068 | 0.0043 / 0.0036 / 0.010 | 15.1 / 4.9 / 12.6 % |

The first column is above 1e-3 on 15 of 16. The second (d_eff = trace of H (H + lam)^-1, curvature on 6,000 rows; the classical order of the excess risk, **heuristic** here because the model is not assumed true) is above 1e-3 on 8 of
11. So a gap of 1e-3 is already at or below the statistical noise, and 1e-6 is about a thousand times below it. High precision is defensible for reproducibility,
inference on the coefficients or bilevel problems, but the report must say so. At 1e-2, the precision a practitioner may
stop at, the advantage in passes is smaller and the advantage in seconds is gone (2 of 20).

## 4. The datasets

**How the development sets were chosen.** `BENCH_PROTOCOL.md` Section 2 gives a list of 16 names "of the LIBSVM collection" with no rule and no reason. Four more were
added (Amendment 1.2) to replace seven already seen, again without a rule. `get_data.py` gives one-line descriptions only. No reference to a paper or suite that uses this list was found in these files.
All are small (n up to 581,012), 17 of the 20 have fewer than 400 features, and none has more than 26 classes.

**The fresh list (Amendment 8).** It has one real merit: a mechanical rule, written before the final method. But the rule is about sizes in one collection, so it represents "what is left in LIBSVM between 2,000 and
400,000 rows". Sizes read today on https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/ (binary.html, multiclass.html; no data file was opened):

| dataset | n | d | K | updates per pass at b = 128 | remark |
|---|---|---|---|---|---|
| skin_nonskin | 245,057 | 3 | 2 | 1,914 | 3 parameters: exact Newton is trivial |
| svmguide1 | 3,089 | 4 | 2 | 24 | 4 parameters |
| madelon | 2,000 | 500 | 2 | 16 | artificial data of a feature selection challenge |
| poker | 25,010 | 10 | 10 | 195 | card ranks and suits used as numbers |
| dna | 2,000 | 180 | 3 | 16 | |
| segment | 2,310 | 19 | 7 | 18 | |
| webspam (unigram) | 350,000 | 254 (from `get_data.py`) | 2 | 2,734 | |
| smallnorb 32 x 32 | 24,300 | 2,048 | 5 | 190 | the only one with D above 1,024 |

- Four of eight have fewer than 25 updates per pass and at most 3,089 rows: seconds there are milliseconds, and full Newton is the natural method.
- No sparse text set, although sparse data are where the candidate beats Adam in seconds. No large n with large d. Nothing that is not linear.
- "Most = at least 5 of 8" is reached with probability 93/256 = 0.36 by a method that wins each dataset with probability one half. And the opponent is the best published method in *passes*, not Adam, and not in seconds.
- `poker` with a linear model may leave almost nothing to fit; that is a guess, not checked.

## 5. Recommendation

1. State the claim that can survive: *for ridge multinomial logistic regression, without tuning, fewer row reads than tuned Adam to 1e-3 and beyond; in time when reading a row is expensive or the data are sparse.* Not "more efficient than Adam".
2. Two primary measures fixed before the freeze: rows read, and seconds measured alone on one processor. Test accuracy and test loss printed at 1e-2, 1e-3, 1e-6.
3. Opponents named in advance: Adam with tuned step and decay run to 1e-6, L-BFGS, SAGA, subsampled Newton-CG, incremental Newton.
4. Replace the fresh list by problems taken from a published optimization suite, all of those the method can run, chosen by a written rule. Report the ones it cannot run as "not applicable", with their number.
5. Include sparse sets and one expensive-row problem (for example features of a frozen network), since these are the cases where a gain in time is plausible.
6. Require at least 10 % and a pass mark with a stated error probability (for example 10 of 12: 0.019 under a fair coin).

## 6. Not checked

- No run was made: no timing alone of the candidate, no test accuracy, no tuned Adam beyond 1e-3. The charges of the methods were not recounted.
- The published methods were not checked against their sources. The stored default track of the published variants was not read, except Adam's.
- The numbers of Section 1 rest on pools of several workers for every second quoted. Section 2's break-even costs inherit this.
- Which suites are recognized is the subject of the other notes in this folder.
- Two small evaluations were made at the stored optimum (Section 3.1; condition numbers), under four seconds each.
- Reading all cells took 26 seconds of one core, over the ten seconds allowed to a reading task; every later script ran below that.
