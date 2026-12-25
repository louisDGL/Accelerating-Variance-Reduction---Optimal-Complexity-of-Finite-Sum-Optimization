# Where ct_adam10 fails: a stress test on synthetic and modified data

Every figure is a development result (status: numerical), on data generated here or cut out of datasets that the study had already opened. The method was not modified.

## Overview

- **The method has two behaviours, and the switch is its own constant D_MAX: D = (K-1) d = 1024.**
- **Matrix shape (D <= 1024): robust.** 514 runs of 516 reach a relative gap of 1e-6 within 60 passes (43 problems x 2 values of lam x 6 seeds, b = 128). This covers 300 to 500 rows,
  one-hot blocks with rare categories, heavy tails, 0.3 % of positives, separable data, exact copies of rows or columns, 46 classes. The two misses diverge in the second pass (features of mean 10,000 and deviation 1).
- **Wide shape (D > 1024): it breaks.** All 6 seeds reach 1e-6 in 13 cells of 26 (cell = problem x lam), no seed does in 10. In two cells the gap climbs above its starting value. L-BFGS reaches 1e-6 in 7 of
  the 13 cells where some seed of ct_adam10 misses. On the 8 problems where kappa = 1/2 and 2 were also run, they do not repair it.
- **Adam is ahead at 1e-3** in counted passes (gradient + matrix passes, the study's count) in 10 matrix-shape cells of 86 and 9 wide cells of 26. At 1e-6 a tuned Adam with a
  geometric cooldown arrives in only 5 cells of 112: the assumption of the protocol is now measured, on these data and within 60 passes.
- **Passes hide most of the cost.** In the matrix shape ct_adam10 needs 2.9 times fewer counted passes than L-BFGS to 1e-6 (geometric mean, 65 cells where both arrive), but L-BFGS is about 11 times faster
  in seconds there (indicative) and is the faster one in 81 cells of 112 overall. To 1e-3, Adam is faster in 71 cells of 112.

## What was run

- 56 problems, each at lam = 1/n and 1e-2/n. **First set**: 40 problems written before any run (35 matrix shape, 5 wide). **Harsh set** (marked h): 16 problems written after the
  first results, to break the method, 8 of them wide. The harsh set is adversarial, so its failure rate says nothing about how often real data fail. In the first set alone the wide shape already misses in 5 cells of 10.
- Sources: `make_classification` of scikit-learn (12 problems), own generators, and sub-samples of digits, mnist, codrna, shuttle, sensorless, connect4, mushrooms, w8a, seismic, protein
  (raw features, one-hot quintile bins, random labels). Generated problems and sub-samples have a constant column. Fixed seeds; `stress/stress_sets.py`, `stress/stress_sets2.py`.
- ct_adam10 with kappa = 1, 1/2, 2 (1/2 and 2 were not run on the 5 wide problems of the first set). Seeds 10 to 15, 60 passes, stop at 1e-6. References by the harness's `run.py ref` code; see "Harness" below for one exception.
- Adam: beta 0.9 / 0.999, fresh random order per pass, step lr0 q^pass; tuned on seeds 0 and 1 over 8 x 7 values (lr0 from 1e-3 to 3, q from 0.45 to 1), one selection for 1e-3 and one for 1e-6, then seeds 10 to 15.
  This is more tuning than the protocol's 24 configurations. The selection for 1e-3 sits at an edge of the grid in 13 cells (list at the end of `stress/table_b128.txt`).
- SAGA: 4 steps (1, 3, 10, 30 times the default), same rule. The largest step was selected for 1e-6 in 44 of 143 tunings (both batch sizes): **SAGA is probably under-tuned**, so the comparisons with SAGA are only indicative. L-BFGS: best of memories 10 and 30, no seed.
- Batch 32: 15 problems with fewer than 2,000 rows. The matrix shape reaches 1e-6 in 144 runs of 144; in the wide shape 18 of 36, but the 18 misses were cut at 100 s, not at 60 passes.

Counts: "counted passes" = gradient passes + matrix passes. "Arithmetic" = gradient passes + (d/K) x matrix passes (factor of the protocol, Section 4). By a direct count of X^T diag(w) X against
two products with X and W the factor is d/(2K); both were computed. The first checkpoint is at 1.5 passes and the next ones every half pass: "1.5" means "at most 1.5".

## Results by shape (b = 128, kappa = 1)

| | matrix shape, 86 cells | wide shape, 26 cells |
|---|---|---|
| all seeds at 1e-6 / no seed | 85 / 0 | 13 / 10 |
| against Adam to 1e-3, counted passes: better / worse / both miss | 76 / 10 / 0 | 15 / 9 / 2 |
| same, gradient passes alone | 81 / 5 / 0 | 15 / 9 / 2 |
| same, arithmetic d/K (d/(2K)) | 38 / 48 (46 / 40) | 11 / 13 / 2 |
| same, seconds | 29 / 57 | 10 / 14 / 2 |
| against SAGA to 1e-6, counted passes | 86 / 0 | 12 / 2 / 12 |
| against L-BFGS to 1e-6, counted passes | 82 / 4 | 10 / 11 / 5 |
| same, arithmetic d/K (d/(2K)) | 47 / 39 (54 / 32) | 5 / 16 / 5 |
| same, seconds | 21 / 65 | 5 / 16 / 5 |

Ratios where both arrive, matrix shape, geometric mean of (other / ct): Adam to 1e-3: 2.05 in counted passes, 0.30 in arithmetic (0.51 with d/(2K)), 0.07 in seconds (57 cells).
L-BFGS to 1e-6: 2.87, 0.48 (0.82), 0.09 (65 cells). The seconds are single numpy runs, 8 processes at a time on shared machines: orders of magnitude only.

## Where it fails, and why

"Constant changed" runs use the same engine with one internal constant changed, on the same seeds as the tests (`stress/diagnosis.md`). They locate the cause; they are not a tuned fix.

1. **Uncentred features in the wide shape** (w_offset, mean 100, lam = 1/n): 0 of 6, the gap wanders and climbs up to 2.9. Cause shown: the threshold under which a change of curvature is ignored.
   With the matrix shape's value (floor 0.1 instead of 1.0) 6 of 6 arrive in 14 to 21 gradient passes; 30 conjugate-gradient steps alone change nothing. The docstring says it: "Changes below tol times the mean
   curvature are ignored (a tenth of it above)". With many classes one weight p_a p_c is small beside that mean, so little curvature is ever paid (1.6 to 2.9 matrix passes over 60 gradient passes, against about 17 with the lower threshold).
2. **Heavy tails, one-hot blocks, many classes in the wide shape** (w_logn, w_onehot at 1/n, mc_k46 at 1e-2/n): 0 of 6, 0 of 6, and 39 passes with a gap that rises between passes 12 and 20. Cause shown: the step is
   approximate ("3 conjugate-gradient steps ... x is therefore an approximate solution"). With 30 steps: w_logn 4 of 4 (1/n) and 6 of 6 (1e-2/n) in 12 to 15 passes, w_onehot 4 of 4 in 15 to 20, mc_k46 in 10 to 11.
   For the two problems at 1/n the lower threshold alone also arrives, but slowly (31 to 51 passes).
3. **More features than rows, two classes** (mc_wide: n = 800, d = 2,001; w_few: n = 600, d = 1,501): 5 seeds of 24 arrive. Neither constant repairs it reliably. The matrix shape, forced, arrives in 23 runs of 24
   in 9 to 25 passes: the change of shape at D = 1,024 is what hurts there. (Many of the runs with 30 steps end in NaN; I did not look for the reason.)
4. **Not explained**: w_onehot at 1e-2/n (0 of 6; seed 10 climbs to a gap of 3), no change tried repairs it; in the diagnosis runs nearly every step is shortened by the limit on the distance travelled, which is a lead, not a
   proof. w_zipf (26 unequal classes), mc_k20 and mnist3k at 1e-2/n: 30 steps help some seeds only (3 of 4, 2 of 4, 2 of 4; the last two partly cut by the limit on seconds).
5. **Matrix shape, extreme offset** (off1e4): 2 seeds of 6 diverge in pass 2, at kappa 1 and 1/2, none at kappa 2 and none at 1e-2/n. Cause not traced.

**Where Adam is ahead at 1e-3 without a failure.** Separable or nearly separable data (mc_sep, sep5, w_sep), and at 1e-2/n zipf10, counts, w_zipf: Adam is at 1e-3 by the first checkpoint, before the table has been
filled once. Also lowrank (3.0 against 3.3) and k46d20. In five of the ten matrix-shape cells the loss comes only from the matrix passes, and in three others the gradient passes are equal up to the length of one batch (1.52 against 1.51). SAGA and L-BFGS are ahead at 1e-3 on the tiny problem (d = 6) and
SAGA on three of the five problems with K >= 20 (mc_k26, mc_k46, k46d20): with many classes about as many matrix passes as gradient passes are paid.

## Harness: one trap to fix before the final test

On w_scales (raw, D = 1331, lam = 1e-2/n) `core.reference` stopped at a value 1.3 % too high (relative certificate 56, no reportable target). Measured gaps then become
negative, so a run counts as having reached any target. I recomputed the reference by a full Newton method (`stress/ref_newton.py`) and made the cell again. **Check `reportable_targets` before counting a cell**, above all for raw features.

## What follows for the recognized test

- Fix in advance how problems with D > 1024 are counted. They are the ones where the method fails, and leaving them out after seeing this note must be written as a restriction of the claim ("D <= 1024").
- Any repair of the wide shape is a new version: it needs its own development runs on other problems than these before the freeze. The diagnosis above used 2 to 6 seeds on the failing cells only.
- Report counted passes, arithmetic and seconds side by side, with L-BFGS in the table. A claim against Adam in passes to 1e-6 is supported here; a claim in seconds is not.

## Not checked

Sparse data (diagonal shape: no problem here is sparse); more than 60,000 rows; batches above 128; compiled or GPU code; Adam with tuned betas; Adam beyond 60 passes; kappa 1/2 and 2 on the 5 wide problems of the
first set; the reason of the NaN, of the divergence on off1e4 and of w_onehot at 1e-2/n. The generators are mine: they cover regimes, not the frequency of these regimes in a recognized suite.

## Table per problem

"a ; b" = lam 1/n ; 1e-2/n. Medians over 6 seeds ("miss": the median run does not arrive in 60 passes; L-BFGS is one run). (h): harsh set. The arithmetic, kappa and Adam's seeds are in `stress/table_b128.txt`, batch 32 in `stress/table_b32.txt`.

| problem | n | d | K | D | regime | ct: seeds at 1e-6 | ct counted passes to 1e-3 | Adam to 1e-3 | ct counted passes to 1e-6 (gradient passes) | SAGA to 1e-6 | L-BFGS to 1e-6 | seconds to 1e-3: ct, Adam | seconds to 1e-6: ct, SAGA, L-BFGS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **matrix shape, D <= 1024** | | | | | | | | | | | | | |
| mc500x20 | 500 | 21 | 2 | 21 | make_classification, 4 updates per pass | 6/6 ; 6/6 | 6.3 ; 6.5 | 30.5 ; 19.0 | 9.1 (6.2) ; 9.7 (6.6) | miss ; miss | 15.0 ; 15.0 | 0.019, 0.0063 ; 0.016, 0.004 | 0.024, miss, 0.0024 ; 0.024, miss, 0.0034 |
| mc500x100 | 500 | 101 | 2 | 101 | make_classification, few rows, d = 100 | 6/6 ; 6/6 | 7.1 ; 7.6 | 58.0 ; 58.0 | 10.5 (7.3) ; 11.4 (7.2) | miss ; miss | 26.0 ; 32.0 | 0.026, 0.016 ; 0.033, 0.015 | 0.035, miss, 0.0053 ; 0.046, miss, 0.0093 |
| mc1000k5 | 1000 | 21 | 5 | 84 | make_classification, 5 classes | 6/6 ; 6/6 | 7.4 ; 7.3 | 17.0 ; 18.0 | 11.3 (5.5) ; 11.3 (5.5) | 26.1 ; 36.1 | 21.0 ; 24.0 | 0.045, 0.0079 ; 0.06, 0.0089 | 0.058, 0.011, 0.007 ; 0.08, 0.031, 0.0096 |
| mc2000x500 | 2000 | 501 | 2 | 501 | make_classification, 2,000 rows, d = 500 | 6/6 ; 6/6 | 11.3 ; 26.7 | miss ; miss | 13.6 (9.0) ; 29.2 (20.0) | miss ; miss | miss ; miss | 5.2, miss ; 4.6, miss | 5.8, miss, miss ; 4.9, miss, miss |
| mc_rep | 2000 | 61 | 10 | 549 | make_classification, redundant and repeated features, 10 classes | 6/6 ; 6/6 | 8.2 ; 8.2 | 16.5 ; 13.0 | 12.2 (6.0) ; 12.2 (6.0) | 25.5 ; 25.5 | 33.0 ; 34.0 | 4.3, 0.023 ; 3.3, 0.018 | 4.9, 0.065, 0.048 ; 3.8, 0.062, 0.04 |
| mc_imb | 10000 | 31 | 2 | 31 | make_classification, 2 % of positives | 6/6 ; 6/6 | 1.9 ; 1.9 | 4.0 ; 6.0 | 3.1 (2.5) ; 3.8 (3.0) | 16.5 ; 18.0 | 18.0 ; 18.0 | 0.071, 0.019 ; 0.089, 0.029 | 0.12, 0.089, 0.029 ; 0.18, 0.16, 0.038 |
| mc_sep | 5000 | 41 | 2 | 41 | make_classification, well separated classes | 6/6 ; 6/6 | 1.7 ; 1.8 | 1.5 ; 1.5 | 3.0 (2.5) ; 2.8 (2.3) | miss ; miss | 13.0 ; 17.0 | 0.041, 0.0037 ; 0.06, 0.0038 | 0.066, miss, 0.01 ; 0.096, miss, 0.022 |
| mc_20k | 20000 | 61 | 3 | 122 | make_classification, 20,000 rows | 6/6 ; 6/6 | 2.5 ; 2.5 | 4.0 ; 4.0 | 3.8 (3.0) ; 3.8 (3.0) | 14.0 ; 14.0 | 21.0 ; 22.0 | 0.26, 0.045 ; 0.37, 0.045 | 0.4, 0.19, 0.12 ; 0.53, 0.3, 0.2 |
| oh_1k | 1000 | 83 | 2 | 83 | one-hot blocks, rare categories, 1,000 rows | 6/6 ; 6/6 | 5.2 ; 5.4 | 34.5 ; 34.5 | 7.2 (4.8) ; 7.6 (4.8) | 43.1 ; 52.1 | 13.0 ; 14.0 | 0.038, 0.017 ; 0.045, 0.017 | 0.048, 0.026, 0.0044 ; 0.062, 0.049, 0.0056 |
| oh_5k | 5000 | 160 | 4 | 480 | one-hot blocks, rare categories, 4 classes | 6/6 ; 6/6 | 7.1 ; 7.6 | 48.5 ; 34.5 | 11.1 (5.5) ; 15.9 (8.3) | miss ; miss | 28.0 ; 30.0 | 4, 0.21 ; 4.2, 0.14 | 4.4, miss, 0.14 ; 5.2, miss, 0.13 |
| oh_20k | 20000 | 161 | 2 | 161 | one-hot blocks, very rare categories, 20,000 rows | 6/6 ; 6/6 | 2.5 ; 2.5 | 4.0 ; 4.0 | 5.0 (4.0) ; 5.0 (4.0) | 41.0 ; 42.0 | 13.0 ; 13.0 | 0.46, 0.056 ; 0.59, 0.058 | 0.77, 0.73, 0.13 ; 1, 1.2, 0.2 |
| oh_raw | 3000 | 70 | 3 | 140 | one-hot blocks 0/1, not rescaled | 6/6 ; 6/6 | 5.1 ; 5.1 | 13.0 ; 12.0 | 6.8 (3.5) ; 8.5 (4.5) | miss ; miss | miss ; miss | 0.2, 0.022 ; 0.23, 0.02 | 0.23, miss, miss ; 0.3, miss, miss |
| logn | 3000 | 31 | 3 | 62 | heavy tails: log-normal features, sigma = 2 | 6/6 ; 6/6 | 5.4 ; 5.8 | 42.0 ; 14.0 | 8.5 (5.5) ; 8.5 (5.5) | miss ; miss | 29.0 ; 29.0 | 0.11, 0.055 ; 0.16, 0.019 | 0.15, miss, 0.02 ; 0.2, miss, 0.026 |
| student | 5000 | 21 | 2 | 21 | heavy tails: Student features, 1.5 degrees of freedom | 6/6 ; 6/6 | 3.8 ; 4.1 | 8.5 ; 9.0 | 5.6 (4.5) ; 6.6 (5.3) | miss ; miss | 29.0 ; 31.0 | 0.1, 0.018 ; 0.14, 0.019 | 0.15, miss, 0.027 ; 0.22, miss, 0.032 |
| logn1k | 1000 | 61 | 2 | 61 | heavy tails and few rows: log-normal, sigma = 1.5 | 6/6 ; 6/6 | 5.9 ; 5.9 | miss ; miss | 7.5 (5.3) ; 7.7 (5.5) | miss ; miss | 18.0 ; 19.0 | 0.041, miss ; 0.046, miss | 0.048, miss, 0.0059 ; 0.057, miss, 0.0069 |
| duprows | 3000 | 41 | 3 | 82 | 300 distinct rows, 10 copies each | 6/6 ; 6/6 | 4.3 ; 4.3 | 8.5 ; 8.0 | 6.9 (4.0) ; 6.9 (4.0) | 12.0 ; 12.0 | 14.0 ; 14.0 | 0.1, 0.012 ; 0.11, 0.011 | 0.13, 0.02, 0.011 ; 0.15, 0.032, 0.013 |
| dupcols | 2000 | 101 | 3 | 202 | 20 features, 5 exact copies each | 6/6 ; 6/6 | 5.2 ; 5.2 | 5.3 ; 5.3 | 7.1 (3.5) ; 7.2 (3.5) | 12.0 ; 12.0 | 11.0 ; 11.0 | 0.23, 0.0071 ; 0.25, 0.0073 | 0.26, 0.017, 0.0087 ; 0.28, 0.025, 0.01 |
| lowrank | 4000 | 101 | 2 | 101 | rank 10 plus noise 1e-3, d = 100 | 6/6 ; 6/6 | 3.2 ; 3.3 | 3.0 ; 3.0 | 3.9 (2.5) ; 4.5 (3.0) | miss ; miss | 24.0 ; 31.0 | 0.099, 0.0076 ; 0.12, 0.0073 | 0.11, miss, 0.035 ; 0.16, miss, 0.054 |
| zipf10 | 3995 | 31 | 10 | 279 | 10 classes, from 2,000 rows to 5 | 6/6 ; 6/6 | 2.9 ; 3.1 | 6.0 ; 1.5 | 7.4 (3.8) ; 5.9 (3.0) | miss ; miss | 16.0 ; 18.0 | 0.46, 0.016 ; 0.55, 0.0044 | 0.72, miss, 0.029 ; 0.85, miss, 0.037 |
| rare2 | 10000 | 26 | 2 | 26 | 0.3 % of positives, 10,000 rows | 6/6 ; 6/6 | 1.8 ; 1.9 | 2.8 ; 2.3 | 3.4 (2.8) ; 3.8 (3.0) | 25.0 ; 45.0 | 13.0 ; 14.0 | 0.077, 0.012 ; 0.099, 0.01 | 0.14, 0.15, 0.026 ; 0.19, 0.37, 0.03 |
| sep5 | 1000 | 51 | 5 | 204 | linearly separable, 5 classes, 1,000 rows | 6/6 ; 6/6 | 3.5 ; 3.1 | 1.5 ; 1.5 | 8.1 (4.3) ; 7.1 (3.5) | miss ; miss | 12.0 ; 16.0 | 0.13, 0.00097 ; 0.12, 0.0011 | 0.17, miss, 0.005 ; 0.18, miss, 0.0082 |
| offset | 2000 | 21 | 2 | 21 | features of mean 100 and deviation 1, not centred | 6/6 ; 6/6 | 3.3 ; 6.1 | miss ; miss | 5.1 (4.0) ; 7.6 (6.0) | miss ; miss | 28.0 ; 50.0 | 0.057, miss ; 0.076, miss | 0.082, miss, 0.011 ; 0.089, miss, 0.024 |
| scales | 3000 | 21 | 3 | 42 | feature scales over six orders of magnitude | 6/6 ; 6/6 | 7.5 ; 7.5 | 45.0 ; miss | 9.5 (7.0) ; 9.5 (7.0) | miss ; miss | miss ; miss | 0.13, 0.055 ; 0.18, miss | 0.16, miss, miss ; 0.22, miss, miss |
| tiny | 1200 | 6 | 3 | 12 | d = 5, three classes | 6/6 ; 6/6 | 5.5 ; 5.8 | 8.3 ; 7.5 | 8.4 (6.6) ; 8.4 (6.6) | 10.1 ; 10.1 | 7.0 ; 7.0 | 0.032, 0.0042 ; 0.048, 0.0037 | 0.047, 0.0057, 0.002 ; 0.065, 0.0087, 0.0024 |
| 60k | 60000 | 11 | 2 | 11 | 60,000 rows, d = 10 | 6/6 ; 6/6 | 1.9 ; 1.9 | 2.5 ; 2.5 | 1.9 (1.5) ; 1.9 (1.5) | 10.0 ; 10.0 | 7.0 ; 7.0 | 0.4, 0.039 ; 0.5, 0.076 | 0.4, 0.33, 0.07 ; 0.52, 0.51, 0.082 |
| counts | 2000 | 1001 | 2 | 1001 | word counts stored densely, D = d about 1,000 | 6/6 ; 6/6 | 4.4 ; 4.9 | 18.0 ; 1.5 | 10.7 (6.3) ; 9.7 (4.8) | miss ; miss | 14.0 ; 16.0 | 22, 0.066 ; 20, 0.0055 | 27, miss, 0.11 ; 24, miss, 0.11 |
| digits | 1797 | 62 | 10 | 558 | digits plus intercept | 6/6 ; 6/6 | 7.3 ; 11.4 | 53.5 ; miss | 11.4 (5.5) ; 16.2 (8.0) | miss ; miss | miss ; miss | 5.6, 0.069 ; 5.8, miss | 6.2, miss, miss ; 6.5, miss, miss |
| codrna1k | 1000 | 9 | 2 | 9 | 1,000 rows of codrna, raw features | 6/6 ; 6/6 | 5.2 ; 6.2 | miss ; miss | 7.8 (6.1) ; 9.3 (7.3) | miss ; miss | miss ; miss | 0.03, miss ; 0.036, miss | 0.042, miss, miss ; 0.052, miss, miss |
| shuttle5k | 5000 | 10 | 7 | 60 | 5,000 rows of shuttle, raw features, tiny classes | 6/6 ; 6/6 | 2.0 ; 3.7 | 8.0 ; 38.5 | 4.0 (3.0) ; 6.3 (4.8) | miss ; miss | 32.0 ; miss | 0.079, 0.018 ; 0.17, 0.087 | 0.13, miss, 0.042 ; 0.27, miss, miss |
| sens1k | 1500 | 49 | 11 | 490 | 1,500 rows of sensorless, raw features, 11 classes | 6/6 ; 6/6 | 38.5 ; 24.5 | miss ; miss | 45.5 (22.5) ; 29.5 (14.5) | miss ; miss | miss ; miss | 5.2, miss ; 4.3, miss | 5.8, miss, miss ; 4.7, miss, miss |
| connect3k | 3000 | 125 | 3 | 250 | 3,000 rows of connect4 (one-hot blocks) | 6/6 ; 6/6 | 7.2 ; 9.4 | 12.0 ; 11.5 | 9.9 (5.3) ; 12.4 (7.3) | miss ; miss | 57.0 ; miss | 0.8, 0.024 ; 1.1, 0.025 | 0.89, miss, 0.13 ; 1.3, miss, miss |
| mush2k | 2000 | 112 | 2 | 112 | 2,000 rows of mushrooms (one-hot blocks, separable) | 6/6 ; 6/6 | 3.1 ; 3.9 | 13.0 ; 4.0 | 6.3 (4.0) ; 9.6 (5.5) | miss ; miss | 19.0 ; 19.0 | 0.088, 0.015 ; 0.1, 0.0052 | 0.13, miss, 0.013 ; 0.19, miss, 0.015 |
| w8a1k | 1000 | 282 | 2 | 282 | 1,000 rows of w8a (binary features, few positives) | 6/6 ; 6/6 | 9.2 ; 11.0 | 42.0 ; 30.0 | 12.8 (8.5) ; 18.3 (11.6) | miss ; miss | 31.0 ; 50.0 | 0.47, 0.043 ; 0.59, 0.03 | 0.55, miss, 0.021 ; 0.81, miss, 0.054 |
| seisbin | 5000 | 249 | 3 | 498 | 5,000 rows of seismic, quintile bins one-hot | 6/6 ; 6/6 | 6.1 ; 6.2 | miss ; miss | 8.5 (4.5) ; 8.9 (4.5) | miss ; miss | miss ; miss | 4.1, miss ; 3.8, miss | 4.6, miss, miss ; 4.2, miss, miss |
| protnoise | 2000 | 357 | 2 | 357 | 2,000 rows of protein, random labels | 6/6 ; 6/6 | 6.0 ; 8.0 | miss ; miss | 8.0 (5.5) ; 9.8 (7.3) | miss ; miss | miss ; miss | 1.2, miss ; 1.6, miss | 1.3, miss, miss ; 1.7, miss, miss |
| outlier (h) | 3000 | 21 | 2 | 21 | 3 rows 1,000 times longer than the others | 6/6 ; 6/6 | 2.6 ; 6.3 | miss ; miss | 5.0 (4.0) ; 7.5 (6.0) | miss ; miss | 60.0 ; miss | 0.056, miss ; 0.1, miss | 0.086, miss, 0.036 ; 0.12, miss, miss |
| cauchy (h) | 5000 | 31 | 3 | 62 | Cauchy features, labels independent of them | 6/6 ; 6/6 | 4.6 ; 4.9 | miss ; miss | 6.9 (5.3) ; 7.2 (5.5) | miss ; miss | 55.0 ; 59.0 | 0.23, miss ; 0.15, miss | 0.31, miss, 0.096 ; 0.21, miss, 0.06 |
| logn3 (h) | 3000 | 31 | 2 | 31 | log-normal features, sigma = 3 | 6/6 ; 6/6 | 4.8 ; 4.5 | miss ; miss | 6.9 (5.5) ; 7.5 (6.0) | miss ; miss | 39.0 ; 41.0 | 0.092, miss ; 0.14, miss | 0.12, miss, 0.023 ; 0.22, miss, 0.039 |
| off1e4 (h) | 3000 | 21 | 2 | 21 | features of mean 10,000 and deviation 1 | 4/6 ; 6/6 | 4.5 ; 4.2 | miss ; miss | 5.7 (4.5) ; 5.7 (4.5) | miss ; miss | 17.0 ; 21.0 | 0.067, miss ; 0.06, miss | 0.1, miss, 0.0085 ; 0.072, miss, 0.01 |
| table (h) | 2000 | 12 | 2 | 12 | raw columns of different units (year, amount, age, counts) | 6/6 ; 6/6 | 5.4 ; 6.0 | miss ; miss | 6.8 (5.5) ; 7.0 (5.8) | miss ; miss | miss ; miss | 0.081, miss ; 0.06, miss | 0.1, miss, miss ; 0.071, miss, miss |
| n300 (h) | 300 | 31 | 2 | 31 | 300 rows: 2 or 3 updates per pass | 6/6 ; 6/6 | 7.4 ; 7.3 | miss ; miss | 11.4 (8.1) ; 12.0 (8.6) | 28.7 ; 27.0 | 10.0 ; 10.0 | 0.0091, miss ; 0.019, miss | 0.014, 0.0043, 0.0015 ; 0.03, 0.01, 0.0028 |
| k46d20 (h) | 2000 | 20 | 46 | 900 | 46 classes, D = 900, 1,035 pairs of classes | 6/6 ; 6/6 | 14.2 ; 22.2 | 14.0 ; 13.0 | 23.2 (11.5) ; 30.2 (15.0) | 27.0 ; 50.0 | 26.0 ; 34.0 | 26, 0.031 ; 25, 0.027 | 34, 0.064, 0.057 ; 30, 0.14, 0.075 |
| sharp (h) | 5000 | 31 | 4 | 93 | nearly separable: logits of deviation 12 | 6/6 ; 6/6 | 4.5 ; 7.4 | miss ; 17.5 | 6.6 (4.5) ; 8.9 (6.0) | 32.0 ; miss | 18.0 ; 17.0 | 0.26, miss ; 0.4, 0.045 | 0.37, 0.23, 0.031 ; 0.47, miss, 0.022 |
| **wide shape, D > 1024** | | | | | | | | | | | | | |
| mc_k26 | 5000 | 101 | 26 | 2525 | make_classification, 26 classes, D > 1024 | 6/6 ; 6/6 | 10.8 ; 14.8 | miss ; miss | 17.8 (9.0) ; 21.8 (11.0) | 23.5 ; 24.0 | 20.0 ; 21.0 | 8.7, miss ; 18, miss | 14, 0.3, 0.17 ; 26, 0.32, 0.23 |
| mc_k46 | 3000 | 51 | 46 | 2295 | make_classification, 46 classes, D > 1024 | 6/6 ; 6/6 | 14.8 ; 58.8 | 16.5 ; 22.5 | 26.8 (13.5) ; 77.8 (39.0) | 24.0 ; 33.0 | 24.0 ; 26.0 | 19, 0.073 ; 1.3e+02, 0.11 | 36, 0.15, 0.13 ; 1.7e+02, 0.26, 0.16 |
| mc_wide | 800 | 2001 | 2 | 2001 | make_classification, d = 2,000 > n = 800 | 3/6 ; 0/6 | 24.0 ; 69.6 | 55.5 ; 14.5 | miss (miss) ; miss (miss) | miss ; miss | 14.0 ; 16.0 | 73, 0.36 ; 3.2e+02, 0.073 | miss, miss, 0.12 ; miss, miss, 0.11 |
| mc_k20 | 2000 | 301 | 20 | 5719 | make_classification, D = 5,700 > n | 6/6 ; 0/6 | 30.1 ; miss | 32.0 ; 21.0 | 35.5 (18.0) ; miss (miss) | miss ; miss | 34.0 ; 48.0 | 1.2e+02, 0.22 ; miss, 0.13 | 1.5e+02, miss, 0.37 ; miss, miss, 0.38 |
| mnist3k | 3000 | 645 | 10 | 5805 | 3,000 rows of MNIST, D > n | 5/6 ; 0/6 | 17.5 ; miss | 58.0 ; 37.5 | 36.4 (26.0) ; miss (miss) | miss ; miss | miss ; miss | 1.8e+02, 0.39 ; miss, 0.23 | 3.5e+02, miss, miss ; miss, miss, miss |
| w_zipf (h) | 2655 | 81 | 26 | 2025 | wide: 26 classes of very unequal sizes | 6/6 ; 0/6 | 5.9 ; 13.4 | 9.0 ; 1.5 | 10.3 (5.3) ; miss (miss) | miss ; miss | 16.0 ; 17.0 | 2.8, 0.045 ; 7.5, 0.0057 | 5.7, miss, 0.061 ; miss, miss, 0.057 |
| w_logn (h) | 4000 | 151 | 12 | 1661 | wide: log-normal features, sigma = 2, 12 classes | 0/6 ; 0/6 | 84.7 ; miss | miss ; miss | miss (miss) ; miss (miss) | miss ; miss | miss ; miss | 59, miss ; miss, miss | miss, miss, miss ; miss, miss, miss |
| w_onehot (h) | 6000 | 151 | 15 | 2114 | wide: one-hot blocks, rare categories, 15 classes | 0/6 ; 0/6 | 21.6 ; miss | miss ; 12.5 | miss (miss) ; miss (miss) | miss ; miss | miss ; miss | 26, miss ; miss, 0.15 | miss, miss, miss ; miss, miss, miss |
| w_offset (h) | 3000 | 121 | 12 | 1331 | wide: features of mean 100, 12 classes | 0/6 ; 6/6 | miss ; 21.7 | miss ; miss | miss (miss) ; 24.7 (12.5) | miss ; miss | 33.0 ; miss | miss, miss ; 6.9, miss | miss, miss, 0.1 ; 8.3, miss, miss |
| w_scales (h) | 3000 | 121 | 12 | 1331 | wide: scales over six orders of magnitude, raw | 6/6 ; 6/6 | 10.8 ; 11.8 | miss ; miss | 17.8 (9.0) ; 17.8 (9.0) | miss ; miss | miss ; miss | 3.9, miss ; 2.2, miss | 6, miss, miss ; 3.3, miss, miss |
| w_sep (h) | 1500 | 151 | 12 | 1661 | wide: separable, 12 classes, D = 1,661 > n | 6/6 ; 6/6 | 4.9 ; 3.0 | 1.5 ; 1.5 | 10.4 (5.3) ; 10.0 (5.0) | miss ; miss | 12.0 ; 16.0 | 0.69, 0.003 ; 0.18, 0.0032 | 2.1, miss, 0.02 ; 2, miss, 0.026 |
| w_rank (h) | 3000 | 121 | 12 | 1331 | wide: rank 10 plus noise 1e-2 | 6/6 ; 6/6 | 11.8 ; 20.7 | miss ; miss | 17.8 (9.0) ; 22.2 (11.5) | miss ; miss | 38.0 ; miss | 2.8, miss ; 5.2, miss | 4.4, miss, 0.12 ; 5.9, miss, miss |
| w_few (h) | 600 | 1501 | 2 | 1501 | wide: d = 1,500 > n = 600, log-normal | 2/6 ; 0/6 | 20.6 ; miss | miss ; 19.0 | miss (miss) ; miss (miss) | miss ; miss | 29.0 ; 31.0 | 21, miss ; miss, 0.063 | miss, miss, 0.062 ; miss, miss, 0.11 |

Commands (from the private copy bench_stress, which keeps the raw runs in work/out): `python3 work/stress_table.py [32]`, `work/stress_summary.py [32]`, `work/diag_table.py`, `work/note_table.py`.
