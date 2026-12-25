# Dense data with D = (K-1) d above 1024: solve the linear system to a tolerance (third design round, agent "exact")

Status of every figure: numerical, development data. Common measure `r3.py`: seeds 0 to 5, b = 128, 60 passes, medians; "counted passes" = gradient passes + matrix passes.
Seconds are taken with six runs side by side on shared machines, so they are indicative, except where the text says "timed alone".

## Overview

- **25 of the 26 wide cells now reach 1e-6 with all six seeds; `ct_adam10` does so in 13 (its run on mnist3k at 1e-2/n is not in the base file).** The last cell (mc_k20 at 1e-2/n: n = 2,000, d = 301, 20 classes)
  gives 4 of 6 (0 of 6 before), after about 52 gradient passes. No gap at a checkpoint exceeds the starting value.
- **Where `ct_adam10` worked on group W, the counted passes to 1e-6 are equal or lower**, down to 3.2 times fewer (mc_k46 at 1e-2/n); one exception at the limit of noise, w_sep at 1/n (11.0 against 10.0, +10 %).
  On eight problems written afterwards: 16 cells of 16 (`ct_adam10` 13), but up to a quarter more passes on three easy cells.
  On mnist (stage A, n = 60,000): 6.7 against 6.7, 6 seeds of 6.
- **D <= 1024 is unchanged**: the same code is called (two cells were run again and give the same figures), so A without mnist, B, S and Q are those of `ct_adam10`.
- **What was wrong.** (1) The step was not the solution of its linear system: 3 conjugate-gradient steps in single precision with one Kronecker product as preconditioner.
  (2) Changes of curvature below 0.3 times the mean curvature were ignored; with many classes nearly all of them are. (3) With more features than rows, the first pass taken from the second moment
  of the data alone overshoots, and the rows it leaves on the wrong side have almost no curvature.
- **Not solved**: seconds. L-BFGS stays much faster in seconds on these cells (stress note), and at 1e-3 Adam still needs fewer passes on the separable ones.

## The method (`_ct_exact12.py`, 198 lines, one class for the table and one for the method; replaces `WideTable`)

It is `DenseTable`, the matrix shape, with the same rules and constants, except:

1. **V** stays as one d x d matrix per pair of classes (half the memory of D x D, and products cost half), in double precision.
2. **The step** solves (V + lam I) x = m by conjugate gradients started at the previous x, until the residual q satisfies q' M^-1 q <= tol^2 <m, x> (M the preconditioner).
   tol = 0.005 / eta, at most 0.1, eta the learning rate: an update moves W by eta x, so the error injected by one update does not depend on eta. For n < 1,280 (eta = 1/2) tol = 0.01.
3. **Preconditioner: block Jacobi over the classes.** The K blocks V_kk = sum of the pair matrices that contain class k, factorized, and a projection on the matrices whose columns sum to zero.
   For K = 2 it is exact. Old factors are kept; they are made again, in the middle of a solve if need be, when the extra steps caused by their age have cost as much as a renewal
   (d / (6 (K+1)) steps). Waiting for the end of the solve was a mistake of an earlier version: on mc_k20 one update in two then took 20 to 100 steps, against 2 to 10 with fresh factors.
4. **First pass.** d < n: the one of `WideTable`, unchanged (second moment of the data, power p from 1/2 to 1, nothing paid, a fifth of a batch re-read at most). d >= n: the one of the matrix shape with p = 1
   (curvature of the rows seen + a prior worth D rows, ridge at least s/(rows seen)), solved by the same conjugate gradients.
5. **Threshold of ignored curvature**: that of the matrix shape (floor 0.1, at most the ridge).

Rules of `WideTable` that are no longer needed: the own-row step (and its four random probes), the Kronecker preconditioner, single precision, the limit of 5 on the path of a pass, the floor at 1.

## Common measure, group W (version 12; in parentheses `ct_adam10`)

Limit of 500 s per run (`ct_adam10`: 150 s, as in the base file; it cut 4 of its 6 runs on mc_k20 1e-2/n and 3 on mnist3k 1/n; its other misses are complete runs of 60 passes or a divergence). Adam, SAGA and L-BFGS come from the stress note (seeds 10 to 15; Adam tuned over 56 configurations, SAGA probably under-tuned).

| cell | n, d, K | seeds at 1e-6: new (ct10) | counted passes to 1e-3 | to 1e-6 | gradient passes to 1e-6 | seconds to 1e-6 | highest gap at a checkpoint | Adam to 1e-3 | SAGA, L-BFGS to 1e-6 |
|---|---|---|---|---|---|---|---|---|---|
| mc_k20 1e-2/n | 2000, 301, 20 | 4/6 (0/6) | 55.8 (-) | 104 (-) | 51.6 (-) | 389 (-) | 0.44 (0.43) | 21.0 | miss, 48.0 |
| mc_k20 1/n | 2000, 301, 20 | 6/6 (6/6) | 25.1 (29.1) | 32.1 (36.7) | 16.0 (19.0) | 147 (107) | 0.4 (0.4) | 32.0 | miss, 34.0 |
| mc_k26 1e-2/n | 5000, 101, 26 | 6/6 (6/6) | 12.8 (14.8) | 17.8 (21.8) | 9.0 (11.0) | 14.0 (31.5) | 0.15 (0.15) | miss | 24.0, 21.0 |
| mc_k26 1/n | 5000, 101, 26 | 6/6 (6/6) | 11.8 (10.8) | 17.8 (17.8) | 9.0 (9.0) | 30.8 (21.1) | 0.15 (0.14) | miss | 23.5, 20.0 |
| mc_k46 1e-2/n | 3000, 51, 46 | 6/6 (6/6) | 15.8 (59.8) | 23.8 (76.8) | 12.0 (38.5) | 16.7 (137) | 0.19 (0.18) | 22.5 | 33.0, 26.0 |
| mc_k46 1/n | 3000, 51, 46 | 6/6 (6/6) | 14.8 (14.8) | 21.8 (26.8) | 11.0 (13.5) | 28.5 (41.7) | 0.18 (0.18) | 16.5 | 24.0, 24.0 |
| mc_wide 1e-2/n | 800, 2001, 2 | 6/6 (0/6) | 8.8 (68.5) | 15.4 (-) | 7.8 (-) | 8.3 (-) | 0.19 (0.12) | 14.5 | miss, 16.0 |
| mc_wide 1/n | 800, 2001, 2 | 6/6 (2/6) | 15.3 (-) | 19.1 (-) | 11.1 (-) | 36.2 (-) | 0.19 (0.12) | 55.5 | miss, 14.0 |
| mnist3k 1e-2/n | 3000, 645, 10 | 6/6 (?/6) | 28.0 (-) | 46.8 (-) | 24.0 (-) | 167 (-) | 0.092 (?) | 37.5 | miss, miss |
| mnist3k 1/n | 3000, 645, 10 | 6/6 (3/6) | 13.5 (18.7) | 20.1 (-) | 10.5 (-) | 78.6 (-) | 0.084 (0.084) | 58.0 | miss, miss |
| w_few 1e-2/n | 600, 1501, 2 | 6/6 (0/6) | 9.9 (-) | 16.5 (-) | 8.7 (-) | 3.5 (-) | 0.15 (0.29) | 19.0 | miss, 31.0 |
| w_few 1/n | 600, 1501, 2 | 6/6 (2/6) | 15.9 (-) | 21.2 (-) | 13.5 (-) | 8.6 (-) | 0.15 (0.29) | miss | miss, 29.0 |
| w_logn 1e-2/n | 4000, 151, 12 | 6/6 (0/6) | 21.5 (-) | 29.4 (-) | 15.0 (-) | 7.0 (-) | 0.55 (0.55) | miss | miss, miss |
| w_logn 1/n | 4000, 151, 12 | 6/6 (0/6) | 19.5 (83.9) | 25.5 (-) | 13.0 (-) | 9.3 (-) | 0.55 (0.55) | miss | miss, miss |
| w_offset 1e-2/n | 3000, 121, 12 | 6/6 (6/6) | 12.3 (24.0) | 16.9 (27.0) | 8.5 (14.0) | 1.7 (3.8) | 0.95 (0.95) | miss | miss, miss |
| w_offset 1/n | 3000, 121, 12 | 6/6 (0/6) | 5.9 (35.7) | 26.9 (-) | 13.5 (-) | 3.6 (-) | 0.79 (20) | miss | miss, 33.0 |
| w_onehot 1e-2/n | 6000, 151, 15 | 6/6 (0/6) | 14.1 (-) | 80.6 (-) | 40.5 (-) | 35.0 (-) | 0.13 (4.1) | 12.5 | miss, miss |
| w_onehot 1/n | 6000, 151, 15 | 6/6 (0/6) | 10.6 (24.4) | 27.6 (-) | 14.0 (-) | 19.3 (-) | 0.13 (0.13) | miss | miss, miss |
| w_rank 1e-2/n | 3000, 121, 12 | 6/6 (6/6) | 10.8 (18.8) | 14.8 (21.6) | 7.5 (11.0) | 1.6 (5.7) | 0.9 (0.85) | miss | miss, miss |
| w_rank 1/n | 3000, 121, 12 | 6/6 (6/6) | 9.8 (11.3) | 15.8 (17.8) | 8.0 (9.0) | 2.8 (2.6) | 0.28 (0.19) | miss | miss, 38.0 |
| w_scales 1e-2/n | 3000, 121, 12 | 6/6 (6/6) | 11.8 (11.8) | 17.8 (17.8) | 9.0 (9.0) | 2.6 (6.6) | 0.28 (0.28) | miss | miss, miss |
| w_scales 1/n | 3000, 121, 12 | 6/6 (6/6) | 11.8 (10.8) | 17.8 (17.8) | 9.0 (9.0) | 3.8 (5.2) | 0.22 (0.21) | miss | miss, miss |
| w_sep 1e-2/n | 1500, 151, 12 | 6/6 (6/6) | 3.0 (3.0) | 10.0 (10.5) | 5.1 (5.3) | 1.1 (1.6) | 0.0002 (0.00029) | 1.5 | miss, 16.0 |
| w_sep 1/n | 1500, 151, 12 | 6/6 (6/6) | 4.9 (4.9) | 11.0 (10.0) | 5.5 (5.0) | 1.7 (0.8) | 0.0043 (0.0042) | 1.5 | miss, 12.0 |
| w_zipf 1e-2/n | 2655, 81, 26 | 6/6 (3/6) | 5.3 (39.8) | 13.8 (-) | 7.0 (-) | 4.9 (-) | 0.005 (0.031) | 1.5 | miss, 17.0 |
| w_zipf 1/n | 2655, 81, 26 | 6/6 (6/6) | 4.8 (5.8) | 10.4 (10.3) | 5.3 (5.3) | 4.2 (3.8) | 0.0087 (0.009) | 9.0 | miss, 16.0 |

mnist (stage A, n = 60,000, d = 784, K = 10): 6 of 6 (6 of 6); counted passes 3.7 (3.8) to 1e-3 and 6.7 (6.7) to 1e-6; seconds with runs side by side on different machines 210 (168).

## A check on problems not used for the design

Eight wide problems written after `_ct_exact12.py` was finished (`work/extra.py`), both ridges, seeds 0 to 5, limits of 100 s (new) and 60 s (`ct_adam10`). References by L-BFGS and Newton steps (certificates allow 1e-9).
New: 6 of 6 in 16 cells of 16. `ct_adam10`: 13 of 16. On the easy ones the new shape can need up to a quarter more passes (4.8 against 3.8, 24.5 against 20.2, 10.9 against 9.3); on four others it saves 12 to 22 %.
The author of the method wrote these problems, so this is weaker than the independent validation set, which I did not open.

| n, d, K: data | lam | seeds at 1e-6: new (ct10) | counted passes to 1e-3 | to 1e-6 | seconds to 1e-6 |
|---|---|---|---|---|---|
| 5000, 1200, 2: correlated Gaussian | 1/n | 6/6 (6/6) | 7.8 (6.7) | 9.6 (9.3) | 7.8 (13.5) |
| 5000, 1200, 2: correlated Gaussian | 1e-2/n | 6/6 (6/6) | 9.4 (8.9) | 11.5 (13.5) | 9.1 (17.3) |
| 4000, 1300, 2: 0/1 features, decreasing frequencies | 1/n | 6/6 (6/6) | 17.6 (17.6) | 19.8 (23.6) | 15.4 (32.1) |
| 4000, 1300, 2: 0/1 features, decreasing frequencies (ct10: limit 200 s) | 1e-2/n | 6/6 (6/6) | 40.8 (36.4) | 44.9 (48.1) | 64.3 (121.5) |
| 2500, 700, 3: log-normal | 1/n | 6/6 (6/6) | 14.2 (13.4) | 18.2 (20.7) | 16.8 (8.4) |
| 2500, 700, 3: log-normal | 1e-2/n | 6/6 (0/6) | 44.9 (41.8) | 50.6 (-) | 42.5 (-) |
| 6000, 250, 10: separated clusters | 1/n | 6/6 (6/6) | 2.8 (2.8) | 4.8 (3.8) | 2.1 (1.0) |
| 6000, 250, 10: separated clusters | 1e-2/n | 6/6 (6/6) | 2.8 (2.8) | 2.9 (2.8) | 0.7 (0.5) |
| 1200, 500, 5: rank 30 plus noise | 1/n | 6/6 (6/6) | 7.6 (7.6) | 10.6 (10.1) | 2.9 (1.7) |
| 1200, 500, 5: rank 30 plus noise | 1e-2/n | 6/6 (6/6) | 18.6 (17.9) | 24.5 (20.2) | 7.1 (4.2) |
| 4000, 64, 26: unequal classes | 1/n | 6/6 (6/6) | 10.8 (10.8) | 19.7 (19.7) | 8.3 (5.2) |
| 4000, 64, 26: unequal classes | 1e-2/n | 6/6 (4/6) | 14.7 (38.2) | 38.7 (67.1) | 17.5 (36.8) |
| 2000, 1400, 2: mean 10 | 1/n | 6/6 (6/6) | 7.8 (6.9) | 10.9 (9.3) | 10.3 (12.7) |
| 2000, 1400, 2: mean 10 | 1e-2/n | 6/6 (6/6) | 13.1 (13.3) | 17.5 (16.8) | 20.9 (29.9) |
| 1100, 400, 8: clusters | 1/n | 6/6 (6/6) | 5.4 (5.4) | 14.4 (18.5) | 5.6 (6.1) |
| 1100, 400, 8: clusters | 1e-2/n | 6/6 (3/6) | 3.5 (3.5) | 10.6 (-) | 5.8 (-) |

### Seconds to 1e-6, timed alone (one core of a reserved machine, the methods one after the other, seeds 0 to 2, median)

| cell | new: counted passes, seconds | ct10: counted passes, seconds |
|---|---|---|
| mc_wide 1/n | 17.1, 5.2 | 1 of 3 (60 passes) |
| mc_wide 1e-2/n | 15.2, 3.5 | 0 of 3 (60 passes) |
| w_few 1/n | 18.5, 2.3 | 0 of 3 (60 passes) |
| w_zipf 1/n | 9.9, 1.1 | 9.9, 1.1 |
| w_sep 1/n | 11.0, 0.43 | 10.0, 0.32 |
| w_rank 1/n | 15.8, 0.76 | 17.8, 0.86 |
| w_scales 1e-2/n | 17.8, 1.1 | 17.8, 0.92 |
| mc_k26 1/n | 17.8, 5.9 | 17.8, 4.4 |
| mc_k46 1/n | 21.8, 5.3 | 25.8, 12.4 |
| mnist3k 1/n | 21.3, 23.3 (3 of 3) | 26.4, 38.6 (2 of 3; the third cut at 100 s) |

Against `ct_adam10` where both arrive, a run costs between 0.4 and 1.4 times its seconds. Runs of the same seed whose arithmetic differs only by when the factors are renewed can differ by 20 to 25 % in passes on
the cells with D > n (mc_wide 1/n: 17.1 and 21.8; mnist3k 1/n: 21.3 and 17.7): on these cells a difference below 25 % is noise.

## Seconds and memory (timed alone on one core of a reserved machine, one run each, generated data with labels from a linear model)

Version 12 against `ct_adam10`. "Later" = mean over the passes after the first, which is cheap (no curvature is paid, no system solved). Memory = largest resident memory of the process, data included (float64).

| n, d, K (D) | set-up + first pass, s | later, s per pass: new (ct10) | conjugate-gradient steps per update | memory, GB: new (ct10), data |
|---|---|---|---|---|
| 1,100, 860, 9 (6,880) | 0.2 | 2.8 (1.5) | 14.9 | 0.56 (0.82), 0.06 |
| 3,000, 645, 10 (5,805) | 0.1 | 3.8 (2.9) | 8.6 | 0.43 (0.60), 0.07 |
| 5,000, 101, 26 (2,525) | 0.0 | 0.7 (0.6) | 2.9 | 0.20 (0.21), 0.04 |
| 3,300, 3,100, 2 (3,100) | 8.0 | 5.9 (16.1) | 6.5 | 0.82 (0.82), 0.27 |
| 8,000, 617, 26 (15,425) | 0.3 | 28.8 (16.5) | 4.6 | 2.25 (3.09), 0.12 |
| 70,000, 784, 10 (7,056) | 1.5 | 19.0 (18.9) | 1.2 | 1.49 (1.62), 0.93 |

One Cholesky factorization of a D x D matrix on the same core: 0.10 s at D = 2,000, 0.37 s at 3,100, 2.4 s at 5,800, 6.3 s at 8,000; an eigendecomposition at 2,000: 1.5 s. Twenty per pass are therefore possible up to
D of about 3,000 (7 s per pass) and not beyond (48 s at 5,800).

Counts per pass, with L = K (K-1)/2 pairs, u = n/b updates, s conjugate-gradient steps per update, r = min(u, 20) refreshes of V:
- refreshes: r (4 to 5) L d^2 numbers read or written, plus one matrix pass of weighted Gram matrices (2 n d^2 operations);
- solves: u (s + 1) (L + K) d^2 matrix entries read from memory (about 2 x 10^9 per second on this core), two operations each;
- renewals of the preconditioner: K d^3 / 3 operations each, never more expensive in total than about twice the solves;
- memory: 2 L d^2 + K d^2 numbers for H, V and the factors, n (2 K + L) for the table.

Largest sizes I would run: L d^2 up to about 3 x 10^8 numbers (5 GB for H and V), that is d = 2,500 with K = 10, d = 900 with K = 26, d = 12,000 with K = 2 (where d^3 / 3 = 6 x 10^11 operations, some 20 s per factor, is the limit);
these three were not run. All four sizes named in the task are within reach: 3 to 30 s per pass.

## Which change does what (medians over 6 seeds unless said; one change at a time from versions 4 to 10, not from the final one)

| question | figures |
|---|---|
| Tolerance, few rows (w_few at 1e-2/n, 10 seeds) | tol 0.1: 5 of 10 arrive; 0.03, 0.01: 10 of 10. The other cells tried do not see the difference |
| Threshold and solver alone, first pass and other rules of `WideTable` (version 1) | all seeds in 21 of the 24 cells then loadable; misses: mc_wide 1e-2/n (2 of 6), mc_k20 1e-2/n (0 of 6), w_few 1e-2/n (5 of 6) and one seed cut by the time limit in a repetition |
| First pass, d >= n: matrix-shape V with p = 1 against second moment of the data | mc_wide 1e-2/n: 15.4 against 21 to 22 counted passes; w_few 1e-2/n: 16.5 (6 of 6) against 25 to 29 (5 or 6 of 6) |
| First pass, d < n: the same comparison | mnist: the matrix-shape V with p = 1 is worse (gap 0.043 after one pass against 0.017; 4 seeds of 6 cut at 600 s before 1e-6). mnist3k 1/n: 27.7 against 20.5 |
| Share of a batch re-read in the first pass, d < n | mnist: 8.0 with a half, 7.0 with a fifth; 6.7 when moreover nothing is paid in the first pass (3 seeds) |
| Limit of 5 on the path of a pass | no gain (mnist 7.0 with and without, 3 seeds; in version 4, w_rank 1e-2/n 24.3 with it against 18.2 and w_offset 1/n 30.2 against 22.2): removed |
| Two weights paid per row instead of one | gradient passes 0 to 31 % fewer, counted passes 4 to 50 % more on 9 cells with K > 2: kept at one |
| 10 refreshes of V per pass instead of 20 | w_zipf 1e-2/n: 24.4 against 13.4: kept at 20 |
| No minimum ridge in the first pass (guard 0) | mixed: w_zipf 1e-2/n 18.4 against 13.4 and w_sep 1e-2/n 11.0 against 7.3, but w_rank 1e-2/n 14.2 against 18.2: kept as in the matrix shape |

## The D x D shape itself above 1024

`DenseTable` forced on 6 cells with D = 1,331 to 2,001: all seeds in 5 cells, 4 of 6 in the last (w_few 1e-2/n). It is slow because its first pass uses eigendecompositions.
With p = 1 from the start (`ramp` 0, only Cholesky factors): fewer counted passes on three cells (mc_wide 1e-2/n 15.2 against 25.6, w_few 1e-2/n 15.4 and 6 of 6 against 54, w_sep 1/n 8.5 against 10.2),
the same on two, worse on one (w_few 1/n: 24.4 and 5 of 6 against 20.0 and 6 of 6), and 2 to 5 times fewer seconds.
The new shape reaches similar passes (table above) without any D x D matrix. A stored Cholesky factor of the whole D x D matrix as preconditioner was written (`_ct_exact5.py`) and never became active once the block factors
were renewed in time; I removed it.

**An observation for D <= 1024** (not merged, `ct_densebig` with `{"ramp": 0}`): p = 1 from the start keeps all seeds on the 86 cells of S and on the 10 dense
sets of A tried. When D >= 100 the seconds to 1e-6 are divided by 1.8 in median (0.7 to 3.2). In counted passes it costs 3 % on average (geometric mean over the 96 cells) but more than 10 % on 15 cells
(counts 17.8 against 10.2 and 15.0 against 11.3, connect3k 15.8 against 11.6, w8a1k 14.7 against 11.2, mushrooms 4.5 against 3.5, w8a 8.0 against 6.5) and gains 10 % or more on about nine.
The powers p < 1 are therefore useful in passes on data with many features and expensive in seconds.

## What failed or remains

- mc_k20 at 1e-2/n: 4 seeds of 6; nearly every step is shortened by the rule that lets at most b rows expire per update. A twice larger tolerance on old residuals (option eta 1), three weights paid per row and gentler first steps were tried on one seed and do not
  change the picture.
- At 1e-3 a tuned Adam needs fewer passes in 5 cells of 26 (mc_k20, w_zipf and w_onehot at 1e-2/n, w_sep twice; Adam's figures come from the stress note, seeds 10 to 15).
- w_onehot at 1e-2/n arrives but needs 40 gradient passes. The stopping test does not bound the error of the step when the blocks are a poor model: in this cell one system of 9 checked against a dense solution had a relative error of 0.58
  in the norm of V (median 0.04).
- Forking the first pass by d < n is a rule fitted on five problems with d >= n or D >= n (mc_wide, w_few, mc_k20, mnist3k, w_sep). With a single first pass (that of `WideTable`) the count would be about 24 cells instead of 25 (w_few at 1e-2/n: 5 seeds of 6; not run on every cell).
- Not checked: mnist or any stage A set at 1e-9; batches other than 128, except 8 cells at b = 32 (48 runs of 48 reach 1e-6); kappa other than 1; the sizes "largest I would run"; the validation set.
- `Table.__init__` reserves a D x D array of zeros that the wide shape never touches (no memory used, but the reservation may be refused when D is above some 50,000): to be removed at the merge.

## To merge

Replace `WideTable` and `PairTable` (with `own_move` and the branch `if self.pbar > 0` of `gradient`) by the two classes `Pairs` and `ExactTable` of `_ct_exact12.py`, and the constants `WIDE` by
`{**DENSE, "ramp": 10, "again_few": 0.2, "cg_tol": 0.005, "cg_loose": 0.1, "cg_most": 100}`. `ExactTable` still calls `WideTable.second_moment` for the first pass when d < n (seven lines to copy). Keep D_MAX = 1024. `Pairs.pay` is `Table.pay`
without the copy of the list of matrices: the same loop can serve both shapes. `_ct_exact13.py` (factors renewed three times sooner) brings nothing.

## Files (private copy r3_exact)

`adam/bench/methods/_ct_exact12.py`, `ct_exact12.py` (the proposal); `_ct_exact1.py` to `_ct_exact11.py`, `_ct_exact13.py` (steps and variants), `ct_densebig.py` (D x D shape forced); `work/r3x.py` (r3.py with the
folder of the datasets of the copy, needed for mnist3k), `work/sweep.sh`, `work/table.py`, `work/extra.py`, `work/extra2.py`, `work/table2.py`, `work/scale.py`, `work/chol.py`, `work/side.sh`, `work/exactness.py`, `work/trace.py`,
`work/prof.py`; results in `work/r3_ct_exact*.json`, `work/extra*.json` and `adam/results/logs/ex*.log`.
