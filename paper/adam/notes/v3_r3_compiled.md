# Compiled Adam and compiled CT-Adam: what the seconds say without the interpreter (round 3, agent "compiled", 25 December 2026)

Every figure is a development result (the 12 datasets of stage A named below, ridge 1/n; the constants of `ct_adam10` were designed on them). "ct" = `ct_adam10` with `kappa = 1`, not tuned.
"Counted passes" = gradient passes + matrix passes. The timing tables: one process, one BLAS thread, a machine reserved for the job, median over seeds 10 to 14 of the median of three repetitions
(slow Adam configurations and SAGA: one repetition), loop seconds with the set-up and without the objective evaluations, first harness checkpoint at or below the gap (first checkpoint: 1.5 passes).

## Overview
1. **The interpreter does not decide the comparison.** Compiling helps both methods about equally: on the 12 datasets at batch 128 the time per pass falls by a factor 3.6 to 26 for Adam and 3.1 to 22 for ct. The ratio of their times changes little.
2. **At a gap of 1e-3 compiled Adam is faster than ct on 11 of 12 datasets at batch 128 and on 12 of 12 at batch 1024** (table 1). At batch 128 ct is 2.8 to 14 times slower on nine dense datasets and 65 times slower on protein; on the sparse ones it is level (rcv1 0.9, realsim 1.4).
   Each method at its better batch: Adam 12 of 12. (rcv1 at batch 1024: ct diverges.) mnist, one job: compiled Adam 0.41 s (7 passes), ct 16 s (3.8 counted passes), batch 128, three seeds; not a fair pair, because the wide shape is still numpy.
3. **At 1e-6 ct is faster than the best Adam on 10 of 12 at batch 128** (mushrooms: 13.0 ms against 11.7; ijcnn1: 10.5 against 5.7) and on 10 of 11 at batch 1024 (ijcnn1 again; on rcv1 both fail). On 9 of the 10 wins at batch 128 the reason is that Adam does not reach 1e-6 within 100 passes.
   A compiled SAGA (a reference, not asked for; dense data) is faster than ct at 1e-6 and batch 128 on 3 of 10 (ijcnn1, seismic, connect4) and does not reach 1e-6 on 4 (shuttle, sensorless, w8a, protein).
4. **Break-even ratio of passes** (time of one gradient pass of ct, matrix passes and set-up included, divided by the time of one pass of Adam; table 3, batch 128): 9 to 23 for D = (K-1) d <= 130, 11 to 14 for D = 252 and 300, 48 for D = 480, 116 for D = 712, 2 for the sparse data.
   The ratio of passes to 1e-3 is only 0.8 to 5 (table 2). For small d the arithmetic of ct is about twice that of Adam; the rest is the work per row on the table (read, write, search for expired rows, curvature to pay). For D >= 100 the eigenvalue problem of the first pass is the largest item or, with the curvature sums, one of the two largest (seismic, D = 100, excepted).
5. **Tuned on a wider grid, Adam needs far fewer passes to 1e-3 than `adam_fair.md` says** (table 2): protein 6 instead of 71.5, w8a 6 instead of 15, rcv1 4 instead of 21, realsim 3 instead of 22, codrna 1.5 instead of 3.75.
   With this Adam, ct is ahead in counted passes at 1e-3 on 9 of 12 datasets at batch 128, level within 10 % on ijcnn1, behind on codrna (1.87 against 1.50) and connect4 (2.50 against 2.25): no longer "13 of 13". At 1e-6 it stays ahead on 12 of 12.
   The reason is the box of the tuning: the best schedules for 1e-3 multiply the step by about 0.4 to 0.6 per pass, outside the box of `adam_fair`. Adam: about 300 configurations per dataset and batch, one kept per schedule and target; ct: none.
6. **One constant is worth changing: `grow`.** In the first pass, wait at least `grow * u` updates after a refresh of V at update u (a geometric schedule instead of 20 refreshes per pass). `grow = 1`: same counted passes in geometric mean (0.99 at 1e-3, 1.00 at 1e-6 over 10 datasets and 2 batches, 8 seeds;
   0.99 at 1e-6 over the 86 synthetic cells, 6 seeds) and less time (23 % and 13 % on the datasets, processes side by side; 38 % on the synthetic cells). By dataset, timed alone at 1e-3 and batch 128: protein 1160 to 519 ms, sensorless 1130 to 578, w8a 308 to 187; nothing for D <= 54, seismic 16 % slower.
   Against it: mushrooms at batch 128 needs 25 % more passes to 1e-6, shuttle 6 to 12 % more, five synthetic cells of 86 more than 10 % (nine more than 10 % fewer), and one seed is lost (`st_w8a1k:ill`, 4 of 6 instead of 5). It does not change point 2.
7. **A rounding defect of the harness costs ct passes on shuttle** (see "What the comparison showed").

So "faster than Adam in seconds" holds in compiled code for high precision (1e-6) only; at 1e-3 the statement that these data support is "fewer passes on most datasets, more time on nearly all".

## What was built (private copy `r3_compiled`)
- `adam/bench/methods/_cc.c`: C loops of Adam (schedules exp, cos, inv, constant; permutations or independent batches; AMSGrad), of SAGA with a constant step, and of the dense shape of ct_adam10 (class DenseTable);
  `_cc_sparse.c`: Adam and the diagonal shape of ct for sparse data. `_cc.py`: compiles at load time with gcc (`-O3 -march=native -ffast-math`, linked without `-ffast-math`) in a temporary folder and calls the C code by ctypes; BLAS and LAPACK are the pointers of
  `scipy.linalg.cython_blas` and `cython_lapack`. `cc_adam.py`, `cc_ct.py`: method files; `cc_ct` works with `r3.py` (`--opt '{"grow": 1.0}'`). The wide shape (D > 1024) is not compiled: `cc_ct` falls back to numpy.
- All the constants of `_ct_adam10.DENSE` are options, plus `grow` (first pass, above), `late` (refreshes per pass after the first pass) and `fast` (a faster random generator, same law).
- Shared by both methods, so that they get the same care: products with the rows of the data in place (four or eight rows at a time; for three or more classes this halved Adam's time compared with `dgemm` on a copied block), softmax by classes, permutation, generator.
  For two classes both carry one vector instead of two opposite ones.
- ct only: the eigenvectors of V are not computed. V^(-p) m comes from the tridiagonal form (`dsytrd`) and a quadrature of T^(-p) with about 45 tridiagonal solves (relative error of the first steps 3e-9 to 7e-9); this divides the time of that step by 2 to 3. The curvature sums use `dsyrk`.
  The search of the expired rows is one vectorized scan in single precision.

## What the comparison with numpy showed
- Same random stream (numpy's generator is called from C). Adam and SAGA: relative differences of the gaps of 3e-11 at most on 9 of 10 dense datasets; on w8a at step 0.02 Adam itself amplifies rounding errors (1e-9 after 400 updates, 1e-1 after 1500).
- ct against numpy with the expired rows put in increasing order (the only change: numpy leaves them in the order of `argpartition`): same trajectory (gaps equal to about 1e-7, same updates, same matrix passes) on the runs tried (one or two seeds each) of mushrooms, ijcnn1, codrna, connect4, protein, and phishing at batch 128.
  On phishing at batch 1024 and on shuttle a rounding difference ends by changing one discrete choice (a row kept or not) and the runs separate; shuttle does so after about 60 updates because its first pass amplifies differences by 1000 every 20 to 30 updates.
- Laws, 48 seeds, passes interpolated between checkpoints, mean and standard error, to 1e-6, batch 128: mushrooms 3.20 +- 0.07 numpy, 3.21 +- 0.07 compiled; phishing 3.32 +- 0.02, 3.30 +- 0.02; seismic 3.91 +- 0.02, 3.90 +- 0.02; w8a 6.30 +- 0.02, 6.28 +- 0.02;
  shuttle 3.89 +- 0.03, 3.58 +- 0.04.
- Medians of ten seeds on the harness checkpoints (half a pass apart), ten dense datasets, two batches. To 1e-3: within 1 % on all 20 cells. To 1e-6 with numpy's stream: within 1 % on 17 cells; w8a at 1024 4 % (6.27 numpy, 6.01), sensorless at 128 7 % (8.80, 8.18; means 8.55, 8.24),
  shuttle at 128 14 % (4.37, 3.75). To 1e-6 with the fast generator, other draws: seven cells move by one checkpoint, six down by 4 to 14 % (shuttle at 128 the most), one up by 7 % (seismic at 1024). So the 5 % rule holds on the interpolated means of the six datasets tested with 48 seeds, shuttle excepted (explained below);
  on the coarse medians of ten seeds it fails where the median jumps by one checkpoint.
- The 86 synthetic cells of `r3.py S` (6 seeds): geometric mean of the ratio of counted passes to 1e-6 1.005, 80 cells within 5 %, one cell at 1.67 (`st_60k:ill`, not explained) and one more than 10 % better, one seed more (`st_w8a1k:ill`, 5 of 6 instead of 4).
- **Shuttle.** The harness gives the residual p - 1 of the label's class; adding 1 back loses a probability below 1e-16, whose logarithm becomes log(1e-300) = -691 in the table of ct_adam10. The C code takes log-probabilities from the logits. Imitating the rounding in C gives the numpy figures back
  (1e-3: 1.56 +- 0.03 numpy, 1.54 +- 0.02 imitated, 1.32 +- 0.02 without the defect; 1e-6: 3.89, 3.84, 3.58; batch 128, 48 seeds). A repair of the numpy engine needs the logits from `prob.residuals`.
- Sparse: same trajectory as numpy on rcv1, realsim and a synthetic problem with 4 classes. **With `kappa = 1` and batch 1024 the diagonal shape diverges on rcv1** (gap 13; 0 seeds of 10 reach 1e-3), in numpy as in C: n is 20,242, so a batch is 5 % of the data.

## Arithmetic (multiply-adds)
With c = 1 for two classes and c = K otherwise, D = (K-1) d, r = number of refreshes:
- Adam: 2 c d per row; about 6 c d per update.
- ct: 3 c d per row read; per update D^2 (prediction of the table) + D^2 (the two triangular solves; 2 D^2 in the first pass) + c d^2 (length of the step); d^2/2 per weight paid (one matrix pass = n d^2/2); per refresh D^3/6 (Cholesky) or 2 D^3/3 (tridiagonal form, first pass);
  plus, without multiplications of size d, the work per row on the table and 50 scans of n rows per pass.

## Table 1: seconds, given in milliseconds
Adam: the best, for each target and after the fact, of the selections of `adam_fair` and of ours. numpy columns: the same Adam configuration, ct_adam10, SAGA with its tuned step, seeds 10 to 12; L-BFGS, three repetitions. "-" = the median seed does not reach the gap in 100 passes; nm = not measured.
Three jobs on three machines: mushrooms to connect4 (i7-14700K), w8a and protein (Core Ultra 7 265K), rcv1 and realsim (i7-14700K). Compare inside a line only.

batch 128, gap 1e-3: milliseconds (counted passes)

| dataset | best Adam, compiled | ct, compiled | ct, grow = 1 | SAGA, compiled | Adam numpy | ct numpy | SAGA numpy | L-BFGS numpy | ct / Adam |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 0.696 (3) | 9.43 (1.8) | 7.2 (2.51) | 1.63 (7.5) | 6.95 (3) | 82 (1.79) | 79 (31) | 12.3 | 13.6 |
| phishing | 0.973 (4) | 4.84 (1.9) | 3.57 (1.86) | 1.64 (6.51) | 12.5 (4.51) | 49 (1.89) | 19.5 (7.01) | 19.8 | 5.0 |
| codrna | 0.704 (1.5) | 7.21 (1.87) | 6.97 (1.87) | 2.17 (4) | 18 (1.5) | 157 (1.88) | 51.4 (4.5) | 101 | 10.2 |
| ijcnn1 | 0.914 (2) | 8.37 (1.87) | 7.75 (1.87) | 2.22 (4) | 20.4 (2) | 139 (1.87) | 38.7 (4) | 52.1 | 9.2 |
| shuttle | 8.35 (9) | 27.5 (1.88) | 27.6 (1.82) | 59 (51) | 103 (10) | 188 (1.88) | 1.01e+03 (85) | 355 | 3.3 |
| seismic | 15.5 (5.5) | 43 (1.87) | 49.9 (2.46) | 20.8 (7) | 130 (6) | 308 (1.88) | 169 (7.5) | 324 | 2.8 |
| sensorless | 124 (27) | 1.13e+03 (5.7) | 578 (5.46) | - | 608 (27) | 4.05e+03 (5.7) | - | - | 9.1 |
| connect4 | 14.4 (2.4) | 152 (2.5) | 116 (2.46) | 23.5 (3.5) | 63.6 (2.4) | 661 (2.51) | 87.5 (3.5) | 310 | 10.6 |
| w8a | 32.6 (6) | 308 (3.66) | 187 (3.53) | 311 (50) | 149 (6) | 1.2e+03 (3.66) | 2.62e+03 (97) | 567 | 9.5 |
| protein | 17.9 (6) | 1.16e+03 (5.04) | 519 (4.86) | 20 (6.5) | 70.3 (6.5) | 4.16e+03 (5.04) | 97.4 (9) | 146 | 64.9 |
| rcv1 | 46.6 (5) | 42 (2) | nm | nm | 538 (5) | 353 (2) | 468 (7) | 125 | 0.9 |
| realsim | 59 (3) | 79.9 (2) | nm | nm | 596 (3) | 702 (2) | 937 (7) | 226 | 1.4 |

ct faster than the best Adam: 1, slower: 11; with grow = 1: 1, 11

batch 128, gap 1e-6: milliseconds (counted passes)

| dataset | best Adam, compiled | ct, compiled | ct, grow = 1 | SAGA, compiled | Adam numpy | ct numpy | SAGA numpy | L-BFGS numpy | ct / Adam |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 11.7 (54) | 13 (3.14) | 12.6 (4.56) | 15.4 (63) | 124 (54) | 139 (3.8) | 141 (55) | 30.2 | 1.1 |
| phishing | - | 7.46 (3.77) | 5.47 (3.12) | 12.2 (45) | - | 92.5 (3.76) | 147 (48) | 49.7 | Adam - |
| codrna | 39.5 (93) | 7.21 (1.87) | 6.97 (1.87) | 8.89 (19) | 1.02e+03 (86) | 157 (1.88) | 198 (15) | 156 | 0.2 |
| ijcnn1 | 5.72 (13) | 10.5 (2.49) | 9.88 (2.49) | 5.43 (11) | - | 195 (2.5) | 111 (10) | 68.1 | 1.8 |
| shuttle | - | 50.3 (3.75) | 58.8 (4.32) | - | - | 460 (4.36) | - | - | Adam - |
| seismic | - | 88 (4.37) | 83.7 (4.33) | 68.6 (22) | - | 730 (4.37) | 508 (21) | 976 | Adam - |
| sensorless | - | 1.43e+03 (8.18) | 943 (8.56) | - | - | 5.05e+03 (8.8) | - | - | Adam - |
| connect4 | - | 231 (4.37) | 194 (4.34) | 70.6 (10) | - | 1.02e+03 (4.38) | 279 (10) | 545 | Adam - |
| w8a | - | 448 (6.74) | 346 (7.15) | - | - | 1.77e+03 (6.24) | - | - | Adam - |
| protein | - | 1.56e+03 (8.7) | 916 (8.54) | - | - | 4.79e+03 (8.71) | - | - | Adam - |
| rcv1 | - | 93.2 (4.5) | nm | nm | - | 786 (4.5) | 1.01e+03 (14) | 198 | Adam - |
| realsim | - | 137 (3.5) | nm | nm | - | 1.22e+03 (3.5) | 2.02e+03 (14) | 370 | Adam - |

ct faster than the best Adam: 10, slower: 2; with grow = 1: 10, 2

batch 1024, gap 1e-3: milliseconds (counted passes)

| dataset | best Adam, compiled | ct, compiled | ct, grow = 1 | SAGA, compiled | Adam numpy | ct numpy | SAGA numpy | L-BFGS numpy | ct / Adam |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 4.34 (21) | 8.03 (2.88) | 4.32 (2.04) | 4.78 (19) | 29.2 (22) | 37.1 (2.88) | nm | 12.3 | 1.8 |
| phishing | 2.36 (10) | 5.84 (3.3) | 4.9 (3.2) | 5.28 (20.1) | 13.9 (10) | 36.2 (3.31) | nm | 19.8 | 2.5 |
| codrna | 1.9 (3.01) | 7.83 (1.91) | 7.72 (1.9) | 7.7 (17) | 14.6 (3.01) | 103 (1.91) | nm | 101 | 4.1 |
| ijcnn1 | 1.37 (3) | 9.39 (1.9) | 8.36 (1.89) | 1.9 (3.52) | 12.1 (3) | 87.7 (1.91) | nm | 52.1 | 6.9 |
| shuttle | 31.9 (35) | 38.2 (2.56) | 38.6 (2.86) | 99.7 (81) | 151 (31) | 186 (2.56) | nm | 355 | 1.2 |
| seismic | 17.3 (7) | 48.8 (2.52) | 45.5 (2.48) | 127 (41) | 80.8 (7) | 195 (1.9) | nm | 324 | 2.8 |
| sensorless | 208 (46) | 866 (5.73) | 456 (6.15) | - | - | 3.38e+03 (5.72) | nm | - | 4.2 |
| connect4 | 18.2 (3) | 126 (2.52) | 86.1 (2.48) | 30.5 (5) | 52.1 (3) | 544 (2.52) | nm | 310 | 6.9 |
| w8a | 79.4 (11) | 281 (3.69) | 149 (3.56) | 493 (63) | 226 (11) | 1.09e+03 (3.72) | nm | 567 | 3.5 |
| protein | 42.4 (12) | 920 (5.12) | 373 (5.02) | 48.1 (13) | 122 (12) | 3.39e+03 (5.13) | nm | 146 | 21.7 |
| rcv1 | 24.6 (6.51) | - | nm | nm | 120 (6.51) | - | nm | 125 | ct - |
| realsim | 42.6 (4) | 50.1 (2.5) | nm | nm | 160 (4) | 200 (2.51) | nm | 226 | 1.2 |

ct faster than the best Adam: 0, slower: 12; with grow = 1: 1, 11

batch 1024, gap 1e-6: milliseconds (counted passes)

| dataset | best Adam, compiled | ct, compiled | ct, grow = 1 | SAGA, compiled | Adam numpy | ct numpy | SAGA numpy | L-BFGS numpy | ct / Adam |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | - | 16.8 (7.49) | 13 (6.89) | 21.5 (85.1) | - | 75.2 (6.9) | nm | 30.2 | Adam - |
| phishing | - | 8.32 (5.71) | 7.16 (5.64) | - | - | 58.8 (5.7) | nm | 49.7 | Adam - |
| codrna | - | 11.9 (3.14) | 11.9 (3.14) | 42.8 (92) | - | 146 (2.53) | nm | 156 | Adam - |
| ijcnn1 | 10.2 (23) | 11.5 (2.53) | 10.5 (2.52) | 5.42 (11) | 91.4 (23) | 124 (2.53) | nm | 68.1 | 1.1 |
| shuttle | - | 69.4 (5.08) | 77.3 (5.54) | - | - | 389 (5.08) | nm | - | Adam - |
| seismic | - | 79.4 (4.4) | 75.7 (4.35) | - | - | 510 (5.01) | nm | 976 | Adam - |
| sensorless | - | 1.11e+03 (8.85) | 647 (8.64) | - | - | 4.1e+03 (8.86) | nm | - | Adam - |
| connect4 | - | 186 (4.39) | 149 (4.36) | 99 (15) | - | 822 (4.4) | nm | 545 | Adam - |
| w8a | - | 362 (6.27) | 235 (6.15) | - | - | 1.55e+03 (6.83) | nm | - | Adam - |
| protein | - | 1.26e+03 (8.91) | 718 (8.82) | - | - | 4e+03 (8.99) | nm | - | Adam - |
| rcv1 | - | - | nm | nm | - | - | nm | 198 | Adam - |
| realsim | - | 106 (5.5) | nm | nm | - | 423 (5.51) | nm | 370 | Adam - |

ct faster than the best Adam: 10, slower: 1; with grow = 1: 10, 1

## Table 2: counted passes, median over seeds 10 to 19 (seeds that reach the gap), Adam selected on seeds 0 and 1
Best of the six selections (three schedules, two targets), one permutation per pass. realsim at 1024 was tuned after this job.

| dataset | b | Adam 1e-3 (schedule) | ct 1e-3 | Adam 1e-6 | ct 1e-6 |
|---|---|---|---|---|---|
| mushrooms | 128 | 3.00 (exp, 10/10) | 1.79 (10/10) | 45.00 (6/10) | 3.15 (10/10) |
| mushrooms | 1024 | 21.00 (cos, 10/10) | 2.92 (10/10) | - (0/10) | 7.22 (10/10) |
| phishing | 128 | 4.00 (exp, 10/10) | 1.90 (10/10) | - (0/10) | 3.77 (10/10) |
| phishing | 1024 | 9.50 (exp, 10/10) | 3.30 (10/10) | - (0/10) | 5.71 (10/10) |
| codrna | 128 | 1.50 (cos, 10/10) | 1.87 (10/10) | 96.00 (6/10) | 1.87 (10/10) |
| codrna | 1024 | 7.02 (cos, 10/10) | 1.90 (10/10) | - (3/10) | 3.14 (10/10) |
| ijcnn1 | 128 | 2.00 (cos, 10/10) | 1.87 (10/10) | 14.00 (9/10) | 2.50 (10/10) |
| ijcnn1 | 1024 | 3.00 (cos, 10/10) | 1.90 (10/10) | 23.00 (10/10) | 2.53 (10/10) |
| shuttle | 128 | 9.00 (cos, 10/10) | 1.88 (10/10) | - (0/10) | 3.74 (10/10) |
| shuttle | 1024 | 34.50 (exp, 10/10) | 2.56 (10/10) | - (0/10) | 5.07 (10/10) |
| seismic | 128 | 6.00 (cos, 10/10) | 1.87 (10/10) | - (0/10) | 4.37 (10/10) |
| seismic | 1024 | 7.00 (cos, 9/10) | 2.52 (10/10) | - (0/10) | 4.40 (10/10) |
| connect4 | 128 | 2.25 (exp, 10/10) | 2.50 (10/10) | - (0/10) | 4.37 (10/10) |
| connect4 | 1024 | 3.00 (exp, 10/10) | 2.53 (10/10) | - (0/10) | 4.40 (10/10) |
| w8a | 128 | 6.00 (exp, 10/10) | 3.66 (10/10) | - (0/10) | 6.74 (10/10) |
| w8a | 1024 | 10.50 (cos, 10/10) | 3.70 (10/10) | - (0/10) | 6.27 (10/10) |
| protein | 128 | 6.00 (exp, 10/10) | 5.04 (10/10) | - (0/10) | 8.71 (10/10) |
| protein | 1024 | 12.00 (exp, 10/10) | 5.12 (10/10) | - (0/10) | 8.92 (10/10) |
| sensorless | 128 | 27.00 (cos, 10/10) | 5.69 (10/10) | - (0/10) | 8.18 (10/10) |
| sensorless | 1024 | 47.50 (cos, 7/10) | 5.73 (10/10) | - (0/10) | 8.85 (10/10) |
| rcv1 | 128 | 4.00 (exp, 10/10) | 2.00 (10/10) | - (0/10) | 4.50 (10/10) |
| rcv1 | 1024 | 6.51 (exp, 10/10) | - (0/10) | - (0/10) | - (0/10) |
| realsim | 128 | 3.00 (exp, 10/10) | 2.00 (10/10) | - (0/10) | 3.50 (10/10) |

## Table 3: time per pass, break-even ratio
| dataset | b | Adam ms per pass | ct ms per gradient pass (all included) | grow = 1 | break-even ratio of passes | grow = 1 | us per update Adam | ct |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 128 | 0.22 | 5.05 | 3.44 | 23.4 | 15.9 | 3.4 | 70 |
| mushrooms | 1024 | 0.20 | 3.06 | 2.55 | 14.9 | 12.5 | 25.6 | 323 |
| phishing | 128 | 0.24 | 2.48 | 2.13 | 10.1 | 8.7 | 2.8 | 28 |
| phishing | 1024 | 0.23 | 1.81 | 1.6 | 7.9 | 7.0 | 20.8 | 154 |
| codrna | 128 | 0.46 | 4.8 | 4.65 | 10.4 | 10.1 | 1.0 | 10 |
| codrna | 1024 | 0.60 | 4.84 | 4.77 | 8.0 | 7.9 | 10.3 | 82 |
| ijcnn1 | 128 | 0.46 | 5.24 | 4.95 | 11.4 | 10.7 | 1.2 | 13 |
| ijcnn1 | 1024 | 0.46 | 5.75 | 5.17 | 12.5 | 11.3 | 9.4 | 113 |
| shuttle | 128 | 0.92 | 16.8 | 16.9 | 18.2 | 18.3 | 2.7 | 44 |
| shuttle | 1024 | 0.91 | 17.3 | 17.2 | 19.0 | 18.9 | 21.2 | 360 |
| seismic | 128 | 2.69 | 25.3 | 23.9 | 9.4 | 8.9 | 4.4 | 38 |
| seismic | 1024 | 2.48 | 22.6 | 21.6 | 9.1 | 8.7 | 32.3 | 268 |
| sensorless | 128 | 4.59 | 220 | 135 | 47.9 | 29.4 | 10.0 | 406 |
| sensorless | 1024 | 4.40 | 158 | 92.7 | 35.9 | 21.1 | 75.9 | 2332 |
| connect4 | 128 | 5.98 | 66 | 55.6 | 11.0 | 9.3 | 11.3 | 116 |
| connect4 | 1024 | 5.96 | 53 | 42.5 | 8.9 | 7.1 | 90.3 | 743 |
| w8a | 128 | 5.40 | 75.3 | 53.8 | 13.9 | 10.0 | 13.9 | 164 |
| w8a | 1024 | 7.23 | 65.6 | 42.7 | 9.1 | 5.9 | 147.6 | 1148 |
| protein | 128 | 2.97 | 345 | 203 | 116.2 | 68.3 | 21.4 | 2344 |
| protein | 1024 | 3.65 | 281 | 159 | 77.2 | 43.6 | 202.6 | 13845 |
| rcv1 | 128 | 9.29 | 20.7 | 20.7 | 2.2 | 2.2 | 58.5 | 130 |
| rcv1 | 1024 | 3.73 | 8.02 | 8.02 | 2.2 | 2.2 | 186.4 | 383 |
| realsim | 128 | 19.63 | 39.1 | 39.1 | 2.0 | 2.0 | 34.7 | 69 |
| realsim | 1024 | 10.53 | 19.3 | 19.3 | 1.8 | 1.8 | 148.4 | 270 |
(rcv1 at 1024: ct diverges there; its time per pass is still measured.)

## Table 4: one update as a function of d and K (Gaussian features, n = 20,000, 4 gradient passes, ridge 1/n, i7-14700K, median of 5 seeds)
Madd: million multiply-adds per gradient pass by the formulas above.

| K | d | D | b | us per update: Adam | SAGA | ct | ct, grow = 1 | break-even | grow = 1 | Madd Adam | Madd ct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 8 | 8 | 128 | 1.155 | 1.985 | 9.286 | 9.407 | 8.2 | 8.3 | 0.328 | 0.6749 |
| 2 | 8 | 8 | 1024 | 9.057 | 15.19 | 72.26 | 71.14 | 8.2 | 8.1 | 0.321 | 0.6577 |
| 2 | 32 | 32 | 128 | 1.788 | 2.563 | 13.35 | 13.43 | 7.5 | 7.6 | 1.31 | 5.221 |
| 2 | 32 | 32 | 1024 | 14.33 | 20.71 | 88.35 | 87.95 | 6.2 | 6.2 | 1.28 | 4.946 |
| 2 | 128 | 128 | 128 | 5.846 | 7.422 | 55.48 | 48.6 | 9.5 | 8.3 | 5.24 | 73.7 |
| 2 | 128 | 128 | 1024 | 35.02 | 47.1 | 412.9 | 312.9 | 12.0 | 9.1 | 5.13 | 69.48 |
| 2 | 512 | 512 | 128 | 21.47 | 30.09 | 1260 | 858.3 | 59.5 | 40.3 | 21 | 2353 |
| 2 | 512 | 512 | 1024 | 180.9 | 232.8 | 9265 | 5769 | 52.5 | 33.4 | 20.5 | 2300 |
| 3 | 8 | 16 | 128 | 1.421 | 2.528 | 18.93 | 18.28 | 13.6 | 13.2 | 0.983 | 1.748 |
| 3 | 8 | 16 | 1024 | 11.2 | 21.36 | 144.8 | 141.4 | 13.4 | 13.1 | 0.963 | 1.658 |
| 3 | 32 | 64 | 128 | 2.122 | 3.474 | 26.81 | 25.49 | 12.7 | 12.1 | 3.93 | 12.09 |
| 3 | 32 | 64 | 1024 | 16.89 | 28.09 | 190.6 | 177.5 | 11.5 | 10.7 | 3.85 | 10.77 |
| 3 | 128 | 256 | 128 | 6.937 | 9.44 | 185.1 | 136.5 | 26.8 | 19.8 | 15.7 | 241.3 |
| 3 | 128 | 256 | 1024 | 54.44 | 78.34 | 1236 | 731.8 | 23.8 | 14.5 | 15.4 | 224.5 |
| 3 | 512 | 1024 | 128 | 28.34 | 39.68 | 7227 | 3819 | 263.5 | 140.0 | 62.9 | 12690 |
| 3 | 512 | 1024 | 1024 | 261.7 | 333.6 | 49610 | 24120 | 203.8 | 99.7 | 61.6 | 11950 |
| 5 | 8 | 32 | 128 | 2.003 | 3.405 | 32.92 | 32.25 | 16.8 | 16.5 | 1.64 | 3.197 |
| 5 | 8 | 32 | 1024 | 16.17 | 29.44 | 251.6 | 232.9 | 16.1 | 15.0 | 1.6 | 2.881 |
| 5 | 32 | 128 | 128 | 3.189 | 4.831 | 59.33 | 51.37 | 18.8 | 16.3 | 6.55 | 34.43 |
| 5 | 32 | 128 | 1024 | 24.03 | 39.91 | 409 | 326.9 | 17.8 | 14.3 | 6.42 | 30.47 |
| 5 | 128 | 512 | 128 | 10.94 | 14.01 | 917.3 | 493.7 | 84.9 | 45.8 | 26.2 | 1365 |
| 5 | 128 | 512 | 1024 | 84.9 | 116.8 | 6056 | 2716 | 78.1 | 35.7 | 25.7 | 1315 |
| 10 | 8 | 72 | 128 | 3.456 | 5.545 | 100.2 | 99.92 | 29.7 | 29.6 | 3.27 | 9.591 |
| 10 | 8 | 72 | 1024 | 27.02 | 47.44 | 780.4 | 800.7 | 30.2 | 30.9 | 3.21 | 8.23 |
| 10 | 32 | 288 | 128 | 5.387 | 8.183 | 285.3 | 221 | 53.9 | 41.9 | 13.1 | 246 |
| 10 | 32 | 288 | 1024 | 40.82 | 67.19 | 1969 | 1294 | 52.2 | 34.9 | 12.8 | 234.9 |

## Other constants tried (work/sweep_cc.py; 10 dense datasets, 8 seeds, interpolated passes, geometric means of the ratio to ct_adam10; seconds side by side, indicative)
Batches 128 and 1024 together:

| change | passes 1e-3 | seconds 1e-3 | passes 1e-6 | seconds 1e-6 | worst passes 1e-6 |
|---|---|---|---|---|---|
| grow 0.5 | 0.99 | 0.80 | 1.00 | 0.87 | 1.26 |
| grow 1 | 0.99 | 0.77 | 1.00 | 0.87 | 1.25 |
| grow 2 | 1.01 | 0.74 | 1.03 | 0.86 | 1.49 |
| ramp 0 (p = 1 from the start, Cholesky only) | 1.10 | 0.86 | 1.05 | 0.89 | 1.37 |
| ramp 0 and grow 0.5 | 1.11 | 0.81 | 1.07 | 0.86 | 1.64 |
| late 10 (10 refreshes per pass after the first) | 1.00 | 1.00 | 1.00 | 0.98 | 1.04 |
| check 20 (instead of 50 scans per pass) | 1.01 | 0.98 | 1.02 | 0.96 | 1.20 |
| refresh 10 | 1.01 | 0.88 | 1.01 | 0.88 | 1.11 |
| long 0 (no re-reading of long rows) | 1.09 | 0.97 | 1.04 | 0.90 | 1.36 |

Batch, with grow 1 and check 20, against batch 128 with the constants of ct_adam10: seconds to 1e-6 0.87 (128), 0.84 (256), 0.86 (512), 0.92 (1024), 1.07 (2048), 1.29 (4096); passes 1.03, 1.04, 1.09, 1.19, 1.51, 1.89.
In geometric mean a batch above 128 therefore gains nothing beyond noise in compiled code. By size it does: timed alone (table 1), batch 1024 is 19 to 22 % faster than 128 to 1e-6 on connect4, w8a, protein and sensorless, 10 % on seismic, and slower on phishing, mushrooms, codrna, ijcnn1 and shuttle.

## Not checked
- The wide shape is not compiled. Ridge 1e-2/n was timed for no dataset; `cc_ct` was only run on the synthetic cells at that ridge. L-BFGS is numpy (its products with the data are BLAS); its compiled time would be somewhat lower. SAGA is compiled for dense data only.
- Seconds: one machine per job, seeds 10 to 14. Adam's best configuration is chosen after the fact, in its favour; beta1, beta2, eps at their defaults; batches 128 and 1024 only for Adam (a smaller one could be faster at 1e-3).
- ct at small d could probably be made somewhat faster (the scans and the per-row work are not blocked further); we do not expect the factor 3 to 10 that is missing at 1e-3.
- The time-out of two tuning jobs (dense datasets, mnist) lost no figure quoted here; mnist has a small grid only. `grow` was not run on the stage B datasets, nor on the wide shape.

## Files (private copy `r3_compiled`)
`adam/bench/methods/`: `_cc.c`, `_cc_sparse.c`, `_cc.py`, `cc_ct.py`, `cc_adam.py`. `work/`: `check_cc.py`, `check10.py`, `law_cc.py`, `trace_cc.py`, `check_sp.py` (comparison with numpy); `tune_cc.py`, `tuned_cc.json`, `confirm_cc.py` (Adam);
`time_cc.py`, `time_cc2.py`, `time_A.json`, `time_B.json`, `time_C.json`, `tables_cc.py`, `mnist_cc.py` (seconds); `micro_cc.py`, `profile_cc.py`, `sweep_cc.py`, `sumS.py`, `r3_cc_ct_base.json`, `r3_cc_ct_grow05.json`, `r3_cc_ct_grow1.json`.
