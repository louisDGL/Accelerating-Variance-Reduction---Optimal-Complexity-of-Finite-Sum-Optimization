# Ablations and constants of the row method (GRIT, rules R2; and its first version, rules R1)

## Overview
Every ingredient of the final rules R2 was removed or replaced, one at a time, and every constant halved and doubled, on 91 problems (59 data sets or subsamples, 32 of them with two ridges) with ten seeds. **No variant beats R2 by more than 3 % on two groups of
problems without a loss of more than 3 % elsewhere.** Five sentences:
1. **What makes the method** is, in this order, the table of the residuals (without it 1e-6 is reached by 3 % of the runs on SMALL and 6 % on BIG, and 1e-3 costs 8.1 and 2.9 times the reads), visits that follow the square root of the curvature (one visit each: x 8.4 and x 12 at
   1e-6), implicit row steps (the best explicit version, constant step and capped rows: x 6.3 and x 4.7, 48 % and 61 % of the runs arrive; without a cap 6 %), and the mean curvature of the rows in place of the largest one (x 4.7 and x 3.9).
2. **What makes it fast at high precision** is random permutations (independent draws: x 1.8 to 1.9 at 1e-6), the fitted own step (x 1.2 to 1.3) and the growth of the step, whose gain is moderate with the ridge 1/n (the best constant step, chosen afterwards for each group, 8/3 and 2/3
   of 1/Lbar, still costs x 1.16 at 1e-6 on SMALL and on BIG) and larger with the ridge 1e-2/n (x 1.45 at best, 79 % of the runs arrive instead of 94 %); on HARD a constant step 2/3 is as good (x .92).
3. **What is needed on some data only**: the average (x 1.7 at 1e-2 and x 1.5 at 1e-6 on the full sets, x 1.05 to 1.13 on the small ones), the column scales (nothing on natural data, where removing them even saves 4 to 6 % at 1e-6 on the small sets; without them 40 % of the
   runs fail on HARD), the mean direction (5 to 15 %, and 55 % on HARD), the distance-over-gradients first pass (x 1.4 at 1e-2 on the full sets, 3 to 7 % on the small ones).
4. **What does not matter**: within 3 % in every group, the 64 rows, the 200 virtual rows, the 4 of the ridge in the scales, the largest number of visits, the exact form of the fitted step, the ridge used in the limit; within 6 %, one drift per 1 to 16 visits, the 1/16 of the mean direction,
   the first block step, the conversion of the sum at a renewal; within 10 %, the window and the constant 3 of the average, the floor of the visits, the limit of the step.
5. **The two constants that count** are kappa = 1 (doubled: x 1.5 at 1e-2 on BIG; halved: x 1.15 on SMALL and ILL) and the growth 1/3 (halved: 11 to 20 % on SMALL and ILL; doubled: 6 to 35 % at 1e-6), and both are well placed: each move is a loss of more than 10 % somewhere.

**Published relatives** (Section 3), run row by row under the same accounting, each with its best constant chosen for each problem and each precision on separate seeds: Point-SAGA needs 1.5 / 2.0 / 3.6 times the reads of R2 on SMALL and 1.5 / 2.2 / 4.6 on BIG, and 1.1 / 1.5 / 2.7 and 1.3 / 1.7 / 3.7 when it is also given random
permutations; its best constant goes from 1/64 to 512 times the published step from one problem to the other, whereas R2 has no constant to tune. SAGA, SVRG and implicit SGD with the distance-over-gradients step alone seldom reach 1e-6 within the budget (0 to 47 % of the runs).

## How to read the tables
- Version: R2 is the reference code psa_final of 25 December, 18:02 (random permutations in every pass). Changes of the loops made after that hour (evenly spaced order of the visits, psa_r5) are NOT in these tables.
- Problems: SMALL = 32 random subsamples (500 to 4,000 rows) of opened data sets, ridge 1/n; ILL = the same with the ridge 1e-2/n; BIG = 17 full opened sets, ridge 1/n; HARD = ten synthetic problems with badly scaled, shifted or heavy-tailed columns. All are DEVELOPMENT data: the
  rules were chosen on them. Seeds 0 to 9 (relatives on BIG: 0 to 4). Budget 40 reads of the data, 60 on ILL.
- Figures: reads to a relative gap of 1e-2 / 1e-3 / 1e-6 divided by those of the base; median over the seeds, then geometric mean over the problems; "not reached" counts as 200 reads, so that large ratios depend on this convention. In brackets: share of the runs that
  reach 1e-6 (R2: 100 % on SMALL, BIG and HARD, 94 % on ILL). MEASURED, double precision; reads, not seconds.
- "wins": problems with fewer reads than the Adam tuned for each problem and precision, at the three gaps (of 32 on SMALL, of 17 on BIG). R2 itself: 30/31/32 and 10/15/17, reads x .53 / .21 / .05 and .57 / .34 / .04 of those of Adam. On BIG at 1e-2, four of the seven
  losses are by at most .02 read and the three others by .04 to .25 read, one step of the grid of measure: these tables cannot tell them from ties.
- Standard error of a mean ratio near 1: 1 to 3 %, more on HARD (each value is in ablation.json, `se_percent`). Differences below 3 % are not decided by these tables; with some 60 variants and 12 columns a few values near .95 are expected by chance.
- Budget and convention: a run that would reach 1e-6 after 40 reads counts as "not reached".

## Definitions that are not obvious
- No table: r_i = 0 and J = 0 at every step, implicit steps, the step "distance over gradients" of the first pass goes on in all the passes (it decreases like one over the square root of the number of visits), same visits, metric and average.
- Explicit: r_i+ = p(W x_i) - e_y; "own step at most 1/L_max,i": the step of the row is cut at 1/(|x_i|_P^2 / 2), which leaves the solution a fixed point.
- Constant step c: eta = c / Lbar from pass 2 on (first pass and limit unchanged). Growth like sqrt(T): the same step as R2 in pass 2, then proportional to sqrt(T).
- Independent draws: visits drawn with probabilities v_i / sum v, own step eta / v_i. "Every pass": the first pass also draws its rows with replacement.
- Rows of a block at the same point: the block step of R1. Drift once per b visits: blocks of b.
- Relatives: uniform independent draws, one row at a time, raw metric, last iterate; the table starts at zero without the first full gradient (a gift of one read); the ridge is taken implicitly. Published steps: Point-SAGA sqrt((n-1)^2 + 4 n L/lam)/(2 L n) - (1 - 1/n)/(2 L), SAGA 1/(3 L),
  L = max_i |x_i|^2 / 2 + lam. SVRG: epochs of n or 2n row steps after a full gradient (one read), residuals of the reference point kept, step tuned as a multiple of 1/L. Implicit SGD: no table, step kappa x distance / sqrt(sum of squared row gradients), kappa tuned. Grids: factors of 2,
  lengthened up to three times where the best constant was at an end (on three full sets the best Point-SAGA step is still the smallest one tried, 1/64); three tuning seeds (two on BIG), none of them used in the tables.
- The averaged iterate was not tried for the relatives with a table.

## What the tables of R1 were used for (Sections 4 and 5)
They were made first. They showed that a longer first step, a smaller floor and J at half weight in the first pass each save 3 to 10 % on SMALL, ILL and HARD; on the full sets J in the first pass costs 11 % at 1e-2 (2.5 times the reads on one set). On the corrected R1 the best compromise is
the first step 1/2 with the floor 1/4 (.97 / .97 / .96 over the four groups, worst problem x 1.06 at 1e-3), which R2 has; J at half weight is better on average (.94 / .91 / .94) but not safe. Halving the accelerated limit gains nothing. These changes were chosen on the data on which they are measured.

## 1. The final rules R2: each ingredient removed or replaced, one at a time

| variant | SMALL | wins | BIG | wins | ILL | HARD |
|---|---|---|---|---|---|---|
| R2 | 1.00 / 1.00 / 1.00 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.00 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 1.00 / 1.00 / 1.00 (100 %) |
| no table: residuals forgotten, step of the first pass continued | 1.89 / 8.14 / 22 (3 %) | 19/14/1 | 1.11 / 2.86 / 32 (6 %) | 8/9/1 | 2.88 / 9.03 / 10 (1 %) | 2.62 / 13 / 29 (0 %) |
| explicit row steps, no cap | 25 / 43 / 19 (6 %) | 9/2/2 | 13 / 16 / 30 (6 %) | 9/6/1 | 20 / 32 / 10 (0 %) | 5.62 / 7.92 / 14 (20 %) |
| explicit row steps, own step at most 1/L_max,i | 3.53 / 20 / 17 (9 %) | 20/8/3 | 2.45 / 4.06 / 7.42 (47 %) | 10/11/8 | 8.92 / 14 / 9.68 (3 %) | 3.78 / 3.70 / 7.19 (40 %) |
| explicit, constant step 1/4, own step at most 1/L_max,i | 1.86 / 3.54 / 6.34 (48 %) | 21/24/15 | 1.87 / 2.53 / 4.68 (61 %) | 10/12/10 | 2.99 / 5.16 / 6.35 (16 %) | 3.80 / 3.58 / 2.93 (70 %) |
| explicit, constant step 1/2, own step at most 1/L_max,i | 1.84 / 9.10 / 9.99 (30 %) | 22/16/9 | 2.45 / 4.12 / 4.63 (59 %) | 10/11/10 | 4.80 / 8.66 / 7.03 (12 %) | 3.86 / 3.69 / 3.96 (60 %) |
| constant step 1/3 from pass 2 | 1.28 / 1.53 / 2.68 (76 %) | 25/30/24 | 1.02 / 1.06 / 1.30 (94 %) | 10/15/16 | 1.75 / 2.42 / 3.84 (35 %) | 0.98 / 0.99 / 1.04 (100 %) |
| constant step 2/3 from pass 2 | 1.05 / 1.12 / 1.70 (86 %) | 29/31/27 | 1.01 / 1.01 / 1.16 (94 %) | 10/15/16 | 1.23 / 1.82 / 2.88 (48 %) | 1.00 / 1.01 / 0.92 (100 %) |
| constant step 4/3 from pass 2 | 1.00 / 1.03 / 1.23 (94 %) | 29/31/30 | 1.01 / 1.06 / 1.23 (94 %) | 10/15/16 | 1.06 / 1.26 / 1.94 (64 %) | 1.05 / 1.09 / 0.98 (100 %) |
| growth like sqrt(T) | 1.03 / 1.03 / 1.13 (97 %) | 30/31/31 | 1.00 / 1.00 / 1.08 (94 %) | 10/15/16 | 1.09 / 1.19 / 1.62 (72 %) | 0.99 / 0.96 / 0.91 (100 %) |
| no limit at the accelerated step | 1.00 / 1.00 / 1.04 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.05 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 0.99 / 0.98 / 1.12 (100 %) |
| own step not fitted (theta = 1) | 1.05 / 1.10 / 1.21 (100 %) | 29/32/32 | 0.99 / 1.08 / 1.27 (100 %) | 10/15/17 | 1.05 / 1.10 / 1.14 (93 %) | 1.11 / 1.22 / 1.34 (99 %) |
| own step fitted by the exponential formula | 1.00 / 1.00 / 1.01 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.01 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 1.01 / 1.00 / 1.00 (100 %) |
| one visit each | 1.14 / 2.02 / 8.43 (49 %) | 27/29/16 | 1.24 / 2.23 / 12 (51 %) | 9/11/7 | 1.24 / 2.36 / 9.01 (9 %) | 2.73 / 2.72 / 4.86 (59 %) |
| visits in proportion to L_i | 0.98 / 1.09 / 2.79 (82 %) | 30/32/26 | 0.98 / 1.02 / 2.38 (94 %) | 10/15/16 | 1.03 / 1.17 / 2.33 (71 %) | 1.11 / 1.38 / 3.59 (71 %) |
| visits in proportion to 1 + step L_i | 0.98 / 0.97 / 1.17 (98 %) | 30/32/31 | 0.98 / 1.01 / 1.07 (100 %) | 10/15/17 | 1.00 / 1.07 / 1.31 (84 %) | 0.99 / 0.97 / 1.06 (100 %) |
| no average (last iterate) | 1.05 / 1.12 / 1.13 (100 %) | 30/31/32 | 1.69 / 1.43 / 1.49 (100 %) | 6/12/17 | 1.08 / 1.11 / 1.08 (93 %) | 1.07 / 1.23 / 1.28 (97 %) |
| no column scales | 1.01 / 0.99 / 0.96 (100 %) | 30/31/32 | 1.01 / 1.01 / 0.99 (100 %) | 10/15/17 | 1.01 / 0.99 / 0.94 (97 %) | 4.50 / 4.04 / 3.39 (60 %) |
| no mean direction | 1.11 / 1.09 / 1.08 (100 %) | 29/31/32 | 1.14 / 1.05 / 1.08 (100 %) | 9/15/17 | 1.15 / 1.12 / 1.12 (91 %) | 1.54 / 1.57 / 1.54 (100 %) |
| no metric at all | 1.14 / 1.08 / 1.02 (100 %) | 29/31/32 | 1.12 / 1.06 / 1.06 (100 %) | 9/15/17 | 1.15 / 1.11 / 1.10 (91 %) | 8.94 / 7.87 / 5.05 (60 %) |
| independent draws from pass 2 | 1.12 / 1.35 / 1.86 (96 %) | 29/31/31 | 1.01 / 1.10 / 1.80 (100 %) | 10/15/17 | 1.14 / 1.20 / 1.44 (90 %) | 1.19 / 1.31 / 2.23 (100 %) |
| independent draws in every pass | 1.40 / 1.57 / 2.06 (95 %) | 25/31/30 | 1.10 / 1.31 / 2.09 (100 %) | 9/13/17 | 1.32 / 1.38 / 1.46 (91 %) | 1.55 / 2.07 / 3.53 (87 %) |
| first pass: constant step 1/(3 Lbar) | 1.06 / 1.03 / 1.03 (100 %) | 29/31/32 | 1.44 / 1.23 / 1.23 (100 %) | 8/13/17 | 1.07 / 1.03 / 1.01 (94 %) | 1.05 / 1.10 / 1.14 (100 %) |
| first pass: J in the drift | 1.08 / 1.06 / 1.08 (100 %) | 28/31/32 | 1.18 / 1.10 / 1.10 (100 %) | 8/14/17 | 1.01 / 1.00 / 1.00 (94 %) | 0.93 / 0.99 / 1.02 (100 %) |
| max L_i in place of the mean | 2.00 / 2.64 / 4.68 (65 %) | 11/25/20 | 1.36 / 2.36 / 3.88 (71 %) | 7/10/12 | 2.55 / 3.62 / 4.17 (42 %) | 1.40 / 1.75 / 2.40 (81 %) |
| rows of a block at the same point, damped by the measured overlap | 1.02 / 1.00 / 1.04 (100 %) | 30/31/32 | 1.02 / 1.01 / 1.04 (100 %) | 10/15/17 | 1.01 / 1.01 / 1.12 (88 %) | 1.02 / 0.97 / 1.04 (100 %) |
| rows of a block at the same point, not damped | 1.00 / 1.00 / 1.07 (99 %) | 30/31/32 | 1.01 / 1.01 / 1.04 (100 %) | 10/15/17 | 1.21 / 1.29 / 1.66 (73 %) | 1.01 / 1.00 / 1.04 (98 %) |
| drift once per 1 visit | 0.99 / 0.99 / 1.00 (100 %) | 30/31/32 | 1.02 / 1.01 / 1.01 (100 %) | 10/15/17 | 1.00 / 1.00 / 0.99 (94 %) | 1.00 / 0.95 / 0.98 (100 %) |
| drift once per 4 visits | 0.99 / 1.00 / 1.00 (100 %) | 30/31/32 | 1.01 / 1.01 / 1.01 (100 %) | 10/15/17 | 1.00 / 0.99 / 1.00 (94 %) | 0.98 / 0.95 / 0.99 (100 %) |
| drift once per 16 visits | 0.99 / 0.99 / 1.01 (100 %) | 30/31/32 | 1.04 / 1.00 / 1.01 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 0.98 / 1.03 / 1.04 (100 %) |
| drift once per 32 visits | 1.00 / 1.00 / 1.01 (100 %) | 30/31/32 | 1.02 / 1.01 / 1.04 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.01 (94 %) | 1.02 / 1.09 / 1.18 (100 %) |
| drift once per 64 visits | 1.02 / 1.01 / 1.03 (100 %) | 30/31/32 | 1.03 / 1.03 / 1.05 (100 %) | 11/15/17 | 1.01 / 1.01 / 1.13 (92 %) | 1.13 / 1.19 / 1.49 (89 %) |
| first step 1/4 (R1) | 1.03 / 1.01 / 1.01 (100 %) | 30/31/32 | 0.98 / 1.02 / 1.00 (100 %) | 11/15/17 | 1.02 / 1.02 / 1.00 (94 %) | 1.01 / 1.00 / 0.99 (100 %) |
| floor 1/2 (R1) | 1.00 / 1.00 / 1.03 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.05 (100 %) | 10/15/17 | 1.01 / 1.03 / 1.08 (93 %) | 1.01 / 0.98 / 1.06 (100 %) |
| ridge of the limit from the mean scale (R1) | 1.00 / 1.00 / 1.01 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.00 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 0.99 / 0.99 / 1.00 (100 %) |
| sum of the step rule not converted (R1) | 1.00 / 0.99 / 1.00 (100 %) | 30/31/32 | 1.04 / 1.01 / 1.00 (100 %) | 9/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 1.01 / 1.00 / 1.00 (100 %) |
| slope 1/4 (R1) | 1.03 / 1.03 / 1.01 (100 %) | 30/31/32 | 1.01 / 1.01 / 0.97 (100 %) | 10/15/17 | 1.06 / 1.06 / 1.02 (94 %) | 0.99 / 0.97 / 0.93 (100 %) |
| all seven back: corrected R1 | 1.16 / 1.20 / 1.32 (100 %) | 29/31/32 | 1.00 / 1.12 / 1.28 (100 %) | 11/14/17 | 1.19 / 1.27 / 1.45 (84 %) | 1.19 / 1.26 / 1.38 (97 %) |
| constant step 8/3 from pass 2 | 1.05 / 1.08 / 1.16 (97 %) | 28/31/31 | 1.02 / 1.13 / 1.38 (94 %) | 9/15/16 | 1.02 / 1.08 / 1.49 (70 %) | 1.13 / 1.29 / 1.22 (100 %) |
| constant step 16/3 from pass 2 | 1.14 / 1.17 / 1.19 (100 %) | 26/31/32 | 1.03 / 1.17 / 1.33 (100 %) | 9/14/17 | 1.16 / 1.20 / 1.45 (79 %) | 1.27 / 1.56 / 1.50 (100 %) |
| constant step 32/3 from pass 2 | 1.21 / 1.25 / 1.27 (100 %) | 25/31/32 | 1.05 / 1.20 / 1.49 (96 %) | 9/14/16 | 1.55 / 1.60 / 1.76 (82 %) | 1.51 / 1.92 / 2.23 (90 %) |

## 2. The final rules R2: every constant halved and doubled

| variant | SMALL | wins | BIG | wins | ILL | HARD |
|---|---|---|---|---|---|---|
| slope 1/3 halved | 1.11 / 1.11 / 1.12 (97 %) | 29/32/31 | 1.02 / 1.05 / 1.08 (94 %) | 10/15/16 | 1.17 / 1.20 / 1.16 (88 %) | 0.97 / 0.97 / 0.89 (100 %) |
| slope 1/3 doubled | 0.96 / 1.02 / 1.09 (100 %) | 30/31/32 | 1.00 / 1.02 / 1.15 (100 %) | 10/15/17 | 0.89 / 0.96 / 1.06 (94 %) | 1.04 / 1.09 / 1.35 (100 %) |
| kappa 1 halved | 1.15 / 1.08 / 1.03 (100 %) | 29/31/32 | 1.01 / 1.00 / 0.97 (100 %) | 11/16/17 | 1.14 / 1.09 / 1.01 (94 %) | 1.04 / 1.02 / 1.04 (98 %) |
| kappa 1 doubled | 1.03 / 1.01 / 1.04 (100 %) | 30/31/32 | 1.48 / 1.18 / 1.21 (100 %) | 6/14/17 | 1.01 / 1.00 / 1.00 (93 %) | 1.00 / 1.00 / 1.05 (100 %) |
| window .3 halved | 1.01 / 1.01 / 1.03 (100 %) | 30/31/32 | 1.01 / 0.98 / 1.05 (100 %) | 10/15/17 | 1.02 / 1.03 / 1.00 (94 %) | 0.97 / 0.99 / 1.03 (100 %) |
| window .3 doubled | 1.05 / 1.03 / 1.00 (100 %) | 30/31/32 | 1.03 / 1.07 / 1.05 (100 %) | 10/15/17 | 1.03 / 1.01 / 0.99 (94 %) | 1.07 / 1.10 / 1.03 (100 %) |
| floor 1/4 halved | 1.00 / 1.00 / 1.00 (100 %) | 30/31/32 | 1.00 / 1.00 / 0.99 (100 %) | 10/15/17 | 0.96 / 0.99 / 0.97 (94 %) | 1.00 / 1.00 / 0.98 (100 %) |
| 64 rows halved | 0.98 / 0.98 / 1.00 (100 %) | 30/31/32 | 1.01 / 1.01 / 1.00 (100 %) | 10/15/17 | 0.99 / 0.99 / 0.98 (94 %) | 0.99 / 0.98 / 0.98 (100 %) |
| 64 rows doubled | 1.02 / 1.02 / 1.01 (100 %) | 30/31/32 | 1.01 / 1.01 / 1.01 (100 %) | 10/15/17 | 1.03 / 1.02 / 1.00 (94 %) | 0.99 / 0.98 / 0.99 (100 %) |
| 200 virtual rows halved | 1.00 / 1.00 / 1.01 (100 %) | 30/31/32 | 1.01 / 1.00 / 1.02 (100 %) | 10/15/17 | 1.00 / 0.99 / 0.99 (94 %) | 1.02 / 1.00 / 1.00 (100 %) |
| 200 virtual rows doubled | 1.00 / 1.00 / 0.99 (100 %) | 30/31/32 | 1.00 / 1.01 / 0.99 (100 %) | 10/15/17 | 1.01 / 1.00 / 0.99 (94 %) | 0.98 / 0.97 / 0.99 (100 %) |
| lev 1/16 halved | 1.02 / 1.00 / 1.02 (100 %) | 28/31/32 | 1.04 / 1.02 / 1.01 (100 %) | 10/15/17 | 0.99 / 1.02 / 1.03 (94 %) | 0.96 / 0.98 / 1.00 (100 %) |
| lev 1/16 doubled | 1.01 / 1.00 / 1.00 (100 %) | 30/31/32 | 1.01 / 1.00 / 1.01 (100 %) | 10/15/17 | 1.00 / 1.00 / 0.98 (94 %) | 1.01 / 0.98 / 0.99 (100 %) |
| ridge 4 lam halved | 1.00 / 0.99 / 1.00 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.00 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 1.01 / 0.98 / 1.00 (100 %) |
| ridge 4 lam doubled | 1.00 / 1.00 / 1.00 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.00 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 1.00 / 0.99 / 0.99 (100 %) |
| accelerated limit 1 halved | 1.00 / 1.01 / 1.09 (98 %) | 30/31/31 | 1.00 / 1.00 / 1.04 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.04 (91 %) | 1.02 / 1.01 / 0.98 (100 %) |
| accelerated limit 1 doubled | 1.00 / 1.00 / 1.02 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.02 (100 %) | 10/15/17 | 1.00 / 1.00 / 0.99 (94 %) | 1.00 / 0.99 / 1.04 (100 %) |
| average constant 3 halved | 1.00 / 1.00 / 1.00 (100 %) | 30/31/32 | 1.01 / 1.00 / 1.00 (100 %) | 11/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 1.01 / 1.00 / 1.00 (100 %) |
| average constant 3 doubled | 1.01 / 1.00 / 1.00 (100 %) | 30/31/32 | 1.10 / 0.97 / 1.00 (100 %) | 9/15/17 | 1.02 / 1.00 / 1.00 (94 %) | 0.96 / 0.98 / 1.00 (100 %) |
| first block step 1/2 doubled | 0.98 / 0.97 / 0.99 (100 %) | 30/32/32 | 1.05 / 1.00 / 1.02 (100 %) | 9/15/17 | 0.99 / 0.99 / 0.99 (94 %) | 0.98 / 0.96 / 1.00 (100 %) |
| most visits 50 halved | 1.00 / 1.00 / 1.00 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.01 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 0.99 / 1.00 / 1.00 (100 %) |
| most visits 50 doubled | 1.00 / 1.00 / 1.00 (100 %) | 30/31/32 | 1.00 / 1.00 / 1.00 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (94 %) | 1.00 / 1.00 / 1.00 (100 %) |

## 3. Published relatives under the same accounting (reads divided by those of R2)

| variant | SMALL | wins | BIG | wins | ILL | HARD |
|---|---|---|---|---|---|---|
| Point-SAGA, published step | 2.26 / 3.14 / 8.01 (51 %) | 14/21/16 | 3.73 / 5.20 / 11 (53 %) | 2/4/9 | 3.51 / 6.19 / 10 (0 %) | 28 / 27 / 29 (2 %) |
| Point-SAGA, best constant | 1.49 / 1.99 / 3.63 (78 %) | 26/32/25 | 1.54 / 2.21 / 4.58 (75 %) | 8/10/13 | 1.57 / 2.00 / 3.53 (50 %) | 12 / 14 / 16 (20 %) |
| Point-SAGA (permutations), best constant | 1.12 / 1.51 / 2.66 (84 %) | 32/32/27 | 1.33 / 1.68 / 3.71 (76 %) | 13/12/13 | 1.20 / 1.58 / 3.05 (53 %) | 11 / 12 / 15 (20 %) |
| SAGA, published step 1/(3 L_max) | 40 / 38 / 22 (3 %) | 0/0/1 | 17 / 19 / 20 (24 %) | 0/0/4 | 32 / 25 / 10 (0 %) | 65 / 64 / 29 (0 %) |
| SAGA, best constant | 3.52 / 9.80 / 16 (18 %) | 2/10/6 | 2.23 / 5.10 / 10 (47 %) | 3/6/8 | 5.32 / 12 / 9.07 (7 %) | 51 / 45 / 29 (0 %) |
| SVRG, best constant | 7.66 / 15 / 19 (12 %) | 0/2/3 | 11 / 11 / 15 (40 %) | 1/1/7 | 8.47 / 14 / 9.21 (6 %) | 63 / 64 / 29 (0 %) |
| implicit SGD, distance over gradients, factor 1 | 3.10 / 21 / 23 (0 %) | 5/2/0 | 1.51 / 8.23 / 39 (0 %) | 9/2/0 | 5.40 / 14 / 10 (0 %) | 44 / 45 / 29 (0 %) |
| implicit SGD, distance over gradients, best constant | 2.92 / 13 / 23 (0 %) | 6/2/0 | 1.15 / 4.00 / 39 (0 %) | 11/4/0 | 4.29 / 11 / 9.13 (6 %) | 36 / 38 / 29 (0 %) |

## 4. The first rules R1 (reads divided by those of the reference code of R1)

### Ingredients

| variant | SMALL | wins | BIG | wins | ILL | HARD |
|---|---|---|---|---|---|---|
| default | 1.00 / 1.00 / 1.00 (100 %) | 28/31/32 | 1.00 / 1.00 / 1.00 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (84 %) | 1.00 / 1.00 / 1.00 (97 %) |
| no table: residuals forgotten, step of the first pass continued | 1.80 / 7.80 / 16 (3 %) | 14/12/1 | 1.09 / 2.67 / 25 (6 %) | 9/9/1 | 2.85 / 7.96 / 6.97 (0 %) | 4.23 / 12 / 21 (0 %) |
| explicit row steps, no cap | 44 / 37 / 15 (6 %) | 4/2/2 | 11 / 42 / 25 (4 %) | 5/2/1 | 25 / 25 / 6.97 (0 %) | 5.76 / 11 / 11 (17 %) |
| explicit row steps, own step at most 1/(beta L_max,i) | 3.37 / 16 / 13 (9 %) | 18/8/3 | 1.88 / 2.88 / 6.26 (47 %) | 10/11/8 | 7.78 / 13 / 6.97 (0 %) | 3.62 / 3.24 / 5.74 (37 %) |
| explicit row steps, step stops at 1/4 Lbar | 9.09 / 8.64 / 6.81 (35 %) | 14/15/12 | 8.74 / 9.72 / 7.51 (39 %) | 7/8/8 | 7.94 / 13 / 6.31 (4 %) | 3.81 / 3.50 / 2.60 (66 %) |
| explicit, step stops at 1/4 Lbar, own step capped | 2.15 / 3.38 / 5.22 (46 %) | 12/24/15 | 1.93 / 2.52 / 4.22 (62 %) | 8/12/10 | 2.43 / 4.22 / 4.58 (17 %) | 3.75 / 3.37 / 2.55 (67 %) |
| constant step 1/4 from pass 2 | 1.35 / 1.75 / 2.84 (72 %) | 23/29/23 | 1.00 / 1.09 / 1.54 (94 %) | 10/15/16 | 1.95 / 2.61 / 3.22 (31 %) | 1.05 / 1.11 / 1.14 (97 %) |
| constant step 1/2 from pass 2 | 1.09 / 1.33 / 1.87 (79 %) | 26/29/25 | 1.00 / 1.02 / 1.22 (94 %) | 10/15/16 | 1.38 / 1.97 / 2.65 (38 %) | 1.00 / 1.02 / 0.97 (97 %) |
| constant step 1 from pass 2 | 0.98 / 1.01 / 1.22 (91 %) | 28/32/29 | 1.01 / 0.99 / 1.17 (94 %) | 10/15/16 | 1.06 / 1.49 / 1.94 (52 %) | 1.00 / 1.05 / 0.92 (97 %) |
| growth like sqrt(T) | 1.03 / 1.07 / 1.14 (94 %) | 28/31/30 | 1.00 / 1.01 / 1.13 (94 %) | 10/15/16 | 1.11 / 1.24 / 1.50 (66 %) | 1.02 / 1.03 / 0.94 (97 %) |
| one visit each | 1.10 / 1.78 / 6.84 (44 %) | 26/28/15 | 1.19 / 2.00 / 13 (40 %) | 9/11/5 | 1.15 / 2.19 / 5.43 (15 %) | 2.81 / 2.67 / 4.94 (48 %) |
| visits in proportion to L_i | 0.99 / 1.09 / 1.55 (97 %) | 28/31/31 | 0.99 / 1.01 / 1.54 (100 %) | 10/15/17 | 1.06 / 1.18 / 1.42 (77 %) | 0.99 / 1.11 / 1.88 (81 %) |
| visits in proportion to 1 + step L_i | 0.98 / 1.00 / 1.14 (97 %) | 29/31/31 | 0.99 / 1.01 / 1.06 (100 %) | 10/15/17 | 1.01 / 1.04 / 1.18 (81 %) | 0.93 / 1.00 / 1.04 (97 %) |
| no average (last iterate) | 1.10 / 1.15 / 1.13 (100 %) | 25/31/32 | 1.76 / 1.48 / 1.67 (94 %) | 5/12/16 | 1.09 / 1.11 / 1.08 (84 %) | 1.51 / 1.56 / 2.36 (79 %) |
| no column scales | 0.99 / 0.99 / 0.96 (100 %) | 29/31/32 | 0.99 / 1.00 / 0.99 (100 %) | 10/15/17 | 1.00 / 0.99 / 0.99 (84 %) | 4.53 / 3.95 / 3.23 (56 %) |
| no mean direction | 1.14 / 1.17 / 1.36 (94 %) | 26/29/30 | 1.16 / 1.09 / 1.16 (100 %) | 9/14/17 | 1.20 / 1.42 / 1.41 (71 %) | 2.10 / 2.81 / 3.89 (60 %) |
| no metric at all | 1.11 / 1.14 / 1.29 (94 %) | 27/29/30 | 1.15 / 1.09 / 1.17 (100 %) | 14/14/17 | 1.17 / 1.40 / 1.39 (72 %) | 11 / 12 / 7.14 (38 %) |
| independent draws from pass 2 | 1.00 / 1.15 / 1.53 (94 %) | 28/31/30 | 1.01 / 1.00 / 1.47 (99 %) | 10/15/17 | 0.99 / 1.08 / 1.19 (80 %) | 0.89 / 1.02 / 1.50 (98 %) |
| independent draws in every pass | 1.28 / 1.37 / 1.67 (94 %) | 21/31/30 | 1.07 / 1.26 / 1.83 (99 %) | 9/12/17 | 1.20 / 1.22 / 1.27 (81 %) | 1.78 / 2.15 / 2.68 (92 %) |
| first pass: constant step 1/(4 Lbar), no J | 1.12 / 1.07 / 1.05 (100 %) | 24/31/32 | 1.39 / 1.17 / 1.20 (100 %) | 8/13/17 | 1.08 / 1.05 / 1.01 (84 %) | 0.99 / 1.07 / 1.11 (99 %) |
| first pass: constant step 1/(4 Lbar), with J | 1.01 / 0.96 / 1.00 (100 %) | 26/31/32 | 1.46 / 1.18 / 1.22 (100 %) | 8/13/17 | 0.97 / 0.96 / 0.98 (84 %) | 0.94 / 1.07 / 1.07 (98 %) |
| first pass: default step, with J | 0.98 / 0.95 / 1.00 (100 %) | 27/31/32 | 1.12 / 1.04 / 1.06 (100 %) | 8/14/17 | 0.90 / 0.90 / 0.96 (83 %) | 0.85 / 0.94 / 0.93 (97 %) |
| max L_i in place of the mean | 2.10 / 2.94 / 4.34 (59 %) | 11/22/19 | 1.45 / 2.43 / 3.78 (71 %) | 6/8/12 | 2.84 / 3.80 / 3.45 (34 %) | 1.79 / 2.00 / 2.49 (68 %) |
| no limit at the accelerated step | 1.00 / 1.00 / 1.07 (100 %) | 28/31/32 | 1.00 / 1.00 / 1.04 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.02 (83 %) | 1.00 / 1.42 / 2.79 (69 %) |
| beta = 1 | 1.00 / 1.01 / 1.09 (96 %) | 28/31/31 | 1.00 / 0.99 / 1.01 (100 %) | 10/15/17 | 1.18 / 1.26 / 1.42 (69 %) | 1.00 / 1.03 / 0.98 (95 %) |
| beta = 8 | 2.30 / 3.05 / 6.53 (44 %) | 6/21/14 | 3.66 / 6.28 / 11 (41 %) | 1/5/6 | 2.23 / 3.66 / 3.87 (28 %) | 1.44 / 2.58 / 6.29 (40 %) |
| blocks of 1 | 0.99 / 0.99 / 0.96 (100 %) | 28/31/32 | 0.98 / 0.99 / 0.97 (100 %) | 11/15/17 | 1.00 / 0.99 / 0.96 (84 %) | 0.93 / 0.93 / 0.88 (100 %) |
| blocks of 4 | 1.01 / 1.00 / 0.97 (100 %) | 28/31/32 | 0.99 / 1.00 / 0.97 (100 %) | 10/15/17 | 1.00 / 0.99 / 0.97 (84 %) | 0.97 / 0.98 / 0.94 (100 %) |
| blocks of 16 | 1.03 / 1.02 / 1.09 (100 %) | 28/31/32 | 1.00 / 1.02 / 1.10 (100 %) | 10/14/17 | 1.00 / 1.04 / 1.29 (76 %) | 1.07 / 1.10 / 1.14 (95 %) |
| blocks of 32 | 1.07 / 1.14 / 1.77 (88 %) | 27/31/27 | 1.09 / 1.09 / 1.91 (84 %) | 9/14/14 | 1.12 / 1.40 / 1.58 (68 %) | 1.76 / 1.88 / 7.37 (47 %) |

### Constants

| variant | SMALL | wins | BIG | wins | ILL | HARD |
|---|---|---|---|---|---|---|
| slope 1/4 halved | 1.13 / 1.16 / 1.09 (97 %) | 26/31/31 | 1.00 / 1.05 / 1.11 (94 %) | 10/15/16 | 1.19 / 1.21 / 1.12 (81 %) | 1.02 / 1.04 / 0.91 (99 %) |
| slope 1/4 doubled | 0.94 / 0.99 / 1.04 (100 %) | 29/31/32 | 1.01 / 1.00 / 1.20 (100 %) | 10/15/17 | 0.86 / 0.98 / 1.04 (87 %) | 0.99 / 1.06 / 1.29 (97 %) |
| kappa 1 halved | 1.35 / 1.21 / 1.10 (100 %) | 20/31/32 | 1.15 / 1.07 / 1.04 (100 %) | 7/15/17 | 1.27 / 1.16 / 1.08 (81 %) | 1.08 / 1.09 / 1.36 (89 %) |
| kappa 1 doubled | 0.95 / 0.94 / 1.00 (100 %) | 28/32/32 | 1.45 / 1.14 / 1.20 (100 %) | 6/13/17 | 0.93 / 0.95 / 0.99 (83 %) | 0.90 / 0.97 / 1.02 (98 %) |
| window .3 halved | 1.01 / 1.00 / 1.02 (100 %) | 29/31/32 | 0.99 / 0.99 / 1.04 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.01 (84 %) | 0.91 / 0.95 / 1.01 (97 %) |
| window .3 doubled | 1.03 / 1.04 / 1.00 (100 %) | 28/31/32 | 1.01 / 1.05 / 1.02 (100 %) | 10/15/17 | 1.03 / 1.02 / 0.99 (84 %) | 1.10 / 1.11 / 0.98 (98 %) |
| floor 1/2 halved | 1.00 / 0.99 / 0.97 (100 %) | 28/31/32 | 1.00 / 0.99 / 0.98 (100 %) | 10/15/17 | 0.99 / 0.96 / 0.93 (86 %) | 1.00 / 0.99 / 0.95 (96 %) |
| floor 1/2 doubled | 1.04 / 1.07 / 1.17 (97 %) | 28/31/31 | 1.01 / 1.05 / 1.07 (100 %) | 10/15/17 | 1.09 / 1.14 / 1.21 (81 %) | 1.01 / 1.03 / 0.92 (97 %) |
| 64 rows halved | 0.99 / 0.99 / 0.99 (100 %) | 28/31/32 | 0.99 / 1.00 / 0.99 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (84 %) | 0.98 / 0.99 / 0.97 (99 %) |
| 64 rows doubled | 1.04 / 1.01 / 1.00 (100 %) | 28/31/32 | 1.01 / 1.01 / 1.00 (100 %) | 10/15/17 | 1.03 / 1.01 / 1.00 (84 %) | 1.05 / 1.04 / 0.99 (96 %) |
| 200 virtual rows halved | 1.00 / 1.00 / 1.01 (100 %) | 28/31/32 | 1.00 / 1.00 / 1.01 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.03 (83 %) | 1.00 / 0.99 / 0.97 (97 %) |
| 200 virtual rows doubled | 1.00 / 0.99 / 0.99 (100 %) | 28/31/32 | 0.99 / 1.00 / 1.00 (100 %) | 10/15/17 | 0.99 / 1.00 / 1.00 (84 %) | 1.00 / 1.00 / 0.98 (97 %) |
| lev 1/16 halved | 1.05 / 1.02 / 1.02 (100 %) | 27/31/32 | 1.00 / 1.01 / 1.03 (100 %) | 10/15/17 | 1.02 / 1.02 / 1.04 (84 %) | 0.97 / 0.99 / 1.00 (100 %) |
| lev 1/16 doubled | 0.99 / 0.99 / 1.00 (100 %) | 28/31/32 | 1.00 / 1.00 / 1.01 (100 %) | 10/15/17 | 0.99 / 1.00 / 1.00 (84 %) | 0.99 / 1.01 / 0.97 (97 %) |
| ridge 4 lam halved | 1.00 / 1.00 / 1.00 (100 %) | 28/31/32 | 0.99 / 1.00 / 1.00 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (84 %) | 0.99 / 1.01 / 0.99 (97 %) |
| ridge 4 lam doubled | 1.00 / 1.00 / 1.00 (100 %) | 28/31/32 | 1.00 / 1.00 / 1.00 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (84 %) | 1.00 / 1.00 / 0.97 (96 %) |
| accelerated limit 1 halved | 1.00 / 1.02 / 1.10 (97 %) | 28/31/31 | 0.99 / 0.99 / 1.03 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.02 (84 %) | 0.99 / 1.02 / 0.96 (99 %) |
| accelerated limit 1 doubled | 1.00 / 1.00 / 1.04 (100 %) | 28/31/32 | 1.00 / 1.00 / 1.02 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.01 (84 %) | 1.00 / 1.00 / 1.06 (94 %) |
| average constant 3 halved | 1.01 / 1.00 / 1.00 (100 %) | 28/31/32 | 0.96 / 0.98 / 1.00 (100 %) | 11/15/17 | 1.00 / 1.00 / 1.00 (84 %) | 1.00 / 1.00 / 1.00 (97 %) |
| average constant 3 doubled | 1.01 / 1.00 / 1.00 (100 %) | 28/31/32 | 1.03 / 1.00 / 1.00 (100 %) | 9/14/17 | 1.00 / 1.00 / 1.00 (84 %) | 0.98 / 0.99 / 1.00 (97 %) |
| first block step 1/4 halved | 1.08 / 1.06 / 1.02 (100 %) | 27/31/32 | 0.97 / 0.99 / 1.01 (100 %) | 11/15/17 | 1.06 / 1.03 / 1.01 (84 %) | 1.01 / 1.02 / 0.99 (97 %) |
| first block step 1/4 doubled | 0.95 / 0.94 / 0.98 (100 %) | 29/32/32 | 1.01 / 0.99 / 0.99 (100 %) | 9/15/17 | 0.93 / 0.97 / 0.99 (84 %) | 0.92 / 1.00 / 0.96 (97 %) |
| most visits 50 halved | 1.00 / 1.00 / 1.00 (100 %) | 28/31/32 | 1.00 / 1.00 / 1.01 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (84 %) | 1.00 / 1.01 / 1.00 (97 %) |
| most visits 50 doubled | 1.00 / 1.00 / 1.00 (100 %) | 28/31/32 | 1.00 / 1.00 / 1.00 (100 %) | 10/15/17 | 1.00 / 1.00 / 1.00 (84 %) | 1.00 / 1.00 / 1.00 (97 %) |
| first block: |x|^2 on the 64 rows only | 0.98 / 0.98 / 0.99 (100 %) | 29/31/32 | 1.01 / 1.00 / 1.00 (100 %) | 10/15/17 | 0.97 / 0.99 / 0.99 (84 %) | 1.00 / 0.98 / 0.93 (96 %) |

### Changes tried after these two tables, chosen on the same data

| variant | SMALL | wins | BIG | wins | ILL | HARD |
|---|---|---|---|---|---|---|
| J in the first pass, half weight | 0.94 / 0.93 / 0.96 (100 %) | 28/31/32 | 1.07 / 0.99 / 1.00 (100 %) | 9/15/17 | 0.92 / 0.92 / 0.97 (84 %) | 0.88 / 0.93 / 0.94 (98 %) |
| J in the first pass, first block step 1/2 | 0.94 / 0.92 / 0.99 (100 %) | 27/31/32 | 1.14 / 1.03 / 1.06 (100 %) | 8/14/17 | 0.88 / 0.88 / 0.95 (83 %) | 0.86 / 0.94 / 0.94 (98 %) |
| J in the first pass, floor 1/4 | 0.98 / 0.93 / 1.00 (100 %) | 27/31/32 | 1.12 / 1.04 / 1.05 (100 %) | 8/14/17 | 0.89 / 0.86 / 0.90 (87 %) | 0.85 / 0.94 / 0.93 (98 %) |
| J in the first pass, floor 1/4, first block step 1/2 | 0.94 / 0.91 / 0.99 (100 %) | 27/31/32 | 1.14 / 1.03 / 1.05 (100 %) | 8/14/17 | 0.86 / 0.86 / 0.89 (86 %) | 0.86 / 0.94 / 0.93 (98 %) |
| first block step 1 | 0.92 / 0.92 / 0.97 (100 %) | 29/32/32 | 1.00 / 0.99 / 1.01 (100 %) | 9/15/17 | 0.90 / 0.93 / 0.98 (84 %) | 0.90 / 0.98 / 0.95 (97 %) |
| first block step 1/2, floor 1/4 | 0.94 / 0.94 / 0.95 (100 %) | 29/32/32 | 1.01 / 0.99 / 0.96 (100 %) | 9/15/17 | 0.92 / 0.93 / 0.92 (86 %) | 0.92 / 0.99 / 0.95 (97 %) |
| floor 1/8 | 1.00 / 1.00 / 0.96 (100 %) | 28/31/32 | 1.00 / 0.99 / 0.97 (100 %) | 10/15/17 | 1.00 / 0.96 / 0.96 (85 %) | 1.00 / 0.99 / 0.95 (96 %) |
| no floor | 1.00 / 1.00 / 0.96 (100 %) | 28/31/32 | 1.00 / 0.99 / 0.97 (100 %) | 10/15/17 | 1.00 / 0.95 / 0.96 (83 %) | 1.00 / 0.99 / 0.96 (97 %) |

## 5. Candidate constants on the corrected R1 (reads divided by those of the corrected R1)

Here the means are over the problems where both medians arrive; after the share of runs: the ratio on the worst problem at 1e-2, 1e-3, 1e-6.

| variant | SMALL | wins | BIG | wins | ILL | HARD | four groups |
|---|---|---|---|---|---|---|---|
| rules R1 | 1.00 / 1.00 / 1.00 (100 %); 1.00, 1.00, 1.00 | 29/31/32 | 1.00 / 1.00 / 1.00 (100 %); 1.00, 1.00, 1.00 | 11/14/17 | 1.00 / 1.00 / 1.00 (84 %); 1.00, 1.00, 1.00 | 1.00 / 1.00 / 1.00 (97 %); 1.00, 1.00, 1.00 | 1.00 / 1.00 / 1.00 |
| first step 1/2 | 0.95 / 0.95 / 0.97 (100 %); 1.10, 1.07, 1.03 | 29/32/32 | 1.04 / 0.99 / 1.00 (100 %); 1.49, 1.04, 1.05 | 9/14/17 | 0.95 / 0.96 / 0.99 (84 %); 1.20, 1.01, 1.12 | 0.96 / 1.00 / 0.98 (97 %); 1.16, 1.05, 1.07 | 0.98 / 0.98 / 0.98 |
| first step 1 | 0.92 / 0.92 / 0.97 (100 %); 1.20, 1.12, 1.09 | 30/32/32 | 1.06 / 1.00 / 1.00 (100 %); 1.70, 1.16, 1.16 | 9/14/17 | 0.92 / 0.93 / 0.98 (84 %); 1.20, 1.09, 1.19 | 0.93 / 0.99 / 0.98 (97 %); 1.08, 1.08, 1.08 | 0.95 / 0.96 / 0.98 |
| floor 1/4 | 1.00 / 0.99 / 0.97 (100 %); 1.00, 1.01, 1.02 | 29/31/32 | 1.00 / 1.00 / 0.97 (100 %); 1.00, 1.06, 1.14 | 11/14/17 | 0.99 / 0.97 / 0.96 (87 %); 1.00, 1.01, 1.64 | 0.99 / 0.98 / 0.96 (97 %); 1.00, 1.05, 1.06 | 0.99 / 0.98 / 0.97 |
| J at half weight | 0.93 / 0.94 / 0.97 (100 %); 1.26, 1.15, 1.14 | 29/31/32 | 1.11 / 0.98 / 1.01 (100 %); 2.50, 1.40, 1.22 | 9/14/17 | 0.94 / 0.92 / 0.96 (84 %); 1.38, 1.04, 1.22 | 0.89 / 0.90 / 0.93 (96 %); 1.08, 1.02, 1.00 | 0.96 / 0.94 / 0.97 |
| limit halved | 0.99 / 1.01 / 1.05 (97 %); 1.07, 1.27, 1.72 | 29/31/31 | 1.00 / 0.98 / 1.02 (100 %); 1.00, 1.08, 1.52 | 11/15/17 | 1.00 / 1.00 / 1.02 (83 %); 1.00, 1.00, 2.31 | 1.01 / 1.03 / 0.97 (100 %); 1.12, 1.31, 1.07 | 1.00 / 1.00 / 1.02 |
| J at full weight | 0.98 / 0.94 / 1.00 (100 %); 1.85, 1.57, 1.21 | 27/31/32 | 1.18 / 1.05 / 1.06 (100 %); 2.50, 2.00, 1.50 | 8/14/17 | 0.92 / 0.90 / 0.96 (84 %); 1.59, 1.18, 1.31 | 0.89 / 0.93 / 0.97 (98 %); 1.08, 1.01, 1.11 | 0.98 / 0.95 / 1.00 |
| first step 1/2, floor 1/4 | 0.95 / 0.94 / 0.94 (100 %); 1.10, 1.00, 1.03 | 29/32/32 | 1.04 / 0.99 / 0.97 (100 %); 1.49, 1.06, 1.15 | 9/14/17 | 0.94 / 0.93 / 0.95 (86 %); 1.20, 1.01, 1.64 | 0.95 / 1.01 / 0.96 (97 %); 1.12, 1.05, 1.04 | 0.97 / 0.97 / 0.96 |
| first step 1, floor 1/4 | 0.92 / 0.93 / 0.94 (100 %); 1.20, 1.50, 1.09 | 30/32/32 | 1.06 / 1.00 / 0.98 (100 %); 1.70, 1.16, 1.15 | 9/14/17 | 0.91 / 0.89 / 0.95 (86 %); 1.20, 1.04, 1.73 | 0.94 / 0.98 / 0.96 (97 %); 1.16, 1.05, 1.06 | 0.95 / 0.95 / 0.95 |
| J half, floor 1/4 | 0.93 / 0.93 / 0.95 (100 %); 1.26, 1.15, 1.09 | 30/31/32 | 1.11 / 0.98 / 0.99 (100 %); 2.50, 1.40, 1.22 | 9/14/17 | 0.93 / 0.88 / 0.91 (87 %); 1.38, 1.01, 1.24 | 0.87 / 0.90 / 0.93 (98 %); 1.00, 1.05, 1.04 | 0.96 / 0.93 / 0.94 |
| J half, first step 1/2 | 0.90 / 0.91 / 0.96 (100 %); 1.26, 1.07, 1.14 | 31/31/32 | 1.10 / 0.99 / 1.02 (100 %); 2.50, 1.30, 1.22 | 9/14/17 | 0.92 / 0.90 / 0.96 (84 %); 1.41, 1.01, 1.24 | 0.89 / 0.91 / 0.94 (98 %); 1.08, 1.08, 1.07 | 0.95 / 0.93 / 0.97 |
| J half, first step 1 | 0.86 / 0.90 / 0.96 (100 %); 1.31, 1.16, 1.14 | 32/31/32 | 1.13 / 1.00 / 1.03 (100 %); 2.50, 1.20, 1.22 | 9/14/17 | 0.89 / 0.87 / 0.95 (83 %); 1.42, 1.15, 1.31 | 0.90 / 0.89 / 0.97 (98 %); 1.16, 1.06, 1.18 | 0.94 / 0.91 / 0.98 |
| J half, first step 1/2, floor 1/4 | 0.90 / 0.90 / 0.94 (100 %); 1.26, 1.02, 1.12 | 31/31/32 | 1.10 / 0.99 / 1.00 (100 %); 2.50, 1.30, 1.22 | 9/14/17 | 0.90 / 0.86 / 0.90 (87 %); 1.41, 1.08, 1.24 | 0.89 / 0.91 / 0.93 (98 %); 1.04, 1.05, 1.06 | 0.94 / 0.91 / 0.94 |
| J half, first step 1, floor 1/4 | 0.86 / 0.89 / 0.94 (100 %); 1.31, 1.16, 1.12 | 32/31/32 | 1.13 / 1.00 / 1.02 (100 %); 2.50, 1.20, 1.22 | 9/14/17 | 0.87 / 0.84 / 0.91 (87 %); 1.42, 1.12, 1.54 | 0.90 / 0.89 / 0.93 (97 %); 1.12, 1.05, 1.02 | 0.94 / 0.90 / 0.95 |
| first step 1, floor 1/4, limit halved | 0.92 / 0.94 / 0.98 (97 %); 1.20, 1.19, 1.67 | 30/32/31 | 1.06 / 0.98 / 0.99 (100 %); 1.70, 1.16, 1.30 | 9/15/17 | 0.91 / 0.89 / 0.93 (84 %); 1.20, 1.04, 1.83 | 0.95 / 1.01 / 0.93 (100 %); 1.16, 1.31, 1.09 | 0.96 / 0.95 / 0.96 |
