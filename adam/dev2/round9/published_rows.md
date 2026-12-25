# The closest published methods, at their best, against the row method R2

**What this is.** The row method keeps the last gradient of every row in a table and moves with one row (or a block of eight) at a time through an implicit step. Several published methods do the same or almost the same:
SAGA, SAG, loopless SVRG and Katyusha (explicit steps), Point-SAGA, its boosted variant BS-Point-SAGA, SPDHG and dual coordinate ascent (implicit steps). This note measures how many reads of the data they need when they
are given every advantage: compiled, one row at a time, **their constants tuned for each problem and for each gap**, the better of the last iterate and of a running average. The row method R2 has **no constant tuned**.

**What was found** (medians of five seeds; ratios are reads / reads of R2 at the gaps 1e-2 / 1e-3 / 1e-6; three groups of problems: SMALL and BIG with ridge 1/n, SMALL with ridge 1e-2/n)

1. **No published method, tuned, reads less than untuned R2 at 1e-3 and 1e-6 on average; at 1e-2 on the BIG problems the best ones are equal to it.** The closest is Point-SAGA: 1.42 / 1.93 / 2.37 (SMALL), 1.01 / 1.66 / 2.33 (BIG),
   1.50 / 1.91 / 1.89 (small ridge). At 1e-6 it arrives in 77, 65 and 34 % of its runs, R2 in 100, 94 and 79 %. SPDHG with optimal sampling is the best at 1e-6 when the arrivals are counted: 2.43, 2.53, 2.27, in 94, 71 and 43 % of
   its runs. SAGA, SAG, loopless SVRG and Katyusha are 2 to 7 times R2 on SMALL.
2. **Even the best of all published methods, chosen for each problem and each gap after the fact**, needs 1.22 / 1.74 / 2.21 (SMALL), **0.86** / 1.34 / 2.00 (BIG), 1.32 / 1.73 / 1.97 (small ridge) times the reads of R2. It reads less than R2 on
   8 / 3 / 0 of 32, 8 / 2 / 0 of 17 and 7 / 6 / 0 of 32 problems. So a published method with the right constant is better for a rough solution (1e-2, one pass or less) on about half of the BIG problems; at 1e-6 this happens nowhere.
3. **BS-Point-SAGA does not differ from Point-SAGA once the step is tuned** (ratio 0.97 to 1.02), nor at the published steps (0.97 to 1.02): its better worst-case rate is not seen on these problems.
4. **The order of the rows is the largest single gain that can be given to the published method.** One fresh permutation per pass instead of draws with replacement (not the law of the paper, no proof here) multiplies the reads of
   BS-Point-SAGA by 0.69 / 0.71 / 0.75 (SMALL), 1.01 / 0.82 / 0.68 (BIG), 0.72 / 0.72 / 0.78 (small ridge). It is then equal to R2 at 1e-2 (0.99, 0.99, 1.08) and at 1.35 to 1.40 at 1e-3, 1.58 to 1.85 at 1e-6, with its step tuned.
5. **The fitted own step (rule 1 of R2) also helps the published method.** Added to BS-Point-SAGA with permutations, each at its best constant step: 1.01 / 0.92 / 0.87 (SMALL; fewer reads on 23 of 32 problems at 1e-3 and 26 at 1e-6, more on 2 and 2),
   1.01 / 1.02 / 0.90 (BIG), 0.96 / 0.95 / 0.94 (small ridge). At the published step: 0.97 / 0.88 / 0.88, 0.99 / 0.90 / 0.84, 0.92 / 0.90 / -. No gain at 1e-2 with ridge 1/n, the rule acts from the second pass on only.
6. **Our metric adds little to them**: given for free it multiplies the reads of Point-SAGA by 0.92 / 0.93 / 0.99, 0.92 / 0.94 / 0.99, 0.92 / 0.97 / 0.91, those of SPDHG with optimal sampling by 0.93 to 1.00; charged one read, it costs more than it brings at 1e-2 and 1e-3
   (except where the row norms are paid anyway). With the metric for free the best of all needs 1.06 / 1.55 / 2.02, 0.64 / 1.09 / 1.89, 1.13 / 1.50 / 1.79.
7. **They need their tuning.** At the published constants Point-SAGA is at 1.79 / 2.67 / 3.15 (SMALL), 1.93 / 2.84 / 2.74 (BIG), 2.83 / 3.34 / - (small ridge; -: at 1e-6 the median run arrives on no problem). For Point-SAGA a step
   twice too large or too small costs 6 to 62 % more reads and, at 1e-6, up to half of the arrivals (5 of 11 on BIG when it is too small); for SAGA a step twice too large loses 15 to 20 of the problems that it had reached on SMALL
   (31 at 1e-2, 21 to 28 at 1e-3): its best step is at the edge of divergence.

**Limits.** R2 was developed on these problems (an advantage for R2); the published methods are tuned on each problem and gap (an advantage for them that no user has). Two seeds for the tuning, five for the report. Reads, not seconds.
R2 is looked at only at the end of a chunk of n/20 rows, so differences of at most 0.055 read are not counted as "fewer". The ratio of R2 to R1 is a line of the tables.

## How it was measured

- **Problems.** Ridge softmax regression, start at zero, opened data only (R2 was developed on these same problems, so its figures are development figures). SMALL: 32 problems of 500 to 4,000 rows. BIG: 17 full sets of
  5,000 to 79,000 rows. Ridge 1/n; SMALL also with 1e-2/n. Gap: (F - F*) / (F(0) - F*). One read = n gradients of one row; row norms or column statistics needed before the first step cost one read; R2 pays its 64 rows.
- **Tuning.** For each method, problem and gap (1e-2, 1e-3, 1e-6): the step 2^k times the published one and, where there is one, a second constant, 10 to 100 settings, on seeds 0 and 1; the setting and the output (last iterate or
  average) with the fewest reads are run again on seeds 2 to 6, and the median is the figure of the problem. Not reached within the limit = 200 reads in the choice. Where many choices were at the end of a grid, the grid was made longer (up to 2^-9 .. 2^10);
  the last column of the first tables counts the choices still at an end.
- **Ratios.** Geometric mean over the problems where both methods arrive (median of five seeds finite). *At 1e-6 this favours the weak methods: the problems where they fail, the hard ones, are not in their mean; read it with the
  share of runs that arrive.* "Fewer reads than R2 on": number of problems, all counted.
- **Steps twice too large or too small.** Same second constant and output; ratio to the tuned setting over the problems where both arrive; in brackets the number of problems that no longer arrive.
- **Our metric** (columns scaled by their second moment, mean direction of the rows damped: rule 1 of the row method) is given to every method, computed from all the rows and charged one read; "metric free": not charged.
- **R1** is the row method before today's changes, in its corrected code (psa_clean). R2 is psa_final, all options at their default.

## The methods and their published constants

| method | step at multiplier 1 | source | second constant |
|---|---|---|---|
| SAGA, uniform draws | 1/(3 Lmax) | Defazio, Bach, Lacoste-Julien 2014 [+] | none |
| SAGA, permutations | same; the order is not the paper's | | none |
| SAGA, half of the draws by curvature | (1/6)(1/Lmax + 1/Lbar) (no step is printed for SAGA with this law) | Schmidt et al. 2015, arXiv 1504.04406 [+] | none |
| SAG, line search; SAG, fixed step | 1/(L + lam) with L found on the way; 1/(Lmax + lam) (rule of a well-known library, from memory) | Schmidt, Le Roux, Bach 2017, arXiv 1309.2388 [+] | none |
| loopless SVRG; loopless Katyusha | 1/(6L); theta1 = min(sqrt(2 sigma n/3), 1/2), theta2 = 1/2 | Kovalev, Horvath, Richtarik 2020, arXiv 1901.08689 [+] | n p; multiplier of theta1 |
| Point-SAGA | sqrt((n-1)^2 + 4nL/mu)/(2Ln) - (1 - 1/n)/(2L), ridge inside every term, table at zero | Defazio 2016, arXiv 1602.02442, Algorithm 1 [*] | none |
| BS-Point-SAGA | 1/alpha, alpha/mu the positive root of 2z^3 - (4n-6)z^2 - (2n kappa + 4n - 6)z - (n kappa + n - 2) | Zhou, So, Cheng 2020, arXiv 2005.12061, Algorithm 3 and Theorem 3 [*] | none |
| SPDHG, uniform and optimal sampling | Theorem 6.1 with Examples 3 and 5, rho^2 = 0.99 | Chambolle, Ehrhardt, Richtarik, Schonlieb 2018, arXiv 1706.04957v2 [*] | multiplier of tau sigma |
| DA-SPDHG | Algorithm 3, Remark 6; tau_0 = 1/Lmax (no value in the paper) | same [*] | curvature bound divided by m |
| dual coordinate ascent | exact maximisation over the block of the row: no constant | Shalev-Shwartz, Zhang 2013; Yu, Huang, Lin 2011 [+] | none |
| implicit SGD, no table | (4/Lbar) / (1 + t/b) (no published value) | proximal step of one row | b/n |

[*] formulas read on the rendered pages of the paper. [+] formulas taken from the repository's own method files for these papers, written earlier from rendered pages and not opened again. L_i = |x_i|^2/2, Lmax and Lbar their maximum and
mean, mu = lam. The ridge is treated by its exact proximal step in SAGA, SAG and SVRG (the papers write 1 - step lam). Not implemented: SAGA with Barzilai-Borwein steps, AI-SARAH.

**A remark on BS-Point-SAGA (derived, and checked to 1e-14).** Its table holds the shifted gradients grad f_i(phi_i) - mu phi_i. For a linear model with a ridge these are the loss parts r_i x_i' alone, so the table of points of the
paper is not needed, and one iteration is exactly: *drift by the mean of the table and ridge as one proximal
step, then the implicit step of the row alone* (on the data as given with step g, the row's own step is g / (1 + g lam)). This is the splitting that the row method uses, with one row at a time,
one step for all the rows and no metric. What the row method adds to it: the order (each row once per pass, visits in proportion to the curvature later), a step for each row, the fitted own step, the step that grows with
the passes and its start without any constant to know, the metric, the average.

**Checks.** Each method against a direct numpy version (dense matrices for the metric, generic solvers for the proximal steps, the papers' tables of points) on a synthetic problem with 2 and 4 classes, both metrics, two settings: relative
difference at most 1e-13 after 150 visits; the solution is a fixed point of every method with a table; the solver of the row equation cannot leave its bracket (the first reference code of the row method, psa_ref, missed the root
on 23 of 60,000 random two-class rows; psa_clean and psa_final on none).

**Not done.** One BIG problem (codrna) did not get the last extension towards small steps; it matters only for DA-SPDHG and for SAGA with draws by curvature, whose choice at 1e-6 was at that end. Implicit SGD keeps choices at the ends of
its grid. The seconds were not compared.

## For the final test

`pub_rows.c` and `pub_rows.py` (private folder r9_rowpub, `adam/bench/methods/`; dense data, double precision): `METHODS` has one name per line (`pub_50` Point-SAGA, `pub_50P` the same in our metric, and so on), `configs(name, small_ridge)`
gives the tuning grid (14 steps for the Point-SAGA family, 36 to 52 settings for the methods with two constants, each with the two outputs), fixed from the choices made here, and `timing_entry(problem, cfg, seed, targets, budget, seconds)`
returns [reads, seconds, gap] with everything the method computes from the data inside the seconds; its gaps are those of `trace` exactly (64 runs on two problems). Lines worth their cost: `pub_50`, `pub_61`, `pub_11`, `pub_71`; and
`pub_52`, `pub_53`, which are not published methods and must be named so.

## Results

### SMALL, ridge 1/n: 32 problems, at most 40 reads

R2 arrives in 100 / 100 / 100 % of its runs; geometric mean of its reads 2.08 / 3.44 / 8.51; reads / reads of tuned Adam 0.53 / 0.22 / 0.08.

| method, data as given | reads / reads of R2 | both arrive on | runs that arrive, % | fewer reads than R2 on | published setting | step x 2 (lost) | step / 2 (lost) | choice at the edge |
|---|---|---|---|---|---|---|---|---|
| **R1 (psa_clean), no tuning** | 1.16 / 1.22 / 1.33 | 32 / 32 / 32 | 100 / 100 / 100 | 2 / 1 / 0 | | | | |
| SAGA, uniform draws | 2.95 / 4.48 / 3.87 | 31 / 21 / 6 | 96 / 64 / 18 | 0 / 0 / 0 | 7.87 / 9.89 / 8.06 | 1.66 / 1.13 / 1.85 (15 / 15 / 5) | 1.45 / 1.49 / 1.46 (2 / 2 / 2) | 1 / 0 / 0 |
| SAGA, permutations | 2.16 / 4.20 / 3.46 | 31 / 24 / 7 | 97 / 72 / 22 | 5 / 0 / 0 | 8.16 / 10.14 / 8.49 | 1.62 / 1.44 / - (16 / 20 / 7) | 1.64 / 1.66 / 1.67 (2 / 5 / 3) | 1 / 0 / 0 |
| SAGA, half of the draws by curvature | 2.60 / 3.66 / 3.44 | 31 / 28 / 10 | 97 / 88 / 31 | 0 / 0 / 0 | 5.63 / 6.74 / 5.69 | 1.82 / 1.38 / 1.55 (18 / 17 / 7) | 1.29 / 1.47 / 1.80 (1 / 3 / 4) | 0 / 0 / 0 |
| SAG, line search | 3.73 / 4.80 / 4.71 | 31 / 26 / 11 | 94 / 79 / 32 | 0 / 0 / 0 | 4.05 / 5.24 / 4.60 | 1.28 / 1.14 / 1.37 (5 / 9 / 7) | 1.46 / 1.50 / 1.35 (3 / 4 / 6) | 0 / 0 / 0 |
| SAG, fixed step | 3.39 / 4.86 / 4.23 | 32 / 24 / 8 | 97 / 74 / 24 | 0 / 0 / 0 | 6.26 / 4.89 / 4.20 | 1.44 / 1.41 / 1.11 (6 / 6 / 4) | 1.41 / 1.61 / 1.16 (2 / 3 / 5) | 1 / 1 / 0 |
| loopless SVRG | 5.33 / 6.56 / 4.31 | 30 / 19 / 4 | 89 / 62 / 13 | 0 / 0 / 0 | 18.85 / - / - | 1.75 / 1.30 / 1.44 (13 / 14 / 3) | 1.23 / 1.31 / 1.35 (2 / 3 / 1) | 3 / 0 / 0 |
| loopless Katyusha | 5.44 / 6.87 / 4.35 | 32 / 24 / 6 | 96 / 72 / 21 | 0 / 0 / 0 | 9.82 / 10.65 / 7.03 | 1.22 / 1.28 / 1.32 (8 / 11 / 3) | 1.12 / 1.14 / 1.16 (0 / 3 / 2) | 2 / 1 / 2 |
| Point-SAGA | 1.42 / 1.93 / 2.37 | 32 / 32 / 25 | 100 / 100 / 77 | 2 / 2 / 0 | 1.79 / 2.67 / 3.15 | 1.06 / 1.22 / 1.28 (0 / 0 / 1) | 1.19 / 1.20 / 1.43 (0 / 0 / 6) | 0 / 0 / 0 |
| BS-Point-SAGA | 1.42 / 1.91 / 2.39 | 32 / 32 / 25 | 100 / 100 / 78 | 2 / 2 / 0 | 1.81 / 2.73 / 2.94 | 1.05 / 1.21 / 1.27 (0 / 0 / 1) | 1.21 / 1.21 / 1.34 (0 / 0 / 6) | 0 / 0 / 0 |
| BS-Point-SAGA, one permutation per pass (not the paper's order) | 0.99 / 1.35 / 1.85 | 32 / 32 / 27 | 100 / 100 / 84 | 14 / 5 / 0 | 1.33 / 2.19 / 2.67 | 1.13 / 1.34 / 1.55 (0 / 0 / 5) | 1.39 / 1.25 / 1.49 (0 / 0 / 4) | 0 / 0 / 0 |
| the same with the fitted own step (rule 1 of R2) | 0.99 / 1.24 / 1.68 | 32 / 32 / 29 | 100 / 100 / 89 | 15 / 6 / 0 | 1.29 / 1.93 / 2.46 | 1.10 / 1.27 / 1.59 (0 / 0 / 5) | 1.21 / 1.27 / 1.61 (0 / 0 / 5) | 0 / 0 / 0 |
| SPDHG, uniform sampling | 1.88 / 2.71 / 2.87 | 32 / 31 / 18 | 100 / 96 / 56 | 1 / 0 / 0 | 3.80 / 4.11 / 3.98 | 1.14 / 1.26 / 1.26 (0 / 1 / 6) | 1.20 / 1.22 / 1.41 (0 / 1 / 4) | 7 / 3 / 2 |
| SPDHG, optimal sampling | 1.85 / 2.11 / 2.43 | 32 / 32 / 30 | 100 / 100 / 94 | 0 / 0 / 0 | 2.25 / 2.54 / 3.00 | 1.12 / 1.14 / 1.24 (0 / 0 / 1) | 1.12 / 1.22 / 1.39 (0 / 0 / 4) | 1 / 1 / 0 |
| DA-SPDHG, growing step | 2.82 / 3.85 / 3.36 | 31 / 29 / 12 | 97 / 91 / 38 | 0 / 0 / 0 | 4.62 / 5.66 / - | 1.11 / 1.15 / 1.29 (0 / 0 / 3) | 1.14 / 1.16 / 1.30 (0 / 1 / 3) | 6 / 7 / 7 |
| dual coordinate ascent, draws | 2.79 / 3.79 / 3.27 | 27 / 22 / 6 | 84 / 70 / 20 | 2 / 2 / 0 | 2.77 / 3.72 / 3.24 | no constant | | |
| dual coordinate ascent, permutations | 2.34 / 3.25 / 2.72 | 30 / 24 / 8 | 94 / 75 / 25 | 5 / 3 / 0 | 2.46 / 3.25 / 2.72 | no constant | | |
| implicit SGD, no table | 3.61 / 6.14 / - | 30 / 10 / 0 | 94 / 31 / 0 | 1 / 0 / 0 | 4.83 / 5.18 / - | 1.24 / 1.17 / - (1 / 3 / 0) | 1.33 / 1.11 / - (1 / 5 / 0) | 6 / 1 / 0 |
| *best of all for each problem and gap: published* | 1.22 / 1.74 / 2.21 | 32 / 32 / 31 | 100 / 100 / 96 | 8 / 3 / 0 | | | | |
| *best of all for each problem and gap: published, and the two variants of BS-Point-SAGA* | 0.95 / 1.21 / 1.65 | 32 / 32 / 31 | 100 / 100 / 96 | 17 / 6 / 0 | | | | |
| *best of all for each problem and gap: published, metric charged* | 1.21 / 1.70 / 2.10 | 32 / 32 / 31 | 100 / 100 / 96 | 8 / 3 / 0 | | | | |
| *best of all for each problem and gap: published, metric free* | 1.06 / 1.55 / 2.02 | 32 / 32 / 31 | 100 / 100 / 96 | 10 / 3 / 0 | | | | |

The best published method is, on the data as given: at 1e-2: Point-SAGA 13, SAGA, permutations 8, dual coordinate ascent, permutations 7, SPDHG, optimal sampling 2; at 1e-3: Point-SAGA 16, SPDHG, optimal sampling 5, dual coordinate ascent, permutations 3, BS-Point-SAGA 3; at 1e-6: SPDHG, optimal sampling 15, Point-SAGA 10, SPDHG, uniform sampling 3, BS-Point-SAGA 1.

Counted with any difference instead of 0.055 read, the best published method of each problem reads less than R2 on 10 / 3 / 0 problems. Where a published method, tuned, reads less than R2 (its reads against those of R2): at 1e-2: mushrooms@1000 0.75 against 1.06, ijcnn1@600 1.75 against 1.91, cc18_28@600 2.00 against 2.12, mushrooms@4000 0.20 against 0.56, shuttle@2000 1.00 against 1.29, ijcnn1@1500 1.25 against 1.58, w8a@600 1.75 against 2.62, cc18_3573@1000 3.00 against 3.33; at 1e-3: mushrooms@1000 1.50 against 2.32, mushrooms@4000 1.25 against 2.03, w8a@600 2.75 against 3.62; at 1e-6: nowhere.

| the same methods in our metric | reads / own reads on the data as given (metric free) | reads / reads of R2 (metric free) | runs that arrive, % | fewer reads than R2 on (metric free) |
|---|---|---|---|---|
| SAGA, uniform draws | 1.16 / 1.09 / 0.91 (0.93 / 0.98 / 0.87) | 3.41 / 4.98 / 3.53 (2.75 / 4.50 / 3.35) | 96 / 67 / 18 | 0 / 0 / 0 (1 / 0 / 0) |
| SAGA, permutations | 1.26 / 1.02 / 0.94 (0.95 / 0.91 / 0.88) | 2.72 / 4.11 / 3.27 (2.05 / 3.66 / 3.06) | 97 / 67 / 21 | 0 / 0 / 0 (3 / 0 / 0) |
| SAGA, half of the draws by curvature | 0.91 / 0.93 / 0.97 (0.91 / 0.93 / 0.97) | 2.36 / 3.39 / 3.32 (1.70 / 2.99 / 3.15) | 97 / 88 / 31 | 0 / 0 / 0 (4 / 0 / 0) |
| SAG, line search | 0.99 / 0.98 / 0.95 (0.83 / 0.90 / 0.92) | 3.68 / 4.71 / 4.49 (3.08 / 4.33 / 4.32) | 97 / 82 / 32 | 0 / 0 / 0 (0 / 0 / 0) |
| SAG, fixed step | 1.06 / 1.01 / 0.93 (0.89 / 0.93 / 0.89) | 3.61 / 4.99 / 3.80 (3.01 / 4.59 / 3.62) | 100 / 78 / 22 | 0 / 0 / 0 (0 / 0 / 0) |
| loopless SVRG | 1.04 / 0.97 / 0.82 (0.93 / 0.90 / 0.77) | 5.62 / 6.77 / 3.51 (5.06 / 6.37 / 3.32) | 92 / 66 / 12 | 0 / 0 / 0 (0 / 0 / 0) |
| loopless Katyusha | 1.02 / 0.96 / 0.94 (0.92 / 0.90 / 0.90) | 5.54 / 6.37 / 4.22 (5.00 / 6.01 / 4.05) | 96 / 71 / 21 | 0 / 0 / 0 (0 / 0 / 0) |
| Point-SAGA | 1.31 / 1.10 / 1.05 (0.92 / 0.93 / 0.99) | 1.86 / 2.13 / 2.67 (1.31 / 1.79 / 2.53) | 100 / 100 / 83 | 0 / 0 / 0 (4 / 2 / 0) |
| BS-Point-SAGA | 1.30 / 1.10 / 1.05 (0.92 / 0.92 / 0.99) | 1.86 / 2.10 / 2.70 (1.31 / 1.76 / 2.55) | 100 / 100 / 82 | 0 / 0 / 0 (4 / 2 / 0) |
| BS-Point-SAGA, one permutation per pass (not the paper's order) | 1.48 / 1.18 / 1.10 (0.94 / 0.94 / 1.02) | 1.46 / 1.59 / 2.17 (0.93 / 1.27 / 2.02) | 100 / 100 / 89 | 2 / 1 / 0 (18 / 5 / 0) |
| the same with the fitted own step (rule 1 of R2) | 1.50 / 1.21 / 1.11 (0.96 / 0.95 / 1.02) | 1.49 / 1.49 / 1.94 (0.96 / 1.17 / 1.79) | 100 / 100 / 89 | 1 / 1 / 0 (17 / 7 / 1) |
| SPDHG, uniform sampling | 1.23 / 1.03 / 1.04 (0.92 / 0.91 / 0.98) | 2.32 / 2.80 / 3.11 (1.73 / 2.45 / 2.95) | 100 / 97 / 58 | 0 / 0 / 0 (2 / 0 / 0) |
| SPDHG, optimal sampling | 0.98 / 0.96 / 1.00 (0.98 / 0.96 / 1.00) | 1.80 / 2.03 / 2.44 (1.22 / 1.68 / 2.30) | 100 / 100 / 94 | 0 / 0 / 0 (5 / 2 / 0) |
| DA-SPDHG, growing step | 1.13 / 1.02 / 1.05 (0.92 / 0.93 / 1.00) | 3.17 / 3.94 / 3.52 (2.59 / 3.59 / 3.35) | 97 / 94 / 38 | 0 / 0 / 0 (0 / 0 / 0) |
| implicit SGD, no table | 1.09 / 0.98 / - (0.88 / 0.87 / -) | 3.94 / 6.44 / - (3.17 / 5.73 / -) | 94 / 36 / 0 | 0 / 0 / 0 (1 / 1 / 0) |

| pairs of methods, each at its best constant step for the problem and the gap | reads / reads, tuned | both arrive on | fewer reads on | more reads on | both at the published step |
|---|---|---|---|---|---|
| BS-Point-SAGA / Point-SAGA | 1.00 / 0.99 / 1.01 | 32 / 32 / 25 | 2 / 5 / 4 | 2 / 2 / 7 | 1.01 / 1.02 / 1.00 |
| BS-Point-SAGA / Point-SAGA, our metric | 1.00 / 0.99 / 1.01 | 32 / 32 / 27 | 1 / 6 / 4 | 2 / 1 / 9 | 1.02 / 1.02 / 1.01 |
| one permutation per pass / draws with replacement (BS-Point-SAGA) | 0.69 / 0.71 / 0.75 | 32 / 32 / 25 | 30 / 31 / 27 | 0 / 1 / 0 | 0.74 / 0.80 / 0.84 |
| one permutation per pass / draws with replacement (BS-Point-SAGA), our metric | 0.79 / 0.76 / 0.79 | 32 / 32 / 27 | 29 / 30 / 28 | 2 / 0 / 1 | 0.80 / 0.82 / 0.88 |
| one permutation per pass / draws with replacement (SAGA) | 0.73 / 0.85 / 0.84 | 31 / 21 / 6 | 29 / 20 / 6 | 1 / 3 / 0 | 1.04 / 1.02 / 1.05 |
| one permutation per pass / draws with replacement (SAGA), our metric | 0.80 / 0.86 / 0.83 | 31 / 19 / 6 | 27 / 19 / 6 | 1 / 4 / 1 | 0.93 / 1.02 / 1.03 |
| one permutation per pass / draws with replacement (dual coordinate ascent) | 0.72 / 0.77 / 0.75 | 27 / 22 / 6 | 29 / 23 / 8 | 0 / 1 / 0 | 0.72 / 0.78 / 0.77 |
| fitted own step / own step = drift step (BS-Point-SAGA, permutations) | 1.01 / 0.92 / 0.87 | 32 / 32 / 27 | 10 / 23 / 26 | 8 / 2 / 2 | 0.97 / 0.88 / 0.88 |
| fitted own step / own step = drift step (BS-Point-SAGA, permutations), our metric | 1.02 / 0.94 / 0.89 | 32 / 32 / 29 | 7 / 21 / 22 | 13 / 2 / 1 | 0.97 / 0.91 / 0.89 |

### BIG, ridge 1/n: 17 problems, at most 16 reads

R2 arrives in 100 / 100 / 94 % of its runs; geometric mean of its reads 0.73 / 1.63 / 4.65; reads / reads of tuned Adam 0.78 / 0.41 / 0.09.

| method, data as given | reads / reads of R2 | both arrive on | runs that arrive, % | fewer reads than R2 on | published setting | step x 2 (lost) | step / 2 (lost) | choice at the edge |
|---|---|---|---|---|---|---|---|---|
| **R1 (psa_clean), no tuning** | 1.00 / 1.16 / 1.29 | 17 / 17 / 16 | 100 / 100 / 94 | 1 / 0 / 0 | | | | |
| SAGA, uniform draws | 1.26 / 1.80 / 2.40 | 16 / 13 / 7 | 94 / 76 / 41 | 2 / 1 / 0 | 3.87 / 2.86 / 2.82 | 1.25 / 1.84 / 1.10 (2 / 2 / 5) | 1.54 / 1.47 / 1.34 (0 / 1 / 3) | 1 / 1 / 1 |
| SAGA, permutations | 1.06 / 1.83 / 2.14 | 16 / 13 / 7 | 94 / 76 / 40 | 3 / 0 / 0 | 2.70 / 2.86 / 2.14 | 1.89 / 1.50 / 1.51 (1 / 3 / 5) | 1.42 / 1.47 / 1.22 (0 / 1 / 5) | 1 / 1 / 0 |
| SAGA, half of the draws by curvature | 2.47 / 2.50 / 2.85 | 17 / 17 / 9 | 100 / 100 / 53 | 0 / 0 / 0 | 4.03 / 3.73 / 2.69 | 1.11 / 1.44 / 1.04 (7 / 5 / 4) | 1.20 / 1.24 / 1.12 (0 / 1 / 5) | 0 / 0 / 0 |
| SAG, line search | 3.36 / 3.78 / 3.49 | 16 / 13 / 5 | 96 / 76 / 33 | 0 / 0 / 0 | 4.77 / 4.08 / 3.94 | 1.30 / 1.16 / 1.05 (0 / 0 / 3) | 1.35 / 1.21 / 1.11 (0 / 1 / 2) | 2 / 3 / 1 |
| SAG, fixed step | 2.82 / 3.66 / 3.26 | 16 / 13 / 7 | 94 / 76 / 38 | 0 / 0 / 0 | 5.26 / 4.20 / 3.81 | 1.48 / 1.28 / 1.16 (0 / 2 / 2) | 1.35 / 1.15 / 1.05 (0 / 1 / 6) | 2 / 0 / 0 |
| loopless SVRG | 5.46 / 5.69 / 3.13 | 16 / 12 / 4 | 93 / 66 / 24 | 0 / 0 / 0 | 12.74 / 8.74 / 3.68 | 1.38 / 1.39 / 1.12 (0 / 6 / 2) | 1.14 / 0.93 / 1.06 (0 / 2 / 1) | 8 / 2 / 0 |
| loopless Katyusha | 5.73 / 5.66 / 4.06 | 16 / 12 / 3 | 95 / 67 / 16 | 0 / 0 / 0 | 8.18 / 7.51 / 3.37 | 1.15 / 1.14 / 0.97 (0 / 4 / 1) | 1.25 / 1.00 / 1.05 (0 / 1 / 2) | 9 / 2 / 2 |
| Point-SAGA | 1.01 / 1.66 / 2.33 | 17 / 17 / 11 | 100 / 100 / 65 | 6 / 2 / 0 | 1.93 / 2.84 / 2.74 | 1.26 / 1.30 / 1.13 (0 / 0 / 2) | 1.15 / 1.19 / 1.26 (0 / 0 / 5) | 0 / 0 / 0 |
| BS-Point-SAGA | 0.98 / 1.70 / 2.36 | 17 / 17 / 11 | 100 / 100 / 65 | 6 / 2 / 0 | 1.98 / 2.78 / 2.66 | 1.13 / 1.21 / 1.10 (0 / 0 / 2) | 1.18 / 1.22 / 1.11 (0 / 0 / 5) | 0 / 0 / 0 |
| BS-Point-SAGA, one permutation per pass (not the paper's order) | 0.99 / 1.40 / 1.60 | 17 / 17 / 11 | 100 / 100 / 65 | 4 / 1 / 0 | 2.06 / 2.37 / 2.23 | 1.09 / 1.12 / 1.37 (0 / 0 / 1) | 1.33 / 1.42 / 1.45 (0 / 0 / 2) | 0 / 0 / 0 |
| the same with the fitted own step (rule 1 of R2) | 1.01 / 1.43 / 1.48 | 17 / 17 / 12 | 100 / 100 / 71 | 3 / 2 / 1 | 2.03 / 2.13 / 1.98 | 1.06 / 1.10 / 1.37 (0 / 0 / 3) | 1.34 / 1.22 / 1.30 (0 / 0 / 3) | 0 / 0 / 0 |
| SPDHG, uniform sampling | 1.19 / 1.87 / 2.39 | 16 / 15 / 10 | 94 / 88 / 60 | 5 / 1 / 0 | 4.11 / 4.93 / 4.13 | 1.52 / 1.22 / 1.12 (1 / 1 / 0) | 1.29 / 1.35 / 1.36 (0 / 1 / 4) | 5 / 3 / 3 |
| SPDHG, optimal sampling | 2.36 / 2.06 / 2.53 | 17 / 17 / 12 | 100 / 100 / 71 | 0 / 0 / 0 | 3.79 / 3.36 / 2.95 | 1.12 / 1.14 / 1.12 | 1.09 / 1.16 / 1.16 (0 / 0 / 2) | 0 / 0 / 1 |
| DA-SPDHG, growing step | 2.35 / 2.62 / 2.62 | 16 / 13 / 7 | 94 / 76 / 38 | 1 / 0 / 0 | 3.52 / 3.36 / - | 1.21 / 1.30 / 1.06 (0 / 1 / 3) | 1.20 / 1.18 / 1.14 (0 / 0 / 3) | 3 / 8 / 5 |
| dual coordinate ascent, draws | 3.12 / 4.49 / 3.26 | 12 / 8 / 2 | 71 / 46 / 12 | 1 / 1 / 0 | 3.12 / 4.49 / 3.26 | no constant | | |
| dual coordinate ascent, permutations | 3.20 / 3.82 / 2.64 | 12 / 8 / 2 | 71 / 47 / 12 | 1 / 1 / 0 | 3.16 / 3.82 / 2.64 | no constant | | |
| implicit SGD, no table | 1.18 / 3.61 / - | 17 / 10 / 0 | 100 / 56 / 0 | 4 / 1 / 0 | 4.02 / 8.87 / - | 1.16 / 1.38 / - (0 / 2 / 0) | 1.45 / 1.55 / - (0 / 3 / 0) | 6 / 8 / 0 |
| *best of all for each problem and gap: published* | 0.86 / 1.34 / 2.00 | 17 / 17 / 12 | 100 / 100 / 71 | 8 / 2 / 0 | | | | |
| *best of all for each problem and gap: published, and the two variants of BS-Point-SAGA* | 0.86 / 1.15 / 1.47 | 17 / 17 / 13 | 100 / 100 / 76 | 8 / 3 / 1 | | | | |
| *best of all for each problem and gap: published, metric charged* | 0.85 / 1.31 / 2.01 | 17 / 17 / 13 | 100 / 100 / 76 | 8 / 2 / 0 | | | | |
| *best of all for each problem and gap: published, metric free* | 0.64 / 1.09 / 1.89 | 17 / 17 / 13 | 100 / 100 / 76 | 10 / 4 / 0 | | | | |

The best published method is, on the data as given: at 1e-2: Point-SAGA 5, SAGA, uniform draws 4, SAGA, permutations 3, dual coordinate ascent, draws 1; at 1e-3: SAGA, permutations 7, Point-SAGA 4, SPDHG, optimal sampling 3, SAGA, uniform draws 2; at 1e-6: Point-SAGA 4, SPDHG, optimal sampling 3, SAGA, permutations 2, SAGA, uniform draws 2.

Counted with any difference instead of 0.055 read, the best published method of each problem reads less than R2 on 13 / 2 / 0 problems. Where a published method, tuned, reads less than R2 (its reads against those of R2): at 1e-2: cc18_14952 0.50 against 0.77, mushrooms 0.10 against 0.29, shuttle 1.00 against 1.25, cc18_32 1.00 against 1.26, cc18_6 1.00 against 1.25, ijcnn1 0.10 against 0.27, w8a 1.25 against 1.50, seismic 0.75 against 1.00; at 1e-3: mushrooms 0.50 against 1.26, ijcnn1 0.75 against 1.25; at 1e-6: nowhere.

| the same methods in our metric | reads / own reads on the data as given (metric free) | reads / reads of R2 (metric free) | runs that arrive, % | fewer reads than R2 on (metric free) |
|---|---|---|---|---|
| SAGA, uniform draws | 2.53 / 1.42 / 1.11 (1.01 / 0.92 / 1.00) | 3.19 / 2.56 / 2.66 (1.28 / 1.65 / 2.40) | 94 / 76 / 40 | 0 / 0 / 0 (2 / 1 / 0) |
| SAGA, permutations | 2.61 / 1.31 / 1.11 (0.98 / 0.82 / 0.97) | 2.76 / 2.40 / 2.38 (1.04 / 1.50 / 2.07) | 94 / 76 / 41 | 0 / 0 / 0 (2 / 1 / 0) |
| SAGA, half of the draws by curvature | 0.99 / 0.97 / 1.00 (0.99 / 0.97 / 1.00) | 2.44 / 2.43 / 2.84 (0.77 / 1.63 / 2.59) | 100 / 100 / 53 | 1 / 0 / 0 (7 / 1 / 0) |
| SAG, line search | 1.46 / 1.10 / 1.04 (0.90 / 0.89 / 0.96) | 4.91 / 4.15 / 3.65 (3.03 / 3.35 / 3.36) | 94 / 76 / 33 | 0 / 0 / 0 (0 / 0 / 0) |
| SAG, fixed step | 1.65 / 1.14 / 1.02 (1.07 / 0.93 / 0.94) | 4.64 / 4.19 / 3.34 (3.02 / 3.39 / 3.08) | 94 / 79 / 39 | 0 / 0 / 0 (0 / 0 / 0) |
| loopless SVRG | 1.29 / 1.04 / 0.95 (0.99 / 0.90 / 0.85) | 7.07 / 5.91 / 2.96 (5.40 / 5.10 / 2.66) | 94 / 68 / 24 | 0 / 0 / 0 (0 / 0 / 0) |
| loopless Katyusha | 1.28 / 1.11 / 0.93 (1.00 / 0.98 / 0.84) | 7.37 / 6.50 / 3.83 (5.80 / 5.74 / 3.46) | 98 / 67 / 16 | 0 / 0 / 0 (0 / 0 / 0) |
| Point-SAGA | 2.57 / 1.44 / 1.10 (0.92 / 0.94 / 0.99) | 2.61 / 2.38 / 2.57 (0.93 / 1.56 / 2.32) | 100 / 100 / 65 | 0 / 0 / 0 (6 / 2 / 0) |
| BS-Point-SAGA | 2.64 / 1.40 / 1.10 (0.93 / 0.92 / 0.99) | 2.59 / 2.38 / 2.58 (0.91 / 1.56 / 2.33) | 100 / 100 / 65 | 0 / 0 / 0 (6 / 2 / 0) |
| BS-Point-SAGA, one permutation per pass (not the paper's order) | 2.57 / 1.42 / 1.13 (0.95 / 0.87 / 0.97) | 2.56 / 1.98 / 1.81 (0.95 / 1.21 / 1.54) | 100 / 100 / 65 | 0 / 0 / 0 (5 / 2 / 0) |
| the same with the fitted own step (rule 1 of R2) | 2.55 / 1.38 / 1.09 (0.95 / 0.85 / 0.93) | 2.57 / 1.97 / 1.62 (0.96 / 1.21 / 1.37) | 100 / 100 / 71 | 0 / 0 / 0 (4 / 3 / 1) |
| SPDHG, uniform sampling | 2.51 / 1.42 / 1.10 (0.96 / 0.94 / 0.99) | 3.00 / 2.64 / 2.62 (1.15 / 1.75 / 2.36) | 94 / 88 / 60 | 0 / 0 / 0 (5 / 1 / 0) |
| SPDHG, optimal sampling | 0.98 / 0.95 / 0.97 (0.98 / 0.95 / 0.97) | 2.31 / 1.97 / 2.45 (0.74 / 1.20 / 2.21) | 100 / 100 / 76 | 0 / 0 / 0 (9 / 3 / 0) |
| DA-SPDHG, growing step | 1.87 / 1.44 / 1.37 (0.99 / 1.11 / 1.24) | 4.41 / 3.77 / 3.26 (2.32 / 2.92 / 2.96) | 94 / 76 / 24 | 0 / 0 / 0 (1 / 0 / 0) |
| implicit SGD, no table | 2.55 / 1.30 / - (0.95 / 0.88 / -) | 3.00 / 4.70 / - (1.12 / 3.16 / -) | 100 / 55 / 0 | 0 / 0 / 0 (4 / 2 / 0) |

| pairs of methods, each at its best constant step for the problem and the gap | reads / reads, tuned | both arrive on | fewer reads on | more reads on | both at the published step |
|---|---|---|---|---|---|
| BS-Point-SAGA / Point-SAGA | 0.97 / 1.02 / 1.01 | 17 / 17 / 11 | 1 / 0 / 0 | 1 / 1 / 3 | 1.02 / 0.98 / 0.97 |
| BS-Point-SAGA / Point-SAGA, our metric | 0.99 / 1.00 / 1.01 | 17 / 17 / 11 | 1 / 0 / 1 | 0 / 0 / 3 | 1.01 / 1.00 / 0.97 |
| one permutation per pass / draws with replacement (BS-Point-SAGA) | 1.01 / 0.82 / 0.68 | 17 / 17 / 11 | 5 / 14 / 11 | 4 / 3 / 0 | 1.04 / 0.81 / 0.73 |
| one permutation per pass / draws with replacement (BS-Point-SAGA), our metric | 0.99 / 0.83 / 0.70 | 17 / 17 / 11 | 5 / 14 / 11 | 4 / 1 / 0 | 1.03 / 0.82 / 0.77 |
| one permutation per pass / draws with replacement (SAGA) | 0.84 / 1.01 / 0.83 | 16 / 13 / 6 | 6 / 8 / 4 | 0 / 3 / 3 | 0.70 / 1.00 / 0.89 |
| one permutation per pass / draws with replacement (SAGA), our metric | 0.87 / 0.94 / 0.82 | 16 / 13 / 6 | 6 / 8 / 4 | 0 / 2 / 2 | 0.84 / 0.96 / 0.79 |
| one permutation per pass / draws with replacement (dual coordinate ascent) | 1.03 / 0.85 / 0.81 | 12 / 8 / 2 | 5 / 8 / 2 | 3 / 0 / 0 | 1.01 / 0.85 / 0.81 |
| fitted own step / own step = drift step (BS-Point-SAGA, permutations) | 1.01 / 1.02 / 0.90 | 17 / 17 / 11 | 1 / 6 / 8 | 2 / 8 / 3 | 0.99 / 0.90 / 0.84 |
| fitted own step / own step = drift step (BS-Point-SAGA, permutations), our metric | 1.00 / 0.99 / 0.88 | 17 / 17 / 11 | 1 / 6 / 9 | 2 / 6 / 1 | 0.99 / 0.94 / 0.82 |

### SMALL, ridge 1e-2/n: 32 problems, at most 40 reads

R2 arrives in 97 / 97 / 79 % of its runs; geometric mean of its reads 2.99 / 5.50 / 13.57.

| method, data as given | reads / reads of R2 | both arrive on | runs that arrive, % | fewer reads than R2 on | published setting | step x 2 (lost) | step / 2 (lost) | choice at the edge |
|---|---|---|---|---|---|---|---|---|
| **R1 (psa_clean), no tuning** | 1.20 / 1.28 / 1.36 | 31 / 31 / 22 | 97 / 97 / 69 | 1 / 0 / 0 | | | | |
| SAGA, uniform draws | 3.35 / 4.02 / 5.40 | 23 / 10 / 2 | 72 / 32 / 4 | 1 / 0 / 0 | 7.39 / 11.37 / - | 1.61 / 1.44 / - (8 / 8 / 2) | 1.44 / 1.49 / 0.74 (2 / 3 / 1) | 3 / 2 / 0 |
| SAGA, permutations | 2.80 / 3.21 / 2.83 | 25 / 11 / 1 | 77 / 34 / 3 | 3 / 1 / 0 | 7.64 / 11.55 / - | 1.51 / - / - (14 / 11 / 1) | 1.61 / 1.72 / 1.30 (3 / 4 / 0) | 4 / 2 / 0 |
| SAGA, half of the draws by curvature | 3.10 / 3.40 / 3.19 | 25 / 15 / 2 | 78 / 48 / 6 | 0 / 0 / 0 | 5.94 / 5.40 / 4.53 | 1.14 / 1.10 / 1.18 (14 / 11 / 1) | 1.50 / 1.55 / 1.88 (1 / 3 / 1) | 1 / 0 / 0 |
| SAG, line search | 3.63 / 4.85 / 5.00 | 23 / 17 / 2 | 74 / 50 / 9 | 0 / 0 / 0 | 5.27 / 5.50 / 5.82 | 1.59 / 1.57 / - (5 / 7 / 2) | 1.61 / 1.51 / 1.35 (2 / 5 / 0) | 0 / 0 / 0 |
| SAG, fixed step | 3.09 / 4.60 / 3.89 | 24 / 15 / 3 | 76 / 44 / 7 | 0 / 0 / 0 | 6.26 / 3.92 / 2.69 | 1.65 / 1.28 / 1.23 (4 / 7 / 2) | 1.48 / 1.93 / - (0 / 6 / 3) | 2 / 1 / 0 |
| loopless SVRG | 5.68 / 6.83 / 4.81 | 24 / 11 / 1 | 71 / 33 / 4 | 0 / 0 / 0 | 15.73 / - / - | 1.70 / 1.59 / - (10 / 9 / 1) | 1.30 / 1.34 / - (2 / 4 / 1) | 6 / 1 / 0 |
| loopless Katyusha | 5.22 / 6.30 / 4.58 | 27 / 16 / 2 | 80 / 46 / 6 | 0 / 0 / 0 | 10.35 / 14.93 / - | 1.16 / 0.98 / - (10 / 8 / 2) | 1.11 / 1.21 / 1.17 (0 / 4 / 1) | 8 / 4 / 0 |
| Point-SAGA | 1.50 / 1.91 / 1.89 | 31 / 28 / 11 | 97 / 88 / 34 | 5 / 5 / 0 | 2.83 / 3.34 / - | 1.13 / 1.15 / 1.62 (0 / 1 / 2) | 1.15 / 1.34 / 1.26 (0 / 2 / 2) | 0 / 0 / 0 |
| BS-Point-SAGA | 1.50 / 1.91 / 1.89 | 31 / 28 / 11 | 97 / 87 / 34 | 5 / 5 / 0 | 2.82 / 3.32 / - | 1.13 / 1.15 / 1.61 (0 / 1 / 2) | 1.15 / 1.34 / 1.29 (0 / 2 / 2) | 0 / 0 / 0 |
| BS-Point-SAGA, one permutation per pass (not the paper's order) | 1.08 / 1.40 / 1.58 | 31 / 30 / 12 | 97 / 94 / 41 | 11 / 6 / 4 | 2.15 / 3.60 / - | 1.15 / 1.27 / 1.54 (0 / 3 / 3) | 1.32 / 1.29 / 1.48 (0 / 2 / 3) | 0 / 0 / 0 |
| the same with the fitted own step (rule 1 of R2) | 1.04 / 1.36 / 1.46 | 31 / 31 / 12 | 97 / 96 / 42 | 11 / 8 / 4 | 1.98 / 3.24 / - | 1.14 / 1.23 / 1.45 (0 / 4 / 3) | 1.24 / 1.30 / 1.51 (0 / 3 / 3) | 0 / 0 / 0 |
| SPDHG, uniform sampling | 2.01 / 2.36 / 2.43 | 30 / 23 / 10 | 94 / 72 / 29 | 3 / 0 / 0 | 6.33 / 5.17 / - | 1.17 / 1.24 / 1.37 (0 / 0 / 4) | 1.21 / 1.28 / 1.58 (2 / 1 / 4) | 5 / 5 / 3 |
| SPDHG, optimal sampling | 1.85 / 2.09 / 2.27 | 31 / 28 / 13 | 97 / 89 / 43 | 1 / 2 / 0 | 3.48 / 3.17 / 9.17 | 1.15 / 1.20 / 1.19 (0 / 1 / 4) | 1.14 / 1.22 / 1.43 (0 / 1 / 6) | 1 / 0 / 0 |
| DA-SPDHG, growing step | 3.19 / 3.80 / 2.93 | 28 / 22 / 4 | 86 / 67 / 12 | 0 / 0 / 0 | 4.76 / 5.86 / - | 1.19 / 1.16 / 1.33 (1 / 3 / 1) | 1.10 / 1.15 / 1.16 (0 / 2 / 0) | 11 / 9 / 3 |
| dual coordinate ascent, draws | 1.86 / 1.43 / 2.58 | 7 / 5 / 4 | 22 / 16 / 12 | 2 / 1 / 0 | 1.86 / 1.94 / 2.55 | no constant | | |
| dual coordinate ascent, permutations | 1.28 / 1.27 / 1.89 | 8 / 6 / 4 | 25 / 19 / 12 | 4 / 4 / 0 | 1.22 / 1.27 / 1.89 | no constant | | |
| implicit SGD, no table | 3.71 / 3.15 / - | 21 / 7 / 0 | 65 / 22 / 0 | 1 / 1 / 0 | 6.16 / 7.92 / - | 1.03 / 0.84 / - (1 / 2 / 0) | 1.45 / 1.57 / - (3 / 3 / 0) | 10 / 6 / 0 |
| *best of all for each problem and gap: published* | 1.32 / 1.73 / 1.97 | 31 / 29 / 14 | 97 / 89 / 44 | 7 / 6 / 0 | | | | |
| *best of all for each problem and gap: published, and the two variants of BS-Point-SAGA* | 1.00 / 1.30 / 1.55 | 31 / 31 / 14 | 97 / 96 / 47 | 13 / 8 / 5 | | | | |
| *best of all for each problem and gap: published, metric charged* | 1.27 / 1.60 / 1.84 | 31 / 30 / 16 | 97 / 93 / 49 | 7 / 6 / 0 | | | | |
| *best of all for each problem and gap: published, metric free* | 1.13 / 1.50 / 1.79 | 31 / 30 / 16 | 97 / 93 / 49 | 10 / 7 / 0 | | | | |

The best published method is, on the data as given: at 1e-2: Point-SAGA 19, SAGA, permutations 5, SPDHG, optimal sampling 4, dual coordinate ascent, permutations 3; at 1e-3: Point-SAGA 13, SPDHG, optimal sampling 9, SAGA, permutations 3, dual coordinate ascent, permutations 2; at 1e-6: Point-SAGA 9, SPDHG, optimal sampling 3, SPDHG, uniform sampling 2.

Counted with any difference instead of 0.055 read, the best published method of each problem reads less than R2 on 7 / 6 / 0 problems. Where a published method, tuned, reads less than R2 (its reads against those of R2): at 1e-2: mushrooms@1000 0.75 against 1.34, protein@800 12.00 against 15.13, cc18_28@600 3.00 against 3.12, mushrooms@4000 0.15 against 0.56, ijcnn1@1500 1.25 against 1.58, w8a@600 2.00 against 3.14, cc18_3573@1000 3.25 against 4.10; at 1e-3: mushrooms@1000 1.00 against 2.33, protein@800 19.50 against 21.11, cc18_28@600 5.00 against 5.13, mushrooms@4000 0.75 against 1.52, w8a@600 3.75 against 3.90, cc18_3573@1000 5.75 against 6.35; at 1e-6: nowhere.

| the same methods in our metric | reads / own reads on the data as given (metric free) | reads / reads of R2 (metric free) | runs that arrive, % | fewer reads than R2 on (metric free) |
|---|---|---|---|---|
| SAGA, uniform draws | 1.16 / 0.87 / 0.51 (0.97 / 0.76 / 0.48) | 3.98 / 3.73 / 2.64 (3.31 / 3.29 / 2.49) | 77 / 35 / 9 | 0 / 0 / 0 (0 / 0 / 0) |
| SAGA, permutations | 1.12 / 1.00 / 1.05 (0.84 / 0.81 / 1.00) | 3.13 / 3.19 / 2.58 (2.34 / 2.63 / 2.44) | 78 / 34 / 9 | 0 / 0 / 0 (4 / 1 / 0) |
| SAGA, half of the draws by curvature | 0.90 / 0.91 / 0.69 (0.90 / 0.91 / 0.69) | 2.67 / 3.21 / 2.07 (2.01 / 2.79 / 1.93) | 76 / 46 / 9 | 0 / 0 / 0 (4 / 0 / 0) |
| SAG, line search | 1.04 / 0.93 / 1.04 (0.89 / 0.85 / 1.00) | 3.86 / 4.35 / 4.61 (3.31 / 3.96 / 4.44) | 76 / 41 / 15 | 0 / 0 / 0 (0 / 0 / 0) |
| SAG, fixed step | 1.07 / 1.02 / 0.68 (0.89 / 0.92 / 0.64) | 3.41 / 4.20 / 3.12 (2.84 / 3.78 / 2.98) | 78 / 36 / 11 | 0 / 0 / 0 (0 / 0 / 0) |
| loopless SVRG | 1.00 / 0.88 / 1.03 (0.91 / 0.83 / 1.00) | 5.68 / 5.90 / 4.29 (5.14 / 5.51 / 4.14) | 76 / 31 / 8 | 0 / 0 / 0 (0 / 0 / 0) |
| loopless Katyusha | 1.00 / 0.99 / 0.82 (0.91 / 0.93 / 0.79) | 5.14 / 6.27 / 3.95 (4.69 / 5.91 / 3.80) | 84 / 45 / 11 | 0 / 0 / 0 (0 / 0 / 0) |
| Point-SAGA | 1.20 / 1.11 / 0.99 (0.92 / 0.97 / 0.91) | 1.80 / 2.11 / 1.97 (1.37 / 1.84 / 1.83) | 97 / 93 / 37 | 1 / 1 / 0 (7 / 3 / 0) |
| BS-Point-SAGA | 1.20 / 1.11 / 0.98 (0.91 / 0.97 / 0.91) | 1.80 / 2.10 / 1.96 (1.37 / 1.84 / 1.82) | 97 / 93 / 37 | 1 / 1 / 0 (7 / 3 / 0) |
| BS-Point-SAGA, one permutation per pass (not the paper's order) | 1.30 / 1.17 / 1.02 (0.90 / 0.98 / 0.93) | 1.41 / 1.65 / 1.58 (0.97 / 1.39 / 1.44) | 97 / 97 / 40 | 4 / 5 / 2 (13 / 7 / 4) |
| the same with the fitted own step (rule 1 of R2) | 1.32 / 1.13 / 0.97 (0.91 / 0.94 / 0.88) | 1.37 / 1.54 / 1.41 (0.95 / 1.28 / 1.27) | 97 / 97 / 41 | 5 / 5 / 2 (13 / 8 / 4) |
| SPDHG, uniform sampling | 1.14 / 1.05 / 0.95 (0.90 / 0.93 / 0.89) | 2.30 / 2.61 / 2.19 (1.81 / 2.33 / 2.05) | 94 / 79 / 25 | 1 / 1 / 0 (3 / 1 / 0) |
| SPDHG, optimal sampling | 0.93 / 0.94 / 0.93 (0.93 / 0.94 / 0.93) | 1.73 / 1.95 / 2.04 (1.26 / 1.68 / 1.92) | 97 / 92 / 44 | 1 / 2 / 0 (6 / 3 / 0) |
| DA-SPDHG, growing step | 1.07 / 0.99 / 0.85 (0.89 / 0.92 / 0.80) | 3.25 / 3.87 / 2.50 (2.74 / 3.59 / 2.36) | 86 / 67 / 12 | 0 / 0 / 0 (0 / 0 / 0) |
| implicit SGD, no table | 1.10 / 1.19 / - (0.88 / 1.02 / -) | 4.12 / 4.01 / - (3.31 / 3.45 / -) | 66 / 23 / 0 | 0 / 0 / 0 (2 / 0 / 0) |

| pairs of methods, each at its best constant step for the problem and the gap | reads / reads, tuned | both arrive on | fewer reads on | more reads on | both at the published step |
|---|---|---|---|---|---|
| BS-Point-SAGA / Point-SAGA | 1.00 / 1.00 / 1.00 | 31 / 28 / 11 | 0 / 1 / 0 | 0 / 1 / 0 | 0.99 / 0.99 / - |
| BS-Point-SAGA / Point-SAGA, our metric | 1.00 / 1.00 / 1.00 | 31 / 30 / 12 | 1 / 1 / 1 | 0 / 1 / 0 | 1.00 / 1.00 / 1.00 |
| one permutation per pass / draws with replacement (BS-Point-SAGA) | 0.72 / 0.72 / 0.78 | 31 / 28 / 11 | 29 / 29 / 12 | 0 / 0 / 1 | 0.76 / 0.87 / - |
| one permutation per pass / draws with replacement (BS-Point-SAGA), our metric | 0.78 / 0.78 / 0.81 | 31 / 30 / 12 | 30 / 29 / 12 | 0 / 0 / 1 | 0.82 / 0.83 / 0.77 |
| one permutation per pass / draws with replacement (SAGA) | 0.76 / 0.72 / 0.59 | 23 / 9 / 1 | 19 / 9 / 1 | 5 / 3 / 1 | 1.03 / 1.02 / - |
| one permutation per pass / draws with replacement (SAGA), our metric | 0.79 / 0.87 / 0.98 | 25 / 10 / 3 | 23 / 8 / 1 | 1 / 4 / 2 | 1.06 / 1.05 / - |
| one permutation per pass / draws with replacement (dual coordinate ascent) | 0.63 / 0.63 / 0.73 | 7 / 5 / 4 | 7 / 6 / 4 | 0 / 0 / 0 | 0.59 / 0.66 / 0.74 |
| fitted own step / own step = drift step (BS-Point-SAGA, permutations) | 0.96 / 0.95 / 0.94 | 31 / 30 / 13 | 15 / 24 / 10 | 3 / 2 / 2 | 0.92 / 0.90 / - |
| fitted own step / own step = drift step (BS-Point-SAGA, permutations), our metric | 0.98 / 0.94 / 0.89 | 31 / 31 / 13 | 14 / 25 / 10 | 5 / 1 / 3 | 0.94 / 0.91 / 0.83 |

