# Standard solvers compiled with the same care: who wins, and where

25 December 2026, evening. Development figures on opened data only: 32 random subsamples of 500 to 4,000 rows ("SMALL") and 17 full sets of 5,058 to 78,823 rows ("BIG"), at two ridges, 1/n and 0.01/n. A gap is (F(W) - F*) / (F(0) - F*).
Every table is made by one script from the raw files of the race.

## Overview

- **Six standard solvers of the same problem were written in C with the same care as the compiled Adam**: Newton, Newton with a sampled Hessian, Bohning's fixed bound followed by Newton, L-BFGS, L-BFGS with scaled columns, trust-region
  Newton (TRON). They were raced in seconds against the tuned compiled Adam and the compiled row method (rules R2), in the same process, on one core.
- **Fastest of the eight methods, number of cells at 1e-2 / 1e-3 / 1e-6.** SMALL, 32 cells: row method 19 / 27 / 28 (1/n) and 20 / 26 / 26 (0.01/n), tuned Adam 12 / 1 / 0 and 10 / 2 / 0, the six solvers together 1 / 4 / 4 and 2 / 4 / 6. BIG, 17 sets: row method 3 / 12 / 17 and
  5 / 12 / 17, tuned Adam 14 / 5 / 0 and 12 / 5 / 0, the six solvers 0.
- **On the 17 full sets no solver is faster than the row method on any set, at any of the three gaps, at either ridge.** The fastest of the six, chosen afterwards on each set, takes 6.5 / 5.7 / 6.1 times the time of the row method to
  1e-2 / 1e-3 / 1e-6 at the ridge 1/n, and 6.8 / 6.0 / 4.2 times at 0.01/n (geometric means).
- **On the 32 subsamples the fastest of the six solvers beats the row method on 2 / 4 / 4 cells (1/n) and 4 / 4 / 6 cells (0.01/n)**: a Newton method when there are very few columns (the two subsamples of codrna, d = 8, two classes: up to
  2.0 times faster at 1/n, 3.5 at 0.01/n); L-BFGS on one well conditioned set (the two subsamples of ijcnn1, d = 22: 1.1 to 1.5 times) and once at 1e-2 (protein@800: 1.1); Bohning then Newton at 1e-6 and the small ridge on seismic@1000 (1.4) and
  protein@1500 (not reached by the row method in 200 reads). Over the 32 cells the fastest solver takes 2.1 to 2.8 times the time of the row method.
- **Against tuned Adam** (tuning not counted): on SMALL, L-BFGS takes 2.2 and 2.0 times its time at 1e-2 and 1.07 and 1.08 times at 1e-3 (1/n and 0.01/n); at 1e-6 Adam arrives on 2 of 32 cells, L-BFGS on 32 and 31. On BIG, L-BFGS takes 9.4 and 8.8 times
  Adam's time at 1e-2, 5.5 and 3.9 times at 1e-3.
- **The rule in n, d, K**: Newton pays d^2 K (K-1) / 4 products per row and iteration for its Hessian, the row method a multiple of d K per read. So Newton wins below a number of columns that falls quickly with K and with n (table "Largest d"): for two classes and 1,000 rows
  d = 9 / 13 / 24 at the three gaps (1/n), 14 / 16 / 42 (0.01/n); with three classes 2.2 to 3 times less; for two classes and 20,000 rows 3 / 6 / 13 and 3 / 4 / 17. For L-BFGS there is no such rule: it wins when the problem is well conditioned, which n, d, K do not say.
- **Check of the rule, and a warning.** With the datasets left out in turn, the rule says which of Newton and the row method is the faster on 277 of 288 pairs (cell, gap); but "always the row method" is right on 273, since the opened sets have few small shapes. So 128 made-up
  problems with 4 to 45 columns were run afterwards (n = 600, 3,000, 10,000, 40,000; easy ones: L-BFGS needs about 11 iterations to 1e-6, against 49 and 115 on the opened subsamples). The rule announces Newton too often: right on 59 of 64 at 1e-6 below 5,000 rows, on 44 of 64 above;
  at 1e-2 and 1e-3 together 64 announced, 12 measured, because the row method also reads less on easy problems. Its lists are upper estimates there.
- **On these easy problems with few columns L-BFGS often beats the row method when there are few rows**: at 1e-6 on 32 / 29 / 23 / 3 of 32 problems for n = 600 / 3,000 / 10,000 / 40,000 (0.43 to 0.67 of its time below 5,000 rows, about equal at 10,000, 1.4 to 1.5 times at 40,000), at 1e-3 on 28 / 16 / 0 / 0, at 1e-2 on 23 / 2 / 0 / 0.
  So the advantage of the row method over the standard solvers comes with many rows, many columns or classes, or a bad conditioning; it is not general.
- **Final test (from the public sizes only)**: of the 72 tasks, Newton is predicted before the row method on 5 / 8 / 12 tasks (1/n) and 7 / 7 / 19 tasks (0.01/n) at 1e-2 / 1e-3 / 1e-6, nearly all with two classes and few columns; they are named below. L-BFGS can also win there, and on
  other small tasks if they are easy: 24 of the 47 tasks below 5,000 rows have the sizes of the made-up problems (d Ke at most 72, with Ke = 1 for two classes and K otherwise). What the measures support in advance is "faster than the standard solvers at 1e-2 and 1e-3 from 5,000 rows" (17 of 17 opened
  sets at both ridges, and all the 64 made-up problems with 10,000 and 40,000 rows; 25 tasks of the final test). Below 5,000 rows, and at 1e-6 with few columns, it must be left to the measure: L-BFGS and Newton should both be timed in the final test.

## What was compared, and how

- Solvers: `solvers.c`, `solvers.py`. Start W = 0. Newton: exact Hessian by an own kernel (one triangle, class pair by class pair, (K-1) d unknowns), Cholesky factor by LAPACK, halving line search on F. Sampled Hessian: max(n/16, 10 (K-1) d) rows, doubled at every iteration.
  Bohning: the fixed matrix X'X / (2n) or its two-class form, one factorization, then Newton as soon as a step of the bound pays less. L-BFGS: memory 10, strong Wolfe line search, two products with X per iteration whatever the number of trial steps. TRON: the algorithm and constants of LIBLINEAR.
  Newton with a full matrix is not run above 1,500 unknowns. Own vector exponential and logarithm; single precision first, double as soon as the progress per iteration asks for it; the state is always in double.
- Seconds: from the raw array of doubles to the iterate, conversion and allocations included, computation of the gaps excluded; one core per process (5,400 or 5,500 MHz). BIG: one process alone on the machine. SMALL: four processes at a time on an otherwise empty machine.
  Solvers: deterministic, median of 9 (SMALL) or 3 (BIG) repetitions; sampled Hessian: median of three seeds on SMALL, one seed on BIG. Tuned Adam and row method: median over the seeds 10 to 16.
- Tuned Adam: per cell, ridge and gap the best of the grid of the design (stage 1 on two seeds, the 12 best again on seeds 2 to 6; seeds 10 to 16 measured here); its time at a gap is the smallest among the settings chosen for that gap and for the tighter ones. The time of the tuning is not counted.
- Row method: the compiled codes of the rules R2 as they were at 18:53 (psa_k2_final for two classes, psa_kn_final otherwise). Both treat the rows of a block at the same point, eight at a time, with the measured damping, because this costs less time than one row after the other. At most 200 reads.

## Checks of the solvers

- Against independent codes in double precision: Newton makes the same number of iterations to 1e-2, 1e-3 and 1e-6 as a Newton method in numpy on all the 54 cells of SMALL (both ridges) where both were run, and 0.99 times as many on 14 full sets; L-BFGS / scipy's L-BFGS-B (memory 10):
  1.03 / 1.02 / 1.01 on 64 cells of SMALL, 1.01 / 0.99 / 1.01 on 17 full sets.
- The Hessian kernel runs at about 70 multiply-adds per ns, 80 % of the largest rate of the core in single precision (88): a better kernel cannot shorten the Hessian term by more than a fifth. Even if all the time of Newton were divided by two, it would be the fastest
  on at most 8 of 32 subsamples and 2 of 17 full sets (table "Sensitivity").
- Newton does not reach 1e-2 on the full set sensorless (11 classes) in 80 iterations: the numpy Newton in double precision does not either (gap 0.026 after 80 iterations). It is the damped Newton method started from zero, not the code; after Bohning's bound it arrives at 1/n.

## Limits

- **Measuring several processes at a time falsifies this comparison on full sets.** With eight processes on one machine the full sets are 4 to 10 times slower and the methods that sweep all the rows suffer more: on seven sets, relative to the row method, L-BFGS and TRON looked 1.2 to 1.4 times slower than they are.
  The files of those first races are not used here (exception: the made-up problems with 10,000 and 40,000 rows were run four at a time on slow cores, 4,300 MHz, of a shared machine; their data fit in the third cache); the final test must time one process at a time.
- The solvers have no tuning, tuned Adam has one per cell: "tuned Adam" is an optimistic opponent. "Fastest of the six solvers" is chosen after the fact and is optimistic too.
- The sampled Hessian is a simple version (doubling sample, no safeguard): on wide data (w8a, cc18_7592) its first steps are bad and it is slower than Newton.
- The rule uses medians of iterations and reads over the cells of a group; it knows nothing about the conditioning. The tasks of the final test are placed by their sizes only.
- The made-up problems follow one recipe (correlated normal columns, or the same with heavy-tailed rows, standardized; labels of a softmax model). They show that easy problems exist where L-BFGS wins; they do not say how many tasks of the final test are easy. One draw of the data per problem.
- The 1.2 to 1.4 of the first point also mixes two kinds of cores (the eight processes ran on slow cores, the single one on a fast core).

## Adding the solvers to the final test

The files `solvers.c`, `solvers.py`, `test_solvers.py` go to adam/recognized as they are (they are in the private folder of this agent, subfolder final). One entry of a plan of timing.py per method:
`{"stack": "compiled", "label": "lbfgs", "entry": "adam/recognized/solvers.py:timing_entry", "cfg": {"method": "lbfgs"}}`, with the methods newton, newton_sub, bohning, lbfgs, lbfgs_d, tron. The entry gives [reads, seconds, gap] after every iteration, stops at the limit `seconds`
of the plan, and gives no line when the method does not apply (sparse data; more than 1,500 unknowns for the three Newton forms). `test_solvers.py`: no failure, about ten seconds; `timing.run_entry` accepts the entries (tried on a made-up problem).

## Who is the fastest

Number of cells where each method is the fastest of the eight. The row method is counted once: (a) compiled code of the rules R2; (b) the fastest of its two compiled versions of the earlier rules.

| set | row method | gap | tuned Adam | row method | Newton | Newton, sampled Hessian | Bohning, then Newton | L-BFGS | L-BFGS, scaled columns | TRON |
|---|---|---|---|---|---|---|---|---|---|---|
| SMALL, ridge 1/n (32 cells) | (a) | 1e-2 | 12 | 19 | 0 | 0 | 0 | 1 | 0 | 0 |
| SMALL, ridge 1/n (32 cells) | (a) | 1e-3 | 1 | 27 | 0 | 2 | 0 | 2 | 0 | 0 |
| SMALL, ridge 1/n (32 cells) | (a) | 1e-6 | 0 | 28 | 1 | 1 | 0 | 1 | 1 | 0 |
| SMALL, ridge 1/n (32 cells) | (b) | 1e-2 | 21 | 7 | 0 | 2 | 0 | 1 | 1 | 0 |
| SMALL, ridge 1/n (32 cells) | (b) | 1e-3 | 3 | 22 | 0 | 2 | 0 | 4 | 1 | 0 |
| SMALL, ridge 1/n (32 cells) | (b) | 1e-6 | 0 | 25 | 1 | 1 | 0 | 4 | 1 | 0 |
| SMALL, ridge 0.01/n (32 cells) | (a) | 1e-2 | 10 | 20 | 0 | 1 | 0 | 1 | 0 | 0 |
| SMALL, ridge 0.01/n (32 cells) | (a) | 1e-3 | 2 | 26 | 0 | 2 | 0 | 2 | 0 | 0 |
| SMALL, ridge 0.01/n (32 cells) | (a) | 1e-6 | 0 | 26 | 0 | 2 | 2 | 2 | 0 | 0 |
| SMALL, ridge 0.01/n (32 cells) | (b) | 1e-2 | 22 | 5 | 0 | 1 | 1 | 2 | 1 | 0 |
| SMALL, ridge 0.01/n (32 cells) | (b) | 1e-3 | 7 | 16 | 0 | 2 | 1 | 3 | 3 | 0 |
| SMALL, ridge 0.01/n (32 cells) | (b) | 1e-6 | 0 | 21 | 0 | 3 | 4 | 3 | 1 | 0 |
| BIG, ridge 1/n (17 cells) | (a) | 1e-2 | 14 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 1/n (17 cells) | (a) | 1e-3 | 5 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 1/n (17 cells) | (a) | 1e-6 | 0 | 17 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 1/n (17 cells) | (b) | 1e-2 | 14 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 1/n (17 cells) | (b) | 1e-3 | 7 | 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 1/n (17 cells) | (b) | 1e-6 | 0 | 15 | 0 | 2 | 0 | 0 | 0 | 0 |
| BIG, ridge 0.01/n (17 cells) | (a) | 1e-2 | 12 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 0.01/n (17 cells) | (a) | 1e-3 | 5 | 12 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 0.01/n (17 cells) | (a) | 1e-6 | 0 | 17 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 0.01/n (17 cells) | (b) | 1e-2 | 13 | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 0.01/n (17 cells) | (b) | 1e-3 | 6 | 11 | 0 | 0 | 0 | 0 | 0 | 0 |
| BIG, ridge 0.01/n (17 cells) | (b) | 1e-6 | 0 | 14 | 0 | 2 | 1 | 0 | 0 | 0 |

## Ratios of times

Geometric mean of (milliseconds of the method) / (milliseconds of the row method: compiled code of the rules R2) over the cells where both arrive; in brackets: cells where the method is the faster of the two, of the cells where both arrive; +k: k cells where only the method arrives; -k: k cells where only the row method arrives. The fastest of the six solvers: on each cell and gap, chosen afterwards (a lower bound for any choice of a solver). Lines (b): the reference is the fastest of its two compiled versions of the earlier rules.

| set | method | 1e-2 | 1e-3 | 1e-6 |
|---|---|---|---|---|
| SMALL, ridge 1/n | tuned Adam | 1.09 (13 of 32) | 2.36 (1 of 29; -3) | 6.30 (0 of 2; -30) |
| SMALL, ridge 1/n | Newton | 12.41 (0 of 31; -1) | 10.82 (2 of 31; -1) | 6.96 (4 of 31; -1) |
| SMALL, ridge 1/n | Newton, sampled Hessian | 12.03 (0 of 31; -1) | 10.55 (2 of 31; -1) | 7.02 (4 of 31; -1) |
| SMALL, ridge 1/n | Bohning, then Newton | 9.73 (0 of 31; -1) | 8.99 (1 of 31; -1) | 6.46 (3 of 31; -1) |
| SMALL, ridge 1/n | L-BFGS | 2.38 (2 of 32) | 2.57 (2 of 32) | 3.21 (2 of 32) |
| SMALL, ridge 1/n | L-BFGS, scaled columns | 2.49 (2 of 32) | 2.75 (2 of 32) | 3.65 (2 of 32) |
| SMALL, ridge 1/n | TRON | 5.06 (0 of 32) | 4.78 (0 of 32) | 3.87 (4 of 32) |
| SMALL, ridge 1/n | the fastest of the six solvers | 2.16 (2 of 32) | 2.36 (4 of 32) | 2.75 (4 of 32) |
| SMALL, ridge 1/n | (b) the fastest of the six solvers | 1.69 (8 of 32) | 1.63 (7 of 32) | 1.66 (7 of 32) |
| SMALL, ridge 1/n | (b) tuned Adam | 0.85 (22 of 32) | 1.66 (5 of 29; -3) | 4.19 (0 of 2; -30) |
| SMALL, ridge 0.01/n | tuned Adam | 1.20 (10 of 31; -1) | 1.99 (2 of 24; -8) | 6.18 (0 of 2; -29) |
| SMALL, ridge 0.01/n | Newton | 9.84 (1 of 31; -1) | 7.74 (2 of 31; -1) | 4.37 (5 of 30; +1; -1) |
| SMALL, ridge 0.01/n | Newton, sampled Hessian | 9.84 (1 of 31; -1) | 7.59 (2 of 31; -1) | 4.34 (5 of 30; +1; -1) |
| SMALL, ridge 0.01/n | Bohning, then Newton | 7.70 (0 of 31; -1) | 6.91 (1 of 31; -1) | 4.01 (5 of 29; +1; -2) |
| SMALL, ridge 0.01/n | L-BFGS | 2.35 (3 of 32) | 2.64 (2 of 32) | 3.54 (2 of 31) |
| SMALL, ridge 0.01/n | L-BFGS, scaled columns | 2.43 (2 of 32) | 2.79 (2 of 32) | 3.76 (2 of 30; +1; -1) |
| SMALL, ridge 0.01/n | TRON | 5.49 (0 of 32) | 5.23 (0 of 32) | 4.05 (4 of 31; +1) |
| SMALL, ridge 0.01/n | the fastest of the six solvers | 2.13 (4 of 32) | 2.25 (4 of 32) | 2.22 (5 of 31; +1) |
| SMALL, ridge 0.01/n | (b) the fastest of the six solvers | 1.48 (11 of 32) | 1.31 (11 of 32) | 1.21 (10 of 31; +1) |
| SMALL, ridge 0.01/n | (b) tuned Adam | 0.84 (23 of 31; -1) | 1.17 (9 of 24; -8) | 3.83 (0 of 2; -29) |
| BIG, ridge 1/n | tuned Adam | 0.75 (14 of 17) | 1.20 (5 of 16; -1) | 5.86 (0 of 2; -15) |
| BIG, ridge 1/n | Newton | 23.52 (0 of 16; -1) | 15.81 (0 of 16; -1) | 9.48 (0 of 16; -1) |
| BIG, ridge 1/n | Newton, sampled Hessian | 20.54 (0 of 16; -1) | 15.80 (0 of 16; -1) | 9.76 (0 of 16; -1) |
| BIG, ridge 1/n | Bohning, then Newton | 21.54 (0 of 17) | 15.45 (0 of 17) | 10.57 (0 of 17) |
| BIG, ridge 1/n | L-BFGS | 6.98 (0 of 17) | 6.32 (0 of 17) | 8.63 (0 of 17) |
| BIG, ridge 1/n | L-BFGS, scaled columns | 7.13 (0 of 17) | 6.41 (0 of 17) | 8.68 (0 of 17) |
| BIG, ridge 1/n | TRON | 17.30 (0 of 17) | 14.57 (0 of 17) | 12.49 (0 of 17) |
| BIG, ridge 1/n | the fastest of the six solvers | 6.49 (0 of 17) | 5.74 (0 of 17) | 6.13 (0 of 17) |
| BIG, ridge 1/n | (b) the fastest of the six solvers | 6.53 (0 of 17) | 4.95 (0 of 17) | 4.07 (2 of 17) |
| BIG, ridge 1/n | (b) tuned Adam | 0.75 (14 of 17) | 1.02 (7 of 16; -1) | 3.19 (0 of 2; -15) |
| BIG, ridge 0.01/n | tuned Adam | 0.85 (12 of 17) | 1.37 (5 of 15; -2) | 4.91 (0 of 6; -11) |
| BIG, ridge 0.01/n | Newton | 20.33 (0 of 16; -1) | 12.73 (0 of 16; -1) | 6.49 (0 of 16; -1) |
| BIG, ridge 0.01/n | Newton, sampled Hessian | 16.99 (0 of 16; -1) | 11.80 (0 of 16; -1) | 6.29 (0 of 16; -1) |
| BIG, ridge 0.01/n | Bohning, then Newton | 22.24 (0 of 17) | 13.62 (0 of 17) | 6.74 (0 of 16; -1) |
| BIG, ridge 0.01/n | L-BFGS | 7.46 (0 of 17) | 7.13 (0 of 17) | 8.46 (0 of 15; -2) |
| BIG, ridge 0.01/n | L-BFGS, scaled columns | 7.52 (0 of 17) | 7.16 (0 of 17) | 8.76 (0 of 15; -2) |
| BIG, ridge 0.01/n | TRON | 19.72 (0 of 17) | 13.49 (0 of 16; -1) | 10.48 (0 of 16; -1) |
| BIG, ridge 0.01/n | the fastest of the six solvers | 6.83 (0 of 17) | 5.95 (0 of 17) | 4.15 (0 of 16; -1) |
| BIG, ridge 0.01/n | (b) the fastest of the six solvers | 6.71 (0 of 17) | 4.76 (0 of 17) | 2.30 (3 of 16; -1) |
| BIG, ridge 0.01/n | (b) tuned Adam | 0.83 (13 of 17) | 1.13 (6 of 15; -2) | 3.16 (0 of 6; -11) |

## The rule in n, d, K

Predicted time of a method = (median number of iterations, or of reads, of the group of the problem) x n x (cost per row). Ke = 1 for two classes, K otherwise. Costs per row, in nanoseconds, by non-negative least squares on relative errors over the times to 1e-3 and 1e-6 (all runs on fast cores, 5,400 or 5,500 MHz):

| cores | method | cost per row | median relative error (points fitted) |
|---|---|---|---|
| fast | tuned Adam, per read | 5.7 + 0.046 d Ke | 22% (96) |
| fast | row method (a), per read | 12.3 + 0.085 d Ke | 18% (195) |
| fast | Newton, per iteration | 1.5 + 0.436 d Ke + d^2 K (K-1) / 4 / 70 + ((K-1) d)^3 / (3 n) / 34 | 9% (188) |
| fast | L-BFGS, per iteration | 1.9 + 0.082 d Ke | 16% (193) |

Medians over the cells of each group (a method that does not arrive on a cell counts as infinite there):

| group | reads of tuned Adam | reads of the row method (a) | reads of (b) | iterations of Newton | iterations of L-BFGS |
|---|---|---|---|---|---|
| ridge 1/n, n below 5,000 | 4.88 / 21.5 / never | 2 / 3.25 / 8.25 | 2.62 / 4.5 / 12.5 | 4 / 5 / 7 | 11 / 20.5 / 49 |
| ridge 0.01/n, n below 5,000 | 7.52 / 35.5 / never | 2.75 / 5.5 / 21 | 3.5 / 7.5 / 28.5 | 4 / 7 / 10 | 15 / 25 / 115 |
| ridge 1/n, n from 5,000 | 1.5 / 5 / never | 1 / 1.75 / 5 | 1 / 2.5 / 6.75 | 4 / 5 / 8 | 11 / 19 / 59 |
| ridge 0.01/n, n from 5,000 | 1.5 / 5.25 / never | 1 / 1.75 / 7.5 | 1 / 2.25 / 12 | 4 / 6 / 9 | 15 / 25 / 96 |

Check of the rule, leaving out all the cells of a dataset (its subsamples and its full set, at both ridges) while the costs and the medians are computed: (i) Newton against the row method and L-BFGS against the row method: is the faster of the two the predicted one? (ii) is the predicted fastest of the three (row method, Newton, L-BFGS) the measured one, and how much time is lost by taking the predicted one (geometric mean of the ratio to the fastest of the three, cells where the predicted one arrives)? (iii) the same with tuned Adam as a fourth.

| group | gap | Newton or row method: right | measured for Newton (predicted) | L-BFGS or row method: right | measured for L-BFGS (predicted) | fastest of three: right (always the row method) | time lost | fastest of four: right (always the row method) | time lost, rule | time lost, always the row method |
|---|---|---|---|---|---|---|---|---|---|---|
| ridge 1/n, n below 5,000 | 1e-2 | 29 of 31 | 0 (2) | 30 of 32 | 2 (0) | 28 (30) of 32 | 1.03 | 17 (19) of 32 | 1.13 | 1.11 |
| ridge 1/n, n below 5,000 | 1e-3 | 31 of 31 | 2 (2) | 30 of 32 | 2 (0) | 30 (28) of 32 | 1.01 | 29 (27) of 32 | 1.03 | 1.04 |
| ridge 1/n, n below 5,000 | 1e-6 | 31 of 31 | 4 (4) | 30 of 32 | 2 (0) | 30 (28) of 32 | 1.01 | 30 (28) of 32 | 1.01 | 1.05 |
| ridge 0.01/n, n below 5,000 | 1e-2 | 30 of 31 | 1 (2) | 27 of 32 | 3 (2) | 28 (28) of 32 | 1.03 | 20 (20) of 32 | 1.15 | 1.13 |
| ridge 0.01/n, n below 5,000 | 1e-3 | 31 of 31 | 2 (2) | 28 of 32 | 2 (2) | 30 (28) of 32 | 1.01 | 28 (26) of 32 | 1.05 | 1.06 |
| ridge 0.01/n, n below 5,000 | 1e-6 | 28 of 31 | 6 (5) | 30 of 32 | 2 (0) | 27 (26) of 32 | 1.04 (+1 never) | 27 (26) of 32 | 1.04 (+1 never) | 1.11 (+1 never) |
| ridge 1/n, n from 5,000 | 1e-2 | 16 of 17 | 0 (1) | 17 of 17 | 0 (0) | 16 (17) of 17 | 1.16 | 14 (3) of 17 | 1.10 | 1.48 |
| ridge 1/n, n from 5,000 | 1e-3 | 16 of 17 | 0 (1) | 17 of 17 | 0 (0) | 16 (17) of 17 | 1.09 | 12 (12) of 17 | 1.22 | 1.13 |
| ridge 1/n, n from 5,000 | 1e-6 | 16 of 17 | 0 (1) | 17 of 17 | 0 (0) | 16 (17) of 17 | 1.02 | 16 (17) of 17 | 1.02 | 1.00 |
| ridge 0.01/n, n from 5,000 | 1e-2 | 17 of 17 | 0 (0) | 17 of 17 | 0 (0) | 17 (17) of 17 | 1.00 | 12 (5) of 17 | 1.20 | 1.42 |
| ridge 0.01/n, n from 5,000 | 1e-3 | 16 of 17 | 0 (1) | 17 of 17 | 0 (0) | 16 (17) of 17 | 1.07 | 12 (12) of 17 | 1.26 | 1.18 |
| ridge 0.01/n, n from 5,000 | 1e-6 | 16 of 17 | 0 (1) | 17 of 17 | 0 (0) | 16 (17) of 17 | 1.01 | 16 (17) of 17 | 1.01 | 1.00 |

The opened sets have few problems with less than 17 columns; the final test has many. 128 made-up problems (4 to 45 columns; normal or heavy-tailed rows, correlated columns, labels drawn from a softmax model with scores of standard deviation 2; no tuned Adam) were run after the rule had been fitted. Newton faster than the row method: predicted (P) and measured (M), number of problems of 2 (the two designs), at 1e-2 / 1e-3 / 1e-6:

| ridge | n | d 4, K 2 | d 8, K 2 | d 12, K 2 | d 18, K 2 | d 28, K 2 | d 45, K 2 | d 4, K 3 | d 18, K 4 |
|---|---|---|---|---|---|---|---|---|---|
| 1/n | 600 | P2 M0 / P2 M2 / P2 M2 | P2 M1 / P2 M2 / P2 M2 | P0 M0 / P2 M1 / P2 M2 | P0 M0 / P0 M0 / P2 M2 | P0 M0 / P0 M0 / P0 M2 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P2 M0 / P2 M2 | P0 M0 / P0 M0 / P0 M0 |
| 1/n | 3000 | P2 M0 / P2 M0 / P2 M2 | P2 M0 / P2 M0 / P2 M2 | P0 M0 / P2 M0 / P2 M2 | P0 M0 / P0 M0 / P2 M2 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P2 M0 / P2 M1 | P0 M0 / P0 M0 / P0 M0 |
| 1/n | 10000 | P0 M0 / P2 M0 / P2 M2 | P0 M0 / P0 M0 / P2 M2 | P0 M0 / P0 M0 / P2 M1 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P2 M0 | P0 M0 / P0 M0 / P0 M0 |
| 1/n | 40000 | P0 M0 / P2 M0 / P2 M1 | P0 M0 / P0 M0 / P2 M0 | P0 M0 / P0 M0 / P2 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P2 M0 | P0 M0 / P0 M0 / P0 M0 |
| 0.01/n | 600 | P2 M1 / P2 M2 / P2 M2 | P2 M0 / P2 M2 / P2 M2 | P2 M0 / P2 M1 / P2 M2 | P0 M0 / P0 M0 / P2 M2 | P0 M0 / P0 M0 / P2 M2 | P0 M0 / P0 M0 / P0 M0 | P2 M0 / P2 M0 / P2 M2 | P0 M0 / P0 M0 / P0 M0 |
| 0.01/n | 3000 | P2 M0 / P2 M0 / P2 M2 | P2 M0 / P2 M0 / P2 M2 | P2 M0 / P2 M0 / P2 M2 | P0 M0 / P0 M0 / P2 M2 | P0 M0 / P0 M0 / P2 M0 | P0 M0 / P0 M0 / P0 M0 | P2 M0 / P2 M0 / P2 M2 | P0 M0 / P0 M0 / P0 M0 |
| 0.01/n | 10000 | P0 M0 / P2 M0 / P2 M2 | P0 M0 / P0 M0 / P2 M2 | P0 M0 / P0 M0 / P2 M1 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P2 M0 | P0 M0 / P0 M0 / P0 M0 |
| 0.01/n | 40000 | P0 M0 / P2 M0 / P2 M1 | P0 M0 / P0 M0 / P2 M0 | P0 M0 / P0 M0 / P2 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P0 M0 | P0 M0 / P0 M0 / P2 M0 | P0 M0 / P0 M0 / P0 M0 |

| ridge | n | gap | rule right (Newton or row method) | Newton faster than the row method: measured (predicted) | L-BFGS (one of the two forms) faster than the row method | L-BFGS / row method, geometric mean of the times | reads of the row method, iterations of L-BFGS (medians) |
|---|---|---|---|---|---|---|---|
| 1/n | 600 | 1e-2 | 13 of 16 | 1 (4) | 11 of 16 | 0.88 | 1.62, 5 |
| 1/n | 600 | 1e-3 | 13 of 16 | 5 (8) | 14 of 16 | 0.73 | 2.75, 7.5 |
| 1/n | 600 | 1e-6 | 14 of 16 | 12 (10) | 16 of 16 | 0.53 | 7.88, 11.5 |
| 1/n | 3000 | 1e-2 | 12 of 16 | 0 (4) | 1 of 16 | 1.78 | 1, 5 |
| 1/n | 3000 | 1e-3 | 8 of 16 | 0 (8) | 8 of 16 | 1.11 | 1.75, 7 |
| 1/n | 3000 | 1e-6 | 15 of 16 | 9 (10) | 14 of 16 | 0.67 | 6, 11.5 |
| 1/n | 10000 | 1e-2 | 16 of 16 | 0 (0) | 0 of 16 | 3.65 | 0.625, 5 |
| 1/n | 10000 | 1e-3 | 14 of 16 | 0 (2) | 0 of 16 | 1.79 | 1.5, 7 |
| 1/n | 10000 | 1e-6 | 13 of 16 | 5 (8) | 10 of 16 | 0.99 | 4.62, 10.5 |
| 1/n | 40000 | 1e-2 | 16 of 16 | 0 (0) | 0 of 16 | 7.87 | 0.175, 5 |
| 1/n | 40000 | 1e-3 | 14 of 16 | 0 (2) | 0 of 16 | 2.89 | 1, 7 |
| 1/n | 40000 | 1e-6 | 9 of 16 | 1 (8) | 2 of 16 | 1.52 | 3.5, 11 |
| 0.01/n | 600 | 1e-2 | 9 of 16 | 1 (8) | 12 of 16 | 0.89 | 1.75, 6 |
| 0.01/n | 600 | 1e-3 | 13 of 16 | 5 (8) | 14 of 16 | 0.74 | 2.88, 8 |
| 0.01/n | 600 | 1e-6 | 16 of 16 | 12 (12) | 16 of 16 | 0.43 | 10, 11.5 |
| 0.01/n | 3000 | 1e-2 | 8 of 16 | 0 (8) | 1 of 16 | 1.64 | 1, 5 |
| 0.01/n | 3000 | 1e-3 | 8 of 16 | 0 (8) | 8 of 16 | 1.02 | 1.75, 7 |
| 0.01/n | 3000 | 1e-6 | 14 of 16 | 10 (12) | 15 of 16 | 0.62 | 6.12, 11.5 |
| 0.01/n | 10000 | 1e-2 | 16 of 16 | 0 (0) | 0 of 16 | 3.42 | 0.625, 5 |
| 0.01/n | 10000 | 1e-3 | 14 of 16 | 0 (2) | 0 of 16 | 1.63 | 1.5, 7 |
| 0.01/n | 10000 | 1e-6 | 13 of 16 | 5 (8) | 13 of 16 | 0.93 | 4.5, 10.5 |
| 0.01/n | 40000 | 1e-2 | 16 of 16 | 0 (0) | 0 of 16 | 7.61 | 0.175, 5 |
| 0.01/n | 40000 | 1e-3 | 14 of 16 | 0 (2) | 0 of 16 | 2.74 | 1, 7 |
| 0.01/n | 40000 | 1e-6 | 9 of 16 | 1 (8) | 1 of 16 | 1.44 | 3.5, 11 |

L-BFGS is faster than the row method when its iterations are fewer than the reads of the row method times the ratio of the two costs per row: 5.1 at d Ke = 8, 4.0 at d Ke = 20, 2.8 at d Ke = 50, 1.8 at d Ke = 150, 1.3 at d Ke = 500, 1.1 at d Ke = 2000 (from the table of costs; data that fit in the second cache or nearly so).

Largest d for which the rule puts Newton before the row method (0: never), with the reads and the cost of the row method (a) and, in brackets, with the reads of (b) at the same cost per read:

| group | n | gap | K = 2 | K = 3 | K = 5 | K = 10 | K = 26 |
|---|---|---|---|---|---|---|---|
| ridge 1/n, n below 5,000 | 1000 | 1e-2 | 9 (13) | 3 (5) | 2 (3) | 1 (1) | 0 (0) |
| ridge 1/n, n below 5,000 | 1000 | 1e-3 | 13 (19) | 5 (7) | 3 (4) | 1 (2) | 0 (0) |
| ridge 1/n, n below 5,000 | 1000 | 1e-6 | 24 (36) | 10 (16) | 6 (9) | 2 (4) | 1 (1) |
| ridge 0.01/n, n below 5,000 | 1000 | 1e-2 | 14 (18) | 5 (7) | 3 (4) | 1 (2) | 0 (0) |
| ridge 0.01/n, n below 5,000 | 1000 | 1e-3 | 16 (22) | 6 (9) | 3 (5) | 1 (2) | 0 (1) |
| ridge 0.01/n, n below 5,000 | 1000 | 1e-6 | 42 (54) | 19 (27) | 11 (15) | 5 (7) | 2 (2) |
| ridge 1/n, n from 5,000 | 20000 | 1e-2 | 3 (3) | 1 (1) | 0 (0) | 0 (0) | 0 (0) |
| ridge 1/n, n from 5,000 | 20000 | 1e-3 | 6 (10) | 2 (3) | 1 (2) | 0 (1) | 0 (0) |
| ridge 1/n, n from 5,000 | 20000 | 1e-6 | 13 (18) | 4 (7) | 2 (4) | 1 (2) | 0 (0) |
| ridge 0.01/n, n from 5,000 | 20000 | 1e-2 | 3 (3) | 1 (1) | 0 (0) | 0 (0) | 0 (0) |
| ridge 0.01/n, n from 5,000 | 20000 | 1e-3 | 4 (6) | 1 (2) | 0 (1) | 0 (0) | 0 (0) |
| ridge 0.01/n, n from 5,000 | 20000 | 1e-6 | 17 (28) | 7 (12) | 4 (7) | 2 (3) | 0 (1) |

Sensitivity: number of cells where the fastest Newton form would beat every other method if ALL its time were divided by two (as measured: in brackets):

| set | 1e-2 | 1e-3 | 1e-6 |
|---|---|---|---|
| SMALL, ridge 1/n (32 cells) | 3 (0) | 4 (2) | 4 (2) |
| SMALL, ridge 0.01/n (32 cells) | 4 (1) | 6 (2) | 8 (4) |
| BIG, ridge 1/n (17 cells) | 0 (0) | 0 (0) | 2 (0) |
| BIG, ridge 0.01/n (17 cells) | 0 (0) | 0 (0) | 2 (0) |

## The tasks of the final test

The table of sizes has 72 tasks (read here: name, number of rows, of coded columns, of classes); 47 have fewer than 5,000 rows; Newton with a full matrix is not run on 12 ((K-1) d above 1,500). Predicted fastest of the three methods of the rule without tuned Adam, number of tasks (sizes only: no data of these tasks was read); tuned Adam is left out here, since the sizes separate it less well from the row method (columns `fastest of four` above; the counts with it are in the JSON file):

| ridge | gap | rows | row method | Newton | L-BFGS | tasks where Newton is predicted before the row method (coded columns, classes) |
|---|---|---|---|---|---|---|
| 1/n | 1e-2 | below 5,000 | 42 | 5 | 0 | 5: banknote-authentication (4, 2), blood-transfusion-service-center (4, 2), wilt (5, 2), diabetes (8, 2), breast-w (9, 2) |
| 1/n | 1e-2 | from 5,000 | 25 | 0 | 0 | 0 |
| 1/n | 1e-3 | below 5,000 | 40 | 7 | 0 | 7: balance-scale (4, 3), banknote-authentication (4, 2), blood-transfusion-service-center (4, 2), wilt (5, 2), diabetes (8, 2), breast-w (9, 2), ilpd (11, 2) |
| 1/n | 1e-3 | from 5,000 | 24 | 1 | 0 | 1: phoneme (5, 2) |
| 1/n | 1e-6 | below 5,000 | 36 | 11 | 0 | 11: balance-scale (4, 3), banknote-authentication (4, 2), blood-transfusion-service-center (4, 2), wilt (5, 2), diabetes (8, 2), breast-w (9, 2), ilpd (11, 2), climate-model-simulation-crashes (18, 2), kc2 (21, 2), kc1 (21, 2), pc1 (21, 2) |
| 1/n | 1e-6 | from 5,000 | 24 | 1 | 0 | 1: phoneme (5, 2) |
| 0.01/n | 1e-2 | below 5,000 | 40 | 7 | 0 | 7: balance-scale (4, 3), banknote-authentication (4, 2), blood-transfusion-service-center (4, 2), wilt (5, 2), diabetes (8, 2), breast-w (9, 2), ilpd (11, 2) |
| 0.01/n | 1e-2 | from 5,000 | 25 | 0 | 0 | 0 |
| 0.01/n | 1e-3 | below 5,000 | 40 | 7 | 0 | 7: balance-scale (4, 3), banknote-authentication (4, 2), blood-transfusion-service-center (4, 2), wilt (5, 2), diabetes (8, 2), breast-w (9, 2), ilpd (11, 2) |
| 0.01/n | 1e-3 | from 5,000 | 25 | 0 | 0 | 0 |
| 0.01/n | 1e-6 | below 5,000 | 31 | 16 | 0 | 16: balance-scale (4, 3), banknote-authentication (4, 2), blood-transfusion-service-center (4, 2), wilt (5, 2), diabetes (8, 2), breast-w (9, 2), ilpd (11, 2), climate-model-simulation-crashes (18, 2), kc2 (21, 2), kc1 (21, 2), pc1 (21, 2), tic-tac-toe (27, 2), wdbc (30, 2), pc4 (37, 2), pc3 (37, 2), qsar-biodeg (41, 2) |
| 0.01/n | 1e-6 | from 5,000 | 22 | 3 | 0 | 3: phoneme (5, 2), jungle_chess_2pcs_raw_endgame_complete (6, 3), electricity (14, 2) |

## All the cells

Milliseconds to the relative gaps 1e-2 / 1e-3 / 1e-6. The row method is given as (a) and (b), in this order. Bold: the fastest at that gap, column (b) left out. `-`: not run ((K-1) d above 1,500). never: not reached within the cap (tuned Adam: not reached by at least half of the seeds, or no configuration of the grid reaches it).

### SMALL, ridge 1/n

Cores: 5400, 5500 MHz; calibration (five Newton iterations on a made-up 2,000 x 40 problem): 0.244 to 0.247 ms.

| cell | n | d | K | tuned Adam | row method (R2) | row method (earlier rules) | Newton | Newton, sampled Hessian | Bohning, then Newton | L-BFGS | L-BFGS, scaled columns | TRON |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms@1000 | 1000 | 111 | 2 | **0.025** / 0.104 / 0.912 | 0.049 / **0.071** / **0.125** | 0.038 / 0.099 / 0.21 | 0.554 / 0.824 / 1.09 | 0.556 / 0.825 / 1.09 | 0.579 / 0.712 / 1.11 | 0.065 / 0.090 / 0.186 | 0.073 / 0.132 / 0.22 | 0.155 / 0.222 / 0.303 |
| mushrooms@4000 | 4000 | 112 | 2 | **0.046** / **0.148** / 2.48 | 0.091 / 0.27 / **0.456** | 0.060 / 0.283 / 0.613 | 2.06 / 3.02 / 4.46 | 2.08 / 3.05 / 4.49 | 1.95 / 2.91 / 4.35 | 0.346 / 0.438 / 0.905 | 0.342 / 0.463 / 0.963 | 0.676 / 1.05 / 1.56 |
| phishing@500 | 500 | 68 | 2 | 0.045 / 0.175 / never | **0.029** / **0.039** / **0.070** | 0.039 / 0.059 / 0.119 | 0.143 / 0.179 / 0.246 | 0.145 / 0.179 / 0.247 | 0.16 / 0.194 / 0.228 | 0.041 / 0.066 / 0.13 | 0.037 / 0.062 / 0.17 | 0.093 / 0.119 / 0.146 |
| phishing@700 | 700 | 68 | 2 | 0.047 / 0.163 / never | **0.034** / **0.052** / **0.093** | 0.043 / 0.070 / 0.159 | 0.189 / 0.234 / 0.322 | 0.19 / 0.234 / 0.323 | 0.178 / 0.222 / 0.312 | 0.048 / 0.082 / 0.167 | 0.051 / 0.086 / 0.217 | 0.103 / 0.142 / 0.215 |
| phishing@2000 | 2000 | 68 | 2 | **0.051** / 0.147 / never | 0.068 / **0.104** / **0.223** | 0.073 / 0.155 / 0.352 | 0.475 / 0.586 / 0.811 | 0.389 / 0.501 / 0.725 | 0.433 / 0.544 / 0.77 | 0.135 / 0.202 / 0.543 | 0.136 / 0.192 / 0.757 | 0.283 / 0.39 / 0.622 |
| codrna@500 | 500 | 8 | 2 | 0.020 / 0.064 / never | **0.007** / 0.012 / 0.023 | 0.009 / 0.015 / 0.037 | 0.008 / 0.010 / 0.013 | 0.007 / **0.009** / **0.012** | 0.007 / 0.010 / 0.024 | 0.019 / 0.025 / 0.046 | 0.021 / 0.025 / 0.052 | 0.011 / 0.013 / 0.020 |
| codrna@1000 | 1000 | 8 | 2 | 0.021 / 0.054 / never | **0.012** / 0.019 / 0.041 | 0.016 / 0.022 / 0.069 | 0.018 / 0.018 / **0.023** | 0.015 / **0.015** / 0.023 | 0.019 / 0.019 / 0.024 | 0.045 / 0.049 / 0.125 | 0.045 / 0.049 / 0.113 | 0.019 / 0.025 / 0.032 |
| shuttle@2000 | 2000 | 9 | 6 | **0.063** / 0.22 / never | 0.081 / **0.108** / **0.26** | 0.103 / 0.211 / 0.612 | 0.518 / 0.639 / 0.76 | 0.653 / 0.784 / 1.42 | 0.512 / 0.633 / 0.876 | 0.233 / 0.469 / 1.38 | 0.311 / 0.527 / 1.48 | 0.509 / 0.67 / 1.24 |
| ijcnn1@600 | 600 | 22 | 2 | 0.017 / 0.050 / never | 0.019 / 0.026 / 0.052 | 0.027 / 0.041 / 0.081 | 0.033 / 0.041 / 0.048 | 0.031 / 0.038 / 0.045 | 0.028 / 0.035 / 0.049 | **0.014** / **0.021** / **0.040** | 0.015 / 0.023 / 0.042 | 0.027 / 0.037 / 0.046 |
| ijcnn1@1500 | 1500 | 22 | 2 | **0.029** / 0.072 / never | 0.039 / 0.053 / 0.114 | 0.044 / 0.076 / 0.176 | 0.076 / 0.092 / 0.108 | 0.057 / 0.073 / 0.090 | 0.062 / 0.079 / 0.111 | 0.032 / **0.047** / 0.088 | 0.035 / 0.050 / **0.085** | 0.061 / 0.081 / 0.104 |
| protein@800 | 800 | 356 | 3 | **0.785** / 2.67 / never | 0.823 / **1.16** / **1.84** | 1.46 / 2.17 / 4.05 | 21.3 / 26.5 / 37 | 21.5 / 26.8 / 37.4 | 16.8 / 22.1 / 27.4 | 1.34 / 2.29 / 5.67 | 1.5 / 2.45 / 6.47 | 3.73 / 3.73 / 7.55 |
| protein@1500 | 1500 | 356 | 3 | 1.38 / never / never | **1.04** / **1.64** / **4.09** | 1.57 / 3.23 / 8.74 | 31.1 / 38.7 / 46.3 | 30.9 / 38.6 / 46.3 | 9.79 / 21.7 / 42.1 | 1.88 / 4.01 / 14.1 | 2.33 / 4.67 / 15.3 | 4.27 / 6.65 / 14.2 |
| seismic@1000 | 1000 | 50 | 3 | 0.101 / 0.538 / never | **0.088** / **0.121** / **0.278** | 0.11 / 0.173 / 0.4 | 0.506 / 0.628 / 0.87 | 0.511 / 0.633 / 0.877 | 0.444 / 0.565 / 0.809 | 0.141 / 0.26 / 0.802 | 0.145 / 0.275 / 0.771 | 0.355 / 0.506 / 0.897 |
| seismic@3000 | 3000 | 50 | 3 | 0.258 / never / never | **0.209** / **0.309** / **0.713** | 0.268 / 0.464 / 1.09 | 1.4 / 2.07 / 2.41 | 1.13 / 1.79 / 2.12 | 1.22 / 1.56 / 2.23 | 0.586 / 1.03 / 2.62 | 0.567 / 1.01 / 3.05 | 1.22 / 2.49 / 3.32 |
| connect4@2500 | 2500 | 126 | 3 | **0.251** / 0.614 / never | 0.296 / **0.428** / **1.11** | 0.23 / 0.469 / 1.54 | 2.77 / 4.07 / 8 | 2.79 / 4.09 / 8 | 1.01 / 1.75 / 7.46 | 0.834 / 1.39 / 8.35 | 0.859 / 1.36 / 6.21 | 1.05 / 1.65 / 8.53 |
| sensorless@1000 | 1000 | 48 | 11 | 0.195 / 0.656 / never | **0.171** / **0.253** / **0.573** | 0.24 / 0.365 / 1.01 | 9.25 / 13.8 / 18.4 | 9.26 / 13.8 / 18.4 | 8.32 / 10.6 / 12.9 | 1.1 / 1.93 / 5.04 | 1.13 / 1.89 / 5.01 | 2.16 / 2.96 / 5.32 |
| sensorless@3000 | 3000 | 48 | 11 | 0.504 / 2.69 / never | **0.364** / **1.2** / **2.12** | 0.691 / 1.09 / 2.7 | 69.2 / 106 / 127 | 69.1 / 106 / 127 | 72.6 / 99 / 125 | 4.55 / 8.71 / 22.3 | 5.27 / 11.7 / 43.8 | 13.3 / 27.6 / 94.3 |
| w8a@600 | 600 | 222 | 2 | **0.068** / 0.216 / never | 0.082 / **0.102** / **0.143** | 0.115 / 0.182 / 0.293 | 1.85 / 2.57 / 3.29 | 1.85 / 2.57 / 3.3 | 2.07 / 2.79 / 3.51 | 0.085 / 0.156 / 0.291 | 0.123 / 0.175 / 0.34 | 0.289 / 0.494 / 0.635 |
| w8a@1500 | 1500 | 235 | 2 | 0.276 / 0.841 / never | **0.227** / **0.283** / **0.392** | 0.308 / 0.44 / 0.641 | 5.08 / 6.73 / 8.38 | 5.08 / 6.73 / 8.38 | 4.92 / 5.75 / 8.22 | 0.414 / 0.608 / 1.69 | 0.342 / 0.73 / 1.74 | 0.95 / 1.49 / 2.12 |
| cc18_6@2000 | 2000 | 17 | 26 | **0.283** / 0.902 / never | 0.296 / **0.451** / **1.13** | 0.451 / 0.716 / 1.85 | 30 / 40 / 44.9 | 30 / 40 / 45 | 14 / 19 / 23.9 | 1.38 / 2.18 / 5.79 | 1.38 / 2.18 / 5.77 | 3.13 / 4.64 / 6.16 |
| cc18_28@600 | 600 | 63 | 10 | 0.085 / 0.247 / never | **0.080** / **0.123** / **0.266** | 0.104 / 0.181 / 0.445 | 7.71 / 10.2 / 15.3 | 7.68 / 10.2 / 15.2 | 4.36 / 6.87 / 11.9 | 0.176 / 0.316 / 0.92 | 0.208 / 0.445 / 1.54 | 0.612 / 0.829 / 1.37 |
| cc18_28@2500 | 2500 | 63 | 10 | **0.236** / 0.908 / never | 0.241 / **0.415** / **0.879** | 0.294 / 0.63 / 1.67 | 18.9 / 31.4 / 50.1 | 18.9 / 31.4 / 50.1 | 12.4 / 24.8 / 37.3 | 0.954 / 2.06 / 5.84 | 0.962 / 1.85 / 5.5 | 4.55 / 6.18 / 9.93 |
| cc18_32@1000 | 1000 | 17 | 10 | 0.081 / 0.265 / never | **0.074** / **0.115** / **0.242** | 0.108 / 0.177 / 0.459 | 1.12 / 1.48 / 2.21 | 1.12 / 1.48 / 2.21 | 1.08 / 1.45 / 2.18 | 0.271 / 0.433 / 1.18 | 0.269 / 0.426 / 1.09 | 0.745 / 1.01 / 1.28 |
| cc18_32@4000 | 4000 | 17 | 10 | **0.154** / 0.543 / never | 0.218 / **0.352** / **0.815** | 0.381 / 0.572 / 1.57 | 5.34 / 6.66 / 7.98 | 4.45 / 5.76 / 8.39 | 5.39 / 6.71 / 8.03 | 1.43 / 2.42 / 7.13 | 1.35 / 2.32 / 7.56 | 3.68 / 5.16 / 8.56 |
| cc18_2074@600 | 600 | 37 | 6 | 0.096 / never / never | **0.063** / **0.094** / **0.218** | 0.090 / 0.165 / 0.51 | 1.01 / 1.26 / 2 | 1.01 / 1.26 / 2 | 0.707 / 0.955 / 1.45 | 0.209 / 0.369 / 0.903 | 0.2 / 0.36 / 0.914 | 0.306 / 0.418 / 0.772 |
| cc18_2074@3000 | 3000 | 37 | 6 | 0.198 / 0.877 / never | **0.183** / **0.337** / **0.838** | 0.268 / 0.457 / 1.21 | 3.81 / 4.74 / 7.55 | 3.55 / 4.48 / 7.27 | 3.85 / 4.78 / 5.72 | 1.33 / 2.67 / 7.79 | 1.25 / 2.76 / 7.88 | 2.24 / 3.38 / 6.95 |
| cc18_7592@1000 | 1000 | 109 | 2 | 0.155 / 0.683 / never | **0.073** / **0.114** / **0.254** | 0.089 / 0.155 / 0.399 | 0.418 / 0.685 / 0.951 | 0.422 / 0.688 / 0.953 | 0.287 / 0.692 / 0.96 | 0.106 / 0.21 / 0.545 | 0.090 / 0.192 / 0.593 | 0.311 / 0.41 / 0.705 |
| cc18_7592@4000 | 4000 | 109 | 2 | 0.374 / 1.58 / never | **0.256** / **0.364** / **0.757** | 0.333 / 0.5 / 1.06 | 2.05 / 2.52 / 3.46 | 2.54 / 3.01 / 4.4 | 1.91 / 1.91 / 3.32 | 0.458 / 0.765 / 1.75 | 0.458 / 0.793 / 1.59 | 1.1 / 1.52 / 3.23 |
| cc18_14952@1200 | 1200 | 69 | 2 | **0.049** / 0.094 / never | 0.052 / **0.073** / **0.152** | 0.070 / 0.106 / 0.25 | 0.299 / 0.441 / 0.584 | 0.278 / 0.421 / 0.564 | 0.335 / 0.406 / 0.548 | 0.069 / 0.090 / 0.236 | 0.055 / 0.082 / 0.249 | 0.149 / 0.252 / 0.329 |
| cc18_146195@800 | 800 | 127 | 3 | 0.159 / 0.744 / never | **0.117** / **0.163** / **0.508** | 0.129 / 0.206 / 0.62 | 1.64 / 2.17 / 3.23 | 1.63 / 2.17 / 3.23 | 0.578 / 1.26 / 3.16 | 0.206 / 0.316 / 1.55 | 0.192 / 0.345 / 1.9 | 0.549 / 0.741 / 1.48 |
| cc18_146195@3000 | 3000 | 127 | 3 | 0.403 / 1.46 / never | **0.348** / **0.503** / **1.65** | 0.4 / 0.621 / 2.07 | 3.23 / 6.3 / 10.9 | 3.05 / 6.13 / 10.7 | 1.28 / 4.73 / 9.34 | 0.556 / 1.21 / 4.32 | 0.657 / 1.24 / 7.06 | 1.19 / 1.98 / 7.33 |
| cc18_3573@1000 | 1000 | 716 | 10 | 1.7 / 5.82 / never | **1.49** / **2.2** / **5.05** | 2.3 / 3.6 / 8.82 | - | - | - | 4.09 / 7.61 / 21.7 | 5.63 / 12.7 / 51.4 | 12.4 / 23.7 / 40.6 |

### SMALL, ridge 0.01/n

Cores: 5400, 5500 MHz; calibration (five Newton iterations on a made-up 2,000 x 40 problem): 0.245 to 0.247 ms.

| cell | n | d | K | tuned Adam | row method (R2) | row method (earlier rules) | Newton | Newton, sampled Hessian | Bohning, then Newton | L-BFGS | L-BFGS, scaled columns | TRON |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms@1000 | 1000 | 111 | 2 | **0.024** / **0.045** / never | 0.049 / 0.071 / **0.128** | 0.046 / 0.119 / 0.24 | 0.557 / 0.957 / 1.49 | 0.555 / 0.955 / 1.49 | 0.564 / 0.831 / 1.49 | 0.073 / 0.106 / 0.266 | 0.073 / 0.106 / 0.221 | 0.189 / 0.257 / 0.412 |
| mushrooms@4000 | 4000 | 112 | 2 | **0.049** / **0.093** / 1.97 | 0.1 / 0.236 / **0.442** | 0.097 / 0.381 / 0.735 | 2.06 / 3.49 / 5.87 | 2.09 / 3.52 / 5.91 | 1.91 / 2.86 / 5.85 | 0.338 / 0.458 / 1.05 | 0.338 / 0.458 / 0.97 | 0.882 / 1.25 / 2.23 |
| phishing@500 | 500 | 68 | 2 | 0.103 / 0.247 / never | **0.043** / **0.060** / **0.157** | 0.082 / 0.116 / 0.298 | 0.211 / 0.244 / 0.346 | 0.212 / 0.246 / 0.348 | 0.191 / 0.258 / 0.328 | 0.065 / 0.087 / 0.406 | 0.061 / 0.085 / 0.643 | 0.126 / 0.163 / 0.327 |
| phishing@700 | 700 | 68 | 2 | 0.094 / 0.248 / never | **0.041** / **0.060** / **0.146** | 0.077 / 0.107 / 0.265 | 0.188 / 0.279 / 0.456 | 0.189 / 0.279 / 0.46 | 0.213 / 0.258 / 0.439 | 0.057 / 0.099 / 0.328 | 0.060 / 0.098 / 0.327 | 0.153 / 0.198 / 0.429 |
| phishing@2000 | 2000 | 68 | 2 | **0.052** / 0.185 / never | 0.069 / **0.112** / **0.338** | 0.098 / 0.167 / 0.622 | 0.475 / 0.697 / 1.15 | 0.389 / 0.504 / 1.06 | 0.434 / 0.657 / 1.11 | 0.135 / 0.238 / 0.925 | 0.135 / 0.227 / 0.791 | 0.267 / 0.392 / 1.29 |
| codrna@500 | 500 | 8 | 2 | 0.021 / 0.072 / never | 0.011 / 0.016 / 0.050 | 0.013 / 0.027 / 0.072 | 0.011 / 0.013 / 0.015 | **0.009** / **0.012** / **0.014** | 0.012 / 0.012 / 0.017 | 0.022 / 0.024 / 0.050 | 0.027 / 0.029 / 0.054 | 0.015 / 0.019 / 0.028 |
| codrna@1000 | 1000 | 8 | 2 | 0.029 / never / never | **0.013** / 0.027 / 0.085 | 0.016 / 0.045 / 0.147 | 0.019 / 0.023 / 0.033 | 0.019 / **0.019** / **0.028** | 0.022 / 0.027 / 0.031 | 0.046 / 0.061 / 0.105 | 0.047 / 0.061 / 0.138 | 0.025 / 0.030 / 0.046 |
| shuttle@2000 | 2000 | 9 | 6 | 0.395 / never / never | **0.132** / **0.357** / **1.16** | 0.241 / 0.627 / 2.92 | 1.06 / 1.58 / 2.06 | 1.77 / 2.15 / 2.63 | 0.63 / 0.871 / 1.35 | 0.764 / 2.11 / 8.94 | 0.764 / 2.62 / 9.96 | 1.78 / 3.92 / 5.01 |
| ijcnn1@600 | 600 | 22 | 2 | 0.022 / 0.071 / never | 0.021 / 0.029 / 0.063 | 0.032 / 0.044 / 0.101 | 0.034 / 0.041 / 0.048 | 0.031 / 0.038 / 0.046 | 0.035 / 0.043 / 0.050 | **0.016** / **0.026** / **0.042** | 0.017 / 0.026 / 0.047 | 0.028 / 0.039 / 0.049 |
| ijcnn1@1500 | 1500 | 22 | 2 | **0.031** / 0.072 / 1.06 | 0.040 / 0.054 / 0.124 | 0.049 / 0.081 / 0.193 | 0.076 / 0.092 / 0.108 | 0.057 / 0.074 / 0.090 | 0.078 / 0.094 / 0.111 | 0.032 / **0.047** / **0.082** | 0.035 / 0.053 / 0.089 | 0.063 / 0.084 / 0.107 |
| protein@800 | 800 | 356 | 3 | **0.652** / 3.2 / never | 1.17 / **1.74** / **3.04** | 1.44 / 2.23 / 4.84 | 32 / 37.2 / 58.3 | 32.2 / 37.5 / 58.8 | 18.4 / 29 / 50.1 | 1.05 / 2.52 / 8.89 | 1.19 / 2.48 / 8.67 | 5.47 / 7.97 / 13.5 |
| protein@1500 | 1500 | 356 | 3 | never / never / never | **7.56** / **17.1** / never | 16.6 / 38 / never | 31.4 / 39.2 / 71 | 31 / 38.7 / 69.9 | 13.7 / 24.3 / **55.1** | 15.4 / 72.5 / never | 16.9 / 73.9 / 246 | 16.7 / 52.8 / 117 |
| seismic@1000 | 1000 | 50 | 3 | 0.987 / never / never | **0.302** / **0.541** / 2.03 | 0.376 / 0.745 / 3.47 | 0.876 / 1.12 / 1.49 | 0.875 / 1.12 / 1.48 | 0.803 / 1.05 / **1.42** | 0.793 / 1.48 / 4.39 | 0.779 / 1.47 / 4.97 | 1.46 / 2.68 / 6.25 |
| seismic@3000 | 3000 | 50 | 3 | 0.429 / 1.19 / never | **0.324** / **0.561** / **1.53** | 0.455 / 0.885 / 3.02 | 1.73 / 2.4 / 3.06 | 1.8 / 2.13 / 2.8 | 1.57 / 2.24 / 2.91 | 0.96 / 1.95 / 6.15 | 0.931 / 1.82 / 7.16 | 2.52 / 3.55 / 6.6 |
| connect4@2500 | 2500 | 126 | 3 | **0.247** / 0.539 / never | 0.292 / **0.422** / **2.18** | 0.389 / 0.676 / 4.44 | 2.77 / 4.06 / 12.1 | 2.74 / 4.04 / 12.1 | 1.01 / 3.94 / never | 0.851 / 1.53 / 6.72 | 0.872 / 1.43 / 6.05 | 1.07 / 1.67 / 13.6 |
| sensorless@1000 | 1000 | 48 | 11 | 0.733 / never / never | **0.582** / **1.01** / **2.55** | 0.748 / 1.48 / 5.89 | 16.1 / 18.4 / 27.6 | 16.1 / 18.4 / 27.6 | 12.8 / 17.4 / 21.9 | 3.4 / 9.03 / 27.9 | 2.4 / 8.2 / 27.8 | 11.8 / 14.5 / 25 |
| sensorless@3000 | 3000 | 48 | 11 | 1.28 / never / never | **1.15** / **2.67** / **10.5** | 1.59 / 4.7 / 24.1 | 111 / 127 / 148 | 111 / 127 / 148 | 78.1 / 93.8 / 110 | 9.02 / 45.2 / 174 | 10.4 / 51.2 / never | 41.2 / 102 / 178 |
| w8a@600 | 600 | 222 | 2 | **0.052** / 0.216 / never | 0.093 / **0.113** / **0.181** | 0.121 / 0.202 / 0.305 | 2.21 / 2.93 / 5.11 | 2.21 / 2.93 / 5.1 | 1.98 / 3.07 / 4.88 | 0.104 / 0.166 / 0.458 | 0.093 / 0.154 / 0.491 | 0.376 / 0.533 / 1.07 |
| w8a@1500 | 1500 | 235 | 2 | 0.347 / 1.33 / never | **0.275** / **0.378** / **0.547** | 0.444 / 0.554 / 0.875 | 5.89 / 8.36 / 12.5 | 5.89 / 8.37 / 12.5 | 5.64 / 7.28 / 11.4 | 0.489 / 0.878 / 3.51 | 0.49 / 0.686 / 2.94 | 1.3 / 2.13 / 5.9 |
| cc18_6@2000 | 2000 | 17 | 26 | 0.562 / 2.71 / never | **0.493** / **0.898** / **2.9** | 0.716 / 2.14 / 5.81 | 30.2 / 35.2 / 45.1 | 30.2 / 35.2 / 45.2 | 18.8 / 23.7 / 33.6 | 2.17 / 4.41 / 14.7 | 2.19 / 4.19 / 14.6 | 5.79 / 9.09 / 16.9 |
| cc18_28@600 | 600 | 63 | 10 | **0.085** / 0.209 / never | 0.107 / **0.176** / **0.4** | 0.144 / 0.419 / 0.92 | 7.69 / 15.3 / 25.3 | 7.69 / 15.2 / 25.3 | 4.19 / 11.8 / 19.3 | 0.227 / 0.342 / 1.64 | 0.23 / 0.345 / 3.18 | 1.02 / 1.71 / 3.54 |
| cc18_28@2500 | 2500 | 63 | 10 | 0.397 / 1.15 / never | **0.358** / **0.649** / **1.47** | 0.678 / 1.36 / 3.65 | 25.2 / 43.9 / 75.3 | 25.2 / 43.9 / 75.3 | 24.4 / 36.8 / 80.6 | 1.51 / 2.39 / 11.9 | 1.4 / 2.39 / 11.6 | 7.23 / 13 / 28.1 |
| cc18_32@1000 | 1000 | 17 | 10 | 0.304 / never / never | **0.213** / **0.399** / **0.998** | 0.36 / 0.68 / 1.88 | 2.24 / 2.62 / 3.35 | 2.24 / 2.61 / 3.34 | 1.8 / 2.53 / 3.26 | 0.562 / 1.41 / 5.58 | 0.583 / 1.35 / 5.67 | 2.04 / 3.7 / 5.63 |
| cc18_32@4000 | 4000 | 17 | 10 | 0.475 / 3.44 / never | **0.381** / **0.915** / **3.02** | 0.749 / 1.74 / 8.61 | 6.72 / 9.38 / 13.4 | 5.81 / 8.47 / 12.4 | 6.64 / 9.27 / 13.2 | 2.43 / 6.45 / 43.6 | 2.2 / 6.16 / 42.9 | 9.05 / 18.8 / 45.7 |
| cc18_2074@600 | 600 | 37 | 6 | 0.523 / never / never | **0.199** / **0.428** / **1.3** | 0.273 / 0.996 / 2.72 | 1.51 / 1.75 / 2.99 | 1.5 / 1.75 / 2.99 | 1.19 / 1.69 / 2.68 | 0.614 / 1.53 / 5.74 | 0.652 / 1.65 / 6.54 | 0.824 / 1.56 / 4.45 |
| cc18_2074@3000 | 3000 | 37 | 6 | 0.461 / 3.28 / never | **0.349** / **0.775** / **3.33** | 0.542 / 1.33 / 3.68 | 4.74 / 5.68 / 8.49 | 4.47 / 5.41 / 8.21 | 3.81 / 5.69 / 7.58 | 2.29 / 6.33 / 27.4 | 2.33 / 6.34 / 24.4 | 4.28 / 8.64 / 15.2 |
| cc18_7592@1000 | 1000 | 109 | 2 | 0.104 / 0.749 / never | **0.077** / **0.142** / **0.532** | 0.126 / 0.221 / 0.892 | 0.42 / 0.688 / 1.35 | 0.422 / 0.688 / 1.35 | 0.321 / 0.8 / 1.33 | 0.114 / 0.267 / 1.14 | 0.119 / 0.301 / 2.62 | 0.313 / 0.693 / 1.91 |
| cc18_7592@4000 | 4000 | 109 | 2 | 0.359 / 0.654 / never | **0.266** / **0.393** / **1.29** | 0.354 / 0.527 / 2.05 | 2.01 / 2.48 / 4.97 | 3.1 / 3.57 / 6.06 | 1.93 / 2.4 / 4.9 | 0.452 / 0.79 / 2.31 | 0.518 / 0.92 / 3.58 | 1.12 / 1.57 / 6.85 |
| cc18_14952@1200 | 1200 | 69 | 2 | **0.053** / 0.108 / never | 0.053 / **0.080** / **0.213** | 0.083 / 0.125 / 0.411 | 0.369 / 0.441 / 0.723 | 0.349 / 0.421 / 0.79 | 0.334 / 0.404 / 0.773 | 0.068 / 0.089 / 0.328 | 0.055 / 0.103 / 0.328 | 0.198 / 0.252 / 0.663 |
| cc18_146195@800 | 800 | 127 | 3 | 0.14 / 0.48 / never | **0.122** / **0.224** / **1.41** | 0.216 / 0.336 / 1.96 | 1.64 / 2.17 / 4.83 | 1.64 / 2.17 / 4.83 | 0.628 / 1.91 / 4.56 | 0.209 / 0.431 / 10.6 | 0.286 / 0.861 / 12.2 | 0.546 / 0.978 / 3.77 |
| cc18_146195@3000 | 3000 | 127 | 3 | 0.396 / 0.86 / never | **0.355** / **0.527** / **3.79** | 0.445 / 0.899 / 7.06 | 3.24 / 6.32 / 15.8 | 3.07 / 6.16 / 15.7 | 1.31 / 4.71 / 14.3 | 0.645 / 1.31 / 66 | 0.822 / 1.7 / 18.6 | 1.27 / 3.1 / 14.3 |
| cc18_3573@1000 | 1000 | 716 | 10 | **1.39** / 2.83 / never | 1.72 / **2.74** / **6.76** | 1.88 / 5.85 / 11.8 | - | - | - | 4.57 / 6.07 / 25 | 6.36 / 9.26 / 157 | 13.4 / 22.8 / 44.6 |

### BIG, ridge 1/n

Cores: 5500 MHz; calibration (five Newton iterations on a made-up 2,000 x 40 problem): 0.231 to 0.231 ms.

| cell | n | d | K | tuned Adam | row method (R2) | row method (earlier rules) | Newton | Newton, sampled Hessian | Bohning, then Newton | L-BFGS | L-BFGS, scaled columns | TRON |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 8124 | 112 | 2 | **0.050** / **0.251** / never | 0.123 / 0.522 / **0.892** | 0.159 / 0.564 / 1.23 | 4.31 / 6.28 / 10.2 | 3.51 / 5.49 / 8.45 | 4.87 / 6.84 / 9.78 | 0.995 / 1.29 / 2.92 | 0.962 / 1.36 / 2.84 | 2.86 / 3.41 / 5.93 |
| phishing | 11055 | 68 | 2 | **0.156** / **0.544** / never | 0.316 / 0.556 / **1.04** | 0.188 / 0.588 / 1.6 | 2.67 / 3.28 / 5.68 | 1.13 / 1.75 / 4.16 | 2.71 / 3.92 / 5.73 | 0.903 / 1.38 / 4.39 | 0.958 / 1.43 / 4.38 | 2.08 / 2.76 / 6.99 |
| codrna | 59535 | 8 | 2 | 0.127 / **0.308** / 18.5 | **0.087** / 0.312 / **1.29** | 0.073 / 0.189 / 2.6 | 1.01 / 1.26 / 1.77 | 0.813 / 1.03 / 1.6 | 1.2 / 1.44 / 1.69 | 2.21 / 2.72 / 5.2 | 2.14 / 2.35 / 5.85 | 1.82 / 1.82 / 2.78 |
| shuttle | 43500 | 9 | 7 | **0.86** / 3.26 / never | 1.55 / **2.43** / **5.27** | 1.4 / 3.17 / 10.5 | 40.8 / 79 / 93.9 | 44.7 / 94 / 113 | 14.1 / 47.7 / 61 | 13.2 / 37.6 / 150 | 12.7 / 38.8 / 142 | 44.5 / 208 / 468 |
| ijcnn1 | 49990 | 22 | 2 | **0.106** / **0.501** / 5.23 | 0.229 / 1.17 / **2.19** | 0.15 / 0.837 / 3.65 | 2.92 / 3.53 / 4.14 | 2.09 / 2.95 / 3.57 | 3.44 / 3.44 / 4.67 | 1.85 / 3.01 / 3.71 | 1.98 / 3.13 / 4.64 | 4.59 / 6.38 / 8.35 |
| protein | 17766 | 356 | 3 | **5.01** / 11.9 / never | 5.87 / **8.29** / **55.2** | 5.99 / 9.6 / 75.8 | 124 / 184 / 490 | 80.6 / 141 / 440 | 36.3 / 54.4 / 368 | 17.3 / 31.2 / 698 | 20.2 / 37.6 / 624 | 34.2 / 56.3 / 478 |
| seismic | 78823 | 50 | 3 | **2.52** / 8.08 / never | 3.64 / **5.41** / **10.7** | 3.72 / 6.83 / 15.6 | 46.8 / 55.6 / 73.2 | 26.1 / 34.9 / 52.6 | 47.8 / 56.6 / 74.2 | 25.2 / 46.8 / 172 | 25.8 / 52.5 / 187 | 68 / 99.7 / 187 |
| connect4 | 67557 | 126 | 3 | **2.29** / 7.39 / never | 3.31 / **7.18** / **18.6** | 3.41 / 7.96 / 21.4 | 68.4 / 99.8 / 131 | 82.3 / 211 / 307 | 36.2 / 58.4 / 194 | 37.6 / 57.1 / 142 | 39.1 / 55.8 / 137 | 50.9 / 50.9 / 110 |
| sensorless | 58509 | 48 | 11 | **5.25** / 33.1 / never | 5.85 / **9.56** / **24.3** | 8.27 / 14.7 / 39.2 | never / never / never | never / never / never | 6077 / 7988 / 8822 | 136 / 495 / 1981 | 141 / 484 / 1886 | 669 / 3826 / 9001 |
| w8a | 49749 | 300 | 2 | **6.73** / 19.7 / never | 11.2 / **15** / **24.6** | 11.3 / 15.2 / 30.7 | 246 / 325 / 481 | 1013 / 1131 / 1288 | 298 / 378 / 536 | 57.3 / 120 / 803 | 66.8 / 133 / 796 | 168 / 334 / 937 |
| cc18_6 | 18000 | 17 | 26 | **0.906** / 2.61 / never | 1.59 / **2.41** / **7.31** | 2.16 / 4.03 / 12.6 | 306 / 344 / 420 | 263 / 301 / 377 | 114 / 152 / 228 | 16.3 / 28.7 / 90.5 | 16.3 / 28.8 / 86.4 | 57.9 / 85.4 / 114 |
| cc18_28 | 5058 | 63 | 10 | **0.398** / 1.65 / never | 0.478 / **0.761** / **1.67** | 0.489 / 1.2 / 3.04 | 171 / 213 / 277 | 171 / 213 / 277 | 32.3 / 42.9 / 74.7 | 2.29 / 4.16 / 13.8 | 2.31 / 4.39 / 14.8 | 9.08 / 16.9 / 26.6 |
| cc18_32 | 9892 | 17 | 10 | **0.273** / 0.917 / never | 0.438 / **0.659** / **1.74** | 0.621 / 1.27 / 3.4 | 12.4 / 15.4 / 21.5 | 7.39 / 13.5 / 16.5 | 12.8 / 15.9 / 22 | 3.54 / 6.67 / 22.5 | 3.38 / 6.37 / 21.9 | 13.6 / 17.9 / 28.2 |
| cc18_2074 | 5787 | 37 | 6 | **0.236** / 1.13 / never | 0.305 / **0.553** / **1.44** | 0.413 / 0.774 / 2.06 | 6.77 / 8.42 / 11.7 | 5.33 / 8.65 / 12 | 6.77 / 8.44 / 10.1 | 2.68 / 6.07 / 17.4 | 2.49 / 5.66 / 17.3 | 4.4 / 6.51 / 15.3 |
| cc18_7592 | 43957 | 109 | 2 | 4.37 / never / never | **2.25** / **3.73** / **7.39** | 2.13 / 3.47 / 8.53 | 18.9 / 24.4 / 40.7 | 73.9 / 79.3 / 90.2 | 26.6 / 35.4 / 46.3 | 9.53 / 12.7 / 32.1 | 9.41 / 13.5 / 32.8 | 21 / 36.3 / 68.4 |
| cc18_14952 | 9949 | 69 | 2 | **0.135** / **0.349** / never | 0.281 / 0.533 / **0.973** | 0.166 / 0.564 / 1.44 | 2.33 / 3.38 / 4.94 | 1.01 / 2.07 / 3.64 | 2.17 / 3.22 / 4.78 | 0.579 / 0.813 / 2.59 | 0.573 / 0.747 / 2.41 | 1.39 / 1.79 / 4.73 |
| cc18_146195 | 60801 | 127 | 3 | 5.73 / 10.4 / never | **3.01** / **6.72** / **18.1** | 3.1 / 7.24 / 19.8 | 61.6 / 90 / 118 | 26.3 / 42.4 / 71.6 | 30.7 / 50.6 / 162 | 19.8 / 32.2 / 72.3 | 21 / 31.1 / 74.3 | 44 / 70.5 / 99.5 |

### BIG, ridge 0.01/n

Cores: 5500 MHz; calibration (five Newton iterations on a made-up 2,000 x 40 problem): 0.232 to 0.232 ms.

| cell | n | d | K | tuned Adam | row method (R2) | row method (earlier rules) | Newton | Newton, sampled Hessian | Bohning, then Newton | L-BFGS | L-BFGS, scaled columns | TRON |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 8124 | 112 | 2 | **0.049** / **0.19** / 3.37 | 0.229 / 0.521 / **0.866** | 0.158 / 0.62 / 1.44 | 4.33 / 7.27 / 13.4 | 3.57 / 6.54 / 11.5 | 4.87 / 8.43 / 15.6 | 1 / 1.39 / 3.17 | 0.965 / 1.36 / 2.89 | 2.89 / 4.17 / 7.37 |
| phishing | 11055 | 68 | 2 | **0.156** / **0.427** / never | 0.318 / 0.558 / **1.45** | 0.191 / 0.637 / 2.74 | 2.69 / 3.9 / 7.17 | 1.14 / 2.37 / 5.63 | 4.04 / 5.64 / 9.65 | 0.916 / 1.65 / 7.22 | 0.983 / 1.56 / 6.55 | 2.15 / 3.79 / 12.4 |
| codrna | 59535 | 8 | 2 | 0.124 / **0.304** / 21.8 | **0.088** / 0.428 / **1.45** | 0.074 / 0.163 / 2.84 | 1.29 / 1.29 / 1.8 | 0.841 / 1.07 / 1.67 | 1.2 / 1.45 / 1.7 | 2.19 / 2.76 / 8.1 | 2.17 / 2.38 / 6.46 | 1.83 / 1.83 / 2.74 |
| shuttle | 43500 | 9 | 7 | **1.42** / never / never | 1.84 / **4.16** / **36** | 2.16 / 6.95 / 157 | 45.2 / 59.3 / 87.4 | 63.8 / 89.5 / 113 | 29.4 / 54.2 / 87.1 | 23.6 / 179 / 1105 | 21.3 / 189 / 1235 | 66.9 / 531 / 1431 |
| ijcnn1 | 49990 | 22 | 2 | **0.106** / **0.5** / 5.23 | 0.236 / 1.18 / **2.28** | 0.15 / 0.84 / 3.66 | 2.92 / 3.53 / 4.15 | 2.12 / 3 / 3.61 | 3.44 / 3.44 / 4.66 | 1.85 / 3.02 / 3.72 | 1.96 / 3.12 / 4.64 | 4.58 / 6.35 / 8.32 |
| protein | 17766 | 356 | 3 | **5.2** / 22.8 / never | 5.82 / **9.92** / **187** | 5.83 / 13.3 / 173 | 123 / 183 / 548 | 80.3 / 140 / 505 | 36 / 55.7 / 482 | 18.8 / 46.2 / never | 19.9 / 54.3 / never | 33.8 / 116 / 1063 |
| seismic | 78823 | 50 | 3 | **2.62** / 8.09 / never | 3.86 / **5.54** / **10.9** | 3.84 / 6.7 / 20.3 | 47.3 / 56.2 / 73.9 | 26.1 / 35 / 52.9 | 48.3 / 57.2 / 75 | 25.6 / 48.7 / 208 | 27.5 / 56.2 / 229 | 68.4 / 131 / 182 |
| connect4 | 67557 | 126 | 3 | **2.28** / 7.38 / 49.1 | 3.37 / **7.27** / **17.8** | 3.4 / 8.04 / 24.3 | 68.6 / 100 / 132 | 30.1 / 48 / 80.7 | 35.1 / 60.7 / 239 | 36.8 / 56.8 / 144 | 38.4 / 55.4 / 139 | 50.5 / 50.5 / 111 |
| sensorless | 58509 | 48 | 11 | 27.9 / never / never | **10.1** / **59** / **188** | 17.5 / 86.7 / 410 | never / never / never | never / never / never | 20007 / 22937 / never | 599 / 4668 / never | 590 / 4787 / never | 9800 / never / never |
| w8a | 49749 | 300 | 2 | **8.19** / 19.6 / never | 11.2 / **14.2** / **38.5** | 11.3 / 15.2 / 66.2 | 246 / 324 / 565 | 1690 / 1768 / 2009 | 280 / 368 / 630 | 61.5 / 131 / 1567 | 67.7 / 141 / 2517 | 168 / 334 / 3210 |
| cc18_6 | 18000 | 17 | 26 | **1.05** / 3.28 / never | 1.62 / **2.8** / **7.94** | 2.21 / 6.14 / 20.3 | 229 / 266 / 380 | 186 / 261 / 337 | 151 / 189 / 227 | 18.3 / 36 / 118 | 18.5 / 34 / 111 | 59.8 / 92.4 / 166 |
| cc18_28 | 5058 | 63 | 10 | 1.05 / 6.43 / never | **0.787** / **1.69** / **4** | 1.36 / 2.85 / 7.31 | 74.4 / 106 / 191 | 74.5 / 106 / 192 | 53 / 74.1 / 148 | 4.38 / 11.5 / 55.7 | 4 / 11.1 / 54.8 | 21.2 / 57 / 106 |
| cc18_32 | 9892 | 17 | 10 | **0.459** / 4.25 / never | 0.589 / **1.38** / **4.75** | 1.07 / 3.33 / 11.1 | 15.4 / 21.5 / 27.6 | 10.3 / 16.4 / 25.5 | 15.4 / 21.5 / 30.6 | 5.39 / 14.8 / 106 | 5.08 / 15 / 124 | 21.6 / 46.3 / 104 |
| cc18_2074 | 5787 | 37 | 6 | **0.415** / 2.36 / never | 0.434 / **0.863** / **3.05** | 0.536 / 1.9 / 5.7 | 8.41 / 10.1 / 13.4 | 6.97 / 8.63 / 11.9 | 6.77 / 8.42 / 11.7 | 3.96 / 9.09 / 36.2 | 3.93 / 9.39 / 38.3 | 7.2 / 9.99 / 20.1 |
| cc18_7592 | 43957 | 109 | 2 | 5.15 / 22.1 / 47.3 | **2.2** / **3.67** / **6.84** | 2.12 / 3.93 / 9.26 | 20.4 / 26.4 / 44.3 | 53.3 / 58.9 / 75.5 | 26.8 / 35.6 / 46.6 | 9.71 / 13 / 32.8 | 9.59 / 13.7 / 33.5 | 21.3 / 36.1 / 68.8 |
| cc18_14952 | 9949 | 69 | 2 | **0.14** / **0.397** / never | 0.285 / 0.538 / **1.43** | 0.166 / 0.566 / 2.53 | 2.27 / 3.29 / 6.05 | 0.983 / 2.01 / 4.78 | 2.07 / 3.09 / 5.86 | 0.54 / 0.801 / 3.35 | 0.534 / 0.688 / 3.02 | 1.24 / 2.05 / 6.67 |
| cc18_146195 | 60801 | 127 | 3 | 5.72 / 11.3 / 94.6 | **3** / **6.72** / **17.3** | 3.04 / 7.88 / 25 | 61.7 / 90 / 118 | 26.7 / 42.7 / 71.9 | 30.4 / 50 / 160 | 19.5 / 31.6 / 71.3 | 20.8 / 30.6 / 73.3 | 43.3 / 69.4 / 97.8 |
