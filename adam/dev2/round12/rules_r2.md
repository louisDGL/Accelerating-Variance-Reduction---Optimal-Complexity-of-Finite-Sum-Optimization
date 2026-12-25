# The row method, rules R2 (25 December 2026, evening). Reference code: psa_final.{c,py} in this folder

R2 = rules R1 (`adam/recognized/psa_rules.md`) as corrected by the agent "laws" (psa_clean: no look at the data that is not counted, runs that do not depend on where they are measured, safe solvers) with seven changes. No constant is
tuned per problem. Problem, state (table r_i, mean J, curvatures L_i, average A) and the metric P are those of R1.

## What changes
1. FITTED OWN STEP. From pass 2 on, the own step of row i is g_i = theta(y_i) eta / v_i instead of eta / v_i, in its equation AND in its update; the drift keeps eta. y_i = eta L_i / v_i with the L_i of the last visit, theta(y) = (3 + y)/(6 + y)
   (1/2 for short steps, 1 for long ones; it stands for 1/(1 - exp(-y)) - 1/y, the value for which a row alone follows its own gradient flow exactly between two visits). First pass: theta = 1.
2. ROWS ONE AFTER THE OTHER. The drift and the ridge are still applied once per block of 8 visits, but the rows of the block are then treated one after the other, each at the point moved by the previous ones:
     r_i+ = p(W x_i - g_i |x_i|_P^2 (r_i+ - r_i)) - e_y,   W <- W - g_i (r_i+ - r_i) x_i'P,   J <- J + (r_i+ - r_i) x_i' / n,   r_i <- r_i+.
   The damping factor beta of R1 (measured overlap of the rows of a block) disappears.
3. FIRST BLOCK(S): eta = (1/2)/(h0 mean|x|_P^2) over the 64 rows read in advance (R1: 1/4).
4. LEAST NUMBER OF VISITS per pass: 1/4 (R1: 1/2).
5. LIMIT OF THE STEP: eta <= 1/sqrt(n mu Lbar) with mu = lam min_c M_c, the true strong convexity of the ridge in the metric before the mean direction is shrunk (R1: lam / mean_c(1/M_c), which is larger).
6. When the metric is renewed in the first pass, the sum of |r_i|^2 |x_i|_P^2 used by the step is converted to the new metric from column sums sum_i |r_i|^2 x_ic^2 added up at the visits (R1: the old sum was kept).
7. Growth of the step per pass: (1/3)/Lbar (R1: 1/4): c_T = (1/3)(c_1 + T - 1), c_1 = min(1, 3 eta_end Lbar).

## Figures (opened data, development; ten seeds; reads to 1e-2 / 1e-3 / 1e-6 divided by those of psa_clean, geometric means)
SMALL (32 problems, ridge 1/n): .89 / .86 / .76 (slope 1/4), .86 / .83 / .76 (slope .35); at 1e-6 better on 32 of 32.   SMALL, ridge 1e-2/n: .89 / .84 / .70 and .80 / .78 / .68, 300 runs of 320 arrive instead of 269.
BIG (17 full sets, four seeds): 1.00 / .91 / .76 and .99 / .90 / .80.
HARD (10 synthetic problems): .84 / .77 / .68 and .84 / .78 / .74, 100 of 100 instead of 97.
(slopes 1/4 and .35; 1/3 is the compromise: .35 is 2.5 % better at 1e-3, 1/4 is 2 % better at 1e-6, over the four groups.)  Tried on top and dropped: J in the first pass (bad on BIG at 1e-2), first block step 1 (BIG 1.05 at 1e-2), an own
step that decreases inside a pass (no gain).
Against the tuned Adam of the final test (thousands of configurations per problem), reporting seeds 10 to 19: `against_tuned_adam.md` in this folder.

## Each change put back to its value of R1, one at a time (reads divided by those of R2 at 1e-2 / 1e-3 / 1e-6, geometric means, ten seeds; BIG four seeds)
| put back | SMALL, 1/n | SMALL, 1e-2/n (runs at 1e-6, of 320; R2: 300) | HARD | BIG |
|---|---|---|---|---|
| 1. own step equal to the elapsed step | 1.05 / 1.10 / 1.21 | 1.05 / 1.10 / 1.14 (299) | 1.11 / 1.22 / 1.35 | 1.00 / 1.08 / 1.25 |
| 2. rows of a block side by side | 1.02 / 1.00 / 1.04 | 1.02 / 1.01 / 1.13 (280) | 1.02 / 0.97 / 1.04 | 1.01 / 1.00 / 1.04 |
| 3. first block step 1/4 | 1.03 / 1.01 / 1.01 | 1.03 / 1.02 / 1.00 (300) | 1.01 / 1.01 / 0.99 | 1.01 / 1.02 / 0.99 |
| 4. at least 1/2 visit per pass | 1.00 / 1.00 / 1.03 | 1.02 / 1.04 / 1.08 (298) | 1.01 / 0.98 / 1.06 | 1.00 / 1.01 / 1.04 |
| 5. old limit of the step | 1.00 / 1.00 / 1.01 | 1.00 / 1.00 / 1.00 (300) | 1.00 / 0.99 / 1.00 | 1.00 / 1.00 / 1.01 |
| 6. old sum kept at a renewal | 1.00 / 0.99 / 1.00 | 1.00 / 1.00 / 1.00 (300) | 1.01 / 1.00 / 1.00 | 1.02 / 1.01 / 1.00 |
| 7. growth 1/4 per pass | 1.03 / 1.03 / 1.01 | 1.06 / 1.07 / 1.02 (300) | 0.99 / 0.97 / 0.93 | 1.01 / 1.01 / 0.96 |
| all seven (R1 corrected) | 1.16 / 1.20 / 1.32 | 1.19 / 1.27 / 1.45 (269) | 1.19 / 1.26 / 1.38 | 1.02 / 1.10 / 1.27 |
| blocks of 4 | 0.99 / 1.00 / 1.00 | 1.00 / 0.99 / 1.00 (300) | 0.98 / 0.95 / 0.99 | 1.00 / 1.00 / 1.00 |
| blocks of 16 | 0.99 / 0.99 / 1.01 | 1.00 / 1.00 / 1.00 (300) | 0.98 / 1.03 / 1.04 | 1.02 / 0.99 / 1.00 |
Changes 5 and 6 are kept for failures on synthetic problems (`adam/dev2/round8/`), not for these ratios.
