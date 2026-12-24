# Independent check of note T9, part A (rate of the table method with an exact second moment)

Object: `t9_rate_and_validity.tex`, from the overview to the section "What part A says about the step". Part B was not read for correctness.
Script: `adam/checks/t9_verify_a.py`, written from the statements, sharing no code with the author's `t9_rate.py`. Parts: `id one two rec mean heavy expo`.
All figures are natural logarithms of the factor of the gap per pass unless said otherwise. Random synthetic data only.

## 0. Overview

- **The proved core holds.** The five lemmas, Theorem "one pass", Corollary "exponent one half" and Theorem "constant" (0.1934 sqrt(r)) were re-derived line by line; no false step was found.
  Two scopes were missing in the overview and are now written: the constant needs many unknowns (n r large), and "the best step" is the zero of the mean factor for the actual number of blocks.
- **Four statements outside that core were wrong or too strong, and are corrected in the note:**
  1. the long-step limit of a table that knows a mean curvature (stability constant 1.834, not 1.594; best factor 0.391 r^(3/4), not 0.479);
  2. the count with the squares of the leverages is *not* safe for every kind of unequal rows (counterexamples that diverge at the recommended step);
  3. "factor >= max q(c h)^2" was tagged proved for every r; it is proved only in the limit r -> 0;
  4. "factor about 0.08 as soon as n >= 3.3 tr(A)/h_min" is the limit value for small r; at the threshold the simulation gives 0.13 to 0.18.
- **Gap with the engine**: it was said only in the last section. It is now in the overview and at the head of the section on the step. The largest gap was not said at all: part A models a table of *gradients*,
  the engine's table also keeps the *curvature* of every row, so the noise behind the sqrt(r) law would vanish on a quadratic with the full correction.

## 1. Statement by statement

| Statement (tag) | Verdict | Evidence |
|---|---|---|
| Order of the four sizes of noise, n_eff, mean of R for Gaussian rows (p) | confirmed | re-derived |
| Lemma splitting, bounds e^{2c}, K_R (p) | confirmed; "K_R = 104 at c = 1.7" is at c_0 | re-derived; error 1e-15 on 5 random cases, blocks of 1 to 8 |
| Lemma closed forms (p) | confirmed | re-derived; N x error constant for N = 200, 400, 800 at c = 0.5, 1.7, 6, 40 |
| Lemma Hoeffding (p) | confirmed | re-derived; all orders for (n, b) = (6,1), (6,2), (6,3), (7,1), 12 digits |
| Lemma feedback (p) | confirmed | re-derived: both Cauchy-Schwarz steps, conditioning on the past, Gronwall |
| Lemma quadratic statistics, constant 34 (p) | confirmed | re-derived with the count 2 + 8 + 6 = 16; largest ratio 0.32 in 3000 cases |
| Theorem one pass (p) | confirmed, constants uniform in n, b, D | re-derived, 144 = 2(2 + 70) included; worst case over start and table (eigenvalue problem), 22 cases, n = 6 to 128: no growth with n; E\|h\|^2/(rG) at most 1.94 (c = 1.7) and 267 (c = 6) |
| Corollary one half (p) | confirmed; scope added | re-derived. At c_0 itself the bound is K^2 (1/N + r^{1/4})^2; sqrt(r) needs the zero of phi_N (1, 1.17, 1.42, 1.65, 1.69 for N = 1, 2, 5, 30, 100) |
| Theorem constant, 0.19344 sqrt(r) (p) | confirmed; "(r -> 0)" replaced by the real condition | re-derived, three relations and the induction; C = 0.25886, Lambda_1 = 0.14455. Rows with R = rI: -4.785 (law -4.760) for D = 32, n = 16384; -5.74 (law -5.45) for D = 2, which shows that n r -> infinity is needed |
| Same factor for few unknowns, sqrt(Lambda (C r - 0.4257^2/n)) (d) | added | -5.67 for D = 2 (simulated -5.74), -4.81 for D = 8 (-4.82) |
| Noise measured by r_* at c_0 (d) | confirmed for small leverages | -3.73 (law -3.74), -3.96 (-3.75); -2.18 (-2.64) when a row has leverage 0.25 |
| Recursion per pass (d) | confirmed; "only the closure is missing" corrected | re-derived; it also drops 1/n against r. Own code: within 0.13 at r = 1/124 and 1/32 |
| Long steps, 1.594/r, and block formula (d) | confirmed for the table of gradients | re-derived; -2.93, -2.01, -0.98, -0.34 against -3.13, -2.10, -1.00, -0.37; thresholds of the recursion 1.564, 1.546, 1.513, 1.443 |
| Flatness: 12, 11, 8 (d) | confirmed | r = 1/32: worst -2.07 at c = 5 to 6.4 |
| Second valley, 1.14 r^{-2/5}, 0.856 r^{3/5} (d) | confirmed | re-derived; recursion -2.80, -4.23, -5.61 (law -2.92, -4.30, -5.68) |
| Unequal rows, r_o in place of r (d); r_o <= max h(1-h) <= 1/4 (p) | confirmed | re-derived; leverages at most 0.05: -1.60, -0.57 (formula -1.79, -0.82) and -1.48, -0.52 (-1.64, -0.60). Too optimistic with leverages near 0.25: divergence at c r_o = 1.36 where it announces -0.39 |
| "The count with the squares errs on the safe side" (d) | **refuted in general, corrected** | 400 rows alone in 4 of 32 directions: r_o = 5.4 r_1; c r_1 = 0.2 gives -0.57 (announced -2.93), 0.5 diverges. 40 rows alone in 4 of 128 directions: divergence from c r_1 = 0.1 |
| One heavy row, threshold 0.45 (d, n) | confirmed; -0.39 becomes -0.37 | own 2 x 2 model, 240 blocks; for w <= 0.45 also stable at c = 40 to 400 with 1500 blocks; 0.193 w is the limit w -> 0 (1.37 times larger at w = 0.1) |
| p < 1, short steps, "factor >= max q^2" (p) | **downgraded**: proved for r -> 0, open for r > 0 | the mean of a pass is not phi_N x. No counterexample: 150 exact cases (n = 5) and the cases with one heavy row |
| p < 1, long steps, tr(VP) (d) | confirmed for Gaussian rows | re-derived; -1.73, -0.61, -0.10, 0.72 (spread 10), -1.60, -0.23, 1.39 (spread 100) |
| Consequence, "at most about 0.08" (d) | **corrected** | D = 32: 0.17, 0.18, 0.13 at the threshold; 0.07 to 0.20 above it |
| Table with stored curvature: algebra (d) | corrected | the noise needs the term S_N to have mean zero; C and Lambda_1 are right |
| Same, long steps and best step (d) | **refuted, corrected** | the path relaxes at the rate c, not c zeta: 2cP = c^2 zeta^2 r (P + M). Simulated -1.36, -0.50, -0.05 at kappa = 1, 1.5, 1.7; new formula -1.35, -0.54, -0.11; old -0.95, -0.16, +0.21. The author's own best steps now agree within 0.03 (0.17 to 0.22 before) |
| Curvature known for some rows (d) | confirmed | re-derived; the five zeros and maxima recomputed |
| Step, item 1 (d) | corrected | n r_o for unequal rows, not the count with the squares |
| Step, item 2 (d) | confirmed for the first half, scope added to the second | 20 % error: -3.19 against -2.07 (r = 1/32), -4.35 against -3.43 (1/819). One direction at half: slower for small r (-2.07 against -3.39), equal at r = 1/32 (-2.22 against -2.05) |
| Step, item 3 (d) | confirmed | threshold of the one-row model |

## 2. Not checked

- The figures of the author's tables were compared at some steps only, not cell by cell; Table "unequal rows" and the paragraph with one data set at a time were not rerun.
- The new long-step formula for stored curvature is a derivation checked by simulation, not a theorem.
- No experiment with the engine itself was made. `t9_rate.py --part mean` still prints the old law 0.479 r^(3/4).

## 3. Command

`python3 adam/checks/t9_verify_a.py --part id one two rec mean heavy expo` (under a minute per part on 8 cores).
