# Second reading of Theorem "tolerance" (note T9, Section 14.1), 25 December 2026

## Verdict
- **The theorem is right.** Parts (a), (b), (c) and everything they use (Propositions `prop:row` (a), (c) and `prop:whole`, Theorem `thm:local`,
  Corollary `cor:short`, Theorem `thm:avg`) were derived again line by line; no error in a formula. Tag changed from "p, second reader needed" to "p".
- **Three hypotheses were used but not written; now they are**: the first moment must be small at the start (after the first pass it is not zero);
  V must be bounded below from the first update on; every bound must hold at every update, not in the mean.
- **The bound "metric within a relative error below 1/2" is not needed.** New Proposition `prop:weak`: the metric only has to stay between two
  positive multiples of the exact one, and the condition on the step no longer contains the data (no S). It allows a step 1/75 to 1/280 of the
  default, against less than 1/1000 before.
- **The default step cannot be covered by any theorem of this form.** New Proposition `prop:nec`: with theta = 0 there is an example that diverges as soon
  as the step exceeds 2/(3N - 2), N updates per pass; the default is 5/N. With theta = 1 the same example converges.
- **Weak point in the method**: payments sampled at random are right in the mean only, and nothing bounds the kept curvature surely.
- The two new propositions are mine: proved and tested, **read by nobody else**.

## What to write in a report (plain words)
Once its first pass is over, and close enough to the solution, the dense form of CT-Adam provably converges: the distance to the solution shrinks
geometrically, provided the learning rate is small enough. This holds for any value in [0, 1] of the regression coefficient theta, any order that visits every
row once per pass, any extra re-reading, and any stored curvature that stays bounded (the less accurate it is, the smaller the learning rate). When the metric is
accurate, a sufficient learning rate follows from the number of updates per pass alone: 1/75 of the default for 24 updates per pass, 1/161 for 150. The theorem
does not explain why the default learning rate works: on a small example the default diverges with theta = 0 and converges with theta = 1, so a guarantee would
have to use how theta is estimated. It says nothing about the first pass, the diagonal form, convergence from far away, how close is "close enough", or the value of the factor.

## Full statement, with all hypotheses (Proposition `prop:weak`)
1. Problem: softmax regression with n rows, ridge lambda >= 0, solution W*, exact second derivative H* positive definite (on the class directions
   of sum zero). Norm of H*.
2. Table: for each row the exact logits and residual of its last reading, and any symmetric U_i with U_i 1 = 0.
3. Direction g_t: table, prediction theta_t U_i (move of the logits), correction with weight c_t = u_t / |B_t| for the new rows (u_t rows not yet read in the
   pass, B_t included), weight 1 for the rows read again.
4. Every row is read at least once per pass, is new at most once per pass, and is read at least once in any Q successive updates.
   Any order; it may depend on the past.
5. -vartheta C_i <= C_i - theta_t U_i <= vartheta C_i for all rows and updates (C_i exact curvature at the table point). vartheta = 1 if 0 <= theta_t U_i <= 2 C_i.
6. Metric: v_- H* <= V_t <= v_+ H*, 0 < v_- <= v_+, up to errors that vanish near W* as t grows; V_t bounded below from the first update on.
7. Step W - gamma V_t^-1 m_t (m_t first moment, corrected for its bias), 0 <= beta1 < 1, 0 < gamma <= v_-, constant gamma, no active bound on the travel.
8. Condition: gamma [ (v_- + v_+) Gamma + v_+ beta1 / (1 - beta1) ] < v_-^2, with Gamma = vartheta min( A S Q / 2, Q + 2 Sigma ),
   Sigma^2 = largest sum over a pass of (c_t - 1)^2. For equal blocks and no re-reading: Gamma <= vartheta (2N + 1.16 N^1.5).
9. Start: point, table and first moment close enough to the solution (no size is given).

Then the distance tends to zero geometrically (no value of the factor is given). Hypotheses 5 and 6 are pathwise: with random payments the conclusion holds on the
event that they hold. theta_t may depend on the block: no mean is ever taken.

## Line by line
| Point | Result |
|---|---|
| gradient error = mean of (1 - c_i) eps_i x_i^T | right; rows read again cancel, rows read again before their turn leave u_t |
| A^2 = max(1, n / min B - 1) | right (maximum at u = n) |
| part (a) | right; nearly attained: 0.992 of the bound with one heavy row, n = 64 |
| table point against the solution, C_i against H* | right, factor e^(a/2) |
| elimination of the first moment, roots, signs and sums of the two responses | right, double root included |
| the two bounds of the distance to the table, chi < 1 - 2 tau_V | right; no circular use: constants are uniform in t, T is fixed first, then the start |
| part (c) | right; the size of the neighbourhood depends on how fast vartheta_t tends to 0 |
| Q <= 8n/b + O(1) | right up to rounding: an update advances by b/4 - 1/2 rows at least, never less than one; reworded |
| `thm:avg` with real roots (induction on q_t) | right |
| "vartheta = 1: weights not yet paid" | true only for payments that write the exact value; with sampling U_i can be far above C_i |
| "for every problem there is a kappa" | order of the quantifiers repaired: vartheta, v_-, v_+ must exist before kappa; they do if lambda > 0 and the U_i stay bounded |
| bound on the travel "measured inactive" | proved near the solution if the feature matrix that measures the travel is positive definite |

## Numbers (`adam/checks/t9_second_reader.py`; development tests on random problems)
| Test | Result |
|---|---|
| error of one update, hill climbing, 168 problems | at most 0.88 of (a), 0.97 of the bound without S |
| sum over a pass, 112 problems, small moves | at most 0.52 of the bound |
| full iteration at 0.98 of the allowed step, adversarial theta, curvatures, metrics, orders | 560 of 560 below 1e-10 (280 per condition), distance at most 1.05 x start |
| adversary over one period, n = 4 to 32, beta1 = 0 or 1/2 | smallest unstable step x Q: 0.70 to 9.4; 6 to 272 times condition (b), 5 to 138 times the new one |
| default step, heavy block, beta1 = 1/2, N = 16 to 128 | factor per pass 8.9 to 9.4 (theta 0), 1.21 (0.5), 0.22 to 0.30 (0.8); random place: 5.0 to 5.7, 0.91 to 0.94, 0.25 to 0.26 |
| same in the full softmax iteration, N = 16, 32, 64 | theta 0: 1e-6 to 0.07-0.09 in 5 passes; theta 1: rounding level |
| metric right in the mean only (0.001 or 1.999 with probability 1/2) | diverges, mean log factor +2.27 per update |
| sampled payments, point fixed, 4000 rows, 3 spreads x 3 seeds | a kept weight reaches 45 to 830 times the exact one; all within tolerance after 7 to 22 passes; largest changes first, same budget: 5 passes |

## What failed on the way
- First version of the iteration test: 7 runs of 600 stopped between 1e-10 and 4e-9. Cause: the reference solution was only that accurate (line search
  stops early). Six plain Newton steps added; rerun with other problems: 560 of 560.
- First version of the bound tests: ratios above 1. Causes: a bound equal to zero (rounding divided by zero), and hill climbing that made the moves large
  (S x move above 2) although the bound per pass is for small moves. Corrected (rounding removed, moves normalised).

## Not checked, open
- `prop:weak` and `prop:nec` by another reader.
- The gap of order sqrt(N) between the two (10 to 22 for N = 24 to 150).
- Whether sampled payments stay bounded for ever, and whether paying the largest changes first helps the real method (simulation only).
- The size of vartheta in runs of the real method. The measured S, A and eigenvalues quoted in the note are the verifier's, not re-measured.

Commands: `python3 adam/checks/t9_second_reader.py --part P --seed S --effort E`, P among `bound` (E 1.4, seeds 1 to 4), `run` (E 1, seeds 1 to 7), `worst` (E 1, seeds 1, 2),
`default`, `mean` (seeds 1 to 3).
