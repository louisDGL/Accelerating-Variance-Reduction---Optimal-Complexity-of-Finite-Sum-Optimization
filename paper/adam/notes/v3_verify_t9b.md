# Check of note T9, part B (from Section "Part B: one row" to the end), 24 December 2026

## Overview
- **Every statement tagged "proved" in part B holds, except one sentence and one line of the overview, both corrected.** Each proof was
  re-derived line by line and attacked by a new script written from the statements (`adam/checks/t9_verify_b.py`): no violation.
- **Refuted and corrected**: "the exponent doubles every pass for a repeated order". It doubles every N + 1 updates at the latest (N blocks per
  pass). Measured factor of the number of digits per pass: 1.78 for N = 2, 1.83 to 1.87 for N = 3, 1.89 to 1.90 for N = 4, not 2.
- **Overclaimed and corrected**: the overview said that one pass shrinks the distance of the point *and of the table*; it is the point only.
- **The error columns of the table of radii were upper bounds presented as the largest error**; replaced by the exact values (new formula with a
  proof). At tau0 = 1 the old numbers were up to 1.7 times too large; the conclusion stands.
- **Radius test**: fair (same seeds, budget and engine), but the constant eta = 1.5 was chosen among seven on the same runs, against three
  values of tau0. The mean gain is 10 % with sensorless2k, 6 % without. Text corrected.
- **The method itself (`_ctadam.py`) is not covered by the local theorems.** I added a theorem (Section 14.1, `thm:tol`) that covers
  tolerance, regression coefficient and rows read again. It gives linear convergence for a small enough step only: the default step is more
  than a thousand times too long for its condition. It needs a second reader.

## Statement by statement
| Statement | Verdict | Evidence |
|---|---|---|
| `prop:row` (a) to (f), exact value and sharpness | confirmed | proofs re-read; hill climbing over 431,898 pairs, 2 to 6 classes: no ratio to a bound above 1 + 1e-9, ratio 1.000000 reached in each of (a) to (d) and (f) |
| largest error for a given kappa, `eq:exact` | added, proved | random rows never exceed it (ratio 1.000003, rounding of kappa) |
| `prop:whole`, two bounds | confirmed, wording completed | sum zero was missing for the second bound, meaning of the inverse for lambda = 0 added; 150 problems, lambda = 0 and d > n included: ratios up to 1.000000 |
| `cor:whole`, block | confirmed | all blocks enumerated: mean exact to 4e-15, second moment at most 0.37 of the bound |
| `cor:radius` (A), (B), mixture, with curvature | confirmed | algebra; t_i <= S_i^2 kappa_i / 2 checked (ratio up to 1.000000) |
| engine's rule, 0.824, 40 %, 68 % | confirmed | recomputed; "the bounds are sharp" corrected (true only while eps (e^R - 1) is small) |
| `tab:radius` | radii spot-checked (the engine's and the kappa = 0.5 and 0.05 rows of the others); error columns corrected | part `row` of the script |
| kept curvature helps balanced rows only | confirmed | algebra |
| `thm:local`, one update | confirmed | constants recomputed (3.332, 1.348); hill climbing at S d = 1/4: at most 0.09 of the bound, also for the mean square over all blocks. The letter K was also the number of classes: said now |
| `cor:quad` | bound confirmed; "doubles every pass" refuted, corrected | N + 1 updates (2N for arbitrary orders) right; multiple precision, N = 2, 3, 4, 3 seeds. Reason: the metric still holds the old curvature of the block at the last update of the pass; if it is refreshed first, as NIM does, the factor is 2.00 (one seed) |
| `cor:short` | confirmed | 96 runs for both corollaries, at most 0.30 of the bound |
| `thm:avg` | confirmed; proof completed | "exact for quadratics" lacked an argument about the start: added (every start if V_0 = H*, almost every one otherwise); V_0 need not be close. Products of different matrices: sound, V_t tends to H* and the norm is adapted to one matrix. Softmax, multiple precision: 0.7000 / 0.7000, 0.7102 / 0.7071, 0.8851 / 0.8851, 0.9482 / 0.9487, 0.7055 / 0.7071 (measured / predicted, one run each) |
| gamma = 1, beta1 = 0, beta2 > 0: digits like t^2 [d] | consistent | 4 9 15 26 37 63 84 120 160 digits, passes 1 to 9 |
| region of the local theorems (`sec:limits`) | incomplete, corrected | the corollaries also need K d <= 1: gap below 1/(58 (N-1) Deff^2) at best, much smaller than the 1/(128 Deff) quoted |
| curvatures not kept exactly, 0.002 per pass [h] | arithmetic only | not checked further |
| slope 1/2 from the cheapest radii [d] | confirmed | derivative recomputed |
| rules for beta1 and gamma (`sec:engineB`) | confirmed for exact curvatures, scope restricted | numbers recomputed; the real engine is slower (below) |
| NIM | confirmed, two precisions added | pages 4 and 5 read as images: n initial points and exact steps; matrix refreshed too. The misprinted brackets are as reported |
| SVRN | confirmed, "with high probability" added | pages 7, 8 and 23 read as images |

## Radius test, re-read from the logs (cost to 1e-6, same seeds)
| | eta 1.5 / tau0 0.7: ratio of medians | seeds faster |
|---|---|---|
| sensorless2k | 0.676 | 4 of 4 |
| w8a2k | 0.835 | 10 of 12 |
| shuttle2k | 0.878 | 11 of 12 |
| protein2k | 0.927 | 12 of 12 |
| mushrooms, connect2k, phishing, codrna3k | 0.919, 0.975, 1.000, 1.055 | 7, 9, 5, 5 of 12 |

Geometric mean 0.90 (0.94 without sensorless2k); 0.91 against tau0 = 1, the best single constant of the engine. The seeds are
the same: a re-run of two rules on shuttle2k reproduced eleven of the twelve seeds of the table to all printed digits. The two-seed runs on the larger sets decide nothing.

## The method `_ctadam.py`, part by part
| Part | Hypotheses of `thm:local` / `thm:avg` |
|---|---|
| visit weight u/(n b) | satisfied; b becomes the number of new rows of the block |
| rows read again, weight 1/n | outside the statement, harmless: their error cancels; A replaces sqrt(N-1) |
| theta in [0, 1] | not satisfied (theta = 1 needed); covered by `thm:tol` |
| tolerance 30 %, budget and sampling of the payments | not satisfied: the local rate is linear, never superlinear. Covered by `thm:tol` if the metric is right within a factor 1/2 |
| 30 % row by row | false in practice: the budget binds, up to 76 % of the non-negligible weights are off by more (px_codrna3k) |
| sampled metric of the first pass | only the first pass; its memory fades (beta2 = 0.5), covered by `thm:avg` as completed |
| step | at most 1/2, so never the superlinear case; first pass (exponent below 1, longer step) outside |
| bound on the travel | not covered; inactive in all twenty runs below the distance 1e-5 |

**Smallest honest theorem**: for every problem there is a value of `kappa` below which the dense method, after its first pass and close enough to the
solution, converges geometrically, for any theta in [0, 1], any rows read again and any payments that keep the metric within a factor 1/2,
if the bound on the travel is inactive.

Measured (five development problems, two seeds, one run per cell; scripts `work/measure*.py` of the private copy `v3b`):
- eigenvalues of H*^-1 V at the end: 0.79 to 1.35, so the hypothesis on the metric holds;
- S = 25 to 2066: S d <= 1/4 holds only below gaps of 5e-5 to 7e-9. The local theorems describe the last digits;
- factor of the distance per update from 1e-5 to 1e-11: 0.87 to 0.91 on the four small problems (rho_lin 0.707), 0.96 to 0.97 on phishing (0.938).
  With all changes paid: 0.76 to 0.85, and 0.943 to 0.947;
- theta keeps a memory of the first updates near the solution when there are fewer than about 54 updates per pass, and stops below 1 (0.91 to 0.99
  in 7 of 8 runs with all changes paid). Forcing theta = 1 after the first pass: faster in 4 runs of 10 at the default constants, so no reason to change it.

## Not checked
- `thm:tol` by a second reader; its test covers 30 small random runs (all converge) and the bound of the gradient (at most 0.13 of it).
- The worst factor per pass, root of rho^(N+1) = 2^(N-1)(rho+1), is derived, not proved.
- The radius table (`tab:test`): two cells were re-run (shuttle2k, tau0 = 0.7 and eta = 1.5); for the rest only the logs were read.
- That the bound on the travel stays inactive near the solution is measured, not proved.

Commands: `python3 adam/checks/t9_verify_b.py --part row --effort 4` (28 s), then `whole`, `local`, `order`, `avg`, `tol` (90 s at most each).
