# Audit of CT-Adam before the freeze (independent auditor, night of 24 to 25 December 2026)

Development results only. "Cost" = passes + matrix passes at the first checkpoint with a relative gap at or below the target, no interpolation, on a grid of
1/8 pass (finer than the registered grid, so up to half a pass better than a registered figure), b = 128, lam = 1/n, default setting (kappa = 1), unless said
otherwise. Seeds are 20 to 39 or a subset unless said otherwise. The author's file changed during the audit: v1 = `_ct_adam.py`, v2 = `_ct_adam2.py`,
v4 = `_ct_adam4.py`. SHA-256 (first 8 digits): v1 2bc28d6e, v2 7c1eed18, v4 c194e703. Every figure names its version.

## 0. Overview: verdicts on version 4

| point | verdict | in one line |
|---|---|---|
| 1. charges | **pass** | harness = own recount everywhere tried; no row read without a charge |
| 2. estimator | **pass with one correction** | g, G, H, h equal a loop over rows to rounding, in the three shapes; the wide shape lets W drift along (1,...,1) (Section 2.3) |
| 3. label | **pass with corrections to the text** | plain Adam is recovered bit for bit; `strict` holds if beta2 is described as varying in time, and exponent 1 is stated |
| 4. rules A4.4 | **pass, with a reservation** | one hyperparameter, no name, deterministic; two constants rest mainly on one dataset and its subsample (Section 4) |
| 5. robustness | **pass for v4**, fail for v1 and v2 at lam = 1e-2/n on w8a | v2 diverges on 5 of 200 seeds; the cause is found; the correction in v4 removes it in the runs made |
| 6. sizes of the fresh data | @EDGE_VERDICT@ | @EDGE_LINE@ |

Two faults were found and traced: the travel estimate blind to rare features (v1, v2; corrected in v4), and the drift along the class-constant direction (wide shape
of v4; correction tested, **not in v4**). The author found and corrected a third one (bias of H[W] - h, v1); it is confirmed here.

## 1. Charges

Scripts `charges.py` (v1), `charges4.py` (v4), `recount_old.py` (tool of the earlier audit, on v2). Every primitive is wrapped, rows are counted one by one, and for each
back-projection the rows with a nonzero coefficient must have been charged. Seed 10.

- v1: mushrooms, phishing, codrna, shuttle, connect4, w8a, protein, px_shuttle2k, px_highd (diagonal shape), rcv1, mnist. v4: shuttle, px_protein2k, px_highd (wide shape)@WIDE_IN_LIST@.
  Difference between harness and recount: 0 passes, 0 matrix passes, everywhere. Second run with the same seed: identical iterates.
- No direct read of the features, labels, objective or reference outside `core.py`, no write to a counter (v2: px_shuttle2k, mushrooms, phishing).
- `Table.pay` back-projects rows that are not those of the running batch. Every row it uses has a paid Gram item: 0 exceptions. In the wide shape the first payment comes
  after the first pass and concerns all rows at once, so some of them were read a whole pass earlier. A published method that pays Gram items (NIM) uses the same product.
- What is free but not small: two back-projections per row, plus one when curvature is paid: 5.6 to 15.6 pass-equivalents over 5 to 14 passes, where a plain table method
  spends half of its passes. It matters for seconds, not for the count. The protocol gives it free to all methods.
- `feature_stats` once per run, `probabilities` only on rows just read, the drift control every ten passes: as the published methods.
- Declared memory (v2): 0.87 to 1.18 times the arrays held (phishing 18 % under-declared, rcv1 13 % over-declared).

## 2. Estimator

### 2.1 Against a loop over rows
Scripts `est.py` (v1), `est4.py` (v4). At every update g is recomputed from the docstring by a double loop, with an own count of the rows visited in the pass.

| shape | problems | g, largest difference | table at the end |
|---|---|---|---|
| dense, v1 | five (K = 2, 3, 5; b = 16, 32), 20 passes, one of 8 | 1.8e-16 (absolute) | G, H, h: at most 4e-15 (relative) |
| diagonal, v1 | dense K = 2, sparse K = 4, 20 passes | 4e-15 (relative) | G, S: at most 2.4e-14 |
| wide, v4 | three (K = 2, 3, 5), 10 to 12 passes | 1.4e-16 (absolute) | G, H, h: at most 2e-15 |

The visit weight, the rows read again (weight 1/n), the refresh of h when curvature is paid, V after the first pass, the direction and the length of the dense step were checked in the
same runs. In the wide shape, what is applied is what is stored: g uses the entry taken after the own-row move, and the table keeps that entry.

### 2.2 The bias of v1 and its correction
At a fixed W, with every row read again and paid, H[W] - h must be 0. shuttle, lam = 1e-2/n (`bias.py`): v1 5.8e-7 and 4.5e-7 (seeds 12, 14), which costs a gap of 1.6e-8 and 6.4e-9, the plateaus observed;
v2 5e-15 and 3e-15. The author's reasoning is right. `thinned` cannot skip the zeroing, since its probability is raised to 1 when the change is minus the old weight. The cut of the logarithms and theta < 1
leave no bias once the weight is 0. For the weights that the tolerance keeps, both probabilities are at least 1e-12, so the recovered logarithm is off by about 1e-4 at most: the bias left is small *(estimate, not proved)*.
v2 = v1 bit for bit when no such pair occurs (phishing, ijcnn1, codrna, one seed of px_connect2k). When some occur the cost to 1e-9 moved by at most 0.3 (mushrooms, px_connect2k, px_shuttle2k, two seeds each).

### 2.3 Fault of the wide shape (v4), low severity
`WideTable.step` carries x in single precision. Rounding gives x a component along (1,...,1) over the classes; V gives 0 on it and the preconditioner projects it out, so it is never corrected. W then drifts at constant speed in a
direction that changes no probability and costs lam/2 |W|^2. Synthetic 6,000 x 200, K = 5, wide shape forced (`gauge.py`): gap 6.7e-13 at 12.5 passes, 1.6e-12 at 18.5, all of it the drift; with the
projection, rounding level at 14.5 passes. px_highd shows the same signature (gap 8e-12 at 9 passes, then rising to 2e-11; measured ratio 1.6e-5), without the separation having been made there. No effect was seen at 1e-6 or 1e-9.
Correction tested: subtract the class mean from the step and from x after each update.

The carried x is a rough solution of V x + lam x = m: relative error, median 1e-6, 5 %, 19 % on the three small problems, worst 5.3.

## 3. Label

- `run_plain` = `adam.py`: 400 updates on phishing, px_shuttle2k, px_connect2k, rcv1: difference 0 (v1 and v2).
- First moment: averaged at every update. V: **not averaged in the first pass** (recomputed), then moved about 20 times per pass, without bias correction. The first pass holds 35 to 77 % of the updates made before 1e-6 on
  nine problems (codrna 520 of 701, ijcnn1 473 of 656, px_codrna3k 35 of 88; w8a not measured). A reading that fits A5.1: beta2 varies in time, 0 in the first pass, 1 between two refreshes, 1/2 at a refresh.
- Exponent: 1 after the first pass (a damped Newton step). In the first pass it starts near 1/2 and ends at 0.53 to 0.98 (five problems), then jumps to 1. A5.1 (b) requires this to be said next to the name Adam.
- V is a D x D matrix (dense), one d x d matrix per pair of classes with an approximate solve (wide), a diagonal with exponent 1/2 (sparse). beta1 = beta2 = 0.5 in the dense shapes.
- **Neither average brings performance**: beta1 = beta2 = 0 changes the median cost by -9 to +8 % on eleven problems (8 seeds; v1 on nine, v2 on w8a and connect4), +5 % on px_sensorless2k, no failure. beta1 = 0.9 is worse on most small problems (px_w8a2k: median not reached).
  The text must not credit Adam's averages with the result.

## 4. Rules A4.4

One tuned number, kappa. It saturates: the step is capped at 1/2, so kappa above 1.56 changes nothing at n = 2,000. No dataset name, no clock, no environment variable, no reference value in the file (v2, by search and by the recount).
Ablations, 8 seeds, median cost to 1e-6 (v1; w8a on v2):

| removed or changed | effect |
|---|---|
| decreasing step of the first pass (`first`) | 1.3 to 2.3 times the cost on mushrooms, phishing, codrna, ijcnn1, shuttle and px_codrna3k; -5 to +7 % on the other small ones |
| rows read again (`again` = 0) | 5 of 16 runs fail on px_shuttle2k and px_w8a2k; up to +58 % elsewhere, -4 % on px_connect2k |
| tolerance (`tol` = 0) | px_w8a2k 8.7 to 14.2, px_connect2k 11.1 to 14.9, others within 12 % |
| `start` = 0 | shuttle +18 %, px_shuttle2k +32 %, others within 13 % |
| `ramp` = 0 | w8a 6.5 to 9.0, px_w8a2k 8.7 to 12.7, mushrooms +18 %; shuttle -14 %, px_codrna3k -13 % |
| `long` = 0 | w8a one failure in 8, px_w8a2k +25 %, shuttle +9 %, px_shuttle2k +14 % |
| `prior` near 0 | px_w8a2k 8.7 to 11.7; within 13 % elsewhere, often better without |
| `guard` = 0 | medians within 12 %; worst seed worse on w8a (7.3 to 9.5) and px_w8a2k (10.1 to 14.0) |

**Reservation.** The size of the prior and the first-pass ridge are supported, in these runs, by w8a and its own subsample only (the prior was tested on the subsample, not on w8a itself).
Both have a reason that does not name a dataset (V is singular early in the first pass). Say it in the freeze. With 8 seeds, differences below about 10 % mean nothing.

## 5. Robustness

@ROBUST@

**The divergence of v1 and v2** (w8a, lam = 1e-2/n; `div.py`, `pair.py`). Seed 59: Sigma is sampled once, from about 2 d rows. For features 210 and 188 (33 and 25 rows, 24 in common) the sampled block is [[1.04, 1.20], [1.20, 1.38]],
singular, where the true one is [[1, 0.84], [0.84, 1]]. A step along (1, -0.87) then has a predicted length near 0: the travel limit does not see it. The true move is 38, 72 and 940 times the predicted one at 3.25, 3.5 and 3.75 passes.
Correction: measure steps with (1 - a) Sigma + a diag(rms^2), free. 160 seeds (100 to 259) on v2: as written 4 diverge (188, 197, 248, 257), median 7.79; a = 0.1: none, median 7.78, worst 10.12; @HALF@.
With seeds 50 to 89: 5 of 200 against 0 of 200 on the same seeds. Only seed 59 was traced; that the four others have the same cause is an inference from the fact that the same correction removes them.

**Units.** Features x 0.1 with lam x 0.01 is the same problem. v1 cost 25 % more on mushrooms and 22 % on shuttle, because of the first-pass ridge 1/(rows seen). With the ridge multiplied by the mean square of a feature (adopted in v4)
the costs at scales 0.1, 1 and 10 agree to 0.01 on px_shuttle2k and phishing (4 seeds, tested on v2). Shuffled rows (v1, mushrooms and shuttle, 8 seeds): medians unchanged within 1 %.

**Very long rows** (`long.py`, v2): log-normal (sigma 2) and Student (2 degrees of freedom) lengths, K = 2, 3, 6, both lam, 10 seeds: 120 of 120 runs reach 1e-9, worst cost 9.19.

## 6. Sizes that the fresh datasets will bring

@EDGE@

## 7. Docstring of v4 against the code

1. "four [back-projections] with the own-row step of the wide shape": three.
2. "nothing else about the past is remembered": the path length, the time of each visit, the ratio of each row, the sums behind theta and the mean probabilities are remembered.
3. "the path of a pass is at most 5": not in the first pass, where start/t is allowed when larger.
4. "mean curvature" in the payment rule: the code uses the mean per class direction, halved, that is K/2 times the mean per pair of classes with which it is compared (equal at K = 2, 5 times larger at K = 10).
5. "p goes from 1/2 to 1": see Section 3. "rows seen" in this formula is (updates x b).
6. List of the differences from Adam: beta1 = beta2 = 0.5, the projection on the zero-sum directions and the approximate solve of the wide shape are missing.
7. Wide shape: S is normalized to trace K - 1 and 0.02 I is added; V, x and the factor are in single precision.
8. The validity radius is a guarantee for K = 2 only (now said). On random softmax rows with K = 3 the error reaches 56 for a tolerance of 0.5 when the move is measured as the code does; with the largest move over the pairs, 0.50.

## 8. Not checked
The theory notes beyond the radius; `ct_adam4.py` (it did not exist when v4 was read); seconds on a quiet machine (all timings here come from shared machines); b other than 128 on large problems; lam = 1e-2/n on the validation problems and in the wide shape;
the author's claim that v4 without the change of travel equals v3 bit for bit; sparse data beyond rcv1 and realsim; news20.
