# Correcting the stale table by one mean curvature (prototype of the orchestrator, 24 Dec 2026)

## 0. Overview

**Question.** The mean gradient of the table is stale: row i entered it at the iterate of its last visit. The leading
methods correct the rows of the running batch only (visit weight u_t/n). Can the other rows be corrected too, to first
order, at the price of one matrix product per update, with the curvature that the second moment already holds?

**Answer.** Yes in one regime, no in general. With the correction and *no tuning at all* (exponent 1, lr = 1, no first
moment) the prototype reaches 1e-6 on six datasets of eight; without it, the same recursion fails on seven of
eight. It is better than the leaders where the rows are many times more numerous than the unknowns and the target is
precise (ijcnn1, codrna, and the 3,000-row version of codrna: 3.9 against 8.2 for the leaders and 7.3 for the best
published method). It is worse on seismic and mushrooms, and fails on w8a and on four of six small validation
problems. It is not a replacement for the leaders; it is a candidate term for problems with few updates per pass.

**Status.** Every figure is a development figure of an unregistered prototype: two or three seeds, interpolated on a
quarter-pass grid (so up to about one checkpoint better than the registered grid), no seed protocol, no audit.
Everything labelled *derived* below is a sketch, not a proof.

## 1. The recursion

State: the table R (residual of row i at its last visit v_i, zero before the first visit), its mean gradient
G = (1/n) sum_i R_i x_i^T, the mean visit point vbar = (1/n) sum_{i seen} v_i, and H, an exponential average of sampled
curvature matrices with the label drawn from the model. An update first writes the rows of its batch (next block of a
permutation) in the table, then, with f the share of rows already seen,

    g = G + H (f A - vbar) + lam A,        A <- A - lr (f H + lam)^(-p) m,      m = first moment of g.

- Derivation *(derived)*: the gradient of row i at A is r_i(v_i) x_i^T + H_i (A - v_i) up to second order. Averaging
  over the rows and replacing each H_i by its mean H gives g. The neglected term is (1/n) sum_i (H_i - H)(A - v_i).
- With p = 1, lr = 1 and no first moment the update is A <- (f H + lam)^(-1)(H vbar - G): the incremental Newton method
  of Rodomanov and Kropotov (ICML 2016) with one mean curvature in place of one curvature per row, or
  Finito / MISO in the metric H. **It is therefore not a new principle**; what differs is the cost (a sampled mean
  curvature, not a rank-one update of a matrix per row).
- Local rate per pass *(derived)*: with the exact mean curvature the neglected term is of the order of D_eff/n
  relative to the error (D_eff = trace of (H + lam)^(-1) H); with a sampled curvature of relative error delta the
  linear term does not cancel and the contraction per pass is about e^(-2) in distance for the values met here, which
  is what the runs show on phishing and seismic (a factor 3 to 6 in gap per half pass, no superlinear phase).

## 2. Results (passes + matrix passes to 1e-6; in brackets, passes alone)

Exponent 1, lr = 1, nothing tuned (sweep a1; seeds 0 and 1):

| dataset | with the correction | without |
|---|---|---|
| codrna | 2.57, 2.66 | 4.80, 4.68 |
| ijcnn1 | 3.31, 3.03 | not reached |
| phishing | 8.45, 7.34 | not reached |
| seismic | 6.67, 7.12 | diverges |
| protein | 11.1, 11.1 (5.3 passes + 5.8 matrix passes) | diverges |
| mushrooms | 15.9, 16.8 | diverges |
| connect4, w8a | not reached in the 8 to 20 passes watched | diverges |

(With the diagonal floor of the leaders, connect4 is reached by one seed of two, 15.5, and by lr = 0.5 in 8.3 by one
seed of two; w8a is still not reached. The floor is needed: rare features have no sampled row.)

Adam's form (exponent 1/2, first moment 0.9, lr = 0.4; sweeps a2 and a5), plain table against corrected table:

| dataset | plain | corrected | 1e-9, plain | 1e-9, corrected |
|---|---|---|---|---|
| ijcnn1 | 3.93, 3.48 | **2.70, 2.01** | 6.08, 5.48 | **3.93, 3.97** |
| codrna | 4.31, 3.48 | **2.89, 2.83** | 6.46, 6.46 | **4.06, 4.19** |
| protein | not reached | 12.39, 12.34 | not reached | 20.2, 20.0 |
| phishing | 8.57, 7.92 | 8.68, 8.19 | 13.5, 12.6 | 12.9, 13.1 |
| seismic | **4.29, 4.42** | 5.29, 5.34 | 7.33, 7.61 | 7.57, 7.15 |
| connect4, w8a | not reached | not reached | | |

Validation problems (small versions of development datasets; exponent 1, no tuning; three seeds, sweep a4):

| problem | corrected | uncorrected | best published | leaders |
|---|---|---|---|---|
| codrna, 3,000 rows | **3.95, 4.12, 3.88** (1e-9: 5.2, 5.9, 5.7) | 4.38, 4.40, 4.43 | 7.31 | 8.15 to 8.17 |
| shuttle, sensorless, connect4, protein, w8a (2,000 rows each) | not reached, or beyond 38 | not reached | | |

## 3. Reading

1. The gain appears at high precision and when H is accurate relative to the number of unknowns; the loss appears in the
   first two passes, where the visit points are far apart and the residuals saturate: the first-order term then moves
   the mean gradient by more than the residuals really move.
2. This explains why the correction tried on 23 December in the leading engine ("taylor") hurt the problems with three
   classes or more: that version used the largest-eigenvalue weights, an *upper bound* of the curvature, so that the
   term over-corrected at every step *(derived; consistent with the runs above, not tested separately)*.
3. For few updates per pass the version with one stored curvature per row (lineage `smalln`) is the safer form: its
   matrix is exact at the table points, at the price of the matrix passes it pays.

## 4. Failed, or not done

- A variant that draws fresh rows for each curvature estimate crashed (index beyond the drawn sample) and was not
  repaired.
- A longer memory of the curvature (0.8 per estimate) is much worse everywhere (phishing 22.9, seismic 18.0).
- "theta" (adding back the part of the batch's change that H did not predict, with the visit weight) fails at full
  weight on seven of eight datasets; with extrapolated probabilities it gives the best phishing figures of the
  prototype at 1e-6 (6.65, 6.62) and loses the precision 1e-9.
- No test with an adaptive weight on the correction (for instance the regression coefficient of the observed on the
  predicted change of the batch, which is free). That is the natural next step if the term is kept.

Files: private copy `meancurv`, engine `_mc_core.py`, sweeps a1 to a6.
