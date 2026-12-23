# Second round, design "adam_matrix": Adam with a matrix second moment (agent design_adam_matrix)

Started 23 Dec 2026, 19:32. Every figure of this note is a **development result** (protocol, Amendment 4, A4.2):
the datasets were used to design the method. Status of each statement is given where it is made. The note is
written as the work goes; a section marked "pending" is not done.

## 0. Overview

pending (filled at the end)

## 1. Hypothesis and first reading of the stored results (19:32 to 20:00)

Hypothesis given to this agent: change Adam's second-moment recurrence from a vector to a matrix statistic
(low rank plus diagonal, or Kronecker-factored for the `K x d` parameter), fed by the table estimator, and decide
from the evidence the exponent, the basis, the memory and the cooldown.

Read in the stored cells (`python3 work/curves.py <repo> <dataset> <methods>` in the private copy, a twenty-line
script that prints the checkpoints of the first two reporting seeds; copied to `adam/dev2/design_adam_matrix/`):

- `sketchysaga_ssn` and `sketchysaga_nys`, the targets on codrna (4.5), ijcnn1 (5.5), seismic (10), phishing (17),
  mnist (14), do **not** pay the initial pass that fills the table (fixed options `table_init: zero`, `order: rr`):
  they are at a gap of `4e-4` to `2e-3` after 1.5 passes and gain a factor 10 to 20 per pass afterwards. Every
  table method of the study (`core.saga_run`, `_wcs.run_wcs`) pays one full pass before its first update. On codrna
  and ijcnn1 that pass alone is 20 % of the target.
- Newton's method with conjugate gradients (`newton_cg`) does not reach `1e-6` in 100 passes on protein, w8a,
  sensorless: these cells are limited by the change of the curvature along the path, not by the noise.

Design consequences (heuristic at this point): (i) the table must be filled during the first pass, while useful
steps are made; (ii) the second moment must follow the curvature at the current iterate, not the covariance at
`W_0`; (iii) the permutation order refreshes the whole table every pass.

## 2. Log of variants (tuning seeds 0 and 1 unless stated; one run per seed; status: numerical)

Files: engine `adam/dev2/design_adam_matrix/_amat.py` (in the private copy: `adam/bench/methods/_amat.py`), method
file `table_adam_fisher.py`, quick runner `exp.py` (prints, per configuration and seed, "passes+matrix passes" at
the first checkpoint with gap at most `1e-6`, or "no(final gap)"). Every command below is run from the root of the
private copy as `bash adam/tools/calc.sh -t 10 python3 work/exp.py DATASET BUDGET 'JSON' ... [--base 'JSON']`.
The figures are those of the engine as it was at the time of each entry; entries are in order.

**V0, rule 1a (19:50).** `python3 work/check_adam.py mushrooms 5`: the engine with its DEFAULTS against
`adam/bench/methods/adam.py`, 317 updates, `lr = 1e-3` and `0.05`, seeds 0 and 1: largest entrywise difference of the
final iterates **0** (bitwise), same final gaps. Repeated after every change of the engine (190 updates): 0.

**V1, first matrix form (19:52).** Table filled during the first pass (minibatch gradient meanwhile, harmonic step
`1/(1 + t/8)`), permutation order, `V` = pair (A, C) of exponential averages of the Fisher statistic of the batch
(feature side `sum_i kappa_i x_i x_i^T / b`, class side `sum_i (diag p_i - p_i p_i^T)/sum_i kappa_i`), exponent 1,
`beta1 = 0.5`, `beta2 = 0.8`, constant step after the first pass. codrna, `lr = 0.5`, `rho = 1e-3`: 4.5+0.07 and
5.5+0.07 (target 4.5). The gap is a staircase: flat inside a pass, a factor about 10 lower in the next.

**V2, geometric cooldown after the first pass (19:56).** `lr q^(passes)`, `q = 0.5`: codrna 3.5+0.06 on both seeds;
ijcnn1 4.5+0.08 (target 5.5); phishing 10 to 11 +0.4 at `q = 0.7` (target 17), frozen at `3e-6` on one seed at
`q = 0.5`. mushrooms: diverges in the first pass (gap above 10): the Fisher statistic of 128 rows in dimension 112
is rank deficient and the Newton step on one batch leaves to infinity.

**V3, `V_0` = Fisher statistic at `W_0` on `min(n, 10 d)` rows (20:00).** mushrooms no longer diverges at once but
oscillates (gap between 1e-2 and 1) and then freezes with the cooldown near `1e-3`, for every `rho` in
{1e-3, 1e-2, 1e-1}, with or without a trust region. With `beta2 = 1` (V frozen at the covariance, the round-one
metric) and a short trust radius the run is stable and stalls at `2e-3` to `1e-2`: the polar regime of round one is
not reproduced by a normalised step alone.

**V4, K > 2 (20:05).** seismic and connect4 with the pair (A, C): gap above 1 after 1.5 passes on connect4, slow and
noisy afterwards. Class side replaced by the projector on the gauge subspace with row weights
`lambda_max(diag p_i - p_i p_i^T)` (an upper bound of the Fisher matrix, equal for K = 2), a scalar second moment of
the whitened estimator in the trust region: connect4 12.0+0.11 at best (`rho = 8`), target 10.
`beta2 = 1` (frozen): codrna 7.0 and not reached, ijcnn1 not reached within 10 passes: **the memory of V matters; a
frozen V loses** (status: numerical, two seeds, two datasets).

**V5, harmonic cooldown and Adam's ratio (20:09 to 20:13).** A harmonic cooldown `lr/(1 + s/T0)` does as well as the
geometric one on codrna and ijcnn1 (3.5 and 4.5) and does not freeze, but the right `T0` goes from 100 updates
(codrna) to more than 1400 (phishing): dropped. Replaced by Adam's ratio taken once in the whitened basis,
`min(1, <mhat, P mhat>/shat)`, `beta1 = 0.9`: codrna 4.5+0.07 without any cooldown.

**V6, the table estimator in a permutation pass (20:13).** Observation: with the usual SAGA weight the gap rises in
the second half of every pass. Reason (derived, three lines, Section 4): given the past, the batch of a permutation
pass is uniform over the rows not yet visited, so the correction `(cur - old)` must carry the weight `(n - pos)/n`,
not 1. With that weight: codrna **2.5+0.06** on both seeds, ijcnn1 **3.5+0.08**; phishing 12 to 14 +0.5;
connect4 11.0+0.10 with a strong saw-tooth the other way (gap 8 times higher at the end of a pass than in its
middle: the visited rows are not corrected at all).

**V7, first-order correction of the visited rows with the second moment itself (20:16).**
`g_t += (pos/n) Ct (W_t - Wbar) Ahat`. codrna **2.0 and 2.5 (+0.06)**, ijcnn1 **2.5+0.07**, connect4 **9.0+0.10**
(seed 0, `rho = 8`, `lr = 1`; the saw-tooth is gone); phishing 17 to 20 +0.65 with the memory rule `20 d` rows,
10 to 11 +0.47 with `10 d` rows.

**V8, memory of V spanning one pass (20:18).** The statistic is recomputed at most every `n/(10 d)` updates, so that
the `10 d` rows of the memory span one pass. phishing **6.5 to 7.5 (+0.6)**; mushrooms 9.0+1.5 on seed 1 and
unstable on seed 0 (bursts after the gap has reached `4e-6`).

**V9, rows of the statistic drawn from the table in proportion to their weight (20:19).** mushrooms, `lr = 0.5`,
`rho = 0.124`, seeds 0 to 3: 10.0+1.64, 11.0+1.78, 11.0+1.78, 12.0+1.93 (target 18.5); with the rows of the current
batch instead: two of the four seeds do not reach. phishing 6.5 to 9.0 (+0.6 to 0.7).

**First registered sweep (20:20)**: `table_adam_fisher` as of V9, tuned `(rho, lr)`, six datasets. Results: Section 5.
