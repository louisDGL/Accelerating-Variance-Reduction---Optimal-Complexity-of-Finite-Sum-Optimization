# Second round, design "adam_matrix": Adam with a matrix second moment (agent design_adam_matrix)

Started 23 Dec 2026, 19:32. Every figure of this note is a **development result** (protocol, Amendment 4, A4.2):
the datasets were used to design the method. Status of each statement is given where it is made. The note is
written as the work went (19:32 to 22:00); Sections 1 and 2 are the log, Sections 3 to 10 the deliverable.

## 0. Overview of the continuation (second agent of the lineage, 23 Dec 2026, from 22:55) — WRITTEN AS THE WORK GOES

This section and Section 11 are the work of the second agent of the lineage; Sections 0b to 10 are the first agent's
note, unchanged except for the title of its overview. Every figure is a development result (A4.2).

(Being written; see Section 11 for the log with commands. The final overview replaces this paragraph.)

## 0b. Overview of the first agent (19:32 to 22:00)

**Result (development result, numerical, registered procedure, ten reporting seeds).** The method
`table_adam_fisher` (one method file, one engine file `_amat.py`, two tuned numbers `rho` and `lr`) is printed by
`python3 adam/tools/dev_score.py --methods table_adam_fisher` as **better than the best published method on 8 of
the 14 datasets** (goal of the round: 8), passes + matrix passes to `1e-6`, median of ten seeds, all 10/10:

| dataset | best published (median passes) | `table_adam_fisher` (passes + matrix passes) | of which matrix passes (median) |
|---|---|---|---|
| mushrooms | 18.5 (`saga_muon`) | 11.8 | 1.30 |
| phishing | 17.01 (`sketchysaga_ssn`) | 7.08 | 0.57 |
| codrna | 4.501 (`sketchysaga_nys`) | 2.562 | 0.06 |
| ijcnn1 | 5.502 (`sketchysaga_ssn`) | 2.575 | 0.07 |
| protein | 47 (`cov_saga`, 7/10) | 8.72 | 1.22 |
| seismic | 10 (`sketchysaga_ssn`) | 4.692 | 0.19 |
| connect4 | 10 (`cov_saga`) | 5.911 | 0.41 |
| mnist | 14 (`sketchysaga_ssn`) | 9.325 | 1.33 |
| shuttle | 75 (`nus_saga`) | not reached (0/10) | |
| w8a | 98.5 (`table_adam`, 6/10) | not reached (0/10) | |
| sensorless | none reaches | not reached (0/10) | |
| rcv1, realsim, news20 | 9.003, 8, incomplete | cannot run (sparse data) | |

**The method in five lines** (Section 3). Batches in permutation order. `g_t`: minibatch gradient during the first
pass, while the table of residuals is filled (no pass is spent before the first update), then the table estimator
with the correction weighted by `1 - pos/n` (the fraction of the pass that is left; derived in Section 4.1).
`m_t`: Adam's, `beta1 = 0.9`. `V_t`: one `d x d` matrix per class, an exponential average of the class block of the
Fisher matrix, `(1/b) sum_i 2 p_ik (1 - p_ik) x_i x_i^T`, computed on a subset of the updates from rows drawn from
the table (an upper bound of the Hessian, proved in Section 4.2; exact for K = 2), plus a scalar second moment of
the estimator in the basis where `V = I`. Step: `(A^k + delta_k I)^-1` on row k (**exponent 1**), times Adam's ratio
`min(1, <mhat, P mhat>/shat)` and a trust factor, with a harmonic step restarted at each pass.

**What survives of Adam** (Section 3.3): the first moment, and the form "exponential average of a second moment,
then divide". Not the statistic (Fisher blocks, not squared gradients), not the shape, not the exponent, not the
estimator after the first pass. It is as much a stochastic Newton method on a table estimator as an Adam.

**What must be read with the count** (Sections 5.1, 6, 8): the datasets are development data and the count was the
objective; the method fails on shuttle, w8a and sensorless, where it is worse than its first variant and, on w8a,
than `table_adam` (group "published" of the harness, 98.5 with 6/10 seeds); it is slower in seconds than the method
it beats on 5 of the 8 datasets (and on mnist, where it takes 52 s against 115 s for the method it beats,
`table_adam` needs 3.9 s for its 22 passes); its default rule is not usable on protein and connect4;
one of its components (rows of V drawn from the table) costs a pass on seismic and is kept for mushrooms only; on
seismic the fifth rung of the ladder from Adam (one matrix, no ratio, no restart) already does as well as the
final method on the tuning seeds; with
Adam's exponent 1/2 on the same matrix, phishing and ijcnn1 lose at most 2.65 passes and seismic none (mushrooms
loses 4.4 to 7.7): on three of the four datasets of the ladder the exponent 1 is not where the gain comes from.

**Checks** (Section 10): the engine with its default switches is plain Adam bit for bit (difference 0 against
`adam.py`); the method's code path agrees to 7e-15 (K = 3) and 2e-13 (K = 2) with an independent implementation
written from Section 3.1.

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

**First registered sweep (20:20 to 20:35)**: `table_adam_fisher` as of V9, tuned `(rho, lr)`, ten datasets (the
mnist job was cancelled by me after 49 minutes without a result, to free its slot for the final file). Count printed
by `dev_score.py`: 6 of 14 (mushrooms 11.64, phishing 7.08, codrna 2.059, ijcnn1 2.575, protein 11.02, connect4
6.159); seismic 16.14 against 10; shuttle, w8a, sensorless not reached. Full table: Section 5.2.

**V10, one matrix per class (20:35).** Reading of the seismic record: the selected `lr` is 2.8 and the gain per
pass a factor 4. The largest-eigenvalue weight gives all classes the same matrix. Replaced, for K > 2, by K matrices
with the weights `2 p_ik (1 - p_ik)` (class-diagonal blocks of the Fisher matrix, doubled: an upper bound, proved in
Section 4.2), each with its own damping `lam + rho trace(A^k)/d`, each fed after the first pass by `b` rows drawn
from the table in proportion to its own weights. seismic, seed 0, `rho = 0.0155`: 10.0+0.30 at `lr` 0.7, 1.0 and
1.4 (V9: 15 to 16). shuttle and sensorless, seed 0: unstable for `rho <= 1` (gap between 1e-2 and 4e-2 on shuttle
after 27 passes, 0.1 to 0.3 on sensorless), no better than V9 at `rho = 8`.

**V11, the first-order correction of V7 dropped, the step restarted at each pass (20:40 to 20:48).** seismic, seed
0, class blocks, `rho = 0.0155`, `lr = 1`: with the correction 10.0+0.30; **without it 6.5+0.23**, the gap being 5 to
50 times lower in the middle of a pass than at its end; with `lr_t = lr/(1 + s/(c n/b))`, `s` = updates made in the
current pass, and no correction: `c = 0.05`: 6.5+0.23, **`c = 0.2`: 5.5+0.21**, `c = 0.5`: 5.5+0.21, and the gap
decreases at every half pass; with the correction the restart changes nothing (10 to 11). connect4, seeds 0 and 1,
`rho = 1`, `lr = 0.35`: V9 6.5+0.17 and 5.5+0.15; blocks, restart 0.2, no correction 5.5+0.41 on both seeds;
without restart and without correction 14.0+0.88 on both. Binary datasets, V9 configuration against "restart 0.2,
no correction" (seeds 0, 1): mushrooms 10.0+1.64 and 11.0+1.78 against 9.0+1.50 twice; phishing 7.5+0.63 and
8.0+0.66 against 7.5+0.63 and 9.0+0.73; codrna 2.0+0.06 twice against 2.5+0.06 twice; ijcnn1 2.0+0.07 and 2.5+0.07
against 2.5+0.07 twice. Decision: the correction is dropped everywhere (one estimator for all K; it costs half a
pass on codrna), `c = 0.2`. Status: numerical, two seeds; the values 0.05, 0.1, 0.2, 0.5 of `c` were compared on
these datasets.

**V12, a cap on the rows spent on V (21:00 to 21:10).** With K matrices the memory rule "10 d rows per matrix,
spanning one pass" costs `10 K d / n` matrix passes per pass: 10.48 matrix passes for 17 passes on protein (seed 0)
and 1.3 per pass on mnist. Rule changed to `R = min(10 d, 0.1 n / (number of matrices))` rows per matrix.
protein, seed 0: 9.0+1.35 (`rho = 0.002`, `lr = 0.7`); mushrooms, seeds 0 and 1: 9.0+1.15 twice;
**mnist, seed 0: 8.0+1.33 at `rho = 0.124`, `lr = 0.7`** and 10.0+1.52 at `rho = 1` (target 14), 133 s and 163 s
of loop on the shared machine (the ten 784 x 784 inverses per update of V and the ten 784 x 784 products per
step). Only the value 0.1 was tried.

**Tried on the three datasets that are not reached (20:50 to 21:02), without success.** w8a (K = 2, 300 binary
features, many of them rare), `rho = 0.124`, `lr = 0.7`, seed 0, 12 to 14 passes: memory of V of `10 d`, `40 d`,
`160 d` rows: gap 2.1e-2, 1.2e-2, 1.5e-2 (the noise of V is not the cause); restart with `c = 0.02`: 3.8e-3;
`rho = 1` with `c = 0.02`: 8.5e-4; trust radius `tau = 0.1`: no gain (1.2e-3 to 1.4e-2). shuttle (K = 7, d = 9),
seed 0, 30 passes, class blocks with restart: 1.2e-1 (`rho` 0.124), 3.6e-3 (1), 2.0e-2 and 3.5e-3 (8); one matrix:
1.6e-3 and 2.8e-3. The note `v2_diag_winners.md` (read at 21:20; its finding 2) gives a reason that fits: in the
metric of the exact Hessian the largest per-sample curvature is 332 (shuttle), 376 (w8a), 458 (sensorless) times the
mean at b = 128, against 2.9 to 92 on the datasets this method reaches; uniform batches in a Newton metric are then
unstable unless the damping is large, which is what the tuning selects here (`rho` 3.6 to 10). Its remedy, batches
drawn in proportion to the per-sample curvature in the metric, was **not implemented** (it changes the sampling law
and the permutation estimator of Section 4.1; not enough time to re-run the suite).

**Final registered sweep (21:11 to 21:21)**: `table_adam_fisher` as of V12, eleven datasets. Results: Section 5.1.

## 3. The method as proposed: `table_adam_fisher` (engine `_amat.py`)

One method file (`table_adam_fisher.py`, role "candidate") and one engine file (`_amat.py`), copies in
`adam/dev2/design_adam_matrix/`. No branch on the dataset name; the only branch on the problem is "K = 2: one
matrix, K > 2: K matrices" (for K = 2 the K matrices are equal). Data are read through `prob.residuals`,
`prob.backproject`, `prob.probabilities` (no feature access) and `prob.weighted_gram` only.

### 3.1 The three recurrences

`W` is `K x d`, `W_0 = 0`; batches of `b = 128` rows in a fresh permutation of the rows at each pass (`order: rr`);
`pos` = number of rows already visited in the current pass; `R` = table of the `n x K` residuals, `Gbar = R^T X / n`.

1. **`g_t`.** First pass (the table is being filled): `g_t` = minibatch gradient of F (Adam's). Afterwards
   `g_t = Gbar + lam W_t + (1 - pos/n) (cur - old)^T X_B / |B|`, then the table is updated
   (`Gbar += (cur - old)^T X_B / n`, `R[B] = cur`). No pass is spent before the first update.
2. **`m_t = beta1 m_{t-1} + (1 - beta1) g_t`**, `beta1 = 0.9`, bias-corrected (`mhat_t`). Unchanged from Adam.
3. **`V_t`** = K matrices `A_t^k` of size `d x d` (one matrix for K = 2) and a scalar `s_t`.
   - `A_t^k = beta2 A_{t-1}^k + (1 - beta2) S_t^k` on the updates where `S_t` is computed, `A_t^k = A_{t-1}^k`
     otherwise. `S_t^k = (1/b) sum_i 2 p_ik (1 - p_ik) x_i x_i^T`. In the first pass the sum is over the current
     batch; afterwards over `b` rows drawn with replacement from the table in proportion to `p_ik (1 - p_ik)`
     (probabilities at the table's points, read from `R` without access to the features), times the mean weight,
     which is unbiased for `(1/n) sum_i 2 p_ik (1 - p_ik) x_i x_i^T`. For K = 2: one matrix, weight
     `1 - |p_i|^2 = 2 p (1 - p)`, which is the Hessian of the data term on the gauge subspace.
   - `A_0^k` = the same statistic at `W_0` (`p = 1/K`) on `min(n, 10 d)` rows drawn without replacement; no bias
     correction of `A`.
   - Memory: `R_V = min(10 d, 0.1 n / (number of matrices))` rows per matrix; `beta2 = max(0.5, 1 - b/R_V)`;
     `S_t` is computed at update 1; after a computation at update t the next one is at update
     `min(ceil(1.2 t), t - 1 + c) + 1`, `c = min(round(n/(2b)), round(n/R_V))` (geometric spacing, then every c
     updates), so that the memory spans about one pass.
   - `s_t = 0.9 s_{t-1} + 0.1 <g_t, P_t g_t>`, bias-corrected (`shat_t`): the second moment of the estimator in the
     basis where `V = I`, one number.
4. **Step.** `P_t` acts row by row: row k of `M P_t` is `M_k (A_t^k + delta_k I)^-1`,
   `delta_k = lam + rho trace(A_t^k)/d`. **Exponent 1, not 1/2.**
   `W_{t+1} = W_t - lr_t * min(1, <mhat_t, P_t mhat_t>/shat_t) / sqrt(1 + shat_t/tau^2) * (mhat_t P_t)`, projected
   on the gauge subspace (`1^T S = 0`); `tau = 1`.
   `lr_t = 1/(1 + t/8)` in the first pass (t = updates made), and afterwards `lr / (1 + 5 s b/n)`, `s` = updates
   made in the current pass (from `lr` to `lr/6` over a pass, restarted at each pass). The last block of a pass
   (fewer than b rows) has its step multiplied by rows/b.

Tuned (two): `rho`, box centred on 0.35 with ratio 8 (coarse values 0.0155, 0.124, 0.99, 7.92), and `lr`, centred
on 0.7 with ratio 2 (0.35, 0.7, 1.4); registered procedure otherwise (refinement, one extension, seeds 0 and 1, then
seeds 10 to 19). Default rule: `rho = 0.125`, `lr = 0.5` (one pair for every dataset).

### 3.2 What is charged, memory, determinism

- Passes: `prob.residuals` on each batch (b per update). No full pass is ever charged (no initial fill; the table
  mean is recomputed from the table every 10 passes by `prob.full_backproject`, not charged, as in `core.saga_run`).
- Matrix passes: `prob.weighted_gram` only: `min(n, 10 d)/n` for `A_0`, then `b/n` per matrix and per computed
  `S_t` (K calls for K > 2). Medians over the ten seeds at the `1e-6` checkpoint (final cells): codrna 0.062,
  ijcnn1 0.074, seismic 0.19, connect4 0.41, phishing 0.57, protein 1.22, mushrooms 1.30, mnist 1.33 matrix passes
  (the column "matrix" of `dev_score.py` is not this median: it prints 1.745 for mushrooms, the largest of the
  ten seeds).
- Seconds not charged in passes: one Cholesky inverse of size d per matrix and per computed `S_t`, one product
  `K x d` by `d x d` (K of them for K > 2) per update.
- Memory (floats, `rec.note_memory`, as stored in the cells): mushrooms 63 132, phishing 47 725, codrna 178 885,
  ijcnn1 151 650, protein 1 199 280, seismic 259 737, connect4 347 463, shuttle 306 290, w8a 422 255, sensorless
  704 081, mnist 14 776 488 (118 MB; the table `n K`, the K matrices and their K inverses, `2 K d^2`, when K > 2).
- Deterministic given the seed: batches from `core.batches(prob, seed, b, "rr")`; rows of `A_0` from
  `SeedSequence(seed).spawn(2)[1]`; table draws from `SeedSequence(seed).spawn(3)[2]`.

### 3.3 Which of Adam's recurrences survive (rule 1b), plainly

- `m_t`: survives unchanged (`beta1 = 0.9`, bias correction).
- `g_t`: Adam's minibatch gradient in the first pass only; afterwards a table (SAGA-type) estimator.
- `V_t`: it is still an exponential average (`beta2` between 0.5 and 0.957 on the eleven datasets, **not frozen**),
  but (i) of a different statistic: the Fisher matrix of the model on sampled rows, not the square of `g_t`; for this loss it is
  the (block-diagonal part of the) Hessian, so the method is a **stochastic Newton-type method with a table
  estimator** as much as an Adam; (ii) of matrix shape; (iii) updated on a subset of the updates only.
- Exponent: **1, not 1/2**. Adam's square root survives only in the scalar factor `1/sqrt(1 + shat/tau^2)`, and
  Adam's ratio `mhat^2/vhat` in the scalar factor `min(1, <mhat, P mhat>/shat)`.
- Step schedule: not Adam's constant step: harmonic in the first pass, harmonic restarted at each pass afterwards.

### 3.4 Constants, and where each comes from

All of them are the same on every dataset. **All were chosen or adjusted while looking at the stage A datasets**
(development data); none was swept by the registered procedure.

| constant | value | origin |
|---|---|---|
| `beta1` | 0.9 | Adam's default; 0.5 tried first (V1), 0.9 kept with the ratio (V5) |
| rows in the memory of a matrix | `min(10 d, 0.1 n / #matrices)` | 20 d then 10 d on phishing (V7); the cap 0.1 n with protein and mnist in view (V12, one value tried) |
| floor of `beta2` | 0.5 | not swept (reached when `10 d < 2 b`: codrna, ijcnn1, shuttle) |
| spacing of the updates of V | ratio 1.2, at most half a pass, at most `n/R_V` updates | ratio and half pass not swept; `n/R_V` after phishing and mushrooms (V8) |
| rows of `A_0` | `min(n, 10 d)` | V3 (mushrooms diverged without it); not swept |
| first pass | `lr_t = 1/(1 + t/8)` | chosen at V1, not swept |
| restart | `lr/(1 + 5 s b/n)` | `c` in {0.05, 0.1, 0.2, 0.5} compared on seismic and the four binary datasets (V11) |
| `tau` | 1 | not swept; 0.1 tried on w8a without gain |
| memory of `s_t` | 0.9 | not swept |
| boxes | `rho`: 0.35, ratio 8; `lr`: 0.7, ratio 2 | set after the first runs on codrna, ijcnn1, phishing, connect4 |
| default rule | `rho = 0.125`, `lr = 0.5` | set at V9 from mushrooms and phishing; not revisited |

## 4. Derivations

### 4.1 The weight of the table correction in a permutation pass (derived)

Let `c_i` be the gradient of sample i at `W_t` and `o_i` its table entry. In a permutation pass, given the past,
the batch B is uniform over the set U of the `n - pos` rows not yet visited. SAGA's estimator
`(1/n) sum_i o_i + (1/b) sum_{i in B} (c_i - o_i)` has conditional mean
`(1/n) sum_i o_i + (1/(n - pos)) sum_{i in U} (c_i - o_i)`: the correction of the rows of U is counted
`n/(n - pos)` times, and the visited rows are not corrected. With the weight `(n - pos)/n` on the correction, the
conditional mean is `(1/n) [sum_{i visited} o_i + sum_{i in U} c_i]`: the full gradient, up to the staleness of
the rows visited *in this pass*, `(1/n) sum_{i visited} (o_i - c_i)`, whose norm is at most
`(pos/n) L max_s |W_t - W_s|` over the iterates `W_s` of the current pass (L: smoothness of the samples).
Status: derived (the computation above); that the over-count is the cause of the rise of the gap in the second half
of a pass with the weight 1 is numerical (V6: codrna 4.5 to 2.5, ijcnn1 4.5 to 3.5; ablation in Section 6).
Prior art: not searched (see Section 9); I do not claim the weight is new.

The first-order correction of the visited rows by the second moment itself (V7, `taylor`) is in the engine and is
**not** in the method: with K > 2 it removes the gain inside a pass (seismic 10.0 against 5.5, V11). Why it hurts
there and helps on codrna is open.

### 4.2 The class blocks bound the Fisher matrix (proved)

For p in the simplex let `M = diag(p) - p p^T` and `D = diag(p_k (1 - p_k))`. The matrix `2D - M` is symmetric, its
diagonal entries are `p_k (1 - p_k) >= 0` and its off-diagonal entries are `p_k p_l >= 0`; the sum of the
off-diagonal entries of row k is `p_k (1 - p_k)`, its diagonal entry. A symmetric diagonally dominant matrix with a
nonnegative diagonal is positive semidefinite, so `M <= 2D`, and the Fisher matrix
`(1/n) sum_i M_i (x) x_i x_i^T` is at most the block-diagonal matrix of the `A^k`. For K = 2 and `v = (u, -u)`:
`v^T M v = 4 p (1 - p) u^2 = v^T (2D) v`: equality on the gauge subspace. For K > 2 the bound is not tight (at
`p = 1/K` the ratio on the gauge subspace is `K / (2 (K - 1))`). The note `v2_diag_winners.md` (finding 5) measures
at the optimum an effective condition number of 1.0 to 2.0 with class blocks for K <= 3, 130 on shuttle and 238 on
sensorless (its computation, not mine).

### 4.3 Why a step restarted at each pass (heuristic)

After the first pass, the noise of `g_t` comes from the terms `c_i - o_i` of rows not yet visited, whose table
entries date from the previous pass: its size is set by the error of the previous pass, not by the current error.
With a constant step the iterate sits at a floor proportional to that noise for the whole pass (the staircase of V1:
flat inside a pass, one drop per pass); a step that decreases inside the pass averages the noise, and the next pass
starts with a better table and again a large step. Status: heuristic; numerical support on seismic (5.5 against 6.5,
seed 0) and connect4 (5.5 and 5.5 against 14 and 14 without the first-order correction), ablation in Section 6.

## 5. Results of the registered procedure (development results, A4.2)

Procedure: `python3 adam/bench/drive.py submit --stage A --methods table_adam_fisher --skip news20 --only <datasets>`
from the private copy (jobs 1980 to 1985, 1991 to 1994, 2020; 8 cores, 16 for mnist), i.e. `run.py tune`: coarse
grid 4 x 3, refinement, one extension, tuning seeds 0 and 1, then the ten reporting seeds 10 to 19; then
`python3 adam/tools/dev_score.py --methods table_adam_fisher`. Scaled track, `lam = 1/n` ("main"), `b = 128`, gap
`1e-6`; "better" = median of passes + matrix passes strictly below the median passes of the best published method
(whose own matrix passes are **not** added: the comparison is against me), reach = at least 6 of 10 seeds.

### 5.1 Final file (V12), sweep of 21:11 to 21:21: the table printed by `dev_score.py`, verbatim

```
targets read from the stored results of the repository, lam main; development results (A4.2)
== table_adam_fisher (tuned track, passes + matrix passes to 1e-6, median of ten seeds)
  mushrooms   target 18.5 (saga_muon)             method 11.8 [9.036, 16.75] 10/10    (passes 11, matrix 1.745, loop s 0.1291)  better: YES | with study baselines 16 (saga_muon_rr): yes | 1e-9: 37.11 10/10 against 42 (lbfgs): yes | default track: 11.8 | {'rho': 0.16047570756081744, 'lr': 0.44097236746320556}
  phishing    target 17.01 (sketchysaga_ssn)      method 7.08 [6.023, 8.138] 10/10    (passes 6.509, matrix 0.6289, loop s 0.06985)  better: YES | with study baselines 17 (cov32_srg): yes | 1e-9: 12.91 10/10 against 29.01 (sketchysaga_ssn): yes | default track: 9.726 | {'rho': 0.0025074329306377726, 'lr': 0.7}
  codrna      target 4.501 (sketchysaga_nys)      method 2.562 [2.562, 2.562] 10/10   (passes 2.501, matrix 0.06154, loop s 0.103)  better: YES | with study baselines 4.501 (sketchysaga_nys): yes | 1e-9: 3.567 10/10 against 7.502 (sketchysaga_ssn): yes | default track: 5.575 | {'rho': 0.00018636606759416023, 'lr': 0.27779518409443493} EDGE of the box
  shuttle     target 75 (nus_saga)                method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines 28.5 (cov32_nus_m2): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'rho': 10.270445283892316, 'lr': 0.27779518409443493}
  ijcnn1      target 5.502 (sketchysaga_ssn)      method 2.575 [2.575, 3.581] 10/10   (passes 2.502, matrix 0.07866, loop s 0.08916)  better: YES | with study baselines 5.502 (sketchysaga_ssn): yes | 1e-9: 4.586 10/10 against 10 (sketchysaga_ssn): yes | default track: 3.078 | {'rho': 0.001933495104806966, 'lr': 0.35}
  protein     target 47 (cov_saga)                method 8.72 [8.151, 10.35] 10/10    (passes 7.504, matrix 1.346, loop s 1.492)  better: YES | with study baselines 47 (cov_saga): yes | 1e-9: 12.56 10/10 against - (None): yes | default track: 77.45 | {'rho': 0.00018636606759416023, 'lr': 0.35}
  w8a         target 98.5 (table_adam)            method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines 98.5 (table_adam): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'rho': 3.6311507530228266, 'lr': 0.22048618373160278}
  seismic     target 10 (sketchysaga_ssn)         method 4.692 [4.692, 5.711] 10/10   (passes 4.5, matrix 0.211, loop s 0.4835)  better: YES | with study baselines 10 (sketchysaga_ssn): yes | 1e-9: 7.75 10/10 against 16 (sketchysaga_ssn): yes | default track: 9.279 | {'rho': 0.033735861805798704, 'lr': 1.7638894698528222}
  connect4    target 10 (cov_saga)                method 5.911 [4.854, 10.66] 10/10   (passes 5.5, matrix 0.661, loop s 0.6627)  better: YES | with study baselines 9 (cov32_srg): yes | 1e-9: 13.83 10/10 against 15.5 (cov_saga): yes | default track: not reached | {'rho': 0.7633554128656803, 'lr': 0.44097236746320556}
  sensorless  target none reaches                 method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines - (None): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'rho': 7.919595949289333, 'lr': 0.175}
  rcv1        target 9.003 (sketchysaga_nys)      method: not run
  realsim     target 8 (sketchysaga_nys)          method: not run
  news20      target INCOMPLETE (17 published cells lack) method: not run
  mnist       target 14 (sketchysaga_ssn)         method 9.325 [8.762, 9.325] 10/10   (passes 8, matrix 1.325, loop s 52.12)  better: YES | with study baselines 14 (sketchysaga_ssn): yes | 1e-9: 14.81 10/10 against 22.5 (sketchysaga_ssn): yes | default track: 10.41 | {'rho': 0.26988689444638964, 'lr': 0.7}
  BETTER THAN THE BEST PUBLISHED METHOD ON 8 OF 14 DATASETS (11 run; goal at lam main: at least 8 of 14). Against published and study baselines together: 8. At 1e-9: 8. Default track against the tuned published best: 5.
```

**Count: 8 of 14** (mushrooms, phishing, codrna, ijcnn1, protein, seismic, connect4, mnist), all with 10/10 seeds.
Not reached (0/10): shuttle, w8a, sensorless. Not run: rcv1, realsim, news20 (sparse: the method needs
`prob.weighted_gram` and dense `d x d` matrices, it cannot run there; they count as "not better").
Status: numerical, ten reporting seeds, registered tuning; **development results**: the method was designed on
these datasets, the constants of Section 3.4 were adjusted on them, and two sweeps of this procedure were read
before the last one (V9: six datasets, then four). No claim follows without fresh datasets (A4.2).

Readings that go against the method, from the same table and the stored cells:
- **Other targets.** The note `v2_diag_winners.md` (finding 1) reports that exact Newton with a line search, run by
  the registered procedure, takes 33 (protein) and 25 (w8a) passes + matrix passes: by the count of Amendment 5
  (A5.3) the figure to beat on protein is then 33, not 47 (8.72 is below both), and w8a stays lost. Round one's
  `wcs_polar_strat` (not a published method) has 8.5 on mushrooms (stored table, matrix passes not added): this
  method is **behind round one on mushrooms** (11.8) and ahead of it on mnist (9.325 against 10.0).
- **Spread.** mushrooms `[9.036, 16.75]` and connect4 `[4.854, 10.66]` (the brackets printed by `dev_score.py`): on
  connect4 one seed of ten (seed 12: 10.0+0.66) is above the target 10.
- **Default track** (`rho = 0.125`, `lr = 0.5`, no tuning): below the tuned published best on 5 datasets (mushrooms
  11.8, phishing 9.726, ijcnn1 3.078, seismic 9.279, mnist 10.41); codrna 5.575 (target 4.501), protein 77.45,
  connect4 not reached. The method needs its tuning of `rho`: the selected values go from 1.9e-4 (codrna, protein)
  to 0.76 (connect4), and on codrna the selected `rho` is at the edge of the tried values after the one extension.
- **Seconds** (rule 8; median loop seconds at the `1e-6` checkpoint over the ten seeds, `python3 work/stored.py`;
  the target's cells were run on other days and other nodes, so this is an indication, not a timing protocol):
  mushrooms 0.128 s against 0.077 s (`saga_muon`); phishing 0.070 against 0.076 (`sketchysaga_ssn`); codrna 0.103
  against 0.065 (`sketchysaga_nys`); ijcnn1 0.089 against 0.070 (`sketchysaga_ssn`); protein 1.48 against 2.0
  (`cov_saga`, 7/10); seismic 0.465 against 0.371 (`sketchysaga_ssn`); connect4 0.654 against 0.632 (`cov_saga`);
  mnist 49 (52.12 as printed by `dev_score.py`) against 115 (`sketchysaga_ssn`; `cov_saga` reaches in 10.5 s and
  19.5 passes, `table_adam` in 3.9 s and 22 passes). **In seconds the method is slower than the method it beats in
  passes on 5 of the 8 datasets** (mushrooms, codrna, ijcnn1, seismic, connect4), and on mnist it is 12 to 13 times
  slower than `table_adam`.
- **The three failures are worse than with V9**: final gaps of the ten seeds, V12 against V9: w8a 3.6e-5 to
  1.3e-4 against 4.2e-6 to 1.1e-5; shuttle 1.9e-3 to 1.1e-2 against 2.9e-4 to 1.8e-3; sensorless 6.3e-3 to 1.7e-2
  against 1.9e-3 to 3.1e-3.

### 5.2 First variant (V9: one matrix with largest-eigenvalue weights, first-order correction, constant step), sweeps of 20:20 and 20:23, for the record

Same procedure, the method file as it was then (kept as `adam/dev2/design_adam_matrix/v9/table_adam_fisher_v9.py`
with its ten cells; with the final engine it runs through the same code path, the new switches being off, but the
cells were produced by the engine of 20:20, which is not kept).

```
targets read from the stored results of the repository, lam main; development results (A4.2)
== table_adam_fisher (tuned track, passes + matrix passes to 1e-6, median of ten seeds)
  mushrooms   target 18.5 (saga_muon)             method 11.64 [11.64, 11.64] 10/10   (passes 10, matrix 1.642, loop s 0.2054)  better: YES | with study baselines 16 (saga_muon_rr): yes | 1e-9: 20.78 10/10 against 42 (lbfgs): yes | default track: 12.21 | {'rho': 1.2838056604865395, 'lr': 0.44097236746320556}
  phishing    target 17.01 (sketchysaga_ssn)      method 7.08 [6.023, 7.08] 10/10     (passes 6.509, matrix 0.571, loop s 0.0714)  better: YES | with study baselines 17 (cov32_srg): yes | 1e-9: 9.726 10/10 against 29.01 (sketchysaga_ssn): yes | default track: 8.138 | {'rho': 0.02005946344510218, 'lr': 2.2223614727554795}
  codrna      target 4.501 (sketchysaga_nys)      method 2.059 [2.059, 2.059] 10/10   (passes 2, matrix 0.05939, loop s 0.07952)  better: YES | with study baselines 4.501 (sketchysaga_nys): yes | 1e-9: 3.064 10/10 against 7.502 (sketchysaga_ssn): yes | default track: 4.571 | {'rho': 0.0025074329306377726, 'lr': 0.27779518409443493} EDGE of the box
  shuttle     target 75 (nus_saga)                method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines 28.5 (cov32_nus_m2): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'rho': 6.1068433029254425, 'lr': 1.7638894698528222}
  ijcnn1      target 5.502 (sketchysaga_ssn)      method 2.575 [2.071, 3.076] 10/10   (passes 2.502, matrix 0.0761, loop s 0.09076)  better: YES | with study baselines 5.502 (sketchysaga_ssn): yes | 1e-9: 4.081 10/10 against 10 (sketchysaga_ssn): yes | default track: 2.575 | {'rho': 0.02005946344510218, 'lr': 0.7}
  protein     target 47 (cov_saga)                method 11.02 [9.23, 12.22] 10/10    (passes 9, matrix 2.222, loop s 3.584)  better: YES | with study baselines 47 (cov_saga): yes | 1e-9: 14.62 10/10 against - (None): yes | default track: 45.83 | {'rho': 0.001933495104806966, 'lr': 0.7}
  w8a         target 98.5 (table_adam)            method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines 98.5 (table_adam): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'rho': 10.270445283892316, 'lr': 0.5555903681888699}
  seismic     target 10 (sketchysaga_ssn)         method 16.14 [14.13, 17.15] 10/10   (passes 16, matrix 0.1476, loop s 1.909)  better: no  | with study baselines 10 (sketchysaga_ssn): no | 1e-9: 26.2 10/10 against 16 (sketchysaga_ssn): no | default track: 24.19 | {'rho': 0.007092091314497708, 'lr': 2.8}
  connect4    target 10 (cov_saga)                method 6.159 [5.14, 9.214] 10/10    (passes 6, matrix 0.2138, loop s 1.235)  better: YES | with study baselines 9 (cov32_srg): yes | 1e-9: 11.25 10/10 against 15.5 (cov_saga): yes | default track: not reached | {'rho': 0.7633554128656803, 'lr': 0.27779518409443493}
  sensorless  target none reaches                 method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines - (None): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'rho': 7.919595949289333, 'lr': 1.4}
  rcv1        target 9.003 (sketchysaga_nys)      method: not run
  realsim     target 8 (sketchysaga_nys)          method: not run
  news20      target INCOMPLETE (17 published cells lack) method: not run
  mnist       target 14 (sketchysaga_ssn)         method: not run
  BETTER THAN THE BEST PUBLISHED METHOD ON 6 OF 14 DATASETS (10 run; goal at lam main: at least 8 of 14). Against published and study baselines together: 6. At 1e-9: 6. Default track against the tuned published best: 4.
```

Count 6 of 14. mnist: the job was cancelled after 49 minutes without a result.

## 6. Ablation ladder from plain Adam

Rule 1a asks for the path from plain Adam with one change per rung. It is given in three parts: stored registered
cells of Adam and of the table-fed Adam (6.1); the final method with one switch put back (6.2); and the path from the engine's DEFAULTS (plain Adam) to the method file, one
change per rung (6.3). The first rungs do not share hyperparameters with the last ones (Adam's `lr` has another
scale and no `rho`), so 6.3 uses two grids.

### 6.1 From Adam to a table-fed Adam: stored registered cells (ten reporting seeds, read with `python3 work/stored.py <repository> adam table_adam table_adam_white`; passes + matrix passes to `1e-6`, median; a seed that does not reach counted as infinite)

| dataset | `adam` (plain Adam) | `table_adam` (Adam fed by the table estimator, geometric cooldown) | `table_adam_white` (the same in a whitened basis) | `table_adam_fisher` V9 | `table_adam_fisher` final |
|---|---|---|---|---|---|
| mushrooms | not reached (0/10) | 26.51 | 30.01 | 11.64 | 11.8 |
| phishing | not reached (0/10) | 56.01 | 45 | 7.08 | 7.08 |
| codrna | not reached (0/10) | 12.5 | 12 | 2.059 | 2.562 |
| ijcnn1 | not reached (0/10) | 10 | 11 | 2.575 | 2.575 |
| protein | not reached (0/10) | not reached (0/10) | not reached (0/10) | 11.02 | 8.72 |
| seismic | not reached (0/10) | 63.5 | 34 | 16.14 | 4.692 |
| connect4 | not reached (0/10) | 18.5 | 12 | 6.159 | 5.911 |
| mnist | not reached (0/10) | 22 | 18 | no result | 9.325 |
| w8a | not reached (0/10) | 98.5 (6/10) | 101 (6/10) | not reached | not reached |
| shuttle | not reached (0/10) | not reached | not reached | not reached | not reached |
| sensorless | not reached (0/10) | not reached | not reached | not reached | not reached |

`table_adam` (group "published" of the harness) and `table_adam_white` (study baseline) existed before this round
(not mine). `table_adam` differs from Adam by the estimator, a geometric cooldown, `beta1 = beta2 = 0.7`, `eps = 0` and the gauge projection
(its fixed options, read in the stored cell), so the first rung is not a single change. **w8a is reached by
`table_adam` (6/10) and by no variant of mine**: on that dataset the changes made here lose.

### 6.2 From the final method back, one switch at a time (tuning seeds 0 and 1; not the registered tuning)

`bash adam/tools/calc.sh -t 5 python3 work/ladder.py DATASET BUDGET RHOS LRS [rungs]`: the final method with **one**
switch put back; for each rung every `(rho, lr)` of the grid is run on seeds 0 and 1 and the configuration with the
smallest mean of passes + matrix passes among those that reach `1e-6` on both seeds is printed. mushrooms and
phishing: coarse grid of the registered box (4 x 3), budget 30 passes; ijcnn1: the same grid, 15 passes; seismic: `rho` in {0.0155,
0.124}, `lr` in {0.7, 1.4}, 16 passes. Entries: the two seeds; in brackets the number of configurations that reach
on both seeds. Outputs: `adam/dev2/design_adam_matrix/outputs/ladder_*.txt`. Status: numerical, two seeds, coarse
grid: a difference of half a pass is within the grid of checkpoints.

| one switch put back | mushrooms (K = 2) | phishing (K = 2) | ijcnn1 (K = 2) | seismic (K = 3) |
|---|---|---|---|---|
| none (final method) | 9.04, 10.15 [9/12] | 7.08, 7.08 [9/12] | 2.58, 2.58 [11/12] | 5.71, 5.71 [4/4] |
| `g_t`: Adam's minibatch gradient (no table) | not run | none reaches | none reaches | none reaches |
| `g_t`: table filled at `W_0` by one pass before the first update | 12.24, 10.04 [9/12] | 8.08, 8.61 [9/12] | 4.58, 4.58 [11/12] | 6.71, 6.71 [4/4] |
| `g_t`: weight 1 of SAGA instead of `1 - pos/n` | 15.65, 14.54 [9/12] | 9.73, 9.73 [8/12] | 3.58, 4.59 [10/12] | 7.75, 7.75 [4/4] |
| `g_t`: plus the first-order correction of V7 | 12.35, 12.35 [12/12] | 7.08, 8.14 [9/12] | 2.07, 2.58 [11/12] | 10.30, 9.28 [4/4] |
| `m_t`: `beta1 = 0` | 13.45, 11.24 [2/12] | 7.61, 7.08 [6/12] | 3.58, 3.58 [11/12] | none reaches |
| `V_t`: frozen at `V_0` (`beta2 = 1`) | not run | none reaches | 4.08, 4.59 [9/12] | none reaches |
| `V_t`: one matrix, largest-eigenvalue weights (V9) | same method for K = 2 | same method | same method | 8.09, 8.09 [4/4] |
| `V_t`: rows of the current batch instead of rows drawn from the table | 16.74, 12.35 [6/12] | 7.08, 7.08 [9/12] | 2.58, 2.58 [11/12] | **4.69, 4.69** [4/4] |
| `V_t`: Adam's statistic `g_t^T g_t` (one matrix) | not run | none reaches | none reaches | none reaches |
| `V_t`: Adam's diagonal shape (Fisher diagonal, exponent 1, `eps = 1e-8`, no `rho`) | not run | none reaches | none reaches | not run |
| step: Adam's exponent 1/2 on the matrix (one matrix, no ratio) | 16.74, 14.54 [7/12] | 9.73, 7.61 [7/12] | 3.08, 2.58 [12/12] | 7.59, 7.59 [3/4] |
| step: no ratio `<mhat, P mhat>/shat` | 16.74, 16.74 [1/12] | 7.08, 7.08 [7/12] | 3.58, 3.58 [12/12] | 10.30, 10.30 [1/4] |
| step: no ratio and no trust factor (`tau = 0`) | not run | 7.08, 8.66 [7/12] | 3.58, 3.58 [12/12] | 11.32, 8.26 [1/4] |
| step: constant `lr` after the first pass (no restart) | 12.35, 14.54 [4/12] | 8.14, 7.08 [10/12] | 2.58, 2.58 [12/12] | 6.73, 7.75 [4/4] |

What the ladder says (numerical, within its limits):
- **Necessary wherever run**: the table estimator (Adam's minibatch gradient never reaches `1e-6`) and the matrix
  Fisher statistic (neither Adam's `g g^T` in matrix form nor a diagonal reaches); a V that is not frozen on
  phishing and seismic (ijcnn1: 1.5 to 2 passes more).
- **Worth up to 3 to 8 passes each** (differences seed by seed with the final method): no pass spent on filling
  the table (-0.1 to 3.2), the permutation weight (1.0 to 6.6),
  momentum (`beta1 = 0`: +0.3 on phishing in mean, +1.0 on ijcnn1, +1.1 to 4.4 on mushrooms with 2 of 12
  configurations left, no reach on seismic), the ratio (0 on phishing, +1.0 on ijcnn1, +4.6 on seismic, +6.6 to 7.7
  on mushrooms), the restart (0 to +1.1 on phishing, 0 on ijcnn1, +1.0 to 2.0 on seismic, +3.3 to 4.4 on
  mushrooms), and on seismic the class blocks (2.4).
- **Adam's exponent 1/2 on the same matrix** (that rung also drops the ratio, which the eigenbasis path does not
  have, and keeps the trust factor): 0 to 2.65 passes more on phishing and ijcnn1, **4.4 to 7.7 more on mushrooms**;
  on seismic, where it is run with one matrix, 7.59 against 8.09 for the exponent 1 with one matrix and 5.71 for the
  final method. So the exponent 1 is not what the gain comes from on three of the four datasets; it is on mushrooms.
- **Against the method as proposed**: drawing the rows of `S_t` from the table changes nothing on phishing and
  ijcnn1 and **costs one pass on seismic** (5.71 against 4.69 with the rows of the batch). It is kept because of
  mushrooms (+2.2 to 7.7 passes in the ladder, 6 of 12 configurations reach instead of 9): with the final method at its
  selected configuration (`rho = 0.16`, `lr = 0.44`), seeds 0 to 3,
  `python3 work/exp.py mushrooms 30 ...` gives 9.0+1.15, 9.0+1.15, 10.0+1.24, 8.0+1.04 with the table rows and
  19.0+2.15, not reached (2.1e-3 after 30 passes), 20.0+2.25, 25.0+2.75 with the rows of the batch (connect4 and
  protein at their selected configurations, seeds 0 and 1, passes: 6.0 and 5.5 against 5.5 and 5.5; 9.0 and 8.0
  against 7.5 and 9.0). A rule that uses the table rows only where they are needed was not sought.
- The first-order correction of V7 is half a pass better on one of the two seeds of ijcnn1, 0 to 1.1 worse on
  phishing, 2.2 to 3.3 worse on mushrooms and 3.6 to 4.6 worse on seismic.
- **Limit of the seismic column.** Its grid stops at `rho = 0.124`. Section 6.3 runs the 4 x 3 grid and finds a
  variant without the ratio, the table rows and the restart that is best at `rho = 0.99` and as good as the final
  method (5.57). So the two "no ratio" rows say that the ratio makes a small `rho` usable on seismic, not that
  the best figure needs it; the row "one matrix" is confirmed on the 4 x 3 grid (8.09).

### 6.3 From plain Adam forward, one change per rung (tuning seeds 0 and 1; not the registered tuning)

`bash adam/tools/calc.sh -t 5 python3 work/ladder_cum.py DATASET BUDGET [first last]`: rung 0 is the engine with
its DEFAULTS (the arithmetic of `adam.py`, Section 10.1); each rung adds its switches to the previous rung; the
script checks that the options of the last rung are those of the method file (printed: "none" differ). Grids:
rungs 0 and 1 (no `rho`): `lr` in {0.001, 0.003, 0.01, 0.03, 0.1, 0.3}; from rung 2 on: the coarse grid of the
registered box (4 x 3). Budget 30 passes (phishing), 15 (ijcnn1), 16 (seismic). Entries: passes + matrix passes on
seeds 0 and 1 for the best configuration, in brackets the number of configurations that reach on both seeds; or
"no" and the final gaps of the two seeds for the configuration whose larger final gap is smallest. Outputs:
`adam/dev2/design_adam_matrix/outputs/ladder_cum_*.txt`. Status: numerical, two seeds, coarse grid.

| rung (added to the previous one) | phishing (K = 2) | ijcnn1 (K = 2) | seismic (K = 3) |
|---|---|---|---|
| 0 plain Adam | no: 6.2e-4, 7.4e-4 | no: 5.7e-4, 6.8e-4 | not run |
| 1 `S_t`: Fisher diagonal instead of `g_t^2` | no: 5.5e-4, 5.8e-4 | no: 4.5e-4, 5.5e-4 | not run |
| 2 `V`: one `d x d` matrix (memory rule, `V_0` on 10 d rows, damping `rho`, gauge), exponent 1/2 | no: 3.8e-4, 3.0e-4 | no: 4.4e-4, 4.9e-4 | not run |
| 3 exponent 1 | no: 6.6e-4, 5.4e-4 | no: 4.5e-4, 5.1e-4 | not run |
| 4 `g_t`: table estimator filled during the first pass, permutation order, step `1/(1 + t/8)` then `lr` | 13.97, 15.04 [2/12] | 4.59, 4.59 [9/12] | 10.10, 10.10 [3/12] |
| 5 weight `1 - pos/n` on the table correction | 9.73, 9.73 [4/12] | 3.58, 3.58 [11/12] | 5.57, 5.57 [6/12] |
| 6 scalar second moment: trust factor and ratio | 10.78, 8.14 [10/12] | 2.58, 3.58 [12/12] | 12.12, 7.59 [8/12] |
| 7 rows of `S_t` drawn from the table | 8.14, 7.08 [10/12] | 2.58, 2.58 [12/12] | 7.59, 6.58 [8/12] |
| 8 step restarted at each pass (for K = 2: the method) | 7.08, 7.08 [9/12] | 2.58, 2.58 [11/12] | 8.09, 8.09 [6/12] |
| 9 one matrix per class (K > 2: the method) | same as 8 | same as 8 | 5.71, 5.71 [7/12] |

What this ladder says:
- **With Adam's minibatch gradient no change of the second moment reaches `1e-6`** (rungs 0 to 3): after 30
  (15) passes the gap is between 3.0e-4 and 7.4e-4 whatever the statistic, the shape and the exponent. The second
  moment alone is not what makes the method work; it matters once the estimator's noise vanishes: the stored
  `table_adam` (Adam's diagonal second moment on the table estimator, Section 6.1) needs 56 passes on phishing and
  10 on ijcnn1, rung 4 needs 14 to 15 and 4.6, and with the final method the diagonal or `g g^T` never reaches
  (Section 6.2).
- The table estimator without a fill pass is the first rung that reaches; the permutation weight then gains 4.2 to
  5.3 passes on phishing, 1.0 on ijcnn1, 4.5 on seismic.
- The trust factor and the ratio mainly widen the set of configurations that reach (4 to 10 of 12 on phishing, 6 to
  8 on seismic) and move the best figure by -1.6 to +1.1 passes on the binary datasets; **on seismic they cost 2 to
  6.6 passes at the best configuration** (5.57 against 12.12 and 7.59).
- **On seismic, on these two seeds and this grid, rung 5 (one matrix, no ratio, no table rows, no restart) does as
  well as the final method (5.57 against 5.71)**: rungs 6 to 8 lose 1 to 6.6 passes (12.12 and 7.59; 7.59 and 6.58;
  8.09 and 8.09) and the class blocks win 2.4 back (rung 8 on this 4 x 3 grid gives the same 8.09 as on the 2 x 2
  grid of Section 6.2). The gain of the registered procedure between V9 (16.14) and the final file (4.692) on
  seismic is therefore mostly the removal of the first-order correction of V7, which V9 had and no rung of this
  ladder has, plus the class blocks and the refinement of the tuning; rungs 6 to 8 are in the method for the other
  datasets (mushrooms: Section 6.2), not for seismic.
- **Class blocks on mnist (K = 10), one run**: `python3 work/exp.py mnist 14 '{"rho":0.124,"lr":0.7}' --base
  '{"_cls":"max","_restart":0.2,"_taylor":false,"_share":0.1}' --seeds 0` (the final method with one matrix
  instead of ten): gap 4.8e-4 after 14 passes, against `1e-6` at 8.0+1.33 with the class blocks at the same
  configuration and seed (V12). One configuration, not tuned for the one-matrix form.

## 7. What was tried and did not work (figures in the log of Section 2 unless given here)

1. **Kronecker pair (A, C) with an accumulated class factor, K > 2** (V4): connect4 above gap 1 after 1.5 passes,
   slow and noisy afterwards. Replaced by a fixed class side, then by class blocks.
2. **V frozen (`beta2 = 1`)**: V4 (codrna 7.0 and not reached; ijcnn1 not reached in 10 passes) and Section 6
   (phishing and seismic: no configuration of the grid reaches; ijcnn1 4.08 and 4.59 against 2.58).
3. **Geometric cooldown after the first pass** (V2): freezes (phishing 3e-6 on one seed at `q = 0.5`).
   **Harmonic cooldown over the whole run** (V5): the right half-life goes from 100 updates (codrna) to more than
   1400 (phishing). A tuned pair (`rho`, half-life) with `lr = 1` was also tried and dropped (figures not kept).
4. **A normalised step in a frozen covariance metric** (V3, the regime of round one): stalls at 2e-3 to 1e-2 on
   mushrooms.
5. **First-order correction of the visited rows by the second moment** (V7): half a pass better on codrna (2.0
   against 2.5), but with K > 2 it removes the gain inside a pass: seismic 10.0+0.30 against 5.5+0.21 (seed 0, V11)
   and, by the registered procedure with one matrix, 16.14 (V9) against 4.692 (final; the two differ by three
   changes). Dropped; the reason is open.
6. **One matrix for all classes with largest-eigenvalue weights** (V9): seismic 16.14 by the registered procedure;
   on the tuning seeds, final method with this one change: 8.09 and 8.09 against 5.71 and 5.71 (Section 6).
   **Adam's own statistic** (`g_t^T g_t` in matrix form) and **Adam's diagonal shape**: no configuration reaches on
   phishing, ijcnn1 (and seismic for the first) (Section 6).
7. **shuttle, w8a, sensorless: not reached by any variant.** Class blocks unstable for `rho <= 1` on shuttle and
   sensorless; on w8a a memory of V of 10 d, 40 d, 160 d rows (2.1e-2, 1.2e-2, 1.5e-2 after 12 passes), a restart
   with `c = 0.02` (3.8e-3 after 14 passes), `tau = 0.1` (1.2e-3 to 1.4e-2). The registered tuning ends on a large
   damping (`rho` 3.6 to 10) where the method is a slow first-order table method; the final variant is worse there
   than V9 (Section 5.1, last item). Sampling in proportion to the per-sample curvature in the metric, which the
   diagnosis of `v2_diag_winners.md` designates, was not implemented.
8. **An estimator using only the rows visited in the current pass** (SAG on the prefix of the pass): rejected on
   paper (it has no correction term at the start of a pass, where the step is largest), not run.

## 8. Risks

1. **Development results only.** Twelve variants, about fifteen constants (Section 3.4) and two boxes were set on
   the eleven dense datasets of stage A, and two registered sweeps were read before the last. The count 8 of 14 is
   the objective that was optimised. Fresh datasets are needed for any claim (A4.2).
2. **Is it Adam?** The first moment is Adam's. The second moment is an exponential average, but of the Fisher
   (Hessian) blocks, with exponent 1: the step is a damped stochastic Newton step on a table estimator, with Adam's
   momentum, a scalar Adam ratio and a restarted step. A reader may class it with SketchySAGA (Newton-type
   preconditioner, table estimator, no fill pass) rather than with Adam; the differences from SketchySAGA as run
   here (`sketchysaga_ssn.py`, read): the metric is an exponential average updated inside the pass from the table
   instead of one batch Hessian per pass, class blocks instead of the full `K d x K d` matrix, momentum, the
   permutation weight, the restart, the ratio and the trust factor. With Adam's exponent 1/2 on the same matrix
   (tuning seeds, Section 6) the method still works on phishing, ijcnn1 and seismic and loses 4.4 to 7.7 passes on
   mushrooms.
3. **Seconds.** Slower than the method beaten on 5 of the 8 datasets, and 52 s on mnist (Section 5.1): K inverses of
   size d per update of V and K products `d x d` per step; memory `2 K d^2` floats besides the table. It does not
   scale to large `K d^2` and cannot run on sparse data (3 of the 14 datasets are lost by construction, so the
   count cannot exceed 11).
4. **It fails on 3 of the 11 dense datasets** (shuttle, w8a, sensorless). A published method reaches two of them
   (shuttle: `nus_saga` 75; w8a: `table_adam` 98.5 with 6/10 seeds), and exact Newton reaches w8a in 25 (run of
   another agent, `v2_diag_winners.md`).
5. **Tuning.** `rho` is selected over four decades (1.9e-4 to 0.76); the default rule is far from the tuned value
   on codrna, protein and connect4 (5.575, 77.45, not reached). On codrna the selected `rho` is at the edge of the
   tried values.
6. **Margins.** connect4: one seed of ten above the target; mushrooms: 9.0 to 16.75 for a target of 18.5, and
   round one's method is better there (8.5).
7. **Accounting.** A matrix pass is charged per call of `prob.weighted_gram` in proportion to the rows; K calls are
   charged K times. The recomputation of the table mean every 10 passes is not charged (as in `core.saga_run`); the
   median run reaches `1e-6` before pass 10 except on mushrooms (10.5 passes); it enters the `1e-9` figures of
   mushrooms, phishing, protein, connect4 and mnist.
8. **Prior art not searched.** The permutation weight of Section 4.1, sampling the rows of the curvature from the
   table in proportion to their weight, and the step restarted at each pass may all exist; no source was opened for
   them tonight. Nothing here is claimed as new beyond "not in the files of this repository that I read".

## 9. What was not checked

- Fresh datasets; other `lam`, other `b`; stage B; the gap `1e-9` beyond what `dev_score.py` prints (8 of 14 there
  too); a timing protocol (the seconds above come from different nodes and days).
- rcv1, realsim, news20: the method cannot run (dense `d x d` matrices).
- The ladders of Sections 6.2 and 6.3 are on the tuning seeds with a coarse grid only (no refinement): 6.2 on
  mushrooms, phishing, ijcnn1 and seismic (a 2 x 2 grid there; one rung not run on seismic, five on mushrooms); 6.3
  on phishing, ijcnn1 and seismic (rungs 0 to 3 not run on seismic). Section 6.1 comes from stored registered
  cells. V9 on mnist was never obtained; the one-matrix form on mnist is one run.
- The check against an independent implementation (Section 10) covers the first 1.4 passes on seismic and 3 passes
  on phishing, two seeds each; not K > 3, not `d` of the size of mnist, not the recomputation of the table mean at
  pass 10.
- `check_fast.py` (carried first moment against the eigenbasis form) was run on an early engine only, before
  the switches `snr`, `permw`, `tabw`, `restart`, `share` and the class blocks existed; `check_blocks.py` replaces
  it for the path of the method.
- Determinism: two runs with the same seed in one process give the same iterate bit for bit (seismic 1847 updates,
  phishing 434 updates, seed 3; 21:49); not checked across machines or BLAS builds.
- Prior art (Section 8.8). The reason why the first-order correction hurts for K > 2 (Section 4.1).
- Sensitivity to the constants of Section 3.4 other than the values quoted in the log.

## 10. Checks, files, commands

### 10.1 Checks run on the final engine (status: numerical)

- **Rule 1a, plain Adam.** `bash adam/tools/calc.sh -t 3 python3 work/check_adam.py mushrooms 3` (21:10, after the
  last change of the engine): the engine with its DEFAULTS (`est: minibatch`, `order: iid`, `shape: diag`,
  `stat: grad2`, `expo: 0.5`, `beta1: 0.9`, `beta2: 0.999`, `bias: True`, `eps: 1e-8`, `sched: harmonic`,
  `gauge: False`, every other switch off) against `adam/bench/methods/adam.py`, 190 updates, `lr = 1e-3` and `0.05`,
  seeds 0 and 1: largest entrywise difference of the final iterates **0.000e+00** in the four runs, final gaps
  equal (0.245838, 0.246386, 0.00137444, 0.00148103). At 19:50 the same check over 317 updates gave 0.
- **The method against an independent implementation of Section 3.1** (`work/check_blocks.py`, 21:26: a direct
  loop written from the description, one linear solve per class and per update, no Cholesky inverse, no carried
  whitened moment). `python3 work/check_blocks.py seismic 1.4 0.0337 1.76` (K = 3): 862 updates of which 246 after
  the table is complete, 26 updates of V, seeds 0 and 1: largest `|W_engine - W_reference|` = **4.2e-15 and
  6.1e-15** (largest `|W|` about 4). `python3 work/check_blocks.py phishing 3 0.0025 0.7` (K = 2): 260 updates, 173
  after the table is complete, 25 updates of V: **1.6e-13 and 4.7e-14**. So the code path of the method is the
  algorithm of Section 3.1, to rounding, on these runs.
- One run of the final file through the harness: `python3 adam/bench/run.py one --dataset seismic --method
  table_adam_fisher --cfg '{"rho":0.0155,"lr":1.0}' --seed 0`: `1e-6` at 5.5 passes, `1e-9` at 7.5.

### 10.2 Files (all under `adam/dev2/design_adam_matrix/`; in the private copy the two method files are in `adam/bench/methods/` and the scripts in `work/`)

- `table_adam_fisher.py`: the method file (role "candidate"). `_amat.py`: its engine (the one new engine file).
- `check_adam.py`, `check_blocks.py`, `check_fast.py`: the checks above (the last one on an earlier engine).
- `exp.py` (quick runs), `ladder.py` (Section 6.2), `ladder_cum.py` (Section 6.3), `curves.py`, `tuning.py`,
  `stored.py` (read stored cells).
- `cells/<dataset>.json`: the eleven result cells of the final sweep (the field `node` blanked);
  `outputs/dev_score_final.txt`: the table of Section 5.1; `outputs/ladder_*.txt`: Section 6; `outputs/*_1.txt`,
  `*_2.txt`, `*_3.txt`: the development runs on w8a, shuttle, mnist, protein quoted in Sections 2 and 6.
- `v9/`: the method file of the first variant, its ten cells and its table (Section 5.2).

Nothing else in the repository was written by this agent; no file under `adam/bench/`, `adam/results/`,
`adam/tools/` or `paper/adam/process/` of the repository was touched, and no git command that changes anything was
run. In the private copy the frozen files (`core.py`, `run.py`, `_wcs.py`, the 37 method files) are unchanged.

## 11. Continuation, round 1 of the second agent (23 Dec 2026, 22:55 onwards): log

Work folder: the private copy of design_adam_matrix; files kept under `adam/dev2/design_adam_matrix/`: engines
`_am_fis2.py`, `_am_fis3.py`, method files `am_fisher2.py`, `am_fisher3.py` (and later ones), scripts `par.py` (a
pool of quick runs: `python3 work/par.py ENGINE SEEDS 'DATASET BUDGET JSON' ...`, which calls the engine's `RUN`
with its `BASE` options and the `_option` overrides of the JSON), `sparse_grid.py`, `run_sparse.sh`, `one.sh`,
`check_adam2.py`; printed outputs in `outputs/r1/`. Every run below went to the cluster through
`python3 adam/tools/cluster.py submit|run ... -- <command>`; the command given is what follows the `--`.
All runs of this section are **one run per seed on seeds below 10** (0 and 1 unless said), at hand-picked
configurations (the configuration the registered tuning had selected for `table_adam_fisher`, or coarse values of
its box): they are design runs, not figures of the registered procedure. Entries "a = p+m" are passes + matrix
passes at the first checkpoint with a gap of at most 1e-6. Status: numerical.

### 11.1 The batch law and the full matrix (engine `_am_fis2.py`, method `am_fisher2`, submitted at 23:02)

Two changes to `_amat.py`, each one switch (the engine's DEFAULTS are still plain Adam: `python3 work/check_adam2.py
mushrooms 3`, 190 updates, `lr` 1e-3 and 0.05, seeds 0 and 1: largest entrywise difference of the final iterates
0.000e+00 in the four runs).

1. **`imp_share = 0.5`: the batch law of `adam_curv_psi`** (lineage design_adam_curv, engine `_curv.py`, order
   "strat"; its law and its constants taken as they are). Once the table is complete a batch is `b_perm` rows of
   the permutation plus `b_imp = round(b psi/2)` independent draws from `p_i = 0.1/n + 0.9 a_i/sum(a)`,
   `a_i = (kappa_i + mean kappa) |x_i|^2`, `kappa_i = 1 - |p_i|^2` at the table point; each distinct row j of the
   batch has the weight `count_j/(n Q_j)`, `Q_j = (b_perm/b) 1[j unvisited]/u + (b_imp/b) p_j`. With `b_imp = 0`
   this is the permutation weight of Section 4.1.
2. **`full_max = 1024`: for K > 2 and K d <= 1024, one K d x K d matrix instead of K class blocks**, fed in the edge
   form of the lineage cheapcurv (`diag(p) - p p^T = sum_{a != c} (1/2) p_a p_c (e_a - e_c)(e_a - e_c)^T`, proved in
   its note) with **one ordered pair of classes per row**, drawn with probability `p_a p_c/kappa_i`: the term of a
   row is `(1/2)(e_a - e_c)(e_a - e_c)^T (x) x_i x_i^T`. Unbiased (derived: rows drawn in proportion to `kappa_i`,
   times `sum kappa/n`, give `(1/n) sum_i sum_{a != c} (1/2) p_a p_c (.)`, which is the Fisher matrix), positive
   semi-definite, and one feed costs at most `b/n` matrix passes (one `prob.weighted_gram` per pair of classes
   present, on the rows that drew it) against `K b/n` for the blocks and `K (K-1)/2 * b/n` for the exact full
   matrix. The threshold 1024 keeps protein (K d = 1068) and mnist on the class blocks: **it was set looking at
   these datasets** (protein's best figure was obtained with the blocks).

`python3 work/par.py _am_fis2 0,1 ...` (outputs `last_sh.txt` is overwritten by later jobs of the same name; the
figures below were read at 23:01 to 23:02):

| dataset, configuration `(rho, lr)` | `_am_fis2` | no importance part (`_imp_share: 0`) | class blocks (`_full_max: 0`) |
|---|---|---|---|
| shuttle (0.0155, 0.35), seeds 0, 1 | **8.10, 7.59** | | |
| shuttle (0.124, 0.35) | 11.14, 11.14 | no (2.3e-3, 1.1e-2 after 40 passes) | 27.33, 27.33 |
| w8a (0.124, 0.35), seed 0 | 24.44 | no (1.2e-2) | same method (K = 2) |
| w8a (0.0155, 0.35), seed 0 | no (3.3e-3, smallest gap 5.2e-4) | | |
| sensorless (0.124, 0.35), seed 0 | 37.98 = 35+2.97 | no (6.6e-2) | no (3.3e-5) |
| sensorless (0.0155, 0.35), seed 0 | no (4.7e-4) | | |

So the importance part is what the three datasets lacked (as the diagnosis said), and the full matrix is worth a
factor 2.5 on shuttle. Same runs on the datasets already reached, at the configuration selected for
`table_adam_fisher`, seeds 0 and 1, `_am_fis2` against `_imp_share: 0, _full_max: 0` (the old method): seismic
6.59, 6.08 against 5.20, 4.69 (**the importance part costs about one pass on seismic**; with the blocks and the
importance part 5.68, 6.19); connect4 4.67, 4.67 against 5.91, 5.91; mushrooms 9.02, 10.11 against 10.15, 10.15;
ijcnn1 2.57, 2.57 against 2.58, 2.58; phishing 6.54, 7.60; codrna 2.06, 2.06.

### 11.2 The law of the curvature rows (`vlaw`), the diagonal floor, the zero table (engine `_am_fis3.py`)

- **`dfloor = 0.5`** (the device `diag_floor` of `_curv.py`: the diagonal of V not below half the exact Fisher
  diagonal at the table points, kept for free with `prob.backproject(squared=True)`). w8a (0.0155, 0.35), seeds 0
  and 1: still not reached (final 5.9e-4 and 1.6e-4; smallest gaps 3.7e-6 and 1.1e-5 against 5.2e-4 without);
  ijcnn1 3.07, 3.07 against 2.57; protein 11.43, 10.33 against 10.33, 10.33. With `vlaw` it changes nothing
  (sensorless 15.18 with and without). **Not kept** (the switch stays in the engine, off).
- **`vlaw`: the b rows of each `S_t` drawn from the law `p_i` of the batches, weights (curvature weight)/(n p_i)**,
  instead of draws in proportion to the curvature weight alone. Reason (heuristic): the directions that few rows
  carry are the ones the sampled V misses, and those rows have a large norm; `_curv.py` draws its curvature rows
  from a law of the same family. `python3 work/par.py _am_fis3 0,1 ...` with `"_vlaw":true,"_dfloor":0`:
  **w8a (0.0155, 0.35): 18.08, 20.20** (without: not reached); w8a (0.124, 0.7): 20.21, 20.21 (without: 20.21 and
  35.04, the second after a blow-up from 1.4e-6 at pass 21); **sensorless (0.0155, 0.35), seed 0: 14.10 = 13+1.10**
  (without: not reached; (0.124, 0.35): 24.95 against 37.98); shuttle (0.002, 0.35): 8.10, 7.60 (without: not
  reached); shuttle (0.0155, 0.35): 7.09, 7.09. Datasets already reached: seismic 6.08, 5.58; connect4 4.67, 4.67;
  mushrooms 9.02, 10.11; phishing 7.07, 7.07; ijcnn1 2.57, 2.57; codrna 2.06, 2.56; **protein 12.54, 12.54 against
  10.33, 10.33 without** (a loss of two passes there, at a configuration selected for the old method).
  A longer memory of V (`_win_rows: 40, _share: 0.4`) on w8a and sensorless gains nothing in passes and costs 3 to
  4 matrix passes more (w8a 22.62, 21.37; sensorless 17.35).
- **`est: zero`: the table starts at zero and the table estimator is used from the first update** (as in
  `adam_visit` and, with a burn-in, `adam_curv_psi`), instead of a first pass of minibatch gradients with the step
  `1/(1 + t/8)`: two constants less. With `vlaw`, seeds 0 and 1, against the first pass of minibatch gradients:
  seismic 5.57, 5.07 against 6.08, 5.58; shuttle 6.07, 6.07 against 7.09, 7.09; w8a 18.10, 18.10 against 18.08,
  20.20; connect4 4.66, 4.66 against 4.67, 4.67; phishing 7.08, 7.08 against 7.07, 7.07; ijcnn1 2.57 both; protein
  12.57, 12.57 against 12.54, 12.54; **codrna 2.56, 2.56 against 2.06, 2.56; mushrooms 10.16, 11.26 against 9.02,
  10.11** (worse on these two).

### 11.3 Sparse data: the diagonal shape (engine `_am_fis3.py`, options `shape: diag, stat: tfisher, eps_rel`)

`bash work/run_sparse.sh _am_fis3 rcv1|realsim 12 0` (96 configurations each, seed 0: exponent 1/2 or 1, table
from zero or first pass of minibatch gradients, restarted or constant step, importance part or not, `rho` in
{0.0155, 0.124}, `lr` in {0.175, 0.35, 0.7}; outputs `last_rc.txt`, `last_rs.txt`), then
`python3 work/par.py _am_fis3 0,1 ...` with `lr` up to 2.8 (`last_sp.txt`). Second moment: the exponential average
of the **exact diagonal of the Hessian at the table points**, `(1/n) sum_i p_ik (1 - p_ik) x_ij^2 + lam`, kept up to
date with every row written (no charge); step `lr mhat/(sqrt(vhat) + rho mean sqrt(vhat))`.
- Exponent 1 (a Jacobi-Newton step): **no configuration of the box reaches** 1e-6 in 12 passes on either dataset.
- Exponent 1/2, constant step: rcv1 7.0 at `lr = 0.7` and **6.5 at `lr = 1.4`** for every `rho` in {0.002, 0.0155,
  0.124}, both seeds, both estimators (target 9.0); realsim **5.5 at `lr = 0.7`** with the zero table and 6.0 with
  the first pass of minibatch gradients (target 8.0), both seeds. With the step restarted at each pass: 10.0 on
  realsim (worse). The importance part changes nothing there (the figures are identical with and without).
These are the figures of `adam_visit` (6.5 and 5.5, evaluator), whose recipe this is up to the statistic (the model
Fisher diagonal instead of the per-sample squared gradients): **the sparse branch is not a new result**, it is what
lets one method file run on the 13 datasets.

### 11.4 What the smoke test of `am_fisher3` showed, and the fourth engine (`_am_fis4.py`, method `am_fisher4`, submitted at 23:32)

`am_fisher3` (est zero, importance part for every psi, `vlaw: True`, sparse branch) was **not submitted**: its smoke
test (`bash work/one.sh am_fisher3 ...`, one run per cell) reached rcv1 (6.5), realsim (5.5), protein (10.0),
sensorless (13.0 passes, seed 1), w8a (18.0, seed 2) but **failed on mnist** (gap 2.5e-4 after 100 passes at the
configuration where `table_adam_fisher` needs 9.3). Ablation on mnist, seed 0, `(rho, lr) = (0.27, 0.7)`,
`python3 work/par.py _am_fis3 0 'mnist 14 {...}'` (passes + matrix passes, or the final gap after 14 passes):

| importance part (b_imp = 7 of 128, draws over all rows) | rows of V | table from zero | first pass of minibatch gradients |
|---|---|---|---|
| no | in proportion to the block weight (`tabw`) | 9.33 | 9.33 |
| yes | `tabw` | 11.52 | 12.60 |
| yes | from the batch law (`vlaw: True`) | no (3.3e-4) | no (1.6e-4) |

Two causes, two changes (engine `_am_fis4.py`):
1. **The batch law drawn for the total curvature is the wrong law for one class block** (mnist, protein): most
   rows have a block weight near zero. `vlaw: "norm"`: the rows of each `S_t` are drawn with probability
   proportional to `w_i (|x_i|^2 + mean |x|^2)`, `w_i` the curvature weight of the row **in the matrix that is fed**
   (`kappa_i`, or `2 p_ik (1 - p_ik)` for block k), with the inverse-probability weight
   `(sum_j w_j (|x_j|^2 + mean)/n) / (|x_i|^2 + mean) / b`. Unbiased (derived: inverse-probability weighting), the
   weights are bounded by `(sum/n)/(mean |x|^2)/b`, and for rows of equal norm it is `tabw` exactly: no gate on psi.
2. **A small importance part is noise.** With draws over all rows, a row already visited in the pass is reached
   by the `b_imp` draws only and its weight is `b/b_imp` times that of a permutation row (18 on mnist). Two cures
   were tried: (i) `imp_unvis`: draws among the rows not yet visited (weights of order one, target of the
   permutation weight); (ii) `imp_min = 0.25`: no importance part at all when `b_imp < b/4`, i.e. psi < 1/2.
   `python3 work/par.py _am_fis4 0,1 ...` (seed 0 only for mnist and sensorless), passes + matrix passes:

| dataset `(rho, lr)` | draws among unvisited rows, `vlaw: norm` | draws over all rows, `vlaw: norm` | among unvisited, `tabw` |
|---|---|---|---|
| mnist (0.27, 0.7) | 10.41 (9.30 with a first pass of minibatch gradients) | 11.52 | 10.41 |
| protein (1.9e-4, 0.35) | 9.26, 9.26 | 11.46, 10.37 | 9.26, 9.26 |
| mushrooms (0.16, 0.44) | 7.96, 7.41 | 10.15, 11.24 (run of 23:31) | |
| seismic (0.034, 1.76) | 6.58, 6.59 | 5.57, 5.07 | 6.59, 7.09 |
| shuttle (0.0155, 0.35) | 12.15, 15.18 | **6.07, 6.07** | 15.18, no (2.5e-5) |
| w8a (0.0155, 0.35) | no, no (1.6e-4, 4.8e-3) | 17.04, no (6.8e-5) | no, no |
| sensorless (0.0155, 0.35) | no (3.2e-3) | **14.05** | no (3.4e-2) |
| connect4 (0.76, 0.44) | 5.18, 5.18 | 4.66, 4.66 (run of 23:31) | |

   The datasets with dispersed row norms need the draws over **all** rows (the estimator must also correct the
   rows already visited); the others are better without. Kept: **(ii), the gate psi >= 1/2 with draws over all
   rows** (one rule, one constant, **set looking at this table**; mushrooms, psi = 0.71, is on the wrong side of
   it by 2 to 3 passes). With the gate: phishing, codrna, ijcnn1, protein and mnist have plain permutation batches.
3. **Which law for the rows of V on w8a** (`python3 work/par.py _am_fis4 2,3,4,5,6,7 ...`, draws over all rows;
   passes + matrix passes on seeds 2 to 7): at `(0.044, 0.35)` `vlaw: norm` 19.16, 19.16, 19.16, 21.28, 19.16, 21.28
   and the batch law (`vlaw: True`) 21.28, 19.16, 19.16, 21.28, 19.16, 21.28 (target 20.68: **w8a is a marginal
   dataset for this method**); at `(0.0155, 0.35)` `norm` reaches on 4 seeds of 6 (21.28, 19.16, 41.41, 19.16) and
   the batch law on 6 of 6 (19.16, 20.22, 19.16, 19.16, 17.04, 40.35). `norm` is kept because it is the one that
   also runs on mnist; at small damping it is the less stable of the two on w8a.

`am_fisher4` = `_am_fis4.py` with: table from zero; importance part when psi >= 1/2, draws over all rows;
`vlaw: norm`; full matrix when K > 2 and K d <= 1024, else class blocks; on sparse data the diagonal shape of 11.3.
Check of rule 1a on this engine: `python3 work/check_adam4.py mushrooms 3`: difference 0.000e+00 in the four runs.
Runs at 23:31 (`fis4_rg.txt`, `fis4_on.txt`; seeds 0 and 1 unless said, passes + matrix passes): shuttle (0.0155,
0.35) 6.07, 6.07; seismic (0.034, 1.76) 5.57, 5.07; connect4 (0.76, 0.44) 4.66, 4.66 and **(0.124, 0.7) 3.10,
3.11**; mushrooms (0.124, 0.7) 9.04, 9.04; phishing (0.0025, 0.7) 7.08, 9.73; ijcnn1 (0.0019, 0.35) 3.58, 2.58;
codrna (1.9e-4, 0.28) 2.56, 2.56; protein (0.002, 0.7) 10.35, 10.35 and (1.9e-4, 0.35) seed 0: 8.0 passes; mnist
(0.27, 0.7) seeds 0 and 1: 8.0 passes (matrix passes not printed by `run.py one`; 1.3 in the runs above); rcv1
(0.0155, 1.4) seed 0: 6.5; realsim (0.0155, 0.7) seed 0: 5.5; sensorless (0.044, 0.35) seed 2: 16.0 passes and
(0.0155, 0.35) seed 1: 36.0 passes (slow seed); w8a (0.044, 0.35) seed 1: 21.0 passes.
