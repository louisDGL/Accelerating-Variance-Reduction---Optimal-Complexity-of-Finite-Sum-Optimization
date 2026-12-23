# Second round, designer `design_adam_curv`: Adam with a second moment fed by curvature

Started 23 Dec 2026, 19:32. Every number of this note is a **development result** (protocol, Amendment 4, A4.2): the
datasets were used to design the method. Status of each statement: numerical unless labelled otherwise. The note is
written as the work goes; the overview is filled last.

## 0. Overview

PENDING (filled at the end of the session; if this line is still here the session was interrupted: read the log of
Section 4, which is kept up to date).

## 1. Hypothesis

For softmax regression the second moment of the per-sample gradient, with the label drawn from the model's own
probabilities, is the Hessian of the loss: `E_{c ~ p_i}[(p_i - e_c)(p_i - e_c)^T] (x) x_i x_i^T = (diag(p_i) - p_i
p_i^T) (x) x_i x_i^T` (derived: one line; it is the equality Fisher matrix = generalized Gauss-Newton matrix).
Replacing "the squared gradient" by this statistic in Adam's second-moment recurrence makes `V_t` an exponential
average of curvature. With curvature in `V` the natural exponent of the step is one.

## 2. Files

Private copy of the harness (not in the repository): engine `adam/bench/methods/_curv.py`, method file
`adam/bench/methods/adam_curv.py`. Copies kept in the repository under `adam/dev2/design_adam_curv/` (see Section 8).
Scripts: `work/check_adam.py` (rule 1a), `work/diag.py` (gap every few updates of one run), `work/scan.sh` (one line
per configuration with `run.py one`), `work/rowstats.py` (dispersion of the row norms).

## 3. Rule 1a: the engine with the switches of plain Adam against `adam.py`

Command, from the root of the private copy: `bash adam/tools/calc.sh -t 5 python3 work/check_adam.py phishing 0.02 4`
(the engine with the constant `_curv.ADAM`: estimator "minibatch", order "iid", second "grad2", shape "diag",
exponent 0.5, beta1 0.9, beta2 0.999, bias corrections, eps 1e-8, schedule "inv", no clipping, no gauge projection,
against `adam/bench/methods/adam.py`, `lr_0 = 0.02`, 4 passes = 345 updates, seeds 0 and 10). Printed: 345 and 345
updates, 7 checkpoints; largest entrywise difference of the final iterates 2.2e-16 (largest entry 0.74) on both
seeds; largest difference of the recorded gaps 0 and 5.0e-17. The check is rerun after every change of the engine
(last value in Section 7).

## 4. Log of the variants tried (in order; one run each on seed 0 unless said otherwise)

Notation: "p + m" = passes to the relative gap 1e-6 plus matrix passes at that point. Commands: `work/scan.sh
<dataset> <passes> <seed> '<cfg>'` = `run.py one --dataset .. --method adam_curv --cfg .. --seed .. --stop-gap 1e-6`.

1. **First form (19:45).** Empty table filled during the first pass ("lazy": minibatch gradient in pass one, SAGA
   estimator after), fresh permutation per pass, full gauge-reduced curvature matrix from the last 1024 rows visited,
   `beta2 = 0.5` per refresh, refreshes at updates 0, 8, 16, 32, ..., exponent 1, step `lr`. codrna, `lr = 0.5`:
   1e-6 at 4.5 passes, but the gap goes up in the second half of every pass (3.4e-5 at 2.5 passes, 7.9e-5 at 3.0).
2. **Cause and fix: the weight of the table correction under a permutation (kept).** Under random reshuffling the
   batch is a uniform sample of the rows *not yet visited in the pass*, which are the stale ones; the SAGA estimator
   `mean + (1/|B|) sum_B (new - old)` weights their correction as if the batch were drawn among all rows, and
   over-corrects by the factor n/(number unvisited), which grows through the pass. The unbiased weight is the
   unvisited fraction `u/n`: `g = mean + (u/n) (1/|B|) sum_B (new - old)` (derived: `(1/n) sum_i (new_i - old_i)` =
   `(u/n)` mean over the unvisited rows + the part of the visited rows, which were refreshed in this pass and whose
   correction is small and is dropped). At the start of a pass it is SAGA, at the end SAG. codrna, seed 0: gap
   monotone, 1e-6 at 3.5 passes for `lr` 0.25 and 0.5 (was 4.5), 2.5 passes for `lr` 0.06 and 0.125; ijcnn1 3.5
   passes (`lr` 0.125); phishing 7.5 (`lr` 0.125). Smaller steps are better: the step is a fraction of a Newton
   step taken hundreds of times per pass.
3. **Failures of that form.** mushrooms: gap of order 1 for every `lr` tried (0.125, 0.25, 0.5: diverged). connect4:
   diverged at update 8 (gap 861). shuttle: gap 0.2 to 0.4 for 30 passes. Cause found on connect4 and w8a (trace of
   the largest entry of the step): **a curvature matrix estimated on a subsample is blind in the directions that few
   rows carry** (a rare one-hot feature absent from the sample has curvature `lam` only, and the step divides by
   it). The clipping of the step in the norm of the sampled covariance is blind in the same directions.
4. **Curvature rows drawn by importance (kept).** `q_i = 1/(2n) + a_i/(2 sum a)`, `a_i = (kappa_i + mean kappa)
   |x_i|^2`, `kappa_i = 1 - |p_i|^2` read from the table (a row not yet written counts at `W_0`, `p = 1/K`), weights
   `1/(s n q_i)`. On the scaled track a rare feature has a large value where it is present, so its rows have large
   norms and are drawn. connect4 and shuttle no longer diverge.
5. **Probabilities of the curvature rows.** Read from the table (free, stale): stable but slow (codrna 3.5 passes
   instead of 2.5; connect4 gap 0.13 after pass one). Computed at the current iterate (charged as gradients, and the
   rows are written in the table, so the charge also refreshes the table): kept.
6. **Memory of `V` (kept: evidence for the recurrence).** shuttle, prefilled table, `lr = 0.03`, refresh every half
   pass: `beta2 = 0.5` reaches 1e-6 at 7.0 passes (9.1 matrix passes over the run); `beta2 = 0` (the last sampled
   curvature alone) stays at a gap of 0.1 to 0.3 with 3188 of 3552 steps clipped.
7. **Refresh period (kept: every half pass at most).** shuttle, same setting, cap of 4 passes between refreshes: gap
   7.0e-5 at 11.5 passes (rate 0.7 per pass); cap of half a pass: 1e-6 at 7.0 passes.
8. **Burn-in.** The first rows written in an empty table are written far from the solution and bias the table
   mean until they are visited again. Kept: `min(32, n/(4b))` plain minibatch steps on independent batches that are
   not written in the table, then the table starts. With a burn-in step of 1 connect4 goes up during the burn-in
   (gap 1.7); the burn-in step is now `min(1, 3 lr)`.
9. **Sampling law of the gradient batches.** Uniform permutation: shuttle stays at a gap of 1e-2. Half of the batch
   from the permutation and half by importance (`p_i` proportional to `a_i` above, floor 0.1/n), each draw weighted
   by the density of the mixture actually sampled (`Q_j = (b_perm/b) 1[j unvisited]/u + (b_imp/b) p_j`): shuttle
   converges (item 6). On codrna the same split costs one pass (5.0 instead of 4.0, prefilled table). Kept: the
   importance share of the batch is `0.5 psi`, `psi = 1 - (mean |x|^2)^2 / mean |x|^4` (0.02 on codrna, 0.10
   phishing, 0.12 protein and mnist, 0.26 ijcnn1, 0.59 connect4, 0.65 seismic, 0.71 mushrooms, 0.94 shuttle, 0.95
   w8a, 0.995 sensorless; command `bash adam/tools/calc.sh -t 5 python3 work/rowstats.py <datasets>`).
10. **w8a (open).** Every variant tried reaches 1e-3 in 6 to 8 passes and then leaves (gap of order 1): damping by
    the diagonal (0.1, 0.3, 1.0), damping by the curvature at `W_0` (0.01, 0.03, 0.1), `beta2 = 0.9`, 9600 curvature
    rows, clipping radius 0.2, cooled radius (q 0.7, 0.85), uniform or weighted batches. Stable only with the
    curvature recomputed on (nearly) all rows every half pass (gap 2.1e-4 at 13.4 passes, 7.8 matrix passes), which
    also rewrites 63 % of the table each time. Trace: single coordinates of rare features run away (entries of W
    of 80 to 2700). Mechanism (heuristic): a row that alone carries a feature has a leverage of order n in the
    metric of V; its fresh correction enters the estimator with weight 1/b instead of 1/n and the step divides it by
    a curvature of the same row.

State at 20:15 (seed 0, lazy table, importance share by the rule, damping 0.03 by the curvature at `W_0`):
codrna 2.5 + 0.22 (`lr` 0.05 and 0.1; target 4.5), ijcnn1 3.0 + 0.28 (target 5.5), connect4 3.5 + 1.08 (`lr` 0.03;
target 10; 15 passes at `lr` 0.1), seismic 5.0 + 0.59 (`lr` 0.1; target 10), phishing 10.0 + 1.98 (`lr` 0.1; target
17), shuttle 16.0 + 16.3 (`lr` 0.1; target 75), mushrooms not reached in 20 passes (gap 1.7e-5 to 2.3e-5).
