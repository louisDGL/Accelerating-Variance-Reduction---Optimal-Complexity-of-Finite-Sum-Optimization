# Second round, diagnosis: what makes the winners win, and the exact Newton method (agent diag_winners)

Written on 23 Dec 2026 from 19:35, updated as the work goes (last update: see the end). Every figure on the 14
datasets of stage A is a **development result** (protocol, Amendment 4, A4.2). Status labels: proved, derived,
numerical, heuristic, open, refuted. "Stored table" = `python3 adam/bench/headline.py table --lam main --group all`
(printed at 19:33; ten reporting seeds 10 to 19, median passes, matrix passes not added unless said). Scripts of
this note: a script named `work/X` below is `adam/dev2/diag_winners/scripts/X` (run from the root of a private copy
of the harness); the printed outputs of the runs quoted are in `adam/dev2/diag_winners/outputs/` (those that went
to the terminal were copied there from the session record; `tuning_view.py` and `figs.py` only read stored records
and are reproduced by running them again).

## Top findings for the designers

1. **Exact Newton (A4.6) changes two targets, by the count of A5.3.** `newton_exact` (Newton's method with the
   exact Hessian and a backtracking line search, Boyd and Vandenberghe, Algorithms 9.5 and 9.2; method file
   `adam/dev2/diag_winners/newton_exact.py`) was run by the registered procedure (driver of the private copy, jobs
   1798 to 1807; deterministic: the ten seeds are identical). Passes + matrix passes to `1e-6`: **protein 9 + 24 =
   33 (best published: `cov_saga` 47.0, 7/10) and w8a 13 + 12 = 25 (best published: `table_adam` 98.5, 6/10)**: the
   figures to beat become 33 and 25 there. Elsewhere its sum loses (mushrooms 21, phishing 19, codrna 13, ijcnn1 13,
   seismic 33, connect4 17, shuttle 705) or it fails (sensorless). **Passes alone** (the harsher reading of A5.3) it
   is below the best published on six datasets: mushrooms 11 (< 18.5), phishing 10 (< 17.0), protein 9, w8a 13,
   seismic 9 (< 10.0), connect4 5 (< 10.0). MNIST: no figure (the registered run, job 1808, ran out of memory and
   time; it cannot change the MNIST target by the count of A5.3, since one Hessian costs 45 matrix passes against
   a target of 14.0; Section 3). Numerical.
2. **The step of a variance-reduced method is set by the largest per-sample curvature, and a curvature metric makes
   that maximum worse unless the sampling follows it.** At the optimum `W*` (script `leverage.py`, Section 4), the
   factor by which uniform sampling at `b = 128` must shrink the step relative to the full-batch smoothness,
   `1 + max_i L_i / (b L)`, is in the Euclidean metric 87.7 (sensorless), 31.9 (shuttle), 9.8 (w8a), 6.6
   (mushrooms), at most 2.6 elsewhere; **in the metric of the exact Hessian** (what a perfect Newton-type
   preconditioner gives) it is 458 (sensorless), 376 (w8a), 332 (shuttle), 92 (seismic), 52 (mushrooms), 50
   (connect4), 48 (protein), 15 (phishing), 5.6 (ijcnn1), 2.9 (codrna). With half-uniform, half-proportional
   sampling to the per-sample curvature **in the same metric** the factor drops to 1.1 to 9.0 (Newton metric) and
   1.03 to 1.2 (Euclidean). Numerical (one point `W*` per dataset); the reading "this is why" is heuristic, backed on
   shuttle by the ablation of finding 3, and not sufficient on w8a and sensorless (same finding).
3. **Why SketchySAGA fails: on shuttle, uniform sampling in a Newton metric (shown by ablation); on protein, a
   rank-deficient Hessian batch; on w8a and sensorless, uniform sampling is part of it but not all of it (the
   curvature law helps first, then the run blows up; the rest is open).** Its step `1/(3 lambda_P)`
   uses the largest eigenvalue of the *batch-average*
   Hessian in the metric, not the per-sample maximum. Ablation on shuttle (private copy, seed 10, `work/
   sketchy_diag.py`): with the exact Hessian at the current iterate on all n rows **and** `lambda_P` on all n rows,
   the method still **diverges** at `rho = 1e-3` (36 passes) and `1e-4` (8 passes) with the published step, and at
   the tuned configuration (`rho = 0.10`, step scale 0.27) it ends at 1.9e-3 after 99 passes, no better than the
   published subsampled form (2.6e-4 after 100 passes on this seed; output
   `outputs/sketchy_ablations_and_nostall.out`). So neither the sqrt(n) Hessian batch nor the noisy `lambda_P` is
   the cause on shuttle; the tuning answers the instability with a large `rho` (selected on shuttle 0.10 for SSN and
   0.256 for NYS, on w8a and sensorless 0.016 for SSN, against a centre of 1e-3) and a small `step_scale` (SSN: 0.088
   on w8a and sensorless, the smallest value of the extended grid; the refinement around it found nothing better),
   which turns the method into slow first-order SAGA in the flat directions. **The sampling law is the
   cause on shuttle** (ablation `work/ssn_is.py`, seed 10, exact metric `H(W) + 1e-3 I` and exact `lambda_P`
   refreshed once per pass, table at zero, the published step times 0.27, the only change being the law of the
   batches): with b independent draws proportional to the per-sample curvature in the metric (half uniform, weights
   `1/(n p_i)`) the run reaches `1e-3`, `1e-6`, `1e-9` after 2.2, 10.0, 18.5 passes of batch gradients (753, 3401,
   6290 updates); with uniform reshuffled batches it never reaches `1e-3` (gap 0.53 after 33 passes of batches). At
   0.1 times the published step: `1e-6` after 57 total passes with the curvature law, `1e-3` never with uniform
   batches. At the published step (1.0) both fail (curvature law: gap 3.8 after 25 passes of batches): the step must
   also be about 3 times shorter than `1/(3 lambda_P)`. (In this diagnostic each refresh costs 3 passes and 42 matrix
   passes on all rows, so its total passes, 41.7 to `1e-6`, are not a method's figure.) **On w8a and sensorless the
   sampling law is not enough**: with the same construction both laws diverge or blow up on w8a at (0.27, `rho`
   1e-3) and (0.27, 0.016) (curvature law: gap 0.0099 after 8 passes, then 4.9 at 100); on sensorless at the
   shuttle settings (0.27, 1e-3; budget cut to 25 passes, `work/ssn_is_runs5.sh`) the curvature law brings the gap
   to 0.016 after 8 passes and then blows up (0.96 at 15, 3 at 27), while uniform batches never go below 0.92; an
   experiment with eight refreshes per pass on w8a is in Section 2. On **protein** the cause is
   different: the Hessian batch has `floor(sqrt(n)) = 133 < d = 356` rows, so the preconditioner is rank-deficient
   and its rho-part cancels against `lambda_P`: the gap after 100 passes is the same for rho from 6.25e-5 to 0.016
   at every step scale (tuning record; e.g. 4.50e-5, 4.48e-5, 4.69e-5 at scale 2.83): the method is first-order SAGA
   in most directions. Numerical.
4. **What decides each hard dataset** (details in the table of Section 1): shuttle, sensorless: the sampling law
   (curvature-proportional sampling: `nus_saga` reaches shuttle at 75.0 with a step 7.4 times saga's; the study's
   `cov32_nus_m2`, the same law in a rank-32 covariance metric with the norms in the metric, 28.5; in the exact
   Newton metric the same law reaches `1e-6` on shuttle after 10 passes of batch gradients where uniform batches
   never reach `1e-3`, finding 3); protein: a
   full-rank curvature metric (`cov_saga` with the full covariance, the only published method that reaches; exact
   Newton 9 passes); w8a: the flat directions of rare binary features: a scale-free step (the sign-like table-fed
   Adam is the only published method that reaches, at the end of the budget) or exact curvature (exact Newton, 13
   passes); codrna, ijcnn1, phishing, seismic: a near-exact Newton metric refreshed at the current iterate with an
   automatic step and no table-fill pass (SketchySAGA), possible because the leverage penalty is small there.
5. **No diagonal metric helps on the scaled track; a curvature-weighted feature Gram does** (`diag_cond.py`,
   `diag_cond2.py`, Section 4; numerical, at `W*`). Effective condition number of the preconditioned iteration on
   the gauge subspace at the optimum: with Adam's own diagonal `diag(F)^(1/2)` (F = empirical Fisher diagonal, the
   second moment that T4 reads off the table) it is 0.80 to 2.04 times the Euclidean one on the ten dense datasets
   (larger, i.e. worse, on mushrooms, seismic, sensorless, w8a, connect4); with `diag(F)` or the curvature diagonal,
   0.79 to 8.7 times. With the feature covariance `I_K (x) (Sigma + delta I)` it falls 2.6 to 2300 times (the
   better of delta = mean eigenvalue and 1 % of it). With the **curvature-weighted Gram** `I_K (x) Sigma_kappa`, `Sigma_kappa = (1/n) sum_i
   kappa_i x_i x_i^T`, `kappa_i = 1 - |p_i|^2` (one weighted Gram, d x d), it is **exactly 1 on the five binary
   datasets** (derived: for K = 2 this is the Newton metric), 4.7 (protein), 7.5 (connect4), 96 (seismic), 3.8e3
   (shuttle), 9.3e3 (sensorless); with the class-block-diagonal Hessian (K weighted Grams) 1.0 to 2.0 for K <= 3, 130
   (shuttle) and 238 (sensorless). Euclidean values for comparison: 48 (ijcnn1) to 6.3e5 (connect4).
6. **For an Adam-type method this means** (heuristic, from 2 to 5): the second-moment statistic `S_t` should be a
   curvature-weighted Gram of the features (or its class blocks), refreshed at the current iterate, not a diagonal
   (any exponent); the sampling must be proportional to the per-sample curvature measured in the metric of the step
   (`kappa_i |x_i|^2_{M^-1}`; the `curv_m2` law of `_wcs.py` is this product for a sketched metric), with the weights
   `1/(n p_i)` in the table estimator, and a step about three times shorter than `1/(3 lambda_P)` in that metric
   (shuttle ablation); on w8a and sensorless a stochastic method in the exact Newton metric was not made to
   converge here (on w8a exact Newton takes unit steps, 25 with its matrix passes): w8a is the dataset to test
   early; on codrna-like data (4.5 passes) the method must spend no pass on filling the
   table (SketchySAGA starts the table at zero and spends 99 % of its passes on updates); on sparse data (rcv1,
   realsim) only matrix-free forms run, and the order of the samples matters there (Section 1).

**Recommendations, most promising first** (inferences from the measurements above; none was run as an Adam-type
method):
1. Second moment = curvature-weighted Gram. Feed the `V` recurrence with `S_t = (1/|B|) sum_{i in B} kappa_i
   x_i x_i^T` (`d x d`, one statistic for all classes) instead of squared gradients, and step with
   `(V + delta I)^-1`; for K >= 3 use the class blocks `(1/|B|) sum_{i in B} p_ik (1 - p_ik) x_i x_i^T` (K
   statistics). Expected condition number at the optimum (Section 4): 1 on the five binary datasets; for K = 3, 4.7
   to 96 with the single Gram and 1.9 to 2.0 with class blocks; on shuttle and sensorless 3.8e3 and 9.3e3 with the
   single Gram, 130 and 238 with class blocks; against no gain from any diagonal. Note for A5.1: exponent 1 is what
   this computation supports for a linear step; the whitened sign and polar maps of round one use exponent 1/2
   followed by a normalizing map, which this note did not analyse.
2. Sampling proportional to the per-sample curvature in that metric, `p_i = 1/(2n) + kappa_i x_i^T (V + delta
   I)^-1 x_i / (2 sum)`, weights `1/(n p_i)` in the table estimator. Expected: step penalty 1.3 to 4.9 instead of 332
   to 458 on shuttle, w8a, sensorless (Section 4); with the exact metric this made shuttle converge, and helped w8a
   and sensorless only in their first passes (finding 3).
3. A step about three times shorter than SketchySAGA's `1/(3 lambda_P)` in the metric, the metric refreshed at
   least once per pass at the current iterate.
4. No pass spent on filling the table where the targets are 4.5 and 5.5 passes (codrna, ijcnn1): the fill is 18 to
   22 % of those budgets.
5. Keep a geometric cooldown as the safeguard of the tail: on w8a the table-fed Adam's tail rate is the cooldown's,
   whatever the conditioning (Section 4, end).
6. Test w8a early (new target 25, exact Newton with matrix passes), and sensorless: none of the stochastic
   Newton-metric variants tried here converged on them.

## 1. Per dataset: the winner, why it wins, what an Adam-type method must contain to match it

Figures: stored table, median passes to `1e-6` over the ten reporting seeds (k/10 when fewer than ten reach);
"pen." = the step penalty of uniform sampling at `b = 128` at the optimum, Euclidean / exact-Newton metric, and
"cond" = the Euclidean condition number on the gauge subspace at `W*` (Section 4). The data facts are numerical; the
sentence "decides" is a heuristic reading of the paired comparisons quoted with it (pairs of methods that differ by
one ingredient).

| dataset | winner (published) and the closest others | data at the optimum | what decides (evidence) | an Adam-type method must contain |
|---|---|---|---|---|
| mushrooms | `saga_muon` 18.5; `saga_muon_rr` 16.0; round one `wcs_polar_strat` 8.5; `table_adam` 26.5; `newton_exact` 11 + 10 m | binary features, row-norm max/mean 44; pen. 6.6 / 52; cond 135 | the sampling law and the scale-free step: for K = 2 the polar step is the normalized SAGA direction with a geometric step (derived: the gauge part of a 2 x d matrix has rank one); in the rank-32 metric the polar step goes 16.0 (permutation, `wp_saga_muon`) to 12.0 (`sys_q`) to 8.5 (`strat`, curvature-weighted) | curvature-weighted sampling in the metric of the step, a normalized (or sign-like) step with cooldown, a covariance or curvature metric |
| phishing | `sketchysaga_ssn` 17.0 (+0.38 m); `sketchysaga_nys` 20.5; `cov32_srg` 17.0; arm `cs_saga` 15.0; `newton_exact` 10 + 9 m | tame rows (3.1); pen. 1.24 / 15; cond 2.9e4 | a curvature metric: `saga` 46.0 -> `cov32_saga` 23.5 (metric) -> `cs_saga` 15.0 (metric + curvature sampling); Newton metric (SSN) 17.0; diagonal Adam 56.0 | a non-diagonal metric (covariance at least; the curvature-weighted Gram is exact for K = 2), curvature sampling |
| codrna | `sketchysaga_nys` and `_ssn` 4.5; `cs_saga` 5.5; `cov32_srg` 6.0; `cov_saga` 9.0; `table_adam` 12.5; `newton_exact` 7 + 6 m | d = 8, tame rows (2.6); pen. 1.05 / 2.9; cond 2.8e3 | the exact Newton metric at the current iterate with an automatic step near the Newton step, and no table-fill pass (Section 2: 99 % of SSN's 4.5 passes are updates; covariance metric 9.0 against Newton metric 4.5) | the curvature-weighted Gram refreshed every pass (exact here: cond 1), a step of order one in that metric without a long cooldown, the table started at zero or no fill pass |
| shuttle | `nus_saga` 75.0 (the only published method that reaches); `cov32_nus_m2` 28.5; `wcs_polar_strat` 86.5; `newton_exact` 96 + 609 m | 7 classes, rarest 6 rows; row-norm max/mean 367; per-sample curvature max/mean 2459; pen. 31.9 / 332; cond 1.7e4 | the sampling law: `saga` (uniform) reaches `1e-3` at 85.5 passes and `1e-6` never, `nus_saga` (half uniform, half proportional to the row norm) at 12 and 75 with a tuned step 7.4 times saga's (4.575 against 0.6152); with a rank-32 metric and the norms in the metric, 28.5. SketchySAGA's Newton metric with uniform sampling diverges or stalls (finding 3) | importance sampling by per-sample curvature (weights `1/(n p_i)`), a metric with the class structure (class blocks: cond 130 against 3.8e3 for the curvature Gram) |
| ijcnn1 | `sketchysaga_ssn` 5.5; `cs_saga` 6.0; `sketchysaga_nys` 6.5; `cov32_srg` 6.5; `saga` 10.0; `table_adam` 10.0; `newton_exact` 7 + 6 m | imbalance 10 / 90 %, rows 5.5; pen. 2.4 / 5.6; cond 48 | as codrna: Newton metric at the current iterate, automatic step, no fill pass | as codrna |
| protein | `cov_saga` 47.0 (7/10; the only SAGA-type method that reaches); `newton_cg_sub` 76.7; **`newton_exact` 9 + 24 m = 33 (new figure to beat, A5.3)** | d = 356 > sqrt(n) = 133; covariance ill-conditioned (eigenvalues 33.7 to 1.1e-4); pen. 1.36 / 48; cond 1.1e5 | a full-rank curvature metric: full covariance reaches, every rank-32 form fails (`cov32_saga`, `cs_saga`, `cov32_srg`), SketchySAGA's 133-row Hessian is rank-deficient and its damping cancels (finding 3); exact Newton 9 passes | a full-rank (d x d) metric with small damping; the curvature Gram gives cond 4.7 (covariance: 2.1e3 to 3.6e3) |
| w8a | `table_adam` 98.5 (6/10; the only published method that reaches); `table_adam_white` 100 (6/10); **`newton_exact` 13 + 12 m = 25 (new figure to beat, A5.3)** | binary features with rare ones (rows max/mean 200, q999/mean 51), imbalance 3 / 97 %; per-sample curvature max/mean 639; pen. 9.8 / 376; cond 3.4e5 (the worst) | two phases: importance sampling fixes the first (`nus_saga` reaches `1e-3` at 11.5 against 97 for `saga`), but no first-order or covariance-metric method reaches `1e-6`; the sign-like table-fed Adam does, at the end of the budget (its step moves every coordinate at the speed of the cooldown, whatever the gradient: heuristic); exact curvature does it in 13 passes | the curvature-weighted Gram (exact for K = 2: cond 1 against 3.4e5) refreshed along the path, importance sampling in that metric (pen. 376 -> 4.9) |
| seismic | `sketchysaga_ssn` 10.0 (+0.23 m); `sketchysaga_nys` 12.0; arm `wcs_linear_strat` 13.5; `cov_saga` 15.0; `cov32_srg` 15.0; `saga_muon` 16.0; `newton_exact` 9 + 24 m | rows 13.6; pen. 1.34 / 92; cond 1.1e5 | the Newton metric at the current iterate (SSN 10.0 against 15 to 16 for the covariance metrics) | the curvature Gram (cond 96) or class blocks (cond 2.0) |
| connect4 | `cov_saga` 10.0 and `cov_saga_box2` 10.0; arm `cs_saga` 8.0; `cov32_srg` 9.0; `saga` 10.5; `saga_muon` 11.0; `sketchysaga_ssn` 17.0; `newton_exact` 5 + 12 m | binary features, rows 33; pen. 2.6 / 50; cond 6.3e5 | weak: every method is between 8 and 13; curvature sampling gains 2 passes in the rank-32 metric (`cov32_saga` 10.0 -> `cs_saga` 8.0); SSN is hurt by its Newton-metric penalty (50) | curvature sampling; any non-diagonal metric |
| sensorless | none reaches `1e-6`. At `1e-3`: `cov32_nus_m2` 16, `nus_saga` 22, `table_adam_white` 44, `saga_muon` 47.5; `saga`, `cov_saga`, `cov32_saga`, SketchySAGA, L-BFGS, Newton-CG and `newton_exact` do not reach `1e-3` | 11 balanced classes; row-norm max/mean 1706; per-sample curvature max/mean 1686; pen. 87.7 / 458; cond 5.5e4 | importance sampling is what reaches `1e-3` (only the two methods with norm-proportional sampling do it within 22 passes); exact Newton is stuck in its damped phase (accepted steps 1/16 to 1/64 for 16 of its 18 iterations, gap 0.20 after 100 passes) | importance sampling in the metric (pen. 458 -> 4.3) and a class-structured metric (class blocks cond 238; curvature Gram 9.3e3; covariance 1.1e4 to 1.5e4): no method of the roster has both (open) |
| rcv1 (sparse) | `sketchysaga_nys` 9.0; `saga_muon_rr` 10.0; `sag_ls` 13.0; `saga_muon` 14.0; `saga` 14.0; `table_adam` 15.0 | sparse text, d = 47236 | only matrix-free forms run; a rank-10 Nystrom curvature sketch with an automatic step and the table at zero wins; the order of the samples gains 4 passes for the polar recipe (`saga_muon` 14.0 -> `saga_muon_rr` 10.0) | matrix-free second moment (diagonal or sketched), reshuffled order, no fill pass |
| realsim (sparse) | `sketchysaga_nys` 8.0; `saga_muon_rr` 10.0; `sag_ls` 13.0; `saga_muon` 14.0; `table_adam` 15.0 | sparse text, d = 20958 | as rcv1 | as rcv1 |
| news20 (sparse) | incomplete (4 of 21 cells, `v2_targets.md`): none of the four reaches `1e-6`; at `1e-3` `saga_muon_rr` 76, `lbfgs` 82 | sparse text, d = 62061, K = 20 | not diagnosed here (the dense diagnostics and `newton_exact` do not run on sparse data) | the matrix-free forms of rcv1; counts as "not better" until both sides are run (A4.3) |
| mnist | `sketchysaga_ssn` 14.0 (**with 5.6 matrix passes not added**, A4.3); `cov32_srg` 15.0; `saga_muon_rr` 17.0; `table_adam_white` 17.0; `cov_saga` 18.5; round one `wcs_polar_strat` 10.0 | pixels / 255, `lam n` = 6; covariance eigenvalues max/mean 340 (most anisotropic) | the whitening carries the gain (N3, reviewed: every whitened map 17 to 20); curvature sampling adds (`cov32_srg` 15.0, `wcs_polar_strat` 10.0) | a covariance or curvature metric plus curvature sampling; note that a method with matrix passes pays them here, SSN does not |

The paired evidence for the order of the samples (polar recipe, same box, iid against one permutation per pass):
reshuffling gains on rcv1 (14.0 -> 10.0), realsim (14.0 -> 10.0), mnist (20.0 -> 17.0), mushrooms (18.5 -> 16.0) and
loses on phishing (32.0 -> 35.0), codrna (12.0 -> 14.0), ijcnn1 (10.5 -> 11.0), seismic (16.0 -> 18.0), connect4
(11.0 -> 13.0) (stored table). So "random reshuffling gains over iid" holds on 4 of the 9 datasets where both reach,
the sparse text ones and MNIST among them; on the low-dimensional dense datasets it loses 0.5 to 2 passes. Heuristic
reading, not tested: with one permutation per pass every table entry is refreshed exactly once per pass (bounded
staleness), which matters where many coordinates are informed by few rows (rare words, rare pixels, rare binary
features); the same ablation in the rank-32 linear method is mixed as well (`cov32_saga` against `cov32_saga_rr`:
better on phishing and mnist, worse on mushrooms, codrna, ijcnn1, seismic, connect4).

## 2. SketchySAGA: where its passes go, and why it fails where it fails

**The loop** (`adam/bench/methods/sketchysaga_ssn.py`, read): table of residuals started at **zero** (no fill pass;
every method built on `core.saga_run` or `_wcs.py` pays one pass to fill its table at `W_0`); once per pass, at the
current iterate, a Hessian batch `S1` of `floor(sqrt(n))` rows gives `P = H_S1(W) + rho I` (SSN: the exact
subsampled Hessian of the `K d` variables, `K(K-1)/2` weighted Grams; NYS: its rank-10 Nystrom sketch, built from
Hessian-vector products charged as gradients), a second batch `S2` gives `lambda_P = lambda_max((H_S2 + lam I)
P^-1)` and the step `step_scale * max{1/(2(lam n + lambda_P)), 1/(3 lambda_P)}`; batches from one permutation per
pass; the regularizer is exact.

**codrna in 4.5 passes** (`work/codrna_split.py`, selected configurations of the stored cells, seed 10, one run
each; numerical): SSN reaches `1e-6` at 4.50 passes, of which **0.041 pass** are the gradients of the five Hessian
batches (plus 0.041 matrix pass) and **4.47 passes are 2078 SAGA updates**; `lambda_P` per refresh 1.47, 1.00, 1.06,
1.01, 1.42, i.e. steps 0.59 to 0.86 in the preconditioned metric (`step_scale` 2.59): the method is SAGA with a step
close to the Newton step in a nearly exact Newton metric (`b_H = 243` rows for `d = 8`, `K = 2`). The stored checkpoints
of seed 10 show the gap at 4e-4 after 1.5 passes, 2.3e-5 after 2.5, 8e-7 after 4.5 (a factor of about 20 to 30 per
pass). NYS on the same seed: 5.0 passes, of which 0.33 pass for its sketches and eigenvalue products (ten-seed median
4.5). **To match it**, an Adam-type method must (derived from these counts): reach `1e-6` in about 4.5 passes
counting everything, so with a fill pass it has 3.5 passes left; use a metric that is (nearly) the Newton metric
on codrna (the curvature-weighted Gram is exact for `K = 2`, Section 4) refreshed at the current iterate, take steps
of order one in it, and lose nothing to a cooldown in the first passes. Uniform sampling costs little on codrna
(penalty 2.9 in the Newton metric).

**Failures** (stored tuning records, `work/tuning_view.py`; ablations in the private copy):
- **shuttle**: uniform sampling in the Newton metric. Exact Hessian and exact `lambda_P` at every refresh (n rows
  each) diverge at `rho` 1e-3 and 1e-4 (finding 3); in the tuning every configuration with `rho = 6.25e-5`
  diverged or stalled above 0.05, `rho = 1e-3` diverges from `step_scale` 1.41 on, and the selection moves to large
  `rho` (selected 0.10 for SSN and 0.256 for NYS, against a centre of 1e-3; the extension and the refinement tried
  up to 0.65), where every configuration ends near 1e-3.
- **sensorless, w8a**: the same instability (pen. 458 and 376 in the Newton metric): the selected `step_scale` is
  0.088, the smallest value of the extended grid (the refinement tried 0.068 to 0.115), `rho = 0.016`; every
  reporting seed ends between 6e-4 and 7e-3 (w8a) and 2e-3 to 4e-3 (sensorless) after 100 passes. On w8a the
  Hessian batch (223 rows) is also smaller than `d = 300`. With the exact metric and curvature-proportional
  sampling both datasets first improve faster than with uniform batches and then blow up (finding 3 and the w8a
  bullet below; output `outputs/ssn_is_runs5.out` for sensorless).
- **protein**: rank deficiency. `b_H = 133 < d = 356`: `H_S1` has rank at most 266 in the 712-dimensional gauge
  space; in the complement `P^-1 = 1/rho`, so `lambda_P` is of order `|H_S2|/rho` and the step of order `rho`: the
  update in the complement is `rho`-free and the update in the sampled row space is of order `rho` (derived,
  heuristic level). Observed: the gap after 100 passes does not depend on `rho` over 6.25e-5 to 0.016 at any step
  scale, and improves with the step scale up to divergence (2.83 -> 4.5e-5, 5.66 diverges): first-order SAGA with
  a tuned step.
- **The stall rule of the tuning is not the cause** (numerical, seed 0, `run.py one` without the stall rule, 100
  passes): configurations that the rule had cut reach at best `1e-3` (shuttle (0.177, 0.016): `1e-3` at 99 passes;
  (0.354, 0.256): 73; w8a (0.354, 0.016): 35; sensorless (0.354, 0.016): not `1e-3`), never `1e-6`. The reporting
  seeds, which run without the stall rule, never reach `1e-6` either.
- **w8a with an exact metric** (`work/ssn_is.py`, seed 10, step 0.27 times the published one, `rho = 0.016`): with
  the metric and `lambda_P` exact and refreshed once per pass, the curvature-proportional law reaches a gap of 0.0099
  after 8 passes and then blows up (4.9 at 100 passes), the uniform law never goes below 0.23; with **eight
  refreshes per pass** (`work/ssn_is_runs4.sh`, budget raised to 600 total passes because each refresh costs 2 to 3
  passes here) the curvature-proportional law still diverges (gap 0.18 at 15 passes, 11 at 75, after only 2.8
  passes of batches) and the uniform law does not converge (gap 0.2 at 4 passes, 5.3 at 15, 1.4 at the end: 34.8
  passes of batches, 283 refreshes). At `rho = 1e-3` both laws diverge within 19 passes
  (`outputs/ssn_is_runs2.out`). So on w8a neither the sampling law nor the refresh period makes SAGA in the exact
  Newton metric converge at this step, whereas exact Newton accepts the unit step at every iteration (Section 3). Not
  tested: smaller steps, a table filled at `W_0` instead of zero (with the table at zero the first pass is plain
  importance-sampled SGD in a metric that amplifies the rare-feature directions by up to `1/rho`). Open.
- **Divergence** is part of the picture only at small `rho` or large steps (configurations of the tuning with at
  least one diverged seed, SSN / NYS: shuttle 7 of 34 / 5 of 34, w8a 6 of 34 / 8 of 34, sensorless 1 of 34 / 0 of
  30, protein 0 of 30 / 3 of 34). Selected NYS configurations: shuttle (0.354, 0.256), w8a (0.115, 6.25e-5),
  sensorless (0.229, 1e-3), protein (3.67, 1.55e-6, at the edge of the tried values).

## 3. Exact Newton (`newton_exact`), Amendment 4 A4.6 and Amendment 5 A5.3

**Method** (file `adam/dev2/diag_winners/newton_exact.py`, role `published`, no tuned hyperparameter, no default
track because it would repeat the tuned track; dense data only). Newton's method with the exact Hessian and a
backtracking line search: Boyd and Vandenberghe, *Convex Optimization* (CUP 2004; authors' PDF), Algorithm 9.5,
book page 487 (PDF page 501), and Algorithm 9.2, book page 464 (PDF page 478), both read on the rendered pages
(`t := 1; while f(x + t dx) > f(x) + alpha t grad f(x)^T dx, t := beta t`, `alpha` in (0, 0.5), `beta` in (0, 1)).
Constants `alpha = 1e-4`, `beta = 1/2` and the charging of the function values are those of `newton_cg.py`: one pass
for the gradient at `W_0`, one pass per trial of the line search (the residuals of the accepted trial give the next
gradient free). The Hessian is assembled from the `K(K-1)/2` weighted Gram matrices of its off-diagonal blocks on
all `n` rows (`prob.weighted_gram`, one matrix pass each, the diagonal blocks from the zero row sums, as
`sketchysaga_ssn.py` does on its batch), with the probabilities of the residuals already computed (free); Cholesky
solve. **Matrix passes per Newton iteration: `K(K-1)/2`** (1 for the binary datasets, 3 for protein, seismic,
connect4, 21 for shuttle, 55 for sensorless, 45 for MNIST): the protocol's charge of "a Hessian block on s samples"
(Section 4), the one SSN pays. Under the task's simpler reading "s/n matrix passes per Hessian" the multiclass sums
would be smaller (one matrix pass per iteration; given in brackets below).

**Figures** (registered procedure: `python3 adam/bench/drive.py submit --stage A --methods newton_exact ...` in the
private copy, jobs 1798 to 1807, `run.py tune` with ten reporting seeds; the method is deterministic and the ten runs
agree in passes, gaps, matrix passes and updates; numerical, development result):

| dataset | K | Newton iterations to `1e-6` | passes to `1e-6` | matrix passes | **sum (A5.3)** | [one matrix pass per Hessian] | passes to `1e-9` | sum to `1e-9` | best published at `1e-6` (passes) |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 2 | 10 | 11 | 10 | 21 | [21] | 12 | 23 | 18.5 `saga_muon` |
| phishing | 2 | 9 | 10 | 9 | 19 | [19] | 11 | 21 | 17.0 `sketchysaga_ssn` |
| codrna | 2 | 6 | 7 | 6 | 13 | [13] | 7 | 13 | 4.5 `sketchysaga_nys` |
| shuttle | 7 | 29 | 96 | 609 | 705 | [125] | 97 | 727 | 75.0 `nus_saga` |
| ijcnn1 | 2 | 6 | 7 | 6 | 13 | [13] | 8 | 15 | 5.5 `sketchysaga_ssn` |
| protein | 3 | 8 | 9 | 24 | **33** | [17] | 10 | 37 | 47.0 `cov_saga` (7/10) |
| w8a | 2 | 12 | 13 | 12 | **25** | [25] | 14 | 27 | 98.5 `table_adam` (6/10) |
| seismic | 3 | 8 | 9 | 24 | 33 | [17] | 10 | 37 | 10.0 `sketchysaga_ssn` |
| connect4 | 3 | 4 | 5 | 12 | 17 | [9] | 6 | 21 | 10.0 `cov_saga` |
| sensorless | 11 | - | not reached (gap 0.196 after 100 passes, 18 iterations, 990 matrix passes) | | fails | | | | none reaches |
| mnist | 10 | no result (job 1808: out of memory and time, see below) | | at least 45 per iteration | cannot be below 45 | | | | 14.0 `sketchysaga_ssn` |
| rcv1, realsim, news20 | 2, 2, 20 | not applicable (sparse; a `Kd x Kd` Hessian with d = 47236, 20958, 62061) | | | | | | | 9.0, 8.0, none of the 4 cells run |

**How it changes the figures to beat** (stage A, `1e-6`):
- **By the count of A5.3** (its passes plus matrix passes): the best published figure becomes **33 on protein**
  (was 47.0, `cov_saga`, 7/10) and **25 on w8a** (was 98.5, `table_adam`, 6/10); no other dataset changes
  (sensorless stays "none reaches"; MNIST cannot change: at least 45 matrix passes per iteration).
- **Passes alone** (the harsher reading A5.3 prints next to it): six targets fall: mushrooms 18.5 -> 11, phishing
  17.0 -> 10, protein 47.0 -> 9, w8a 98.5 -> 13, seismic 10.0 -> 9, connect4 10.0 -> 5 (MNIST unknown).
- **MNIST** (`K d = 7840`): the registered run (job 1808, 16 cores, the ten seeds in parallel, submitted at 19:53)
  did not finish: the log of the private copy reads "exit timeout, 5340 s" and "Detected 2 oom_kill events"
  (presumably the ten processes, each holding a `7840 x 7840` Hessian and its factor; not checked). No figure is
  reported. By the count of A5.3 it
  could not have changed the target anyway (45 matrix passes per Newton iteration against 14.0). One Hessian costs
  about 4.8 minutes on a workstation (45 weighted Grams at 6.1 s and a Cholesky factorization at 14 s,
  `work/time_gram.py`, one run, `outputs/time_gram.out`). Not rerun: a run with fewer parallel seeds would not
  have ended before the deadline of this note.
- The frozen round-one candidate `wcs_polar_strat` (better on mushrooms, 8.5 + 0.49 matrix pass, and MNIST, by the
  table of `v2_targets.md`) keeps mushrooms under both readings (9.0 < 11).
- At `1e-9`, `newton_exact` (sum) is below the best published on 5 of the 10 datasets run (mushrooms 23 against 42
  `lbfgs`, phishing 21 against 29.0 `sketchysaga_ssn`, and shuttle, protein, w8a where no published method reaches
  `1e-9`) (`dev_score.py`).

**Why it is fast where it is fast, slow where it is slow** (numerical): on the five binary datasets and on protein,
seismic, connect4 the passes equal one plus the number of iterations, so **the unit step was accepted at every
iteration** (derived from the counts); the gap falls by a factor 2 to 4 per iteration for the first 3 to 8
iterations, then quadratically. Under the task's simpler reading (one matrix pass per Hessian) the multiclass sums
are protein 17, seismic 17, connect4 9: connect4 (9 < 10.0) would join protein and w8a. With `work/newton_trace.py`
(one run each; output `outputs/codrna_split_and_newton_trace.out`): on shuttle the accepted step is 1/8 to 1/64 at
16 of its 30 iterations and 1/4 or 1/2 at 5 more, and the unit step is accepted from iteration 24 on (once 1/2);
each iteration costs `1 + log2(1/t)` passes and 21 matrix passes, and the gap is still 2.7e-3 after 21 iterations;
on sensorless the step is 1/16 to 1/64 at 16 of 18 iterations, with the gap still at 0.20. These are the two datasets with extreme
rows (row-norm max/mean 367 and 1706): a direction computed from the average Hessian changes the logits of the
outlying rows enough to break the quadratic model (heuristic reading; the largest logit change was not measured).

**Two published methods absent from the roster that would plausibly beat it** (named, not implemented; abstracts
read through the arXiv API, not the full papers):
1. Marteau-Ferey, Bach, Rudi, "Globally convergent Newton methods for ill-conditioned generalized self-concordant
   losses", arXiv:1907.01771: Newton steps along a sequence of problems with decreasing regularization, globally
   convergent with a linear factor "which scales only logarithmically with the condition number" (abstract),
   written for logistic and softmax regression. Reason: the damped phase is what makes exact Newton fail on
   sensorless and cost 96 passes on shuttle; a continuation in `lam` attacks exactly that phase.
2. Xu, Yang, Roosta-Khorasani, Re, Mahoney, "Sub-sampled Newton methods with non-uniform sampling",
   arXiv:1607.00559: the Hessian sampled by block norm squares or partial leverage scores, `O(d log d)` terms per
   iteration (abstract). Reason: Section 4 shows that leverage is the obstacle of uniformly sampled curvature here;
   with `O(d log d)` rows instead of `n` it would need far fewer matrix passes than exact Newton on protein and w8a,
   where exact Newton already wins on the A5.3 count.

## 4. Per-sample curvature and conditioning at the optimum (`leverage.py`, `diag_cond.py`, `diag_cond2.py`)

Computed at the reference iterate `W*` of each cell (`adam/results/bench/ref/<dataset>__scaled__main.npz`), exact
Hessian `H* = (1/n) sum_i D_i (x) x_i x_i^T + lam I`, `D_i = diag(p_i) - p_i p_i^T`. Per-sample curvature:
Euclidean `L_i = lambda_max(D_i) |x_i|^2`; in the Newton metric `L_i^H = lambda_max(H*^-1/2 (D_i (x) x_i x_i^T)
H*^-1/2)` (a leverage score times n). Step penalty of uniform b-minibatches: `(L + L_max/b)/L`, the large-n form of
the expected smoothness of b-nice sampling quoted in `saga.py` (Gower et al., arXiv:1901.09401, Prop. 3.8 (iv), read
by that file's checker, not reopened here); in the Newton metric `L = 1`, so the penalty is `1 + max_i L_i^H / b`.
With b independent draws from `p_i = 1/(2n) + L_i/(2 sum L)` the term `L_max` becomes at most `2 mean(L_i)`
(derived; the bound used by `nus_saga.py`'s default). Condition numbers: largest over smallest real part of the
eigenvalues of `G^T M^-1 H* G` on the gauge subspace (G an orthonormal basis), for a metric M. One point per dataset
(the optimum); the path to it is not analysed. MNIST not computed (`K d = 7840`). All numerical.

| dataset | max/mean of `L_i` | pen. uniform / IS (Euclid) | max `L_i^H` | mean `L_i^H` | pen. uniform / IS (Newton metric) | cond Euclid | Adam `diag(F)^1/2` | curvature diagonal | covariance, delta = mean eig. / 1 % | curvature Gram `I (x) Sigma_kappa` | class blocks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 179 | 6.6 / 1.06 | 6524 | 55 | 52 / 1.9 | 135 | 275 | 158 | 34 / 197 | 1 | 2.0 |
| phishing | 15 | 1.24 / 1.03 | 1825 | 39 | 15 / 1.6 | 2.9e4 | 2.9e4 | 2.9e4 | 1.5e3 / 346 | 1 | 2.0 |
| codrna | 6.6 | 1.05 / 1.02 | 243 | 7.9 | 2.9 / 1.1 | 2.8e3 | 2.8e3 | 2.9e3 | 333 / 9.5 | 1 | 1.05 |
| shuttle | 2459 | 31.9 / 1.03 | 4.2e4 | 20 | 332 / 1.3 | 1.7e4 | 1.4e4 | 1.6e4 | 6.5e3 / 1.1e4 | 3.8e3 | 130 |
| ijcnn1 | 23 | 2.4 / 1.12 | 583 | 22 | 5.6 / 1.3 | 48 | 44 | 42 | 25 / 18 | 1 | 1.0 |
| protein | 3.5 | 1.36 / 1.2 | 6000 | 514 | 48 / 9.0 | 1.1e5 | 1.0e5 | 9.9e4 | 3.6e3 / 2.1e3 | 4.7 | 2.0 |
| w8a | 639 | 9.8 / 1.03 | 4.8e4 | 252 | 376 / 4.9 | 3.4e5 | 4.8e5 | 3.9e5 | 3.9e4 / 4.0e4 | 1 | 2.0 |
| seismic | 14 | 1.34 / 1.05 | 1.2e4 | 81 | 92 / 2.3 | 1.1e5 | 1.6e5 | 3.7e5 | 2.1e4 / 1.3e3 | 96 | 2.0 |
| connect4 | 60 | 2.6 / 1.05 | 6313 | 108 | 50 / 2.7 | 6.3e5 | 6.6e5 | 6.8e5 | 1.6e4 / 267 | 7.5 | 1.9 |
| sensorless | 1686 | 87.7 / 1.10 | 5.8e4 | 211 | 458 / 4.3 | 5.5e4 | 6.5e4 | 8.8e4 | 1.1e4 / 1.5e4 | 9.3e3 | 238 |

Readings (heuristic unless marked):
- The datasets where SketchySAGA wins (codrna, ijcnn1, phishing) have the three smallest Newton-metric penalties
  (2.9, 5.6, 15); the datasets where it fails (shuttle, w8a, sensorless) the three largest (332, 376, 458); protein
  (48) fails for the rank reason of Section 2; seismic (92) is the exception (SSN wins at 10.0 with a damped metric,
  `rho = 0.016` against `lam = 1.3e-5`, which caps the per-sample curvature in the metric; not measured).
- The same split shows in the **tuned step multiplier of SSN** (stored selections; the published rule is 1): 2.59
  (codrna), 1.83 (ijcnn1), 1.30 (phishing), 1.41 (seismic), 1.54 (MNIST), where it is the best published method;
  0.77 (mushrooms, 5/10), 0.115 (connect4, 17.0 passes), 0.27 (shuttle), 0.088 (w8a), 0.088 (sensorless), where it
  loses or fails; protein 3.67 (rank deficiency, a different mechanism). The tuning shrinks the published step by
  up to 11 times exactly where the per-sample curvature in the metric is heterogeneous.
- The only published method that reaches on shuttle and the only methods that reach `1e-3` on sensorless within 22
  passes sample in proportion to the row norm: the two datasets with the largest Euclidean penalties (31.9, 87.7).
- For `K = 2` the curvature-weighted Gram is the Newton metric (derived: `D_i = p(1-p) [[1,-1],[-1,1]]` and
  `kappa_i = 2 p(1-p)`), hence the 1's. It needs one weighted Gram per refresh (one matrix pass on all rows, or s/n
  on a sample) and a `d x d` factorization; for `K > 2` the class blocks need K Grams.
- A diagonal metric changes the conditioning by a factor 0.8 to 8.7 (mostly about 1) because the scaled track has
  already divided every feature by its root mean square: what is left is correlation between features (covariance)
  and the variation of the class curvature across samples (curvature Gram), neither of which a diagonal sees. This
  agrees with N3 (reviewed: "the whitening carries the gain") and with T4's Corollary nfl on frozen diagonal
  metrics.

**Why `table_adam` is the only published method that reaches on w8a** (stored seed 10 of each cell; numerical):
between 20 and 80 passes the logarithm of its gap falls by 0.10, 0.11, 0.16 per pass (successive 20-pass
windows), the last value equal to `2 ln q = -0.156` for its cooldown `q = 0.925`: its tail follows the cooldown, as
T4's floor of order `eta^2` along a geometric cooldown predicts (T4, reviewed: Theorem adam, "medium"); then it
flattens (-0.03 per pass from 80 to 100, and only 6 of 10 seeds reach). That rate does not depend on the
conditioning (3.4e5 at `W*`, the worst of the table), whereas the first-order methods slow down: `nus_saga` -0.056,
-0.036, -0.028, -0.025 per pass, `saga_muon` (normalized step, same `q`) -0.02 to -0.07. A fixed diagonal metric
does not explain it (Adam's diagonal at `W*` makes the condition number worse, 4.8e5): the sign-like map moves every
coordinate at the speed of the cooldown whatever its gradient (heuristic). `table_adam_white` behaves the same
(slopes -0.06 to -0.11 against `2 ln q = -0.123`, 100 passes, 6/10).

## 5. What was not checked

- MNIST for `newton_exact`: the registered run ran out of memory and time (Section 3); passes alone are unknown
  there.
- The per-sample curvature and the condition numbers are computed at the optimum only, never along the path; the
  step penalty uses a large-n bound of the expected smoothness, not a measured stability limit.
- The ablation that clears the Hessian batch and `lambda_P` of SketchySAGA (`work/sketchy_diag.py`) was run on
  shuttle only, the sampling-law ablation (`work/ssn_is.py`) on shuttle, w8a and sensorless (sensorless with a
  budget of 25 passes; seed 10, one run per setting in both ablations); the protein mechanism (rank deficiency) is
  an argument plus the insensitivity to `rho` in the tuning record, not an ablation with `b_H >= d`. In
  `ssn_is.py` the step multiplier was tried at 0.1, 0.27 and 1.0 (shuttle) and 0.27 (w8a, sensorless) only; why
  the curvature law first helps and then blows up on w8a and sensorless (stale metric between refreshes, the table
  at zero, or a step still too long) was not tested.
- The heuristic reading of the reshuffling results (bounded staleness) was not tested.
- No Adam-type method was run: the recommendations of finding 6 are inferences, not measurements.
- Seconds: not compared (the loop seconds of `newton_exact` in the pool are 0.06 s to 33.8 s per run; on MNIST one
  Hessian takes about 4.8 minutes).
- The two methods named in Section 3 were read in their abstracts only.
- Stage B (`lam = 1e-2/n`) was not looked at.

Last update: 23 Dec 2026, 21:30. No job of this agent is running or queued (jobs 1798 to 1808 ended; 1808, MNIST,
without a result). Files of this note: `adam/dev2/diag_winners/newton_exact.py` (method),
`adam/dev2/diag_winners/scripts/` (diagnostic scripts, run from the root of a private copy),
`adam/dev2/diag_winners/outputs/` (their printed outputs).
