# Second round, diagnosis "oracle": how far each lever can go (agent diag_oracle, 23 Dec 2026)

Status of everything below: **development results** (Amendment 4, A4.2) on the stage A setting (scaled track,
`lam = 1/n`, `b = 128`). The oracle runs use a metric computed from the stored solution `W_ref` and the data, **not
charged** (an oracle that no legal method can afford). This note is written while the runs go on; the sections are
dated. Scripts: `adam/dev2/diag_oracle/` (copies of the files of the private copy; paths below are relative to the
root of the private copy, where `work/` holds the scripts and `adam/bench/methods/` the oracle method files).

## 0. Top findings so far (19:58; read this first)

1. **The tail of `table_adam` is set by its cooldown, not by the problem** (numerical, stored ten-seed curves; the
   rate is a heuristic floor argument). A sign-like step of length about `lr_0 q^passes` per coordinate keeps the
   iterate at a distance of order `lr_t` once it is near the solution, so the gap then falls at best like
   `q^(2 passes)`: `ln(10) / (2 ln(1/q))` passes per decade. The measured passes per decade between `1e-3` and `1e-6`
   agree with it (codrna 2.8 measured / 3.2 floor, ijcnn1 1.7 / 1.3, connect4 3.8 / 4.2, mnist 4.3 / 4.2, rcv1 and
   realsim 2.5 / 3.2, seismic 16.5 / 18.8, w8a 19.8 / 14.8, phishing 16.0 / 23.8; mushrooms 5.8 / 18.8 between
   1e-3 and 1e-6 but 20 per decade from 1e-6 to 1e-9). On the hard datasets the tuning picks `q` between 0.925 and
   0.9625 (a faster cooldown freezes the iterate before the solution), hence 15 to 30 passes per decade.
2. **In the tail, `v` is the noise level of the SAGA estimator, not a curvature** (numerical, instrumented runs of
   `table_adam` at its selected configuration, seed 0, phishing, seismic, shuttle). `sqrt(v)` is 0.3 to 3.7 times
   the standard deviation of the SAGA estimator and 1 to 10 times `|grad F|`, coordinate by coordinate (medians); it
   shrinks with the distance to the solution (`sqrt(v)` over the square root of the per-sample second moment at the
   current point: 0.09 at 2 passes, 2e-4 at 55 passes on phishing; 0.08 to 5e-5 on seismic). With `beta1 = beta2`,
   `|m| / sqrt(v)` stays at 0.1 to 0.6: the step is a normalized (sign-like) step of length 0.1 to 0.6 `lr_t` per
   coordinate whatever the distance, so it converges only as fast as `lr_t` decreases.
3. **No diagonal metric fixes the conditioning** (derived from `W_ref`, exact Hessian, gauge subspace): the
   condition number at `W_ref` through Adam's diagonal `sqrt(v_ref)` (`v_ref` = second moment of the per-sample
   gradients at `W_ref`) is 0.80 to 2.04 times the condition number with no metric on the 10 dense datasets; through
   the diagonal of the Hessian 0.88 to 1.58 times, except seismic (3.3 times worse); through `v_ref` without the
   square root 0.80 to 1.47 times on five datasets and 2.9 (seismic), 54 (mushrooms), 96 (protein), 229
   (sensorless) and 650 000 (w8a) times worse on the other five. The ill-conditioning sits in the feature covariance
   and in the coupling of the classes, which a diagonal cannot see.
4. **Oracle SAGA with the exact Hessian at `W_ref` as metric, normalized step on a geometric cooldown**
   (`orc_nrm_href`; ten-seed medians of the registered tuning, oracle metric not charged): protein 15.0 (target
   47.0), w8a 24.0 (98.5), sensorless 16.5 with 8/10 seeds (no published method reaches), shuttle 15.0 (75.0),
   phishing 13.5 (17.0), but seismic 13.0 (10.0). Better than the target on 5 of these 6 datasets. The same metric
   with a constant linear step fails on w8a (0/10) and needs 83.5 on sensorless and 29.5 on shuttle: far from the
   solution the Hessian at `W_ref` is the wrong metric and the per-sample curvature in it is heavy-tailed, so a
   normalized step (the form Adam already has) is what makes the good metric usable. On seismic the metric is not
   the limit: every oracle metric gives 12.5 to 16.0, and the target (`sketchysaga_ssn`, 10.2) wins in the first
   three decades (1e-3 at 4.6 passes against 6.5 to 8.0).
5. **Diagonal oracle metrics fail** (Adam's `sqrt(v_ref)` and the diagonal of `H_ref`, linear step, ten seeds):
   0/10 on phishing, shuttle, w8a, sensorless and protein (`sqrt(v_ref)`), 16.0 on seismic.
6. **A Hessian taken at a point where the gap is about 1e-3 is as good a metric as the Hessian at the solution**
   (derived, Section 6): the exact Hessian at `0.9 W_ref` (gap 1.6e-4 to 5.5e-3 there) conditions `H_ref` to 1.2 to
   2.4 on the 10 dense datasets. Uniform subsampling of the Hessian fails on the saturated datasets (n/4 samples:
   condition number 2.5e3 on shuttle, 3.5e3 on w8a, 1.6e4 on sensorless) while sampling by the curvature
   `tr(C_i) |x_i|^2` (half uniform) works on 8 of 10 with n/16 samples (condition 1.2 to 25; w8a 433, sensorless 139).
   Oracle runs with these approximations: running (Section 4).

## 1. What was run (commands, seeds, kinds)

- (a) `python3 work/anatomy.py <repository root>`: stored stage A cells, ten reporting seeds (10 to 19), median over
  the seeds of the passes at which the gap first reaches each decade (matrix passes added; kind: ten-seed medians
  of the registered procedure, stored). Output `work/anatomy.txt`.
- (a) `python3 work/tail_v.py <dataset> <lr> <q> 0 <passes>`: one run of `table_adam`'s arithmetic at the stored
  selected configuration, seed 0, with diagnostics computed at every pass (not charged). Kind: one run.
- (b), (d), (e) `python3 work/oracle_lib.py <dataset>`: Hessian at `W_ref` and at `W = 0`, twelve metrics,
  condition numbers on the gauge subspace, per-sample curvature bounds, effective iterations. Kind: derived (exact
  linear algebra at the stored `W_ref`). Output `work/metrics/<dataset>.json` and `.npz` (the step operators).
- (c) oracle method files `adam/bench/methods/orc_<form>_<metric>[_nus].py` of the private copy (engine `_orc.py`),
  run through the registered procedure by the driver of the private copy (`drive.py submit --stage A --methods ...`:
  24 configurations on the tuning seeds 0 and 1, then the selected one on the reporting seeds 10 to 19), scored by
  `python3 adam/tools/dev_score.py --methods ...`. Kind: ten-seed medians of the registered procedure, oracle.


## 2. (a) Anatomy of the tail of `table_adam` and `table_adam_white`

**Passes per decade.** Median over the ten reporting seeds of the passes (matrix passes added) at which the gap first
reaches `1e-3` and `1e-6`, and the passes per decade between them; "cool" is the floor `ln(10) / (2 ln(1/q))` of a
cooldown `q`: a normalized or sign-like step of length `lr_t = lr_0 q^passes` keeps the iterate oscillating at a
distance of order `lr_t` once it is near the solution, so the gap can then fall only as fast as `lr_t^2`
(heuristic: exact up to constants for the deterministic normalized step on a quadratic; before the iterate reaches
that floor it may go faster). Kind: ten-seed medians of the stored registered cells; command
`python3 work/anatomy.py <repository root>` (full output with every decade: `work/anatomy.txt`, copied under
`adam/dev2/diag_oracle/`).

| dataset | `table_adam` 1e-3 / 1e-6 (per decade; cool) | `table_adam_white` 1e-3 / 1e-6 (per decade; cool) | target method 1e-3 / 1e-6 (per decade) |
|---|---|---|---|
| protein | 12.5 / fails (gap 4.0e-5 at 100) ; q 0.9625: cool 30.1 | 53.0 / fails ; cool 14.8 | `cov_saga` 10.0 / 48.0 (12.7) |
| w8a | 39.0 / 98.5 (19.8; cool 14.8) | 14.5 / 101 (28.8; cool 18.8) | (`table_adam` is the target) |
| sensorless | 68.5 / fails (gap 7.7e-4) ; cool 14.8 | 45.0 / fails ; cool 18.8 | none reaches |
| shuttle | 29.5 / fails (gap 5.7e-6) ; cool 7.1 | 25.5 / fails ; cool 38.1 | `nus_saga` 12.0 / 75.0 (21.0) |
| seismic | 14.0 / 63.5 (16.5; cool 18.8) | 8.5 / 34.0 (8.5; cool 9.1) | `sketchysaga_ssn` 4.6 / 10.2 (1.9) |
| phishing | 8.0 / 56.0 (16.0; cool 23.8) | 8.0 / 45.0 (12.3; cool 11.6) | `sketchysaga_ssn` 6.9 / 17.3 (3.5) |
| codrna | 4.0 / 12.5 (2.8; cool 3.2) | 5.3 / 12.0 (2.3; cool 2.4) | `sketchysaga_nys` 1.5 / 4.5 (1.0) |
| ijcnn1 | 5.0 / 10.0 (1.7; cool 1.3) | 5.0 / 11.0 (2.0; cool 2.4) | `sketchysaga_ssn` 2.5 / 5.6 (1.0) |
| connect4 | 7.0 / 18.5 (3.8; cool 4.2) | 5.0 / 12.0 (2.3; cool 2.4) | `cov_saga` 4.5 / 11.0 (2.2) |
| mushrooms | 9.0 / 26.5 (5.8; cool 18.8) | 11.0 / 30.0 (6.3; cool 11.6) | `saga_muon` 9.0 / 18.5 (3.2) |
| mnist | 9.0 / 22.0 (4.3; cool 4.2) | 8.0 / 18.0 (3.3; cool 3.2) | `sketchysaga_ssn` 7.7 / 19.2 (3.8) |
| rcv1 | 7.5 / 15.0 (2.5; cool 3.2) | cannot run | `sketchysaga_nys` 4.0 / 9.0 (1.7) |
| realsim | 7.5 / 15.0 (2.5; cool 3.2) | cannot run | `sketchysaga_nys` 3.0 / 8.0 (1.7) |

(The table's figures to `1e-6` can differ by half a pass from the stored summary because of the matrix passes added
and of the median over ten seeds with failures counted as infinite.)

Reading. (i) `table_adam` reaches `1e-3` in 1.0 to 3.0 times the passes of the target method on the 11 datasets
that have a target method other than itself (largest ratios: seismic 3.0, codrna 2.7, realsim 2.5, shuttle 2.5;
on w8a it needs 39.0 passes where `nus_saga` needs 11.5): the first phase costs something but is not the main loss.
(ii) Between `1e-3` and `1e-6` its passes per decade are 1.1 to 8.7 times those of the target method on the 9
datasets where both reach `1e-6` (seismic 8.7, phishing 4.6, codrna 2.8), and on 9 of the 10 datasets where it
reaches `1e-6` they lie within a factor 1.5 of the cooldown bound (the exception, mushrooms, 5.8 against 18.8, takes
60 passes, 20 per decade, for the next three decades). Status: numerical (stored curves) for the figures,
heuristic for the floor.

**The selected configuration and the cooldown.** No selected configuration of `table_adam` sits at an edge of the
values tried (stored flag `selected_at_edge_of_tried_values`), but the `q` box was extended on every dataset but
three (extension of 4 to 10 configurations), towards slower cooldowns on the hard datasets. The tuning records
(best passes to `1e-6` on the tuning seeds 0 and 1 per value of `q`, any `lr`) show `q` as the binding parameter:
protein: no `q` reaches, final gaps 3.2e-4 (q 0.7), 1.8e-4 (0.85), 5.7e-5 (0.925), 4.0e-5 (0.9625 and 0.9702);
sensorless: no `q` reaches, best gap 1.3e-3 (0.925), 0.12 at 0.7; w8a: reaches only at 0.925 (90 passes), gaps
1.9e-6 at 0.9055 and 1.6e-6 at 0.9405; seismic 79.5 / 64.5 / 63.5 / 65.0 passes at q = 0.9055 / 0.925 / 0.9405 /
0.9625 and gap 2.1e-4 at 0.85; phishing 60.0 / 58.0 / 59.5 / 65.0 at 0.925 to 0.9702; mushrooms 24.5 / 24.5 / 23.0
at 0.9055 to 0.9405 and gap 1.9e-6 at 0.9625. A fast cooldown freezes the iterate before the solution, a slow one
pays its own bound. Kind: tuning-seed figures of the stored cells (seeds 0 and 1).

**What `v` is in the tail and which metric the step uses** (one run each, seed 0, `table_adam` at its stored
selection, diagnostics not charged; `python3 work/tail_v.py <dataset> <lr> <q> 0 <passes>`, outputs
`work/tail/<dataset>_table_adam_s0.json`):

| dataset, pass | gap | median `sqrt(v)/sigma_SAGA` | median `sqrt(v)/abs(grad F)` | median `sqrt(v)/sqrt(v_tab)` | median `abs(m)/sqrt(v)` | Spearman(`v`, diag H) |
|---|---|---|---|---|---|---|
| phishing, 2 | 0.16 | 0.99 | 7.2 | 0.090 | 0.33 | -0.20 |
| phishing, 10 | 2.5e-4 | 1.42 | 0.97 | 5.1e-3 | 0.12 | 0.76 |
| phishing, 30 | 6.2e-6 | 2.5 | 1.27 | 1.0e-3 | 0.38 | 0.76 |
| phishing, 55 | 9.9e-7 | 1.77 | 3.05 | 1.9e-4 | 0.19 | 0.71 |
| seismic, 2 | 0.16 | 0.92 | 14.3 | 0.085 | 0.35 | 0.30 |
| seismic, 20 | 6.6e-5 | 2.7 | 2.06 | 4.8e-4 | 0.45 | -0.02 |
| seismic, 50 | 3.4e-6 | 2.96 | 1.00 | 4.6e-5 | 0.24 | 0.25 |
| shuttle, 2 | 0.028 | 1.11 | 2.22 | 0.16 | 0.35 | 0.82 |
| shuttle, 30 | 1.1e-3 | 0.83 | 2.59 | 6.2e-3 | 0.34 | 0.35 |
| shuttle, 50 | 3.8e-5 | 0.33 | 1.04 | 2.1e-4 | 0.63 | 0.61 |

`sigma_SAGA`: standard deviation, coordinate by coordinate, of the SAGA estimator at the current table and iterate
(20 batches); `v_tab`: second moment of the per-sample gradients at the current point (what a second moment read off
the table would give). Reading: `sqrt(v)` follows the noise of the estimator and the gradient, both of which vanish
at the solution; relative to the per-sample second moment it falls by 2.7 to 3.3 decades over the run. The step
`lr_t m / sqrt(v)` therefore keeps a length of 0.1 to 0.6 `lr_t` per coordinate whatever the distance: in the tail
the step is a normalized step, and the metric it uses is `diag(abs(omega))` averaged over about three updates
(`beta = 0.7`), a scale that tracks the error itself. Only the ordering of the coordinates in `v` partly follows the
curvature (Spearman 0.6 to 0.8 at some checkpoints, near 0 at others). Status: numerical, one seed per dataset.

**Consequence for a design** (derived from the above, not measured as such): with `beta1 = beta2` and `eps = 0`, the
step cannot become linear in the error, so a linear rate needs either a `V` whose scale does not vanish at the
solution (for instance the second moment read off the table, `v_tab`, which converges to a positive limit) or a
step that leaves the sign-like regime near the solution (clipping of the normalized step). Section 4 measures how far
each can go with the right metric; Section 3 shows that the diagonal metric `v_tab` itself is not the right metric.

## 3. (b) Is the metric the limit? Conditioning at `W_ref` through twelve metrics

Everything in this section is **derived** from the stored `W_ref` and the data by exact linear algebra on the gauge
subspace (dimension `(K-1) d`; softmax is invariant to `W + 1 v^T` and every iterate stays in that subspace):
`python3 work/oracle_lib.py <dataset>`, output `work/metrics/<dataset>.json`. MNIST (Hessian of size 7840) and the
sparse datasets (rcv1, realsim) are not in these tables (not computed: too large for a dense Hessian on one core
in the time available).

Metrics (each given by its inverse on the full space, then restricted to the gauge subspace): `eye` no metric;
`adam_sqrt` diagonal `sqrt(v_ref)`, `v_ref` the mean of the squared per-sample gradients `(r_i x_i^T + lam W)^2` at
`W_ref` (Adam's `v` at the solution, as a second moment read off a table would give it); `adam_v` the same without
the square root (diagonal of the empirical Fisher); `hdiag` diagonal of `H_ref`; `cov32` `I (x) (V_32 diag(h) V_32^T
+ delta I)`, exact top-32 eigenpairs of `Sigma = X^T X / n` and `delta` the value selected by the stored tuning of
`cov32_saga`; `covfull` `I (x) (Sigma + delta I)` with `delta` selected by the stored tuning of `cov_saga`; `kron`
`A_ref (x) Sigma + lam I`, `A_ref` the mean of `C_i = diag(p_i) - p_i p_i^T` at `W_ref`; `h0` the exact Hessian at
`W = 0`, `C_K (x) Sigma + lam I` with `C_K = (I - 11^T/K)/K` (on the gauge subspace: `covfull` with `delta = K lam`);
`href` the exact Hessian at `W_ref`; `lr32d`, `lr64d` the top 32 or 64 eigenpairs of `H_ref` plus the diagonal of the
rest (clipped at `lam`); `lr32rho` the top 32 eigenpairs plus `rho I`, `rho` the 33rd eigenvalue (Nystrom form).

Table B1: condition number on the gauge subspace of the Hessian at W_ref seen through each metric (href = 1 by definition)
| dataset | eye | adam_sqrt | adam_v | hdiag | cov32 | covfull | kron | h0 | lr32d | lr64d | lr32rho |
|---|---|---|---|---|---|---|---|---|---|---|---|
| protein | 1.1e5 | 1.0e5 | 1.1e7 | 9.9e4 | 4.28e+03 | 2.08e+03 | 1.94e+03 | 2.11e+03 | 7.35e+03 | 6.82e+03 | 4.3e+03 |
| w8a | 3.4e5 | 4.8e5 | 2.2e11 | 3.9e5 | 6.8e4 | 1.0e5 | 4.0e4 | 7.0e4 | 570 | 57.8 | 2.06e+03 |
| sensorless | 5.6e4 | 6.5e4 | 1.3e7 | 8.8e4 | 4.8e4 | 2.1e4 | 1.5e5 | 1.9e4 | 1.6e4 | 3.25e+03 | 2.61e+03 |
| shuttle | 1.7e4 | 1.4e4 | 1.4e4 | 1.6e4 | 6.76e+03 | 6.77e+03 | 1.4e4 | 1.1e4 | 3.85 | 2 | 3.64 |
| seismic | 1.1e5 | 1.6e5 | 3.3e5 | 3.7e5 | 2.9e4 | 2.1e4 | 1.06e+03 | 1.28e+03 | 1.81e+03 | 139 | 1.95e+03 |
| phishing | 2.9e4 | 2.9e4 | 4.3e4 | 2.9e4 | 2.95e+03 | 1.45e+03 | 350 | 800 | 205 | 1.86 | 188 |
| codrna | 2.84e+03 | 2.78e+03 | 2.72e+03 | 2.86e+03 | 143 | 17.8 | 8.09 | 8.08 | 1.05 | 1.05 | 1 |
| ijcnn1 | 47.9 | 43.5 | 41 | 42.1 | 20.6 | 19.5 | 18.1 | 18.1 | 1 | 1 | 1 |
| connect4 | 6.3e5 | 6.5e5 | 6.9e5 | 6.8e5 | 2.5e4 | 1.6e4 | 15.3 | 15.4 | 2.9e4 | 1.9e4 | 2.0e4 |
| mushrooms | 135 | 276 | 7.26e+03 | 158 | 108 | 33.8 | 66.2 | 4.04e+03 | 5.44 | 2.88 | 4.47 |

Table B2: iterations of preconditioned gradient descent at step 1/L on the quadratic model at W_ref, from W = 0, to the relative gap 1e-6 (href: 1)
| dataset | eye | adam_sqrt | adam_v | hdiag | cov32 | covfull | kron | h0 | lr32d | lr64d | lr32rho |
|---|---|---|---|---|---|---|---|---|---|---|---|
| protein | 2.9e5 | 2.8e5 | 3.0e7 | 2.7e5 | 1.1e4 | 3.15e+03 | 4e+03 | 3.25e+03 | 2.0e4 | 1.8e4 | 1.1e4 |
| w8a | 3.1e5 | 1.3e5 | 4.4e10 | 8.0e4 | 2.2e5 | 2.4e5 | 1.9e5 | 3.4e5 | 1.87e+03 | 111 | 1.85e+03 |
| sensorless | 2.2e5 | 2.0e5 | 3.5e7 | 2.3e5 | 1.9e5 | 7.3e4 | 5.7e5 | 7.7e4 | 2.9e4 | 6.28e+03 | 1.0e4 |
| shuttle | 6.5e4 | 5.2e4 | 5.0e4 | 5.8e4 | 2.2e4 | 2.2e4 | 7.8e4 | 3.9e4 | 19 | 6 | 12 |
| seismic | 3.6e4 | 2.3e4 | 2.0e4 | 1.8e4 | 1.1e4 | 1.2e4 | 5.82e+03 | 7.13e+03 | 2.54e+03 | 146 | 623 |
| phishing | 1.8e4 | 8.1e4 | 1.4e5 | 9.2e4 | 2.67e+03 | 1.97e+03 | 1.84e+03 | 4.2e+03 | 721 | 3 | 110 |
| codrna | 1.3e4 | 1.3e4 | 1.2e4 | 1.3e4 | 658 | 100 | 53 | 53 | 2 | 2 | 1 |
| ijcnn1 | 272 | 250 | 239 | 236 | 129 | 123 | 117 | 117 | 2 | 2 | 1 |
| connect4 | 1.75e+03 | 1.7e+03 | 4.0e5 | 2.8e5 | 76 | 70 | 79 | 64 | 1.1e4 | 7.46e+03 | 54 |
| mushrooms | 225 | 1.15e+03 | 3.2e4 | 551 | 167 | 183 | 345 | 2.1e4 | 26 | 12 | 6 |

Table B2 weighs the spectrum by the components of `W_ref` (the iterations a full-gradient method in that metric would
need on the quadratic model at `W_ref`): it is a better guide than the condition number, whose worst directions may
carry almost none of the gap. It is a heuristic as a predictor of passes (the oracle runs of Section 4 are the
measurement): for instance `covfull` needs 70 iterations on connect4 and `cov_saga` reaches `1e-6` there in 11
passes, while Table B1 gives it 1.6e4.

Properties of the problems at `W_ref` (derived):

| dataset | n | d | K | lam | min class freq | p_max > 0.99 | mean tr C_i / tr C(0) | lambda_min(H_ref)/lam | lambda_max H(0) / lambda_max H_ref | features < 1 % non-zero | |W_ref|_F |
|---|---|---|---|---|---|---|---|---|---|---|---|
| protein | 17766 | 356 | 3 | 5.63e-05 | 0.23 | 0.02 | 0.618 | 1.33 | 1.34 | 2 | 2.56 |
| w8a | 49749 | 300 | 2 | 2.01e-05 | 0.03 | 0.75 | 0.145 | 1 | 1.88 | 134 | 4.99 |
| sensorless | 58509 | 48 | 11 | 1.71e-05 | 0.091 | 0.30 | 0.196 | 1 | 1.77 | 0 | 56.7 |
| shuttle | 43500 | 9 | 7 | 2.30e-05 | 0.00014 | 0.61 | 0.0854 | 1 | 2.26 | 0 | 26.4 |
| seismic | 78823 | 50 | 3 | 1.27e-05 | 0.23 | 0.18 | 0.59 | 1 | 1.13 | 0 | 9.1 |
| phishing | 11055 | 68 | 2 | 9.05e-05 | 0.44 | 0.57 | 0.17 | 1 | 5.66 | 0 | 3.28 |
| codrna | 59535 | 8 | 2 | 1.68e-05 | 0.33 | 0.38 | 0.234 | 18.5 | 4.31 | 0 | 18.8 |
| ijcnn1 | 49990 | 22 | 2 | 2.00e-05 | 0.097 | 0.35 | 0.21 | 286 | 4.58 | 0 | 3.26 |
| connect4 | 67557 | 126 | 3 | 1.48e-05 | 0.095 | 0.02 | 0.506 | 1 | 1.51 | 20 | 2.09 |
| mushrooms | 8124 | 112 | 2 | 1.23e-04 | 0.48 | 1.00 | 0.0013 | 1 | 632 | 23 | 4.16 |


(`p_max > 0.99`: fraction of samples whose largest class probability at `W_ref` exceeds 0.99; `tr C_i`: trace of the
curvature factor of sample `i`, relative to its value at `W = 0`; the last but one column counts features non-zero
in fewer than 1 % of the rows.)

Reading (derived; the readings about runs are checked in Section 4):
- **Diagonal metrics are not the lever** (finding 3 of Section 0). The best a diagonal does is 0.8 times the
  condition number with no metric (shuttle); on mushrooms and seismic the diagonal of the Hessian or Adam's
  diagonal makes it 1.2 to 3.3 times worse; in Table B2 `adam_sqrt` needs 2.3 times fewer iterations than no
  metric on w8a, 1.6 on seismic, 1.25 on shuttle, 1.03 to 1.1 on protein, sensorless, ijcnn1, connect4 and codrna,
  and 4.6 times more on phishing and 5.1 times more on mushrooms.
- **The feature covariance is the first lever on non-saturated data**: `h0` (the exact Hessian at `W = 0`, one
  matrix pass to build `Sigma`) cuts the condition number by 4.1e4 on connect4 (6.3e5 to 15.4), 351 on codrna, 87 on
  seismic, 53 on protein, 37 on phishing, 2.6 on ijcnn1. The stored `cov_saga` uses a damping `delta` selected in
  a box centred on one mean eigenvalue of `Sigma`; with `delta = K lam` instead (`h0`) the condition number at
  `W_ref` is 1050 times smaller on connect4 (1.6e4 to 15.4), 16 times on seismic (2.1e4 to 1.3e3), 2.2 on codrna,
  1.8 on phishing, 1.5 on w8a, about the same on protein, sensorless and ijcnn1, and larger on shuttle (1.65 times)
  and mushrooms (120 times: saturation, next bullet). The tuning boxes of `cov_saga` and of the engine of round one
  do not contain such a small `delta`.
- **Saturation makes the Hessian at the solution differ from every cheap metric** (mushrooms, w8a, shuttle,
  phishing, sensorless: 30 to 100 % of the samples have `p_max > 0.99`; mushrooms keeps 0.13 % of its curvature at
  `W = 0` and the largest eigenvalue falls 632 times): there `h0` is a poor metric (mushrooms 4.0e3, worse than no
  metric; w8a 7.0e4; shuttle 1.1e4; sensorless 1.9e4) and only the Hessian at (or near) the solution, or its
  leading eigenvectors, conditions the problem (`lr64d`: shuttle 2.0, phishing 1.9, mushrooms 2.9, w8a 58).
- **Low rank plus diagonal is not enough where the spectrum is spread**: `lr64d` gives 6.8e3 on protein, 1.9e4 on
  connect4, 3.25e3 on sensorless.

## 4. (c) Oracle runs: which metric and which step form

**Setup.** Engine `adam/bench/methods/_orc.py` of the private copy (copied under `adam/dev2/diag_oracle/`): the SAGA
table estimator of `core.saga_run` (common batch stream, `b = 128`, table filled at `W = 0` and charged one pass),
and a fixed operator `Op`, the inverse of the metric restricted to the gauge subspace, scaled so that the
preconditioned Hessian at `W_ref` has largest eigenvalue 1 (so `lr = 1` is the Newton step at the solution). Step
forms: `lin` `S = lr Op omega`; `nrm` `S = lr q^passes Op omega / |omega|_Op` (length `lr q^passes` in the metric
norm); `clp` `S = Op omega min(lr, c / |omega|_Op)` (linear near the solution, length `c` far from it); `_nus`:
`b` independent draws from `q_i = 1/(2n) + L_i / (2 sum L)`, `L_i` the curvature bound of sample `i` in the metric at
`W_ref`, importance weights. Each file is run through the registered procedure by the driver of the private copy
(24 configurations on the tuning seeds 0 and 1 with the edge extension, then the selected one on the reporting seeds
10 to 19); boxes: `lr` centred on 0.25 (ratio 4) for `lin` and `clp`; for `nrm` `lr` centred on `2 |W_ref|_metric b/n`
(ratio 4) and `q` on 0.85 (as every cooldown of the benchmark); `c` centred on `2 |W_ref|_metric b/n`. Figures: median
over the ten reporting seeds of passes plus matrix passes to `1e-6` (none here: the oracle metric is free), failures
counted as infinite, reached with at least 6 of 10 seeds: the rule of `adam/tools/dev_score.py`. Table printed by
`python3 work/orc_table.py <methods>` from the private copy. Kind: ten-seed medians of the registered procedure,
**oracle, development results**.

Table C1 (sweep of 19:54 to 20:14; seismic, phishing, shuttle, protein, w8a, sensorless):

| dataset (target) | lin_href | nrm_href | clp_href | lin_href_nus | lin_h0 | clp_h0 | lin_kron | lin_adam_sqrt | lin_hdiag |
|---|---|---|---|---|---|---|---|---|---|
| protein (47.0) | 15.5 (10/10) | 15.0 (10/10) | 16.0 (10/10) | 22.0 (10/10) | fails (0/10) | 43.0 (10/10) | fails (0/10) | fails (0/10) | rerun |
| w8a (98.5) | fails (0/10) | 24.0 (10/10) | fails (3/10) | fails (0/10) | fails (0/10) | fails (0/10) | fails (0/10) | fails (0/10) | fails (0/10) |
| sensorless (none) | 83.5 (6/10) | 16.5 (8/10) | fails (0/10) | 29.0 (10/10) | fails (0/10) | fails (0/10) | fails (0/10) | fails (0/10) | fails (0/10) |
| shuttle (75.0) | 29.5 (10/10) | 15.0 (10/10) | 52.0 (9/10) | 17.5 (10/10) | fails (0/10) | fails (0/10) | fails (0/10) | fails (0/10) | fails (0/10) |
| seismic (10.0) | 13.0 (10/10) | 13.0 (10/10) | 12.5 (10/10) | 20.0 (10/10) | 15.5 (10/10) | 16.0 (10/10) | 15.0 (10/10) | 16.0 (10/10) | 16.0 (10/10) |
| phishing (17.01) | 14.0 (10/10) | 13.5 (10/10) | 17.0 (10/10) | 20.0 (10/10) | 26.0 (10/10) | 22.5 (10/10) | 28.5 (10/10) | fails (0/10) | fails (0/10) |

(phishing `clp_href` 17.0 against 17.01 is a tie at the resolution of the checkpoints, not a win. The `lin_hdiag`
cell of protein failed at start because the metric file was being rewritten; it is in the next sweep.)

Decades and selections of the exact-metric oracles (median over the ten seeds; passes to 1e-3 / 1e-6 / 1e-9):

| dataset | `nrm_href` (selected `lr`, `q`) | `lin_href` (selected `lr`) | `lin_href_nus` |
|---|---|---|---|
| protein | 12.0 / 15.0 / 30.5 (0.0078, 0.811) | 10.0 / 15.5 / 29.5 (0.024) | 15.0 / 22.0 / 25.0 |
| w8a | 17.0 / 24.0 / 72.5 (1.4e-4, 0.925) | 58.0 / fails / fails (3.2e-4) | 60.5 / fails / fails |
| sensorless | 11.0 / 16.5 / 37.5 (8.3e-4, 0.811) | 24.0 / 83.5 / fails (1.3e-4) | 16.5 / 29.0 / 32.5 |
| shuttle | 11.0 / 15.0 / 39.5 (4.2e-4, 0.85) | 7.3 / 29.5 / 55.0 (5.3e-4) | 8.5 / 17.5 / 24.0 |
| seismic | 8.0 / 13.0 / 19.0 (0.0074, 0.70) | 6.5 / 13.0 / 17.5 (0.0015) | 13.0 / 20.0 / 25.0 |
| phishing | 10.0 / 13.5 / 23.0 (0.011, 0.762) | 9.0 / 14.0 / 18.5 (0.024) | 11.0 / 20.0 / 24.5 |

No selected value of these cells is at an edge of the values tried; the box was extended (4 to 10 configurations)
on w8a, sensorless, shuttle, seismic and phishing for some of them. For `clp_href` the selected `c` is at the lower
edge of the values tried on w8a and sensorless (its failures there may be an artefact of the box).

Reading (numerical, oracle, development):
- **Metric**: with the exact Hessian at `W_ref`, SAGA-type steps reach `1e-6` in 13 to 24 passes on all six; with
  the cheap structured metrics (`h0`, `kron`) or the diagonal ones, they fail on 4 or 5 of the 6. The
  structured-but-wrong metric is not a partial gain: on the saturated datasets it is a failure.
- **Step form**: the normalized step with a geometric cooldown is the only form that reaches everywhere with the
  exact metric. Its cooldown is fast once the metric is right (selected `q` 0.70 to 0.85 on five datasets, 0.925 on
  w8a) where `table_adam` needed 0.925 to 0.9625. The linear step with the exact metric must be tiny on the
  saturated datasets (selected `lr` 1.3e-4 to 5.3e-4 of the Newton step on w8a, sensorless, shuttle): in the
  metric of the solution the curvature at `W = 0` is up to 7.0e4 times larger (largest eigenvalue of
  `H_ref^-1 H(0)` on the gauge subspace, derived: w8a 7.0e4, sensorless 1.0e4, shuttle 8.6e3, mushrooms 4.0e3,
  protein 2.2e3, seismic 1.3e3, phishing 800, ijcnn1 41, codrna 23, connect4 13; `python3 work/overshoot.py`), and
  the per-sample curvature in it has a maximum 664 (sensorless) to 2.8e5 (w8a) times its median (Table D1).
- **Sampling**: curvature-weighted sampling helps the linear step where it is variance-limited (sensorless 83.5 to
  29.0, shuttle 29.5 to 17.5) and costs elsewhere (protein 15.5 to 22.0, seismic 13.0 to 20.0, phishing 14.0 to
  20.0); with the normalized step uniform sampling already gives 15.0 (shuttle) and 16.5 (sensorless).
- **Seismic is not metric-limited**: 12.5 to 16.0 with every metric, exact or not; the target method is faster in
  the first decades (Section 2).
