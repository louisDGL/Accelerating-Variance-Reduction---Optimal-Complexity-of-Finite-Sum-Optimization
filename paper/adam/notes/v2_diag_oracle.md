# Second round, diagnosis "oracle": how far each lever can go (agent diag_oracle, 23 Dec 2026)

Status of everything below: **development results** (Amendment 4, A4.2) on the stage A setting (scaled track,
`lam = 1/n`, `b = 128`). The oracle runs use a metric computed from the stored solution `W_ref` and the data, **not
charged** (an oracle that no legal method can afford). Written from 19:00 to 21:30 while the runs went on; all
runs have ended. Files: paths below are relative to the root of the private copy, where `work/` holds the scripts
and their outputs and `adam/bench/methods/` the oracle engines (`_orc*.py`) and method files (`orc_*.py`). Copies:
`adam/dev2/diag_oracle/work/` (scripts, tables, `metrics/*.json`, `tail/*.json`) and `adam/dev2/diag_oracle/methods/`
(engines and method files, which expect the layout of the private copy). The step operators
`work/metrics/<dataset>.npz` (441 MB in all) are not copied; they are rebuilt by `python3 work/oracle_lib.py
<dataset>` (with `ADAM_REPO_RESULTS` pointing at the stored cells), then `oracle_lib.extra(<dataset>, kinds)`,
`oracle_lib.diag_metrics(<dataset>)` and `python3 work/add_hlevw.py <dataset>`.

## 0. Top findings (20:55; read this first)

All figures: medians over the ten reporting seeds (10 to 19) of the registered procedure, failures counted as
infinite, "reaches" = at least 6 of 10 seeds; oracle = the metric is computed from the stored solution `W_ref` and
is **not charged**. Development results (A4.2). The deliverable table is Section 7, the three levers Section 8,
what was not checked Section 9.

1. **What limits `table_adam` is its metric, and through it its cooldown** (numerical, plus a heuristic floor
   argument). In the tail `v` is the noise level of the SAGA estimator, not a curvature, and `|m| / sqrt(v)` stays at
   0.1 to 0.6 (instrumented runs, seed 0): the step is sign-like, of length about `lr_0 q^passes`, so the gap falls at
   best like `q^(2 passes)` and the tuning must choose a slow cooldown (`q` 0.925 to 0.9625 on the hard datasets,
   15 to 30 passes per decade). The measured passes per decade between `1e-3` and `1e-6` lie within 1.5 times this
   floor on 9 of 10 datasets (Section 2).
2. **A Hessian-type metric removes that limit; no diagonal metric does.** Oracle SAGA with the exact Hessian at
   `W_ref` and a normalized step on a geometric cooldown (`orc_nrm_href`): protein 15.0 (target 47.0), w8a 24.0
   (98.5), sensorless 16.5 with 8/10 seeds (no published method reaches; 20.0 with 10/10 when the batches are drawn
   by curvature), shuttle 15.0 (75.0), phishing 13.5 (17.0), mushrooms 17.0 (18.5). Not below the target on seismic
   (13.0 against 10.0), connect4 (10.0, a tie), ijcnn1 (10.0 against 5.5), codrna (10.0 against 4.5). The diagonal
   oracle metrics (Adam's `sqrt(v_ref)`, `diag H_ref`) fail on 5 of 6 priority datasets (0/10); the cheap structured
   ones (`H(0)`, Kronecker factors) on 3 or 4 of 6. Derived: through the three diagonals tested the condition number at
   `W_ref` improves by at most a factor 1.25 on the 10 dense datasets and often gets worse (Section 3).
3. **Step form: normalized far from the solution, linear near it.** With the exact metric a constant linear step
   fails on w8a (0/10) and needs 83.5 passes on sensorless and 29.5 on shuttle (in the metric of the solution the
   curvature at `W = 0` is up to 7.0e4 times larger, derived), so far from the solution the normalized step is
   needed. Near the solution its cooldown floor costs: on codrna, ijcnn1 and connect4 the normalized step does the
   last three decades in 2.4 to 2.8 passes per decade, the linear step in 1.5 to 2.0, and the linear one wins
   (codrna 7.5, ijcnn1 9.0, connect4 9.0, against 10.0 each for the normalized step), also with the `n/16`
   curvature-weighted Hessian (Table C6). Connect4's 9.0 is below its target 10.0, but by less than the cost of
   building a metric plus the passes needed to reach the point where it is built. A Hessian-type `V` makes Adam's
   step linear in `m`, so the normalization becomes a design choice, not a consequence of `V`.
4. **Metrics a legal method can build work at the oracle point** (numerical; Tables C2 to C4). Normalized step:
   - protein: Hessian of `n/16` uniform rows 16.0 (0.19 matrix pass per construction);
   - shuttle: Hessian of `n/16` rows drawn by curvature `tr(C_i) |x_i|^2` (half uniformly) 15.0 (1.3 matrix passes
     plus one pass for the probabilities); uniform rows fail;
   - phishing: `n/16` uniform rows 14.0 (0.06 matrix pass);
   - w8a: the whole Hessian at `0.9 W_ref` (gap 6.6e-4 there) 36.0 normalized, 25.0 clipped (both 7/10; 1 matrix
     pass, K = 2); every subsample of `n/16` rows fails, `n/4` curvature-weighted rows reach in 54.5 (9/10);
   - sensorless: `n/16` curvature-weighted rows reach only if the gradient batches are also drawn by curvature: 19.0
     with the oracle law, 33.0 with the legal proxy `tr(C_i) |x_i|^2` (both 10/10; 3.4 matrix passes plus one pass
     for the probabilities); with uniform batches only the whole Hessian works (40.5 at `0.9 W_ref`, 55 matrix
     passes).
   Matrix passes: one weighted Gram matrix of `s` rows = `s/n` (`core.py`), `K(K-1)/2` of them per Hessian.
5. **With the best metric, SAGA with `b = 128` still needs 12.5 to 16 passes on protein, shuttle, phishing and
   seismic with iid batches (11.0 on phishing and seismic with reshuffled batches), 7.5 on codrna and 9.0 on
   ijcnn1** (numerical). Targets of 10 passes or less are out of reach of the metric lever alone on seismic (10.0),
   ijcnn1 (5.5) and codrna (4.5); connect4 (10.0) is beaten by one pass with the linear step (9.0). Refreshing the
   exact Hessian along the path (oracle, every factor 1.5 in passes) does not help on any of the six datasets tried
   and hurts on mushrooms and sensorless (and the linear step on codrna, ijcnn1 and connect4; Table C4). The low
   targets are set by `sketchysaga_ssn` and `_nys`, which damp their metric, shuffle the batches once per pass and
   start the SAGA table at zero without charging the initial pass (read in `adam/bench/methods/sketchysaga_ssn.py`).
   In the oracle, damping brings nothing (the tuning drives it to the smallest value tried) and reshuffling helps on
   seismic (13.0 to 11.0) and phishing (14.0 to 11.0) but costs 1.0 to 2.5 passes on codrna, ijcnn1 and connect4
   and fails on mushrooms (Table C5). The zero-initialized table was not tested (the engine of `core.py` charges
   the initial pass).
6. **Curvature-weighted sampling of the gradient batches helps only where the uniform step is starved**: linear
   step, sensorless 83.5 to 29.0 and shuttle 29.5 to 17.5; normalized step, sensorless 8/10 to 10/10. Everywhere
   else it costs 3.0 to 7.5 passes (Section 5).

## 1. What was run (commands, seeds, kinds)

- (a) `python3 work/anatomy.py <repository root>`: stored stage A cells, ten reporting seeds (10 to 19), median over
  the seeds of the passes at which the gap first reaches each decade (matrix passes added; kind: ten-seed medians
  of the registered procedure, stored). Output `work/anatomy.txt`.
- (a) `python3 work/tail_v.py <dataset> <lr> <q> 0 <passes>`: one run of `table_adam`'s arithmetic at the stored
  selected configuration, seed 0, with diagnostics computed at every pass (not charged). Kind: one run.
- (b), (d), (e) `python3 work/oracle_lib.py <dataset>`: Hessian at `W_ref` and at `W = 0`, twelve metrics,
  condition numbers on the gauge subspace, per-sample curvature bounds, effective iterations. Kind: derived (exact
  linear algebra at the stored `W_ref`). Output `work/metrics/<dataset>.json` and `.npz` (the step operators).
- (c) oracle method files `adam/bench/methods/orc_<form>_<metric>[_nus|_rr].py` of the private copy (engines
  `_orc.py`: fixed dense metric; `_orc_dg.py`: fixed diagonal metric; `_orc_path.py`: exact Hessian at the current
  iterate; `_orc_damp.py`: damped exact metric, iid or reshuffled batches; generator `work/make_orc.py`),
  run through the registered procedure by the driver of the private copy (`drive.py submit --stage A --methods ...`:
  24 configurations on the tuning seeds 0 and 1, then the selected one on the reporting seeds 10 to 19), scored by
  `python3 adam/tools/dev_score.py --methods ...`. Kind: ten-seed medians of the registered procedure, oracle.
  Tables printed by `python3 work/orc_table.py <methods> <datasets>` and `python3 work/decades.py <methods>
  <datasets>` (same rule as `dev_score.py`). Six sweeps, 19:54 to 20:56, all ended.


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
reaches `1e-6` they lie within a factor 1.5 of the cooldown floor (the exception, mushrooms, 5.8 against 18.8, takes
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
pays its own floor. Kind: tuning-seed figures of the stored cells (seeds 0 and 1).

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
- **Seismic is not metric-limited**: 12.5 to 16.0 with every metric, exact or not (uniform iid batches); the target method is faster in
  the first decades (Section 2).

**Approximations a legal method could build** (sweep of 20:15 to 20:29, same procedure; methods
`orc_<form>_<metric>`, metric files from `work/oracle_lib.py extra`). `hmid90`: exact Hessian at `0.9 W_ref` (gap
there 6.6e-4 on w8a, 1.6e-3 phishing, 1.05e-3 sensorless, 7.4e-4 shuttle, 2.75e-3 seismic, 5.5e-3 protein);
`hlev16`, `hlev4`: Hessian at `W_ref` of `n/16` or `n/4` rows, half drawn uniformly and half with probability
proportional to `tr(C_i) |x_i|^2`, importance-weighted; `hsub16`: `n/16` rows drawn uniformly; `hbd90`: the
diagonal class blocks of the Hessian at `0.9 W_ref` (for K = 2 it is half the Hessian on the gauge subspace, plus
`lam I`); `lin_hdiag`: the diagonal of `H_ref` (protein, the cell missing from Table C1). Each operator is
damped by `lam I` and scaled as above. Table C2 (`python3 work/orc_table.py <methods> <datasets>`; ten-seed
medians, oracle point, matrix passes not counted):

| dataset (target) | nrm_hmid90 | nrm_hlev16 | nrm_hlev4 | nrm_hsub16 | nrm_hbd90 | clp_hmid90 | clp_hlev16 | clp_hlev4 | clp_hsub16 | clp_hbd90 | lin_hdiag |
|---|---|---|---|---|---|---|---|---|---|---|---|
| protein (47.0) | 16.0 (10/10) | 15.0 (10/10) | 16.0 (10/10) | 16.0 (10/10) | 15.0 (10/10) | 17.0 (10/10) | 17.0 (10/10) | 18.5 (10/10) | 19.0 (10/10) | 17.5 (10/10) | fails (0/10) |
| w8a (98.5) | 36.0 (7/10) | fails (0/10) | 54.5 (9/10) | fails (0/10) | 37.0 (6/10) | 25.0 (7/10) | fails (0/10) | fails (0/10) | fails (0/10) | 48.0 (7/10) | fails (0/10) |
| sensorless (none) | 40.5 (10/10) | fails (4/10) | fails (0/10) | fails (0/10) | fails (0/10) | fails (5/10) | fails (0/10) | fails (5/10) | fails (0/10) | fails (0/10) | fails (0/10) |
| shuttle (75.0) | 15.0 (10/10) | 15.0 (10/10) | 15.0 (10/10) | fails (0/10) | fails (0/10) | 22.0 (10/10) | 18.0 (10/10) | fails (5/10) | fails (0/10) | fails (0/10) | fails (0/10) |
| seismic (10.0) | 13.0 (10/10) | 13.0 (10/10) | 13.0 (10/10) | 13.0 (10/10) | 13.0 (10/10) | 12.5 (10/10) | 13.0 (10/10) | 12.5 (10/10) | 13.0 (10/10) | 13.0 (10/10) | 16.0 (10/10) |
| phishing (17.01) | 13.5 (10/10) | 14.0 (10/10) | 13.0 (10/10) | 14.0 (10/10) | 13.0 (10/10) | 15.5 (10/10) | 13.0 (10/10) | 14.0 (10/10) | 12.0 (10/10) | 15.5 (10/10) | fails (0/10) |

Selected configurations: `work/sel_c2.txt` (from the job logs). No `nrm` cell is at an edge of the values tried;
seven `clp` cells are (w8a `clp_hmid90` in `lr` and `c`; shuttle `clp_hlev16` and `clp_hlev4`; seismic `clp_hlev4`
and `clp_hsub16`; phishing `clp_hbd90` and `clp_hmid90`, all at an edge in `c`), so a `clp` failure may be an
artefact of its box. Tuning and reporting seeds disagree on two cells: sensorless `nrm_hmid90` scores 16.0 passes
on the tuning seeds and 40.5 on the reporting seeds; sensorless `nrm_hlev16` gets to a gap of 4.2e-6 on the tuning
seeds (not reached) and reaches with 4 of the 10 reporting seeds.

Reading (numerical, oracle point, development):
- **Where the data are not saturated, any reasonable Hessian works**: protein 15.0 to 16.0 and seismic 13.0 with
  every normalized approximation, including `n/16` uniform rows; phishing 13.0 to 14.0. On protein that many rows
  matter: `n/64` uniform rows (277 rows, fewer than `d = 356`) give a condition number of 3.8e4 at `W_ref`
  (Table E1, Section 6).
- **Where they are saturated, the rows must be drawn by curvature**: shuttle 15.0 with `hlev16` and `hlev4`, fails
  with `hsub16`. w8a needs more: `hlev4` reaches (54.5, 9/10), `hlev16` does not; the exact Hessian at
  `0.9 W_ref` gives 36.0 (7/10) and its block-diagonal part 37.0 (6/10). Sensorless needs the exact Hessian (40.5
  at `0.9 W_ref`); every subsample fails.
- **The clipped step against the normalized one, same metric**: much better on w8a with the Hessian at `0.9 W_ref`
  (25.0 against 36.0, both 7/10; that `clp` cell is at an edge of its box in `lr` and `c`, so it may do better
  still); better by 0.5 to 2.0 passes on four phishing and seismic cells (largest: phishing `hsub16`, 12.0 against
  14.0); worse on all five protein cells (by 1.0 to 3.0), on shuttle (by 3.0 and 7.0) and on most phishing cells,
  and it fails more often (sensorless: every `clp` cell fails).
- **Seismic stays at 12.5 to 13.0** with every Hessian approximation: the metric is not its limit.

**The four low-priority dense datasets, and the normalized step with curvature-weighted sampling** (sweep of 20:29
to 20:34; same procedure). Table C3 (`python3 work/orc_table.py ...`; ten-seed medians, oracle):

| dataset (target) | nrm_href | lin_href | nrm_hmid90 | nrm_hlev16 | nrm_href_nus | nrm_hlev16_nus |
|---|---|---|---|---|---|---|
| mushrooms (18.5) | 17.0 (10/10) | 52.5 (9/10) | 17.0 (10/10) | 17.0 (10/10) | 21.0 (10/10) | 21.0 (10/10) |
| codrna (4.501) | 10.0 (10/10) | 7.5 (10/10) | 10.0 (10/10) | 10.0 (10/10) | 16.0 (10/10) | 17.0 (10/10) |
| ijcnn1 (5.502) | 10.0 (10/10) | 9.0 (10/10) | 10.0 (10/10) | 10.0 (10/10) | 17.5 (10/10) | 18.0 (10/10) |
| connect4 (10.0) | 10.0 (10/10) | 9.0 (10/10) | 10.0 (10/10) | 10.0 (10/10) | 14.0 (10/10) | 14.0 (10/10) |
| shuttle (75.0) | 15.0 (10/10) | 29.5 (10/10) | 15.0 (10/10) | 15.0 (10/10) | 18.0 (10/10) | 18.0 (10/10) |
| sensorless (none) | 16.5 (8/10) | 83.5 (6/10) | 40.5 (10/10) | fails (4/10) | 20.0 (10/10) | 19.0 (10/10) |

Passes to `1e-3` / `1e-6` / `1e-9` (median over the ten reporting seeds) and selected configuration
(`python3 work/decades.py <methods> <datasets>`; no selected value at an edge except `q` of mushrooms
`nrm_hlev16_nus`, at the upper edge 0.970):

```
mushrooms  orc_nrm_href           9.0 / 17.0 / 40.0      {'lr': 0.00206, 'q': 0.85}
mushrooms  orc_lin_href           19.0 / 52.5 / -        {'lr': 0.0341}
mushrooms  orc_nrm_href_nus       17.0 / 21.0 / 41.0     {'lr': 0.033, 'q': 0.85}
mushrooms  orc_nrm_hlev16_nus     19.0 / 21.0 / -        {'lr': 0.00242, 'q': 0.97}
codrna     orc_nrm_href           1.5 / 10.0 / 15.0      {'lr': 0.00696, 'q': 0.7}
codrna     orc_lin_href           3.0 / 7.5 / 13.0       {'lr': 0.00213}
codrna     orc_nrm_href_nus       2.5 / 16.0 / 22.0      {'lr': 0.0166, 'q': 0.7}
codrna     orc_nrm_hlev16_nus     3.5 / 17.0 / 22.0      {'lr': 0.0178, 'q': 0.7}
ijcnn1     orc_nrm_href           2.5 / 10.0 / 15.0      {'lr': 0.00837, 'q': 0.622}
ijcnn1     orc_lin_href           3.0 / 9.0 / 14.0       {'lr': 0.00253}
ijcnn1     orc_nrm_href_nus       11.0 / 17.5 / 23.0     {'lr': 0.0167, 'q': 0.7}
ijcnn1     orc_nrm_hlev16_nus     11.0 / 18.0 / 23.0     {'lr': 0.0222, 'q': 0.7}
connect4   orc_nrm_href           2.8 / 10.0 / 17.0      {'lr': 0.00885, 'q': 0.622}
connect4   orc_lin_href           3.5 / 9.0 / 14.0       {'lr': 0.00213}
connect4   orc_nrm_href_nus       5.0 / 14.0 / 20.0      {'lr': 0.0354, 'q': 0.622}
connect4   orc_nrm_hlev16_nus     7.5 / 14.0 / 20.0      {'lr': 0.0457, 'q': 0.622}
sensorless orc_nrm_href           11.0 / 16.5 / 37.5     {'lr': 0.000826, 'q': 0.811}
sensorless orc_lin_href           24.0 / 83.5 / -        {'lr': 0.000133}
sensorless orc_nrm_href_nus       16.0 / 20.0 / 44.5     {'lr': 0.000413, 'q': 0.953}
sensorless orc_nrm_hlev16_nus     15.0 / 19.0 / 53.5     {'lr': 0.0112, 'q': 0.925}
shuttle    orc_nrm_href           11.0 / 15.0 / 39.5     {'lr': 0.000422, 'q': 0.85}
shuttle    orc_lin_href           7.3 / 29.5 / 55.0      {'lr': 0.000532}
shuttle    orc_nrm_href_nus       14.0 / 18.0 / 23.0     {'lr': 0.00119, 'q': 0.85}
shuttle    orc_nrm_hlev16_nus     13.5 / 18.0 / 62.0     {'lr': 0.00191, 'q': 0.963}
```

Reading (numerical, oracle, development):
- **mushrooms**: every exact or near-exact metric gives 17.0 (target 18.5), but it reaches `1e-3` only at 9.0
  passes, where round one's `wcs_polar_strat` (8.5 to `1e-6`, not a published method) reaches `1e-3` at 4.5. A
  metric taken at the solution is a poor start on the fully saturated dataset (the curvature at `W = 0` is 632
  times larger, Section 3).
- **codrna, ijcnn1, connect4**: the exact metric reaches `1e-3` in 1.5 to 3.5 passes (as fast as the targets'
  methods: `sketchysaga_ssn` 1.5 on codrna, stored decades of `work/anatomy.txt`), but the tail then costs 2.4 to
  2.8 passes per decade with the normalized step: the cooldown floor `ln(10) / (2 ln(1/q))` is 3.2 (`q = 0.7`) and
  2.4 (`q = 0.622`), and a faster cooldown was worse on the tuning seeds (codrna's 2.8 is below its floor 3.2:
  the floor is a heuristic for the regime where the iterate oscillates at the step length, which need not be
  reached by `1e-3`). The linear step does the tail in 1.5 to
  2.0 passes per decade and wins overall (codrna 7.5, ijcnn1 9.0, connect4 9.0), still above the targets 4.5 and
  5.5 on codrna and ijcnn1; connect4 9.0 is below its target 10.0.
- **normalized step with curvature-weighted sampling**: on sensorless it turns 8/10 into 10/10 (`nrm_href_nus`
  20.0) and makes the `n/16` curvature-weighted Hessian work (`nrm_hlev16_nus` 19.0, 10/10, where uniform sampling
  reached with 4/10); everywhere else it costs 3.0 to 7.5 passes (shuttle 15.0 to 18.0, mushrooms 17.0 to 21.0,
  connect4 10.0 to 14.0, codrna 10.0 to 16.0, ijcnn1 10.0 to 17.5).

**Does refreshing the metric along the path help? And sampling by a legal proxy** (sweep of 20:38 to 20:47; engine
`adam/bench/methods/_orc_path.py` of the private copy: the exact Hessian at the CURRENT iterate, from all rows, not
charged, recomputed at about 1, 2, 3, 4.5, 6.75, 10.1, 15.2, 22.8, 34.2, 51.3, 76.9 passes; `lin_hpath`
`S = lr H(W_r)^-1 omega`, `nrm_hpath` normalized as above with the scale of `nrm_href`. `nrm_hlev16w_nus`: metric
`hlev16`, sampling law `q_i = 1/(2n) + w_i / (2 sum w)` with the legal proxy `w_i = tr(C_i) |x_i|^2` at `W_ref`
instead of the oracle `L_i`). Table C4 (ten-seed medians, oracle):

| dataset (target) | lin_hpath | nrm_hpath | nrm_hlev16w_nus |
|---|---|---|---|
| sensorless (none) | fails (0/10) | fails (0/10) | 33.0 (10/10) |
| seismic (10.0) | 13.0 (10/10) | 13.0 (10/10) | 21.0 (10/10) |
| connect4 (10.0) | 10.0 (10/10) | 10.0 (10/10) | 15.0 (10/10) |
| mushrooms (18.5) | fails (3/10) | 22.0 (10/10) | 22.5 (10/10) |
| codrna (4.501) | 9.0 (10/10) | 10.0 (10/10) | 16.5 (10/10) |
| ijcnn1 (5.502) | 10.0 (10/10) | 10.0 (10/10) | 18.0 (10/10) |

Reading (numerical, oracle, development):
- **Refreshing the exact Hessian along the path brings nothing in this design**: equal to the metric at the
  solution on seismic (13.0) and with the normalized step on connect4, codrna and ijcnn1 (10.0); worse with the
  linear step on codrna (9.0 against 7.5), ijcnn1 (10.0 against 9.0) and connect4 (10.0 against 9.0); worse on
  mushrooms (normalized 22.0 against 17.0, linear 3/10) and sensorless (both forms 0/10 against 16.5 with 8/10).
  So the passes the oracles spend before `1e-3` are not caused by the metric being taken at the solution, and a
  design need not refresh its metric often. Caveat: one schedule and one step scale per run (the selected `lr`
  stays fixed while `H(W_r)` changes, which may be what hurts on the saturated datasets); not a proof that no
  path metric helps.
- **The legal proxy law works on sensorless but costs passes**: `nrm_hlev16w_nus` reaches with 10/10 seeds in 33.0
  passes (oracle law 19.0, uniform 4/10). Elsewhere it costs as the oracle law does (seismic 21.0, connect4 15.0,
  mushrooms 22.5, codrna 16.5, ijcnn1 18.0 against 10.0 to 17.0 uniform).

**Damping and reshuffling, the two choices of the low targets' methods** (sweep of 20:47 to 20:52; engine
`adam/bench/methods/_orc_damp.py` of the private copy: linear step with `(H_ref + rho e_max I)^-1`, scaled so that
`lr = 1` is the damped Newton step, `rho` relative to the largest eigenvalue `e_max` of `H_ref` and tuned in a box
centred on 0.01 with ratio 10; `_rr`: one random permutation per pass cut into batches, `core.batches(order="rr")`;
`lin_href_rr` is `rho = 0`). Table C5 (ten-seed medians, oracle):

| dataset (target) | lin_href | lin_href_rr | lin_hrefd | lin_hrefd_rr |
|---|---|---|---|---|
| codrna (4.501) | 7.5 (10/10) | 10.0 (10/10) | 7.8 (10/10) | 10.0 (10/10) |
| ijcnn1 (5.502) | 9.0 (10/10) | 11.0 (10/10) | 9.0 (10/10) | 11.0 (10/10) |
| seismic (10.0) | 13.0 (10/10) | 11.0 (10/10) | 13.0 (10/10) | 11.0 (10/10) |
| connect4 (10.0) | 9.0 (10/10) | 10.0 (10/10) | 9.0 (10/10) | 10.0 (10/10) |
| phishing (17.01) | 14.0 (10/10) | 11.0 (10/10) | 19.5 (10/10) | 11.0 (10/10) |
| mushrooms (18.5) | 52.5 (9/10) | fails (5/10) | 30.5 (10/10) | fails (4/10) |

Passes to `1e-3` / `1e-6` / `1e-9` and selected configuration (`python3 work/decades.py ...`):

```
codrna     orc_lin_href_rr        5.5 / 10.0 / 14.0      {'lr': 0.115}
codrna     orc_lin_hrefd          2.5 / 7.8 / 13.5       {'lr': 0.00465, 'rho': 0.000464}
codrna     orc_lin_hrefd_rr       5.5 / 10.0 / 14.0      {'lr': 0.125, 'rho': 0.0001}
ijcnn1     orc_lin_href_rr        5.5 / 11.0 / 14.0      {'lr': 0.136}
ijcnn1     orc_lin_hrefd          3.5 / 9.0 / 14.0       {'lr': 0.00232, 'rho': 0.000464}
ijcnn1     orc_lin_hrefd_rr       5.5 / 11.0 / 14.0      {'lr': 0.149, 'rho': 4.64e-05}
seismic    orc_lin_href_rr        7.5 / 11.0 / 15.0      {'lr': 0.00852}
seismic    orc_lin_hrefd          6.8 / 13.0 / 18.0      {'lr': 0.00465, 'rho': 0.000464}
seismic    orc_lin_hrefd_rr       7.5 / 11.0 / 15.0      {'lr': 0.0186, 'rho': 0.000464}
connect4   orc_lin_href_rr        4.5 / 10.0 / 14.0      {'lr': 0.0143}
connect4   orc_lin_hrefd          3.5 / 9.0 / 14.0       {'lr': 0.00232, 'rho': 0.000464}
connect4   orc_lin_hrefd_rr       4.5 / 10.0 / 14.0      {'lr': 0.0131, 'rho': 0.000464}
phishing   orc_lin_href_rr        6.5 / 11.0 / 15.0      {'lr': 0.0341}
phishing   orc_lin_hrefd          11.0 / 19.5 / 24.0     {'lr': 0.0186, 'rho': 0.000215}
phishing   orc_lin_hrefd_rr       6.5 / 11.0 / 15.0      {'lr': 0.0526, 'rho': 4.64e-05}
mushrooms  orc_lin_href_rr        - / - / -              {'lr': 0.0101}
mushrooms  orc_lin_hrefd          20.0 / 30.5 / -        {'lr': 0.0312, 'rho': 0.001}
mushrooms  orc_lin_hrefd_rr       - / - / -              {'lr': 0.0263, 'rho': 0.0464}
```

The selected `rho` of `lin_hrefd` is at the lower edge of the values tried on codrna, ijcnn1 and connect4 (and of
`lin_hrefd_rr` on ijcnn1, connect4 and phishing).

Reading (numerical, oracle, development):
- **Damping is not a lever on top of the exact metric**: the tuning drives `rho` to the smallest values tried (4.6e-5
  to 1e-3 of `e_max`, against 2.4e-3 to 0.93 in the stored `sketchysaga_ssn` cells), and no dataset gains (codrna 7.8
  against 7.5; phishing 19.5 against 14.0, with a different selected `lr` (0.019 against 0.024) that I did not
  separate from the damping; mushrooms 30.5 against 52.5, still far from the normalized 17.0). The damping of `sketchysaga_ssn` regularizes its `floor(sqrt(n))`-row Hessian; it is not
  what makes it fast.
- **Reshuffled batches help on seismic and phishing and hurt elsewhere**: seismic 13.0 to 11.0, phishing 14.0 to
  11.0; codrna 7.5 to 10.0, ijcnn1 9.0 to 11.0, connect4 9.0 to 10.0, mushrooms 52.5 (9/10) to failure. Seismic
  11.0 is the closest any oracle comes to its target 10.0.

**The linear step with the approximate metrics** (sweep of 20:53 to 20:56; `orc_lin_<metric>`, engine `_orc.py`,
iid batches). Table C6 (ten-seed medians, oracle point):

| dataset (target) | lin_href | lin_hlev16 | lin_hsub16 | lin_hmid90 |
|---|---|---|---|---|
| phishing (17.01) | 14.0 (10/10) | 19.5 (10/10) | 12.0 (10/10) | 20.0 (10/10) |
| codrna (4.501) | 7.5 (10/10) | 7.5 (10/10) | 7.5 (10/10) | 7.5 (10/10) |
| ijcnn1 (5.502) | 9.0 (10/10) | 9.0 (10/10) | 9.0 (10/10) | 9.0 (10/10) |
| seismic (10.0) | 13.0 (10/10) | 13.0 (10/10) | 13.0 (10/10) | 13.0 (10/10) |
| connect4 (10.0) | 9.0 (10/10) | 9.0 (10/10) | fails (0/10) | 9.0 (10/10) |
| protein (47.0) | 15.5 (10/10) | 16.5 (10/10) | 21.5 (10/10) | 21.5 (10/10) |

```
connect4   orc_lin_hlev16         3.5 / 9.0 / 14.0       {'lr': 0.00358}
connect4   orc_lin_hsub16         - / - / -              {'lr': 0.459}
connect4   orc_lin_hmid90         3.5 / 9.0 / 14.0       {'lr': 0.00253}
protein    orc_lin_hlev16         11.0 / 16.5 / 24.0     {'lr': 0.0811}
protein    orc_lin_hsub16         12.0 / 21.5 / 35.5     {'lr': 0.125}
protein    orc_lin_hmid90         12.0 / 21.5 / 44.0     {'lr': 0.0312}
phishing   orc_lin_hlev16         11.0 / 19.5 / 24.0     {'lr': 0.0241}
phishing   orc_lin_hsub16         9.0 / 12.0 / 18.0      {'lr': 0.0573}
phishing   orc_lin_hmid90         10.5 / 20.0 / 25.0     {'lr': 0.0143}
```

Reading (numerical, oracle point, development): on codrna, ijcnn1, seismic and connect4 the linear step loses
nothing when the exact metric is replaced by the `n/16` curvature-weighted Hessian or by the exact Hessian at
`0.9 W_ref` (connect4 9.0, below its target 10.0); uniform rows fail on connect4 (its rare features: condition number
5.6e4, Table E1). On protein the linear step needs the better metrics (16.5 with `hlev16`, 21.5 with `hsub16` or
`hmid90`, against 15.0 to 16.0 normalized). Phishing varies from 12.0 to 20.0 with the selected `lr` (0.014 to 0.057):
its linear cells are sensitive to the configuration chosen on two tuning seeds.


## 5. (d) Is the sampling the limit?

**Heavy tails of the per-sample curvature** (derived, `python3 work/oracle_lib.py <dataset>`, then
`python3 work/tables_note.py`). For sample `i` and a metric with inverse `Op`, `L_i` is the largest eigenvalue of
`C_i U_i`, `U_i[k, l] = x_i^T Op[k, l] x_i` (the curvature of the data term of sample `i` at `W_ref` in that metric).
Table D1: the ratios max/median and mean/median of the `L_i` over the `n` samples.

| dataset | eye max/med | adam_sqrt max/med | covfull max/med | h0 max/med | href max/med | eye mean/med | adam_sqrt mean/med | covfull mean/med | h0 mean/med | href mean/med |
|---|---|---|---|---|---|---|---|---|---|---|
| protein | 3.76 | 11.3 | 4.12 | 18.6 | 12.7 | 1.06 | 1.07 | 1.08 | 1.08 | 1.09 |
| w8a | 1.3e7 | 2.7e7 | 5.4e6 | 5.5e6 | 2.8e5 | 2.1e4 | 4.96e+03 | 1.3e4 | 9.31e+03 | 1.45e+03 |
| sensorless | 3.7e+03 | 4.88e+03 | 5.7e+03 | 6.29e+03 | 664 | 2.2 | 2.05 | 2.56 | 3.12 | 2.39 |
| shuttle | 3.0e4 | 2.3e4 | 7.7e4 | 1.7e5 | 2.8e4 | 12.4 | 11.9 | 17.7 | 32.6 | 13.2 |
| seismic | 20.8 | 33.1 | 25.2 | 25.5 | 435 | 1.46 | 1.55 | 1.6 | 1.56 | 3.01 |
| phishing | 111 | 123 | 195 | 222 | 267 | 7.24 | 6.51 | 7.66 | 8.24 | 5.66 |
| codrna | 18.7 | 18.6 | 86.1 | 121 | 75.5 | 2.83 | 2.83 | 3.54 | 3.68 | 2.46 |
| ijcnn1 | 63.2 | 60.7 | 59.2 | 61.7 | 65.5 | 2.78 | 2.76 | 2.77 | 2.78 | 2.47 |
| connect4 | 73.3 | 56.6 | 135 | 117 | 79.4 | 1.21 | 1.2 | 1.46 | 1.39 | 1.36 |
| mushrooms | 840 | 245 | 1.45e+03 | 8.27e+03 | 357 | 4.7 | 3.19 | 6.05 | 10.8 | 3 |

Reading (derived; the effect on the passes is a heuristic, the runs below are the measurement):
- In the metric of the solution (`href`) the maximum is 12.7 times the median on protein, 65 to 80 on ijcnn1,
  codrna and connect4, 267 to 664 on phishing, mushrooms, seismic and sensorless, 2.8e4 on shuttle and 2.8e5 on
  w8a. The mean is within 1.1 to 3.0 times the median except phishing 5.7, shuttle 13.2 and w8a 1.45e3. A step
  size safe for the worst sample of a batch is then far below the one the mean allows; curvature-weighted sampling
  replaces the max by the mean in the usual SAGA step bounds (heuristic: those bounds are worst-case).
- A better metric does not remove the tail: on shuttle the Euclidean metric gives 3.0e4 and `href` 2.8e4; on
  seismic `href` has the heaviest tail of all metrics (435 against 21 to 33).

**Oracle runs with curvature-weighted sampling** (`_nus` files: `b` independent draws per step from
`q_i = 1/(2n) + L_i / (2 sum_j L_j)`, `L_i` in the metric of the run, gradient differences weighted by
`1/(n b q_i)`, table entries replaced at the drawn indices; ten-seed medians, oracle):

| dataset (target) | `lin_href` | `lin_href_nus` | `nrm_href` | `nrm_href_nus` | `nrm_hlev16` | `nrm_hlev16_nus` |
|---|---|---|---|---|---|---|
| protein (47.0) | 15.5 | 22.0 | 15.0 | not run | 15.0 | not run |
| w8a (98.5) | fails (0/10) | fails (0/10) | 24.0 | not run | fails (0/10) | not run |
| sensorless (none) | 83.5 (6/10) | 29.0 | 16.5 (8/10) | 20.0 | fails (4/10) | 19.0 |
| shuttle (75.0) | 29.5 | 17.5 | 15.0 | 18.0 | 15.0 | 18.0 |
| mushrooms (18.5) | 52.5 (9/10) | not run | 17.0 | 21.0 | 17.0 | 21.0 |
| codrna (4.5) | 7.5 | not run | 10.0 | 16.0 | 10.0 | 17.0 |
| ijcnn1 (5.5) | 9.0 | not run | 10.0 | 17.5 | 10.0 | 18.0 |
| connect4 (10.0) | 9.0 | not run | 10.0 | 14.0 | 10.0 | 14.0 |
| seismic (10.0) | 13.0 | 20.0 | 13.0 | not run | 13.0 | not run |
| phishing (17.01) | 14.0 | 20.0 | 13.5 | not run | 14.0 | not run |

Reading (numerical, oracle, development):
- With the linear step, curvature-weighted sampling divides the passes by 2.9 on sensorless and 1.7 on shuttle,
  where the uniform linear step had to be tiny (selected `lr` 1.3e-4 and 5.3e-4 of the Newton step at the
  solution, against 0.0015 to 0.024 on seismic, protein and phishing), and costs 6.0 to 7.0 passes on protein,
  seismic and phishing. It does not rescue w8a (selected `lr` 3.2e-4), where the tail is the heaviest (2.8e5).
  Table D1 alone does not predict where it helps: phishing has a heavier mean/median (5.7) than sensorless (2.4).
- With the normalized step, curvature-weighted sampling helps only on sensorless: 8/10 seeds become 10/10
  (`nrm_href_nus` 20.0 against 16.5 with 8/10) and the `n/16` curvature-weighted Hessian goes from 4/10 to 10/10
  (19.0). Elsewhere it costs 3.0 (shuttle) to 7.5 (ijcnn1) passes: the normalized step absorbs most of what
  curvature-weighted sampling buys the linear step.
- The legal proxy of the law, `tr(C_i) |x_i|^2` (class probabilities and row norms only; computed at `W_ref` in
  these runs, where a method would compute it at a recent point), correlates with the oracle `L_i` (metric `hlev16`) with a Pearson coefficient of the logarithms of 0.89
  (sensorless), 0.93 (shuttle), 0.63 (seismic), 0.96 to 0.995 (connect4, codrna, ijcnn1, mushrooms)
  (`python3 work/add_hlevw.py <dataset>`, derived). With the proxy law (`orc_nrm_hlev16w_nus`, Table C4)
  sensorless reaches with 10/10 seeds in 33.0 passes (oracle law 19.0, uniform sampling 4/10).
- `cov32_nus_m2` (the best study baseline on shuttle, 28.5) draws with a different law (its `lip_m2` weights, not
  read in detail here); the oracle comparison above uses the law of the run's own metric, so it measures what such
  sampling can add, not what `cov32_nus_m2` does.


## 6. (e) protein, w8a, sensorless: what is special, and what a legal metric would cost

**Cost rule used.** `Problem.weighted_gram` charges `s/n` matrix passes for a weighted Gram matrix of `s` rows
(docstring of `core.py`). The multinomial Hessian of `s` rows needs `K(K-1)/2` of them (the off-diagonal class
blocks; the diagonal ones follow from the zero row sums of `C_i`; the same count as in
`adam/bench/methods/sketchysaga_ssn.py`): `K(K-1)/2 * s/n` matrix passes per construction, plus the class
probabilities of the `s` rows (`s/n` pass; for curvature-weighted rows the probabilities of all rows, one pass,
unless the method computes them anyway). Per construction from all rows: 1 (K = 2), 3 (K = 3), 21 (shuttle), 55
(sensorless) matrix passes. I did not check whether another primitive gives the same operator for less.

**Approximations at `W_ref`** (derived; condition number of `H_ref` in the metric / iterations of preconditioned
gradient descent to `1e-6` on the quadratic model, Table E1; `hsubM`: `n/M` uniform rows; `hlevM`: `n/M` rows half
uniform, half by curvature; `hbd90`: class-diagonal blocks at `0.9 W_ref`; `hmidP`: exact Hessian at `P/100 W_ref`):

| dataset | hsub64 | hsub16 | hsub4 | hlev16 | hlev4 | hbd90 | hmid50 | hmid90 | hmid99 |
|---|---|---|---|---|---|---|---|---|---|
| protein | 3.8e4 / 1.3e5 | 25.6 / 99 | 5.45 / 20 | 19.2 / 84 | 6.78 / 18 | 3.3 / 8 | 60.3 / 177 | 2.06 / 5 | 1.07 / 2 |
| w8a | 3.9e5 / 9.9e5 | 3.3e4 / 8.6e4 | 3.48e+03 / 9.8e+03 | 433 / 1.68e+03 | 129 / 374 | 2.4 / 7 | 93.5 / 137 | 2.37 / 6 | 1.09 / 2 |
| sensorless | 2.2e5 / 2.8e5 | 7.0e4 / 1.4e5 | 1.6e4 / 3.5e4 | 139 / 385 | 34.2 / 144 | 282 / 814 | 44 / 196 | 2.01 / 7 | 1.07 / 2 |
| shuttle | 3.14e+03 / 1.3e4 | 5.43e+03 / 1.1e4 | 2.5e+03 / 5.67e+03 | 4.06 / 15 | 2.09 / 6 | 137 / 742 | 69.6 / 353 | 2.08 / 9 | 1.07 / 3 |
| seismic | 23.5 / 65 | 7.75 / 15 | 1.95 / 7 | 3.73 / 17 | 2.01 / 8 | 2.19 / 10 | 5.81 / 34 | 1.32 / 5 | 1.03 / 2 |
| phishing | 166 / 624 | 8.93 / 43 | 2.88 / 13 | 3.66 / 16 | 2.36 / 8 | 1.88 / 6 | 20 / 101 | 1.56 / 6 | 1.04 / 2 |
| codrna | - | 1.45 / 4 | 1.13 / 3 | 1.23 / 4 | 1.07 / 3 | 1.23 / 5 | 2.95 / 17 | 1.21 / 4 | - |
| ijcnn1 | - | 1.82 / 7 | 1.3 / 4 | 1.45 / 5 | 1.23 / 4 | 1.27 / 5 | 4.04 / 24 | 1.27 / 5 | - |
| connect4 | - | 5.6e4 / 2.1e5 | 3.17 / 8 | 2.35 / 9 | 1.44 / 5 | 2.19 / 8 | 4.62 / 22 | 1.35 / 5 | - |
| mushrooms | 134 / 628 | 48.8 / 211 | 14.8 / 65 | 8.11 / 32 | 2.14 / 9 | 1.83 / 8 | 93.2 / 544 | 2.31 / 12 | 1.08 / 3 |

Gap at the points of the segment (p W_ref) used by hmid and hbd:
- protein: hmid50: 0.177; hmid90: 0.0055; hmid99: 5.22e-05
- w8a: hmid50: 0.0295; hmid90: 0.000655; hmid99: 5.95e-06
- sensorless: hmid50: 0.0443; hmid90: 0.00105; hmid99: 9.62e-06
- shuttle: hmid50: 0.0412; hmid90: 0.000737; hmid99: 6.49e-06
- seismic: hmid50: 0.0941; hmid90: 0.00275; hmid99: 2.6e-05
- phishing: hmid50: 0.0712; hmid90: 0.00163; hmid99: 1.48e-05
- codrna: hmid50: 0.105; hmid90: 0.00256
- ijcnn1: hmid50: 0.104; hmid90: 0.00256
- connect4: hmid50: 0.174; hmid90: 0.00518
- mushrooms: hmid50: 0.0167; hmid90: 0.000157; hmid99: 1.27e-06

**protein** (n 17766, d 356, K 3; target `cov_saga` 47.0 with 7/10). *Special*: the ill-conditioning comes from the
features, not from saturation (2 % of samples with `p_max > 0.99`; the curvature at `W_ref` is 0.62 of that at
`W = 0`); condition number 1.1e5 with no metric, 2.1e3 with the Hessian at 0 (the feature covariance alone gains
a factor 53); light per-sample tail (max/median 12.7). `table_adam` reaches `1e-3` at 12.5 passes, `1e-4` at 65,
and ends at 4.0e-5 (`q = 0.9625`, floor 30 passes per decade). *Best oracle*: 15.0 (`nrm_href`, `nrm_hlev16`,
`nrm_hbd90`); every normalized approximation 15.0 to 16.0. *Legal cost*: `n/16` uniform rows (1110 rows, about
`3d`) give 16.0 at the oracle point for 0.19 matrix pass per construction. Fewer rows fail: `n/64` (277 rows, fewer
than `d`) has condition number 3.8e4. `sketchysaga_ssn` draws `floor(sqrt(n)) = 133` rows per pass, fewer than `d`,
which plausibly explains its failure on protein (heuristic, not run).

**w8a** (n 49749, d 300, K 2; target `table_adam` 98.5 with 6/10). *Special*: saturation (75 % of samples with
`p_max > 0.99`, minority class 3 %), rare features (134 of 300 non-zero in fewer than 1 % of the rows), the heaviest
per-sample tail (max/median 2.8e5, mean/median 1.45e3) and the largest overshoot at `W = 0` (7.0e4). `table_adam`
reaches `1e-3` at 39.0 passes. *Best oracle*: `nrm_href` 24.0 (10/10). *Approximations at the oracle point*:
`clp_hmid90` 25.0 (7/10, at an edge of its box), `nrm_hmid90` 36.0 (7/10), `nrm_hbd90` 37.0 (6/10), `nrm_hlev4`
54.5 (9/10); `hlev16` and every uniform subsample fail. *Legal cost*: the whole Hessian is a single Gram matrix
(K = 2), 1 matrix pass per construction; curvature-weighted `n/4` rows 0.25. Only near-exact metrics work here
(condition number 2.4 reaches, 129 reaches slowly, 433 fails).

**sensorless** (n 58509, d 48, K 11; no published method reaches). *Special*: 11 coupled classes, 30 % saturated
samples, the largest solution (`|W_ref|_F` 56.7), a per-sample tail of 664 in the metric of the solution but 3.7e3
to 6.3e3 in the four other metrics of Table D1. `table_adam` reaches `1e-3` at 68.5 passes and ends at 7.7e-4. *Best oracle*:
`nrm_href` 16.5 (8/10), `lin_href_nus` 29.0 (10/10), `nrm_hmid90` 40.5 (10/10). With uniform batches every subsample
(condition number 34 to 2.2e5) and the class-block-diagonal (282) fail; with batches drawn by curvature the `n/16`
curvature-weighted Hessian reaches with 10/10 seeds (19.0 with the oracle law, 33.0 with the legal proxy
`tr(C_i) |x_i|^2`; Section 5). *Legal cost*: that metric costs 55/16 = 3.4 matrix passes per construction plus one
pass for the probabilities of all rows; the whole Hessian (the only metric that works with uniform batches) costs 55.
Whether 55 matrix passes plus about 40 passes counts as reaching depends on how the budget of 100 counts matrix
passes, which I did not check.


## 7. Deliverable: what limits `table_adam`, the best oracle, the cheapest legal approximation

Passes: ten-seed medians (seeds 10 to 19) of the registered procedure; oracle = metric from `W_ref`, not charged;
"mp" = matrix passes per construction of the metric under the rule of Section 6. Development results.

| dataset (target) | what limits `table_adam` (its median) | best oracle | cheapest legal-type approximation that works at the oracle point |
|---|---|---|---|
| protein (47.0) | metric (feature covariance, condition number 1.1e5; diagonals do not help) and so a slow cooldown, `q` 0.9625 (fails, 4.0e-5) | `nrm_href` 15.0 | `n/16` uniform rows: 16.0, 0.19 mp |
| w8a (98.5) | saturation (75 %) and rare features, per-sample tail 2.8e5; cooldown `q` 0.925, `1e-3` at 39.0 then 19.8 passes per decade (98.5, 6/10) | `nrm_href` 24.0 | whole Hessian at `0.9 W_ref`: `clp` 25.0 (7/10), `nrm` 36.0 (7/10); 1 mp |
| sensorless (none) | metric (11 coupled classes, condition number 5.6e4) and cooldown (fails, 7.7e-4) | `nrm_href` 16.5 (8/10); `nrm_href_nus` 20.0 (10/10) | `n/16` curvature-weighted rows AND gradient batches drawn by curvature: 19.0 with the oracle law, 33.0 with the legal proxy `tr(C_i) |x_i|^2` (both 10/10); 3.4 mp + 1 pass. With uniform batches no subsample works |
| shuttle (75.0) | saturation (61 %, smallest class 1.4e-4), per-sample tail 2.8e4 (fails, 5.7e-6) | `nrm_href` 15.0 | `n/16` curvature-weighted rows: 15.0; 1.3 mp + 1 pass |
| seismic (10.0) | cooldown in the tail: `1e-3` at 14.0, then 16.5 passes per decade (63.5) | `lin_href_rr` 11.0 (reshuffled batches) | none beats 10.0: every oracle with uniform batches 11.0 to 16.0, 6.5 to 8.0 passes to `1e-3` against 4.6 for the target |
| phishing (17.0) | cooldown floor (16.0 per decade measured, 23.8 floor; 56.0) | `lin_href_rr` 11.0 (reshuffled batches) | `n/16` uniform rows: `clp` 12.0, `nrm` 14.0; 0.06 mp |
| codrna (4.5) | first decades and tail: `1e-3` at 4.0 passes, then 2.8 per decade (12.5) | `lin_href` 7.5 | none beats 4.5 (best oracle 7.5; the normalized forms 10.0) |
| ijcnn1 (5.5) | first decades: `1e-3` at 5.0 passes, then 1.7 per decade (10.0) | `lin_href` 9.0 | none beats 5.5 (best oracle 9.0) |
| connect4 (10.0) | first decades and cooldown: `1e-3` at 7.0, then 3.8 per decade (18.5) | `lin_href` 9.0 | `n/16` curvature-weighted rows, linear step: 9.0 (uniform rows fail); 0.19 mp + 1 pass, so the margin of 1.0 is nearly used up |
| mushrooms (18.5) | the tail beyond `1e-5` (100 % saturated): 26.5 | `nrm_href` 17.0 | `n/16` curvature-weighted rows: 17.0, 0.06 mp; round one's `wcs_polar_strat` already gets 8.5 |
| mnist (14.0) | first decades and cooldown: `1e-3` at 9.0, 4.3 per decade (22.0) | not run (dense metric of size 7840 not built) | - |
| rcv1, realsim (9.0, 8.0) | first decades: `1e-3` at 7.5 (15.0) | not run (sparse) | - |


## 8. The three levers I believe in most, with their measured gains

Most promising first. Gains are ten-seed medians of oracle runs (metric not charged), development results; the
legal versions were not run (my task was to measure, not to design).

1. **Replace Adam's `V`, which in the tail is a noise level, by a Hessian-type matrix; keep the normalized step on
   a geometric cooldown far from the solution.** Under A5.1 the recurrences stay (`m`, `V`, step `P(V) m`): the
   statistic `S_t` becomes a curvature (the Hessian of some rows at the current point) and `P(V) = V^-1`
   (exponent 1, a qualifier). Measured, exact Hessian at the solution, `orc_nrm_href`, against the target and
   against `table_adam`: protein 15.0 (target 47.0; `table_adam` fails), w8a 24.0 (98.5; 98.5), shuttle 15.0 (75.0;
   fails), phishing 13.5 (17.0; 56.0), mushrooms 17.0 (18.5; 26.5), sensorless 16.5 with 8/10 (none reaches;
   fails). Diagonal metrics, including Adam's own `sqrt(v)` frozen at the solution, fail on 5 of 6 priority
   datasets: the lever is the matrix, not a better diagonal.
2. **Build that matrix cheaply: rows drawn by curvature `tr(C_i) |x_i|^2` (half uniformly), at least about `3d`
   of them, or the whole Hessian when `K = 2`; build it rarely; on sensorless also draw the gradient batches by
   these weights.** Measured at the oracle point (Tables C2 to C4): protein 16.0 (`n/16` uniform rows, 0.19
   matrix pass per construction), shuttle 15.0 (`n/16` curvature-weighted rows, 1.3 matrix passes; uniform rows
   fail), phishing 14.0 (`n/16` uniform rows, 0.06), w8a 36.0 normalized and 25.0 clipped, both 7/10 (whole Hessian
   at `0.9 W_ref`, 1 matrix pass), sensorless 33.0 with 10/10 (`n/16` curvature-weighted rows and batches drawn by
   the legal proxy, 3.4 matrix passes plus one pass; 19.0 with the oracle law). Refreshing an exact Hessian along
   the path did not help on any of the six datasets tried (Table C4), so a few constructions should be enough
   (not tested with a legal construction).
3. **Once the metric is right, let the step become linear near the solution.** The cooldown floor of the
   normalized step costs 2.4 to 2.8 passes per decade on codrna, ijcnn1 and connect4, where the linear step with
   the same metric needs 1.5 to 2.0: codrna 10.0 to 7.5, ijcnn1 10.0 to 9.0, connect4 10.0 to 9.0, which is below
   its target 10.0 (Table C3), and the same with the `n/16` curvature-weighted Hessian (Table C6; 0.19 matrix pass
   per construction, which with the passes needed to reach the construction point leaves little of the margin of
   1.0). With reshuffled batches the linear step reaches 11.0 on seismic and on phishing
   (13.0 and 14.0 with iid batches; Table C5). The clipped form (linear near the solution, length-limited far from
   it) gives the largest single gain on w8a with the approximate metric (25.0 against 36.0) but loses 1.0 to 7.0
   passes on protein and shuttle (Table C2): which switch works best is open.

What is **not** a lever in these measurements: a diagonal metric (Section 3, Tables C1, C2); damping the exact
metric (Table C5); refreshing the metric along the path (Table C4); curvature-weighted batches outside sensorless
(and shuttle with the linear step; Section 5). And no oracle reaches the target on seismic (best 11.0 against
10.0), ijcnn1 (9.0 against 5.5) or codrna (7.5 against 4.5): with the metric free of charge, 7 of the 10 dense
datasets I ran are below their targets (protein, w8a, sensorless, shuttle, phishing, mushrooms, connect4),
mushrooms and connect4 by 1.5 and 1.0 passes only, before any matrix pass is paid. An eighth would have to come
from MNIST, rcv1 or realsim, where I ran nothing (round one's `wcs_polar_strat` already gets 10.0 on MNIST against
14.0, and 8.5 on mushrooms).

## 9. What was not checked

- No legal method was run. The matrix passes of Section 6 are computed from the rule of `core.py`, not measured,
  and leave out the passes a legal method needs to reach the point where it builds its metric.
- The oracle runs start with the metric of the solution, which is wrong at `W = 0`. The path oracle (Table C4) was
  not better, but with one refresh schedule and one step scale per run.
- MNIST, rcv1, realsim, news20: no dense metric analysis and no oracle run (`Kd = 7840` on MNIST; sparse data for
  the others). Diagonal metric files exist for 13 datasets (`work/metrics/<dataset>_diag.npz`), but the diagonal
  oracle files (`orc_*_dg`) were only smoke-tested (rcv1, one configuration, one seed); on MNIST the diagonal
  `sqrt(v_ref)` (with `v` floored at its least positive value) has a scale of 1.8e10 because of empty pixels.
- Not run: the clipped form with the approximations on codrna, ijcnn1, connect4 and mushrooms, and the linear one
  on mushrooms, w8a, sensorless and shuttle; the
  curvature-weighted batches with metrics other than `href` and `hlev16`; a table started at zero without charging
  the initial pass; class-stratified batches and the polar step of round one's engine.
- Box edges: seven `clp` cells of Table C2 and the `rho` of six `lin_hrefd` and `lin_hrefd_rr` cells of Table C5
  are at an edge of the values tried; those cells may be limited by their boxes.
- The instrumented runs of `table_adam` (Section 2) are one seed (0) on three datasets (phishing, seismic,
  shuttle).
- How the budget of 100 passes counts matrix passes (it decides whether a whole Hessian of sensorless, 55 matrix
  passes, is affordable), and whether another primitive builds the same metric for less.
- Reproducibility: one cell was run twice (sensorless `orc_nrm_href`, re-run in the sweep of 20:29 after a change
  of the engine's hash, since restored): the same median, 16.5 with 8/10. Bit-exact replays across machines were
  not checked.
- Not opened, although on the reading list: `paper/adam/process/STATUS.md` ("Reviewed results"), the notes t1, t4
  (`t4_finite_sums.tex`), t6, n2, n3, `design_*.md`, `panel_judges.md`, `finalists_gate.md`, `lit_*.md`.
