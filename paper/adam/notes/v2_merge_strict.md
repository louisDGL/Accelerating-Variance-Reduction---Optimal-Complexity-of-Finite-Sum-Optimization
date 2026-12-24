# Second round, lineage `merge_strict`: one strict Adam-type method for the 13 datasets

Started 23 Dec 2026, 22:38 (round 1 of the lineage). Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2): the datasets were used to design the method. Status of each statement:
numerical unless labelled otherwise. Kinds of figures: "one run per seed, design seeds 0 and 1" (my quick loop),
"ten-seed median of the registered procedure, evaluator" (the figures that count, A6.3). The note is written as the
work goes; Section 0 is kept up to date.

## 0. Overview

**The task.** Build ONE strict Adam-type method for the 13 counted datasets from the four designs of the evening
(`adam_curv_psi`, `table_adam_fisher`, `tad_floor`, `adam_visit`): one estimator, one batch law, one step law, a
second moment whose shape follows a rule on the data dimensions, at most two tuned hyperparameters.

**The result.** `ms_adam_one_v2` (label strict, ONE tuned hyperparameter, engine `_ms_one_v2.py`). Evaluator's
count at `lam = 1/n`, gap 1e-6: **13 of 13** (feedback of 23:18, submission
`1223-230800_merge_strict_ms_adam_one_v2`; ten seeds of ten reach on every dataset; no failed job). At a gap of
1e-9: 10 of 13 (lost: w8a, connect4, mnist). Default rule instead of the tuned step: 12 of 13 (lost: mushrooms).
Geometric mean of figure / target: 0.527 over the 12 datasets that have a target. Version 1 (`ms_adam_one`) had 12
of 13 (w8a lost by 0.1). All of these are development results (A4.2): the method and its constants were adjusted
on these datasets, and the count is not a confirmation. V3_LINE

**What the method is** (Section 4). The estimator is a SAGA table that starts empty, read along a fresh
permutation with visit weights, after `min(32, n/(4b))` plain minibatch steps. The first moment is Adam's. The second moment is a
bias-corrected exponential average of a second moment of the per-sample gradient; one rule picks its shape: a
matrix when the data are dense and `d <= 4 b` (10 datasets: the model-label second moment on sampled rows, with
the exponent `1 - psi/2`, importance rows and clipping of `adam_curv_psi` and the edge form of `cc_curv_edge`), a
diagonal otherwise (rcv1, realsim, mnist: the table statistic, exponent 1/2 and relative eps of `adam_visit`).
It is a union of two code paths under a shape rule, not one formula: the one-formula candidate loses mnist (E3).
Of the four designs it uses two (`adam_curv_psi`, `adam_visit`) plus the edge form of the lineage cheapcurv;
`table_adam_fisher` and `tad_floor` contribute nothing to it.

**Where the gain comes from** (ladder of Section 4, ten-seed medians, one tuning per rung). Plain Adam: 0 of 13.
Only the estimator changed: 4 (codrna, ijcnn1, rcv1, realsim). Plus the table second moment with a relative eps: 7.
Plus the matrix second moment under the shape rule: 11. Plus the exponent rule: 11 (protein 20.5 to 10.5). Plus
the importance rows: 12 (shuttle, w8a, sensorless move most). Plus the edge form: 13.

**What an integrator can take, most useful first.**
1. The merged engine and its builder: `_ms_one_v2.py` is the cheapcurv engine with the table diagonal added by
   asserted patches (`make_engine.py <base> <out> <entry point>`); the shape rule is one line; the matrix shape
   gives the figures of `cc_curv_edge` on design seeds (E9) and the plain-Adam setting agrees with `adam.py` to
   rounding on five datasets (largest entrywise difference 1.1e-15, Section 4).
2. The guard `S = max(Tq, 0) n / n_seen` of the table statistic: without it the diagonal engine of `adam_visit`
   ends in not-a-number on realsim at `lam = 1e-2/n` (E9, one seed, two steps).
3. The burn-in also in the diagonal shape: rcv1 6.0 against 6.5 to 7.0 without (E4, design seeds); on the
   scoreboard rcv1 is 6.005 here and 6.506 for the sister merge `mf_merge3`, whose diagonal shape is the path of
   `adam_visit`, without burn-in (the other differences between the two files were not examined).
4. No importance rows in the diagonal shape: with them the diagonal shape diverges on mnist (E4).
5. The floor of `diag(V_hat)` raised with the dispersion, `(1 + psi)/2` instead of 1/2 (`ms_adam_one_v3`): removes
   the slow seeds of w8a, shuttle and sensorless on design seeds (E10 to E14); cost: the default rule is slower
   there. A constant floor of 1 breaks protein (Kronecker shape).
6. The reading of the w8a figure (Section 5): 20.78 or 15.42 is decided by whether the coarse step 0.05 reaches
   on the two tuning seeds; with the floor 0.5 w8a is irregular from `lr` 0.065 on.
7. Rows per feed (E5, E15): 1024 rows instead of `8 D` are worth 3 passes on protein and 0.3 to 1 on connect4,
   and make w8a irregular.

**What did not work.** The one-formula diagonal (curvature statistic, exponent `1 - psi/2`): mnist 26 to 29
passes against a target of 14 (E3). The Kronecker shape on sensorless and shuttle: not reached (E1). The batch law
of the matrix shape in the diagonal shape: divergence on mnist (E4). Any diagonal form at `lam = 1e-2/n` on rcv1 and
realsim: no run reaches 1e-6 in 100 passes (E8). A constant floor of 1: protein not reached or above 87 (E11).
Fewer curvature rows: w8a irregular (E6, E15). Importance share 0 in the matrix shape: better on protein, worse on
ijcnn1 and phishing, no rule supported (E7).

**Limits to keep in mind.** The constants are many and were adjusted on these 13 datasets (the file lists whose
they are); the shape threshold separates protein from mnist and nothing else; the w8a win depends on a tuning
draw; ranges over the ten seeds are wide on w8a (14.3 to 40.2) and shuttle (4.4 to 29.7); nothing was run on
fresh datasets, and `lam = 1e-2/n` is not measured for this method (Section 8).

## 1. Files

- Private copy of the harness: made with `bash adam/tools/dev_copy.sh merge_strict`. Engines
  `adam/bench/methods/_ms_one.py` (version 1) and `_ms_one_v2.py` (versions 2 and 3), method files
  `adam/bench/methods/ms_*.py`, scripts in `work/`.
- Kept in the repository: `adam/dev2/merge_strict/`: the two engines, the three submitted method files
  (`ms_adam_one.py`, `ms_adam_one_v2.py`, `ms_adam_one_v3.py`), the four rungs of the ladder (`ms_l1_table.py`,
  `ms_l2_tablestat.py`, `ms_l3_matrix_half.py`, `ms_l4_psi.py`), the scripts (`exp.py` the pooled runner,
  `check_adam.py`, `rowstats.py`, `sel.py`, `ladder_table.py`, `make_engine.py` which builds the merged engine from
  an engine of the `_curv.py` family by asserted textual patches), the lists of runs (`lists/e1.json` to
  `e15.json`) and the printed outputs as text (`outputs/`; E14 and E15 were run in the foreground and their
  figures are in this note only).
- Files of other lineages copied unchanged into the private copy (none was modified): `_curv.py`,
  `adam_curv_psi.py` (design_adam_curv); `_tas.py`, `adam_visit.py` (design_adam_sparse); `_amat.py`,
  `table_adam_fisher.py` (design_adam_matrix); `_tad.py`, `tad_floor.py` (design_adam_diag); `_cc_curv.py`,
  `cc_curv_edge.py` (cheapcurv, from its submission in the queue).
- Every command of this note is run from the root of the private copy, inside a cluster job
  (`python3 adam/tools/cluster.py submit -c 12 -t 20 -n merge_strict-<x> -- python3 work/exp.py work/<list>.json`).
  `work/exp.py` runs a list of (dataset, method file, cfg, seed) in a pool and prints, per run, passes + matrix
  passes at the first checkpoint with a relative gap of at most 1e-6, or the final gap.

## 2. What was merged, and from whom

- `adam_curv_psi` and its engine `_curv.py` (designer design_adam_curv): estimator (empty table, permutation part +
  importance part, mixture weights), matrix second moment fed by the model-label second moment (curvature),
  exponent rule `p = 1 - psi/2`, clipping. The merged engine `_ms_one.py` is that file with switches added.
- `adam_visit` and its engine `_tas.py` (designer design_adam_sparse): the diagonal second moment read off the
  table (squared back-projection, no charge), the relative epsilon, the visit weight (which `_curv.py` has under
  the name `rrw`: the two designers derived the same weight independently).
- Not merged in round 1: `table_adam_fisher` (class-block matrices, harmonic step: its shape is the candidate for
  dense data with many features, see Section 7) and `tad_floor` (gate and floor).

## 3. Log of the experiments (in order)

All figures of this section: one run per seed on the design seeds (0 and 1 unless said), stop at a relative gap of
1e-6, budget 100 passes; "p + m" = passes + matrix passes at the first checkpoint at or below 1e-6. Lists of runs:
`work/e1.json` ... in the private copy, copies in `adam/dev2/merge_strict/lists/`; printed outputs in
`adam/dev2/merge_strict/outputs/`.

**E1 (22:45). Is the burn-in of `adam_curv_psi` needed? Can sensorless and shuttle use the Kronecker shape?**
`python3 work/exp.py work/e1.json`; `adam_curv_psi` at the step selected in its designer's tree, with the override
`_burn: 0` (the table estimator from the first update, as `adam_visit`).

| dataset (lr) | with the 32 burn-in steps, seeds 0 / 1 | without (`_burn: 0`) |
|---|---|---|
| codrna (0.0459) | 2.72 / 2.72 | 3.76 / 3.76 |
| connect4 (0.0229) | 4.58 / 4.58 | 4.58 / 4.58 |
| ijcnn1 (0.0545) | 3.28 / 3.28 | 3.28 / 3.28 |
| mushrooms (0.617) | 9.55 / 9.54 | 8.24 / 8.24 |
| phishing (0.0917) | 7.37 / 7.37 | 9.81 / 8.54 |
| protein (0.0162) | 13.24 / 13.23 | 14.29 / 14.28 |
| seismic (0.109) | 5.59 / 5.59 | 5.59 / 5.59 |
| sensorless (0.259) | 89.65 / 89.52 | 89.86 / 97.43 |
| shuttle (1.23) | 10.69 / 9.73 | 12.63 / 11.66 |
| w8a (0.0459) | 20.79 / 20.78 | 21.87 / 20.78 |

Reading: the burn-in is worth about one pass on codrna, phishing, protein and shuttle, costs 1.3 on mushrooms, and
decides no dataset at these steps. It is kept (one estimator: empty table, burn-in, visit weights). Kronecker shape
forced (`_shape: kron`): sensorless not reached in 100 passes (gap 4.2e-6 / 5.5e-6 at `lr` 0.259), shuttle not
reached (gap 6.5e-3 / 4.1e-3): for K > 2 the full matrix on the gauge subspace is needed where it fits.
Same job, `adam_visit` with `eps_rel` fixed at 4 (its second tuned hyperparameter made a constant): mnist 19 / 16 /
14 / 13 / 16.5 passes for `lr` 0.566 / 0.673 / 0.8 / 0.951 / 1.131 (both seeds equal except the last: 17 and 16); rcv1
6.5 for `lr` 0.566 to 0.8, 7.0 above; realsim 5.5 for `lr` 0.566 and 0.673, 6.0 for 0.8 and 0.951, 6.5 for 1.131.

**E3 (22:48). Can the diagonal shape use the SAME statistic as the matrix shape (the model-label second moment, read
off the table), with the same exponent rule and no epsilon?** `python3 work/exp.py work/e3.json`; `adam_visit` with
the overrides `_second: curv`, `_expo: p` (step `lr m_hat / (V_hat + lam)^p`, `V` the exact diagonal of the curvature
at the table points).

| dataset | exponent | passes to 1e-6 by `lr` (seeds 0 / 1) |
|---|---|---|
| rcv1 | 1 | 0.0025: 16 / 16; 0.005: 8 / 8; **0.01: 6.5 / 6.5**; 0.02: 7.5 / 8; 0.04: 14 / 19; 0.08, 0.16: not reached |
| realsim | 1 | **0.0025: 5.5 / 5.5**; 0.005: 6.5 / 6.5; 0.01: 9 / 9; 0.02 and above: not reached |
| mnist | 1 | 0.0025: 87 / 87; 0.005: 44 / 44; 0.01: 26 / 26; 0.02 and above: not reached |
| mnist | 0.94 (the rule) | 0.005: 58 / 59; 0.01: 29 / 29; 0.02 and above: not reached |
| mnist | 0.5 | 0.1: 28 / 28; 0.2: 14 / 14; 0.4, 0.8: not reached |

Reading: on the two sparse datasets the curvature diagonal with the exponent 1 does as well as the statistic of
`adam_visit` (6.5 and 5.5; targets 9.0 and 8.0), with no epsilon and with the formula of the matrix shape. On mnist
it does not: 26 passes with the rule's exponent end, 14 (a tie with the target, not a win) with the exponent 1/2.
`beta2` 0.5 instead of 0.99 changes nothing (rcv1 6.5 / 6.5, realsim 9 / 9 at `lr` 0.01). **Consequence:** the
fully unified form "curvature statistic in both shapes, exponent `1 - psi/2`" wins 2 of the 3 diagonal datasets
and loses mnist; the diagonal shape of version 1 therefore keeps the statistic of `adam_visit` (observed-label
second moment, exponent 1/2, relative epsilon), which reaches the three.

**E4 (22:50 to 22:53). The merged engine.** `python3 work/exp.py work/e4.json`, `e4b.json`.
- Matrix shape: `ms_adam_one` gives the figures of `adam_curv_psi` to the last digit printed on the eight
  datasets compared (codrna 2.72 / 2.72, connect4 4.58 / 4.58, mushrooms 9.55 / 9.54, phishing 7.37 / 7.37, protein
  13.24 / 13.23, sensorless 89.65 / 89.52, shuttle 10.69 / 9.73, w8a 20.79 / 20.78): the code path is the same.
- Diagonal shape with the batch law of the matrix shape (importance share `psi/2`): **diverges on mnist** (7
  importance rows of 128, see the row statistics below; gap above 0.18 at 9 passes for the five steps 0.52 to
  1.04, then not-a-number). Cause (derived from the weights, not measured further): a row already visited in the
  pass is reached by the importance part only, so its weight is at least `b / b_imp = 128 / 7 = 18`; with the long
  steps of the diagonal shape the table correction of such a row is not small. Two bugs of mine were fixed on the way (a variable of the table statistic
  had the name of the mixture density; the probabilities of the batch were not computed when the importance share
  rounds to zero): the first runs of `e4.json` on the diagonal datasets are void.
- Diagonal shape with the plain permutation (`_order: rr`), mnist: 15 / 15 (`lr` 0.734), 13 / 13 (0.872), 13 / 13
  (1.037) with the burn-in; 15 / 15, 13 / 13, 13 / 14 without.
- rcv1 (importance share rounds to 0 there or is small; see the row statistics below): 6.0, 5.5, 6.0, 6.5, 6.5 for
  `lr` 0.519, 0.617, 0.734, 0.872, 1.037 (both seeds equal), default rule (0.8) 6.0; without the burn-in 6.5 to
  7.0 for the three steps tried. realsim: 5.5 for `lr` 0.519 to 0.872, 6.0 at 1.037, default 5.5.

**E5 (22:52). The cost of the curvature rows.** `python3 work/exp.py work/e5.json`; overrides `_rows_mult` (rows per
feed = `max(1024, rows_mult * D)`, `D` the dimension of the matrix: 8 in `adam_curv_psi`) and `_refresh_cap`.

| dataset (lr) | rows_mult 8 (as `adam_curv_psi`) | 4 | 2 (= 1024 rows flat here) |
|---|---|---|---|
| connect4 (0.0229) | 4.58 / 4.58 | 3.51 / 3.51 | 3.51 / 3.51 |
| protein (0.0162) | 13.24 / 13.23 | 10.66 / 10.66 | 10.27 / 10.27 |
| w8a (0.0459) | 20.79 / 20.78 | 18.94 / 28.33 | 23.99 / 18.81 |
| mushrooms, phishing, seismic, shuttle | (1024 rows in the three cases: same figures) | | |
| sensorless (0.259), seeds 0 to 3, feed at least every half pass | 89.65, 89.52, 123.77, 116.32 | 74.48, 272.65, 65.83, 82.96 | 65.27, 153.84, 37.29, 48.43 |
| sensorless (0.259), seeds 0 to 3, at least every pass | 72.08, 67.71, 107.03, 72.03 | 43.18, 85.74, 40.47, 64.36 | 79.51, 29.36, 90.92, 52.10 |
| sensorless (0.13), seeds 0 / 1 | | 78.76 / 74.26 | 48.49 / 48.47 |

Reading: fewer rows per feed lower the sum on connect4 (by 1.1), protein (by 3.0) and sensorless (the median of
four seeds goes from 103 to 57, under the budget of 100), change nothing on four datasets, and make w8a less
regular (one seed of two above the target 25 at this step). Tested further in E6.

**Row statistics (22:54).** `python3 work/rowstats.py <13 datasets>`: `psi = 1 - (mean |x|^2)^2 / mean |x|^4`, the
exponent `1 - psi/2`, the importance rows `round(b psi / 2)` and the shape picked by the rule (dense and `d <= 4b`).

| dataset | n | d | K | psi | exponent | importance rows of 128 | shape |
|---|---|---|---|---|---|---|---|
| mushrooms | 8124 | 112 | 2 | 0.707 | 0.647 | 45 | full |
| phishing | 11055 | 68 | 2 | 0.102 | 0.949 | 7 | full |
| codrna | 59535 | 8 | 2 | 0.020 | 0.990 | 1 | full |
| shuttle | 43500 | 9 | 7 | 0.940 | 0.530 | 60 | full |
| ijcnn1 | 49990 | 22 | 2 | 0.258 | 0.871 | 16 | full |
| protein | 17766 | 356 | 3 | 0.121 | 0.939 | 8 | Kronecker ((K-1) d = 712 > 512) |
| w8a | 49749 | 300 | 2 | 0.951 | 0.524 | 61 | full |
| seismic | 78823 | 50 | 3 | 0.653 | 0.674 | 42 | full |
| connect4 | 67557 | 126 | 3 | 0.588 | 0.706 | 38 | full |
| sensorless | 58509 | 48 | 11 | 0.995 | 0.503 | 64 | full |
| rcv1 | 20242 | 47236 | 2 | 0.000 | (diagonal: 1/2) | 0 | diagonal (sparse) |
| realsim | 72309 | 20958 | 2 | 0.0015 | (diagonal: 1/2) | 0 | diagonal (sparse) |
| mnist | 60000 | 784 | 10 | 0.117 | (diagonal: 1/2) | 0 (7 by the matrix law) | diagonal (d > 4b) |

**E4c (22:55). Version 1 as submitted, diagonal datasets, seeds 0, 1, 2.** `python3 work/exp.py work/e4c.json`
(`ms_adam_one`: diagonal shape with the plain permutation, the burn-in, `eps_rel = 4`).
mnist: 25, 21, 18, 15, **13, 13**, 19.5 passes for `lr` 0.436, 0.519, 0.617, 0.734, 0.872, 1.037, 1.234 (the three
seeds equal up to one pass); default rule (0.8): 14 / 14 (a tie with the target, not a win). rcv1: 6.5, 6.0, 5.5,
6.0, 6.5, 6.5, 7.0; default 6.0. realsim: 6.0 at 0.436, 5.5 from 0.519 to 0.872, 6.0 above; default 5.5.

**E6, E7 (22:56 to 22:58). Rows per feed and importance share, more seeds.** `work/e6.json`, `work/e7.json`
(`ms_adam_one`, matrix shape = `adam_curv_psi`, overrides `_rows_mult`, `_imp_share`).

| w8a, `lr` | 2400 rows (rows_mult 8), seeds 0 to 3 | 1200 rows (4), seeds 0 to 3 | 1024 rows (2), seeds 0 to 5 |
|---|---|---|---|
| 0.0386 | 22.95, 24.03, 22.94, 22.95 | 21.03, 19.98, 21.02, 21.02 | 20.88, 26.07, 20.88, 20.88, 20.88, 20.88 |
| 0.0459 | 20.79, 20.78, 20.78, 20.78 | 18.94, 28.33, 18.94, 18.94 | 23.99, 18.81, 17.77, 18.80, 18.81, 18.81 |
| 0.0545 | 18.66, 18.66, 18.65, 18.66 | 16.85, 16.85, 16.85, 15.81 | 16.73, 49.90, 102.75, 16.73, 37.47, 16.73 |
| 0.0648 | 15.42, 16.49, 27.26, 25.11 | | 96.52, 39.53, 25.03, 47.82 |
| 0.0917 | | | not reached (4 seeds) |

Reading (w8a; the target moved to 20.68 during the evening, see Section 5): the passes fall as the step grows until
a threshold above which some seeds become slow, and that threshold comes earlier with fewer curvature rows. With
2400 rows the step 0.0545 gives 18.66 on four seeds of four, below the new target, where the step selected by the
registered procedure (0.0459) gives 20.78, above it by 0.1.
Other datasets with 1024 rows flat (`_rows_mult: 2`), seeds 0 / 1: connect4 3.51 for `lr` 0.016 to 0.032 (4.58 with
2016 rows); protein 10.27 at `lr` 0.0162, 12.44 at 0.0115 and 0.0229, 15.8 / 16.8 at 0.0081, 35 at 0.032 (13.24 with
2848 rows); sensorless (all 55 Gram matrices), `lr` 0.13, eight seeds 0 to 7: 48.5, 48.5, 51.3, 51.2, 112.8, 45.6,
48.5, 48.4; `lr` 0.109: 59.7, 54.1, 56.8, 70.7; `lr` 0.154: 76.4, 48.5, 82.0, 42.8; `lr` 0.26: 65, 154, 37, 48;
`lr` 0.37: not reached. Not adopted: the edge form of the lineage cheapcurv does much better on sensorless (below),
and its author reports that it needs the 3840 rows there.
Importance share set to 0 in the matrix shape (`_imp_share: 0`), four seeds, against the share `psi/2`: codrna 2.72
(same); ijcnn1 3.80 against 2.76 to 3.28; phishing 7.95, 8.54, 7.96, 9.15 against 7.37, 7.37, 7.37, 7.96; protein
11.84 against 13.23 (better without). No rule "importance rows only above a dispersion" is supported: kept as is.

**E8 (23:04). `eps_rel` 1 against 4 in the merged engine; the diagonal shape at `lam = 1e-2/n`.** `work/e8.json`.
- `ms_adam_one` with `eps_rel: 1` (and the burn-in), seeds 0 / 1: mnist 17 / 17, 14 / 14, **13 / 12**, 14 / 13,
  19 / 17 for `lr` 0.259, 0.308, 0.367, 0.436, 0.519; rcv1 7.0 / 7.5, 6.5, **6.0**, 6.5, 6.5; realsim 5.5 up to
  0.436, 6.0 at 0.519. Level with `eps_rel = 4` (mnist 13, rcv1 5.5 to 6.0, realsim 5.5); 1 is the centre of
  `adam_visit`'s box and is not a value I chose, so version 2 takes it.
- `lam = 1e-2/n`, rcv1 and realsim, 100 passes, seeds 0 / 1 (`adam_visit` with overrides): **no diagonal form
  reaches 1e-6.** Statistic of `adam_visit`, `eps_rel = 1`: rcv1 gap 6.6e-5, 1.3e-5 / 8.3e-6, 6e-4, 6e-3 at 100
  passes for `lr` 0.1, 0.2, 0.4, 0.8; realsim 2.8e-5 at `lr` 0.1, **not-a-number after 8 to 10 passes** at 0.2,
  0.4, 0.8. `eps_rel = 4`: rcv1 5e-5 (0.4), 2e-3 (0.8), 9e-3 (1.6); realsim 1.5e-6 (0.4, both seeds: the closest),
  not-a-number or 4e-4 (0.8), not-a-number or 5e-3 (1.6). Curvature diagonal with exponent 1 (the form of E3):
  diverges or stays at a gap above 0.2 for every step tried (0.005 to 0.08) on both datasets; smaller steps not
  tried. The unified form of E3 does not rescue the diagonal shape at the small regularization.

**E9 (23:07). Version 2.** `work/e9.json`; engine `_ms_one_v2.py` = `_cc_curv.py` of the lineage cheapcurv + the
same patches (`work/make_engine.py`).
- Matrix shape against `cc_curv_edge` (its submitted file, same switches), seeds 0 / 1, same `lr`: identical
  figures on the seven datasets compared: connect4 3.62 / 4.17, mushrooms 9.55 / 9.54, protein 13.24 / 13.23,
  seismic 5.32 / 5.32, sensorless 13.21 / 36.98 (`lr` 0.259), shuttle 4.94 / 14.92 (`lr` 1.23), w8a 60.65 / 28.36
  (`lr` 0.0771, the step the evaluator's tuning selected for `cc_curv_edge`, entered here with four digits: the
  ten reporting seeds of the evaluator give 14.3 to 16.5 on eight seeds, 27.3 and 40.2 on two: at this step w8a is
  in the irregular regime of E7).
- Diagonal shape (`eps_rel = 1`, burn-in), seeds 0, 1, 2: mnist 14, 14, 14 (`lr` 0.308); 13, 12, 12 (0.367); 14,
  13, 13 (0.436); default rule (0.4) 13 / 12. rcv1 6.5 (0.308), 6.0 (0.367), 6.5 (0.436); default 6.0. realsim 5.5
  (6.0 on one seed at 0.436); default 5.5.
- **The guard of the table statistic.** realsim, `lam = 1e-2/n`, seed 0, `eps_rel = 1`, no burn-in (the estimator
  of `adam_visit`): `adam_visit` ends in not-a-number after 9 to 10 passes at `lr` 0.2 and 0.4; the merged engine,
  whose only functional difference there is `S = max(Tq, 0) n / n_seen` (the running sum of squared
  back-projections is clipped at zero before the square root), runs the 100 passes: gap 2.2e-6 (`lr` 0.2) and
  4.0e-4 (0.4). Reading (derived from the code, one seed): the table statistic is a running sum of differences;
  where every row carrying a feature has a residual near zero, rounding leaves a small negative entry, and
  `sqrt` of the averaged statistic is then not a number.

**E10, E11 (23:12 to 23:17). The floor of the diagonal of the matrix second moment.** `work/e10.json`,
`work/e11.json`; `ms_adam_one_v2` with the override `_diag_floor`. The engine of design_adam_curv keeps
`diag(V_hat)` at or above `diag_floor` times the exact diagonal of the curvature at the table points (that
diagonal is kept up to date with every row written, at no charge); `adam_curv_psi`, `cc_curv_edge` and versions 1
and 2 use 0.5.

| w8a, `lr` | floor 0.5 (version 2), seeds 0 to 3 | floor 1.0, seeds 0 to 3 | floor 1.0, seeds 4 to 7 | floor 2.0, seeds 0 to 3 |
|---|---|---|---|---|
| 0.0545 | (E7, 2400 rows without the edge form: 18.66 on four seeds) | 20.78, 20.78, 20.78, 20.78 | | |
| 0.0648 | 15.42, 16.49, 42.33, 22.95 | 18.66, 18.66, 18.65, 18.66 | | 52.0, 54.2, 52.0, 55.3 |
| 0.0771 | 60.65, 28.36, 32.63, 15.41 | 16.50, 15.41, 16.49, 16.49 | 16.49, 16.50, 16.50, 16.49 | 44.5, 45.6, 44.5, 46.7 |
| 0.0917 | 28.36, 18.65, 98.33, not reached | 14.33, 14.33, 14.33, 14.33 | 16.50, 15.41, 15.41, 15.41 | 38.0, 39.1, 37.0, 40.2 |
| 0.1091 | | 13.25, 45.58, 67.08, 32.64 | | |

Other datasets, floor 1.0 against 0.5 (seeds 0 / 1 unless said):
- shuttle: floor 1.0, six seeds 0 to 5: 6.00, 5.46, 6.54, 5.46, 7.02, 6.54 (`lr` 1.04); 6.00, 5.46, 6.00, 7.54, 7.01,
  5.99 (1.23); 6.00, 5.46, 5.46, 7.54, 5.46, 6.00 (1.47); 6.53, 5.99, 30.74, 4.94, 6.00, 42.31 (1.75). Floor 0.5 at
  1.23, the same six seeds: 4.94, 14.92, 4.94, 4.41, 39.15, 39.14.
- sensorless: floor 1.0, seeds 0 to 3: 24.6, 25.7, 23.5, 24.6 (`lr` 0.218); 23.6, 20.0, 22.3, 20.1 (0.259); 20.0,
  20.0, 18.9, 17.7 (0.308); 24.5, 15.5, 15.5, 16.7 (0.367). Floor 0.5 at 0.259: 13.21, 36.98, 13.20, 14.35.
- codrna: 3.76 / 4.79 at the step of version 2 and 3.76 to 4.79 for the four larger steps tried, against 2.72.
  phishing: 8.55 / 8.55 against 7.37 / 7.37, and worse above (10.8 to 16.6; one run not reached at 0.183).
  ijcnn1 3.28 to 3.80 against 3.28. connect4 4.17 (same). seismic 5.32 to 5.84 against 5.32. mushrooms 9.55 / 8.84
  at 0.617, 8.85 / 8.85 at 0.734, irregular above (12.4, 23.0, one run not reached).
- **protein (Kronecker shape): the floor 1.0 breaks it.** Not reached in 100 passes for `lr` 0.0115 to 0.0193
  (gap 1.3e-6 to 1.2e-5), 115 / 120, 102 / 106 and 87 / 93 passes + matrix passes for 0.0229, 0.0273, 0.0324,
  against 13.24 / 13.23 with the floor 0.5.

Reading: with the floor 0.5 w8a, shuttle and sensorless have slow seeds from a step threshold that lies below the
step the tuning selects (the evaluator's ten seeds of version 2: w8a 14.3 to 40.2, shuttle 4.4 to 29.7). With a
floor of 1 the seeds agree within 2.2 on w8a (steps 0.0545 to 0.0917, four to eight seeds), 2.1 on shuttle (1.04 to
1.47, six seeds) and 3.5 on sensorless (0.218 to 0.308, four seeds). The price: one pass on codrna and phishing,
a slower sensorless at its best step (17.7 to 20.0 against 13.2 to 14.4 on the three regular seeds of four with
the floor 0.5), and protein is broken. A floor of 2 is regular and slow.

**E12 (23:23). A floor that follows the dispersion: `diag_floor = (1 + psi) / 2`.** `work/e12.json`; override
`_diag_floor` set by hand to `(1 + psi) / 2` with four digits (codrna 0.51, phishing 0.55, protein 0.56, ijcnn1
0.63, connect4 0.79, seismic 0.83, mushrooms 0.85, shuttle 0.97, w8a 0.98, sensorless 0.997), four steps around
the step of version 2, seeds 0 / 1 (0 to 3 on w8a, shuttle, sensorless).
- Unchanged at the step of version 2: codrna 2.72 / 2.72 (0.0386 to 0.0545), ijcnn1 3.28 (four steps), protein
  13.24 / 13.23 (0.0162; 14.28 at 0.0136, 13.24 at 0.0193, 14.28 / 16.73 at 0.0229), seismic 5.32 (0.0917 to 0.130),
  connect4 4.17 (0.0229 to 0.0324), mushrooms 9.56 / 9.55 (0.617; 8.85 / 11.18 at 0.734; 9.96 / 52.4 at 0.872).
- phishing: 6.78 / 7.36 (0.0771), 8.55 / 8.54 (0.0917, where version 2 gives 7.37 / 7.37), 9.14 / 8.55 (0.109), 11.99
  (0.130): a floor of 0.55 instead of 0.5 moves the figure by one checkpoint at a given step.
- w8a, seeds 0 to 3: 20.79, 20.78, 20.78, 20.78 (0.0545); 18.66, 18.66, 18.65, 18.66 (0.0648); 16.50, 15.41, 16.49,
  16.50 (0.0771); 15.42, 15.41, 14.33, 14.33 (0.0917); 13.25, 96.17, 14.33, 14.33 (0.109).
- shuttle, seeds 0 to 3: 6.54, 5.46, 5.99, 5.46 (1.04); 19.14, 5.46, 5.46, 6.53 (1.23); 6.00, 9.65, 5.99, 9.65
  (1.47); one run not reached at 1.75, two at 2.08.
- sensorless, seeds 0 to 3: 22.4, 26.9, 25.7, 21.2 (0.218); 21.2, 21.2, 21.2, 18.9 (0.259); 20.0, 17.7, 18.9, 16.7
  (0.308); 18.9, 23.5, 29.1, 15.5 (0.367); 38.2, 21.2, 15.5, 14.3 (0.436).
- A remark on these figures: they are quantized by the checkpoints, and they are sensitive to the last digits of
  a constant. w8a, floor 0.5, seeds 0 / 1: 60.65 / 28.36 at `lr` 0.07711 (E9 and E10, two jobs) and 27.27 / 24.03 at
  `lr` 0.0771 (this job). w8a, floor rule, `lr` 0.0917, seed 1: 15.41 with 0.091698 and 20.78 with 0.0917.

**E13 (23:27). The floor rule at a gap of 1e-9 and at `lam = 1e-2/n`.** `work/e13.json` (the runner prints the
first checkpoint at or below the stop gap from this job on; before, it printed the 1e-6 checkpoint whatever the
stop gap, so the four "1e-9" lines at the end of `outputs/e12.out` are 1e-6 figures).
- w8a to 1e-9, seeds 0 to 3. Floor rule: 33.7, 32.6, 37.0, 32.6 (`lr` 0.0648); 29.4, 27.3, 33.7, 29.4 (0.0771);
  28.4, 26.2, 30.5, 26.2 (0.0917). Floor 0.5: 33.7, 28.4, 34.8, 37.0; 32.6, 35.9, 31.6, 96.2; 39.1, 31.6 and two
  runs not reached. The target at 1e-9 is 22.07: neither form is below it.
- `lam = 1e-2/n`, seeds 0 / 1, the step of version 2 at `lam = 1/n` times 0.5, 1, 2. mushrooms: floor rule 19.4,
  14.8 / 13.5, 13.5 / 14.8; floor 0.5: 19.4, 16.0, 14.7. seismic: 5.3 to 7.4 in both. w8a: floor rule 77.9 / 77.9
  (0.0386), **42.3 / 42.3** (0.0771), not reached (0.154); floor 0.5: 63.9 / 63.9, not reached / 35.9, not reached.
  shuttle: no run reaches 1e-6 in 100 passes (best gap 6e-5 to 2e-3, both floors). sensorless: floor 0.5 reaches on
  one run of six (94.0 at 0.218, seed 0); floor rule on none (best gap 5.5e-6 at 0.436).

**E14 (23:29). Version 3 as submitted** (`ms_adam_one_v3.py`: the floor rule computed in the method file, engine
unchanged), `work/e14.json`, run in the foreground. Design seeds 0 / 1 (0 to 3 on three datasets), one step each.
codrna 2.72 / 2.72 (0.0459; default rule 2.72 / 2.72); connect4 4.18 / 4.17 (0.0229); ijcnn1 3.28 / 3.28 (0.0545);
mushrooms 9.56 / 9.55 (0.617; default 30.2 / 31.4); phishing 7.38 / 8.54 (0.0771); protein 13.24 / 13.23 (0.0162;
default 26.8 / 36.4); seismic 5.84 / 5.32 (0.0917); sensorless 18.9, 16.7, 20.0, 17.7 (0.308; default 65.6 / 74.7);
shuttle 6.54, 6.53, 5.46, 5.99 (1.04; default 48.7 / 43.4); w8a 15.42, 15.41, 15.41, 15.41 (0.0917; default 19.74 /
19.74). Diagonal datasets, version 3 against version 2 at the same step: mnist 13 / 12 and 13 / 12 (0.367), rcv1
6.01 / 6.01 and 6.01 / 6.01 (0.367), realsim 5.50 / 5.50 and 5.50 / 5.50 (0.308): the same code path.
Reading: the default rule `lr = 0.03 * 2^psi` is slower with the floor rule on the heavy-tailed datasets (the
evaluator's ten-seed default figures of version 2: w8a 18.66, shuttle 29.73, sensorless 38.36, protein 26.76).

**E15 (23:31). Fewer curvature rows per feed with the floor rule** (`work/e15.json`, foreground; `ms_adam_one_v3`
with `_rows_mult` 4 or 2 instead of 8; rows per feed = `max(1024, rows_mult * D)`).
- connect4 (1024 rows in both cases): 4.91 / 4.90 (`lr` 0.0162), 3.85 / 3.84 (0.0229 and 0.0324), against 4.17 with
  2016 rows. To 1e-9: 15.95 / 18.02 and 10.68 / 14.89 with 1024 rows, 14.59 / 14.58 and 12.38 / 11.27 with 2016
  (`lr` 0.0229 and 0.0324): no gain at 1e-9 (target 8.915).
- protein: 1424 rows (`rows_mult` 4): 12.89 / 14.05, 10.66 / 10.66, 12.89 / 12.90 for `lr` 0.0115, 0.0162, 0.0229;
  1024 rows: 12.44 / 12.44, **10.27 / 9.16**, 12.44 / 13.55; against 13.24 with 2848 rows.
- sensorless, seeds 0 to 3: 1920 rows: 21.9, 24.0, 19.7, 17.6 (0.259); 15.4, 16.5, 20.8, 16.5 (0.308); 16.5, 19.7,
  16.5, 21.9 (0.367). 1024 rows: 15.8, 16.9, 17.9, 22.1 (0.259); 17.9, 22.1, 16.9, 18.9 (0.308); 32.5, 25.2, 22.1,
  51.2 (0.367).
- **w8a turns irregular again**, seeds 0 to 3: 1200 rows: 16.9, 30.4, 16.9, 15.8 (0.0648); 33.5, 14.8, 66.9, 21.0
  (0.0771); 13.7, 42.9, not reached, 12.7 (0.0917). 1024 rows: 16.7, 31.3, 16.7, 16.7 (0.0648); 15.7, 15.7, 14.7,
  14.7 (0.0771); 77.9, 42.6, 31.3, 46.8 (0.0917).
Reading: fewer rows are worth 3 on protein and 0.3 on connect4 and w8a needs its 2400 rows even with the floor.
No rule on the number of rows is proposed here (the lineage cheapcurv measures one: `cc_curv_rows2`).

## 4. The method, its check against plain Adam, and the ladder (protocol A5.1 a)

**The method (`ms_adam_one_v2`, label strict; the docstring of the file is the full statement).** One engine
(`_ms_one_v2.py`), one tuned hyperparameter (`lr`), the three recurrences of Adam.
- `g_t`, one estimator for all data: a SAGA table that starts empty, read on the next rows of a fresh permutation
  per pass, the correction weighted by the share of the rows not yet visited in the pass; before that,
  `min(32, n/(4b))` plain minibatch steps that are not written in the table. Batch 128.
- `m_t = 0.9 m_{t-1} + 0.1 g_t` with the bias correction (Adam's).
- `V`: a bias-corrected exponential average of a second moment of the per-sample gradient, whose **shape is
  chosen by one rule on (d, b, density)**: a MATRIX if the data are dense and `d <= 4 b`, a DIAGONAL otherwise.
  - Matrix shape (10 datasets): the label is drawn from the model (the Fisher matrix, equal to the Hessian of the
    loss), on `max(1024, 8 D)` sampled rows at the current iterate; full on the gauge subspace if `(K-1) d <= 512`
    (built in the edge form of the lineage cheapcurv: at most 2 class pairs per row), a Kronecker product
    otherwise (protein); `beta2 = 0.5` per feed, feeds at updates 0, 8, 16, 32, ... and at least every half pass.
    Charged: the residuals of the rows as gradients, the Gram matrices as matrix passes. In this shape
    `round(b psi / 2)` rows of each batch are drawn by importance and weighted by the inverse mixture density.
  - Diagonal shape (rcv1, realsim, mnist): the observed label, over the rows of the table (the statistic of
    `adam_visit`), fed at every update with `beta2 = 0.99`, no charge.
- Step: matrix shape `W <- W - c_t lr (V_hat + lam I)^(-p) m_hat` with `p = 1 - psi/2` and `c_t <= 1` clipping the
  root-mean-square change of the logits to 1; diagonal shape `W <- W - lr m_hat / (sqrt(V_hat) + eps_t)` with
  `eps_t = sqrt(mean of the positive entries of V_hat)`, projected on the gauge subspace.
- `psi = 1 - (mean |x|^2)^2 / mean |x|^4` (no charge). Default rule: `lr = 0.03 * 2^psi` (matrix), 0.4 (diagonal).
- What it is not: it is a union of two code paths under a shape rule, not one formula. E3 measured the one-formula
  candidate (curvature statistic and exponent `1 - psi/2` in both shapes): it wins rcv1 and realsim and loses
  mnist. The threshold `d <= 4 b` separates protein (d = 356) from mnist (d = 784) and any value between 2.8 b and
  6.1 b gives the same shapes on the 13 datasets: it was adjusted on them.

**Check against plain Adam (numerical).** Plain minibatch Adam is the setting `_ms_one_v2.ADAM` of the switches
(estimator "minibatch", order "iid", second "grad2", shape "diag", exponent 0.5, beta1 0.9, beta2 0.999, bias
correction, eps 1e-8, schedule "inv", no clipping, no gauge projection). Command (cluster job):
`python3 work/check_adam.py _ms_one_v2 phishing shuttle rcv1`; it runs the engine in that setting and the roster
file `adam/bench/methods/adam.py` at `lr_0 = 0.02` for 4 passes on seeds 0 and 10 and compares. Result
(`outputs/chk2.out`; `outputs/chk.out` for the engine of version 1, same figures): the same number of updates
(345, 1359, 632), the same gradients charged, 7 checkpoints; largest entrywise difference of the final iterates
2.8e-16 and 2.2e-16 (phishing, largest entry 0.74), 8.9e-16 and 1.1e-15 (shuttle, largest entry 4.0), 6.7e-16 and
4.4e-16 (rcv1, largest entry 2.8); largest difference of the recorded gaps 1.0e-16. Same check at 23:38 on mnist
and protein (`python3 work/check_adam.py _ms_one_v2 mnist protein`, `outputs/chk3.out`): 1875 and 555 updates, the
same gradients charged, largest entrywise difference 8.9e-16 and 7.8e-16 (mnist, largest entry 1.6), 1.4e-16 and
1.9e-16 (protein, largest entry 0.40), largest difference of the recorded gaps 2.8e-16. Not checked: more than 4
passes, another `lr_0`, the eight other datasets.

**Ladder from plain Adam to the method** (ten-seed medians of the registered procedure, passes + matrix passes to
1e-6; rungs 1 to 4 run in my private copy with `python3 adam/bench/drive.py submit --stage A --methods
ms_l1_table,ms_l2_tablestat,ms_l3_matrix_half,ms_l4_psi --only <datasets>` and read with
`python3 work/ladder_table.py <the evaluator's tree>`; rungs 5 and 6 are the evaluator's cells; rung 0 is read from
the stored stage A results of the repository with `python3 adam/tools/dev_score.py --methods adam`). Each rung has
one tuned `lr`. "fail" = fewer than six seeds of ten reach in 100 passes. On rcv1, realsim and mnist rungs 2 to 6
are the same code path, so their cells are those of version 2.

| rung | what is added | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist | below target |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | best published method | 13.18 | 12.54 | 4.501 | 74.61 | 5.502 | 32.75 | 20.68 | 10 | 7.085 | none | 9.003 | 8 | 14 | |
| 0 `adam` | plain minibatch Adam | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail | fail | 0 |
| 1 `ms_l1_table` | only `g_t` changes: the table estimator with visit weights and burn-in | 72.51 | fail | 4.002 | fail | 3.502 | fail | fail | 28 | 36 | fail | 7.005 | 6 | 69.5 | 4 |
| 2 `ms_l2_tablestat` | `V` fed by the per-sample second moment of the table, `beta2` 0.99, relative eps, gauge, constant step (the diagonal shape everywhere) | 17.51 (8/10) | 20.01 | 3.751 | fail | 3.502 | fail | fail | 5.5 | 5.5 | fail | 6.005 | 5.501 | 12 | 7 |
| 3 `ms_l3_matrix_half` | shape rule: matrix `V` from the model-label second moment, `beta2` 0.5 per feed, clipping; exponent 1/2 | 11.77 | 8.552 | 2.722 | 65.88 | 3.542 | 20.46 | 29.94 | 5.104 | 5.164 | fail | 6.005 | 5.501 | 12 | 11 |
| 4 `ms_l4_psi` | exponent `1 - psi/2` | 11.17 | 8.543 | 2.721 | 58.31 | 3.802 | 10.54 | 25.61 | 5.104 | 5.164 | fail | 6.005 | 5.501 | 12 | 11 |
| 5 (`adam_curv_psi` cells) | importance rows, share `psi/2` | 9.546 | 7.374 | 2.72 | 14.76 | 3.283 | 13.22 | 20.78 | 5.591 | 4.576 | 104.6 | 6.005 | 5.501 | 12 | 12 |
| 6 `ms_adam_one_v2` | edge form of the curvature feed | 9.546 | 7.374 | 2.72 | 5.994 | 3.283 | 13.22 | 15.42 | 5.32 | 4.176 | 16.12 | 6.005 | 5.501 | 12 | 13 |

Reading of the ladder (development results, one tuning each):
- Plain Adam reaches 1e-6 on no dataset in 100 passes. Changing only the estimator (rung 1) is already below the
  target on codrna, ijcnn1, rcv1 and realsim: on these four the gain is variance reduction alone.
- The second moment of the table with a relative eps (rung 2) adds seismic, connect4 and mnist.
- The matrix second moment (rung 3) adds mushrooms, phishing, shuttle and protein; the exponent rule (rung 4)
  halves protein (20.46 to 10.54) and changes no count; w8a and sensorless are still lost.
- The importance rows (rung 5) are what the heavy-tailed datasets need (shuttle 58.3 to 14.8, w8a 25.6 to 20.8,
  sensorless from fail to 104.6); they cost on protein (10.54 to 13.22) and seismic (5.10 to 5.59).
- The edge form (rung 6) lowers the charge of the feeds for K > 2 (shuttle 14.8 to 6.0, sensorless 104.6 to 16.1)
  and, through the tuning, w8a (see Section 5).
- Rungs 1 to 4 were run in my copy only (not by the evaluator); the selected steps are in
  `adam/dev2/merge_strict/outputs/ladder.txt`.

## 5. Results (the evaluator's figures are the ones that count, A6.3)

Targets: the best published method per dataset on the evaluator's scoreboard. They moved during the evening
(published baselines added by the lineage base_published and measured by the evaluator: `bp_ssn_bns`,
`bp_ssn_bns_c20`): w8a went from 25 to 20.68 after version 1 was designed.

| | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist | count |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 13.18 | 12.54 | 4.501 | 74.61 | 5.502 | 32.75 | 20.68 | 10 | 7.085 | none reaches | 9.003 | 8 | 14 | |
| `ms_adam_one` (v1), evaluator | 9.546 | 7.374 | 2.72 | 14.76 | 3.283 | 13.22 | **20.78** | 5.591 | 4.576 | 104.6 | 6.005 | 5.501 | 13 | **12** |
| `ms_adam_one_v2`, evaluator | 9.546 | 7.374 | 2.72 | 5.994 | 3.283 | 13.22 | 15.42 | 5.32 | 4.176 | 16.12 | 6.005 | 5.501 | 12 | **13** |
| v2: range over the ten seeds | 8.84 to 9.96 | 7.36 to 8.55 | 2.72 | 4.40 to 29.68 | 2.76 to 3.28 | 11.83 to 13.24 | 14.33 to 40.17 | 5.32 | 3.63 to 4.18 | 14.36 to 22.32 | 6.005 to 6.506 | 5.501 | 12 to 13 | |
| v2: selected `lr` | 0.617 | 0.0917 | 0.0459 | 1.23 | 0.0545 | 0.0162 | 0.0771 | 0.0917 | 0.0229 | 0.218 | 0.367 | 0.308 | 0.367 | |
| v2 at 1e-9 (target) | 11.2 (14.37) | 13.16 (15.84) | 4.531 (7.502) | 19.14 (78.92) | 4.322 (10) | 19.17 (37) | **29.42 (22.07)** | 8.425 (16) | **10.73 (8.915)** | 24.54 (none) | 10.01 (14) | 9 (13.03) | **24 (22.5)** | 10 |
| v2, default rule | **31.42** | 10.82 | 2.72 | 29.73 | 3.283 | 26.76 | 18.66 | 6.882 | 4.167 | 38.36 | 6.005 | 5.501 | 12 | 12 |

- Version 1, submission `1223-225549_merge_strict_ms_adam_one` (feedback written 23:06): 12 of 13, w8a lost by 0.1
  (20.78 against 20.68); with the study baselines 12; at 1e-9 10; default rule 12; ratio 0.5931; no failed job; ten
  seeds of ten reach everywhere; sensorless at 104.6.
- Version 2, submission `1223-230800_merge_strict_ms_adam_one_v2` (feedback written 23:18): **13 of 13**; with the
  study baselines 13; at 1e-9 10 (lost: w8a, connect4, mnist); default rule 12 (lost: mushrooms); geometric mean of
  figure / target 0.5269 over the 12 datasets that have a target; no failed job; no selection at the edge of the
  box; ten seeds of ten reach everywhere. First line of the scoreboard written at 23:17, level on the count with
  `mf_merge3` (lineage merge_free, strict; the same figures on twelve datasets, rcv1 6.506 against 6.005 here) and
  `zm_mf_adan` (zoo_momentum, broad).
- My own copy (`python3 adam/tools/dev_score.py --methods ms_adam_one_v2`): the three diagonal datasets only
  (rcv1 6.005, realsim 5.501, mnist 12; "3 of 14, 3 run"); the evaluator found identical figures, seed counts and
  selected configurations on these three. The ten matrix datasets of version 2 were not run in my copy (their code
  path is `cc_curv_edge`, already measured by the evaluator).
- **How w8a was won, plainly.** For K = 2 there is one class pair, so the edge form builds the same curvature
  term (derived from the formula; not checked line by line in the code; at `lr` 0.0648 the two engines give the
  same figures on seeds 0 and 1, 15.42 and 16.49, and different ones on the two slow seeds). The figure moved from
  20.78 to 15.42 through the tuning (read in the evaluator's tuning records): for version 1 the coarse value
  `lr = 0.05` did not reach on the tuning seeds, the coarse best was 0.0125 and its refinement ends at 0.0459, the
  selected step; for version 2 the coarse value 0.05 reached and its refinement selected 0.0771, a step where
  single seeds are slow (27.3 and 40.2 among the ten). The win on w8a is real as measured and it depends on that
  draw; E10 to E13 are about making w8a regular.
- The regularization `lam = 1e-2/n` (first tie-break, A6.4): the evaluator was submitting these jobs for version 2
  at 23:18; no figure here yet. My design-seed runs (E8, E13): rcv1 and realsim are not reached by the diagonal
  shape; w8a is reached (63.9 at a regular step).

## 6. What survives of Adam (protocol A5.1 b)

In every selected configuration: the three recurrences, `beta1 = 0.9`, the bias corrections, one step size.
- Diagonal shape (rcv1, realsim, mnist): also the exponent 1/2, a diagonal `V` fed at every update, an eps. Not
  Adam's: `g_t` (a table estimator), the statistic fed to `V` (the per-sample second moment of the table rows, not
  the square of `g_t`), `beta2 = 0.99` instead of 0.999, the gauge projection, a constant step, and the size of
  the eps: `eps_t` is the root of the mean second moment, so (derived from the formula) a coordinate whose second
  moment is below the mean gets a step close to `lr m_hat / eps_t`, a momentum step with one global scale, and only
  the coordinates above the mean are scaled down as in Adam.
- Matrix shape (the ten other datasets): `V` is a matrix fed about twice per pass with a memory of one feed
  (`beta2 = 0.5`), the exponent is `1 - psi/2` (0.50 on sensorless, 0.52 on w8a, 0.53 on shuttle, 0.94 on protein,
  0.99 on codrna), there is no eps, the step is clipped. Near exponent 1 this is a subsampled Newton step on a table
  estimator with momentum; calling it "Adam" rests on the recurrences only. The ladder says where the gain comes
  from: rungs 1 and 2 (still Adam's shape) win 7 datasets, the matrix wins 4 more, the importance rows and the edge
  form the last 2.

## 7. Candidates and open points

1. `ms_adam_one_v3` (submitted 23:32, id `1223-233207_merge_strict_ms_adam_one_v3`): version 2 with the floor rule
   `(1 + psi) / 2` (E12 to E14). A regularity variant: no count gain expected, a slower default rule on the
   heavy-tailed datasets. Its evaluator's figures are at the end of this section when they exist.
2. Rows per feed (E5, E6, E15): 1024 rows are worth 3 passes on protein and 0.3 to 1 on connect4; w8a needs 2400.
3. The diagonal shape at `lam = 1e-2/n` (E8): no diagonal form reaches 1e-6 on rcv1 and realsim in 100 passes.
4. The class-block shape of `table_adam_fisher` (design_adam_matrix) for dense data with many features (mnist):
   not built in this round.
5. The losses at 1e-9 (w8a, connect4, mnist) and of the default rule (mushrooms: the rule gives 0.049 where the
   tuning selects 0.617) were not worked on.
6. The lineage accel submitted `acc_ms_gate` at 23:28, built on `ms_adam_one_v2` (one change in the matrix shape).

## 8. Not checked

- `lam = 1e-2/n` for versions 2 and 3 with the registered procedure (the evaluator was submitting these jobs at
  23:18); only design-seed runs on five matrix datasets (E13) and on rcv1 and realsim (E8).
- The ten matrix datasets of version 2 with the registered procedure in my own copy (they are the evaluator's
  cells; on design seeds the figures equal those of `cc_curv_edge` on seven datasets, E9).
- The ladder rungs 1 to 4 by the evaluator (my copy only), and a ladder rung for version 3.
- The plain-Adam check on more than 4 passes, at another step, and on the eight datasets other than phishing,
  shuttle, rcv1, mnist and protein.
- That the edge form leaves the w8a update unchanged for K = 2 (derived, with one supporting observation).
- Seconds: the count is in passes + matrix passes; the loop seconds of the evaluator's cells were not compared
  with those of the published methods (v2, median loop seconds: 0.1 to 7.7 by dataset).
- The cause of the slow seeds of w8a, shuttle and sensorless (the floor experiments show a remedy, not a cause).
- The sensitivity of the count to the shape threshold other than by listing the shapes it gives.
- Fresh datasets and fresh seeds: none. Every figure here is a development result.
