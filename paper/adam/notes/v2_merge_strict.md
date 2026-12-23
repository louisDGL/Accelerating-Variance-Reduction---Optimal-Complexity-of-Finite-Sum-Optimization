# Second round, lineage `merge_strict`: one strict Adam-type method for the 13 datasets

Started 23 Dec 2026, 22:38 (round 1 of the lineage). Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2): the datasets were used to design the method. Status of each statement:
numerical unless labelled otherwise. Kinds of figures: "one run per seed, design seeds 0 and 1" (my quick loop),
"ten-seed median of the registered procedure, evaluator" (the figures that count, A6.3). The note is written as the
work goes; Section 0 is kept up to date.

## 0. Overview

(Filled at the end of the round; see the end of this file for the log in order.)

## 1. Files

- Private copy of the harness: made with `bash adam/tools/dev_copy.sh merge_strict`. Engine
  `adam/bench/methods/_ms_one.py`, method files `adam/bench/methods/ms_*.py`, scripts in `work/`.
- Kept in the repository: `adam/dev2/merge_strict/` (engine, method files, scripts, printed outputs as text).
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
- Diagonal shape with the batch law of the matrix shape (importance share `psi/2`): **diverges on mnist** (8
  importance rows of 128; gap above 0.18 at 9 passes for the five steps 0.52 to 1.04, then not-a-number). Cause
  (derived from the weights, not measured further): a row already visited in the pass is reached by the importance
  part only, so its weight is at least `b / b_imp = 16`; with the long steps of the diagonal shape the table
  correction of such a row is not small. Two bugs of mine were fixed on the way (a variable of the table statistic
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
