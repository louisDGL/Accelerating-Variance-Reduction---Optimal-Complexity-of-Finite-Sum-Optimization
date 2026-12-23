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
