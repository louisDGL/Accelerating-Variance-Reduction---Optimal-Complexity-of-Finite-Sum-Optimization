# Second round, lineage `merge_simple`: the smallest algorithm (integrator, round 1)

Started 23 Dec 2026, 22:55 (round 1 of the lineage). Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2): the datasets were used to design the method. Status of each statement:
numerical unless labelled otherwise. Kinds of figures: "one run per seed, tuning seeds 0 and 1, best of a grid of
`lr` of ratio 2" (my quick loop; not comparable with ten-seed medians), "ten-seed median of the registered
procedure, evaluator" (the figures that count, A6.3). The note is written as the work goes; Section 0 is kept up to
date.

## 0. Overview

(Being written: see the end of the file for the state at the time of the last edit. Sections 2 to 5 hold the
evidence gathered so far.)

## 1. Files and commands

- Private copy of the harness: made with `bash adam/tools/dev_copy.sh merge_simple`. Engine
  `adam/bench/methods/_msi_one.py`, method files `adam/bench/methods/msi_*.py`, scripts in `work/`.
- Kept in the repository: `adam/dev2/merge_simple/` (engine, method files, scripts, run lists, printed outputs as
  text).
- Quick loop: `python3 adam/tools/cluster.py submit -c 8 -t 30 -n merge_simple-<x> -- python3 work/exp.py
  work/lists/<x>.json 60` from the root of the private copy. `work/exp.py` (adapted from the script of the same name
  of the lineage cheapcurv) runs a list of (dataset, seed, cfg, label, method file) in a pool, each run stopped at a
  relative gap of 1e-6 or at 60 passes of gradients, and prints one line per run (passes, matrix passes, their sum,
  loop seconds), then per (dataset, label) the `lr` with the smallest mean sum among those at which both seeds
  reach. `work/tab.py <prefix>` turns these lines into the tables below. Cell of a table: sum on seed 0 / sum on
  seed 1 (`lr`; a star when that `lr` is at an end of the grid tried, so the true best may be further); "no": no `lr`
  of the grid reaches 1e-6 on both seeds within 60 passes.
- Borrowed files, unchanged, used for ablations through their own switches (cfg keys starting with `_`):
  `_cc_curv.py` and `cc_curv_edge.py` (lineage cheapcurv, submission `1223-224730`; itself `_curv.py` of the lineage
  design_adam_curv plus the edge form), `_tas.py` and `adam_visit.py` (lineage design_adam_sparse, submission
  `1223-222844`).

## 2. E1: what can be removed from the best matrix method (descending ladder, 23:01 to 23:10)

Starting point: `cc_curv_edge` (lineage cheapcurv; it is `adam_curv_psi` of the lineage design_adam_curv with the
edge form of the curvature, 2 pairs per row). Every row below is that method file with overrides of its own
switches, so no new code enters this section. Commands: `python3 work/exp.py work/lists/e1<a..e>.json 60` (lists
built by `work/mk_e1.py`; cluster jobs 2791, 2830, 2844, 2870; the list `e1d` (seismic, connect4) was refused twice by
the cluster and was not run). Grid of `lr`: 0.0424 to 1.36 by ratio 2 for the exponent 1/2, 0.0053 to 0.0849 for
the exponent 1, the tuned value of `adam_curv_psi` times 1/2, 1, 2 for the row L0. Kind: one run per seed, tuning
seeds 0 and 1, best of the grid, budget 60 passes; sum = passes + matrix passes to 1e-6.

| variant | codrna | ijcnn1 | phishing | mushrooms | shuttle | protein | w8a | sensorless |
|---|---|---|---|---|---|---|---|---|
| target (scoreboard of 22:52) | 4.50 | 5.50 | 13.14 | 17.34 | 74.61 | 32.75 | 20.68 | reach |
| L0 `cc_curv_edge` (exponent 1 - psi/2) | 2.7 / 2.7 (0.04585) | 2.8 / 2.8 (0.05453) | 7.4 / 7.4 (0.0917) | 10.0 / 8.8 (0.6169) | 5.5 / 4.9 (1.234) | 13.2 / 13.2 (0.01621) | 20.8 / 20.8 (0.04585) | 18.9 / 13.2 (0.2594) |
| A1 fixed exponent 1/2 | 3.2 / 3.2 (0.339) | 3.3 / 3.3 (0.339) | 8.5 / 8.5 (0.339) | 11.2 / 10.0 (1.36*) | 6.0 / 6.0 (0.679) | 68.3 / 58.6 (0.0849) | 25.1 / 25.1 (0.0424*) | 17.8 / 16.7 (0.17) |
| A2 = A1 without the burn-in | 3.8 / 3.8 (0.339) | 3.3 / 3.3 (0.17) | 9.8 / 10.8 (0.339) | 10.2 / 9.5 (1.36*) | 4.9 / 4.9 (1.36*) | 56.3 / 63.4 (0.0849) | 16.5 / 16.5 (0.0849) | 12.1 / 21.2 (0.339) |
| A3 = A2 without the importance part (plain permutation) | 3.8 / 3.8 (0.17) | 4.3 / 3.8 (0.339) | 10.8 / 10.8 (0.679) | 12.3 / 12.3 (1.36*) | 52.9 / 52.9 (0.0424*) | 21.6 / 21.6 (0.17) | no | no |
| A4 = A3 with beta1 = 0 | 3.8 / 3.8 (1.36*) | 4.8 / 4.3 (0.679) | 8.5 / 8.5 (0.679) | 11.1 / 9.9 (1.36*) | 52.9 / 52.9 (0.0424*) | 18.1 / 18.1 (0.339) | 25.1 / 25.1 (0.0424*) | no |
| A5 = A3 without the clipping | 3.8 / 3.8 (0.17) | 4.3 / 3.8 (0.339) | 10.8 / 10.8 (0.339) | 12.3 / 12.3 (1.36*) | 52.9 / 52.9 (0.0424*) | 21.6 / 21.6 (0.17) | no | no |
| A6 = A3 without the floor of the diagonal | 3.8 / 3.8 (0.17) | 3.8 / 3.8 (0.339) | 9.8 / 10.8 (0.339) | 13.4 / 12.3 (1.36*) | 53.9 / 53.9 (0.0424*) | 21.6 / 21.6 (0.17) | 22.9 / 35.8 (0.0424*) | no |
| A7 = A3 with the full matrix for protein (D = 712) |  |  |  |  |  | 33.1 / 33.1 (0.17) |  |  |
| A8 = A2 with the full matrix for protein |  |  |  |  |  | 66.1 / 68.9 (0.0849) |  |  |
| A9 = A3 with s rows (not 4 s) at update 0 | 3.7 / 3.7 (0.17) | 4.3 / 4.3 (0.339) | 11.8 / 10.6 (0.339) | 13.2 / 13.1 (1.36*) | 53.9 / 53.9 (0.0424*) | 21.3 / 21.3 (0.17) | 57.2 / 62.6 (0.0424*) | no |
| A10 = A3 without the offset mean(kappa) in the law of the curvature rows | 3.8 / 3.8 (1.36*) | 4.3 / 3.8 (0.339) | 10.8 / 10.8 (0.679) | 11.0 / 12.0 (1.36*) | 52.7 / 52.8 (0.0424*) | 21.6 / 21.6 (0.17) | 23.7 / 23.7 (0.0424*) | no |
| A11 = A3 with beta2 = 0 (last curvature only) | 3.8 / 3.8 (1.36*) | 4.3 / 3.8 (0.339) | 10.8 / 13.2 (0.679) | 9.9 / 13.4 (1.36*) | no | 21.6 / 21.6 (0.17) | no | no |
| B3 exponent 1, no burn-in, no importance part | 2.7 / 2.7 (0.0849*) | 4.3 / 4.3 (0.0849*) | 9.1 / 9.1 (0.0424) | 8.8 / 11.2 (0.0849*) | no | 11.8 / 11.8 (0.0212) | no | no |
| B4 = B3 with beta1 = 0 | 3.2 / 3.2 (0.0849*) | 3.8 / 4.8 (0.0212) | 7.4 / 8.0 (0.0849*) | 9.6 / 9.6 (0.0849*) | no | 10.5 / 10.5 (0.0424) | no | no |

Reading (numerical, two seeds, best of a coarse grid; a difference below one pass is within the resolution).

1. **The fitted exponent rule can go: Adam's own exponent 1/2 does the work, except on protein.** With 1/2 fixed
   (A1, A2) the four binary datasets codrna, ijcnn1, phishing and mushrooms stay below their targets (0.5 to 3.4
   passes slower than with the rule), shuttle and sensorless are as fast as with the rule, and w8a is faster
   once the burn-in is removed (16.5 against 20.8; the target is 20.68). Protein is
   the exception (56 to 68 against 13.2), and the cause is not the exponent alone: see point 3. The opposite
   simplification, the exponent 1 with a plain permutation (B3: a subsampled Newton step on the visit-weighted
   table), is the fastest on protein and codrna and reaches neither shuttle, w8a nor sensorless within 60 passes
   on this grid: it cannot be the single setting.
2. **The burn-in can go.** Without it (A2 against A1): w8a 16.5 against 25.1, shuttle 4.9 against 6.0, codrna 3.8
   against 3.2, phishing 9.8 / 10.8 against 8.5; no dataset changes side. (The lineage merge_strict measured the
   same at the exponent of the rule, its experiment E1.)
3. **The importance part is needed on the three datasets with heavy-tailed rows, and its weighted form is what
   breaks protein.** Without it (A3) shuttle needs 53, and w8a and sensorless are not reached; with it (A2)
   protein needs 56 to 63 where the plain permutation needs 21.6. On protein the share rule gives 8 importance
   rows of 128: a row already visited in the pass is then reached by the importance part only and carries the
   weight b / b_imp = 16 of the mixture (the mechanism named by the lineage merge_strict for its divergence on
   mnist). Section 4 replaces the weighted mixture by unweighted table refreshes.
4. **The first moment, in this setting without importance rows (A4 against A3): removing it changes nothing on
   codrna and shuttle, gains on phishing (8.5 against 10.8), mushrooms (11.1 / 9.9 against 12.3), protein (18.1
   against 21.6) and w8a (reached at 25.1, not reached with it), and loses half a pass on ijcnn1.** This agrees
   with the ladder of the lineage design_adam_curv (its rung 11). With the refreshes of Section 4 the answer
   changes on w8a (Section 5, row X6), and on mnist the first moment is what makes the diagonal shape reach in 14
   passes (Section 3, row D4): it is kept.
5. **The clipping can go** (A5 = A3 on every dataset, to the digit printed).
6. **Not removable (w8a decides each):** the floor of the diagonal (A6: 22.9 / 35.8 against a target of 20.68),
   the larger sample of update 0 (A9: 57 / 63), the memory of V (A11: w8a not reached, shuttle not reached).
7. **A full matrix for protein costs more than the Kronecker pair** (A7 33.1 against A3 21.6: 20.2 passes + 13.0
   matrix passes against 17.0 + 4.6), because a feed draws 8 rows per dimension of the matrix (5696 rows, two pairs
   each). Section 5 lowers that cost with the clock instead of adding a third shape.

## 3. E2: the diagonal shape with the same statistic (23:05 to 23:17)

The engine `_tas.py` of the lineage design_adam_sparse through its own switches (method file `adam_visit.py`):
`python3 work/exp.py work/lists/e2<m,s>.json 30` (cluster jobs 2871, 3067; budget 30 passes). D1 is `adam_visit` with
`eps_rel = 1` (its statistic: the observed-label second moment of the table, a relative epsilon). D2 replaces the
statistic by the curvature diagonal read off the table (`_second: curv`, `_expo: 0.5`, no epsilon): the diagonal
of the matrix that the full shape samples. The lineage merge_strict ran the same switch at the exponents 1 and
0.94 and on a coarser grid (its experiment E3); the rows D3 to D5 and the two sparse datasets at 1/2 are new here.

| variant | mnist (target 14) | rcv1 (target 9.0) | realsim (target 8.0) |
|---|---|---|---|
| D1 `adam_visit`, eps_rel = 1 | 13.0 / 12.0 (0.4*) | 6.5 / 6.5 (0.4*) | 6.0 / 6.0 (0.4*) |
| D2 curvature diagonal, exponent 1/2, beta2 = 0.99 | 14.0 / 14.0 (0.2) | 6.5 / 6.5 (0.8) | 6.0 / 6.0 (0.4) |
| D3 = D2 with beta2 = 0.5 | 14.0 / 14.0 (0.2) | 6.5 / 6.5 (0.8) | 6.0 / 6.0 (0.4) |
| D4 = D2 with beta1 = 0 | 20.0 / 20.0 (0.14*) | 6.0 / 6.0 (1.6*) | 6.0 / 5.5 (0.8) |
| D5 = D2 with eps_rel = 0.1 | 14.0 / 13.0 (0.24) | 6.5 / 6.5 (0.8) | 6.0 / 5.5 (0.8) |

Reading. The curvature diagonal with Adam's exponent wins the two sparse datasets with the same figures as the
statistic of `adam_visit`, with no epsilon, and `beta2` does not matter (the statistic is exact, there is nothing to
average). **On mnist it gives 14 passes on both seeds at the best step of a grid of ratio 1.19 (0.14 to 0.34): a
tie with the target, not a win**; the statistic of `adam_visit` gives 12 to 13. On mnist the first moment does
work: 20 passes without it against 14.

## 4. E3: importance rows as table refreshes (23:09 to 23:13)

New in this lineage (heuristic; numerical evidence below). The weighted mixture of `adam_curv_psi` puts the
importance draws inside the estimator, each with the weight 1 / (n Q_j) of the mixture density. Here the
importance rows are **not in the estimator at all**: before the batch is read, `b_imp` rows drawn in proportion to
curvature times squared norm have their residuals recomputed at the current iterate and written in the table
(charged as gradients); the estimator is then the visit-weighted one on the `b - b_imp` permutation rows, with a
table mean that already holds the refreshed rows. No weight can be large, and the estimator keeps one form. Like
the visit weight it is biased (the rows visited earlier in the pass enter through the table only).

Engine `_msi_one.py` (this lineage; Section 6 for its checks), method file `msi_dev.py`, exponent 1/2, no burn-in, no
clipping: `python3 work/exp.py work/lists/e3<a,c>.json 60` (cluster jobs 2938, 2992; the list `e3b` was refused by
the cluster and replaced by E4). Grid 0.0424 to 2.72.

| variant | codrna | ijcnn1 | seismic | connect4 | w8a | sensorless |
|---|---|---|---|---|---|---|
| M0 no importance row | 3.8 / 3.8 (0.17) | 4.3 / 3.8 (0.339) | 4.8 / 4.8 (0.339) | 5.8 / 8.0 (0.0424*) | no | no |
| M1 a quarter of the batch | 3.2 / 3.8 (1.36) | 4.8 / 4.8 (0.17) | 5.3 / 5.3 (0.17) | 5.3 / 5.3 (0.0849) | 25.1 / 25.1 (0.0424*) | 24.6 / 18.9 (0.17) |
| M2 half of the batch | 4.8 / 4.8 (0.679) | 5.4 / 4.8 (0.17) | 6.9 / 6.9 (0.17) | 5.8 / 5.8 (0.0424*) | 21.9 / 16.5 (0.0849) | 17.8 / 17.8 (0.17) |
| M3 the share psi/2 of design_adam_curv | 3.8 / 3.8 (2.72*) | 4.3 / 4.3 (0.339) | 5.3 / 5.3 (0.17) | 5.8 / 5.8 (0.0849) | 14.3 / 17.6 (0.0849) | 17.8 / 17.8 (0.17) |

Reading. The refreshes do what the weighted mixture does on w8a (14.3 / 17.6; mixture, row A2: 16.5 / 16.5) and
on sensorless (17.8 / 17.8; mixture 12.1 / 21.2). A fixed share does not work: half of the batch loses codrna (4.8
against a target of 4.50) and is at the limit on ijcnn1, a quarter loses w8a. The share has to follow the data,
and the rule psi/2 of the lineage design_adam_curv (psi: the dispersion of the squared row norms, free) does.
M0 is the engine of this lineage on the setting A5 of Section 2 and prints the same figures (codrna, ijcnn1).

## 5. E4 and E5: one switch at a time around the first version (23:14 to 23:24)

Engine `_msi_one.py`, method file `msi_dev.py`. Base X0: exponent 1/2, `beta1 = 0.9`, `beta2 = 0.5` per feed, no
burn-in, no clipping, importance refreshes with the share psi/2, full matrix when `(K-1) d <= 1024` (protein: D =
712), edge form with 2 pairs, 8 rows per dimension (4 times as many at update 0), floor 0.5. Commands: `python3
work/exp.py work/lists/e4<a..d>.json 60` (cluster jobs 3136, 3208, 3238, 3248; lists built by `work/mk_e4.py`), grid
0.0424 to 2.72 by ratio 2, seeds 0 and 1, one run each.

| variant | codrna | ijcnn1 | phishing | mushrooms | shuttle | connect4 | seismic | protein | w8a | sensorless |
|---|---|---|---|---|---|---|---|---|---|---|
| target (scoreboard of 22:52) | 4.50 | 5.50 | 13.14 | 17.34 | 74.61 | 10 | 10 | 32.75 | 20.68 | reach |
| X0 base | 3.8 / 3.8 (2.72*) | 4.3 / 4.3 (0.339) | 10.8 / 12.0 (0.339) | 11.1 / 11.1 (2.72*) | 6.5 / 10.7 (0.679) | 5.8 / 5.8 (0.0849) | 5.3 / 5.3 (0.17) | 34.4 / 33.0 (0.17) | 14.3 / 17.6 (0.0849) | 17.8 / 17.8 (0.17) |
| X3 = X0 + clock: a feed at most every 2 x its matrix passes | | | | | | | | 23.8 / 23.8 (0.17) | | |
| X4 = X0 + the same with factor 1 | | | | | | | | 29.7 / 29.7 (0.17) | | |
| X5 = X0 with 4 rows per dimension | | | | | | 5.4 / 5.4 (0.0424*) | | 24.1 / 24.1 (0.17) | 22.1 / 22.1 (0.0424*) | 16.5 / 16.5 (0.17) |
| X13 = X3 with 4 rows per dimension | | | | | | | | 22.0 / 21.9 (0.17) | | |
| X6 = X0 with beta1 = 0 | 3.8 / 3.8 (1.36) | 4.3 / 4.3 (0.339) | 8.6 / 8.5 (0.679) | 10.0 / 11.2 (1.36) | 6.6 / 7.6 (0.679) | 6.4 / 5.3 (0.0849) | 5.3 / 5.3 (0.17) | 28.1 / 28.1 (0.339) | 25.1 / 24.0 (0.0424*) | 17.8 / 17.8 (0.17) |
| X7 = X0 without the floor of the diagonal | 3.8 / 3.2 (1.36) | 4.3 / 4.3 (0.339) | 9.8 / 9.8 (0.339) | 12.3 / 12.3 (1.36) | 8.1 / 8.6 (0.339) | 5.8 / 5.8 (0.0424*) | 5.8 / 5.3 (0.17) | 33.0 / 33.0 (0.17) | 21.9 / 20.8 (0.0424*) | 16.7 / 17.8 (0.17) |
| X8 = X0 with s rows (not 4 s) at update 0 | 3.7 / 3.7 (2.72*) | 4.3 / 4.3 (0.339) | 11.8 / 10.6 (0.339) | 10.8 / 10.8 (2.72*) | 9.6 / 9.6 (0.339) | 5.7 / 5.7 (0.0424*) | 5.3 / 5.8 (0.17) | 32.7 / 32.7 (0.17) | 28.2 / 27.2 (0.0849) | 16.6 / 17.6 (0.17) |
| X9 = X0 with beta2 = 0 (last curvature only) | 3.8 / 3.8 (2.72*) | 4.3 / 4.3 (0.17) | 12.0 / 10.8 (0.679) | 13.5 / 18.3 (0.679) | 8.6 / 8.1 (0.339) | 5.8 / 5.8 (0.0424*) | 5.8 / 5.8 (0.17) | 33.0 / 34.4 (0.17) | no | 23.4 / 16.6 (0.17) |
| X1 = X0 without the offset mean(kappa) in the two laws | 3.8 / 3.2 (1.36) | 4.3 / 4.3 (0.17) | 12.0 / 10.8 (0.339) | 13.4 / 11.0 (1.36) | 51.8 / 51.8 (0.0424*) | 5.8 / 5.8 (0.0424*) | 5.3 / 5.3 (0.339) | 33.0 / 34.4 (0.17) | no | no |
| X2 = X1 with one law (1/2 uniform) for curvature rows and refreshes | 3.8 / 3.8 (2.72*) | 4.3 / 4.3 (0.17) | 10.8 / 11.9 (0.679) | 12.1 / 13.3 (1.36) | 28.6 / 28.6 (0.0849) | 5.8 / 5.8 (0.0424*) | 5.3 / 5.3 (0.17) | 34.4 / 34.4 (0.17) | no | no |
| X11 = X0 with the clipping (radius 1) | 3.8 / 3.8 (2.72*) | 4.3 / 4.3 (0.339) | 10.8 / 12.0 (0.339) | 11.1 / 11.1 (2.72*) | 6.0 / 6.5 (0.679) | 5.8 / 5.8 (0.0849) | 5.3 / 5.3 (0.17) | 34.4 / 33.0 (0.17) | 14.3 / 17.6 (0.0849) | 17.8 / 17.8 (0.17) |
| X12 = X0 with all the class pairs (no edge sampling) | | | | | 12.6 / 16.0 (0.679) | 6.3 / 6.3 (0.0424*) | 5.6 / 5.6 (0.17) | | | 116.3 / 116.4 (0.17) |

Reading (numerical, two seeds).

1. **Protein in the full shape needs the cost-aware clock** (idea of the lineage merge_free): 23.8 with "a feed at
   most every 2 x its matrix passes" (one feed of 5696 rows with two pairs is 0.64 matrix passes; the distance
   between feeds becomes 1.28 passes instead of 0.5) against 33.0 / 34.4 without (target 32.75). With that clock
   the Kronecker shape is not needed. The clock changes no other dataset (their feeds cost less than a quarter
   of a pass).
2. **w8a pins five constants.** On w8a alone the following each lose the dataset (target 20.68): `beta1 = 0`
   (25.1 / 24.0), no floor (21.9 / 20.8), a first sample of s rows (28.2 / 27.2), no memory of V (not reached),
   no offset in the sampling law (not reached), 4 rows per dimension (22.1). None of them changes the side of
   another dataset, except the offset (sensorless not reached, shuttle 51.8) and the memory (mushrooms seed 1 at
   18.3). **These constants are justified by one dataset each time, the same one**: a reader should take w8a as a
   dataset on which this family is fragile, not as five independent confirmations.
3. **The first moment now earns its place on w8a** (14.3 / 17.6 with it, 25.1 / 24.0 without) and costs on
   phishing (10.8 / 12.0 with it, 8.6 / 8.5 without) and protein (34.4 / 33.0 against 28.1 / 28.1). In Section 2
   (weighted mixture off, no refreshes) the sign on w8a was the opposite. Status: numerical, two seeds; I have no
   mechanism for it.
4. **The clipping does nothing at the best step** (X11 = X0 except on shuttle, 6.0 / 6.5 against 6.5 / 10.7): it
   stays out. Shuttle seed 1 is the one place where it helps.
5. **The edge form is what makes sensorless affordable**: 17.8 with 2 pairs per row against 116 with the 55 pairs
   (finding of the lineage cheapcurv, reproduced in this engine).
6. **The step is a real hyperparameter.** Sums per `lr` for X0 (seed 0 / seed 1; "no": not reached in 60 passes):

   | dataset | 0.0424 | 0.0849 | 0.17 | 0.339 | 0.679 | 1.36 | 2.72 |
   |---|---|---|---|---|---|---|---|
   | codrna | 13.6 / 13.6 | 6.3 / 6.3 | 3.8 / 3.8 | 5.3 / 5.3 | 3.8 / 3.8 | 3.8 / 3.8 | 3.8 / 3.8 |
   | connect4 | 5.8 / 5.8 | 5.8 / 5.8 | no | no | no | no | no |
   | ijcnn1 | 4.8 / 4.8 | 5.9 / 5.9 | 4.3 / 4.3 | 4.3 / 4.3 | 4.3 / 4.8 | 5.9 / 6.4 | 8.5 / 7.4 |
   | mushrooms | no | 43.2 / 40.8 | 25.5 / 24.2 | 17.1 / 17.1 | 13.5 / 13.5 | 12.3 / 13.4 | 11.1 / 11.1 |
   | phishing | 46.5 / 47.6 | 25.9 / 24.7 | 17.9 / 17.8 | 10.8 / 12.0 | 12.0 / 13.2 | 33.9 / 24.7 | no |
   | protein (X3) | no | 41.9 / 43.4 | 23.8 / 23.8 | 28.9 / 30.4 | no | no | no |
   | seismic | 14.7 / 14.7 | 8.4 / 8.4 | 5.3 / 5.3 | 6.4 / 5.8 | 8.4 / 7.9 | 21.9 / 25.0 | no |
   | sensorless | 54.3 / 54.3 | 29.3 / 30.3 | 17.8 / 17.8 | no / 13.2 | no | no | no |
   | shuttle | 51.9 / 51.9 | 27.6 / 27.6 | 16.0 / 16.0 | 9.7 / 9.7 | 6.5 / 10.7 | no / 10.7 | no |
   | w8a | 23.0 / 23.0 | 14.3 / 17.6 | no | no | no | no | no |

   The best step goes from 0.085 (w8a, connect4) to 2.7 (mushrooms), and w8a and connect4 are not reached at
   0.17 where codrna, protein, seismic and sensorless are at their best: **no constant default step serves the
   ten datasets** (the grid value 0.085 is below the target on 5 of them in this table: connect4, seismic,
   sensorless, shuttle, w8a; 0.17 on 6: codrna, ijcnn1, protein, seismic, sensorless, shuttle). The default rule
   of the method (`lr = 0.1`) is therefore weak by construction; the evaluator's column "dflt" says how weak.

**E5: the diagonal shape in the engine of this lineage** (`python3 work/exp.py work/lists/e5<m,s>.json 30`, cluster
jobs 3267, 3268; grid 0.14 to 0.28 by ratio 1.19 on mnist, 0.2 to 1.6 by ratio 2 on the sparse data; exponent 1:
0.0025 to 0.02). The diagonal is exact at the table points, a row not yet written counting at `W_0`.

| variant | mnist (target 14) | rcv1 (target 9.0) | realsim (target 8.0) |
|---|---|---|---|
| Y1 diagonal shape, no importance row | 14.0 / 14.0 (0.2) | 6.5 / 6.5 (0.8) | 6.0 / 6.0 (0.4) |
| Y0 = Y1 with the refreshes, share psi/2 (7 rows on mnist, 0 on the sparse data) | 15.0 / 14.0 (0.2) | 6.5 / 6.5 (0.8) | 6.0 / 6.0 (0.4) |
| Y2 = Y1 with beta1 = 0 | 20.0 / 20.0 (0.14*) | 6.0 / 6.0 (1.6*) | 5.5 / 5.5 (0.8) |
| Y3 = Y1 with beta2 = 0.99 | 14.0 / 14.0 (0.24) | 6.5 / 6.5 (0.8) | 6.0 / 6.0 (0.4) |
| Y4 = Y1 with the exponent 1 | 27.0 / 24.0 (0.01) | 6.5 / 6.5 (0.01) | 5.5 / 5.5 (0.0025*) |
| Y5 = Y1 with beta1 = 0.95 | 15.0 / 15.0 (0.2) | 7.0 / 6.5 (0.8) | 6.0 / 6.0 (0.4) |

Reading. Same figures as with the engine `_tas.py` (Section 3): the two sparse datasets are won by the curvature
diagonal at Adam's exponent (6.5 and 6.0 against 9.0 and 8.0), **mnist is a tie at 14 in every variant** (15 on
one seed with the refreshes), and the exponent 1 is twice slower on mnist. On mnist the first moment is worth 6
passes; on the sparse data its removal gains half a pass.

## 6. The engine of the lineage and its checks

`_msi_one.py` (301 lines, 57 of them docstring; one function `run_msi`, one helper `edge_matrix`) is a rewrite, not a
patch: one loop that holds the estimator, the two shapes of the second moment and the step, with 24 switches for
the ladders. `_msi_two.py` is the same file with a third shape ("blocks") added by `work/make_two.py` (exact textual
replacements). Checks, run on the cluster (`python3 adam/tools/cluster.py run -c 4 -t 9 -n merge_simple-q --
python3 work/check.py`, then `work/check2.py`; each line compares two runs of the same seed to the last update):

- **A5.1 (a), plain Adam.** The setting `_msi_one.PLAIN_ADAM` (estimator "minibatch", second "grad2", shape "diag",
  exponent 0.5, `beta1` 0.9, `beta2` 0.999, bias corrections, eps 1e-8, schedule "inv", no gauge projection) against
  `adam/bench/methods/adam.py`: phishing and mushrooms, 4 passes (345 and 253 updates), (`lr`, seed) = (0.02, 0),
  (0.02, 10), (0.001, 1): largest entrywise difference of the final iterates **0** in the six cases (largest entry
  0.09 to 0.74), recorded gaps equal at the 7 checkpoints. Same check for `_msi_two.py` (phishing, 3 passes): 0.
- **The full shape against the engine of the lineage cheapcurv.** `_msi_one` with `clip = 1` against `_cc_curv.py`
  with the fixed options of `cc_curv_edge.py` and the overrides `_exponent: 0.5, _burn: 0, _order: rr` (the setting
  A5 of Section 2 with the clipping): phishing (K = 2, `lr` 0.3), connect4 (K = 3, 0.05), shuttle (K = 7, 0.05),
  seeds 0 and 1, 5 passes (358, 2423 and 1599 updates): largest entrywise difference of the final iterates **0** in
  the six cases, same matrix passes (1.19, 0.82, 0.51), same gaps at the 9 checkpoints. So without the importance
  refreshes the full shape of this engine IS the engine of design_adam_curv and cheapcurv with a subset of its
  switches: the two rewrites agree to the last bit, which checks both.
- **`_msi_two` against `_msi_one`** on the shapes they share (shuttle and phishing full, rcv1 and mnist diagonal; 2
  to 4 passes, seed 0): difference 0 in the four cases.
- Not checked: the diagonal shape against `_tas.py` bit for bit (the two differ by design: a row not yet written
  counts at `W_0` here, and is left out with a rescaling there; Sections 3 and 5 give the same figures to the
  half pass on the three datasets). The unbiasedness of the edge sampling is the proof of the lineage cheapcurv
  (its note, Section 2), not re-derived here beyond reading it.
