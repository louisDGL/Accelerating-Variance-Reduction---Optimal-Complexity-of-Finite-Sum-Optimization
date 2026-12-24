# Second round, lineage `merge_free`: one method under one shape rule (integrator, round 1)

Started 23 Dec 2026, 22:38; this version written from 23:25 on, at the end of the first agent of the lineage. Every
figure of this note is a **development result** (protocol, Amendment 4, A4.2): the datasets were used to design the
methods that are merged here. Status of each statement: numerical unless labelled otherwise. Kinds of figures:
"one run" (a design seed below 10), "ten-seed median of the registered procedure, evaluator" (the figures that
count, A6.3), "ten-seed median, own copy". A figure is always passes + matrix passes to a relative gap of 1e-6
unless said otherwise.

## 0. Overview

**What the lineage built.** One method with one tuned hyperparameter (`lr`), in four successive versions
(`mf_merge1` to `mf_merge4`, each an immutable submission). It is the union, under ONE rule for the shape of Adam's
second moment, of the best matrix method and the best diagonal method of the other lineages:

- matrix shapes: `adam_curv_psi` of the lineage `design_adam_curv` (second moment = exponential average of the
  Hessian sampled at the current iterate, step `(V + lam)^(-p) m`, `p = 1 - psi/2`), from `mf_merge3` on with the
  **edge form** of the lineage `cheapcurv` (`cc_curv_edge`: at most 2 weighted Gram matrices per curvature row
  instead of `K (K-1) / 2`);
- diagonal shape: `adam_visit` of the lineage `design_adam_sparse` (second moment read off the SAGA table), with its
  `eps_rel` fixed at 1, which removes its second tuned hyperparameter.

The rule never names a dataset: the second moment takes the largest shape whose factorized matrix has a dimension of
at most 512: full on the gauge subspace if `(K-1) d <= 512`; Kronecker `A (x) B` with `B` of size `d x d` if
`d <= 512`; diagonal otherwise (`d > 512` or sparse data).

**The evaluator's counts (ten-seed medians of the registered procedure; scoreboard of 23:17 and the evaluator's tree
at 23:18).** Targets were lowered during the round by the published baselines added by other lineages (w8a: 25, then
20.68), so the counts below are the ones in force at that time, not the ones first printed.

| submission | what it adds | better | at 1e-9 | default rule | geometric mean of figure/target (12 datasets) |
|---|---|---|---|---|---|
| `mf_merge1` (22:43) | the union and the shape rule | 12 of 13 (not w8a: 20.78 against 20.68) | 10 | 12 | 0.5931 |
| `mf_merge2` (22:52) | cost-aware refresh clock | 12 of 13 (same w8a cell) | 10 | 12 | 0.5734 |
| `mf_merge3` (22:59) | edge form of `cheapcurv` in the matrix shapes | **13 of 13** | 10 | 12 | 0.5304 |
| `mf_merge4` (23:17) | relative clipping radius | MF4-COUNT | MF4-E9 | MF4-DFLT | MF4-RATIO |

`mf_merge1` was printed "13 of 13" at 22:49, before the target of w8a went from 25 to 20.68; it is 12 since. On the
scoreboard of 23:17 `mf_merge3` is second of 40 measured candidates by the ordering of A6.4, behind `ms_adam_one_v2`
of the lineage `merge_strict` (13 too, 0.5269): the two methods have the same matrix branch (the ten dense cells are
equal to the last digit) and differ on rcv1 only (6.005 against 6.506; their diagonal branch has a burn-in, Section 7).

**Label: strict** (the reading of the three parents; the auditor's column says "pass" for `mf_merge1` and
`mf_merge2`, and is empty for the two others at 23:17). In one sentence, what the method keeps of Adam: the
first-moment recurrence (`beta1 = 0.9`, bias correction) on a table estimator, and a bias-corrected exponential
average as second moment, of a per-sample statistic and not of `g o g`, with Adam's exponent 1/2 in the diagonal
shape only. In the matrix shapes it is in substance a subsampled Newton-type method on a SAGA table with a damped
exponent; a reader may hold that "strict" is generous there, and the parents' own ladder says `beta1` carries none
of the gain.

**Four things a reader must know before quoting "13 of 13".**
1. It is a union of two methods under a rule whose bound (512) was fixed KNOWING where each parent fails: the
   Kronecker shape needs 108 passes + matrix passes on mnist (`d = 784`), the diagonal method fails on protein
   (`d = 356`). The rule is one line with one constant, but the constant was placed between these two datasets by
   looking at them.
2. The w8a cell depends on which `lr` the registered tune reaches, and that is close to a lottery (Section 4.3):
   `mf_merge1` and `mf_merge2` were sent to `lr = 0.0459` and give 20.78 [19.74, 20.79]; `mf_merge3` was sent to
   `lr = 0.0771` and gives 15.42 [14.33, 40.17] on the reporting seeds, but the same method at the same `lr` on the
   design seeds 0 to 9 has a median of 19.72 and 5 seeds of 10 above the target 20.68 (one run per seed, own copy).
   `mf_merge4` was built against this: it narrows the spread, it does not remove the cause.
3. At 1e-9 the method is not better on w8a (29.42 against 22.07), connect4 (10.73 against 8.915) and mnist (24
   against 22.5). The default rule is not better on mushrooms (31.42 against 13.18).
4. At `lam = 1e-2/n` (stage B) the diagonal shape does not reach 1e-6 within 100 passes on rcv1 and realsim (0 of
   10 seeds, own copy; 1e-3 is reached in 19 to 20 passes), and the matrix shapes reach it on 7 seeds of 10 only on
   shuttle and sensorless (Section 5).

**Ingredients for the other integrators, most useful first** (Section 7): the shape rule with the union engine; the
edge form (not mine: `cheapcurv`); the relative clipping radius; the cost-aware refresh clock; `eps_rel = 1` in the
diagonal shape; the table of the constants that cannot be removed; the diagnosis of w8a.

**What failed** (Section 6): no cap on the refresh distance; the Kronecker shape, fewer curvature rows and class
blocks on sensorless, protein, mnist; five single-knob cures of w8a that hurt elsewhere; a live floor of the
diagonal; a default rule from the largest eigenvalue; a deterministic Newton finish; the extrapolated estimator of
`zoo_momentum` on top of `mf_merge4`.

Sections: 1 files and commands, 2 the method (`mf_merge4`, and `mf_merge3` inside it), 3 the evaluator's cells,
4 what each version changed, 5 stage B, 6 what was tried and did not work, 7 ingredients, 8 not checked, 9 for the
next agent of the lineage.

## 1. Files and commands

Private copy of the harness: made with `bash adam/tools/dev_copy.sh merge_free`. Copies kept in the repository:
`adam/dev2/merge_free/` (method files, engines), `adam/dev2/merge_free/scripts/` (build scripts, spec files),
`adam/dev2/merge_free/outputs/` (printed tables as text).

| file | submission | built from |
|---|---|---|
| `mf_merge1.py`, `_mf_engine.py` | `1223-224321_merge_free_mf_merge1` | `build_engine.py`: `_curv.py` (submission `1223-222842`) and `_tas.py` (submission `1223-222844`) copied unchanged from their first constant on, plus a dispatcher of 30 lines (`shape_rule`, `psi_of`, `run_mf`) |
| `mf_merge2.py`, `_mf_engine2.py` | `1223-225238_merge_free_mf_merge2` | `patch2.py` on `_mf_engine.py`: option `refresh_cost`, shape "blocks" |
| `mf_merge3.py`, `_mf_engine3.py` | `1223-225911_merge_free_mf_merge3` | `build_engine3.py`: `_cc_curv.py` (submission `1223-224730` of `cheapcurv`) and `_tas.py`, same dispatcher |
| `mf_merge4.py`, `_mf_engine4.py` | `1223-231758_merge_free_mf_merge4` | `patch4.py` on `_mf_engine3.py`: options `clip_rel`, `clip_rel_beta` (used), `live_floor` (off) |
| `_mf_engine5.py` | not submitted | `patch5.py` on `_mf_engine4.py`: deterministic finish (Section 6) |
| `_mf_engine6.py` | not submitted | `patch6.py` on `_mf_engine4.py`: option `xg` (Section 6), non-negativity guard of the diagonal statistic (Section 5) |

- `runs.py`: the quick loop (a list of runs in one cluster job, one line per run; `--lam ill` for stage B).
  `check_adam.py`: rule A5.1 (a). `tab.py`, `tab2.py`, `tab3.py`: tabulation of the logs. `hmax.py`, `traj.py`:
  Section 6 and Section 4.3.
- Commands, from the root of the private copy: `python3 adam/tools/cluster.py run -c 8 -t 9 -n merge_free-q --
  python3 work/runs.py work/<spec>.txt`; the spec files `s1.txt` to `s22.txt` are kept; each table below names its
  spec file. Stage B: `python3 adam/bench/drive.py submit --stage B --methods <method> --only <datasets> --cores 8
  --minutes 60`, read with `python3 adam/tools/dev_score.py --methods <method> --lam ill`.
- The evaluator's cells: `python3 adam/tools/dev_score.py --methods <method>` from the root of the evaluator's copy.

## 2. The method (`mf_merge4`; `mf_merge3` is the same without the relative radius)

The docstring of `mf_merge4.py` is the reference. In short:

- **Estimator.** A SAGA-type table estimator on a table that starts EMPTY. Matrix shapes: batches from a fresh
  permutation per pass, half of each batch replaced by rows drawn by importance (law proportional to a bound on the
  staleness of the row, floor 0.1), the table correction weighted so that the estimator stays unbiased given the
  table (the parent's claim; I did not check unbiasedness numerically, Section 8). Diagonal shape: reshuffled
  batches, the table correction weighted by the share of the rows not yet visited in the pass.
- **First moment.** `m_t = 0.9 m_{t-1} + 0.1 g_t`, bias-corrected, in every shape.
- **Second moment and its shape.** An exponential average, bias-corrected, of a second moment of the PER-SAMPLE
  gradients (never `g_t o g_t`). Matrix shapes: the model-label second moment (Fisher matrix = Hessian) on
  `max(1024, 8 dim)` fresh rows at the current iterate, `beta2 = 0.5` per refresh, refreshed at updates 0, 8, 16,
  32, ... and then at least every half pass; in the edge form each row contributes at most 2 class pairs drawn by
  thresholded sampling (unbiased for the Hessian; `cheapcurv`'s construction), so a refresh costs at most 2 rows/n
  matrix passes per row; diagonal floored at 0.5 times the exact diagonal. Diagonal shape: the second moment of the
  gradients stored in the table, `beta2 = 0.99` per update.
- **Step.** Matrix shapes: `W <- W - eta_t (V_hat + lam I)^(-p) m_hat`, `p = 1 - psi/2` with `psi = 1 - (mean
  |x|^2)^2 / mean |x|^4` read from the data without gradient charge, `eta_t = lr` clipped so that the step is no
  longer than 1 in the Sigma norm (root mean square change of the logits) and, in `mf_merge4`, no longer than 2
  times the running mean (memory 0.99) of the lengths of the steps taken; 32 plain minibatch steps of burn-in.
  Diagonal shape: `W <- W - lr m_hat / (sqrt(V_hat) + eps_t)`, `eps_t = sqrt(mean V_hat)`, gauge projection.
- **Batch law.** `b = 128` (the protocol's), permutation per pass, importance half in the matrix shapes.
- **Schedules.** None: `lr` is constant; the only clock is that of the refreshes.
- **Charged.** One gradient per distinct row of a batch and per curvature row; every weighted Gram matrix as rows/n
  matrix passes by `prob.weighted_gram` itself. The diagonal shape uses no second-order primitive.
- **Tuned.** `lr` only (log box centred on 0.1 in the matrix shapes, 0.4 in the diagonal shape).
- **Default rule.** `lr = 0.03 * 2^psi` (matrix shapes; the parent's rule), `lr = 0.4` (diagonal shape).
- **Constants adjusted on these datasets** (written in the method file with their reason): the bound 512 of the
  shape rule; `eps_rel = 1`; the factor 2 of the relative radius (2, 3 and 5 tried on design seeds) and its memory
  0.99 (only value tried); and all the constants inherited from the three parents (their notes say which were
  adjusted on these datasets: the burn-in 32, the refresh clock, `beta2 = 0.5`, the rows `8 dim`, the floors, the
  importance share 0.5, the centre 0.03 of the default rule, `pairs = 2`).

### Checks (numerical)

- Rule A5.1 (a), plain Adam (`python3 work/check_adam.py phishing 0.02 4 <engine>`: `lr_0 = 0.02`, 4 passes = 345
  updates, seeds 0 and 10, against `adam/bench/methods/adam.py`), run on `_mf_engine`, `_mf_engine2`, `_mf_engine3`,
  `_mf_engine4` with the same four lines each time: `run_tas` with the options `PLAIN`: 345 / 345 updates, 7 / 7
  checkpoints, largest entrywise difference of the final iterates 0 on both seeds, largest difference of the
  recorded gaps 0; `run_curv` with the options `ADAM`: 2.8e-16 and 2.2e-16 (largest entry 0.74), gaps 0 and
  5.0e-17. Same four lines on `_mf_engine6` (23:29). Not run on `_mf_engine5`.
- Equivalence with the parents (one run each, seed 0, stop at 1e-6; `s1.txt`, `s13.txt`): mushrooms `lr = 0.6`:
  7.57 + 1.95 = 9.52 for `mf_merge1` and for `adam_curv_psi`, last gap 1.66e-07 both; protein `lr = 0.0162`: 10.11 +
  3.13 = 13.24 both; rcv1 `lr = 0.4`: 6.51 for `mf_merge1` and for `adam_visit` at `eps_rel = 1`, last gap 6.25e-07
  both. `mf_merge3` against `cc_curv_edge`: sensorless `lr = 0.26`: 11.00 + 2.21 = 13.21 both; shuttle `lr = 1.234`:
  4.94 both; w8a `lr = 0.0771`: 27.27 both; protein 13.24 both; rcv1: `mf_merge3` = `mf_merge1` = 6.51.

## 3. The evaluator's cells

Ten-seed medians of the registered procedure, evaluator (seeds 10 to 19, tuning on seeds 0 and 1); all cells 10/10
seeds unless said; [smallest, largest] over the ten seeds. `mf_merge1`, `mf_merge2`: scoreboard of 23:05;
`mf_merge3`: the evaluator's tree at 23:18; `mf_merge4`: MF4-WHEN. Targets: those in force at 23:17.

| dataset | target (method) | `mf_merge1` | `mf_merge2` | `mf_merge3` | `mf_merge4` |
|---|---|---|---|---|---|
| mushrooms | 13.18 (bp_ssn_bns_c20, added) | 9.546 [8.837, 9.958] | 9.546 | 9.546 [8.837, 9.958] | MF4-mushrooms |
| phishing | 12.54 (bp_ssn_bns_c20, added) | 7.374 [7.36, 8.549] | 7.374 | 7.374 [7.36, 8.549] | MF4-phishing |
| codrna | 4.501 (sketchysaga_nys) | 2.72 [2.72, 2.722] | 2.72 | 2.72 [2.72, 2.722] | MF4-codrna |
| shuttle | 74.61 (bp_ssn_bns, added) | 14.76 [10.67, 92.9] | 9.825 | 5.994 [4.404, 29.68] | MF4-shuttle |
| ijcnn1 | 5.502 (sketchysaga_ssn) | 3.283 [2.761, 3.283] | 3.283 | 3.283 [2.761, 3.283] | MF4-ijcnn1 |
| protein | 32.75 (bp_ssn_bns, added) | 13.22 [11.83, 13.24] | 13.22 | 13.22 [11.83, 13.24] | MF4-protein |
| w8a | 20.68 (bp_ssn_bns, added) | 20.78 [19.74, 20.79]: not better | 20.78: not better | 15.42 [14.33, 40.17] | MF4-w8a |
| seismic | 10 (sketchysaga_ssn) | 5.591 [5.102, 5.592] | 5.591 | 5.32 [5.317, 5.322] | MF4-seismic |
| connect4 | 7.085 (bp_ssn_bns_c20, added) | 4.576 [3.988, 4.577] | 4.576 | 4.176 [3.626, 4.18] | MF4-connect4 |
| sensorless | none reaches | 104.6 [82.06, 188.1] | 82.82 (9/10) | 16.12 [14.36, 22.32] | MF4-sensorless |
| rcv1 | 9.003 (sketchysaga_nys) | 6.506 [6.506, 6.506] | 6.506 | 6.506 [6.506, 6.506] | MF4-rcv1 |
| realsim | 8 (sketchysaga_nys) | 5.501 [5.501, 5.501] | 5.501 | 5.501 [5.501, 5.501] | MF4-realsim |
| mnist | 14 (sketchysaga_ssn) | 12 [12, 12] | 12 | 12 [12, 12] | MF4-mnist |

More of `mf_merge3`'s cells (same source): selected `lr`: mushrooms 0.6169, phishing 0.0917, codrna 0.04585, shuttle
1.234, ijcnn1 0.05453, protein 0.01621, w8a 0.07711, seismic 0.0917, connect4 0.02293, sensorless 0.2181, rcv1
0.3668, realsim 0.3084, mnist 0.3668. At 1e-9 (target): mushrooms 11.2 (14.37), phishing 13.16 (15.84), codrna 4.531
(7.502), shuttle 19.14 (78.92), ijcnn1 4.322 (10), protein 19.17 (37), w8a 29.42 (22.07): no, seismic 8.425 (16),
connect4 10.73 (8.915): no, sensorless 24.54 (none reaches), rcv1 10 (14), realsim 10 (13.03), mnist 24 (22.5): no.
Default rule: mushrooms 31.42 (not better), phishing 10.82, codrna 2.72, shuttle 29.73, ijcnn1 3.283, protein 26.76,
w8a 18.66, seismic 6.882, connect4 4.167, sensorless 38.36, rcv1 6.506, realsim 6, mnist 12. Median seconds of the
loop: 0.20, 0.14, 0.19, 0.41, 0.25, 2.8, 4.1, 0.87, 1.0, 5.0, 8.0, 6.7, 7.4 in the order of the table (they depend
on the load of the node; I did not put the seconds of the methods beaten side by side, Section 8).

Printed by the evaluator's tree for `mf_merge3`: "BETTER THAN THE BEST PUBLISHED METHOD ON 13 OF 14 DATASETS (13
run; goal at lam main: at least 8 of 14). Against published and study baselines together: 13. At 1e-9: 10. Default
track against the tuned published best: 12." (news20 has no complete target and is not counted.)

## 4. What each version changed

### 4.1 `mf_merge2`: a cost-aware refresh clock

In the matrix shapes the second moment is refreshed at least every half pass. With exact matrices a refresh costs
`grams * rows / n` matrix passes: 3.6 on sensorless (55 Gram matrices of 3840 rows), 0.49 on shuttle. `mf_merge2`
changes the bound to `max(half a pass, 2 x the cost of one refresh)`. Only sensorless and shuttle change.

- Design seeds 0 to 3, `lr` of the parent's tuning, one run each (`s7.txt`). sensorless (`lr = 0.26`): factor 1:
  62.8, 55.5, 58.5, 56.6; factor 2: 58.3, 53.2, 57.2, 54.4; factor 4: 59.3, 50.0, 58.2, 51.1 (`mf_merge1`: 89.7
  and 104.7 on seeds 0 and 1). shuttle (`lr = 1.234`): `mf_merge1` 10.69, 9.73, 41.87, 10.71; factor 2: 8.84, 9.81,
  9.81, 10.32; factor 4: 9.85, 9.85, 9.86, 9.87.
- Evaluator: sensorless 104.6 -> 82.82 (9 seeds of 10), shuttle 14.76 -> 9.825; the eleven other cells equal.
- Superseded by the edge form (a refresh then costs at most 2 rows/n and the clock of the parent is fine); it stays
  useful for anyone who keeps exact matrices.

### 4.2 `mf_merge3`: the edge form of `cheapcurv`

Not my ingredient: `cc_curv_edge` writes `diag(p) - p p^T = sum_{a<c} p_a p_c (e_a - e_c)(e_a - e_c)^T` and samples
at most 2 pairs per row. I took its engine for the matrix branch, unchanged, under the same shape rule. Evaluator,
`mf_merge1` -> `mf_merge3`: sensorless 104.6 -> 16.12, shuttle 14.76 -> 5.994, connect4 4.576 -> 4.176, seismic 5.591
-> 5.32, w8a 20.78 -> 15.42 (a change of the selected `lr`, not of the method: with `K = 2` the edge form is exact,
see 4.3); the binary datasets with the same selected `lr` are equal to the last digit.

### 4.3 w8a: bursts of the estimator and a tune that is close to a lottery

- At the same `lr` the two engines give the same w8a runs (27.27 on seed 0 at `lr = 0.0771` for `mf_merge3` and
  `cc_curv_edge`). The registered tune sent `adam_curv_psi`, `mf_merge1`, `mf_merge2` to `lr = 0.0459` because seed 1
  stalled at the coarse value 0.05, and `cc_curv_edge`, `mf_merge3`, `ms_adam_one_v2` to `lr = 0.0771`. Status:
  read in the evaluator's stored tuning records; the cause of the different outcome of the same arithmetic was not
  established (differences at the level of rounding between nodes are enough, see below).
- One run per `lr` and seed, seeds 0 and 1 (`s11.txt`, engine 2): `lr = 0.03`: 28.36; 0.0459: 20.79, 20.78; 0.058:
  25.11, 18.66; 0.075: 15.42, 80.03; 0.1: 15.42, fail; 0.15: fail. At `lr = 0.0771` with `mf_merge3`, seeds 0 to 9
  (`s17.txt`): median 19.72, 5 seeds above 20.68, largest 77.87.
- Trajectory (`traj.py`, `CURV_DEBUG=40`, `lr = 0.0771`): seed 2 goes smoothly to 1e-6 in 13 passes; seed 3 bounces
  between 1e-3 and 6e-2 from pass 4 to pass 30. The bounces are single updates where the estimator is 20 to 40
  times its usual norm (0.17 to 0.21 against 0.005 to 0.01), concentrated on a few rare features (indices 183, 158,
  197, 199, 48), with a step of Sigma length 0.05 to 0.1 against 0.005 to 0.017.
- My runs of seeds 0 and 1 at `lr = 0.0771` (27.27, 24.03) are not those the evaluator's tuning recorded at that
  value (a score near 15): the w8a runs are chaotic enough not to be reproducible from one node to another.

### 4.4 `mf_merge4`: a relative clipping radius

A step is never longer (in the Sigma norm) than 2 times the running mean, memory 0.99 and bias-corrected, of the
lengths of the steps taken so far; the absolute radius 1 of the parent stays. Two constants.

- Choice of the factor, w8a, `lr = 0.0771`, seeds 0 to 5, one run each (`s15.txt`): without: 27.27, 24.03, 14.33,
  77.87, 15.41, 15.41; factor 2: 24.03, 16.49, 14.33, 16.49, 15.41, 14.33; factor 3: 24.03, 14.33, 14.33, 22.94,
  15.41, 15.41; factor 5: 24.03, 14.33, 14.33, 43.42, 15.41, 33.72. `lr = 0.15` fails with every factor: the radius
  does not widen the range of `lr`.
- Ten dense datasets, seeds 0 to 2 (`s16.txt`): factor 2 equal or better everywhere; factor 3 mixed (shuttle 30.74,
  mushrooms 24.18 on one seed each).
- Factor 2 on the design seeds 0 to 9, `lr` fixed, one run per seed (`s17.txt`; table in
  `outputs/s17_clip_rel_ten_seeds.txt`), without -> with: w8a `lr = 0.0771`: median 19.72 -> 15.41, seeds above
  20.68: 5 -> 2, largest 77.87 -> 30.48; w8a `lr = 0.0545` and `0.0648`: unchanged (medians 18.66 and 16.50, one
  slow seed each: 40.18 and 34.81); shuttle: median 5.74 -> 4.94, largest 39.15 -> 12.81; mushrooms: median 9.55 ->
  9.54, largest 19.35 -> 9.95; sensorless: median 13.78 -> 13.21, largest 23.50 -> 15.51; connect4 (4.17), seismic
  (5.32), protein (13.23), phishing (7.67): unchanged to the digit.
- Evaluator: MF4-EVAL

### 4.5 `mf_merge5` (label broad): no first moment in the matrix shapes, no absolute radius

Found by repeating the removals of one constant on `mf_merge4` (Section 6, last item). With the exact matrices of
`mf_merge2`, `beta1 = 0` failed on sensorless (seed 0) and changed nothing else; with the edge form and the relative
radius it is equal or better almost everywhere and it removes most of the spread between seeds. `mf_merge5` =
`mf_merge4` with, in the matrix shapes, `beta1 = 0` (the step is `eta_t P(V_hat) g_t`) and no absolute clipping
radius (the relative one stays), and with the guard of Section 5 in the diagonal shape. The diagonal shape keeps
`beta1 = 0.9`. A method with no first moment is outside A5.1: **label broad** (A6.1).

- Design seeds 0 to 9, one run per seed, `lr` fixed at the value the evaluator selected for `mf_merge3` (`s20.txt`,
  `s23a.txt`; table in `outputs/s23_no_first_moment.txt`). Median (largest) over the ten seeds, `mf_merge4` ->
  `mf_merge5`:

| dataset | at 1e-6, `mf_merge4` | at 1e-6, `mf_merge5` | at 1e-9, `mf_merge4` | at 1e-9, `mf_merge5` |
|---|---|---|---|---|
| w8a | 15.41 (30.48) | 14.33 (25.11) | 29.93 (53.12) | 25.65 (47.71) |
| shuttle | 6.00 (11.76) | 4.95 (4.96) | 9.65 (15.98) | 7.03 (8.62) |
| mushrooms | 9.555 (17.09) | 8.57 (9.39) | 11.19 (20.65) | 11.21 (11.23) |
| phishing | 7.96 (9.13) | 7.07 (8.55) | 13.71 (17.85) | 11.40 (11.99) |
| sensorless | 14.37 (16.71) | 14.39 (15.53) | 24.02 (25.69) | 23.54 (24.57) |
| protein | 13.23 (13.24) | 13.23 (14.28) | 19.82 (21.61) | 20.46 (21.61) |
| connect4 | 4.17 (4.18) | 4.18 (4.19) | 11.28 (12.39) | 9.64 (12.39) |
| seismic | 5.32 (5.32) | 5.32 (5.33) | 7.91 (8.43) | 7.91 (8.43) |
| codrna | 2.72 (2.72) | 2.72 (2.72) | 4.79 (4.79) | 3.76 (4.27) |
| ijcnn1 | 2.76 (3.28) | 3.28 (3.28): worse | 4.32 (4.32) | 4.32 (4.32) |

- The range of `lr` widens (`s23b.txt`, seeds 0 to 2, `mf_merge5`): at 1.5 times that `lr`: w8a 12.17 three times,
  sensorless 12.07, 10.91, 10.91, mushrooms 7.65, 7.65, 8.88, shuttle 8.09, 4.43, 4.95, phishing 8.55, 8.55, 9.80
  (worse), protein 13.24, 14.28, 14.28; at that `lr` divided by 1.5: w8a 18.67, 18.66, 18.65, sensorless 18.95,
  18.94, 18.94, protein 18.02 three times. `mf_merge4` was not run at these values; on w8a its parents fail on one
  seed of two at `lr = 0.1` and on all at 0.15 (Section 4.3).
- The absolute radius alone (`mf_dev9`: `mf_merge4` without it, `beta1 = 0.9`; `s23b.txt`, seeds 0 to 9): w8a,
  protein, connect4, seismic, codrna, ijcnn1, phishing equal to `mf_merge4` on every seed; mushrooms largest 17.09
  -> 9.96; sensorless median 14.37 -> 14.95, largest 16.71 -> 18.88; shuttle median 6.00 -> 6.26, largest 11.76 ->
  9.65. Its removal is neutral within the spread; it was removed.
- **The diagonal shape needs its first moment** (`mf_dev8`, `s24.txt`, seeds 0 and 1, `lr` of the registered
  tuning): without it rcv1 6.00, 6.00 (with: 6.51, 6.51), realsim 5.50, 5.50 (equal), mnist NOT reached (gap 6.4e-3
  and 6.3e-3 at 100 passes; with: 13.00, 12.00). So the first moment of Adam is what carries the dense
  high-dimensional dataset in the diagonal shape, and it is what destabilizes the matrix shapes. Reading, not a
  proved mechanism: with a curvature matrix as preconditioner the step is already near a Newton step and the
  momentum only keeps a burst of the estimator alive for about ten updates.
- Ten-seed medians of the registered procedure: MF5-CELLS

## 5. Stage B (`lam = 1e-2/n`), own copy

Ten-seed medians of the registered procedure, own copy (`python3 adam/tools/dev_score.py --methods <method> --lam
ill`). Targets of connect4, rcv1, realsim, news20 are incomplete at this `lam`.

| dataset | target | method | figure [smallest, largest], seeds | at 1e-9 | default rule | selected lr |
|---|---|---|---|---|---|---|
| mushrooms | 20 (lbfgs) | `mf_merge1` | 13.51 [12.38, 29.96] 10/10 | 18.29 (46) | 78.67: no | 1.467 |
| phishing | 20 (table_adam) | `mf_merge1` | 9.143 [7.374, 10.8] 10/10 | 13.71 (52) | 15.42 | 0.0917 |
| protein | none reaches | `mf_merge1` | 21.61 [20.46, 24.05] 10/10 | 34.55 | not reached | 0.00964 |
| w8a | none reaches | `mf_merge1` | 47.7 [46.69, 86.49] 10/10 | not reached | 46.14 | 0.0545 |
| rcv1 | incomplete (study baseline lbfgs 48) | `mf_merge1` | not reached 0/10 (1e-3 in 20 passes, 10/10) | not reached | not reached | 0.183 |
| realsim | incomplete | `mf_merge1` | not reached 0/10 (1e-3 in 19 passes, 10/10) | not reached | not reached (1e-3: 2/10) | 0.183 |
| shuttle | none reaches | `mf_merge3` | 88.42 [70.97, 102.7] 7/10 | not reached | not reached | 0.130 |
| ijcnn1 | 5.502 (sketchysaga_ssn) | `mf_merge3` | 2.763 [2.76, 3.283] 10/10 | 4.322 (10) | 3.283 | 0.05 |
| seismic | 11 (sketchysaga_ssn) | `mf_merge3` | 5.317 [5.315, 5.319] 10/10 | 8.421 (16) | 6.882 | 0.109 |
| sensorless | none reaches | `mf_merge3` | 93.97 [92.89, 93.98] 7/10 | not reached | not reached | 0.218 |

On the binary datasets `mf_merge1` and `mf_merge3` are the same method (with two classes the edge form is exact),
and the evaluator's stage B scoreboard of 23:17 has the same two cells for `mf_merge3` (mushrooms 13.51, phishing
9.143). Not run: codrna, connect4 (the account was at its cap of jobs when the driver reached them).

Reading: better than the best published method on the 8 datasets run in the matrix shapes (4 of them because no
published method reaches), with two cells at 7 seeds of 10, just above the bar of 6; **the diagonal shape fails at
this `lam`**. Two design checks at this `lam` (`s21.txt`, one run per seed; `outputs/s21_s24_s25_stageB_diag_sanity.txt`):
- The relative radius changes nothing there: at the `lr` selected for `mf_merge3`, seeds 0 to 4, sensorless 95.11,
  93.95, 96.23, 95.10, 102.97 (`mf_merge3`) against 95.11, 92.88, 93.96, 93.96, 95.12 (`mf_merge4`); shuttle 72.02,
  74.15, 72.03, 70.97, 74.13 against 72.03, 73.10, 72.02, 70.97, 72.03. The 7 seeds of 10 are a matter of budget
  (72 to 95 of the 100 allowed), not of bursts.
- **A NaN of the diagonal shape, and its guard.** realsim with the default rule (`lr = 0.4`): `mf_merge4` ends in NaN
  after 9 passes on seeds 0 and 1 ("diverged") and completes on seed 2 (gap 3.8e-4 at 100 passes). The table
  statistic of the second moment is a running sum of differences of non-negative terms; rounding leaves it
  slightly negative and the square root gives NaN (seen first by the lineage `merge_strict`). `_mf_engine6.py` clips
  it at 0 where it enters the second moment: the three seeds complete (gaps 4.0e-4, 3.8e-4, 3.8e-4 at 100 passes).
  The guard removes the NaN; it does not make the diagonal shape reach 1e-6 at this `lam`.

## 6. What was tried and did not work

All: design seeds, one run per seed, `lr` of the registered tuning of the parent unless said.

- **No cap on the refresh distance** (`s6.txt`, seeds 0, 1): w8a 67.68, 67.67 (against 20.79, 20.78); protein 24.80,
  23.81 (13.24, 13.23); mushrooms 20.29, 23.29 (9.55, 9.53); better on shuttle (9.39, 9.40 against 10.69, 9.73) and
  connect4 (3.81, 4.31 against 4.58) only.
- **A clock proportional to the cost of a refresh** with no half-pass bound (`s12.txt`, factors 2.5, 5, 10): worse
  on mushrooms, codrna, ijcnn1, and on w8a at 2.5.
- **sensorless with exact matrices** (`s2.txt`, `s5.txt`; before the edge form): Kronecker shape: not reached (5e-6
  at 100); `rows_mult = 2`: fails on seed 0; curvature rows read from the table: 81.1, 80.9; `rows_mult = 4` with no
  cap: 43.5, 45.5, 42.5, 36.5 (seeds 0 to 3), the best exact-matrix setting, still about 3 times the edge form on the same seeds and `lr` (13.21, 13.20, 17.71, 14.35; `s13.txt`).
- **One `d x d` matrix per class ("blocks")** in place of the full or Kronecker shape (`s3.txt`): protein 19.90,
  25.12 against 13.24; sensorless 78.13, 33.44; shuttle 13.65, 13.66 against 11.64, 9.75; better on connect4 only
  (3.51 against 4.58). On mnist (`s4.txt`, seed 0) with the exponent of the rule (0.94): not reached at `lr` 0.02,
  0.08, 0.3 (gap 0.58 to 0.71 at 100 passes, about 540 s); with exponent 1/2: 15.19 at `lr = 0.08` in 94 s (the
  diagonal shape: 12 in about 7 s).
- **Single-knob cures of w8a** (`s11.txt` at `lr = 0.058`, then `s12.txt` on the ten dense datasets): `beta2 = 0.25`:
  w8a 15.42, 15.41 but shuttle 76.85, 68.16 and sensorless 115.85; refresh at least every quarter pass: 17.45,
  18.57; importance share 0.25: w8a 17.58, 17.58 but sensorless and shuttle fail, phishing 25.90; floor of the
  importance law 0.3: 17.58, 17.58 but sensorless 107.57, shuttle 62.27; `beta1 = 0.5`: no change (18.66); exponent
  0.6: 14.33 and a failure; `rows_mult = 4`: 28.32, 82.50.
- **Live floor** of the diagonal between two refreshes (`s14.txt`, w8a, seeds 0 to 5, `lr = 0.0771`): 14.33, 15.41,
  98.34, 15.42, 35.88, 14.33 against 27.27, 24.03, 14.33, 77.87, 15.41, 15.41: it moves the slow seeds, it does not
  remove them. Kept in the engine, off.
- **A default rule `lr = c / hmax^(1-p)`** from the largest eigenvalue of the first second moment (`hmax.py`): the
  constant that reproduces the tuned `lr` ranges from 0.019 (protein) to 1.42 (mushrooms): refuted.
- **A deterministic finish** (`_mf_engine5.py`, `s18.txt`; table in `outputs/s18_polish.md`): after 2, 3 or 4 passes,
  full residuals, the Hessian on a share of the rows, exponent-one steps with Armijo halving. Seeds 0, 1: worse at
  1e-6 on protein (15.2 to 16.4 against 13.2), mushrooms (12.3 to 13.7 against 9.5), phishing (8.6 to 12.3 against
  7.4); fails on sensorless and seismic; better at 1e-9 only on w8a (21.0 to 22.4 against 33.7 to 38.0) and connect4
  (7.1 to 8.7 against 10.2 to 12.4), the two dense datasets where the method loses at 1e-9. Not adopted: it would
  need a rule that switches it on, and that rule would be fitted on two datasets.
- **The extrapolated estimator of `zoo_momentum`** (`zm_mf_xg`: the first moment fed with `g_t + 0.9 (g_t -
  g_{t-1})`, NAdam with constant mu) on top of `mf_merge4` (`_mf_engine6.py`, `s20.txt`, seeds 0 to 4, `lr` selected
  for `mf_merge3`, without -> with, sorted): w8a 15.41, 15.41, 15.41, 15.42, 28.36 -> 14.33, 14.33, 16.50, 17.58,
  24.02; shuttle 5.46, 5.46, 5.99, 6.53, 11.76 -> 4.42, 4.94, 4.94, 5.47, 7.02; sensorless 13.22, 14.37, 14.37,
  15.51, 16.71 -> 14.37 four times, 16.72; phishing 7.37 three times, 7.96, 7.96 -> 7.37, 7.37, 7.96, 8.55, 9.13;
  mushrooms 8.84, 9.55, 9.55, 9.56, 11.17 -> 9.58 to 9.60; protein, connect4, seismic, codrna equal; ijcnn1 equal
  but one seed (3.28 -> 2.76). At 1e-9: connect4 10.18, 10.18, 10.19, 12.38, 12.39 -> 8.61, 9.09, 10.18, 11.29,
  12.38; w8a 25.11 to 43.42 -> 25.11 to 35.88. Reading: better on shuttle, worse on phishing, within the spread of
  the seeds elsewhere, at a fixed `lr`. Not adopted on this evidence; the gains its authors report against
  `mf_merge1` (ten seeds, their copy, with a tune) are on the datasets that the edge form and the relative radius
  already moved. A tune of both was not run.
- **Removal of one constant at a time from `mf_merge4`** (`s22.txt`, seeds 0 to 2, same `lr`; table in
  `outputs/s22_removals_mf_merge4.txt`; the unchanged method on these seeds: w8a 15.42, 28.36, 15.41; sensorless
  16.71, 14.37, 15.51; shuttle 5.46, 5.99, 6.53; mushrooms 9.55, 8.84, 11.17; phishing 7.37 three times; codrna
  2.72; ijcnn1 2.76; protein 13.23; seismic 5.32; connect4 3.62, 4.17, 4.18). Burn-in 0: worse on codrna (4.27,
  3.75, 3.75), phishing (9.81, 8.54, 9.80), ijcnn1 (3.28 three times): kept. Diagonal floor 0: better on seismic
  (4.82 three times) and sensorless (14.35), worse on phishing (9.14, 7.96, 7.36) and one seed of w8a (34.80):
  kept. Floor of the importance law 0: shuttle 11.76, 7.05, 5.99, phishing 7.96, 8.55, 7.37: kept. `rows0_mult = 1`:
  within the spread but mushrooms 14.48 on one seed, protein 12.91 three times (better): kept, not enough evidence.
  The two removals that held are in Section 4.5.

## 7. Ingredients

1. **Shape rule and union engine** (`shape_rule`, `run_mf` in `_mf_engine3.py` or `_mf_engine4.py`). Effect
   (evaluator, counts in force at 23:17): the matrix parent alone 9 (`adam_curv_psi`, 11 datasets run), the diagonal
   parent alone 7 (`adam_visit`, with two tuned hyperparameters), the union 12 (`mf_merge1`) and 13 with the edge
   form (`mf_merge3`), with one tuned hyperparameter. To adopt: import the engine and call `run_mf(prob, cfg, seed,
   rec, {"dim_max": 512, "matrix": ..., "diag": ...})`; or copy the three functions in front of any two engines.
2. **Edge form** (lineage `cheapcurv`, `_cc_curv.py`; the matrix branch of `_mf_engine3.py`). Effect (evaluator,
   `mf_merge1` -> `mf_merge3`): sensorless 104.6 -> 16.12, shuttle 14.76 -> 5.994, connect4 4.576 -> 4.176. To adopt:
   the options `"pairs": 2, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0`.
3. **Relative clipping radius** (`_mf_engine4.py`, step block of `run_curv`, options `clip_rel = 2.0`,
   `clip_rel_beta = 0.99`). Effect (design seeds 0 to 9, one run per seed, fixed `lr`, Section 4.4): w8a at `lr =
   0.0771` median 19.72 -> 15.41, seeds above the target 5 -> 2; largest of shuttle 39.15 -> 12.81, of mushrooms
   19.35 -> 9.95, of sensorless 23.50 -> 15.51; four datasets unchanged. To adopt: eight lines after the absolute
   clipping (keep a running mean of `eta * |step|` outside the burn-in and bound the radius by twice it).
4. **Cost-aware refresh clock** (`_mf_engine2.py`, option `refresh_cost = 2.0`). Effect (evaluator): sensorless
   104.6 -> 82.82 (9/10), shuttle 14.76 -> 9.825, nothing else changes. Only for exact matrices.
5. **`eps_rel = 1` in the diagonal shape** (`DIAG` in the method files): removes the second tuned hyperparameter of
   `adam_visit`. Effect (evaluator): rcv1 6.506, realsim 5.501, mnist 12 [12, 12], against 6.506, 5.501, 12.5 for
   `adam_visit` with `eps_rel` tuned.
6. **The constants that cannot be removed** (`outputs/s8_removals.md`, design seeds 0 and 1, `mf_merge2`): burn-in 0
   is worse on codrna (3.76), phishing, protein; diagonal floor 0: shuttle 88.93 on seed 0; `rows0_mult = 1`: shuttle
   24.32, mushrooms 26.19; `law_lip = 0` or importance share 0: w8a, sensorless, shuttle fail (protein better: 11.84);
   `beta1 = 0`: sensorless fails on seed 0, all others equal; no clipping: equal everywhere but sensorless (75.89 on
   seed 0) and mushrooms (8.85); floor of the law 0: mushrooms 20.78 on seed 1. REMOVALS-SHORT
7. **The diagnosis of w8a** (Section 4.3): any lineage that quotes a w8a figure of this family should quote the
   selected `lr` and the range over the seeds with it.

Published baselines measured by this lineage: none (it implemented no published method). The targets it is compared
with were lowered during the round by `bp_ssn_bns` and `bp_ssn_bns_c20` (lineage `base_published`).

## 8. Not checked

- The seconds of the loop side by side with those of the methods beaten (A4.4 asks for them to be reported: they are
  in Section 3 for `mf_merge3`; the comparison was not made).
- The unbiasedness of the estimators (given the table) and of the edge-form sampling, numerically: taken from the
  parents' notes.
- The registered procedure in my own copy at `lam main`: not run for any of the four methods (the evaluator's runs
  are the only ten-seed figures at `lam main`); so there is no cross-check of the evaluator's cells from my side.
- `mf_merge4` at stage B and at 1e-9 beyond what Sections 3 and 5 say; `mf_merge3` at stage B on codrna, connect4,
  mushrooms, phishing, protein, w8a, rcv1, realsim (the first four cells of the table of Section 5 are `mf_merge1`'s,
  equal by construction on binary data but run with another engine file).
- The Adam check on `_mf_engine5`.
- Reproducibility from one node to another: the w8a runs differ (Section 4.3); the other cells of `mf_merge1` were
  equal to the parents' to the last digit in the evaluator's tree.
- The literature, for novelty: nothing here is claimed new. The matrix branch is a subsampled Newton-type method
  with a damped exponent on a variance-reduced estimator; the relative radius is a trust radius on the step length.
- The auditor's reading of `mf_merge3` and `mf_merge4` (column empty at 23:17).

## 9. For the next agent of the lineage

NEXT-STEPS
