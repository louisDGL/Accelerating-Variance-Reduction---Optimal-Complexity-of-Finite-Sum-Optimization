# Second round, lineage `merge_free`: one method under one shape rule (integrator, round 1)

Started 23 Dec 2026, 22:38. Every figure of this note is a **development result** (protocol, Amendment 4, A4.2): the
datasets were used to design the methods that are merged here. Status of each statement: numerical unless labelled
otherwise. Kinds of figures: "one run" (a design seed below 10), "ten-seed median of the registered procedure,
evaluator" (the figures that count, A6.3), "ten-seed median, own copy". The note is written as the work goes.

## 0. Overview

**What the lineage built.** `mf_merge1`: the union, under ONE rule for the shape of Adam's second moment, of two
methods of other lineages, with nothing else changed: `adam_curv_psi` (lineage `design_adam_curv`; matrix second
moment fed by the model-label second moment of the per-sample gradient, i.e. the Hessian) and `adam_visit` (lineage
`design_adam_sparse`; diagonal second moment read off a reshuffled table with visit weights), the second with its
`eps_rel` fixed at 1 so that the union has ONE tuned hyperparameter (`lr`). The rule never names a dataset: the
second moment takes the largest shape whose factorized matrix has a dimension of at most 512: full on the gauge
subspace if `(K-1) d <= 512`; Kronecker `A (x) B` with `B` of size `d x d` if `d <= 512`; diagonal otherwise (`d >
512` or sparse data).

**Evaluator's count of `mf_merge1` (submission `1223-224321`, label strict; read on the scoreboard at 22:49): better
than the best published method on 13 of the 13 counted datasets**, against published and study baselines together
13, at 1e-9 11 (not w8a: 38.59 against 27 of exact Newton; not mnist: 24 against 22.5), default rule 12 (not
mushrooms: 31.42 against 17.34), geometric mean of figure/target 0.5517 over the 12 datasets with a target. It was
the first of 5 measured candidates of 5 lineages at that time (best of the round so far by count). Its figures
on the ten dense datasets with `d <= 512` are those of `adam_curv_psi` to the last digit (same code, same seeds),
on rcv1 and realsim those of `adam_visit` at `eps_rel = 1`, and on mnist 12 [12, 12] 10/10.

**Three things a reader must know before quoting "13 of 13".**
1. It is a union of two methods under a rule whose bound (512, also used for the Kronecker shape) was fixed
   KNOWING where each parent fails: the Kronecker shape of `adam_curv_psi` needs 108 passes + matrix passes on
   mnist (`d = 784`), the diagonal method fails on protein (`d = 356`). The rule is one line and has one constant,
   but it was placed between these two datasets by looking at them.
2. sensorless is "reached where no published method reaches" with a sum of **104.6** passes + matrix passes (13 +
   91.6), above the budget of 100 if matrix passes are counted in it. `mf_merge2` (below) answers this.
3. In the matrix shapes the method is in substance a subsampled Newton-type method on a SAGA table (exponent
   between 1/2 and 1, `beta1 = 0.9` carries none of the gain according to the parent's ladder); the label strict
   is that of the two parents and rests on the same reading of A5.1.

**Second version, `mf_merge2` (to be submitted): a cost-aware refresh clock.** In the matrix shapes the second
moment is refreshed at updates 0, 8, 16, 32, ... and then at least every half pass. `mf_merge2` changes the last
bound to `max(half a pass, 2 x the cost of one refresh counted in passes)` (a refresh costs `grams * rows / n` matrix
passes). It changes two datasets only (the others are bit-identical): sensorless (55 Gram matrices of 3840 rows per
refresh: 3.6 matrix passes) and shuttle (21 of 1024 rows: 0.49). Design seeds 0 to 3, `lr` of the parent's tuning,
one run each: sensorless 58.3, 53.2, 57.2, 54.4 (passes + matrix passes; `mf_merge1`: 89.7 and 104.7 on seeds 0
and 1); shuttle 8.8, 9.8, 9.8, 10.3 (`mf_merge1`: 10.7, 9.7, 41.9, 10.7). Section 3.

**Ingredients for the other integrators (most useful first).** Section 5.

**What failed.** Section 4: no cap on the refresh distance (w8a 67.7 against 20.8), the Kronecker shape on
sensorless, fewer curvature rows on sensorless, class-diagonal blocks instead of the full or Kronecker matrix
(protein 19.9 and 25.1 against 13.2).

Sections: 1 files and commands, 2 `mf_merge1` (description, checks, evaluator's cells), 3 the cost-aware clock,
4 what was tried and did not work, 5 ingredients, 6 not checked.

## 1. Files and commands

Private copy of the harness: made with `bash adam/tools/dev_copy.sh merge_free`. Copies kept in the repository:
`adam/dev2/merge_free/` (method files, engines, scripts, printed outputs as text).

- `mf_merge1.py`, engine `_mf_engine.py` (submission `1223-224321`). The engine is built by `build_engine.py` from the
  two submitted engines of the queue (`_curv.py` of submission `1223-222842`, `_tas.py` of submission
  `1223-222844`), copied unchanged from their first constant on, plus a dispatcher of 30 lines (`shape_rule`,
  `psi_of`, `run_mf`).
- `mf_merge2.py`, engine `_mf_engine2.py` (built by `patch2.py` from `_mf_engine.py`: the option `refresh_cost` and
  the shape "blocks").
- `runs.py`: the quick loop (a list of runs in one cluster job, one line per run). `check_adam.py`: rule A5.1 (a).
- Commands, from the root of the private copy: `python3 adam/tools/cluster.py run -c 16 -t 9 -n merge_free-q --
  python3 work/runs.py work/<spec>.txt`; the spec files `s1.txt` to `s8.txt` are kept with their outputs.

## 2. `mf_merge1`

### 2.1 Description

The docstring of `mf_merge1.py` is the reference. In short:

- first moment: `m_t = 0.9 m_{t-1} + 0.1 g_t`, bias-corrected, `g_t` a SAGA-type table estimator on a table that
  starts empty, batches from a fresh permutation per pass, the table correction weighted by the share of the rows
  not yet visited in the pass (the two parents found this weight independently);
- second moment: an exponential average of a second moment of the PER-SAMPLE gradients, of the shape given by the
  rule: matrix shapes: the model-label second moment (Fisher matrix = Hessian) on `max(1024, 8 dim)` sampled rows at
  the current iterate, `beta2 = 0.5` per refresh; diagonal shape: the second moment of the gradients stored in the
  table, `beta2 = 0.99` per update;
- step: `(V_hat + lam I)^(-p) m_hat` with `p = 1 - psi/2` and a clipped constant `lr` (matrix shapes);
  `m_hat / (sqrt(V_hat) + eps_t)`, `eps_t = sqrt(mean V_hat)`, constant `lr`, gauge projection (diagonal shape).
- Tuned: `lr` (log box centred on 0.1, matrix shapes; 0.4, diagonal shape). Default rule: `0.03 * 2^psi` (matrix
  shapes), `0.4` (diagonal shape).

Label: **strict**. What survives of Adam: the first-moment recurrence (`beta1 = 0.9`, bias correction) everywhere;
the second-moment recurrence as a bias-corrected exponential average everywhere, of another statistic than `g_t o
g_t`; the step `m_hat` times a negative power of `V_hat`, with Adam's exponent 1/2 in the diagonal shape only.

### 2.2 Checks (numerical)

Command: `python3 adam/tools/cluster.py run -c 8 -t 9 -n merge_free-q -- bash -c "python3 work/check_adam.py phishing
0.02 4 && python3 work/runs.py work/s1.txt"` (22:43).

- Rule A5.1 (a), plain Adam (`lr_0 = 0.02`, 4 passes = 345 updates, seeds 0 and 10, against
  `adam/bench/methods/adam.py`): `run_tas` with the options `PLAIN`: 345 / 345 updates, 7 / 7 checkpoints, largest
  entrywise difference of the final iterates 0 on both seeds, largest difference of the recorded gaps 0;
  `run_curv` with the options `ADAM`: 2.8e-16 and 2.2e-16 (largest entry 0.74), gaps 0 and 5.0e-17.
- Equivalence with the parents (one run each, seed 0, stop at 1e-6): mushrooms `lr = 0.6`: 7.57 + 1.95 = 9.52 for
  `mf_merge1` and for `adam_curv_psi`, last gap 1.66e-07 both; protein `lr = 0.0162`: 10.11 + 3.13 = 13.24 both, last
  gap 4.41e-07 both; rcv1 `lr = 0.4`: 6.51 for `mf_merge1` and for `adam_visit` at `eps_rel = 1`, last gap 6.25e-07
  both.

### 2.3 The evaluator's cells (ten-seed medians of the registered procedure, evaluator; read at 22:50)

Command: `python3 adam/tools/dev_score.py --methods mf_merge1` from the root of the evaluator's copy. Figure = median
of passes + matrix passes to 1e-6; all cells 10/10 seeds.

| dataset | target (method) | `mf_merge1` [smallest, largest] | median passes | selected lr | at 1e-9 (target) | default rule | loop s (median) |
|---|---|---|---|---|---|---|---|
| mushrooms | 17.34 (bp_ssn_bns, added) | 9.546 [8.837, 9.958] | 7.587 | 0.6169 | 11.2 (18.73) | 31.42 | 0.16 |
| phishing | 13.14 (bp_ssn_bns, added) | 7.374 [7.36, 8.549] | 6.008 | 0.0917 | 13.16 (17.38) | 10.82 | 0.11 |
| codrna | 4.501 (sketchysaga_nys) | 2.72 [2.72, 2.722] | 2.5 | 0.04585 | 4.531 (7.502) | 2.72 | 0.19 |
| shuttle | 75 (nus_saga) | 14.76 [10.67, 92.9] | 7 | 1.234 | 27.46 (727) | 56.76 | 0.51 |
| ijcnn1 | 5.502 (sketchysaga_ssn) | 3.283 [2.761, 3.283] | 3.002 | 0.05453 | 4.322 (10) | 3.283 | 0.32 |
| protein | 33 (newton_exact, added) | 13.22 [11.83, 13.24] | 10.1 | 0.01621 | 19.17 (37) | 26.76 | 2.3 |
| w8a | 25 (newton_exact, added) | 20.78 [19.74, 20.79] | 19 | 0.04585 | 38.59 (27): no | 18.66 | 5.5 |
| seismic | 10 (sketchysaga_ssn) | 5.591 [5.102, 5.592] | 5.001 | 0.1091 | 8.286 (16) | 7.208 | 0.76 |
| connect4 | 10 (cov_saga) | 4.576 [3.988, 4.577] | 3.5 | 0.02293 | 10.95 (15.5) | 4.577 | 0.67 |
| sensorless | none reaches | 104.6 [82.06, 188.1] | 13 | 0.2594 | 153.9 (none) | 241.8 | 4.4 |
| rcv1 | 9.003 (sketchysaga_nys) | 6.506 [6.506, 6.506] | 6.506 | 0.3668 | 10 (14) | 6.506 | 4.1 |
| realsim | 8 (sketchysaga_nys) | 5.501 [5.501, 5.501] | 5.501 | 0.3084 | 10 (13.03) | 6 | 3.0 |
| mnist | 14 (sketchysaga_ssn) | 12 [12, 12] | 12 | 0.3668 | 24 (22.5): no | 12 | 5.2 |

Printed by the evaluator's tree: "BETTER THAN THE BEST PUBLISHED METHOD ON 13 OF 14 DATASETS (13 run; goal at lam
main: at least 8 of 14). Against published and study baselines together: 13. At 1e-9: 11. Default track against the
tuned published best: 12." (news20 is not counted.) The loop seconds of the methods beaten are in the stored cells
of the repository; I did not put them side by side in this round (Section 6).

## 3. The cost-aware refresh clock (`mf_merge2`)

(filled below as the runs come back)

## 4. What was tried and did not work

(filled below)

## 5. Ingredients

(filled below)

## 6. Not checked

(filled below)
