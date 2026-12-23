# Second round: the auditor's reading of the methods against the rules

Written by the auditor of the second round (protocol, Amendment 6). Incarnation 1: 23 Dec 2026, 22:36 to about
22:55. The auditor designs nothing: it reads the methods that stand highest on the evaluator's scoreboard, and the
added published baselines that lower a target, against Amendments 4 to 6, and tries to break their figures. Every
figure below is a **development result** (A4.2): the datasets were used to design the methods.

## Overview

| method | label | verdict | the figure that is in doubt |
|---|---|---|---|
| `adam_curv_psi` | strict (exponent 0.50 to 0.99, set by a rule) | **pass** | sensorless is counted at 104.6 passes + matrix passes, above 100: the count is 10 of the 10 dense datasets run, 9 without it. The exponent rule was fitted on 10 datasets through reporting-seed medians and fails on mnist by its author's own test. |
| `table_adam_fisher` | strict (exponent 1 everywhere) | **pass** | 7 of the 10 dense datasets run; it reaches 8 only if mnist holds (cell not there when read). |
| `tad_floor` | strict | **doubt** | the second tuned hyperparameter carries a switch between two step forms (a third tuned choice); 5 of the 10 dense datasets run, two of them with q at the edge of the tried values. |
| `adam_visit` | strict in form | **doubt** | mushrooms is a first-passage win (all ten seeds end above 1e-6): 7 of 12 run, 6 without it. On phishing, ijcnn1 and rcv1 the scalar limit of the method, with no per-coordinate second moment, also beats the target. |
| `newton_exact` | published (added baseline) | **pass** | none: protein 33 and w8a 25 recounted. |
| `mf_merge1` | strict (claimed) | not read yet | submitted at 22:43 |

What holds for all four designs (status: numerical, my own runs unless said):

1. **Accounting: no breach found.** A recount that wraps every primitive of the harness (core.py unchanged) gives,
   on every run made, the passes and the matrix passes of the recorder to the last digit; no method reads the data
   matrix or the labels directly, none writes a counter, every back-projection is on the rows of the last charged
   call, nothing is spent uncharged before the first update. Runs: Section "Recounts".
2. **The plain-Adam setting of each engine is plain Adam** (A5.1 (a)): the iterates of `adam.py` to the last bit
   (`_amat`, `_tas`) or to 2.8e-17 (`_curv`, `_tad`), with identical recorded gaps (one run: mushrooms, seed 10,
   lr 1e-3, 3 passes, 190 updates).
3. **The evaluator reproduces the authors.** Same selected configurations and same medians on 40 of the 42 cells
   compared (10 dense datasets x 4 methods, plus rcv1 and realsim for `adam_visit`); the two differences are
   explained in point 5 and touch no counted figure.
4. **None of the four is "Adam" without a qualifying sentence** (A5.1 (b)): exponent between 0.50 and 0.99 by a
   rule (`adam_curv_psi`), exponent 1 (`table_adam_fisher`), a second moment that tends to a table statistic
   (`tad_floor`, second form), a tuned scalar damping that can swamp the second moment (`adam_visit`). No V is
   frozen and no beta1 is zero in a selected configuration.
5. **Runs are deterministic on one node and not bit-reproducible across nodes.** The same configuration and seed
   run twice in one process give identical checkpoints (all four methods). But with identical file hashes in the
   stamps, the tuning scores of the same configurations differ between the evaluator's node and the author's:
   `table_adam_fisher` on sensorless (19 of 34 configurations with another final gap; another configuration
   selected; both fail), `tad_floor` on codrna (one coarse configuration at 10.50 against 12.00 passes; another
   box extension; medians 7.5 against 10.0, both above the target 4.5). Cause not tested (rounding of the linear
   algebra on different processors is the candidate). Consequence: a cell can depend on the node that ran it when
   its runs are near a threshold or do not converge.
6. **Uncharged floating-point work.** By the harness's rule a back-projection costs nothing ("the second half of
   the same gradients"). The designs add stacked and squared back-projections: per charged pass, in units of
   passes (r c/(2K) gradients, the accounting of `prob.project`), `table_adam_fisher` 0 to 0.04, `adam_curv_psi`
   0.36 to 0.79, `tad_floor` 0.44 (first form) and 1.07 (second form), `adam_visit` 0.50 to 0.59. This is inside
   the rules (the frozen `_wcs.py` and the published `scaled_lsvrg` use the same free primitives) and it is the
   reason why the count in seconds that A4.3 asks for must be printed next to the count in passes.
7. **Design on the reporting seeds.** Three of the four notes say that variants were compared through ten-seed
   medians of the registered procedure, that is on the seeds 10 to 19 (`adam_curv_psi`: the table that fixed the
   exponent rule; `tad_floor`: sixteen variant files; `table_adam_fisher`: two earlier sweeps). The reporting
   seeds are no longer fresh for these methods; only `adam_curv_psi` has a check on seeds used for nothing else
   (seeds 2 to 9, by its author, not rerun here).

Scripts (all in `adam/dev2/auditor/`, run from the root of a private copy through `adam/tools/cluster.py`):
`recount.py` (the recount and the determinism check), `adam_switch.py` (plain-Adam setting against `adam.py`),
`read_cells.py` (selected configurations, per-seed figures, comparison of two trees), `eps_limit.py` (scalar
limit of `adam_visit`), `psi_table.py` (exponents of `adam_curv_psi`).

## Recounts

`python3 adam/dev2/auditor/recount.py --method M --dataset D [--cfg ..] --passes P [--twice]`, seed 10, one run
each. "same" = the harness counters equal my tally of the rows touched.

| method | dataset, configuration | passes | matrix passes | tally | twice |
|---|---|---|---|---|---|
| `adam_curv_psi` | mushrooms, default lr 0.0490, 8 passes (K = 2, full shape) | 7.993968 | 1.985352 | same | identical |
| `adam_curv_psi` | mushrooms, selected lr 0.6169, to the stop | 18.010340 | 3.871861 | same | - |
| `adam_curv_psi` | pendigits, default, 8 passes (K = 10, 45 Gram matrices per feed) | 7.984521 | 83.342674 | same | identical |
| `adam_curv_psi` | usps, default, 12 passes (kron shape) | 11.987930 | 4.646276 | same | identical |
| `table_adam_fisher` | mushrooms, default (0.125, 0.5), 8 and 23 passes | 7.992614, 22.992614 | 1.035943, 2.548498 | same | identical (8) |
| `table_adam_fisher` | pendigits, default, 8 passes (10 class blocks) | 7.990659 | 4.803843 | same | identical |
| `tad_floor` | mushrooms, default (0.016, 0.75), first form, 8 passes | 7.996184 | 0 | same | identical |
| `tad_floor` | mushrooms, (0.016, 0.925), second form, 23 passes | 22.987198 | 0 | same | identical |
| `tad_floor` | pendigits, default, 8 passes | 7.995730 | 0 | same | identical |
| `adam_visit` | mushrooms, default (0.4, 1), 8 and 23 passes | 7.992614, 22.992614 | 0 | same | identical (8) |
| `adam_visit` | pendigits, default, 8 passes | 7.990659 | 0 | same | identical |
| `newton_exact` | mushrooms, w8a, protein, to 1e-6 | 11, 13, 9 | 10, 12, 24 | matrix passes same; the passes are written by the frozen helper of `newton_cg.py`, one per function value, as my guard lists | - |

Limits of the recount: one seed, small datasets, a few passes; the selected configuration was recounted for
`adam_curv_psi` on mushrooms only; protein, mnist and the sparse datasets were not recounted.

## `adam_curv_psi` (design_adam_curv): pass

* **Label.** Strict with a qualification. beta1 = 0.9; V fed at updates 0, 8, 16, 32, ... then every half pass
  (beta2 = 0.5 per feed), not frozen; exponent p = 1 - psi/2 with psi the dispersion of the squared row norms:
  0.990 codrna, 0.949 phishing, 0.942 mnist, 0.939 protein, 0.871 ijcnn1, 0.706 connect4, 0.674 seismic, 0.647
  mushrooms, 0.530 shuttle, 0.524 w8a, 0.503 sensorless (`psi_table.py`, equal to the author's table). On four
  counted datasets the step is close to a Newton-type step with a subsampled Hessian and a momentum.
* **Hyperparameters.** One tuned (lr). About twenty constants set on the stage A datasets. The exponent rule was
  fitted on the ten dense datasets (author's note, Section 4, item 18) and its author's test on mnist refutes it
  as a general prescription (tuning seeds: 33.4 passes + matrix passes at p = 1/2 against 116.0 with the rule;
  target 14). Shape rule (K-1) d <= 512: only protein and mnist are on the other side.
* **Fragility.** sensorless: median 104.6 = 13.0 passes + 91.7 matrix passes, seeds from 82.1 to 188.1, three
  seeds of ten below 100 in sum: a failure if the budget of 100 covered the sum. shuttle: median 14.76, one seed at
  92.9 (above the target 75). w8a: 20.78 against the lowered target 25. No first-passage win, no edge.
* **Count read at 22:45** (evaluator's cells, `read_cells.py`): 10 of the 10 dense datasets run; rcv1 and realsim
  cannot run; mnist fails by the author's figure. At most 10 of 13; 9 without sensorless.

## `table_adam_fisher` (design_adam_matrix): pass

* **Label.** Strict with a qualification: exponent 1 on every dataset; V is one d x d matrix (K = 2) or K class
  blocks, averaged on the updates where the statistic is computed; the step is a damped block-Newton step on the
  first moment, times a scalar ratio.
* **Hyperparameters.** Two tuned (rho, lr); about twenty constants adjusted on the stage A datasets; the tuning
  extended its box on all ten datasets.
* **Fragility.** 7 of the 10 dense datasets run (mushrooms 11.8, phishing 7.08, codrna 2.562, ijcnn1 2.575,
  protein 8.72, seismic 4.692, connect4 5.911); 0/10 on shuttle, w8a, sensorless; no sparse data. The 8th dataset
  can only be mnist. codrna is selected at the edge of the tried values.

## `tad_floor` (design_adam_diag): doubt

* **The doubt.** `run()` branches on the tuned q: q <= 0.8 is one step form (S = g o g, gated cooldown), q > 0.8
  another (S = g o g + F read off the table, plain cooldown), and the threshold sits between two coarse values of
  q. The tuning picks per dataset the better of two methods; that is a third tuned choice (A4.4 allows two). The
  docstring says it plainly. First form selected on mushrooms, shuttle, ijcnn1, protein, w8a, seismic, sensorless;
  second on phishing, codrna, connect4.
* **Fragility.** 5 of the 10 dense datasets run (mushrooms 4.013, shuttle 17.5, ijcnn1 4.502, w8a 18, connect4
  7.5); q at the edge of the tried values on ijcnn1 and connect4. No first-passage win. rcv1, realsim, mnist were
  not there when read.
* **Way out.** Two method files, one per form, each counted alone; or a rule on the data in place of the threshold.

## `adam_visit` (design_adam_sparse): doubt

* **First-passage win on mushrooms.** 8 seeds of 10 touch 1e-6 at 17 or 18 passes; all ten end the 100 passes
  between 3.2e-6 and 9.4e-5. Median 17.5 against 18.5. The author's note says the same (Section 5.4). Not to be
  counted.
* **The second moment is swamped where eps_rel is large.** Step: lr mhat / (sqrt(Vhat) + eps_rel rms(Vhat)), eps_rel
  tuned (16 on phishing, 2.52 on rcv1, 1.59 on ijcnn1). Scalar limit (lr and eps_rel times 1000, no retuning;
  `eps_limit.py`, seeds 10 to 12, passes to 1e-6): phishing 9, 8, 9 (selected: 14, 7.5, 10; target 17.01); ijcnn1
  4.5, 4.5, 4.5 (selected 4, 4, 3.5; target 5.502); rcv1 7.5, 7.5, 8 (selected 6.5 three times; target 9.003);
  connect4 34, 28, 16 (selected 5.5, 5.5, 5); seismic 14, 15, 15 (selected 5, 5, 5); mushrooms not reached. On
  phishing, ijcnn1 and rcv1 the result is that of a table estimator with momentum and one scalar normalization.
* **Count read at 22:45.** 7 of 12 run by the rule (mushrooms, phishing, ijcnn1, seismic, connect4, rcv1,
  realsim), 6 without mushrooms; codrna is a tie at 4.501; at 1e-9 the scoreboard gives 2.

## `newton_exact` (added published baseline): pass

Damped Newton with the exact Hessian and backtracking (c1 = 1e-4, factor 1/2), from W_0 = 0, no tuning. Charges: one
pass per function value, K(K-1)/2 matrix passes per Hessian (the charge of `sketchysaga_ssn`). Recounted: mushrooms
11 + 10 = 21, w8a 13 + 12 = 25, protein 9 + 24 = 33. It lowers two targets (protein 47 to 33, w8a 98.5 to 25). By
passes alone (the second count of A5.3) it would be below the stored targets on six datasets (mushrooms 11, phishing
10, protein 9, w8a 13, seismic 9, connect4 5). The book was not opened by the auditor.

## What was not checked (incarnation 1)

mnist, rcv1 and realsim cells that were still running; the counts at 1e-9, on the default track and at lam =
1e-2/n (read from the scoreboard only); the authors' ablation ladders (A5.1 (a) asks for a ladder measured on every
dataset: read in the notes, not rerun); the unbiasedness of the weighted estimators; `mf_merge1` and every later
submission; the seconds.
