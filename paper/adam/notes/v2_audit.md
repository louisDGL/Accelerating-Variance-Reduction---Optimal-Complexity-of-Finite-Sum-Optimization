# Second round: the auditor's reading of the methods against the rules

Written by the auditor of the second round (protocol, Amendment 6). Incarnation 1: 23 Dec 2026, from 22:36. The
auditor designs nothing: it reads the methods that stand highest on the evaluator's scoreboard, and the added
published baselines that lower a target, against Amendments 4 to 6, and tries to break their figures. Every figure
below is a **development result** (A4.2): the datasets were used to design the methods. Counts are those of the
scoreboard of 22:52 (13 datasets; 7 method files and 13 added baselines measured by then) and, where two numbers
are given, of the scoreboard of 23:03 (16 ranked methods, 23 added baselines). Incarnation 2: from 23:13; its rows
are marked (2) and their counts are those of the scoreboard of 23:17 (29 ranked methods of 21 lineages). Last update
of this note: 23:45.

## Overview

| method | label | verdict | count at 22:52, at 23:03 | the figure that is in doubt |
|---|---|---|---|---|
| `ms_adam_one_v2` (2) | strict (one engine, shape rule d <= 4 b) | **pass** | 13 at 23:17 | On the ten dense datasets with d <= 512 it is `mf_merge3`: iterates equal to the last bit, cells equal seed by seed. It differs in the diagonal shape only (a burn-in: rcv1 6.005 against 6.506, one checkpoint). The tie of the two files at 13 is a tie of two writings of one method. In doubt: w8a (below) and any sentence about time (finding 10). |
| `mf_merge3` (2) | strict (two branches) | **pass** | 13 at 23:17 | `cc_curv_edge` on ten datasets and the diagonal branch of `mf_merge1` on three: same code, same cells. The w8a cell (15.42 against 20.68) is reproduced by my rerun of the registered procedure on another node (finding 11), but two of its ten seeds make excursions whose length depends on the node, and the next lr of the grid fails. 10 at 1e-9. Indicative loop seconds: faster than the fastest published method on 4 datasets of 13 (finding 10). |
| `zm_mf_adan` (2) | broad (`mf_merge1` + Adan's extrapolation of the first moment) | **pass**, claim refuted | 13 at 23:17 | The gains credited to the extrapolation (w8a 16.5 against 20.78, shuttle 11.18 against 14.76) are differences of selected lr: at the same lr, ten seeds, the base has 17.04 and 15.42 on w8a (16.50 and 15.41 with the extrapolation) and 10.72 on shuttle (11.18). sensorless is counted at 118.1 passes + matrix passes (65.7 to 343 matrix passes at the hit), above 100 in sum: 12 without it (finding 12). |
| `ms_adam_one` (2) | strict | **pass**, superseded | 12 at 23:17 | `adam_curv_psi` on the ten dense datasets (same cells) and a table diagonal with eps_rel = 4 on rcv1, realsim, mnist. w8a lost by 0.10, sensorless at 104.6, mnist 13 by one checkpoint (default rule: 14, a tie). |
| `smp_visit_mix` (2) | strict in form (`adam_visit` + a mixed batch law) | **doubt** | 11 at 23:17 | mushrooms 13.01 against 13.18 is a first-passage win: eight seeds of ten leave 1e-6 after touching it, seven end the 100 passes above it. phishing 12.5 against 12.54 is won by 0.04 pass with five seeds of ten above the target (eps_rel = 16). 9 without these two; codrna by one checkpoint. |
| `mf_merge2` | strict (two branches) | **pass** | -, 12 | `mf_merge1` with a clock that spaces the refreshes of the matrix. 11 cells equal those of `mf_merge1` seed by seed. shuttle 9.825 is a gain. sensorless 82.82 (9 of 10 seeds) is a first-passage figure on three seeds: four seeds of ten end the 100 passes above 1e-6, where `mf_merge1` converged on ten; one run of it gave 49.0 on another node against 64.5 in the cell. The flags of `mf_merge1` stand. |
| `mf_merge1` | strict (two branches) | **pass** | 12, 12 | Two unrelated algorithms (`adam_curv_psi` on dense data with d <= 512, `adam_visit` with eps_rel = 1 elsewhere) routed by a rule fitted on the 13 datasets. w8a is lost by 0.10 pass (20.78 against 20.68 of `bp_ssn_bns`), by an accident of the tuning (finding 9). sensorless is counted at 104.6 passes + matrix passes, above 100: 11 without it. On rcv1 and realsim the scalar limit, with no per-coordinate second moment, also beats the target. |
| `cc_curv_edge` | strict (as `adam_curv_psi`) | **pass** | -, 10 | `adam_curv_psi` with a cheaper curvature matrix for K > 2 (at most two class pairs per row). A real gain where it acts: sensorless 16.12 with ten seeds converging, shuttle 5.994. The w8a win (15.42 against 20.68) does not come from the change: on binary data the file is `adam_curv_psi`, and the tuning gave it another lr after one coarse-grid run differed by rounding (finding 9). 9 without w8a. No cell on rcv1, realsim, mnist. |
| `adam_curv_psi` | strict (exponent 0.50 to 0.99, set by a rule) | **pass** | 9, 9 | sensorless as above (8 without it). The exponent rule was fitted on 10 datasets through reporting-seed medians and fails on mnist by its author's own test. |
| `tad_floor` | strict | **doubt** | 8, 7 | The second tuned hyperparameter carries a switch between two step forms (a third tuned choice). The first form alone (`tad_gate`, author's cells) is better on 7; the eighth dataset, connect4, came from the second form and is lost since the target went to 7.085 (its figure is 7.5). q at the edge of the tried values on ijcnn1, connect4, rcv1. |
| `table_adam_fisher` | strict (exponent 1 everywhere) | **pass** | 7, 7 | No sparse data, fails on shuttle, w8a, sensorless; the mnist cell was not there at 22:54. |
| `adam_visit` | strict in form | **doubt** | 6, 6 | mushrooms is a first-passage run (all ten seeds end above 1e-6; no longer counted since the target went to 17.34). On phishing, ijcnn1 and rcv1 the scalar limit of the method, with no per-coordinate second moment, also beats the target. |
| `newton_exact` | published (added baseline) | **pass** | - | none: mushrooms 21, w8a 25, protein 33 recounted. |
| `bp_ssn_bns` | published (added baseline) | **pass** | - | Sets five targets (mushrooms 17.34, phishing 13.14, shuttle 74.61, protein 32.75, w8a 20.68); recounted on three. On w8a its selected sample size (c = 75121, found by the box extension) makes it exact Newton on the rows that carry curvature. Its two papers were not opened by the auditor. |
| `bp_ssn_bns_c20` | published (added baseline) | **pass** | - | `bp_ssn_bns` at its declared default sample size, no tuning; equal to the default track of that file. Sets three targets at 23:03 (mushrooms 13.18, phishing 12.54, connect4 7.085); recounted on the three. It exists because the registered tuning selects by passes alone (finding 8): a decision of the protocol is needed on how an added baseline with a cost knob is tuned. |

Not read yet (count at 23:17): `zp_soap_visit`, `smp_curv_pmax`, `hyb_grow2`, `zp_soapf_visit` (8 each), the
methods below 8, the submissions after 23:17 (`mf_merge4`, `pol_mf3_psig`, `zm_mf_xg`, `zm_m3_xg`, `smp_curv_vis`,
`msi_half`, `hyb_switch`, ...); the added baselines that set no target (the six targets lowered at 23:17 are set
by `bp_ssn_bns` and `bp_ssn_bns_c20`, both read).

What holds for all four designs (status: numerical, my own runs unless said):

1. **Accounting: no breach found.** A recount that wraps every primitive of the harness (core.py unchanged) gives,
   on every run made, the passes and the matrix passes of the recorder to the last digit; no method reads the data
   matrix or the labels directly, none writes a counter, every back-projection is on the rows of the last charged
   call, nothing is spent uncharged before the first update. Runs: Section "Recounts".
2. **The plain-Adam setting of each engine is plain Adam** (A5.1 (a)): the iterates of `adam.py` to the last bit
   (`_amat`, `_tas`) or to 2.8e-17 (`_curv`, `_tad`), with identical recorded gaps (one run: mushrooms, seed 10,
   lr 1e-3, 3 passes, 190 updates).
3. **The evaluator reproduces the authors.** Same selected configurations and same medians on 43 of the 45 cells
   compared (10 dense datasets x 4 methods, rcv1 and realsim for `adam_visit`, rcv1, realsim and mnist for
   `tad_floor`); the two differences are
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

8. **The tuning and the count do not use the same cost** (status: read in the code, and measured). `run.py`
   ranks the tuning configurations by passes to 1e-6 (function `score`); the count of the round is on passes +
   matrix passes (A4.3, A5.3, A6.2), and the stored tuning runs do not keep the matrix passes. For a method whose
   hyperparameter trades passes for matrix passes the tuned track drifts to the expensive side: the baseline
   `bp_ssn_bns` is tuned to 17.34 on mushrooms and 14.13 on connect4 where its default sample size gives 13.18 and
   7.085, which is why the second file `bp_ssn_bns_c20` was added. I measured what a selection by the sum would give
   for this baseline (`baseline_sum_scan.py`: the sample size with the smallest median sum on the tuning seeds 0
   and 1 among 7 or 8 values, then the reporting seeds 10 to 14; five-seed medians): w8a 18.35 (target 20.68),
   connect4 6.552 (target 7.085), mushrooms 14.66, phishing 13.11, seismic 11.44, codrna 7.259, ijcnn1 7.212,
   protein 34.18, shuttle 89.54 (targets 13.18, 12.54, 10, 4.501, 5.502, 32.75, 74.61). Two targets would move, w8a
   and connect4; no ranked method of 23:03 sits between the old and the new value (`tad_floor` is at 18 on w8a).
   The second-round methods with matrix passes that I read tune lr (`table_adam_fisher` also a second
   hyperparameter, whose effect on the matrix passes I did not look at), so the gap acts mainly on the baselines. Needs a
   decision of the protocol; until then a win on w8a by less than 2.4 is not safe.
9. **One algorithm, two figures on w8a** (status: numerical, my own runs). `cc_curv_edge` and `adam_curv_psi` are
   the same update on binary data, up to rounding: in one process the two give the same hit and iterates within
   1e-13 on w8a at lr 0.0459 (seeds 0, 1, 13), at lr 0.05 (seeds 0, 13) and at lr 0.0771 (seed 0). At lr 0.05,
   seed 1 they give 19.0 + 1.78 and 26.0 + 2.35 passes + matrix passes; at lr 0.0771, seed 13, 36.0 + 3.09 and
   62.0 + 5.09, and the first of these gives 37.0 + 3.17 on another node (`same_iterates.py`, one run each). In
   the evaluator's tuning the coarse-grid run lr 0.05, seed 1 reached 1e-6 at 19.0 passes for one file and was
   stopped by the stall rule of the tuning at 18.0 passes, at a gap of 1.0e-2, for the other (without that rule
   the same run reaches at 26.0 passes: an excursion, not a divergence); the refinement then went around 0.05 for one (selected 0.0771, ten-seed median 15.42) and
   around 0.0125 for the other (selected 0.0459, median 20.78). The target is 20.68. So `cc_curv_edge` counts
   w8a and `adam_curv_psi`, `mf_merge1`, `mf_merge2` do not, for the same algorithm (the evaluator's w8a
   cells of `mf_merge3` equal those of `cc_curv_edge` seed by seed, and those of `ms_adam_one` equal those of
   `adam_curv_psi`: the four files that carry the first form of the Gram weights were stopped on that run and the
   two that carry the edge form were not; I have not read `mf_merge3` and `ms_adam_one`). `zm_mf_adan` credits
   its extrapolation with 16.5 on w8a against a base of 20.78; its selected lr is 0.0648, and the base at 0.0771
   has 15.42, so that gain is not established either (not read). The same sensitivity shows on sensorless for `mf_merge2` (seed 10: 49.0 on my node, 64.5 in the
   evaluator's cell). A count that depends on w8a for this family is not established either way; a rerun of the
   tuning with the refinement started from two coarse points, or with the linear algebra pinned to one kernel,
   would settle it (not done).

Scripts (all in `adam/dev2/auditor/`, run from the root of a private copy through `adam/tools/cluster.py`):
`recount.py` (the recount and the determinism check), `adam_switch.py` (plain-Adam setting against `adam.py`, the two branches of `_mf_engine` included),
`read_cells.py` (selected configurations, per-seed figures, comparison of two trees), `eps_limit.py` (scalar
limit of `adam_visit`), `psi_table.py` (exponents of `adam_curv_psi`), `same_iterates.py` (two methods in one process, same configuration
and seed), `baseline_sum_scan.py` (a hyperparameter of a baseline selected by passes + matrix passes).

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
| `cc_curv_edge` | shuttle, selected lr 1.2338, seed 13, to the stop at 1e-9 (K = 7) | 44.001333 | 2.522207 | same | identical |
| `cc_curv_edge` | sensorless, selected lr 0.2181, to the stop (K = 11) | 21.001726 | 3.536106 | same | identical |
| `cc_curv_edge` | connect4, selected lr 0.02293, to the stop; w8a, selected lr 0.0771, seed 13, to the stop | 8.000459; 46.001266 | 1.084477; 3.863656 | same | - |
| `mf_merge2` | shuttle, selected lr 1.0375, to the stop | 8.001425 | 6.160299 | same | identical |
| `mf_merge2` | sensorless, selected lr 0.3084, seed 10 to the stop; seed 19, 100 passes | 32.000940; 99.999385 | 42.801672; 71.942778 | same | - |
| `bp_ssn_bns_c20` | mushrooms, phishing, connect4, to the stop at 1e-9 | 13, 20, 8 | 2.513417, 1.475622, 1.516852 | matrix passes same; passes written by the frozen helper, as `newton_exact` | - |

Limits of the recount: one seed (10 unless said), mostly small datasets; for the four designs of the first evening
only a few passes, and the selected configuration was recounted for `adam_curv_psi` on mushrooms only. The rows of
`cc_curv_edge`, `mf_merge2` and `bp_ssn_bns_c20` are full runs at the selected configuration.

## `mf_merge1` (merge_free): pass on the rules, flagged on the claim

* **What the file is.** `_mf_engine.py` holds `run_curv` and `MatrixMoment` of `_curv.py` and `run_tas` of `_tas.py`
  unchanged (diff of the function bodies: error strings and two names), and a dispatcher: sparse data or d > 512
  runs the diagonal method (`adam_visit` with eps_rel fixed at 1), everything else the matrix method
  (`adam_curv_psi`). The branches share no state, estimator, sampling law, statistic, exponent or step law; the
  centre of the tuning box and the default rule follow the branch. One tuned hyperparameter (lr).
* **The rule was fitted on the 13 datasets** (docstring of the file). 10 datasets go to the matrix method, 3 to the
  diagonal one (rcv1, realsim, mnist); among the dense datasets mnist alone is on the diagonal side, and any bound
  from 356 to 783 gives the same table. The count is that of the better-suited of two methods per regime, the
  regimes having been drawn after the results. A4.4 allows such a rule; the fresh datasets test it.
* **Accounting.** Recounted through this file: mushrooms (full shape) 7.993968 passes, 1.985352 matrix passes;
  protein (kron shape, 4 passes) 3.995553 and 1.646685; rcv1 (diagonal, sparse, 12 passes) 11.999111; mnist
  (diagonal, 3 passes) 2.998400: my tally the same each time. Both plain-Adam settings give `adam.py` (2.8e-17, and
  to the last bit).
* **Is the diagonal branch Adam?** Scalar limit (`eps_limit.py --method mf_merge1 --lr-mults 0.5,1,2`, seeds 10 to
  12, passes to 1e-6; the limit keeps the table estimator and the momentum and replaces the entrywise root by one
  scalar): rcv1 7.5, 7.5, 7.5 at half the selected lr (selected configuration 6.5 three times; target 9.003);
  realsim 6.0, 6.0, 6.0 (selected 5.5 three times; target 8). At the selected lr the limit takes 10 to 11 and 7.5 to
  8; at twice it does not reach. On the two sparse datasets the per-coordinate second moment buys 0.5 to 1 pass
  and is not what beats the target. mnist: the selected lr gives 12 on the three seeds, the limit at half the
  scaled lr 14, 15, 14 (not below the target 14) and at the scaled lr at least one seed diverges: on mnist the
  per-coordinate second moment is what wins (limit at twice the scaled lr not obtained).
* **Fragility.** w8a: 20.78 against 20.68, lost by a tenth of a pass (nine seeds hit at the checkpoint of 19
  passes; the default track gives 18.66). sensorless: 104.6 = 13.0 passes + 91.7 matrix passes. shuttle: one seed
  at 92.9 (target 74.61). mnist 12 against 14, rcv1 6.506 against 9.003, realsim 5.501 against 8: ten seeds of ten,
  every run goes on to 1e-9. No edge, no extension. No author's ten-seed cell exists to compare with.

## `bp_ssn_bns` (added published baseline, base_published): pass

Full gradient; Hessian on rows kept independently with probability min(s p_i, 1), p_i proportional to
(1 - |p_i|^2) |x_i|^2 (block norm squares), plus lam I; exact Cholesky solve; backtracking from the unit step; one
tuned number c, s = c (K-1) d. Charges as `newton_exact`: one pass per function value, K(K-1)/2 |I|/n matrix passes
per Hessian. Recount at the evaluator's selected c, seed 10 (`recount.py --method bp_ssn_bns --cfg '{"c": ..}'
--passes 100 --stop-gap 1e-6`): w8a 13 passes + 7.678 matrix passes = 20.678 (cell: ten seeds 20.674 to 20.678);
mushrooms 11 + 6.312 = 17.312 (median of the cell 17.34); phishing 11 + 1.078 = 12.078 (median 13.14, seeds 10.06 to
20.45); twice in one process: identical. Flags: on w8a the selected c = 75121 lies far outside the grid of the
paper (10 to 1000) and was found by the one extension of the box; there every row with a curvature that is not
negligible is kept (0.64 n rows per Hessian), so the method is exact Newton on those rows. Two lowered targets rest
on less than one checkpoint spacing (w8a 20.68 against 20.78; shuttle 74.61 against 75). The softmax form, the
exact solve and the pairing of the two papers (Xu et al., arXiv:1607.00559; Roosta-Khorasani and Mahoney,
arXiv:1601.04737) are the implementer's, stated in the engine; the pages were not opened by the auditor.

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
* **Count.** 10 of the 10 dense datasets against the targets of 22:45; 9 at 22:52, w8a being lost by 0.10 to
  `bp_ssn_bns`; 8 without sensorless. rcv1 and realsim cannot run; no mnist cell (the author's figure fails).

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
* **The count exists only through the switch.** At 22:52: 8 = mushrooms 4.013, shuttle 17.5, ijcnn1 4.502, w8a 18,
  connect4 7.5, rcv1 6.505, realsim 6.001, mnist 12. The author's own ten-seed cells of the two forms as separate
  files (same engine hash; `read_cells.py --root <the private copy of design_adam_diag> --methods
  tad_gate,tad_nzb`; not rerun by the evaluator): `tad_gate` alone is better on 7 (the same figures, and 12 on
  connect4, target 10); `tad_nzb` alone on ijcnn1 4.751, connect4 5.751, rcv1 7.755, realsim 5.501. The eighth
  dataset is bought by the third tuned choice.
* **Fragility.** q at the edge of the tried values on ijcnn1, connect4 and rcv1. No first-passage win. At 1e-9 the
  scoreboard gives 2.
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
* **Count.** 7 of 12 run against the targets of 22:45 (mushrooms, phishing, ijcnn1, seismic, connect4, rcv1,
  realsim); 6 at 22:52, mushrooms being above the lowered target 17.34; codrna is a tie at 4.501; no mnist cell at
  22:54.

## `newton_exact` (added published baseline): pass

Damped Newton with the exact Hessian and backtracking (c1 = 1e-4, factor 1/2), from W_0 = 0, no tuning. Charges: one
pass per function value, K(K-1)/2 matrix passes per Hessian (the charge of `sketchysaga_ssn`). Recounted: mushrooms
11 + 10 = 21, w8a 13 + 12 = 25, protein 9 + 24 = 33. It lowers two targets (protein 47 to 33, w8a 98.5 to 25). By
passes alone (the second count of A5.3) it would be below the stored targets on six datasets (mushrooms 11, phishing
10, protein 9, w8a 13, seismic 9, connect4 5). The book was not opened by the auditor.

## `mf_merge2` (merge_free): pass, one cell flagged

`mf_merge1` with the option `refresh_cost = 2` in the matrix shapes (two refreshes never closer than twice the cost
of one refresh in passes). Six points in the shared evaluation folder, `audits/mf_merge2.md`.

- Label and accounting as `mf_merge1`: plain Adam on `_mf_engine2` (2.8e-17 and bit-equal), recount exact on
  shuttle and sensorless (table above).
- The evaluator's cells equal those of `mf_merge1` seed by seed on 11 datasets; shuttle and sensorless differ.
- shuttle 9.825 (ten seeds between 9.79 and 14.17, all go on to 1e-9) against 14.76 with one seed at 92.9.
- sensorless 82.82 on 9 of 10 seeds: seeds 13, 18, 19 touch 1e-6 once (after 23, 85, 17 passes) and end the 100
  passes at gaps of 2.3e-5, 7.9e-5, 1.3e-4; seed 17 never reaches. With the six converging seeds only, the median
  of ten is 127.6. `mf_merge1` reached 1e-9 on ten seeds (104.6). My rerun of seed 10 gives 49.0 where the cell has
  64.5 (finding 9). The target being "none reaches", the count (12) does not move.
- The factor 2 was chosen on seeds 0 to 3 of sensorless and shuttle (the file says so).

## `cc_curv_edge` (cheapcurv): pass, the w8a cell flagged

`adam_curv_psi` with `pairs = 2`: for K > 2 the full curvature matrix is built from at most two class pairs per
row, sampled with thresholded probabilities (unbiased, positive weights; the identity checked by hand), each Gram
matrix charged on the rows that kept the pair. Six points in `audits/cc_curv_edge.md`.

- Plain Adam on `_cc_curv` (2.8e-17, gaps identical). Recount exact on shuttle, sensorless, connect4, w8a (table
  above); the four runs reproduce the evaluator's hits. Author's ten-seed cells (shuttle, seismic, connect4,
  sensorless): same hits on every seed.
- Where the change acts: sensorless 16.12 (2.4 to 3.3 matrix passes at the hit instead of about 92; ten seeds, all
  go on to 1e-9), shuttle 5.994 (seeds between 4.40 and 29.68), seismic 5.32 against 5.591, connect4 4.176 against
  4.576.
- Where it does not act (binary data, protein): the cells equal those of `adam_curv_psi` seed by seed, except w8a:
  finding 9. Count 10 at 23:03, 9 without w8a, 8 at 1e-9.
- `pairs = 2` was chosen on seeds 0 to 5 of sensorless and shuttle (the file says so).

## `bp_ssn_bns_c20` (added published baseline): pass

`bp_ssn_bns` with c = 20 fixed, the default rule declared in that file; no tuning. Its cells are the default track
of `bp_ssn_bns`. Recounted on its three targets, seed 10, one run each: mushrooms 11 passes + 2.170 matrix passes
= 13.170, phishing 12 + 1.109 = 13.109, connect4 6 + 1.090 = 7.090 (the evaluator's hits; ten-seed medians 13.18,
12.54, 7.085). Each target of this published method is now the smaller of two tracks, which favours the method to
beat; the reason and what a selection by the sum would give are in finding 8. Six points in
`audits/bp_ssn_bns_c20.md`. The paper was not opened by the auditor.

## What was not checked (incarnation 1)

The counts at 1e-9, on the default track and at lam = 1e-2/n (read from the scoreboard only); the seconds; the
authors' ablation ladders (A5.1 (a) asks for a ladder measured on every dataset: read in the notes, not rerun); the
unbiasedness of the weighted estimators; the pages of the papers behind `bp_ssn_bns` and of the book behind
`newton_exact`; recounts of the selected configurations beyond mushrooms (`adam_curv_psi`) and the three datasets of
`bp_ssn_bns`; a rerun by the evaluator of `tad_gate` and `tad_nzb`, and their counts against the targets of 23:03;
`ms_adam_one`, `zm_mf_adan`, `mf_merge3`, `hyb_grow2`, `hyb_grow` and every later submission; the added baselines
that set no target; the ten-seed figure of a baseline tuned by passes + matrix passes (five seeds and a coarse
grid here); the cause of the differences between nodes; the unbiasedness of the edge sampling by simulation.
