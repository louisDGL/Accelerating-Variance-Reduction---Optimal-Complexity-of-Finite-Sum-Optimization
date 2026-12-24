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
| `cc_curv_rows2` (2) | strict (as `cc_curv_edge`) | **pass** | 10 of 10 run at 23:17 | `cc_curv_edge` with a rule for the number of curvature rows, fitted on seeds 0 to 7 of these datasets. Real gain where the rule acts (protein 9.161 against 13.22, connect4 3.358 against 4.176). w8a 18.56 at another selected lr than `cc_curv_edge` (15.42) for a 7 % change of the rows (finding 12). |
| `pol_psig_b9`, `pol_psig_k` (2) | broad (normalized polar step in a curvature metric) | **doubt** | 10 of 10 and 9 of 9 run at 23:17 | The tuned cooldown freezes the runs near the target (finding 13). `pol_psig_b9`: phishing counted with 6 seeds of 10, the four others frozen between 1.4e-6 and 3.4e-6; codrna with 9 of 10 and every final gap within a factor 10 of 1e-6: 8 without the two, 4 at 1e-9. `pol_psig_k`: w8a counted with 6 seeds of 10: 8 without it, 7 at 1e-9. |
| `acc_curv_rst` (2) | strict, qualified by its own docstring ("a gated first moment, not Adam") | **pass** | 9 of 9 run at 23:17 | The first moment is zeroed at 10 to 28 % of the updates in the selected configurations. sensorless (139 passes + matrix passes, cell written after 23:17) is a first-passage cell: five seeds of ten end the 100 passes above 1e-6. Not to be counted. |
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

10. **The count in seconds is not the count in passes** (incarnation 2; status: read in stored cells, indicative).
   A4.3 asks for the count in seconds next to the count in passes, and Section 7 for a ratio in seconds below 1.
   `python3 adam/dev2/auditor/seconds_count.py --published <repository> --dev <private copy of the evaluator>
   --methods mf_merge3,ms_adam_one_v2,zm_mf_adan --added bp_ssn_bns,bp_ssn_bns_c20,newton_exact,bp_ssn_uniform`
   reads the loop seconds stored in the cells (median over the ten seeds at the first checkpoint at or below 1e-6;
   published side: the fastest method of role "published" that reaches on 6 seeds of 10). Seconds of `mf_merge3`
   against that method: mushrooms 0.203 against 0.044 (subsampled Newton-CG; ratio 4.6), phishing 0.142 against
   0.034 (4.2), codrna 0.189 against 0.035 (5.4), shuttle 0.376 against 0.591 (`bp_ssn_bns`; 0.64), ijcnn1 0.249
   against 0.050 (5.0), protein 2.69 against 3.03 (`cov_saga`, 7 seeds of 10; 0.89), w8a 3.53 against 3.72
   (`bp_ssn_bns`; 0.95), seismic 0.869 against 0.354 (`sketchysaga_nys`; 2.5), connect4 1.00 against 0.54
   (`bp_ssn_bns_c20`; 1.9), sensorless 4.94 (alone to reach), rcv1 7.98 against 0.163 (subsampled Newton-CG; 49),
   realsim 6.66 against 0.688 (9.7), mnist 7.29 against 3.9 (`table_adam`; 1.9). Strictly faster on **4 of 13**
   (`ms_adam_one_v2`: 2 of 13; `zm_mf_adan`: 3 of 13). Limits, which are large: the stored seconds come from runs
   inside a pool of workers, the two sides of a ratio ran on different nodes, and two cells of one algorithm
   differ by a factor 1.8 (shuttle: 0.376 for `mf_merge3`, 0.679 for `ms_adam_one_v2`, same iterates). Only the
   ratios far from 1 mean something: the leading methods are not faster on at least six datasets (ratios 4.2 to
   49), where the fastest published method is a full-batch one whose arithmetic runs in compiled linear algebra
   while a minibatch method pays the interpreter at every update. The protocol timing (`run.py time`: one node,
   one core, three repetitions) has not been run for any second-round method. Until it is, no sentence about
   time can be written, and "better on 13 of 13" must be read as "in passes + matrix passes".
11. **w8a for the edge-form files: the cell is reproducible, two of its runs are not** (incarnation 2; status:
   numerical, one rerun). I reran the w8a cell of `mf_merge3` by the registered procedure in my private copy, on
   another node (`python3 adam/bench/run.py tune --dataset w8a --method mf_merge3 --lam main --track scaled
   --b 128 --workers 8`): same selected lr (0.0771), same ten-seed median (15.42), 8 seeds of 10 below the target
   20.68 as in the evaluator's cell. Seeds 13 and 14 give 105.87 and 59.56 where the evaluator has 40.17 and
   27.27 (a third node gave 39.09 for seed 13), and seed 13 does not reach 1e-9 within 100 passes in my rerun (9
   of 10 at 1e-9). The tuning scores differ by half a pass at lr 0.05, 0.0648, 0.0771 and the selection does not
   move; the next lr of the grid (0.0917) fails on a tuning seed in both. All four tunings of files that carry
   the edge-form code select 0.0771 (the evaluator's cells of `cc_curv_edge`, `mf_merge3`, `ms_adam_one_v2`,
   whose tuning scores are equal although run on three nodes, and mine). So finding 9 is narrowed: the coin is in
   the first form of the arithmetic (`adam_curv_psi`, `mf_merge1`, `mf_merge2`, `ms_adam_one`: one coarse-grid
   run stopped by the stall rule, selected lr 0.0459, 20.78); the files of the edge form win w8a by the registered
   procedure, reproducibly, at an lr next to the edge of stability. The default rule (lr 0.058) gives 18.66. At
   1e-9 w8a is lost (29.42 against 22.07).
12. **A gain measured between two tuned cells can be the lr, not the change** (incarnation 2; status: numerical,
   ten seeds, one run each). `zm_mf_adan` is `mf_merge1` with Adan's extrapolation, and its request credits the
   extrapolation with w8a 16.5 against 20.78 and shuttle 11.18 against 14.76. With both methods at the same lr
   (`same_iterates.py`, seeds 10 to 19, medians of passes + matrix passes): w8a at lr 0.0459: 20.78 and 20.78; at
   0.0648: 16.50 with, 17.04 without; at 0.0771: 15.41 with, 15.42 without; shuttle at 0.8724: 11.18 with, 10.72
   without; at 1.2338: 11.18 with, 14.76 without. The tuning (two seeds, ranked by passes) picked 0.0459 and
   1.2338 for the base and 0.0648 and 0.8724 for the variant. The same reading applies to every "A is B plus one
   change" claim of the round whose two cells have different selected values: compare at equal configuration
   before crediting the change (`cc_curv_rows2` against `cc_curv_edge` on w8a is another case: 18.56 at lr 0.0545
   against 15.42 at 0.0771, for a change of 7 % in the number of curvature rows).

13. **A tuned cooldown is tuned to the target of the count** (incarnation 2; status: read in the evaluator's
   cells). The registered tuning ranks configurations by the passes to 1e-6. For a method whose step length is
   prescribed by a schedule lr q^passes with q tuned (`pol_psig_b9`, `pol_psig_k`; the geometric schedule of
   `smp_visit_mix` and `adam_visit` acts the same way), it selects the fastest cooldown that still passes under
   1e-6 on the two tuning seeds; the runs then stop moving just under the target on some reporting seeds and
   just above it on others. `pol_psig_b9` on codrna (q = 0.01: the step shrinks a hundred-fold per pass): nine
   seeds end the 100 passes between 1.1e-7 and 6.3e-7, one at 3.0e-6, none reaches 1e-9; on phishing (q = 0.2):
   four seeds end between 1.4e-6 and 3.4e-6 and the cell counts with six. `pol_psig_k` on w8a (q = 0.5): four
   seeds end between 1.2e-6 and 1.5e-5, the cell counts with six. This is not a first passage (no run leaves
   1e-6 after reaching it) and it is inside the rules; the published methods with a tuned schedule have the same
   freedom. It is why the count at 1e-9 must be printed next to the count at 1e-6 (4 and 7 for the two files,
   against 10 and 9), and why a cell at "6/10" is a coin.

Scripts (all in `adam/dev2/auditor/`, run from the root of a private copy through `adam/tools/cluster.py`):
`recount.py` (the recount and the determinism check), `adam_switch.py` (plain-Adam setting against `adam.py`, the two branches of `_mf_engine` included),
`read_cells.py` (selected configurations, per-seed figures, comparison of two trees), `eps_limit.py` (scalar
limit of `adam_visit`), `psi_table.py` (exponents of `adam_curv_psi`), `same_iterates.py` (two methods in one process, same configuration
and seed), `baseline_sum_scan.py` (a hyperparameter of a baseline selected by passes + matrix passes),
`seconds_count.py` (the count in seconds from the stored cells; reads files only), `last_diag.py` (the diagnostics an
engine leaves after a run: restarts, clipped steps).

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
| `mf_merge3` (2) | sensorless, selected lr 0.2181, to the stop; rcv1, selected lr 0.3668, to the stop | 21.001726; 10.000000 | 3.536106; 0 | same | identical (both) |
| `ms_adam_one_v2` (2) | rcv1, selected lr 0.3668, to the stop; mnist, selected lr 0.3668, to 1e-6; sensorless, selected lr 0.2181, to the stop | 10.005434; 13.000533; 21.001726 | 0; 0; 3.536106 | same | identical (rcv1) |
| `ms_adam_one` (2) | rcv1, selected lr 0.6169, to the stop; mnist, selected lr 0.8724, to 1e-6; mushrooms, default, 8 passes | 10.005434; 13.000533; 7.993968 | 0; 0; 1.985352 | same | identical (rcv1, mushrooms) |
| `zm_mf_adan` (2) | mushrooms, default, 8 passes; sensorless, selected lr 0.3668, to 1e-6 | 7.986952; 16.000513 | 1.989906; 108.123161 | same | identical (mushrooms) |
| `smp_visit_mix` (2) | mushrooms, selected (0.6727, 0.3969), 100 passes; shuttle, selected (10.76, 2.52), to the stop; phishing, selected (3.805, 16), 25 passes | 99.989906; 31.002023; 24.994482 | 0 | same | identical (mushrooms) |
| `cc_curv_rows2` (2) | protein, selected lr 0.0162, to the stop; connect4, selected lr 0.0273, to the stop | 13.004222; 7.501872 | 1.656704; 0.617686 | same | identical (connect4) |
| `acc_curv_rst` (2) | mushrooms, selected lr 3.490, to the stop; shuttle, selected lr 2.075, to 1e-6 | 7.593304; 5.507862 | 1.955810; 7.115195 | same | identical (mushrooms) |
| `pol_psig_b9` (2) | mushrooms, selected (0.0476, 0.634), to the stop; sensorless, selected (1.076, 0.6875), to 1e-6 | 14.015140; 21.001470 | 3.103767; 0.817908 | same | identical (mushrooms) |
| `pol_psig_k` (2) | shuttle, selected (1.522, 0.415), to 1e-6 | 7.001862 | 0.467471 | same | - |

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

## `mf_merge3` (merge_free) and `ms_adam_one_v2` (merge_strict): pass; one method in two writings (incarnation 2)

Six points in the shared evaluation folder, `audits/mf_merge3.md` and `audits/ms_adam_one_v2.md`.

- **What the files are** (status: read in the code, and numerical). `_mf_engine3.py` is `_cc_curv.py` (matrix
  branch: 0 differing lines in `edge_terms`, `curvature_term`, `MatrixMoment`; error strings in `options` and
  `run_curv`) and `_mf_engine.py` (diagonal branch and dispatcher: 0 differing lines). `_ms_one_v2.py` is
  `_cc_curv.py` plus the lines marked "MS:" (shape rule, table statistic of the diagonal shape, relative eps). In
  one process, same lr and seed, the two methods give final iterates equal to the last bit on sensorless (seeds
  10, 11) and w8a (seeds 10, 13) (`same_iterates.py --a ms_adam_one_v2 --b mf_merge3`). The evaluator's cells of
  the two files are equal on the ten dense datasets with d <= 512 (same selected lr, same tuning scores, same
  hits, bit-equal final gaps, on different nodes) and equal to those of `cc_curv_edge`; on rcv1, realsim and
  mnist `mf_merge3` has the cells of `mf_merge1`, and `ms_adam_one_v2` differs by its 32 burn-in steps (rcv1
  6.005 against 6.506: one checkpoint; realsim 5.501 and mnist 12 for both).
- **Label.** Plain Adam on both engines: 2.8e-17 (`run_curv`, `run_one` with ADAM), to the last bit (`run_tas`
  with PLAIN); one run, mushrooms, seed 10, lr 1e-3, 3 passes. beta1 = 0.9, V fed, exponent 0.50 to 0.99 in the
  matrix shapes and 1/2 in the diagonal shape. The shape rule of `ms_adam_one_v2` is "dense and d <= 4 b": equal
  to the bound 512 at b = 128, different at the protocol's b = 16 and b = 1024 (not run).
- **Accounting.** Recounts exact (table above), nothing new touches the data.
- **Fragility.** No first-passage win in either file (every reporting run of the 26 cells goes on to 1e-9), ten
  seeds of ten everywhere, no selected value at an edge. w8a: finding 11. mnist 12 against 14: two checkpoints.
  Counts at 23:17, both files: 13 at 1e-6, 10 at 1e-9 (lost: w8a, connect4, mnist), 12 with the default rule
  (lost: mushrooms 31.42 against 13.18). Seconds: finding 10.
- **What stands of the earlier flags.** The shape rule (512, or 4 b) and the exponent rule were fitted on these
  datasets; the parents were selected on the scoreboard, that is on the reporting seeds; in the matrix shapes the
  method is in substance a subsampled Newton-type method on a table estimator with momentum. `ms_adam_one_v2` is
  one engine with one estimator for both shapes, `mf_merge3` two engines behind a dispatcher.

## `ms_adam_one` (merge_strict): pass, superseded (incarnation 2)

`adam_curv_psi` on the ten dense datasets (the evaluator's cells are equal seed by seed) and a diagonal second
moment read off the table with eps_rel = 4 and a burn-in on rcv1 (6.005), realsim (5.501), mnist (13; default rule
14, not below the target). Plain Adam within 2.8e-17; recounts exact (table above). 12 at 23:17: w8a lost by 0.10,
sensorless at 104.6. Six points in `audits/ms_adam_one.md`.

## `zm_mf_adan` (zoo_momentum): pass on the rules, the claim refuted (incarnation 2)

`mf_merge1` plus nine lines: in the matrix shapes the step uses mhat + 0.92 vhat, v the exponential average of
the differences of the estimator (Adan). The label broad is right. Recounts exact, plain Adam checked. The gains
that the request credits to the extrapolation are differences of selected lr (finding 12 and the table in
`audits/zm_mf_adan.md`). sensorless: 118.1 passes + matrix passes (65.7 to 343 matrix passes at the hit; one seed
ends above 1e-6; nine reach 1e-9), worse than the base (104.6). Count 13 by the letter of A4.3, 12 without
sensorless.

## `smp_visit_mix` (sampling): doubt (incarnation 2)

`adam_visit` with round(b psi/2) importance rows per batch, weighted by the inverse density of the mixture when
not yet visited in the pass and by 0 otherwise. Accounting exact (distinct rows charged once; the scores use the
free row norms and the labels), plain Adam to the last bit, the evaluator reproduces the author on 9 cells. The
doubt is on two cells of the 11: mushrooms (13.01 against 13.18) is a first passage: the gap passes below 1e-6
after 11 to 13 passes, then eight seeds of ten leave it (41 to 76 of the 87 later checkpoints above 1e-6, worst
gaps from 1.6e-4 to 0.36) and seven end the 100 passes above it; phishing (12.5 against 12.54) is the mean of two
middle seeds at 10.0 and 15.0, five seeds are above the target, and the selected eps_rel is 16. Without them: 9.
codrna (4.002 against 4.501) is won by one checkpoint. sensorless 69 on ten seeds, which end the 100 passes below
1e-6 and never reach 1e-9. The note that the file cites for its design seeds (`v2_sampling.md`) did not exist at
23:30. Six points in `audits/smp_visit_mix.md`.

## `cc_curv_rows2` (cheapcurv): pass (incarnation 2)

`cc_curv_edge` with max(1024, 2 * 4^psi * D) curvature rows per feed instead of max(1024, 8 D). The engine differs
from `_cc_curv.py` by four switches, one of them used. Plain Adam within 2.8e-17, recounts exact, the author's
cells of protein, w8a, connect4 and sensorless reproduced by the evaluator. Six cells equal those of
`cc_curv_edge`; protein 9.161 (13.22), connect4 3.358 (4.176), sensorless 17.76 (16.12), w8a 18.56 (15.42; ten
regular seeds between 17.48 and 19.63 at lr 0.0545, where `cc_curv_edge` has lr 0.0771 and two seeds with
excursions). The rule is a third rule on the statistic psi fitted on these datasets (exponent, default lr, rows).
Six points in `audits/cc_curv_rows2.md`.

## `acc_curv_rst` (accel): pass, qualified (incarnation 2)

`adam_curv_psi` with the estimator evaluated at a look-ahead point and the first moment set to zero whenever the
inner product of the estimator and the last step is negative; no bias correction after the first restart. No new
data access; recounts exact; plain Adam within 2.8e-17 with the switches off. Restarts counted in selected
configurations (`last_diag.py`, runs to 1e-6, one run each): mushrooms 43 in 280 updates and 32 in 305, w8a 1143
in 5020 and 1139 in 5744, protein 264 in 929: one every 3.5 to 9.5 updates; the selected lr is 2.8 to 5.7 times
that of `adam_curv_psi`. The docstring says the method should be called "adam_curv_psi with a gated first
moment", not Adam; the label strict holds in the sense of A5.1 only with that sentence. sensorless: per seed
97.1, 96.9, 112.4, 165.8, 96.9, 173.2, 97.1, 222.3, 264.6, 165.6 passes + matrix passes; five seeds end the 100
passes between 5.0e-5 and 1.1e-3: first passage, above the budget in sum, not to be counted. Six points in
`audits/acc_curv_rst.md`.

## `pol_psig_b9`, `pol_psig_k` (polar): doubt (incarnation 2)

The engine is `_curv.py` plus a switch for the form of the step; both files take the polar factor of the whitened
first moment, map it back and give it the length lr q^passes in root-mean-square change of the logits. Label
broad, stated in one sentence by the docstring; `pol_psig_k` has beta1 = 1 - 1/(K-1), that is no first moment on
binary data. Accounting exact (one Gram matrix per refresh; the SVD reads no data). Two tuned hyperparameters; the
default rule lr = 0.16 * 4^(psi^8), q = 0.3 + 0.4 psi was fitted on ten of these datasets. The doubt is finding
13: cells decided by where a frozen run lands. Six points in `audits/pol_psig_b9.md` (one file for both).

## What was not checked (incarnation 1)

The counts at 1e-9, on the default track and at lam = 1e-2/n (read from the scoreboard only); the seconds; the
authors' ablation ladders (A5.1 (a) asks for a ladder measured on every dataset: read in the notes, not rerun); the
unbiasedness of the weighted estimators; the pages of the papers behind `bp_ssn_bns` and of the book behind
`newton_exact`; recounts of the selected configurations beyond mushrooms (`adam_curv_psi`) and the three datasets of
`bp_ssn_bns`; a rerun by the evaluator of `tad_gate` and `tad_nzb`, and their counts against the targets of 23:03;
`ms_adam_one`, `zm_mf_adan`, `mf_merge3`, `hyb_grow2`, `hyb_grow` and every later submission; the added baselines
that set no target; the ten-seed figure of a baseline tuned by passes + matrix passes (five seeds and a coarse
grid here); the cause of the differences between nodes; the unbiasedness of the edge sampling by simulation.

## Incarnation 3 (24 Dec 2026, from 19:11): the new leaders

### 0. Overview

**Asked.** Read `acc_ms_gate`, `mf_merge4`, `mf_merge5`, `pol_mf3_fl`, `zm_m3_xg`, `ac_half`, `msi_half_v2`,
`am_fisher4`, `ms_adam_one_v3` against the rules, try to break their figures, and say which strict method at 10 of 13
to trust on fresh datasets. Counts are those of the scoreboard of 24 Dec 19:08 (54 methods of 23 lineages, targets
lowered by the dual coordinate methods). Every figure is a development result (A4.2).

**Found.**

| method | label | verdict | count | what a referee would attack |
|---|---|---|---|---|
| `acc_ms_gate` | strict by the letter (3.2) | **pass**, qualified | 10 | The first moment is reset at 10 to 61 % of the updates in the selected configurations (median age 1 or 2 updates on 6 of 10 matrix datasets, 3 to 13 on the others); the docstring says "every 5 to 25 updates". At the lr of `ms_adam_one_v2` the gate is worse on 7 of 10 datasets, level on 1, better on 2; what it buys is a much wider range of lr. |
| `mf_merge4` | strict | **pass** | 10 | The shuttle gain over `ms_adam_one_v2` (4.936 against 5.994) is below the resolution of a median; the gain in regularity is real (no failure at 1.5 times the selected lr on six datasets). |
| `mf_merge5` | broad | **pass** | 10 | No first moment in the matrix shapes. The most regular of the nine on mushrooms and shuttle. |
| `pol_mf3_fl` | broad | **pass** | 10 | The floor removes the freezing of finding 13: every reporting run ends below 1e-6, the count at 1e-9 is 10. The step needs its cooldown, so q is a real hyperparameter. |
| `zm_m3_xg` | strict | **pass** | 10 | At equal lr (same selected value in both cells) the gain over `mf_merge3` is 0.27 on connect4 and 1.75 on sensorless, and shuttle is worse by 1.04: the size of the noise (3.3). |
| `ac_half` | strict, exponent 1/2 | **pass**, one cell void | 10, **9 in substance** | mnist is counted for 0.0008 pass (14.00053 against 14.00133): both reach at the checkpoint of 14 passes; a tie. |
| `msi_half_v2` | strict, exponent 1/2 | **doubt** | 9 of 12 run | connect4 (5.816 against 7.085) does not survive a change of lr of 1 %: medians 9.92, 5.82, 8.54, 28.3 at four values within 1 % (target lost at three). mushrooms 7 of 10, w8a 9 of 10, four datasets with the default rule. |
| `am_fisher4` | strict, exponent 1 on dense data | **pass** | 8 of 12 run | Two hyperparameters whose selected values cover four orders of magnitude (rho from 1.1e-4 to 1.28), three cells at an edge; sensorless: nine seeds of ten leave 1e-6 after the hit. |
| `ms_adam_one_v3` | strict | **pass**, superseded | 10 | mushrooms 55.32 (7 of 10): the tuning chose an lr inside the zone of failures, where two tuning seeds passed by luck (3.4). |

No accounting breach: 18 recounts at the selected configurations to the stop, all exact (3.1). Three findings bear on
the whole scoreboard:

14. **A ten-seed median is not defined to better than about one checkpoint, and near the edge of stability it is not
    defined at all** (3.3; numerical). A relative change of lr below 2e-4, which means nothing, moves a median by up
    to 1.06, and moves the cell of `ms_adam_one_v3` on mushrooms from 55.32 with 7 seeds of 10 to 8.857 with 10.
15. **On problems with 2,000 to 3,000 rows and two or three classes every strict leader I ran loses to subsampled
    Newton** (3.5; numerical, subsets of development datasets). This is the regime of several fresh datasets of
    A4.7. The counts of the stage A table do not show it because its smallest dataset has 8,124 rows.
16. **Wins and losses by a rounding of the checkpoint** (3.6; read in the scoreboard): `ac_half`, `msi_half_noimp` and
    `sf_visit_auto` are counted on mnist for 0.001 pass or less.

**Recommendation**: `mf_merge4` as the strict candidate, `acc_ms_gate` second; what would break first is in 3.7.

**Failed or missing**: see 3.8.

### 3.1 Recounts, determinism, plain Adam, reproduction (R1, R2, R4, R5)

- **Plain Adam** (`adam_switch.py`, mushrooms, seed 10, lr 1e-3, 3 passes). With the options of plain Adam the engines
  give the iterates of `adam.py`: within 2.8e-17 for `_acc_ms_gate`, `_mf_engine4`, `_mf_engine6`, `_pol_mf3`,
  `_zm_m3x`, `_ac_curv2`; to the last bit for the diagonal (`run_tas`) branches, `_am_fis4` and `_msi_two`. The
  recorded gaps are identical in every case. `ms_adam_one_v3` runs the engine `_ms_one_v2.py` unchanged, checked in
  incarnation 2.
- **Recount** (`recount.py --twice`, selected configuration, seed 10, to a gap of 1e-9; one run per line, done twice).
  Eighteen runs, two datasets per method: my tally of rows loaded and of matrix rows equals the counters of the
  harness exactly; no direct read of the data, no write to a counter, no back-projection on rows not loaded; the two
  executions are identical. Figures as passes + matrix passes at the stop:

| method | run 1 | run 2 |
|---|---|---|
| `acc_ms_gate` | shuttle 8.001885 + 0.589011 | connect4 6.500822 + 0.955001 |
| `mf_merge4` | sensorless 18.000684 + 3.149293 | mushrooms 9.004431 + 2.171837 |
| `mf_merge5` | shuttle 6.017839 + 0.531678 | mushrooms 7.004431 + 1.857336 |
| `pol_mf3_fl` | protein 14.003546 + 4.008499 | sensorless 11.001025 + 2.132698 |
| `zm_m3_xg` | sensorless 20.047634 + 3.466151 | mushrooms 8.015387 + 1.964796 |
| `ac_half` | shuttle 19.002437 + 1.191908 | rcv1 10.005434 + 0 |
| `msi_half_v2` | sensorless 22.000530 + 3.696098 | rcv1 10 + 0 |
| `am_fisher4` | shuttle 7.500920 + 0.084276 | rcv1 10 + 0 |
| `ms_adam_one_v3` | mushrooms 48.015140 + 8.985598 | sensorless 29.000769 + 4.624468 |

- **Reproduction.** Submitted and installed files have the same hashes. Where the author has cells of their own, they
  equal the evaluator's seed by seed for `mf_merge5` (10 datasets), `ac_half` (8), `msi_half_v2` (5), `zm_m3_xg` (5 of
  6; w8a 17.04 against 16.5, eight seeds equal), `am_fisher4` (6 of 7; shuttle 5.562 against 5.563, two seeds equal).
  `acc_ms_gate`, `mf_merge4`, `pol_mf3_fl` and `ms_adam_one_v3` have no author cell to compare: for them R5 rests on
  the seed 10 recount, which gives the evaluator's end state.
- **Hyperparameters.** One tuned (lr), except `pol_mf3_fl` (lr, q) and `am_fisher4` (rho, lr). Everything else is a
  constant fitted on the thirteen datasets that are then scored: the exponent rule 1 - psi/2, the size threshold 512 or
  4b, the curvature rows (max(1024, 8 D), or 8 per dimension), the feed at most every half pass, the importance share
  psi/2, the floor, the burn-in 32, the clip. The docstrings say so. This is allowed for development and is the reason
  to weigh the fresh datasets more than any count here.

### 3.2 `acc_ms_gate`: what the gate is, how often it fires, what it buys

**The rule.** The step is taken at a look-ahead point and the first moment is set to zero when the inner product of the
new gradient estimate with the last step is negative.

**Is the first moment still a moment? By the letter yes, in effect the gate is a step-length law** (proved, from the
code of `AccelLaw`). After the first reset the bias correction is dropped. Let k be the number of updates since the
last reset and s_k = 1 - 0.9^k. Then m_k = s_k * mbar_k, with mbar_k the bias-corrected moment restarted at the
reset. So the step lr * m_k is that of a strict Adam recurrence with beta1_t = 1 - 0.1/s_k (0 at k = 1, tending to
0.9) and step size eta_t = lr * s_k (0.1 lr at k = 1, tending to lr). The strict label holds. A paper must say
"restarted", and must say that a restart divides the step by ten.

**How often** (`gate_law.py`, seeds 10 and 11, selected lr, to 1e-6; two runs, not medians). "Shortening" is the mean
of s_k over the updates.

| dataset | resets per update | median age | shortening |
|---|---|---|---|
| mushrooms | 0.17, 0.10 | 6, 13 | 0.54, 0.66 |
| sensorless | 0.13, 0.14 | 7 to 9 | 0.59, 0.56 |
| w8a | 0.22, 0.19 | 4 to 6 | 0.42, 0.48 |
| protein | 0.31, 0.31 | 3 | 0.31, 0.32 |
| phishing | 0.40, 0.33 | 2, 2 | 0.23, 0.26 |
| shuttle | 0.40, 0.39 | 2, 2 | 0.25, 0.26 |
| codrna | 0.39, 0.42 | 2, 2 | 0.25, 0.24 |
| connect4 | 0.42, 0.39 | 2 | 0.27, 0.31 |
| ijcnn1 | 0.51, 0.49 | 1, 2 | 0.18, 0.18 |
| seismic | 0.61, 0.61 | 1 | 0.15 |

The docstring sentence "every 5 to 25 updates" is wrong at the selected configurations of at least six datasets. On
seismic and ijcnn1 the method has almost no memory of past gradients and runs at a sixth of its nominal lr. A second
slip, harmless: the docstring says the look-ahead point equals W right after a restart; in the code the next update
already uses the look-ahead of the step just taken.

**Equal lr** (`equal_lr.py`, seeds 10 to 19, ten-seed medians of passes + matrix passes to 1e-6; use of the reporting
seeds allowed for this check only). First pair: the lr selected for `ms_adam_one_v2`; last pair: the lr selected for
the gate (up to rounding, see 3.3). "x (k/10)": k seeds reach.

| dataset | lr of v2: gate / v2 | lr of the gate: gate / v2 |
|---|---|---|
| mushrooms | 8.85 / 9.55 | 7.32 / x (1/10) |
| phishing | 7.07 / 7.37 | 6.19 / x (0/10) |
| codrna | 2.72 / 2.72 | same lr |
| shuttle | 6.26 / 4.94 | 5.99 / x (1/10) |
| ijcnn1 | 3.28 / 2.76 | 2.76 / 3.54 |
| seismic | 7.39 / 5.32 | 5.06 / x (0/10) |
| connect4 | 5.01 / 4.18 | 5.25 / 4.98 |
| protein | 14.28 / 13.23 | 11.34 / x (0/10) |
| w8a | 20.78 / 15.96 | 17.58 / x (0/10) |
| sensorless | 16.73 / 14.37 | 15.53 / 33.05 |

At the lr of v2 the gate is better on 2 datasets, level on 1, worse on 7. **The gain does not survive at equal lr; it
is a gain in the range of admissible lr**: its selected lr is 1.7 to 9.5 times that of v2 on nine datasets of ten,
values at which v2 mostly fails. That gain is real: at the default rule
the cells are mushrooms 14.2 against 31.4, shuttle 12.8 against 29.7, protein 13.2 against 26.8, sensorless 17.8
against 38.4. The default rule of the gate is three times that of v2, a factor adjusted on these datasets. Not
separated: the look-ahead from the reset.

**The w8a edge.** The cell is 17.04 with 9 seeds of 10; seed 13 ends at 2.8e-2. With the lr rounded to 0.1297 the same
seed reaches at 45.6 and the cell is 10 of 10. The tuning table has a failure below the selected value (0.0917, one
seed) and both seeds fail at the next value above (0.154). At lr 0.174: 8 of 10, median 32.1. On seeds 2 to 9 within
1 % of the selected lr all 32 runs reach, 4 of them above twice the median. The win stands (17 to 20 against 20.68)
with a small margin: the largest of the four medians is 19.7.

### 3.3 Finding 14: the resolution of a cell

**Rounding the lr.** My first equal-lr runs used values rounded to three or four digits (relative change below 2e-4).
Ten-seed medians, cell of the evaluator, then the same seeds at the rounded lr:

| method, dataset | cell | lr rounded |
|---|---|---|
| `ms_adam_one_v2` shuttle | 5.994 | 4.936 |
| `ms_adam_one_v2` ijcnn1 | 3.283 | 2.763 |
| `acc_ms_gate` codrna | 2.205 | 2.720 |
| `acc_ms_gate` phishing | 6.484 | 6.192 |
| `acc_ms_gate` seismic | 5.305 | 5.061 |
| `ms_adam_one_v3` mushrooms | 55.32 (7 of 10) | 8.857 (10 of 10) |

A ranking difference of one checkpoint (0.25 to 1 pass) between two methods is therefore noise unless it repeats on
many datasets. In particular the shuttle gain of `mf_merge4` over `ms_adam_one_v2` (4.936 against 5.994) is of this size.

**Jitter** (`jitter.py`, seeds 2 to 9, lr multiplied by 0.99, 0.999, 1.001, 1.01: 32 runs pooled; then lr times 1.5:
8 runs). Selected lr rounded to four digits. Entry: pooled median / 90 % quantile / runs above twice the median,
failures included; then the median at 1.5
with the seeds reaching when fewer than 8, x for no median.

| method | mushrooms | shuttle | w8a | sensorless | connect4 |
|---|---|---|---|---|---|
| `mf_merge4` | 9.55/12.4/0; 8.85 | 4.94/7.0/1; 6.26 | 16.5/34.8/4; 24.6 | 13.2/16.7/0; 16.1 | 4.18/4.18/0; 4.17 |
| `acc_ms_gate` | 7.92/27.8/8; 20.1 | 5.99/11.8/3; 7.03 | 17.6/42.3/4; x (4/8) | 15.5/21.2/0; 16.1 | 5.25/5.25/0; 5.24 |
| `ms_adam_one_v2` | 9.55/14.7/2; 8.85 | 5.46/27.6/9; x (2/8) | 16.5/51.0/7; 66.0 (5/8) | 15.5/25.7/2; 18.8 | 4.18/4.18/0; 4.17 |
| `zm_m3_xg` | 8.88/12.4/3; 24.9 | 5.46/18.1/6; x (3/8) | 16.5/28.4/3; 27.8 (7/8) | 14.4/17.7/1; 18.9 | 4.18/4.18/0; 4.17 |
| `ac_half` | 9.96/11.2/0; 9.52 | 5.46/21.3/5; 44.4 (6/8) | 17.6/37.0/6; 37.5 (5/8) | 14.4/25.7/2; 25.1 | 4.17/4.17/0; 4.16 |
| `msi_half_v2` | 12.0/14.4/1; x (2/8) | 6.74/12.4/3; 12.4 | 15.4/28.4/1; x (0/8) | 15.5/15.5/0; 16.1 | **7.19/40.9/11**; x (4/8) |
| `ms_adam_one_v3` | **11.8/inf/15**; x (4/8) | 18.6/68.7/8; x (0/8) | 16.5/41.3/4; 36.4 (7/8) | 17.7/25.7/0; x (4/8) | 4.16/4.16/0; 4.16 |
| `mf_merge5` (broad) | 7.04/8.26/0; 7.65 | 4.43/4.95/0; 4.95 | 13.8/22.9/2; 39.7 | 12.1/14.4/0; 16.0 | 4.19/4.19/0; 4.18 |
| `pol_mf3_fl` (broad) | 7.03/9.58/0; 7.64 | 4.41/4.94/0; 4.42 | 11.1/17.6/2; 11.7 | 8.63/10.9/3; 9.19 | 4.18/4.18/0; 4.73 |

On phishing every run of every method reaches. Reading:

- `mf_merge4` is the only strict method with 8 seeds of 8 at 1.5 times its selected lr on all six datasets. The
  relative clip costs nothing visible and removes most failures; at 2.4 times the selected lr on mushrooms one seed of
  ten still fails.
- The tuning selects the lr by passes alone and so sits close to the edge: the first tuning value that fails is 1.19
  times the selected one on at least one dataset for `acc_ms_gate`, `ms_adam_one_v2`, `ms_adam_one_v3`, `ac_half`,
  `msi_half_v2` and `mf_merge5`; the smallest ratio is 1.41 for `zm_m3_xg` and 1.68 for `mf_merge4`.
- `msi_half_v2` on connect4: medians 9.92, 5.82, 8.54, 28.3 at 0.99, 0.999, 1.001, 1.01. The target is 7.085; the cell
  is 5.816. This win is chance, hence the **doubt**.
- **A correction to finding 11 of the previous incarnation**: the w8a win of `ms_adam_one_v2` and `mf_merge3` (15.42)
  is not safe either. The four medians are 15.4, 18.1, 35.3, 18.6: one of four loses the target.

### 3.4 `ms_adam_one_v3`: why 55 passes and 7 seeds of 10 on mushrooms

The selected lr, 1.4672, lies inside the zone where runs diverge at random. The tuning table (seeds 0 and 1) reads:
0.8724 [7.0, fail], 1.2338 [6.5, fail], **1.4672 [6.5, 7.0]**, 2.07 [fail, fail]. Two lucky seeds selected a value whose
lower neighbours each fail on one seed. Around it (seeds 2 to 9, within 1 %) 10 runs of 32 fail; at 1.4672 instead
of 1.467206 the ten reporting seeds all reach, with median 8.857. The floor (1 + psi)/2, the one change from v2,
is not the cause: at equal lr v3, v2 and `mf_merge4` are alike on mushrooms (0.6169: 9.55 for the three). The cause is
that a grid with two seeds, ranked by passes, has no penalty for being next to a failure. Shuttle is the same story
(11.24; at 1.7448 the runs range from 4.9 to 79.2). The method is lawful and brings nothing that `mf_merge4` lacks.

**`pol_mf3_fl`: does the tuned cooldown buy the count (finding 13)?** No longer. The step length is lr * q^passes with
a floor. At the lr selected with the tuned q (ten seeds, `equal_lr.py`): q = 1 reaches on no seed on codrna, seismic,
w8a and mushrooms, because a step of fixed length cannot settle; q = 0.5 gives codrna 6.34 against 2.205 and seismic
7.89 against 4.288 at that unchanged lr. When lr is chosen again for q = 0.5 (tuning table, two seeds, passes alone)
codrna needs 3.0, phishing 8.1, shuttle 5.3, ijcnn1 4.0, protein 8.6, w8a 10.5, seismic 5.0, connect4 4.25: under the
targets with room. So a cooldown is necessary, its tuned value buys one to three passes, not the count. The floor
answers the freezing: at 1e-9 the count is still 10, with shuttle 8 of 10, sensorless 9 of 10 and 10 of 10 elsewhere.
What remains to say in a paper: two tuned hyperparameters, no first moment when K = 2, and a floor gain (0.01) and
default fitted on ten of these datasets.

### 3.5 Finding 15: small n (numerical, subsets of development datasets)

The smallest dataset of stage A has 8,124 rows. Several fresh datasets have 2,000 to 7,000. I opened no fresh dataset:
`small_n.py` draws a fixed random subset of a stage A dataset, sets lam = 1/n, tunes lr on ten values a factor 2 apart
(seeds 0 and 1) and reports the median over seeds 2 to 9 of passes + matrix passes to 1e-6, tuned, then at the default
rule in parentheses.

| | codrna | w8a | protein | sensorless |
|---|---|---|---|---|
| n, d, K | 3089, 8, 2 | 2000, 271, 2 | 2000, 356, 3 | 2310, 48, 11 |
| `newton_exact` | 11 | 23 | **29** | 505 |
| `bp_ssn_bns_c20` | **7.31** | **16.7** | 29.7 | 470 |
| `bp_dcd_lr` | 22 | not reached | not reached | not reached |
| `acc_ms_gate` | 8.12 (10.95) | 45.4 (131, 7/8) | 81.3 (82.9) | **31.9** (45.4) |
| `ms_adam_one_v2` | 14.3 (20.2) | 38.2 (0/8) | 65.3 (0/8) | 40.5 (112) |
| `mf_merge4` | 14.3 (20.2) | 38.2 (0/8) | 65.3 (0/8) | 40.5 (112) |
| `ac_half` | 31.7 (0/8) | 47.8 (0/8) | not reached | 104 (0/8) |
| `msi_half_v2` | 15.2 (65.7) | 56.2 (0/8) | not reached | 85.0 (0/8) |

With two or three classes every strict leader loses to a subsampled or exact Newton method; with eleven classes they
win because K(K-1)/2 = 55 matrix passes per Hessian ruin Newton in this cost (in passes alone Newton needs 10). Matrix
rows are 30 to 48 % of the cost of the gate, v2 and `mf_merge4` there. The default rule of every one except the gate
fails on the small w8a and protein subsets.

A fifth subset, mnist with 6,000 rows (d = 655 after removing empty features, K = 10), goes to the diagonal shape of
the leaders: `acc_ms_gate`, `ms_adam_one_v2`, `mf_merge4` and `ac_half` reach 1e-6 on no seed at any lr tried,
`msi_half_v2` on one seed of eight. The problem is hard for everyone: `newton_exact` ends the 100 passes at a gap of
6.2e-3 (20 iterations with backtracking, seed 2), `bp_dcd_lr` does not reach, `bp_ssn_bns_c20` stops at its start point
without a step (cause not looked for). `mf_merge4` at lr 0.1 oscillates between 9e-3 and 2.0e-2 from pass 66 on (seed
2, one run). The reference value is certified (gradient norm 1e-16). So on the full mnist 12 passes are enough, on
a tenth of it 100 are not.

**Which constant breaks first** (`const_sens.py`: one untuned constant changed at a time, both sides retuned over lr
times 1/2, 1, 2, seeds 2 to 5, best four-seed median; no selection of a variant is meant, and the best of 23 variants
is optimistic).

| | `mf_merge4`: codrna, w8a, protein, sensorless | `acc_ms_gate`: the same |
|---|---|---|
| as submitted | 13.0, 39.0, 67.1, 40.6 | 7.48, 44.5, 81.3, 31.9 |
| curvature rows 256 or 2 per dimension | 8.68, 39.1, 83.3, 29.2 | 5.15, 39.1, 72.6, 25.3 |
| feed at most once per pass (half as often) | 10.6, 35.1, 57.0, 33.4 | 7.04, 37.6, 59.6, 28.8 |
| feed twice as often | 19.3, 57.4, 96.2, 65.9 | 9.75, 54.0, 103, 40.7 |
| no importance rows | 13.0, 91.3, 48.8, 44.3 | 7.67, 50.1, 60.9, 33.6 |
| exponent 1/2 everywhere | 134, 49.3, none, 92.7 | 34.4, 46.9, none, 41.4 |
| exponent 1 everywhere | 13.7, none, 96.6, 42.8 | 7.69, none, 77.6, 32.1 |
| beta1 = 0 | 11.9, 47.7, 154, 39.3 | 9.52, 47.9, 155, none |
| clip 0.5 or 2 | 13.0, 40 to 41, 66 to 70, 40 to 41 | 7.3 to 7.5, 42 to 44, 77 to 84, 32 to 33 |

- **The feed schedule is mis-set at small n**: feeding half as often improves all eight cases (by 6 to 27 %), feeding
  twice as often worsens all eight. It never closes the gap to Newton on w8a and protein.
- **The exponent rule is needed and is the largest risk**: a fixed exponent 1/2 never reaches on protein and costs a
  factor 2.3 to 10 on codrna and sensorless with `mf_merge4`; a fixed exponent 1 never reaches on w8a. A new dataset
  where psi misjudges the case can therefore fail outright, not just slow down.
- The clip, the burn-in and a floor of 0 move these medians by 16 % at most; the floor at 1 costs 48 % on protein with
  `mf_merge4`.

### 3.6 Finding 16: ties counted as wins or losses

The board compares medians without a tolerance. On mnist `ac_half` has 14.00053 and the target 14.00133: both reach at
the checkpoint of 14 passes and the difference is the charge of a few rows. It is a tie, so `ac_half` has 9 in
substance. `msi_half_noimp` and `sf_visit_auto` (14.0) gain the same void cell; `msi_half` (14.0018) loses it. In the
other direction codrna 4.5010 against 4.5007 is counted as a loss for several visit-weight methods. On phishing
`smp_visit_mix`, `sl_adam_ritz`, `av_lam`, `zm_tv_fc`, `sl_adam_nys` win by 0.04 or less. Proposal: call a tie any
difference below half a checkpoint interval, and count it for nobody.

### 3.7 One page: which strict method would I trust on fresh datasets?

**`mf_merge4`.** Not because of its figures: at 10 of 13 it is level with `ms_adam_one_v2`, `mf_merge3`, `zm_m3_xg` and
`acc_ms_gate` within the resolution of 3.3. Because it is the least likely to fail: every one of its 48 runs at 1.5
times the selected lr reaches, the first failing tuning value is at least 1.68 times the selected one, no tuning table
has a failure below the selected value, and all four w8a medians within 1 % of the lr hold the target (4 of the 32 runs are above
twice the median, and at 1.5 times the lr w8a is lost at 24.6). A fresh dataset is judged after a
tuning with two seeds, so distance from the edge matters more than half a pass.

**`acc_ms_gate` second**, and first if the default rule counts or if small datasets dominate: it accepts a much
larger lr, and it alone among the five strict methods of 3.5 keeps a working default on the small subsets. Against it:
excursions on mushrooms (8 runs of 32 above twice the median) and w8a, no gain at equal lr, and a longer sentence
needed to defend the label.

**Not the others.** `ms_adam_one_v3`: superseded. `zm_m3_xg`: gains of the size of the noise and shuttle fails at 1.5.
`ac_half`: 9 in substance, 6 at 1e-9 and by default, fails on the small protein subset. `msi_half_v2`: doubt.
If broad labels are allowed, `pol_mf3_fl` has a pooled median and a 90 % quantile as low as any strict method
(to 0.02) on the six datasets of 3.3, at the price of a second hyperparameter.

**What I expect to break, in order.**

1. *The cost of curvature on small n* (2,000 to 7,000 rows, K = 2 or 3): max(1024, 8 D) rows every half pass. This is
   a loss of the target to subsampled Newton, not a failure to converge (numerical, 3.5).
2. *The default rule for lr* on the same datasets: 1.6 to 14 times too small for `mf_merge4` (numerical, 3.5; worst on w8a, 0.057 against a tuned 0.8). A tuning grid centred on it must extend upwards.
3. *The exponent rule* 1 - psi/2, fitted on ten datasets: if psi is misleading, no lr reaches (numerical for the two
   extremes, 3.5; that a fresh dataset does this is open).
4. *The size threshold* (512, or 4b): a dataset with 500 features takes 500 by 500 factors and asks for 4,000
   curvature rows per feed, more rows than a set of 2,000 has; one with 5,000 dense features falls to the diagonal
   shape, which was fitted on rcv1, realsim
   and mnist, two of which are sparse (heuristic, not run).

**Proposed actions**: freeze `mf_merge4` as the strict candidate; do not freeze on a difference of one checkpoint; let
the tuning rule prefer, among values within one checkpoint of the best, the one with no failing neighbour, for every
method including the published ones; report large-n and small-n fresh datasets separately.

### 3.8 Not checked

- lam = 1e-2/n: none of the nine has a cell on that board. mnist: no cell for `msi_half_v2` and `am_fisher4`.
- The protocol timing. The seconds stored with the cells are indicative only; by them `acc_ms_gate` is faster than the
  fastest published method on 2 datasets of 13, `mf_merge4` on 3, `pol_mf3_fl` on 2, `ac_half` on 1, `msi_half_v2` on
  3 of 12, and on several easy datasets they are many times slower.
- Jitter for `am_fisher4`; equal-lr comparisons of `mf_merge5`, `ac_half`, `am_fisher4` with their parents; the
  look-ahead without the gate; unbiasedness of the estimators by simulation (I read the code only); the authors'
  ablation ladders; b other than 128.
- Small n for the broad methods, `am_fisher4` and `zm_m3_xg`. No fresh or stage C dataset was opened. Subsets of
  large datasets need not behave as naturally small ones.
- The jitter of the published methods: the ties and edges of 3.3 and 3.6 were looked for on our side only.

Scripts: `adam/dev2/auditor/adam_switch.py`, `recount.py`, `equal_lr.py`, `gate_law.py`, `jitter.py`, `small_n.py`,
`const_sens.py`.
