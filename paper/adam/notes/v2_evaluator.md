# Log of the evaluator (second round, protocol Amendment 6, A6.3)

The evaluator designs nothing. It takes the method files of the queue, runs the registered procedure for each in
its own private copy of the harness (tuning on seeds 0 and 1, ten reporting seeds 10 to 19, scaled track, b = 128),
and publishes the scoreboard (`paper/adam/notes/v2_scoreboard.md`, `v2_scoreboard_ill.md`) and one feedback file
per submission (in the shared evaluation folder, next to the submitted files). Every figure is a development
result (protocol A4.2). Counts are over the 13 counted datasets at lam = 1/n (news20 is not counted).

Commands behind every figure of this log (from the root of the evaluator's private copy):
`python3 adam/bench/drive.py submit --stage A --methods <m> --chunk 1 ...` (the runs),
`python3 adam/tools/dev_score.py --methods <m>` (the figures of one method),
`python3 adam/tools/scoreboard.py --baselines <list>` (the table).

## Baselines in force

Since 22:52 the tool `adam/tools/scoreboard.py` adds every measured submission of label `published` to the
baselines by itself; the list in force is printed at the top of `paper/adam/notes/v2_scoreboard.md`
("Added published baselines measured in this tree"). `newton_exact` is given explicitly at every call
(`--baselines newton_exact`).

- `newton_exact` (file of the repository, `adam/dev2/diag_winners/newton_exact.py`; measured 23 Dec, 22:37 to
  22:40; mnist: see A4). Ten-seed medians of passes + matrix passes to 1e-6: mushrooms 21, phishing 19, codrna 13,
  shuttle 705, ijcnn1 13, protein 33, w8a 25, seismic 33, connect4 17, sensorless not reached (0/10). It lowered
  two targets (protein 47 -> 33, w8a 98.5 -> 25) until 22:52. Status: numerical (the method draws nothing, the ten
  seeds give the same figure).
- `bp_ssn_bns` (sub-sampled Newton, lineage base_published, measured 22:52): holds the targets of shuttle 74.61,
  protein 32.75 and w8a 20.68.
- `bp_ssn_bns_c20` (the same method at its published default c = 20, no tuned hyperparameter, measured 22:59):
  holds the targets of mushrooms 13.18, phishing 12.54 and connect4 7.085.
- The other published baselines measured so far (`bp_ssn_uniform`, the seven `zm_*`) hold no target at 1e-6; the
  seven `zm_*` files declare the target 1e-3 only, like `adam.py`.

**History of the targets during the night** (a count is always against the targets of its time): 22:38 protein
33 and w8a 25 (`newton_exact`); 22:52 shuttle 74.61, protein 32.75, w8a 20.68 (`bp_ssn_bns`); 22:59 mushrooms
13.18, phishing 12.54, connect4 7.085 (`bp_ssn_bns_c20`). The other targets are the stored ones.

## Submissions

<!-- table of submissions: begin -->
One line per submission (table written by the evaluator's script at 23 Dec 2026, 23:21). "count" = datasets strictly below the target, of 13, by the evaluator's runs, against the targets of the scoreboard at that time; "partial" = feedback published while cells were still running; times are those of the night of 23 to 24 Dec 2026.

Submissions received: 57 from 19 lineages (strict 28, broad 5, other 3, published 21).

| id | method | lineage | label | claimed | measured | count | anomalies |
|---|---|---|---|---|---|---|---|
| 1223-222842 | `adam_curv_psi` | design_adam_curv | strict | 22:36 | 23:11 complete | 9 (11 run) | sensorless 104.6 and mnist 107.9 above 100 |
| 1223-222843 | `tad_floor` | design_adam_diag | strict | 22:36 | 22:47 complete | 7 (13 run) | A1 (codrna differs from the author's cell) |
| 1223-222843 | `table_adam_fisher` | design_adam_matrix | strict | 22:36 | 22:46 partial | 7 (10 run) | A2 (sensorless tuning differs from the author's) |
| 1223-222844 | `adam_visit` | design_adam_sparse | strict | 22:36 | 23:12 complete | 7 (13 run) |  |
| 1223-224321 | `mf_merge1` | merge_free | strict | 22:44 | 22:55 complete | 12 (13 run) |  |
| 1223-224701 | `bp_ssn_bns` | base_published | published | 22:47 | 23:04 complete | baseline, not ranked | A3 (tuned figure above its default figure on some datasets) |
| 1223-224701 | `bp_ssn_uniform` | base_published | published | 22:47 | 22:55 complete | baseline, not ranked |  |
| 1223-224708 | `zm_adabelief` | zoo_momentum | published | 22:47 | 22:55 complete | baseline, not ranked |  |
| 1223-224708 | `zm_adan` | zoo_momentum | published | 22:47 | 23:03 complete | baseline, not ranked |  |
| 1223-224708 | `zm_amsgrad` | zoo_momentum | published | 22:47 | 23:04 complete | baseline, not ranked |  |
| 1223-224708 | `zm_nadam` | zoo_momentum | published | 22:47 | 23:06 complete | baseline, not ranked |  |
| 1223-224709 | `zm_ademamix` | zoo_momentum | published | 22:47 | 23:11 complete | baseline, not ranked |  |
| 1223-224709 | `zm_adopt` | zoo_momentum | published | 22:47 | 23:11 complete | baseline, not ranked |  |
| 1223-224709 | `zm_lion` | zoo_momentum | published | 22:47 | 23:06 complete | baseline, not ranked |  |
| 1223-224725 | `zv_mars` | zoo_vr | published | 22:50 | running (12 cells of 13 written) | baseline, not ranked |  |
| 1223-224725 | `zv_vradam` | zoo_vr | published | 22:50 | running (12 cells of 13 written) | baseline, not ranked |  |
| 1223-224725 | `zv_vradam_sr` | zoo_vr | published | 22:50 | running (10 cells of 13 written) | baseline, not ranked |  |
| 1223-224730 | `cc_curv_edge` | cheapcurv | strict | 22:50 | running (10 cells of 13 written) | 10 (10 run) |  |
| 1223-224828 | `hyb_grow` | hybrid | other | 22:50 | running (10 cells of 13 written) | 5 (10 run) |  |
| 1223-225012 | `zp_adahessian` | zoo_precond | published | 22:50 | running (11 cells of 13 written) | baseline, not ranked |  |
| 1223-225012 | `zp_sophia` | zoo_precond | published | 22:50 | running (11 cells of 13 written) | baseline, not ranked |  |
| 1223-225013 | `zp_shampoo` | zoo_precond | published | 22:50 | running (12 cells of 13 written) | baseline, not ranked |  |
| 1223-225013 | `zp_soap` | zoo_precond | published | 22:50 | running (11 cells of 13 written) | baseline, not ranked |  |
| 1223-225133 | `bp_ssn_bns_c20` | base_published | published | 22:52 | 23:04 complete | baseline, not ranked |  |
| 1223-225226 | `sl_adam_nys` | sparse_lowrank | strict | 22:53 | running (12 cells of 13 written) | 6 (11 run) |  |
| 1223-225238 | `mf_merge2` | merge_free | strict | 22:53 | 23:04 complete | 12 (13 run) |  |
| 1223-225246 | `fc_slbfgs` | freecurv | published | 22:53 | running (12 cells of 13 written) | baseline, not ranked |  |
| 1223-225300 | `sf_prodigy` | stepfree | published | 22:55 | running (11 cells of 13 written) | baseline, not ranked |  |
| 1223-225301 | `sf_dog` | stepfree | published | 22:55 | running (12 cells of 13 written) | baseline, not ranked |  |
| 1223-225301 | `sf_sfadam` | stepfree | published | 22:55 | running (11 cells of 13 written) | baseline, not ranked |  |
| 1223-225518 | `zm_tv_fc` | zoo_momentum | strict | 22:55 | running (11 cells of 13 written) | 6 (11 run) |  |
| 1223-225549 | `ms_adam_one` | merge_strict | strict | 22:58 | 23:06 complete | 12 (13 run) |  |
| 1223-225843 | `zm_mf_adan` | zoo_momentum | broad | 23:00 | 23:11 complete | 13 (13 run) |  |
| 1223-225844 | `zp_soap_visit` | zoo_precond | strict | 23:00 | running (12 cells of 13 written) | 8 (12 run) |  |
| 1223-225911 | `mf_merge3` | merge_free | strict | 23:00 | 23:11 complete | 13 (13 run) |  |
| 1223-225942 | `hyb_grow2` | hybrid | other | 23:00 | running (10 cells of 13 written) | 8 (10 run) |  |
| 1223-230219 | `am_fisher2` | design_adam_matrix | strict | 23:04 | running (6 cells of 13 written) | 5 (6 run) |  |
| 1223-230555 | `smp_curv_pmax` | sampling | strict | 23:06 | running (9 cells of 13 written) | 8 (9 run) |  |
| 1223-230555 | `smp_visit_mix` | sampling | strict | 23:06 | running (12 cells of 13 written) | 11 (12 run) |  |
| 1223-230618 | `sl_adam_ritz` | sparse_lowrank | broad | 23:06 | running (11 cells of 13 written) | 6 (11 run) |  |
| 1223-230742 | `cc_curv_rows2` | cheapcurv | strict | 23:09 | running (10 cells of 13 written) | 10 (10 run) |  |
| 1223-230800 | `ms_adam_one_v2` | merge_strict | strict | 23:09 | 23:18 complete | 13 (13 run) |  |
| 1223-230905 | `pol_psig_b9` | polar | broad | 23:09 | running (10 cells of 13 written) | 10 (10 run) |  |
| 1223-230905 | `pol_psig_k` | polar | broad | 23:09 | running (9 cells of 13 written) | 9 (9 run) |  |
| 1223-231050 | `zp_soapf_visit` | zoo_precond | strict | 23:12 | running (9 cells of 13 written) | 8 (9 run) |  |
| 1223-231211 | `acc_curv_rst` | accel | strict | 23:12 | running (10 cells of 13 written) | 9 (9 run) |  |
| 1223-231301 | `fc_visit_aa` | freecurv | broad | 23:15 | running (7 cells of 13 written) | 2 (3 run) |  |
| 1223-231303 | `av_lam` | design_adam_sparse | strict | 23:15 | running (7 cells of 13 written) | 3 (3 run) |  |
| 1223-231357 | `zv_vi` | zoo_vr | strict | 23:15 | running (7 cells of 13 written) | 2 (2 run) |  |
| 1223-231456 | `ad_bound` | design_adam_diag | strict | 23:15 | running (6 cells of 13 written) | 1 (3 run) |  |
| 1223-231519 | `ad_gatev` | design_adam_diag | strict | 23:18 | running (2 cells of 13 written) | - |  |
| 1223-231738 | `acc_visit_anchor` | accel | strict | 23:18 | running (4 cells of 13 written) | - |  |
| 1223-231739 | `msi_half` | merge_simple | strict | 23:18 | running (2 cells of 13 written) | - |  |
| 1223-231758 | `mf_merge4` | merge_free | strict | 23:18 | running (4 cells of 13 written) | - |  |
| 1223-231821 | `sf_visit_auto` | stepfree | strict | not yet | running (0 cells of 13 written) | - |  |
| 1223-231834 | `hyb_switch` | hybrid | other | not yet | running (0 cells of 13 written) | - |  |
| 1223-232023 | `zm_mf_xg` | zoo_momentum | strict | not yet | running (0 cells of 13 written) | - |  |
<!-- table of submissions: end -->

Reading of the files at claim time (three minutes per file at most; the auditor reads the best ones in depth):
every file claimed so far loads, declares at most two tuned hyperparameters, and names no dataset outside comments
and docstrings (`grep` for the dataset names in the submitted files). The hashes of the installed files equal those
of the requests. No submission was refused.

## Anomalies

**A1. `tad_floor` on codrna: the evaluator's cell differs from the author's (status: open; the count does not
move).** Both stamps carry the same hashes (method file, `_tad.py`, `core.py`, `run.py`). For the same
configuration {lr 0.128, q 0.7} and the same tuning seeds 0 and 1, the evaluator's runs reach 1e-6 after 10.0 and
11.0 passes, the author's after 11.0 and 13.0. The box was then extended differently (34 configurations here, 28
there) and the selection differs: lr 2.048, q 0.925, figure 7.501 here; lr 0.0538, q 0.622, figure 10 there.
Target 4.501: not better in both trees. The two cells ran on different nodes. Not checked: whether the cause is
floating-point arithmetic that differs between nodes and is amplified by the method, or a hidden source of
non-determinism. The 12 other datasets of `tad_floor` give identical figures in the two trees. An independent
observation of the same kind is written in the files of the lineage polar (`pol_psig_k.py`: the same
configuration and seeds on two nodes change the passes to 1e-6 by up to two on shuttle); the evaluator did not
reproduce it.

**A2. `table_adam_fisher` on sensorless: the tuning scores differ between the two trees (status: open; the count
does not move).** Same hashes in the stamps, same 34 configurations, 19 of them with a different tuning score
(for instance {rho 6.107, lr 0.1389}, seed 0: complete at 100 passes here, stopped as stalled at 97 passes there);
selected rho 6.107, lr 0.1389 here and rho 7.920, lr 0.175 there. No seed reaches 1e-6 in either tree. The 9
other datasets present in both trees give identical figures.

**A3. A tuned baseline can be worse than its own default (status: numerical; consequence handled by the lineage
base_published).** The tuning of the registered procedure selects on passes alone. For `bp_ssn_bns`, whose cost
is mostly matrix passes, the tuned figure (passes + matrix passes) is above the default figure on mushrooms (17.34
against 13.18), connect4 (14.13 against 7.085) and seismic (29.72 against 12.83). The lineage submitted the
default as its own file, `bp_ssn_bns_c20`; with both files among the baselines, the target is the better of the
two, which is the reading least favourable to the methods of the round. The same effect can raise the tuned
figure of any candidate with matrix passes; the evaluator did not measure by how much.

**A4. One job of the evaluator cancelled by the evaluator (23:12).** The first mnist job ran four methods in turn
(`adam_curv_psi`, 1672 s; `adam_visit`, 172 s; then `newton_exact`, then `table_adam_fisher`). To stop
`table_adam_fisher` waiting behind an exact Newton method on K d = 7840 parameters, the job was cancelled three
minutes into `newton_exact` and the two remaining methods were resubmitted, each in its own job. No finished cell
was lost.

**A5. Fewer cores than planned on the large datasets.** From 22:52 on no node with 16 free cores was left most of
the time; the cells of w8a, seismic, connect4, sensorless, and from 23:02 those of rcv1, realsim and mnist, were
then submitted with 8 cores. Passes and matrix passes do not depend on the number of cores; the loop seconds
printed by `dev_score.py` do, and are indicative only.

**Identical elsewhere.** `adam_curv_psi` (11 datasets), `adam_visit` (13 datasets), `ms_adam_one` and
`ms_adam_one_v2` (3 datasets each, the only ones run by their author): the evaluator's figures, seed counts and
selected configurations equal those of the authors' private copies (comparison of the outputs of `dev_score.py`,
loop seconds left out).

**Authors' counts against the evaluator's.** The four first designs claimed 10, 8, 8 and 8 datasets against the
stored targets. Against the targets of 23:17 the evaluator counts: `adam_curv_psi` 9 (w8a 20.78 is no longer
below the target, 20.68; mnist 107.9 with 9/10 seeds is lost), `tad_floor` 7 (connect4 7.5 is no longer below the
target, 7.085), `adam_visit` 7 (mushrooms 17.5 with 8/10 seeds is no longer below the target, 13.18),
`table_adam_fisher` 7 with mnist still running. Every difference comes from a target lowered by an added
published baseline, not from a different figure of the method.
