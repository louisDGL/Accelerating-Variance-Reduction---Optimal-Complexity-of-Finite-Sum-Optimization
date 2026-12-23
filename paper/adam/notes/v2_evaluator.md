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

## Baselines in force (`--baselines`)

- `newton_exact` (file of the repository, `adam/dev2/diag_winners/newton_exact.py`; measured 23 Dec, 22:37 to
  22:40, mnist still running at 22:50). Ten-seed medians of passes + matrix passes to 1e-6: mushrooms 21, phishing
  19, codrna 13, shuttle 705, ijcnn1 13, protein 33, w8a 25, seismic 33, connect4 17, sensorless not reached (0/10).
  It lowers two targets: **protein 47 -> 33** and **w8a 98.5 -> 25**. Status: numerical (the method draws nothing,
  the ten seeds give the same figure).

## Submissions

One line per submission. "count" = datasets strictly below the target, of 13, by the evaluator's runs; "partial"
means that cells are still running. Times are those of 23 Dec 2026 unless a date is given.

| id | method | lineage | label | claimed | measured | count | anomalies |
|---|---|---|---|---|---|---|---|
| 1223-222842 | `adam_curv_psi` | design_adam_curv | strict | 22:36 | 22:40 (mnist running) | 10 (partial, 10 run; cannot run on rcv1, realsim) | none; sensorless median 104.6 is above 100 |
| 1223-222843 | `tad_floor` | design_adam_diag | strict | 22:36 | 22:46 complete | 8 | A1 (codrna differs from the author's cell) |
| 1223-222843 | `table_adam_fisher` | design_adam_matrix | strict | 22:36 | 22:41 (mnist running) | 7 (partial, 10 run; cannot run on rcv1, realsim) | A2 (sensorless tuning differs from the author's) |
| 1223-222844 | `adam_visit` | design_adam_sparse | strict | 22:36 | 22:46 (mnist running) | 7 (partial, 12 run) | none |
| 1223-224321 | `mf_merge1` | merge_free | strict | 22:44 | 22:46 (mnist running) | 12 (partial, 12 run) | none yet (feedback not written) |
| 1223-224701 | `bp_ssn_bns` | base_published | published | 22:47 | running | - | |
| 1223-224701 | `bp_ssn_uniform` | base_published | published | 22:47 | running | - | |
| 1223-224708 | `zm_adabelief` | zoo_momentum | published | 22:47 | running | - | declares targets [1e-3] only |
| 1223-224708 | `zm_adan` | zoo_momentum | published | 22:47 | running | - | declares targets [1e-3] only |
| 1223-224708 | `zm_amsgrad` | zoo_momentum | published | 22:47 | running | - | declares targets [1e-3] only |
| 1223-224708 | `zm_nadam` | zoo_momentum | published | 22:47 | running | - | declares targets [1e-3] only |
| 1223-224709 | `zm_ademamix` | zoo_momentum | published | 22:47 | running | - | declares targets [1e-3] only |
| 1223-224709 | `zm_adopt` | zoo_momentum | published | 22:47 | running | - | declares targets [1e-3] only |
| 1223-224709 | `zm_lion` | zoo_momentum | published | 22:47 | running | - | declares targets [1e-3] only |

Reading of the files at claim time (three minutes per file at most; the auditor reads the best ones in depth):
every file above loads, declares at most two tuned hyperparameters, and names no dataset outside comments and
docstrings (`grep` for the dataset names). The hashes of the installed files equal those of the requests.

## Anomalies

**A1. `tad_floor` on codrna: the evaluator's cell differs from the author's (status: open; the count does not
move).** Both stamps carry the same hashes (method file, `_tad.py`, `core.py`, `run.py`). For the same
configuration {lr 0.128, q 0.7} and the same tuning seeds 0 and 1, the evaluator's runs reach 1e-6 after 10.0 and
11.0 passes, the author's after 11.0 and 13.0. The box was then extended differently (34 configurations here, 28
there) and the selection differs: lr 2.048, q 0.925, figure 7.501 here; lr 0.0538, q 0.622, figure 10 there.
Target 4.501: not better in both trees. The two cells ran on different nodes. Not checked: whether the cause is
floating-point arithmetic that differs between nodes and is amplified by the method, or a hidden source of
non-determinism. The 12 other datasets of `tad_floor` give identical figures in the two trees.

**A2. `table_adam_fisher` on sensorless: the tuning scores differ between the two trees (status: open; the count
does not move).** Same hashes in the stamps, same 34 configurations, 19 of them with a different tuning score
(for instance {rho 6.107, lr 0.1389}, seed 0: complete at 100 passes here, stopped as stalled at 97 passes there);
selected rho 6.107, lr 0.1389 here and rho 7.920, lr 0.175 there. No seed reaches 1e-6 in either tree. The 9
other datasets present in both trees give identical figures.

**Identical elsewhere.** `adam_curv_psi` (10 datasets) and `adam_visit` (12 datasets): the evaluator's figures,
seed counts and selected configurations equal those of the authors' private copies (comparison of the outputs of
`dev_score.py`, loop seconds left out).

**Authors' counts against the evaluator's (22:46).** `adam_curv_psi`: 10 claimed, 10 measured on the same ten
datasets (mnist pending; the author's own mnist cell fails the target: 107.9 against 14, 9/10 seeds).
`table_adam_fisher`: 8 claimed against the old targets, 7 measured so far (w8a fails 0/10 as the author says; the
new protein target 33 is still beaten at 8.72). `tad_floor`: 8 claimed, 8 measured. `adam_visit`: 8 claimed, 7
measured so far (codrna 4.501 against 4.501 is not strictly below; mnist pending).
