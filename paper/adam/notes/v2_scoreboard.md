# Scoreboard of the second round, lam = main (development results, protocol A4.2)

Written 23 Dec 2026, 22:46 by `adam/tools/scoreboard.py` from the evaluator's own runs of the registered procedure (tuning on seeds 0 and 1, then the ten reporting seeds). A figure is the median over the ten seeds of passes + matrix passes to a relative gap of 1e-6; `(k/10)` when not every seed reaches; `fail k/10` when fewer than six do; `-` when the cell was not run; `*` when the figure is strictly below the target. 13 datasets are counted (news20 not counted: published cells lack). The goal of the round is at least 8.

## Targets (best published method; `added` = a published method added during the round, counted with its matrix passes)

| mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 18.5 (saga_muon) | 17.01 (sketchysaga_ssn) | 4.501 (sketchysaga_nys) | 75 (nus_saga) | 5.502 (sketchysaga_ssn) | 33 (newton_exact, added) | 25 (newton_exact, added) | 10 (sketchysaga_ssn) | 10 (cov_saga) | none reaches | 9.003 (sketchysaga_nys) | 8 (sketchysaga_nys) | 14 (sketchysaga_ssn) |

Added published baselines measured in this tree: newton_exact.

## Ranking

Columns: better = datasets strictly below the target; +base = the same against published methods and study baselines together; 1e-9 = the same at a gap of 1e-9; dflt = default rule of the method against the tuned published best; reach = datasets reached; ratio = geometric mean of figure/target over the datasets where both reach (below 1 is better; it says how far a method is where the count does not move).

Column rules: the auditor's reading of the method against the rules of the protocol (pass, doubt, fail; empty = not read yet; reasons in paper/adam/notes/v2_audit.md).

| # | method | lineage (label) | rules | better | +base | 1e-9 | dflt | reach | run | ratio | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `mf_merge1` | merge_free (strict) |  | **12** | 12 | 11 | 11 | 12 | 12 | 0.5147 (11) | 9.546* | 7.374* | 2.72* | 14.76* | 3.283* | 13.22* | 20.78* | 5.591* | 4.576* | 104.6* | 6.506* | 5.501* | - |
| 2 | `adam_curv_psi` | design_adam_curv (strict) |  | **10** | 10 | 9 | 9 | 10 | 10 | 0.48 (9) | 9.546* | 7.374* | 2.72* | 14.76* | 3.283* | 13.22* | 20.78* | 5.591* | 4.576* | 104.6* | - | - | - |
| 3 | `tad_floor` | design_adam_diag (strict) |  | **8** | 8 | 2 | 1 | 10 | 13 | 0.7107 (10) | 4.013* | fail 0/10 | 7.501 | 17.5* | 4.502* | fail 0/10 | 18* | 19 (8/10) | 7.5* | fail 0/10 | 6.505* | 6.001* | 12* |
| 4 | `adam_visit` | design_adam_sparse (strict) |  | **7** | 6 | 4 | 3 | 8 | 12 | 0.7123 (8) | 17.5* (8/10) | 12* | 4.501 | fail 0/10 | 4* | fail 0/10 | fail 0/10 | 5* | 5.5* | fail 0/10 | 6.506* | 5.501* | - |
| 5 | `table_adam_fisher` | design_adam_matrix (strict) |  | **7** | 7 | 6 | 4 | 7 | 10 | 0.4715 (7) | 11.8* | 7.08* | 2.562* | fail 0/10 | 2.575* | 8.72* | fail 0/10 | 4.692* | 5.911* | fail 0/10 | - | - | - |

## Frontier: the best development figure on each dataset

| dataset | target | best development figure | method | methods below the target |
|---|---|---|---|---|
| mushrooms | 18.5 | 4.013 | `tad_floor` | 5: mf_merge1, adam_curv_psi, tad_floor, adam_visit, table_adam_fisher |
| phishing | 17.01 | 7.08 | `table_adam_fisher` | 4: mf_merge1, adam_curv_psi, adam_visit, table_adam_fisher |
| codrna | 4.501 | 2.562 | `table_adam_fisher` | 3: mf_merge1, adam_curv_psi, table_adam_fisher |
| shuttle | 75 | 14.76 | `mf_merge1` | 3: mf_merge1, adam_curv_psi, tad_floor |
| ijcnn1 | 5.502 | 2.575 | `table_adam_fisher` | 5: mf_merge1, adam_curv_psi, tad_floor, adam_visit, table_adam_fisher |
| protein | 33 | 8.72 | `table_adam_fisher` | 3: mf_merge1, adam_curv_psi, table_adam_fisher |
| w8a | 25 | 18 | `tad_floor` | 3: mf_merge1, adam_curv_psi, tad_floor |
| seismic | 10 | 4.692 | `table_adam_fisher` | 4: mf_merge1, adam_curv_psi, adam_visit, table_adam_fisher |
| connect4 | 10 | 4.576 | `mf_merge1` | 5: mf_merge1, adam_curv_psi, tad_floor, adam_visit, table_adam_fisher |
| sensorless | none reaches | 104.6 | `mf_merge1` | 2: mf_merge1, adam_curv_psi |
| rcv1 | 9.003 | 6.505 | `tad_floor` | 3: mf_merge1, tad_floor, adam_visit |
| realsim | 8 | 5.501 | `mf_merge1` | 3: mf_merge1, tad_floor, adam_visit |
| mnist | 14 | 12 | `tad_floor` | 1: tad_floor |

5 methods ranked. Every count above was computed on the datasets that were used to design the methods, by a number of tries that this table shows: it is not evidence on new data (protocol A4.5).
