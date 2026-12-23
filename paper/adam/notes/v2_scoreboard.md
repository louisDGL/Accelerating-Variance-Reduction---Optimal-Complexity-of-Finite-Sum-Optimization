# Scoreboard of the second round, lam = main (development results, protocol A4.2)

Written 23 Dec 2026, 22:52 by `adam/tools/scoreboard.py` from the evaluator's own runs of the registered procedure (tuning on seeds 0 and 1, then the ten reporting seeds). A figure is the median over the ten seeds of passes + matrix passes to a relative gap of 1e-6; `(k/10)` when not every seed reaches; `fail k/10` when fewer than six do; `-` when the cell was not run; `*` when the figure is strictly below the target. 13 datasets are counted (news20 not counted: published cells lack). The goal of the round is at least 8.

## Targets (best published method; `added` = a published method added during the round, counted with its matrix passes)

| mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 17.34 (bp_ssn_bns, added) | 13.14 (bp_ssn_bns, added) | 4.501 (sketchysaga_nys) | 74.61 (bp_ssn_bns, added) | 5.502 (sketchysaga_ssn) | 32.75 (bp_ssn_bns, added) | 20.68 (bp_ssn_bns, added) | 10 (sketchysaga_ssn) | 10 (cov_saga) | none reaches | 9.003 (sketchysaga_nys) | 8 (sketchysaga_nys) | 14 (sketchysaga_ssn) |

Added published baselines measured in this tree: bp_ssn_bns, bp_ssn_bns_c20, bp_ssn_uniform, newton_exact, zm_adabelief, zm_adan, zm_ademamix, zm_adopt, zm_amsgrad, zm_lion, zm_nadam, zp_adahessian, zp_shampoo, zp_soap, zp_sophia, zv_mars, zv_vradam, zv_vradam_sr.

## Ranking

Columns: better = datasets strictly below the target; +base = the same against published methods and study baselines together; 1e-9 = the same at a gap of 1e-9; dflt = default rule of the method against the tuned published best; reach = datasets reached; ratio = geometric mean of figure/target over the datasets where both reach (below 1 is better; it says how far a method is where the count does not move).

Column rules: the auditor's reading of the method against the rules of the protocol (pass, doubt, fail; empty = not read yet; reasons in paper/adam/notes/v2_audit.md).

| # | method | lineage (label) | rules | better | +base | 1e-9 | dflt | reach | run | ratio | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `mf_merge1` | merge_free (strict) |  | **12** | 12 | 11 | 12 | 13 | 13 | 0.5611 (12) | 9.546* | 7.374* | 2.72* | 14.76* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 104.6* | 6.506* | 5.501* | 12* |
| 2 | `adam_curv_psi` | design_adam_curv (strict) | pass | **9** | 9 | 9 | 9 | 10 | 10 | 0.5089 (9) | 9.546* | 7.374* | 2.72* | 14.76* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 104.6* | - | - | - |
| 3 | `tad_floor` | design_adam_diag (strict) | doubt | **8** | 8 | 2 | 1 | 10 | 13 | 0.7295 (10) | 4.013* | fail 0/10 | 7.501 | 17.5* | 4.502* | fail 0/10 | 18* | 19 (8/10) | 7.5* | fail 0/10 | 6.505* | 6.001* | 12* |
| 4 | `table_adam_fisher` | design_adam_matrix (strict) | pass | **7** | 7 | 6 | 4 | 7 | 10 | 0.4944 (7) | 11.8* | 7.08* | 2.562* | fail 0/10 | 2.575* | 8.72* | fail 0/10 | 4.692* | 5.911* | fail 0/10 | - | - | - |
| 5 | `adam_visit` | design_adam_sparse (strict) | doubt | **6** | 6 | 4 | 3 | 8 | 12 | 0.7417 (8) | 17.5 (8/10) | 12* | 4.501 | fail 0/10 | 4* | fail 0/10 | fail 0/10 | 5* | 5.5* | fail 0/10 | 6.506* | 5.501* | - |
| 6 | `cc_curv_edge` | cheapcurv (strict) |  | **5** | 5 | 5 | 4 | 5 | 5 | 0.3894 (5) | 9.546* | 7.374* | 2.72* | 5.994* | 3.283* | - | - | - | - | - | - | - | - |
| 7 | `hyb_grow` | hybrid (other) |  | **4** | 4 | 4 | 3 | 6 | 6 | 0.8264 (6) | 11.94* | 5.966* | 3.938* | 75.86 | 3.968* | - | - | 15.88 | - | - | - | - | - |

## Frontier: the best development figure on each dataset

| dataset | target | best development figure | method | methods below the target |
|---|---|---|---|---|
| mushrooms | 17.34 | 4.013 | `tad_floor` | 6: mf_merge1, adam_curv_psi, tad_floor, table_adam_fisher, cc_curv_edge, hyb_grow |
| phishing | 13.14 | 5.966 | `hyb_grow` | 6: mf_merge1, adam_curv_psi, table_adam_fisher, adam_visit, cc_curv_edge, hyb_grow |
| codrna | 4.501 | 2.562 | `table_adam_fisher` | 5: mf_merge1, adam_curv_psi, table_adam_fisher, cc_curv_edge, hyb_grow |
| shuttle | 74.61 | 5.994 | `cc_curv_edge` | 4: mf_merge1, adam_curv_psi, tad_floor, cc_curv_edge |
| ijcnn1 | 5.502 | 2.575 | `table_adam_fisher` | 7: mf_merge1, adam_curv_psi, tad_floor, table_adam_fisher, adam_visit, cc_curv_edge, hyb_grow |
| protein | 32.75 | 8.72 | `table_adam_fisher` | 3: mf_merge1, adam_curv_psi, table_adam_fisher |
| w8a | 20.68 | 18 | `tad_floor` | 1: tad_floor |
| seismic | 10 | 4.692 | `table_adam_fisher` | 4: mf_merge1, adam_curv_psi, table_adam_fisher, adam_visit |
| connect4 | 10 | 4.576 | `mf_merge1` | 5: mf_merge1, adam_curv_psi, tad_floor, table_adam_fisher, adam_visit |
| sensorless | none reaches | 104.6 | `mf_merge1` | 2: mf_merge1, adam_curv_psi |
| rcv1 | 9.003 | 6.505 | `tad_floor` | 3: mf_merge1, tad_floor, adam_visit |
| realsim | 8 | 5.501 | `mf_merge1` | 3: mf_merge1, tad_floor, adam_visit |
| mnist | 14 | 12 | `mf_merge1` | 2: mf_merge1, tad_floor |

7 methods ranked. Every count above was computed on the datasets that were used to design the methods, by a number of tries that this table shows: it is not evidence on new data (protocol A4.5).
