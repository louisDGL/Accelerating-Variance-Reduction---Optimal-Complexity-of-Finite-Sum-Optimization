# Scoreboard of the second round, lam = ill (development results, protocol A4.2)

Written 25 Dec 2026, 00:54 by `adam/tools/scoreboard.py` from the evaluator's own runs of the registered procedure (tuning on seeds 0 and 1, then the ten reporting seeds). A figure is the median over the ten seeds of passes + matrix passes to a relative gap of 1e-6; `(k/10)` when not every seed reaches; `fail k/10` when fewer than six do; `-` when the cell was not run; `*` when the figure is strictly below the target. 11 datasets are counted (realsim, news20 not counted: published cells lack). The goal of the round is at least 8.

## Targets (best published method; `added` = a published method added during the round, counted with its matrix passes)

| mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 (bp_dcd_lr, added) | 9.509 (bp_nim_sgd, added) | 3 (bp_nim_b1, added) | 134.5 (bp_ssn_bns, added) | 3 (bp_nim_b1, added) | 20 (bp_nim_sgd, added) | 16 (bp_nim_pub, added) | 11 (sketchysaga_ssn) | 6.085 (bp_ssn_unit_c20, added) | none reaches | 48 (lbfgs) |

Added published baselines measured in this tree: bp_dcd_lr, bp_dcd_me, bp_dss_ncg, bp_mbsdca, bp_nim, bp_nim_b1, bp_nim_pub, bp_nim_sgd, bp_nim_step, bp_ssn_bns, bp_ssn_bns_c20, bp_ssn_uniform, bp_ssn_unit, bp_ssn_unit_c20, bp_tron, fc_slbfgs, newton_exact, sf_dog, sf_prodigy, sf_sfadam, zm_adabelief, zm_adan, zm_adan2, zm_ademamix, zm_adopt, zm_adopt_clip, zm_amsgrad, zm_lion, zm_nadam, zp_adahessian, zp_shampoo, zp_soap, zp_sophia, zv_mars, zv_vradam, zv_vradam_sr.

## Ranking

Columns: better = datasets strictly below the target; +base = the same against published methods and study baselines together; 1e-9 = the same at a gap of 1e-9; dflt = default rule of the method against the tuned published best; reach = datasets reached; ratio = geometric mean of figure/target over the datasets where both reach (below 1 is better; it says how far a method is where the count does not move).

Column rules: the auditor's reading of the method against the rules of the protocol (pass, doubt, fail; empty = not read yet; reasons in paper/adam/notes/v2_audit.md).

| # | method | lineage (label) | rules | better | +base | 1e-9 | dflt | reach | run | ratio | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `ct_adam` | meancurv (strict) |  | **10** | 10 | 9 | 9 | 11 | 11 | 0.4904 (10) | 4.37 | 5.645* | 1.874* | 5.638* | 2.495* | 11.07* | 6.506* | 4.409* | 4.1* | 14.56* | 45.01* |
| 2 | `acc_ms_gate` | accel (strict) | pass | **5** | 5 | 5 | 3 | 7 | 8 | 0.9371 (7) | 11.75 | 7.96* | 2.462* | - | 3.282 | 17.37* | fail 5/10 | 5.306* | 4.174* | - | - |
| 3 | `am_fisher4` | design_adam_matrix (strict) | pass | **5** | 5 | 4 | 1 | 6 | 7 | 0.8563 (6) | 9.036 | 8.138* | 2.562* | - | 2.575* | 10.9* | fail 4/10 | - | 3.104* | - | - |
| 4 | `mf_merge4` | merge_free (strict) | pass | **5** | 5 | 2 | 2 | 6 | 6 | 1.033 (6) | 13.5 | 9.141* | 2.72* | - | 2.763* | 18.59* | - | 5.317* | - | - | - |
| 5 | `ms_adam_one_v3` | merge_strict (strict) | pass | **4** | 4 | 1 | 2 | 7 | 7 | 1.026 (7) | 13.53 | 9.14* | 2.72* | 95.25* (6/10) | 3.283 | 21.61 | - | 5.32* | - | - | - |
| 6 | `pol_mf3_fl` | polar (broad) | pass | **4** | 4 | 2 | 1 | 6 | 6 | 0.655 (6) | 7.036 | 7.963* | 2.72* | 20.26* | 3.022 | - | - | 4.288* | - | - | - |
| 7 | `mf_merge3` | merge_free (strict) | pass | **4** | 4 | 1 | 2 | 6 | 7 | 1.06 (6) | 13.51 | 9.143* | 2.72* | - | 2.763* | 21.61 | - | 5.317* | - | - | fail 0/10 |
| 8 | `pol_mf3_psig` | polar (broad) |  | **4** | 4 | 2 | 0 | 5 | 5 | 0.728 (5) | 7.036 | 7.963* | 2.72* | 22.37* (9/10) | 2.763* | - | - | - | - | - | - |
| 9 | `mf_merge5` | merge_free (broad) | pass | **4** | 4 | 2 | 1 | 5 | 5 | 1.108 (5) | 9.984 | 9.131* | 2.72* | - | 2.763* | 16.72* | - | - | - | - | - |
| 10 | `ac_half` | design_adam_curv (strict) | pass | **2** | 2 | 1 | 2 | 8 | 8 | 1.423 (8) | 18.8 | 14.25 | 3.237 | - | 3.803 | 26.49 | 63.9 | 5.307* | 4.164* | - | - |
| 11 | `zm_m3_xg` | zoo_momentum (strict) | pass | **2** | 2 | 1 | 1 | 5 | 5 | 1.178 (5) | 13.5 (9/10) | 9.799 | 2.72* | 88.4* | 3.282 | - | - | - | - | - | - |
| 12 | `zm_mf_xg` | zoo_momentum (strict) |  | **2** | 2 | 1 | 1 | 4 | 4 | 1.329 (4) | 13.5 | 9.799 | 2.72* | 132.9* (9/10) | - | - | - | - | - | - | - |
| 13 | `ms_adam_one_v2` | merge_strict (strict) | pass | **2** | 2 | 0 | 1 | 4 | 4 | 1.336 (4) | 13.51 | 9.143* | 2.72* | - | - | 21.61 | - | - | - | - | - |
| 14 | `zm_mf_adan` | zoo_momentum (broad) | pass | **1** | 1 | 0 | 0 | 2 | 2 | 1.884 (2) | 14.77 | 9.136* | - | - | - | - | - | - | - | - | - |

## Frontier: the best development figure on each dataset

| dataset | target | best development figure | method | methods below the target |
|---|---|---|---|---|
| mushrooms | 4 | 4.37 | `ct_adam` | 0:  |
| phishing | 9.509 | 5.645 | `ct_adam` | 11: ct_adam, acc_ms_gate, am_fisher4, mf_merge4, ms_adam_one_v3, pol_mf3_fl, mf_merge3, pol_mf3_psig ... |
| codrna | 3 | 1.874 | `ct_adam` | 12: ct_adam, acc_ms_gate, am_fisher4, mf_merge4, ms_adam_one_v3, pol_mf3_fl, mf_merge3, pol_mf3_psig ... |
| shuttle | 134.5 | 5.638 | `ct_adam` | 6: ct_adam, ms_adam_one_v3, pol_mf3_fl, pol_mf3_psig, zm_m3_xg, zm_mf_xg |
| ijcnn1 | 3 | 2.495 | `ct_adam` | 6: ct_adam, am_fisher4, mf_merge4, mf_merge3, pol_mf3_psig, mf_merge5 |
| protein | 20 | 10.9 | `am_fisher4` | 5: ct_adam, acc_ms_gate, am_fisher4, mf_merge4, mf_merge5 |
| w8a | 16 | 6.506 | `ct_adam` | 1: ct_adam |
| seismic | 11 | 4.288 | `pol_mf3_fl` | 7: ct_adam, acc_ms_gate, mf_merge4, ms_adam_one_v3, pol_mf3_fl, mf_merge3, ac_half |
| connect4 | 6.085 | 3.104 | `am_fisher4` | 4: ct_adam, acc_ms_gate, am_fisher4, ac_half |
| sensorless | none reaches | 14.56 | `ct_adam` | 1: ct_adam |
| rcv1 | 48 | 45.01 | `ct_adam` | 1: ct_adam |

14 methods ranked. Every count above was computed on the datasets that were used to design the methods, by a number of tries that this table shows: it is not evidence on new data (protocol A4.5).
