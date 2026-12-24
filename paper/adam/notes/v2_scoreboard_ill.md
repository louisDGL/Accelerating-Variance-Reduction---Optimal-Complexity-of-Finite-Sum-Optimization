# Scoreboard of the second round, lam = ill (development results, protocol A4.2)

Written 24 Dec 2026, 21:03 by `adam/tools/scoreboard.py` from the evaluator's own runs of the registered procedure (tuning on seeds 0 and 1, then the ten reporting seeds). A figure is the median over the ten seeds of passes + matrix passes to a relative gap of 1e-6; `(k/10)` when not every seed reaches; `fail k/10` when fewer than six do; `-` when the cell was not run; `*` when the figure is strictly below the target. 9 datasets are counted (connect4, rcv1, realsim, news20 not counted: published cells lack). The goal of the round is at least 8.

## Targets (best published method; `added` = a published method added during the round, counted with its matrix passes)

| mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | sensl |
|---|---|---|---|---|---|---|---|---|
| 4 (bp_dcd_lr, added) | 19.02 (bp_ssn_uniform, added) | 4.501 (sketchysaga_nys) | 514 (bp_ssn_uniform, added) | 5.502 (sketchysaga_ssn) | 36.9 (bp_ssn_bns, added) | 24.91 (bp_ssn_bns, added) | 11 (sketchysaga_ssn) | none reaches |

Added published baselines measured in this tree: bp_dcd_lr, bp_dcd_me, bp_dss_ncg, bp_mbsdca, bp_ssn_bns, bp_ssn_bns_c20, bp_ssn_uniform, bp_tron, fc_slbfgs, newton_exact, sf_dog, sf_prodigy, sf_sfadam, zm_adabelief, zm_adan, zm_adan2, zm_ademamix, zm_adopt, zm_adopt_clip, zm_amsgrad, zm_lion, zm_nadam, zp_adahessian, zp_shampoo, zp_soap, zp_sophia, zv_mars, zv_vradam, zv_vradam_sr.

## Ranking

Columns: better = datasets strictly below the target; +base = the same against published methods and study baselines together; 1e-9 = the same at a gap of 1e-9; dflt = default rule of the method against the tuned published best; reach = datasets reached; ratio = geometric mean of figure/target over the datasets where both reach (below 1 is better; it says how far a method is where the count does not move).

Column rules: the auditor's reading of the method against the rules of the protocol (pass, doubt, fail; empty = not read yet; reasons in paper/adam/notes/v2_audit.md).

| # | method | lineage (label) | rules | better | +base | 1e-9 | dflt | reach | run | ratio | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | sensl |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `ms_adam_one_v3` | merge_strict (strict) | pass | **6** | 6 | 5 | 4 | 7 | 7 | 0.6081 (7) | 13.53 | 9.14* | 2.72* | 95.25* (6/10) | 3.283* | 21.61* | - | 5.32* | - |
| 2 | `ac_half` | design_adam_curv (strict) | pass | **5** | 5 | 3 | 2 | 7 | 7 | 1.065 (7) | 18.8 | 14.25* | 3.237* | - | 3.803* | 26.49* | 63.9 | 5.307* | - |
| 3 | `pol_mf3_fl` | polar (broad) | pass | **5** | 5 | 5 | 4 | 6 | 6 | 0.3943 (6) | 7.036 | 7.963* | 2.72* | 20.26* | 3.022* | - | - | 4.288* | - |
| 4 | `acc_ms_gate` | accel (strict) | pass | **5** | 5 | 6 | 4 | 6 | 7 | 0.6708 (6) | 11.75 | 7.96* | 2.462* | - | 3.282* | 17.37* | fail 5/10 | 5.306* | - |
| 5 | `mf_merge4` | merge_free (strict) | pass | **5** | 5 | 6 | 4 | 6 | 6 | 0.7022 (6) | 13.5 | 9.141* | 2.72* | - | 2.763* | 18.59* | - | 5.317* | - |
| 6 | `mf_merge3` | merge_free (strict) | pass | **5** | 5 | 5 | 4 | 6 | 6 | 0.7202 (6) | 13.51 | 9.143* | 2.72* | - | 2.763* | 21.61* | - | 5.317* | - |
| 7 | `pol_mf3_psig` | polar (broad) |  | **4** | 4 | 3 | 2 | 5 | 5 | 0.3959 (5) | 7.036 | 7.963* | 2.72* | 22.37* (9/10) | 2.763* | - | - | - | - |
| 8 | `am_fisher4` | design_adam_matrix (strict) | pass | **4** | 4 | 5 | 1 | 5 | 6 | 0.5974 (5) | 9.036 | 8.138* | 2.562* | - | 2.575* | 10.9* | fail 4/10 | - | - |
| 9 | `zm_m3_xg` | zoo_momentum (strict) | pass | **4** | 4 | 4 | 3 | 5 | 5 | 0.6405 (5) | 13.5 (9/10) | 9.799* | 2.72* | 88.4* | 3.282* | - | - | - | - |
| 10 | `mf_merge5` | merge_free (broad) | pass | **4** | 4 | 5 | 4 | 5 | 5 | 0.6972 (5) | 9.984 | 9.131* | 2.72* | - | 2.763* | 16.72* | - | - | - |
| 11 | `zm_mf_xg` | zoo_momentum (strict) |  | **3** | 3 | 3 | 2 | 4 | 4 | 0.722 (4) | 13.5 | 9.799* | 2.72* | 132.9* (9/10) | - | - | - | - | - |
| 12 | `ms_adam_one_v2` | merge_strict (strict) | pass | **3** | 3 | 3 | 2 | 4 | 4 | 0.8707 (4) | 13.51 | 9.143* | 2.72* | - | - | 21.61* | - | - | - |
| 13 | `zm_mf_adan` | zoo_momentum (broad) | pass | **1** | 1 | 1 | 1 | 2 | 2 | 1.332 (2) | 14.77 | 9.136* | - | - | - | - | - | - | - |

## Frontier: the best development figure on each dataset

| dataset | target | best development figure | method | methods below the target |
|---|---|---|---|---|
| mushrooms | 4 | 7.036 | `pol_mf3_fl` | 0:  |
| phishing | 19.02 | 7.96 | `acc_ms_gate` | 13: ms_adam_one_v3, ac_half, pol_mf3_fl, acc_ms_gate, mf_merge4, mf_merge3, pol_mf3_psig, am_fisher4 ... |
| codrna | 4.501 | 2.462 | `acc_ms_gate` | 12: ms_adam_one_v3, ac_half, pol_mf3_fl, acc_ms_gate, mf_merge4, mf_merge3, pol_mf3_psig, am_fisher4 ... |
| shuttle | 514 | 20.26 | `pol_mf3_fl` | 5: ms_adam_one_v3, pol_mf3_fl, pol_mf3_psig, zm_m3_xg, zm_mf_xg |
| ijcnn1 | 5.502 | 2.575 | `am_fisher4` | 10: ms_adam_one_v3, ac_half, pol_mf3_fl, acc_ms_gate, mf_merge4, mf_merge3, pol_mf3_psig, am_fisher4 ... |
| protein | 36.9 | 10.9 | `am_fisher4` | 8: ms_adam_one_v3, ac_half, acc_ms_gate, mf_merge4, mf_merge3, am_fisher4, mf_merge5, ms_adam_one_v2 |
| w8a | 24.91 | 63.9 | `ac_half` | 0:  |
| seismic | 11 | 4.288 | `pol_mf3_fl` | 6: ms_adam_one_v3, ac_half, pol_mf3_fl, acc_ms_gate, mf_merge4, mf_merge3 |
| sensorless | none reaches | - | - | 0:  |

13 methods ranked. Every count above was computed on the datasets that were used to design the methods, by a number of tries that this table shows: it is not evidence on new data (protocol A4.5).
