# Scoreboard of the second round, lam = main (development results, protocol A4.2)

Written 23 Dec 2026, 23:17 by `adam/tools/scoreboard.py` from the evaluator's own runs of the registered procedure (tuning on seeds 0 and 1, then the ten reporting seeds). A figure is the median over the ten seeds of passes + matrix passes to a relative gap of 1e-6; `(k/10)` when not every seed reaches; `fail k/10` when fewer than six do; `-` when the cell was not run; `*` when the figure is strictly below the target. 13 datasets are counted (news20 not counted: published cells lack). The goal of the round is at least 8.

## Targets (best published method; `added` = a published method added during the round, counted with its matrix passes)

| mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 13.18 (bp_ssn_bns_c20, added) | 12.54 (bp_ssn_bns_c20, added) | 4.501 (sketchysaga_nys) | 74.61 (bp_ssn_bns, added) | 5.502 (sketchysaga_ssn) | 32.75 (bp_ssn_bns, added) | 20.68 (bp_ssn_bns, added) | 10 (sketchysaga_ssn) | 7.085 (bp_ssn_bns_c20, added) | none reaches | 9.003 (sketchysaga_nys) | 8 (sketchysaga_nys) | 14 (sketchysaga_ssn) |

Added published baselines measured in this tree: bp_ssn_bns, bp_ssn_bns_c20, bp_ssn_uniform, fc_slbfgs, newton_exact, sf_dog, sf_prodigy, sf_sfadam, zm_adabelief, zm_adan, zm_ademamix, zm_adopt, zm_amsgrad, zm_lion, zm_nadam, zp_adahessian, zp_shampoo, zp_soap, zp_sophia, zv_mars, zv_vradam, zv_vradam_sr.

## Ranking

Columns: better = datasets strictly below the target; +base = the same against published methods and study baselines together; 1e-9 = the same at a gap of 1e-9; dflt = default rule of the method against the tuned published best; reach = datasets reached; ratio = geometric mean of figure/target over the datasets where both reach (below 1 is better; it says how far a method is where the count does not move).

Column rules: the auditor's reading of the method against the rules of the protocol (pass, doubt, fail; empty = not read yet; reasons in paper/adam/notes/v2_audit.md).

| # | method | lineage (label) | rules | better | +base | 1e-9 | dflt | reach | run | ratio | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `ms_adam_one_v2` | merge_strict (strict) |  | **13** | 13 | 10 | 12 | 13 | 13 | 0.5269 (12) | 9.546* | 7.374* | 2.72* | 5.994* | 3.283* | 13.22* | 15.42* | 5.32* | 4.176* | 16.12* | 6.005* | 5.501* | 12* |
| 2 | `mf_merge3` | merge_free (strict) |  | **13** | 13 | 10 | 12 | 13 | 13 | 0.5304 (12) | 9.546* | 7.374* | 2.72* | 5.994* | 3.283* | 13.22* | 15.42* | 5.32* | 4.176* | 16.12* | 6.506* | 5.501* | 12* |
| 3 | `zm_mf_adan` | zoo_momentum (broad) |  | **13** | 13 | 10 | 12 | 13 | 13 | 0.5607 (12) | 9.605* | 7.365* | 2.72* | 11.18* | 2.763* | 13.23* | 16.5* | 5.591* | 4.576* | 118.1* | 6.506* | 5.501* | 12* |
| 4 | `mf_merge2` | merge_free (strict) | pass | **12** | 12 | 10 | 12 | 13 | 13 | 0.5734 (12) | 9.546* | 7.374* | 2.72* | 9.825* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 82.82* (9/10) | 6.506* | 5.501* | 12* |
| 5 | `mf_merge1` | merge_free (strict) | pass | **12** | 12 | 10 | 12 | 13 | 13 | 0.5931 (12) | 9.546* | 7.374* | 2.72* | 14.76* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 104.6* | 6.506* | 5.501* | 12* |
| 6 | `ms_adam_one` | merge_strict (strict) |  | **12** | 12 | 10 | 12 | 13 | 13 | 0.5931 (12) | 9.546* | 7.374* | 2.72* | 14.76* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 104.6* | 6.005* | 5.501* | 13* |
| 7 | `smp_visit_mix` | sampling (strict) |  | **11** | 11 | 6 | 5 | 12 | 12 | 0.7484 (11) | 13.01* | 12.5* | 4.002* | 14* | 4.001* | - | 48 | 5.501* | 4.501* | 69* | 6.506* | 5.501* | 12* |
| 8 | `pol_psig_b9` | polar (broad) |  | **10** | 10 | 4 | 4 | 10 | 10 | 0.4478 (9) | 7.646* | 8.247* (6/10) | 2.205* (9/10) | 6.946* | 2.763* | 13.23* | 15.41* | 5.231* | 3.724* | 18.21* | - | - | - |
| 9 | `cc_curv_rows2` | cheapcurv (strict) |  | **10** | 10 | 8 | 8 | 10 | 10 | 0.4516 (9) | 9.546* | 7.374* | 2.72* | 5.994* | 3.283* | 9.161* | 18.56* | 5.32* | 3.358* | 17.76* | - | - | - |
| 10 | `cc_curv_edge` | cheapcurv (strict) | pass | **10** | 10 | 8 | 9 | 10 | 10 | 0.4721 (9) | 9.546* | 7.374* | 2.72* | 5.994* | 3.283* | 13.22* | 15.42* | 5.32* | 4.176* | 16.12* | - | - | - |
| 11 | `adam_curv_psi` | design_adam_curv (strict) | pass | **9** | 9 | 8 | 9 | 11 | 11 | 0.7138 (10) | 9.546* | 7.374* | 2.72* | 14.76* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 104.6* | - | - | 107.9 (9/10) |
| 12 | `pol_psig_k` | polar (broad) |  | **9** | 9 | 7 | 7 | 9 | 9 | 0.3981 (9) | 6.414* | 5.989* | 2.205* | 7.207* | 2.763* | 10.83* | 13.25* (6/10) | 4.742* | 3.209* | - | - | - | - |
| 13 | `acc_curv_rst` | accel (strict) |  | **9** | 9 | 8 | 8 | 9 | 9 | 0.48 (9) | 7.324* | 6.484* | 2.205* | 12.63* | 2.763* | 10.84* | 17.04* | 5.102* | 5.752* | - | - | - | - |
| 14 | `zp_soap_visit` | zoo_precond (strict) |  | **8** | 7 | 4 | 0 | 11 | 12 | 0.9172 (11) | 25 | 18.5 | 3.501* | 57.5* (9/10) | 4.502* | 27* | 30.5 | 5.5* | 5.5* | fail 0/10 | 6.506* | 6* | - |
| 15 | `smp_curv_pmax` | sampling (strict) |  | **8** | 8 | 7 | 8 | 9 | 9 | 0.5633 (8) | 9.546* | 6.776* | 2.72* | 14.76* | 3.281* | - | 20.78 | 5.591* | 4.576* | 104.6* | - | - | - |
| 16 | `hyb_grow2` | hybrid (other) |  | **8** | 7 | 7 | 5 | 9 | 10 | 0.7293 (9) | 13.12* | 7.463* | 3.729* | 47.94* | 3.674* | 16.86* | 21 | 6.321* | 5.937* | fail 0/10 | - | - | - |
| 17 | `zp_soapf_visit` | zoo_precond (strict) |  | **8** | 7 | 6 | 1 | 8 | 9 | 0.6836 (8) | fail 5/10 | 12* | 3.501* | 35* | 4.502* | 20* (9/10) | - | 5.5* | - | - | 6.506* | 5.501* | - |
| 18 | `tad_floor` | design_adam_diag (strict) | doubt | **7** | 7 | 2 | 1 | 10 | 13 | 0.7761 (10) | 4.013* | fail 0/10 | 7.501 | 17.5* | 4.502* | fail 0/10 | 18* | 19 (8/10) | 7.5 | fail 0/10 | 6.505* | 6.001* | 12* |
| 19 | `adam_visit` | design_adam_sparse (strict) | doubt | **7** | 7 | 5 | 4 | 9 | 13 | 0.8152 (9) | 17.5 (8/10) | 12* | 4.501 | fail 0/10 | 4* | fail 0/10 | fail 0/10 | 5* | 5.5* | fail 0/10 | 6.506* | 5.501* | 12.5* |
| 20 | `table_adam_fisher` | design_adam_matrix (strict) | pass | **7** | 7 | 5 | 4 | 7 | 10 | 0.5437 (7) | 11.8* | 7.08* | 2.562* | fail 0/10 | 2.575* | 8.72* | fail 0/10 | 4.692* | 5.911* | fail 0/10 | - | - | - |
| 21 | `sl_adam_ritz` | sparse_lowrank (broad) |  | **6** | 6 | 5 | 3 | 9 | 11 | 0.8838 (9) | 16 | 12.5* | 4.501 | fail 0/10 | 4* | - | 49 | 4.5* | 5* | fail 0/10 | 6.506* | 5.501* | - |
| 22 | `zm_tv_fc` | zoo_momentum (strict) |  | **6** | 6 | 3 | 2 | 7 | 11 | 0.8014 (7) | 17.5 (9/10) | 12.5* | 4.25* | fail 0/10 | 3.502* | fail 0/10 | fail 0/10 | 5* | 5.5* | fail 0/10 | - | 5.501* | - |
| 23 | `sl_adam_nys` | sparse_lowrank (strict) |  | **6** | 6 | 3 | 2 | 7 | 11 | 0.8473 (7) | 19.55 | 12.51* | 4.002* | fail 0/10 | 4.502* | fail 0/10 | fail 0/10 | 5.001* | 5.501* | fail 0/10 | - | 6.001* | - |
| 24 | `hyb_grow` | hybrid (other) |  | **5** | 5 | 4 | 4 | 9 | 10 | 0.9033 (9) | 11.94* | 5.966* | 3.938* | 75.86 | 3.968* | 20.63* | 23 | 15.88 | 9.225 | fail 0/10 | - | - | - |
| 25 | `am_fisher2` | design_adam_matrix (strict) |  | **5** | 5 | 4 | 4 | 6 | 6 | 0.6289 (5) | 6.809* | 6.544* | - | - | - | - | 22.32 | 6.589* | 3.634* | 32.55* | - | - | - |
| 26 | `av_lam` | design_adam_sparse (strict) |  | **3** | 3 | 2 | 2 | 3 | 3 | 0.7544 (3) | 6.008* | 12.51* | 4.251* | - | - | - | - | - | - | - | - | - | - |
| 27 | `fc_visit_aa` | freecurv (broad) |  | **2** | 2 | 1 | 1 | 3 | 3 | 1.019 (3) | 22 | 11* | - | - | - | - | - | - | - | - | 6.506* | - | - |
| 28 | `zv_vi` | zoo_vr (strict) |  | **2** | 2 | 1 | 1 | 2 | 2 | 0.894 (2) | 11.01* | 12* | - | - | - | - | - | - | - | - | - | - | - |
| 29 | `ad_bound` | design_adam_diag (strict) |  | **1** | 1 | 1 | 1 | 3 | 3 | 0.8223 (3) | 5.01* | 16.51 | 5.002 | - | - | - | - | - | - | - | - | - | - |

## Frontier: the best development figure on each dataset

| dataset | target | best development figure | method | methods below the target |
|---|---|---|---|---|
| mushrooms | 13.18 | 4.013 | `tad_floor` | 22: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, pol_psig_b9 ... |
| phishing | 12.54 | 5.966 | `hyb_grow` | 26: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, pol_psig_b9 ... |
| codrna | 4.501 | 2.205 | `pol_psig_k` | 22: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, pol_psig_b9 ... |
| shuttle | 74.61 | 5.994 | `ms_adam_one_v2` | 18: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, pol_psig_b9 ... |
| ijcnn1 | 5.502 | 2.575 | `table_adam_fisher` | 24: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, pol_psig_b9 ... |
| protein | 32.75 | 8.72 | `table_adam_fisher` | 17: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, pol_psig_b9, cc_curv_rows2 ... |
| w8a | 20.68 | 13.25 | `pol_psig_k` | 9: ms_adam_one_v2, mf_merge3, zm_mf_adan, pol_psig_b9, cc_curv_rows2, cc_curv_edge, pol_psig_k, acc_curv_rst ... |
| seismic | 10 | 4.5 | `sl_adam_ritz` | 23: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, pol_psig_b9 ... |
| connect4 | 7.085 | 3.209 | `pol_psig_k` | 22: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, pol_psig_b9 ... |
| sensorless | none reaches | 16.12 | `ms_adam_one_v2` | 13: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, pol_psig_b9 ... |
| rcv1 | 9.003 | 6.005 | `ms_adam_one_v2` | 13: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, zp_soap_visit ... |
| realsim | 8 | 5.501 | `ms_adam_one_v2` | 14: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, zp_soap_visit ... |
| mnist | 14 | 12 | `mf_merge3` | 9: ms_adam_one_v2, mf_merge3, zm_mf_adan, mf_merge2, mf_merge1, ms_adam_one, smp_visit_mix, tad_floor ... |

29 methods ranked. Every count above was computed on the datasets that were used to design the methods, by a number of tries that this table shows: it is not evidence on new data (protocol A4.5).
