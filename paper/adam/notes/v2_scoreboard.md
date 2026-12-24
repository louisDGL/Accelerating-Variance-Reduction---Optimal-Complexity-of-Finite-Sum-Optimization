# Scoreboard of the second round, lam = main (development results, protocol A4.2)

Written 25 Dec 2026, 00:54 by `adam/tools/scoreboard.py` from the evaluator's own runs of the registered procedure (tuning on seeds 0 and 1, then the ten reporting seeds). A figure is the median over the ten seeds of passes + matrix passes to a relative gap of 1e-6; `(k/10)` when not every seed reaches; `fail k/10` when fewer than six do; `-` when the cell was not run; `*` when the figure is strictly below the target. 13 datasets are counted (news20 not counted: published cells lack). The goal of the round is at least 8.

## Targets (best published method; `added` = a published method added during the round, counted with its matrix passes)

| mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.5 (bp_dcd_lr, added) | 7 (bp_nim_b1, added) | 4 (bp_nim, added) | 74.61 (bp_ssn_bns, added) | 4 (bp_nim, added) | 16 (bp_nim_sgd, added) | 12 (bp_nim_pub, added) | 10 (sketchysaga_ssn) | 6.085 (bp_ssn_unit_c20, added) | none reaches | 5.5 (bp_dcd_lr, added) | 5.5 (bp_dcd_lr, added) | 14 (sketchysaga_ssn) |

Added published baselines measured in this tree: bp_dcd_lr, bp_dcd_me, bp_dss_ncg, bp_mbsdca, bp_nim, bp_nim_b1, bp_nim_pub, bp_nim_sgd, bp_nim_step, bp_ssn_bns, bp_ssn_bns_c20, bp_ssn_uniform, bp_ssn_unit, bp_ssn_unit_c20, bp_tron, fc_slbfgs, newton_exact, sf_dog, sf_prodigy, sf_sfadam, zm_adabelief, zm_adan, zm_adan2, zm_ademamix, zm_adopt, zm_adopt_clip, zm_amsgrad, zm_lion, zm_nadam, zp_adahessian, zp_shampoo, zp_soap, zp_sophia, zv_mars, zv_vradam, zv_vradam_sr.

## Ranking

Columns: better = datasets strictly below the target; +base = the same against published methods and study baselines together; 1e-9 = the same at a gap of 1e-9; dflt = default rule of the method against the tuned published best; reach = datasets reached; ratio = geometric mean of figure/target over the datasets where both reach (below 1 is better; it says how far a method is where the count does not move).

Column rules: the auditor's reading of the method against the rules of the protocol (pass, doubt, fail; empty = not read yet; reasons in paper/adam/notes/v2_audit.md).

| # | method | lineage (label) | rules | better | +base | 1e-9 | dflt | reach | run | ratio | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `ct_adam` | meancurv (strict) |  | **13** | 13 | 12 | 13 | 13 | 13 | 0.4936 (12) | 3.766* | 3.773* | 1.877* | 4.997* | 2.495* | 9.995* | 6.239* | 4.405* | 4.723* | 9.5* | 4.502* | 3.501* | 7.001* |
| 2 | `sd_lean` | sparse_dual (strict) |  | **11** | 11 | 10 | 11 | 13 | 13 | 0.597 (12) | 5.754 | 5.398* | 2.549* | 4.664* | 2.556* | 8.368* | 13.15 (9/10) | 5.197* | 4.266* | 11.95* (9/10) | 5* | 4.501* | 9* |
| 3 | `th_log2` | thinned (strict) |  | **11** | 11 | 8 | 7 | 13 | 13 | 0.6772 (12) | 8.043 | 7.352 | 2.516* | 5.723* | 3.051* | 11.57* | 10.59* (9/10) | 6.306* | 5.273* | 13.1* | 5.003* | 4.001* | 10* |
| 4 | `sd_rho` | sparse_dual (strict) |  | **11** | 11 | 9 | 11 | 13 | 13 | 0.6794 (12) | 6.405 | 6.779* | 2.72* | 4.938* | 3.283* | 10.05* | 19.2 | 5.306* | 5.544* | 13.21* | 5* | 4.501* | 9* |
| 5 | `sd_zero` | sparse_dual (strict) |  | **11** | 11 | 7 | 11 | 13 | 13 | 0.7372 (12) | 11.19 | 6.787* | 3.755* | 5.989* | 3.802* | 10.04* | 17.58 | 4.819* | 5.241* | 14.37* | 5* | 4.501* | 9* |
| 6 | `pol_mf3_fl` | polar (broad) | pass | **10** | 10 | 6 | 6 | 13 | 13 | 0.6442 (12) | 6.414 | 5.989* | 2.205* | 4.154* | 3.282* | 10.83* | 11.13* | 4.288* | 4.184* | 8.627* | 6.506 | 5.501 | 13* |
| 7 | `th_log` | thinned (strict) |  | **10** | 10 | 6 | 6 | 12 | 12 | 0.8601 (11) | 45.99 (8/10) | 7.352 | - | 12.88* | 3.051* | 11.57* | 10.59* | 6.306* | 5.273* (9/10) | 13.1* | 5.003* | 4.001* | 10* |
| 8 | `al_1` | integ_large (strict) |  | **10** | 10 | 10 | 8 | 10 | 10 | 0.4929 (9) | 5.278* | 4.536* | 2.674* | 4.033* | 2.645* | 6.833* | 11.14* | 5.274* | 3.364* | 8.514* | - | - | - |
| 9 | `pol_mf3_psig` | polar (broad) |  | **9** | 9 | 6 | 6 | 13 | 13 | 0.6443 (12) | 6.414 | 5.989* | 2.205* | 4.154* (8/10) | 2.763* | 10.83* | 13.25 (6/10) | 4.288* | 4.184* | 8.627* | 6.506 | 5.501 | 13* |
| 10 | `mf_merge5` | merge_free (broad) | pass | **9** | 9 | 7 | 7 | 13 | 13 | 0.6995 (12) | 6.421 | 6.781* | 2.72* | 4.687* | 3.022* | 13.24* | 15.41 | 5.073* | 4.188* | 12.07* | 6.506 | 5.501 | 12* |
| 11 | `acc_ms_gate` | accel (strict) | pass | **9** | 9 | 8 | 8 | 13 | 13 | 0.7068 (12) | 7.324 | 6.484* | 2.205* | 5.992* | 2.763* | 10.84* | 17.04 (9/10) | 5.305* | 5.253* | 14.39* | 6.005 | 5.501 | 12* |
| 12 | `am_fisher2` | design_adam_matrix (strict) |  | **9** | 9 | 8 | 5 | 11 | 11 | 0.7568 (10) | 6.809 | 6.544* | 2.561* | 21.77* (9/10) | 2.567* | 10.33* | 22.32 | 6.589* | 3.634* | 32.55* | - | - | 13.15* |
| 13 | `am_fisher4` | design_adam_matrix (strict) | pass | **8** | 8 | 8 | 5 | 13 | 13 | 0.6653 (12) | 6.31 | 7.08 | 2.562* | 5.563* | 2.575* | 9.803* | 21.28 | 5.573* | 3.104* | 28.7* | 6 | 5.501 | 8.762* |
| 14 | `zm_m3_xg` | zoo_momentum (strict) | pass | **8** | 8 | 7 | 7 | 13 | 13 | 0.7412 (12) | 8.259 | 7.367 | 2.72* | 7.032* | 2.762* | 13.22* | 16.5 | 5.316* | 3.905* | 14.37* | 6.506 | 5.501 | 12* |
| 15 | `mf_merge4` | merge_free (strict) | pass | **8** | 8 | 7 | 7 | 13 | 13 | 0.7431 (12) | 9.546 | 7.373 | 2.72* | 4.936* | 3.283* | 13.22* | 16.5 | 5.316* | 4.176* | 13.2* | 6.506 | 5.501 | 12* |
| 16 | `ms_adam_one_v2` | merge_strict (strict) | pass | **8** | 8 | 7 | 7 | 13 | 13 | 0.7461 (12) | 9.546 | 7.374 | 2.72* | 5.994* | 3.283* | 13.22* | 15.42 | 5.32* | 4.176* | 16.12* | 6.005 | 5.501 | 12* |
| 17 | `mf_merge3` | merge_free (strict) | pass | **8** | 8 | 7 | 7 | 13 | 13 | 0.751 (12) | 9.546 | 7.374 | 2.72* | 5.994* | 3.283* | 13.22* | 15.42 | 5.32* | 4.176* | 16.12* | 6.506 | 5.501 | 12* |
| 18 | `zm_mf_xg` | zoo_momentum (strict) |  | **8** | 8 | 7 | 7 | 13 | 13 | 0.781 (12) | 8.259 | 7.367 | 2.72* | 10.69* | 2.762* | 13.22* | 16.5 | 5.591* | 4.576* | 89.71* | 6.506 | 5.501 | 12* |
| 19 | `zm_mf_adan` | zoo_momentum (broad) | pass | **8** | 8 | 6 | 7 | 13 | 13 | 0.7939 (12) | 9.605 | 7.365 | 2.72* | 11.18* | 2.763* | 13.23* | 16.5 | 5.591* | 4.576* | 118.1* | 6.506 | 5.501 | 12* |
| 20 | `mf_merge2` | merge_free (strict) | pass | **8** | 8 | 7 | 7 | 13 | 13 | 0.8118 (12) | 9.546 | 7.374 | 2.72* | 9.825* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 82.82* (9/10) | 6.506 | 5.501 | 12* |
| 21 | `mf_merge1` | merge_free (strict) | pass | **8** | 8 | 7 | 7 | 13 | 13 | 0.8399 (12) | 9.546 | 7.374 | 2.72* | 14.76* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 104.6* | 6.506 | 5.501 | 12* |
| 22 | `ms_adam_one` | merge_strict (strict) | pass | **8** | 8 | 7 | 7 | 13 | 13 | 0.8399 (12) | 9.546 | 7.374 | 2.72* | 14.76* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 104.6* | 6.005 | 5.501 | 13* |
| 23 | `ms_adam_one_v3` | merge_strict (strict) | pass | **8** | 8 | 7 | 7 | 13 | 13 | 0.921 (12) | 55.32 (7/10) | 7.961 | 2.72* | 11.24* | 3.283* | 13.23* | 16.49 | 5.323* | 4.164* | 16.68* | 6.005 | 5.501 | 12* |
| 24 | `pol_psig_k` | polar (broad) | doubt | **8** | 8 | 5 | 5 | 11 | 11 | 0.6671 (10) | 6.414 | 5.989* | 2.205* | 7.207* | 2.763* | 10.83* | 13.25 (6/10) | 4.742* | 3.209* | 18.21* | - | - | 35.67 |
| 25 | `hyb_switch` | hybrid (other) |  | **8** | 8 | 7 | 6 | 11 | 11 | 0.7938 (10) | 14.81 | 9.988 | 2.72* | 10.26* | 3.282* | 13.23* | 15.69 | 5.591* | 4.576* | 93.46* | - | - | 10.38* |
| 26 | `acc_curv_rst` | accel (strict) | pass | **8** | 8 | 6 | 7 | 11 | 11 | 0.8284 (10) | 7.324 | 6.484* | 2.205* | 12.63* | 2.763* | 10.84* | 17.04 | 5.102* | 5.752* | 139* | - | - | 57.83 |
| 27 | `smp_curv_pmax` | sampling (strict) |  | **8** | 8 | 6 | 7 | 11 | 11 | 0.9118 (10) | 9.546 | 6.776* | 2.72* | 14.76* | 3.281* | 12.54* | 20.78 | 5.591* | 4.576* | 104.6* | - | - | 52.54 |
| 28 | `ac_half` | design_adam_curv (strict) | pass | **7** | 7 | 3 | 5 | 13 | 13 | 0.8139 (12) | 9.963 | 8.552 | 2.722* | 6.77* | 3.542* | 20.46 | 16.5 | 5.313* | 4.169* | 13.78* | 6.005 | 5.501 | 14* |
| 29 | `zm_one_xgd` | zoo_momentum (strict) |  | **7** | 7 | 7 | 6 | 12 | 12 | 0.7367 (11) | 9.546 | 7.374 | 2.72* | 5.994* | 3.283* | 13.22* | 15.42 | 5.32* | 4.176* | 16.12* | 6.005 | 5.501 | - |
| 30 | `pol_psig_b9` | polar (broad) | doubt | **7** | 7 | 4 | 2 | 11 | 11 | 0.7462 (10) | 7.646 | 8.247 (6/10) | 2.205* (9/10) | 6.946* | 2.763* | 13.23* | 15.41 | 5.231* | 3.724* | 18.21* | - | - | 37.96 |
| 31 | `smp_curv_vis` | sampling (strict) |  | **7** | 7 | 5 | 6 | 11 | 11 | 0.8151 (10) | 9.545 | 7.371 | 2.72* | 12.14* | 3.802* | 11.83* | 13.25 | 5.592* | 4.577* | 104.7* | - | - | 27.49 |
| 32 | `cc_curv_rows2` | cheapcurv (strict) | pass | **7** | 7 | 7 | 6 | 11 | 11 | 0.8272 (10) | 9.546 | 7.374 | 2.72* | 5.994* | 3.283* | 9.161* | 18.56 | 5.32* | 3.358* | 17.76* | - | - | 98.55 |
| 33 | `cc_curv_edge` | cheapcurv (strict) | pass | **7** | 7 | 7 | 6 | 11 | 11 | 0.8687 (10) | 9.546 | 7.374 | 2.72* | 5.994* | 3.283* | 13.22* | 15.42 | 5.32* | 4.176* | 16.12* | - | - | 107.9 (9/10) |
| 34 | `ad_bound` | design_adam_diag (strict) |  | **7** | 7 | 1 | 1 | 11 | 13 | 0.9115 (11) | 5.01* | 16.51 | 5.002 | 17* | 3.502* | fail 0/10 | 17 | 8.5* | 4.002* | fail 0/10 | 6.004 | 5* | 12* |
| 35 | `adam_curv_psi` | design_adam_curv (strict) | pass | **7** | 7 | 7 | 6 | 11 | 11 | 0.9934 (10) | 9.546 | 7.374 | 2.72* | 14.76* | 3.283* | 13.22* | 20.78 | 5.591* | 4.576* | 104.6* | - | - | 107.9 (9/10) |
| 36 | `msi_half_v2` | merge_simple (strict) | doubt | **6** | 6 | 4 | 3 | 13 | 13 | 0.8896 (12) | 15.58 (7/10) | 10.04 | 3.518* | 6.994* | 4.057 | 19.84 | 17.04 (9/10) | 5.267* | 5.816* | 15.52* | 6 | 5.501 | 10.47* |
| 37 | `msi_half_noimp` | merge_simple (strict) |  | **6** | 5 | 2 | 1 | 12 | 13 | 1.045 (12) | 12.35 | 10.8 | 3.755* | 37.07* | 3.803* | 19.84 | 26.15 (9/10) | 4.831* | 4.736* | fail 0/10 | 6 | 5.501 | 14* |
| 38 | `hyb_switch2` | hybrid (other) |  | **6** | 6 | 3 | 5 | 9 | 9 | 0.9433 (8) | 13.05 | 7.372 | 2.72* | - | 3.282* | 13.23* | 15.52 | 5.591* | 4.576* | 86.04* | - | - | - |
| 39 | `table_adam_fisher` | design_adam_matrix (strict) | pass | **6** | 6 | 4 | 3 | 8 | 11 | 0.7876 (8) | 11.8 | 7.08 | 2.562* | fail 0/10 | 2.575* | 8.72* | fail 0/10 | 4.692* | 5.911* | fail 0/10 | - | - | 9.325* |
| 40 | `at_table1` | integ_one (strict) |  | **6** | 6 | 6 | 6 | 6 | 6 | 0.6806 (6) | 4.315* | 3.546* | 2.876* | - | 3.432* | 10.48* | 7.427* | - | - | - | - | - | - |
| 41 | `msi_half_b0` | merge_simple (broad) |  | **5** | 5 | 3 | 4 | 13 | 13 | 0.8959 (12) | 11.19 | 8.549 | 3.755* | 6.281* | 4.323 | 18.9 | 15.96 | 5.326* | 5.823* | 13.21* | 5.506 | 5.501 | 22 |
| 42 | `zv_vi` | zoo_vr (strict) |  | **5** | 5 | 2 | 2 | 12 | 13 | 0.9436 (11) | 11.01 | 12 | 4.501 | 15.5* | 4 | fail 0/10 | 20 (9/10) | 6.501* | 3.5* | 56* | 6.506 | 5.501 | 12.5* |
| 43 | `smp_visit_mix` | sampling (strict) | doubt | **5** | 5 | 2 | 2 | 12 | 13 | 1.025 (11) | 13.01 | 12.5 | 4.002 | 14* | 4.001 | fail 0/10 | 48 | 5.501* | 4.501* | 69* | 6.506 | 5.501 | 12* |
| 44 | `zp_soapd_visit` | zoo_precond (strict) |  | **5** | 4 | 3 | 0 | 12 | 13 | 1.091 (12) | 11.5 (8/10) | 10 (9/10) | 3.501* | 44.5* | 4.502 | 21 (9/10) | 34 | 6.5* | 5* | fail 0/10 | 7 | 5.501 | 9* |
| 45 | `zp_soap_visit` | zoo_precond (strict) |  | **5** | 4 | 1 | 0 | 12 | 13 | 1.261 (12) | 25 | 18.5 | 3.501* | 57.5* (9/10) | 4.502 | 27 | 30.5 | 5.5* | 5.5* | fail 0/10 | 6.506 | 6 | 9* |
| 46 | `zp_soapf_visit` | zoo_precond (strict) |  | **5** | 4 | 2 | 0 | 11 | 13 | 0.9792 (11) | fail 5/10 | 12 | 3.501* | 35* | 4.502 | 20 (9/10) | 30 | 5.5* | 5.25* | fail 0/10 | 6.506 | 5.501 | 8* |
| 47 | `hyb_grow2` | hybrid (other) |  | **5** | 4 | 5 | 1 | 10 | 11 | 1.06 (10) | 13.12 | 7.463 | 3.729* | 47.94* | 3.674* | 16.86 | 21 | 6.321* | 5.937* | fail 0/10 | - | - | 15.75 |
| 48 | `msi_half` | merge_simple (strict) |  | **4** | 4 | 2 | 3 | 12 | 13 | 0.9046 (12) | 12.32 (9/10) | 10.81 | 3.755* | 6.535* | 4.324 | 19.84 | 17.04 (9/10) | 5.324* | 5.816* | fail 4/10 | 6 | 5.501 | 14 |
| 49 | `zp_soapi_visit` | zoo_precond (strict) |  | **4** | 4 | 3 | 0 | 11 | 11 | 0.928 (11) | 6.011 (9/10) | 8.008 | 3.501* | 14* (9/10) | 4.002 | 20 | 25 | 6* | 4.501* | - | 8.004 | 7 | - |
| 50 | `ad_gatev` | design_adam_diag (strict) |  | **4** | 4 | 1 | 1 | 11 | 13 | 1.194 (11) | 4.008* | 44.01 | 8.001 | 17* | 3.751* | fail 0/10 | 16.5 | 23.5 | 7.251 | fail 0/10 | 6.003 | 6.001 | 11* |
| 51 | `zv_vic` | zoo_vr (strict) |  | **4** | 4 | 1 | 1 | 10 | 11 | 0.8468 (9) | 11.01 | 12 | 4 | 11* | 4 | fail 0/10 | - | 6.501* | 3.5* | 56* | 6.506 | 5.501 | - |
| 52 | `av_lam` | design_adam_sparse (strict) |  | **4** | 4 | 0 | 0 | 9 | 13 | 1.019 (9) | 6.008 | 12.51 | 4.251 | fail 0/10 | 3.001* | fail 0/10 | fail 0/10 | 7.251* | 5.001* | fail 0/10 | 6.003 | 5.001* | 18 |
| 53 | `zm_tv_fc` | zoo_momentum (strict) |  | **4** | 4 | 1 | 1 | 9 | 13 | 1.108 (9) | 17.5 (9/10) | 12.5 | 4.25 | fail 0/10 | 3.502* | fail 0/10 | fail 0/10 | 5* | 5.5* | fail 0/10 | 6.506 | 5.501 | 12.5* |
| 54 | `sf_visit_auto` | stepfree (strict) |  | **4** | 4 | 0 | 2 | 9 | 13 | 1.207 (9) | 19 | 15 | 5.002 | fail 0/10 | 3.502* | fail 0/10 | fail 0/10 | 6* | 5.751* | fail 0/10 | 6.506 | 5.501 | 14* |
| 55 | `sd_gate_all` | sparse_dual (strict) |  | **4** | 4 | 4 | 4 | 6 | 6 | 0.8706 (5) | 6.178 | 6.486* | 2.462* | - | - | 9.397* | 15.95 | - | - | 12.63* (9/10) | - | - | - |
| 56 | `sl_adam_ritz` | sparse_lowrank (broad) |  | **3** | 3 | 1 | 1 | 11 | 13 | 1.255 (11) | 16 | 12.5 | 4.501 | fail 0/10 | 4 | 26 | 49 | 4.5* | 5* | fail 0/10 | 6.506 | 5.501 | 10* |
| 57 | `fc_visit_aa` | freecurv (broad) |  | **3** | 3 | 1 | 2 | 11 | 13 | 1.393 (11) | 22 | 11 | 4.501 | fail 0/10 | 4 | 45 | 48.5 | 5* | 5.5* | fail 0/10 | 6.506 | 5.501 | 12.5* |
| 58 | `acc_visit_anchor` | accel (strict) |  | **3** | 3 | 0 | 1 | 11 | 13 | 1.52 (11) | 34 | 10.5 | 4.501 | fail 0/10 | 4 | 56.5 | 71 (8/10) | 5* | 5.5* | fail 0/10 | 6.506 | 5.501 | 12* |
| 59 | `tad_floor` | design_adam_diag (strict) | doubt | **3** | 3 | 1 | 0 | 10 | 13 | 1.034 (10) | 4.013* | fail 0/10 | 7.501 | 17.5* | 4.502 | fail 0/10 | 18 | 19 (8/10) | 7.5 | fail 0/10 | 6.505 | 6.001 | 12* |
| 60 | `adam_visit` | design_adam_sparse (strict) | doubt | **3** | 3 | 1 | 1 | 9 | 13 | 1.127 (9) | 17.5 (8/10) | 12 | 4.501 | fail 0/10 | 4 | fail 0/10 | fail 0/10 | 5* | 5.5* | fail 0/10 | 6.506 | 5.501 | 12.5* |
| 61 | `sl_adam_nys` | sparse_lowrank (strict) |  | **3** | 3 | 1 | 2 | 9 | 13 | 1.162 (9) | 19.55 | 12.51 | 4.002 | fail 0/10 | 4.502 | fail 0/10 | fail 0/10 | 5.001* | 5.501* | fail 0/10 | 7.003 | 6.001 | 12* |
| 62 | `hyb_grow` | hybrid (other) |  | **3** | 3 | 1 | 1 | 9 | 10 | 1.304 (9) | 11.94 | 5.966* | 3.938* | 75.86 | 3.968* | 20.63 | 23 | 15.88 | 9.225 | fail 0/10 | - | - | - |
| 63 | `sd_gate` | sparse_dual (strict) |  | **3** | 3 | 3 | 3 | 3 | 3 | 0.782 (3) | - | - | - | - | - | - | - | - | - | - | 5* | 4.501* | 9* |
| 64 | `zp_visit_norot` | zoo_precond (strict) |  | **2** | 1 | 0 | 0 | 9 | 11 | 1.545 (9) | 24 | 51.5 | 5 | 47.5* | 4.502 | fail 0/10 | fail 0/10 | 15 | 5.5* | - | 6.506 | 6 | - |
| 65 | `sn_table3` | smalln (strict) |  | **2** | 2 | 3 | 2 | 3 | 3 | 0.9462 (3) | 8.393 | 6.237* | - | - | - | 9.969* | - | - | - | - | - | - | - |

## Frontier: the best development figure on each dataset

| dataset | target | best development figure | method | methods below the target |
|---|---|---|---|---|
| mushrooms | 5.5 | 3.766 | `ct_adam` | 6: ct_adam, al_1, ad_bound, at_table1, ad_gatev, tad_floor |
| phishing | 7 | 3.546 | `at_table1` | 17: ct_adam, sd_lean, sd_rho, sd_zero, pol_mf3_fl, al_1, pol_mf3_psig, mf_merge5 ... |
| codrna | 4 | 1.877 | `ct_adam` | 47: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, pol_mf3_fl, al_1, pol_mf3_psig ... |
| shuttle | 74.61 | 4.033 | `al_1` | 50: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, pol_mf3_fl, th_log, al_1 ... |
| ijcnn1 | 4 | 2.495 | `ct_adam` | 45: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, pol_mf3_fl, th_log, al_1 ... |
| protein | 16 | 6.833 | `al_1` | 38: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, pol_mf3_fl, th_log, al_1 ... |
| w8a | 12 | 6.239 | `ct_adam` | 6: ct_adam, th_log2, pol_mf3_fl, th_log, al_1, at_table1 |
| seismic | 10 | 4.288 | `pol_mf3_fl` | 57: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, pol_mf3_fl, th_log, al_1 ... |
| connect4 | 6.085 | 3.104 | `am_fisher4` | 58: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, pol_mf3_fl, th_log, al_1 ... |
| sensorless | none reaches | 8.514 | `al_1` | 41: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, pol_mf3_fl, th_log, al_1 ... |
| rcv1 | 5.5 | 4.502 | `ct_adam` | 7: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, th_log, sd_gate |
| realsim | 5.5 | 3.501 | `ct_adam` | 9: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, th_log, ad_bound, av_lam ... |
| mnist | 14 | 7.001 | `ct_adam` | 43: ct_adam, sd_lean, th_log2, sd_rho, sd_zero, pol_mf3_fl, th_log, pol_mf3_psig ... |

65 methods ranked. Every count above was computed on the datasets that were used to design the methods, by a number of tries that this table shows: it is not evidence on new data (protocol A4.5).
