# Scoreboard of the second round, lam = ill (development results, protocol A4.2)

Written 23 Dec 2026, 23:17 by `adam/tools/scoreboard.py` from the evaluator's own runs of the registered procedure (tuning on seeds 0 and 1, then the ten reporting seeds). A figure is the median over the ten seeds of passes + matrix passes to a relative gap of 1e-6; `(k/10)` when not every seed reaches; `fail k/10` when fewer than six do; `-` when the cell was not run; `*` when the figure is strictly below the target. 9 datasets are counted (connect4, rcv1, realsim, news20 not counted: published cells lack). The goal of the round is at least 8.

## Targets (best published method; `added` = a published method added during the round, counted with its matrix passes)

| mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | sensl |
|---|---|---|---|---|---|---|---|---|
| 20 (lbfgs) | 20 (table_adam) | 4.501 (sketchysaga_nys) | none reaches | 5.502 (sketchysaga_ssn) | none reaches | none reaches | 11 (sketchysaga_ssn) | none reaches |

Added published baselines measured in this tree: bp_ssn_bns, bp_ssn_bns_c20, bp_ssn_uniform, fc_slbfgs, newton_exact, sf_dog, sf_prodigy, sf_sfadam, zm_adabelief, zm_adan, zm_ademamix, zm_adopt, zm_amsgrad, zm_lion, zm_nadam, zp_adahessian, zp_shampoo, zp_soap, zp_sophia, zv_mars, zv_vradam, zv_vradam_sr.

## Ranking

Columns: better = datasets strictly below the target; +base = the same against published methods and study baselines together; 1e-9 = the same at a gap of 1e-9; dflt = default rule of the method against the tuned published best; reach = datasets reached; ratio = geometric mean of figure/target over the datasets where both reach (below 1 is better; it says how far a method is where the count does not move).

Column rules: the auditor's reading of the method against the rules of the protocol (pass, doubt, fail; empty = not read yet; reasons in paper/adam/notes/v2_audit.md).

| # | method | lineage (label) | rules | better | +base | 1e-9 | dflt | reach | run | ratio | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | sensl |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `mf_merge3` | merge_free (strict) |  | **2** | 2 | 2 | 1 | 2 | 2 | 0.5557 (2) | 13.51* | 9.143* | - | - | - | - | - | - | - |
| 2 | `zm_mf_adan` | zoo_momentum (broad) |  | **2** | 2 | 2 | 1 | 2 | 2 | 0.5809 (2) | 14.77* | 9.136* | - | - | - | - | - | - | - |

## Frontier: the best development figure on each dataset

| dataset | target | best development figure | method | methods below the target |
|---|---|---|---|---|
| mushrooms | 20 | 13.51 | `mf_merge3` | 2: mf_merge3, zm_mf_adan |
| phishing | 20 | 9.136 | `zm_mf_adan` | 2: mf_merge3, zm_mf_adan |
| codrna | 4.501 | - | - | 0:  |
| shuttle | none reaches | - | - | 0:  |
| ijcnn1 | 5.502 | - | - | 0:  |
| protein | none reaches | - | - | 0:  |
| w8a | none reaches | - | - | 0:  |
| seismic | 11 | - | - | 0:  |
| sensorless | none reaches | - | - | 0:  |

2 methods ranked. Every count above was computed on the datasets that were used to design the methods, by a number of tries that this table shows: it is not evidence on new data (protocol A4.5).
