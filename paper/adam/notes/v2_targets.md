# Second round: the figures to beat (stage A, development data since Amendment 4)

Printed on 23 Dec 2026 from the stored result files by `python3 adam/bench/headline.py table --lam main --group all`
(scaled track, `lam = 1/n`, `b = 128`, tuned track, ten reporting seeds 10 to 19; a method reaches with at least 6 of
10 seeds). Figures: median passes to the relative gap `1e-6`, matrix passes not added. Status: numerical. The same
command prints every method, the targets `1e-3` and `1e-9`, the selected configurations and the default track.

| dataset | n | d | K | best published | second published | best study baseline | `wcs_polar_strat` (round one) | best arm of round one |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 8124 | 112 | 2 | `saga_muon` 18.5 | `table_adam` 26.5 | `saga_muon_rr` 16.0 | 8.5 | `wcs_polar_sysq` 12.0 |
| phishing | 11055 | 68 | 2 | `sketchysaga_ssn` 17.0 | `sketchysaga_nys` 20.5 | `cov32_srg` 17.0 | 19.0 | `cs_saga` 15.0 |
| codrna | 59535 | 8 | 2 | `sketchysaga_nys` 4.5 | `sketchysaga_ssn` 4.5 | `cov32_srg` 6.0 | 12.0 | `cs_saga` 5.5 |
| shuttle | 43500 | 9 | 7 | `nus_saga` 75.0 | - | `cov32_nus_m2` 28.5 | 86.5 | `wcs_polar_sysq` 72.5 (8/10) |
| ijcnn1 | 49990 | 22 | 2 | `sketchysaga_ssn` 5.5 | `sketchysaga_nys` 6.5 | `cov32_srg` 6.5 | 10.0 | `cs_saga` 6.0 |
| protein | 17766 | 356 | 3 | `cov_saga` 47.0 (7/10) | `newton_cg_sub` 76.7 | - | fails (0/10) | all fail |
| w8a | 49749 | 300 | 2 | `table_adam` 98.5 (6/10) | - | `table_adam_white` 100.0 (6/10) | fails (0/10) | all fail |
| seismic | 78823 | 50 | 3 | `sketchysaga_ssn` 10.0 | `sketchysaga_nys` 12.0 | `cov32_srg` 15.0 | 16.0 | `wcs_linear_strat` 13.5 |
| connect4 | 67557 | 126 | 3 | `cov_saga` 10.0 | `cov_saga_box2` 10.0 | `cov32_srg` 9.0 | 10.5 | `cs_saga` 8.0 |
| sensorless | 58509 | 48 | 11 | none reaches | - | - | fails (0/10) | all fail |
| rcv1 (sparse) | 20242 | 47236 | 2 | `sketchysaga_nys` 9.0 | `sag_ls` 13.0 | `saga_muon_rr` 10.0 | does not run (sparse data) | - |
| realsim (sparse) | 72309 | 20958 | 2 | `sketchysaga_nys` 8.0 | `sag_ls` 13.0 | `saga_muon_rr` 10.0 | does not run (sparse data) | - |
| news20 (sparse) | 15935 | 62061 | 20 | incomplete (4 of 21 cells) | - | - | does not run (sparse data) | - |
| mnist | 60000 | 784 | 10 | `sketchysaga_ssn` 14.0 | `cov_saga` 18.5 | `cov32_srg` 15.0 | 10.0 | `wcs_polar_sysq` 12.0 |

news20 (sparse, n = 15935, d = 62061, K = 20): 4 of 21 cells exist; three methods ran out of the two-hour limit of a job
during their tuning. It counts as "not better" unless both sides are run (Amendment 4, A4.3).

Round one is better than the best published method on mushrooms and MNIST only. With the best arm or study baseline
of each dataset (which is not one method) the count would be 5: mushrooms, MNIST, phishing, connect4, shuttle.
The goal of the second round (A4.3) is one method that is better on at least 8 of the 14 datasets, matrix passes added.
