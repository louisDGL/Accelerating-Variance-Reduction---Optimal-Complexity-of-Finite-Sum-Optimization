# scikit-learn's sag and saga as methods to beat (protocol, A3.1)

## Overview

- Run on every dataset of stage A (lam main, 13 counted datasets and news20) and stage B (lam ill, 12 counted datasets
  and news20), ten seeds (`random_state` 10 to 19), 100 epochs at most, targets 1e-3, 1e-6 and 1e-9. Complete.
- **At 1e-6 and 1e-9 scikit-learn lowers no figure**: on every counted dataset the best published method needs fewer
  passes, or scikit-learn does not reach the target.
- **At 1e-3 it lowers the best published figure on four cells**: connect4 (main and ill), phishing (ill), realsim (ill).
- **It is never at or below `ct_adam`**, on any dataset, ridge and target where it reaches (numerical, development
  results).
- It does not reach even 1e-3 on shuttle, w8a, sensorless and news20, at either ridge. A likely reason (heuristic, not
  tested): its step is set by the largest squared row norm, which is 367 times the mean one on shuttle, 200 times on w8a
  and 798 times on news20, against 3.4 times on mnist (not computed for sensorless).

## Which script, and what was checked

`adam/bench/sklearn_ref.py` is now the later draft (`sklearn_ref_new.py`), which contained all of the earlier file, with
its search over `max_iter` replaced. The earlier file had one seed, a coarse grid and no command `epochs`.

1. Same minimizer (`check`, 400 rows of digits, 10 classes and 2 classes, solvers lbfgs and newton-cg): F at
   scikit-learn's solution minus the minimum is at most 1.1e-13; with newton-cg the relative distance to the minimizer is
   at most 4.1e-11. The ratio of the two objectives is the expected constant (1, or 2 for the binary parametrization).
2. Same problem: data, feature scaling, lam and reference value all come from `core.load_problem`, so mnist has its own
   setting (pixels/255, lam = 1e-4, no scaling; one setting, run once). C = 1/(n lam), or 2/(n lam) for the binary loss.
   The gap is the harness's own, rounded in the same way.
3. One epoch is one pass (read in the source of scikit-learn 1.6.1): n updates of one sample each, drawn with
   replacement, and no pass to fill the gradient table.
4. No monotonicity assumption. The draft doubled and bisected `max_iter`, then scanned down. The gap is not monotone:
   among the runs stored before the last cell (news20, ill), the draft's rule gives a later epoch, or none, for 15 of
   2400 pairs (run, target), all with sag (codrna ill, connect4 at both ridges, rcv1 ill); for 349 pairs it would have
   needed epochs that were not run, so they are not compared. The script now reads the gap after every epoch of one fit:
   the compiled loop is called one epoch at a time inside `LogisticRegression.fit`, with the same sampler and memories.
   An ordinary fit with `max_iter` = m gives the same coefficients bit for bit: for every m from 1 to 8 on phishing,
   mushrooms and pendigits (seed 10), and at one epoch for seed 10 of every dataset, ridge, loss and solver.
5. The 32 sag and saga gaps of the earlier phishing file (seed 10) are reproduced.

## Results

Median over ten seeds of the epochs (= passes) to the target, a failure counted as infinite; "-" = fewer than six
seeds reach; in brackets, the seeds that reach. `bin-` = binary loss, the other parametrization of the same two-class
problem. "Best scikit-learn" is the smallest median of the two or four variants, a choice in favour of scikit-learn.
"Best published so far" and `ct_adam` at 1e-6 and 1e-9 are those of `adam/tools/count.py`; at 1e-3, which that tool does
not print, they are computed from the same stored cells with the same rule. They were read on 25 Dec 2026 at about 00:30,
while added published methods were still being run (stage B above all): they can still go down. `*` = strictly below the
best published method, as `count.py` marks it (not marked at 1e-3).

| dataset | ridge | target | best scikit-learn | median epochs of each solver (seeds reaching) | best published so far | `ct_adam` | reading |
|---|---|---|---|---|---|---|---|
| mushrooms | main | 0.001 | 45.5 (sag) | sag 45.5 (10); saga 100.0 (6); bin-sag 97.0 (10); bin-saga - (0) | 1.5 (bp_dcd_lr (added)) | 1.79 | - |
| mushrooms | main | 1e-06 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 5.5 (bp_dcd_lr (added)) | 3.766* | - |
| mushrooms | main | 1e-09 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 12 (bp_nim_sgd (added)) | 5.162* | - |
| phishing | main | 0.001 | 4 (saga) | sag 11.5 (10); saga 4.0 (10); bin-sag 7.0 (10); bin-saga 4.0 (10) | 3 (bp_nim_b1 (added)) | 1.896 | - |
| phishing | main | 1e-06 | 22 (saga) | sag 43.0 (10); saga 22.0 (10); bin-sag 46.5 (10); bin-saga 54.0 (10) | 7 (bp_nim_b1 (added)) | 3.773* | - |
| phishing | main | 1e-09 | 63 (sag) | sag 63.0 (10); saga 68.0 (10); bin-sag 90.5 (9); bin-saga - (0) | 8 (bp_nim_b1 (added)) | 4.968* | - |
| codrna | main | 0.001 | 3 (saga) | sag 6.0 (10); saga 3.0 (10); bin-sag 6.0 (10); bin-saga 3.0 (10) | 1.5 (sketchysaga_ssn) | 1.875 | - |
| codrna | main | 1e-06 | 8.5 (bin-saga) | sag 18.0 (10); saga 10.0 (10); bin-sag 14.0 (10); bin-saga 8.5 (10) | 4 (bp_nim (added)) | 1.877* | - |
| codrna | main | 1e-09 | 15 (bin-saga) | sag 30.0 (10); saga 17.0 (10); bin-sag 24.0 (10); bin-saga 15.0 (10) | 5 (bp_nim_b1 (added)) | 3.123* | - |
| shuttle | main | 0.001 | not reached | sag - (0); saga - (0) | 7.5 (bp_dcd_me (added)) | 1.886 | - |
| shuttle | main | 1e-06 | not reached | sag - (0); saga - (0) | 74.61 (bp_ssn_bns (added)) | 4.997* | - |
| shuttle | main | 1e-09 | not reached | sag - (0); saga - (0) | 78.92 (bp_ssn_bns (added)) | 8.729* | - |
| ijcnn1 | main | 0.001 | 3 (bin-saga) | sag 8.0 (10); saga 3.5 (10); bin-sag 6.0 (10); bin-saga 3.0 (10) | 2.5 (sketchysaga_ssn) | 1.87 | - |
| ijcnn1 | main | 1e-06 | 9 (bin-saga) | sag 20.5 (10); saga 10.0 (10); bin-sag 16.0 (10); bin-saga 9.0 (10) | 4 (bp_nim (added)) | 2.495* | - |
| ijcnn1 | main | 1e-09 | 15 (bin-saga) | sag 32.0 (10); saga 16.0 (10); bin-sag 26.0 (10); bin-saga 15.0 (10) | 4.5 (bp_nim_b1 (added)) | 3.744* | - |
| protein | main | 0.001 | 7 (saga) | sag 20.0 (10); saga 7.0 (10) | 6.017 (bp_nim_step (added)) | 5.061 | - |
| protein | main | 1e-06 | not reached | sag - (0); saga - (0) | 16 (bp_nim_sgd (added)) | 9.995* | - |
| protein | main | 1e-09 | not reached | sag - (0); saga - (0) | 21.01 (bp_nim_step (added)) | 11.71* | - |
| w8a | main | 0.001 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 7.004 (bp_nim_pub (added)) | 3.657 | - |
| w8a | main | 1e-06 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 12 (bp_nim_pub (added)) | 6.239* | - |
| w8a | main | 1e-09 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 18 (bp_nim_sgd (added)) | 9.237* | - |
| seismic | main | 0.001 | 6.5 (sag) | sag 6.5 (10); saga 14.5 (10) | 4.501 (sketchysaga_nys) | 1.871 | - |
| seismic | main | 1e-06 | 32 (sag) | sag 32.0 (10); saga 78.0 (10) | 10 (sketchysaga_ssn) | 4.405* | - |
| seismic | main | 1e-09 | 62 (sag) | sag 62.0 (10); saga - (0) | 14 (bp_nim_sgd (added)) | 6.913* | - |
| connect4 | main | 0.001 | 3 (saga) | sag 7.0 (10); saga 3.0 (10) | 3.501 (zv_vradam_sr (added)) | 2.516 | lowers the target |
| connect4 | main | 1e-06 | 13 (saga) | sag 41.0 (9); saga 13.0 (10) | 6.085 (bp_ssn_unit_c20 (added)) | 4.723* | - |
| connect4 | main | 1e-09 | 33 (saga) | sag - (4); saga 33.0 (10) | 7.915 (bp_ssn_unit_c20 (added)) | 8.165 | - |
| sensorless | main | 0.001 | not reached | sag - (0); saga - (0) | 22 (nus_saga) | 5.737 | - |
| sensorless | main | 1e-06 | not reached | sag - (0); saga - (0) | none reaches | 9.5* | - |
| sensorless | main | 1e-09 | not reached | sag - (0); saga - (0) | none reaches | 12.61* | - |
| rcv1 | main | 0.001 | 5 (sag) | sag 5.0 (10); saga 6.0 (10); bin-sag 5.0 (10); bin-saga 5.0 (10) | 2.5 (bp_dcd_lr (added)) | 2.004 | - |
| rcv1 | main | 1e-06 | 12 (bin-saga) | sag 13.0 (10); saga 14.0 (10); bin-sag 13.0 (10); bin-saga 12.0 (10) | 5.5 (bp_dcd_lr (added)) | 4.502* | - |
| rcv1 | main | 1e-09 | 19 (bin-saga) | sag 20.0 (10); saga 23.0 (10); bin-sag 20.0 (10); bin-saga 19.0 (10) | 8 (bp_mbsdca (added)) | 6.504* | - |
| realsim | main | 0.001 | 4 (bin-saga) | sag 5.0 (10); saga 5.0 (10); bin-sag 5.0 (10); bin-saga 4.0 (10) | 2.5 (bp_dcd_lr (added)) | 2.001 | - |
| realsim | main | 1e-06 | 12 (bin-saga) | sag 13.0 (10); saga 14.0 (10); bin-sag 13.0 (10); bin-saga 12.0 (10) | 5.5 (bp_dcd_lr (added)) | 3.501* | - |
| realsim | main | 1e-09 | 19 (bin-saga) | sag 21.0 (10); saga 23.0 (10); bin-sag 21.0 (10); bin-saga 19.0 (10) | 9 (bp_mbsdca (added)) | 5.501* | - |
| news20 | main | 0.001 | not reached | sag - (0); saga - (0) | 82 (lbfgs) | not run | - |
| news20 | main | 1e-06 | not reached | sag - (0); saga - (0) | none reaches | not run | - |
| news20 | main | 1e-09 | not reached | sag - (0); saga - (0) | none reaches | not run | - |
| mnist | main | 0.001 | 9 (sag) | sag 9.0 (10); saga 14.0 (10) | 5.501 (sketchysaga_ssn) | 3.001 | - |
| mnist | main | 1e-06 | 37 (sag) | sag 37.0 (10); saga 80.0 (10) | 14 (sketchysaga_ssn) | 7.001* | - |
| mnist | main | 1e-09 | 74 (sag) | sag 74.0 (10); saga - (0) | 22.5 (sketchysaga_ssn) | 12* | - |
| mushrooms | ill | 0.001 | 85 (sag) | sag 85.0 (10); saga - (0); bin-sag - (0); bin-saga - (0) | 1.5 (bp_dcd_lr (added)) | 2.037 | - |
| mushrooms | ill | 1e-06 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 4 (bp_dcd_lr (added)) | 4.37 | - |
| mushrooms | ill | 1e-09 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 18 (bp_nim_pub (added)) | 6.717* | - |
| phishing | ill | 0.001 | 4 (saga) | sag 10.0 (10); saga 4.0 (10); bin-sag 7.0 (10); bin-saga 4.0 (10) | 5.018 (bp_nim (added)) | 2.522 | lowers the target |
| phishing | ill | 1e-06 | not reached | sag - (5); saga - (0); bin-sag - (1); bin-saga - (0) | 9.509 (bp_nim_sgd (added)) | 5.645* | - |
| phishing | ill | 1e-09 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 12.51 (bp_nim_sgd (added)) | 7.93* | - |
| codrna | ill | 0.001 | 3 (bin-saga) | sag 8.5 (10); saga 3.5 (10); bin-sag 6.0 (10); bin-saga 3.0 (10) | 1.5 (sketchysaga_ssn) | 1.874 | - |
| codrna | ill | 1e-06 | 8.5 (bin-saga) | sag 19.5 (10); saga 10.0 (10); bin-sag 16.0 (10); bin-saga 8.5 (10) | 3 (bp_nim_b1 (added)) | 1.874* | - |
| codrna | ill | 1e-09 | 15 (bin-saga) | sag 31.5 (10); saga 17.5 (10); bin-sag 26.0 (10); bin-saga 15.0 (10) | 4 (bp_nim_b1 (added)) | 3.125* | - |
| shuttle | ill | 0.001 | not reached | sag - (0); saga - (0) | 74.19 (bp_ssn_bns_c20 (added)) | 3.145 | - |
| shuttle | ill | 1e-06 | not reached | sag - (0); saga - (0) | 134.5 (bp_ssn_bns (added)) | 5.638* | - |
| shuttle | ill | 1e-09 | not reached | sag - (0); saga - (0) | 144.7 (bp_ssn_bns (added)) | 9.374* (6/10) | - |
| ijcnn1 | ill | 0.001 | 3 (bin-saga) | sag 8.0 (10); saga 3.5 (10); bin-sag 6.0 (10); bin-saga 3.0 (10) | 2.5 (sketchysaga_nys) | 1.872 | - |
| ijcnn1 | ill | 1e-06 | 9 (bin-saga) | sag 21.0 (10); saga 10.0 (10); bin-sag 16.5 (10); bin-saga 9.0 (10) | 3 (bp_nim_b1 (added)) | 2.495* | - |
| ijcnn1 | ill | 1e-09 | 15 (bin-saga) | sag 33.0 (10); saga 17.0 (10); bin-sag 27.0 (10); bin-saga 15.0 (10) | 4 (bp_nim_b1 (added)) | 3.744* | - |
| protein | ill | 0.001 | 10 (saga) | sag 23.5 (10); saga 10.0 (10) | 6.017 (bp_nim_step (added)) | 5.055 | - |
| protein | ill | 1e-06 | not reached | sag - (0); saga - (0) | 20 (bp_nim_sgd (added)) | 11.07* | - |
| protein | ill | 1e-09 | not reached | sag - (0); saga - (0) | 30.01 (bp_nim_sgd (added)) | 13.37* | - |
| w8a | ill | 0.001 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 7.004 (bp_nim_pub (added)) | 3.718 | - |
| w8a | ill | 1e-06 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 16 (bp_nim_pub (added)) | 6.506* | - |
| w8a | ill | 1e-09 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 24 (bp_nim_sgd (added)) | 10.02* | - |
| seismic | ill | 0.001 | 7 (sag) | sag 7.0 (10); saga 17.0 (10) | 5.5 (sketchysaga_nys) | 1.873 | - |
| seismic | ill | 1e-06 | 38 (sag) | sag 38.0 (10); saga 90.0 (10) | 11 (sketchysaga_ssn) | 4.409* | - |
| seismic | ill | 1e-09 | 73 (sag) | sag 73.0 (10); saga - (0) | 14 (bp_nim_sgd (added)) | 6.918* | - |
| connect4 | ill | 0.001 | 3 (saga) | sag 7.0 (10); saga 3.0 (10) | 3.501 (cov_saga) | 2.515 | lowers the target |
| connect4 | ill | 1e-06 | 13 (saga) | sag 41.0 (9); saga 13.0 (10) | 6.085 (bp_ssn_unit_c20 (added)) | 4.1* | - |
| connect4 | ill | 1e-09 | 33 (saga) | sag - (4); saga 33.0 (10) | 7.915 (bp_ssn_unit_c20 (added)) | 7.227* | - |
| sensorless | ill | 0.001 | not reached | sag - (0); saga - (0) | none reaches | 8.31 | - |
| sensorless | ill | 1e-06 | not reached | sag - (0); saga - (0) | none reaches | 14.56* | - |
| sensorless | ill | 1e-09 | not reached | sag - (0); saga - (0) | none reaches | fail 3/10 | - |
| rcv1 | ill | 0.001 | 32 (bin-saga) | sag 47.0 (10); saga 38.0 (10); bin-sag 36.0 (10); bin-saga 32.0 (10) | 16 (bp_mbsdca (added)) | 8.004 | - |
| rcv1 | ill | 1e-06 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 48 (lbfgs) | 45.01* | - |
| rcv1 | ill | 1e-09 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 78 (lbfgs) | fail 0/10 | - |
| realsim | ill | 0.001 | 26 (saga) | sag - (0); saga 26.0 (10); bin-sag 27.0 (10); bin-saga 32.0 (10) | 30 (lbfgs) | 4.001 | lowers the target |
| realsim | ill | 1e-06 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | 88 (lbfgs) | 16 (7/10) | - |
| realsim | ill | 1e-09 | not reached | sag - (0); saga - (0); bin-sag - (0); bin-saga - (0) | none reaches | 55 (7/10) | - |
| news20 | ill | 0.001 | not reached | sag - (0); saga - (0) | none reaches | not run | - |
| news20 | ill | 1e-06 | not reached | sag - (0); saga - (0) | none reaches | not run | - |
| news20 | ill | 1e-09 | not reached | sag - (0); saga - (0) | none reaches | not run | - |

## To be read with the table

- scikit-learn takes one sample per update, the methods of the benchmark 128: at equal passes it makes 128 times more
  updates. It is looked at after every whole epoch, the harness's methods at the checkpoints of `core.checkpoint_grid`.
- It has no tuned parameter. The other methods are tuned for 1e-6, not for 1e-3.
- No seconds are reported.
- Not done: `adam/bench/headline.py` does not read these files yet, so its denominators "(i+sk)" and "(ii+sk)" of A3.1
  are still to be written; A3.1 also asks that a second agent check this work.

Files: `adam/bench/sklearn_ref.py` (command `epochs`), `adam/results/bench/sklearn/<dataset>__scaled__<lam>.json` (the gap
after every epoch of every run).
