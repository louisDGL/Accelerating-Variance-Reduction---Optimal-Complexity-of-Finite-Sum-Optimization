# NIM as a published baseline: the evaluator's cells

Development results (protocol, A4.2). Kind of every figure: registered procedure (tuning on seeds 0 and 1, then the ten reporting seeds 10 to 19), median
over the ten seeds of **passes + matrix passes**, registered checkpoints, b = 128 unless said; `(k/10)` when not every seed reaches, `fail` below six.
All figures are read from the harness files by script.

## 1. Overview
**What NIM is.** The Newton-type incremental method of Rodomanov and Kropotov (ICML 2016): for each row it keeps the gradient and the Hessian at the row's last visit,
averages them over the data, and moves to the minimizer of the resulting quadratic model. It is the closest published relative of our table methods.

**Found (lam = 1/n).** NIM lowers the target at 1e-6 on five of the ten dense datasets: **phishing 7, codrna 4, ijcnn1 4, protein 16, w8a 12**; at 1e-9 on seven (also mushrooms
12 and seismic 14). These are the auditor's corrected figures, found again by the evaluator. At lam = 1e-2/n it lowers **phishing 9.509, codrna 3, ijcnn1 3, protein 20, w8a 16**.
**Where it fails.** On shuttle it is far behind the best sub-sampled Newton method; connect4 and seismic are not lowered at 1e-6. With the unit step, `bp_nim` fails on
shuttle, w8a, connect4 and sensorless: no single variant is good everywhere, and "NIM's best variant" is a choice made per dataset after the fact, in favour of the published side.

## 2. Variants and charges
| file | what it is | tuned | auditor |
|---|---|---|---|
| `bp_nim` | batch 128, empty start, unit step, cyclic order | nothing | faithful |
| `bp_nim_step` | the same with the paper's step length alpha in (0, 1] | alpha (default 1) | faithful |
| `bp_nim_sgd` | first pass by SGD (second start of Section 4.1), then unit step | gam, the SGD step (default 1) | faithful; the fair one on w8a |
| `bp_nim_b1` | Algorithm 1 as printed, one row per step | nothing | faithful; the fair one on phishing |

A fifth file, `bp_nim_pub` (the inexact inner solver of the authors' code), was submitted by another agent during this work; its column below is only quoted and is not part of "best NIM".
For more than two classes every variant is our softmax extension; the paper treats two classes.

**Charge.** One gradient per row visited, plus one matrix pass per pass and per pair of classes: a pass costs 1 + K(K-1)/2, so 2 for two classes, 4 for three, 22 for seven, 56 for eleven. The linear
solve is not charged (seconds only), as for the other Newton methods. This is the main reason for the poor figures when K is large.

**Size rule.** The method refuses sparse data and K d above 4096. So it is **not applicable (size rule)** on mnist (K d = 7840) and px_highd (K d = 10000; the harness stores this as "fail 0/10"), and not applicable on
rcv1, realsim, news20 (sparse).

## 3. Stage A (lam = 1/n)

Best audited variant against the best other published method:

| dataset | best other published at 1e-6 | at 1e-9 | best NIM (tuned track) | tuned: 1e-3 / 1e-6 / 1e-9 | selected | edge | default: 1e-3 / 1e-6 / 1e-9 | new target at 1e-6 | at 1e-9 |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 5.5 (bp_dcd_lr) | 13.37 (bp_ssn_unit_c20) | `bp_nim_sgd` | 6 / 9.008 / 12 | gam 8.724 | no | 8 / 12 / 14 | no | yes, 12 (bp_nim_sgd) |
| phishing | 11.79 (bp_ssn_unit_c20) | 15.84 (bp_ssn_bns_c20) | `bp_nim_b1` | 3 / 7 / 8 | none | no | 3 / 7 / 8 | **yes** | yes, 8 (bp_nim_b1) |
| codrna | 4.501 (sketchysaga_nys) | 7.502 (sketchysaga_ssn) | `bp_nim` | 3.002 / 4 / 5.002 | none | no | 3.002 / 4 / 5.002 | **yes** | yes, 5 (bp_nim_b1) |
| shuttle | 74.61 (bp_ssn_bns) | 78.92 (bp_ssn_bns) | `bp_nim_step` | 154 (9/10) / 242 (9/10) / 286 (9/10) | alpha 0.005066 | no | fail (0/10) / fail (0/10) / fail (0/10) | no | no |
| ijcnn1 | 5.502 (sketchysaga_ssn) | 9.08 (bp_ssn_unit_c20) | `bp_nim` | 3.004 / 4 / 6 | none | no | 3.004 / 4 / 6 | **yes** | yes, 4.5 (bp_nim_b1) |
| protein | 31.75 (bp_ssn_unit) | 37 (bp_ssn_uniform) | `bp_nim_step` | 6.017 / 16 / 21.01 | alpha 0.5453 | no | 8 / 18.01 / 22.01 | **yes** | yes, 21.01 (bp_nim_step) |
| w8a | 20.26 (bp_ssn_unit) | 21.72 (bp_ssn_unit) | `bp_nim_sgd` | 7.004 / 12 / 18 | gam 1.297 | no | 7.004 / 12 / 18 | **yes** | yes, 18 (bp_nim_step) |
| seismic | 10 (sketchysaga_ssn) | 16 (sketchysaga_ssn) | `bp_nim_sgd` | 8 / 12 / 14 | gam 24.68 | no | 14 / 18 / 20 | no | yes, 14 (bp_nim_sgd) |
| connect4 | 6.085 (bp_ssn_unit_c20) | 7.915 (bp_ssn_unit_c20) | `bp_nim_step` | 6.001 / 8 / 12 | alpha 0.1146 | no | fail (1/10) / fail (0/10) / fail (0/10) | no | no |
| sensorless | none reaches | none reaches | none reaches (`bp_nim`) | fail (0/10) / fail (0/10) / fail (0/10) | none | no | fail (0/10) / fail (0/10) / fail (0/10) | no | no |

Every variant, cost to 1e-6:

| dataset | `bp_nim` (nothing tuned) | `bp_nim_step` tuned | alpha | `bp_nim_sgd` tuned | gam | `bp_nim_sgd` default | `bp_nim_b1` (nothing tuned) | `bp_nim_pub` (not mine; nothing tuned) |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 10 | 10 | 1 | 9.008 | 8.724 | 12 | 10 | 10 |
| phishing | 9.018 | 9.018 | 1 | 8 (9/10) | 49.35 | 10 | 7 | 9.509 |
| codrna | 4 | 4 | 1 | 6 | 7.336 | 7.002 | 4 | 6.501 |
| shuttle | fail (0/10) | 242 (9/10) | 0.005066 | fail (0/10) | 0.1363 | fail (0/10) | not measured | fail (0/10) |
| ijcnn1 | 4 | 4 | 1 | 4 | 4.362 | 5.004 | 4 | 5.004 |
| protein | 18.01 | 16 | 0.5453 | 16 | 20.75 | 22.01 | not measured | 18.01 |
| w8a | fail (1/10) | 13 | 0.1363 | 12 | 1.297 | 12 | not measured | 12 |
| seismic | 14 | 14 | 1 | 12 | 24.68 | 18 | not measured | 16 |
| connect4 | fail (0/10) | 8 | 0.1146 | 8 | 3.084 | 10 | not measured | 8 |
| sensorless | fail (0/10) | fail (0/10) | 0.0001583 | not measured | - | not measured | not measured | fail (0/10) |

`bp_nim_b1` was run only where one factorization per row is affordable: mushrooms, phishing, codrna, ijcnn1 (shuttle was tried and timed out, Section 7).

## 4. Stage B (lam = 1e-2/n)

| dataset | best other published at 1e-6 | at 1e-9 | best NIM (tuned track) | tuned: 1e-3 / 1e-6 / 1e-9 | selected | edge | default: 1e-3 / 1e-6 / 1e-9 | new target at 1e-6 | at 1e-9 |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 4 (bp_dcd_lr) | 18 (bp_dcd_lr) | `bp_nim` | 6 (8/10) / 14 (8/10) / 20 (8/10) | none | no | 6 (8/10) / 14 (8/10) / 20 (8/10) | no | no |
| phishing | 19.02 (bp_ssn_uniform) | 22.3 (bp_ssn_uniform) | `bp_nim_sgd` | 6 (6/10) / 9.509 (6/10) / 12.51 (6/10) | gam 69.79 | no | 6 / 13.02 / 16 | **yes** | yes, 12.51 (bp_nim_sgd) |
| codrna | 4.501 (sketchysaga_nys) | 7.502 (sketchysaga_ssn) | `bp_nim_b1` | 3 / 3 / 4 | none | no | 3 / 3 / 4 | **yes** | yes, 4 (bp_nim_b1) |
| shuttle | 134.5 (bp_ssn_bns) | 144.7 (bp_ssn_bns) | `bp_nim_step` | 242 / 528 (7/10) / 594 (7/10) | alpha 0.003582 | no | fail (0/10) / fail (0/10) / fail (0/10) | no | no |
| ijcnn1 | 5.502 (sketchysaga_ssn) | 9.08 (bp_ssn_unit_c20) | `bp_nim_b1` | 3 / 3 / 4 | none | no | 3 / 3 / 4 | **yes** | yes, 4 (bp_nim_b1) |
| protein | 36 (bp_ssn_unit) | 51.98 (bp_ssn_unit) | `bp_nim_sgd` | 10.02 / 20 / 30.01 | gam 83 | no | 10.02 / 26.01 / 36 | **yes** | yes, 30.01 (bp_nim_sgd) |
| w8a | 24.91 (bp_ssn_bns) | 29.48 (bp_ssn_bns) | `bp_nim_sgd` | 7.004 / 16 / 24 | gam 1.297 | no | 8 / 16 / 24 | **yes** | yes, 24 (bp_nim_step) |
| seismic | 11 (sketchysaga_ssn) | 16 (sketchysaga_ssn) | `bp_nim_sgd` | 8 / 12 / 14 | gam 24.68 | no | 14 / 18 / 20 | no | yes, 14 (bp_nim_sgd) |
| connect4 | 6.085 (bp_ssn_unit_c20) | 7.915 (bp_ssn_unit_c20) | `bp_nim_step` | 6.001 / 8 / 12 | alpha 0.1146 | no | fail (0/10) / fail (0/10) / fail (0/10) | no | no |
| sensorless | none reaches | none reaches | none reaches (`bp_nim`) | fail (0/10) / fail (0/10) / fail (0/10) | none | no | fail (0/10) / fail (0/10) / fail (0/10) | no | no |

| dataset | `bp_nim` (nothing tuned) | `bp_nim_step` tuned | alpha | `bp_nim_sgd` tuned | gam | `bp_nim_sgd` default | `bp_nim_b1` (nothing tuned) | `bp_nim_pub` (not mine; nothing tuned) |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 14 (8/10) | 14 (8/10) | 1 | fail (5/10) | 49.35 | 15.01 | fail (2/10) | 14 |
| phishing | 12 | 12 | 1 | 9.509 (6/10) | 69.79 | 13.02 | 12 (7/10) | 13.02 |
| codrna | 4 | 4 | 1 | 6 | 7.336 | 7.002 | 3 | 7.002 |
| shuttle | fail (0/10) | 528 (7/10) | 0.003582 | fail (0/10) | 1.834 | fail (0/10) | not measured | fail (0/10) |
| ijcnn1 | 4 | 4 | 1 | 4 | 4.362 | 5.004 | 3 | 5.004 |
| protein | fail (0/10) | 22.01 (9/10) | 0.2726 | 20 | 83 | 26.01 | not measured | 22.01 |
| w8a | fail (0/10) | 18 (7/10) | 0.09639 | 16 | 1.297 | 16 | not measured | 16 (6/10) |
| seismic | 14 | 14 | 1 | 12 | 24.68 | 18 | not measured | 16 |
| connect4 | fail (0/10) | 8 | 0.1146 | 8 | 3.084 | 10 | not measured | 8 |
| sensorless | fail (0/10) | not measured | - | not measured | - | not measured | not measured | fail (0/10) |

Two warnings. (a) Tuning on two seeds picks a fragile SGD step: `bp_nim_sgd` tuned reaches on 5 of 10 seeds on mushrooms and 6 of 10 on phishing, while its default reaches on 10 of 10 (15.01 and 13.02). The phishing target 9.509 rests on
those six seeds; the next audited figure is 12 (`bp_nim`, 10 of 10). (b) With the unit step and an empty start, `bp_nim` diverges on sensorless on ten seeds of ten.

## 5. Stage P (small development problems, lam = 1/n)

| dataset | best other published at 1e-6 | at 1e-9 | best NIM (tuned track) | tuned: 1e-3 / 1e-6 / 1e-9 | selected | edge | default: 1e-3 / 1e-6 / 1e-9 | new target at 1e-6 | at 1e-9 |
|---|---|---|---|---|---|---|---|---|---|
| px_codrna3k | 6.31 (bp_ssn_unit_c20) | 8.418 (bp_ssn_unit_c20) | `bp_nim_b1` | 3 / 5 / 6 | none | no | 3 / 5 / 6 | **yes** | yes, 6 (bp_nim) |
| px_shuttle2k | 27.13 (bp_ssn_unit_c20) | 32.52 (bp_ssn_unit_c20) | `bp_nim_step` | 71.51 / 110 (8/10) / 132 (8/10) | alpha 0.08105 | no | 60.51 (6/10) / fail (0/10) / fail (0/10) | no | no |
| px_sensorless2k | 535.2 (bp_ssn_bns) | 623.9 (bp_ssn_bns) | `bp_nim_step` | 392 / 560 / 728 | alpha 0.08105 | no | fail (0/10) / fail (0/10) / fail (0/10) | no | no |
| px_connect2k | 27.97 (bp_ssn_unit) | 31.95 (bp_ssn_unit) | `bp_nim_step` | 10.05 (8/10) / 19.03 (8/10) / 24 (8/10) | alpha 0.5453 | no | fail (3/10) / fail (3/10) / fail (3/10) | **yes** | yes, 24 (bp_nim_step) |
| px_protein2k | 27.98 (bp_ssn_unit) | 31.98 (bp_ssn_unit) | `bp_nim_sgd` | 12 / 20 / 26.05 | gam 20.75 | no | 14.05 / 24 / 29.03 | **yes** | yes, 26.05 (bp_nim_sgd) |
| px_w8a2k | 15.25 (bp_ssn_unit_c20) | 17.52 (bp_ssn_unit) | `bp_nim_sgd` | 12 / 16 / 20 | gam 0.5453 | no | 11.02 (9/10) / 16 (9/10) / 19 (9/10) | no | no |
| px_highd | none reaches | none reaches | none reaches (`bp_nim`) | fail (0/10) / fail (0/10) / fail (0/10) | none | no | fail (0/10) / fail (0/10) / fail (0/10) | no | no |

| dataset | `bp_nim` (nothing tuned) | `bp_nim_step` tuned | alpha | `bp_nim_sgd` tuned | gam | `bp_nim_sgd` default | `bp_nim_b1` (nothing tuned) | `bp_nim_pub` (not mine; nothing tuned) |
|---|---|---|---|---|---|---|---|---|
| px_codrna3k | 5.024 | 5.024 | 1 | 7.024 | 3.084 | 7.024 | 5 | 8 |
| px_shuttle2k | fail (0/10) | 110 (8/10) | 0.08105 | fail (2/10) | 0.0003765 | fail (0/10) | fail (0/10) | fail (2/10) |
| px_sensorless2k | fail (0/10) | 560 | 0.08105 | fail (3/10) | 1.297 | fail (3/10) | not measured | fail (2/10) |
| px_connect2k | fail (3/10) | 19.03 (8/10) | 0.5453 | 20 | 6.169 | 22.05 | fail (0/10) | 20 |
| px_protein2k | fail (0/10) | 24 (9/10) | 0.2726 | 20 | 20.75 | 24 | not measured | 20 |
| px_w8a2k | fail (0/10) | 24 | 0.08105 | 16 | 0.5453 | 16 (9/10) | fail (0/10) | fail (2/10) |
| px_highd | fail (0/10) | fail (0/10) | 0.0009766 | fail (0/10) | 0.007812 | fail (0/10) | not measured | fail (0/10) |

The 23 roster methods have no cell on these problems: "best other published" is the best of the added baselines measured there. `bp_nim_b1` was run on four of the problems (not on px_sensorless2k, px_protein2k: too slow in
seconds) and reaches 1e-6 only on px_codrna3k.

## 6. Stage C (measured only, nothing designed on it)

lam = 1/n, then lam = 1e-2/n. The other added baselines have no cell here (the comparison is with the stored roster only), and at lam = 1e-2/n nothing else is stored at all, so no comparison is possible there.

| dataset | best other published at 1e-6 | at 1e-9 | best NIM (tuned track) | tuned: 1e-3 / 1e-6 / 1e-9 | selected | edge | default: 1e-3 / 1e-6 / 1e-9 | new target at 1e-6 | at 1e-9 |
|---|---|---|---|---|---|---|---|---|---|
| pendigits | 11 (sketchysaga_ssn) | 16.02 (sketchysaga_ssn) | `bp_nim` | 115.6 / 161.6 / 184 | none | no | 115.6 / 161.6 / 184 | no | no |
| satimage | 30.51 (sketchysaga_ssn) | 51.01 (sketchysaga_ssn) | `bp_nim` | 40.31 / 56.31 / 72.31 | none | no | 40.31 / 56.31 / 72.31 | no | no |
| letter | 10.01 (sketchysaga_ssn) | 18 (sketchysaga_ssn) | `bp_nim` | 652 / 816.1 / 978 | none | no | 652 / 816.1 / 978 | no | no |
| a9a | 19 (nus_saga) | 71 (lbfgs) | `bp_nim_sgd` | 3.006 / 7.503 / 14 | gam 5.187 | no | 4 / 9.006 / 14 | **yes** | yes, 12 (bp_nim) |
| usps | 95.01 (saga_muon) | none reaches | not measured | | | | | | |
| covtype_bin | 88 (table_adam); 10 roster cells lack | none reaches; 10 roster cells lack | `bp_nim_sgd` | 3 (9/10) / 6 (9/10) / 12 (9/10) | gam 5.187 | no | 4 / 7 / 12 | **yes** | yes, 12 (bp_nim) |
| covtype | none reaches; 10 roster cells lack | none reaches; 10 roster cells lack | not measured | | | | | | |

| dataset | best other published at 1e-6 | at 1e-9 | best NIM (tuned track) | tuned: 1e-3 / 1e-6 / 1e-9 | selected | edge | default: 1e-3 / 1e-6 / 1e-9 | new target at 1e-6 | at 1e-9 |
|---|---|---|---|---|---|---|---|---|---|
| pendigits | no other cell stored | no other cell stored | `bp_nim` | 161.6 / 253.6 / 276 | none | no | 161.6 / 253.6 / 276 | - | - |
| satimage | no other cell stored | no other cell stored | `bp_nim` | 48 / 64 / 80 | none | no | 48 / 64 / 80 | - | - |
| letter | no other cell stored | no other cell stored | `bp_nim` | 652 / 978 / 1143 | none | no | 652 / 978 / 1143 | - | - |
| a9a | no other cell stored | no other cell stored | `bp_nim_sgd` | 3.006 / 8.503 / 18 | gam 6.169 | no | 4 / 10 / 20 | - | - |
| usps | no other cell stored | no other cell stored | none reaches (`bp_nim`) | fail (0/10) / fail (0/10) / fail (0/10) | none | no | fail (0/10) / fail (0/10) / fail (0/10) | - | - |
| covtype_bin | no other cell stored | no other cell stored | `bp_nim_sgd` | 4 (9/10) / 7 (9/10) / 14.5 (9/10) | gam 8.724 | no | 4 / 8 / 15 | - | - |
| covtype | no other cell stored | no other cell stored | not measured | | | | | | |

NIM lowers the stored target on the two binary problems (a9a, and covtype_bin where ten roster cells lack) and is far behind on the problems with many classes, where the curvature charge grows as K(K-1)/2.

## 7. Missing, running, and what was not possible
- **Not affordable, no figure:** `bp_nim_b1` on shuttle (lam = 1/n: stopped at its time limit after 6540 s without a result; not submitted at lam = 1e-2/n; it reaches 1e-6 on no seed of px_shuttle2k) and on protein, w8a, seismic,
  connect4, sensorless; `bp_nim_sgd` on sensorless (stopped after 21 minutes: its 2,300-row version took 824 s, so the full set would need about 25 times that). On px_sensorless2k that variant fails (3/10).
- **sensorless, lam = 1/n:** `bp_nim_step` reaches 1e-3 on 7 seeds of 10 (cost 5488) and 1e-6 on none; the table shows `bp_nim`, which fails too.
- **Still running when this note was closed:** sensorless at lam = 1e-2/n with `bp_nim_step`; usps at lam = 1/n with `bp_nim`, then `bp_nim_step`; usps at lam = 1e-2/n with `bp_nim_step`.
- **Not submitted:** covtype (581,012 rows, seven classes); letter and usps with `bp_nim_sgd`; `bp_nim_b1` on stage C.

## 8. Effect on the scoreboard, and reservations
- With all the baselines of tonight the leaders at lam = 1/n go from 12 to 11 datasets (`sd_lean`, `sd_rho`, `sd_zero` lose w8a; `th_log2` loses phishing); 27 ranked methods have at least 8, against 42 before. At 1e-9 the losses are larger
  (`th_log2` 12 to 8). The new scoreboard also contains three baselines added by another agent (`bp_nim_pub`, `bp_ssn_unit`, `bp_ssn_unit_c20`), so the change is not due to NIM alone.
- The figures of the stored roster are passes without their matrix passes (rule A4.3, in their favour); NIM's include them.
- "Best NIM" is the best of four variants on the reporting seeds, hence slightly optimistic for NIM.
- **Files.** The methods have role `published` and are kept with the other added baselines in `adam/dev2/base_published/`. They were **not** put in `adam/bench/methods/`: none of the added baselines is there, and the registered
  reader takes every published file of that folder as part of the roster. Without cells in the stored results, NIM would then be counted as "published cells lack" on the dense datasets, and those datasets would leave the count. Installing it in the roster (A6.2) needs
  the files and their result cells together.
