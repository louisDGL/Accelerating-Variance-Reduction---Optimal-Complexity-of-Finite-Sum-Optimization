# The leading Adam family in seconds: a faster engine and the batch size as a lever

Agent "speed", 24 December 2026, evening. Everything here is a development result on benchmark datasets. No stage C
dataset was used. File tag of the methods: `fa`. Code: `adam/dev2/speed/`.

## 0. Overview

**Asked.** In passes the leading Adam-type methods win; in loop seconds they lose. Profile them, rewrite them without
changing their iterates, use the batch size as a lever, and propose a timing protocol that a loaded pool cannot spoil.

**Found.**

1. *A faster engine with the same iterates* (numerical). `_fa_core.py` reproduces `ms_adam_one_v2`, `acc_ms_gate` and
   `msi_half_v2` within 1.8e-11 in max norm over 6 passes at the selected learning rates, on 13 datasets, with equal
   charged passes. One update costs 1.1 to 2.6 times less (2.6 on rcv1, 1.5 to 1.8 on codrna and ijcnn1, 1.1 to 1.3 elsewhere).
   Alone, this is not enough to change the count of datasets won.
2. *The batch size is the real lever* (numerical), on one condition: the memory of the first moment must be kept
   constant in rows, beta1 = 0.9^(b/128). With beta1 = 0.9 fixed the large batch loses passes or fails. With the rule and
   the learning rate re-tuned, b = 1024 or 2048 costs few passes on most datasets, and even saves some on a few.
3. *Answer to the question.* With all methods free to choose their batch size, one thread, one machine alone, the family
   reaches 1e-6 in fewer seconds than every published method **timed here** on 7 of 13 datasets at b = 1024 and on 8 of
   13 at b = 2048; the original code at b = 128 does so on 4 of 13. One of the 7 (connect4) is a lead of 1.4 %, and at
   b = 1024 seismic and rcv1 are lost by 1 to 3 %: these three are ties at the precision of the clock, so the count at
   b = 1024 is 6 clear wins, 3 ties and 4 losses.
4. *A timing tool* (`timing_jobs.py`) for jobs that hold a machine alone; tested on mushrooms with three methods.

**Failed.** mnist gets much worse with the batch size (12.0 passes at b = 128, 20.0 at 512, 64.0 at 1024, failure at
2048). Mushrooms, phishing and protein stay slower than the best published method at every batch size tried. A second
moment fed by the large batch (`fa_big`), and dropping the minimum of 1024 curvature rows (unstable on shuttle), were
abandoned. No method was submitted to the evaluator: at b = 128 the proposed method is `ms_adam_one_v2`, already evaluated.

**Left.** Other processors, targets below 1e-6, lam = 1e-2/n, the default track at large b, and fresh datasets
(Section 7).

## 1. Profile of the original code

Command: `fa_prof.py` in an exclusive job; seed 10, better of two runs, one thread, one machine (Intel Core Ultra 7
265K), b = 128, selected learning rate. Microseconds per update, original then new engine.

| dataset | `ms_adam_one_v2` | `fa_ms` | ratio | `msi_half_v2` | `fa_msi` | ratio |
|---|---|---|---|---|---|---|
| mushrooms | 195 | 162 | 1.20 | 176 | 142 | 1.24 |
| codrna | 89 | 57 | 1.56 | 87 | 48 | 1.81 |
| ijcnn1 | 97 | 64 | 1.52 | 94 | 54 | 1.74 |
| w8a | 346 | 269 | 1.29 | 290 | 260 | 1.12 |
| connect4 | 241 | 188 | 1.28 | 204 | 163 | 1.25 |
| sensorless | 367 | 287 | 1.28 | 355 | 279 | 1.27 |
| rcv1 | 1045 | 399 | 2.62 | 886 | 368 | 2.41 |
| mnist | 439 | 400 | 1.10 | 10624 | 9975 | 1.07 |

Where the time went in `ms_adam_one_v2` (the largest parts; "rest" is small dense numpy work and interpreter time):

- mushrooms (195): rest 53, weighted Gram matrix 30, sampling law and draws 25, forward and softmax 20,
  eigendecomposition 20, row extraction 12, back-projection 9.
- codrna (89): rest 37, law and draws 17, forward 13, row extraction 7.
- w8a (346): rest 86, Gram 70, eigendecomposition 31, row extraction 28, forward 27, law 26, back-projection 20.
- sensorless (367): rest 101, eigendecomposition 99, factor 33, operator 29, forward 28, law 28.
- rcv1 (1045): dense K x d arrays 720, forward 126, row extraction 60, squares of the block 50, back-projection 37,
  squared back-projection 35.
- mnist (439): squared back-projection 88, forward 86, rest 84, back-projection 80, row extraction 53.

The time is spread over many small operations: no single part explains the gap, and at b = 128 the fixed cost of an
update (law, scalars, small arrays) is paid n/128 times per pass. That is why the batch size acts more than the code.

## 2. The new engine and the equality checks

What changed, all of it algebraically neutral: reduced gauge coordinates (K-1 rows, a single row when K = 2); table
statistics computed only when used; random numbers drawn in blocks, in the same order; merged scalars and in-place BLAS
(daxpy, dscal); a cheap bound that skips the clipping test when it cannot be active; the operator kept in eigen-form when
few steps follow a refresh; the pair sum as one matrix product.

Checks (numerical, passed):

- `fa_check.py`, seed 0, selected learning rate, b = 128, 6 passes, 13 datasets: largest entry of the difference of the
  iterates 3.8e-12 (`fa_ms`), 1.9e-12 (`fa_msi`), 1.74e-11 (`fa_acc` against `acc_ms_gate`, on connect4). Charged passes
  equal everywhere.
- `chk_merge.py`: the merge used above 256 rows equals the sorted merge in 2000 random cases; iterates within 2.5e-13.
- `chk_adam.py`, 4 passes, seed 0, learning rate 0.1 b/128: the plain Adam setting of `_fa_one.py` equals `adam.py`
  exactly on phishing, connect4 and rcv1; `fa_adam_one` at b = 128 is within 1.2e-11 of `ms_adam_one_v2` on 12 datasets.
  **Exception: 1.9e-7 on protein**, above the 1e-10 asked, at a learning rate six times the selected one; at the selected
  one the difference is 2.7e-12. Amplified rounding is the likely cause (heuristic, not proved).

### The leads of the task

- *Permuting the data once per pass.* The primitives do not allow it: the matrix is private and a new, charged-for
  primitive would be needed. Upper bound on the gain at b = 128, from the share of row extraction: 9 % on mushrooms,
  11 % on codrna, 13 % on rcv1 and mnist, 15 % on w8a, before the cost of the permutation. Sorting the rows of a batch
  does not help: the extraction takes the same time and the sort costs 48 to 63 microseconds for 2048 rows.
- *K = 2 as one row, in-place BLAS, squares only when used*: done.
- *Exact lazy sparse updates*: no closed form was found for the diagonal shape, and the structure explains why. On an
  untouched coordinate m and W stay coupled through lam W, and the denominator sqrt(v_t) + eps_t changes at each step
  with a global eps_t. The second moment is also fed at every update by a table statistic. The primitives do not say
  which features a batch touches either. (Derived for this method; it is not a proof that no other scheme exists.)
- *Cholesky when p = 1*: does not apply. The exponent is 1 - psi/2, below 1 as soon as the row norms vary, and
  `msi_half_v2` uses 1/2.

## 3. The batch size in passes

Registered tuning in the private copy (seeds 0 and 1, learning rate re-tuned at each b), medians of seeds 0 to 9 at 1e-6
in passes + matrix passes. "f" = fewer than the required number of seeds reach the target; "-" = not run.

`fa_ms_bp` (the method with beta1 = 0.9^(b/128)):

| dataset | b=128 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| mushrooms | 9.55 | 8.29 | 7.62 | 8.45 | 10.22 |
| phishing | 7.37 | 8.37 | 8.01 | 8.90 | 10.54 |
| codrna | 2.72 | 2.69 | 2.67 | 2.67 | 2.96 |
| ijcnn1 | 3.28 | 2.73 | 3.23 | 3.23 | 3.26 |
| connect4 | 4.18 | 4.07 | 3.47 | 3.44 | 4.01 |
| seismic | 5.32 | 5.29 | 5.29 | 5.79 | 7.30 |
| rcv1 | 6.01 | 6.01 | - | 7.01 | 12.01 |
| realsim | 5.50 | 5.50 | - | 5.51 | 5.51 |

With beta1 = 0.9 fixed (`fa_ms`) at b = 2048: mushrooms fails (0/10), phishing 37.06, rcv1 29.01, realsim 10.02, ijcnn1
5.31, connect4 4.52, codrna 3.75.

`fa_ms_b4` (the same, sampling law refreshed 4 times per pass):

| dataset | b=1024 | b=2048 |
|---|---|---|
| shuttle | 5.94 | 9.69 |
| w8a | 15.37 | 16.45 |
| sensorless | 13.61 | 17.58 |
| protein | 12.83 | 13.00 |
| mnist | 64.01 | f (0/10) |

`fa_adam_one`, the proposed single method (at b = 128 it is `ms_adam_one_v2`; otherwise beta1 = 0.9^(b/128), learning-rate
box centred at 0.1 b/128, law refreshed max(4, 2560/b) times per pass), at b = 1024: mushrooms 7.91, phishing 8.33, codrna
2.67, ijcnn1 3.23, shuttle 5.94, seismic 5.28, connect4 3.47, rcv1 6.51, realsim 5.51, protein 12.83, w8a 20.78.
**w8a depends on the grid**: 20.78 at learning rate 0.37, against 15.37 at 0.73 for `fa_ms_b4`, whose grid differs.
Sensorless 13.61, mnist 64.01. The original `ms_adam_one_v2` at b = 128, for reference: shuttle 5.99, w8a 15.42, sensorless
16.12, protein 13.22, mnist 12.00, ijcnn1 3.28, the others as in the first column above.

The selected learning rate grows about linearly with b (from 128 to 1024: codrna 0.055 to 0.31, phishing 0.077 to 0.62,
seismic 0.13 to 1.0, mushrooms 0.8 to 4.1, connect4 0.027 to 0.11).

Published methods with the same freedom, b = 128 / 512 / 2048:

| dataset | `sketchysaga_ssn` | `sketchysaga_nys` | `sag_ls` |
|---|---|---|---|
| mushrooms | f / f / 42.98 | 32.10 / f / 41.63 | f / f / f |
| phishing | 17.33 / 22.96 / 40.89 | 20.53 / f / f | 59.01 / f / 97.07 (6/10) |
| codrna | 4.54 / 4.55 / 6.56 | 4.50 / 4.51 / 7.02 | 13.00 / 19.01 / 31.03 (9/10) |
| ijcnn1 | 5.56 / 6.57 / 7.59 (8/10) | 6.50 / 7.50 / 12.03 | 11.00 / 12.00 / 13.03 |
| connect4 | 17.39 / 10.74 / 12.28 | 12.00 / 11.00 / 11.00 | 13.00 / 13.01 / 15.01 |
| seismic | 10.21 / 11.23 / 14.31 | 12.00 / 22.00 / 65.03 | 16.00 / 17.01 / 24.01 |
| rcv1 | - | 9.00 / 9.51 / 14.07 | 13.00 / 13.00 / 13.05 |
| realsim | - | - | 13.00 / 13.00 / 13.00 |

On shuttle, w8a and protein none of the three reaches 1e-6 at any batch size tried. In passes the published stochastic
methods lose more from a large batch than the family does; `sag_ls` on the sparse data loses nothing.

## 4. Seconds to 1e-6

Command: `cluster.py submit --alone -- python3 fa_time.py <datasets> <methods>`: machine alone, one thread, runs one after
another, warm-up first, median of seeds 10 to 19, one run per seed; setup included, computation of the objective excluded.
Learning rates selected on seeds 0 and 1. The last column is the fastest published method at any batch size timed.

| dataset | original b=128 | new engine b=128 | b=1024 | b=2048 | published |
|---|---|---|---|---|---|
| mushrooms | .0715 | .0603 | .0372 | .0399 | **.0321** `bp_ssn_bns_c20` |
| phishing | .0544 | .0421 | .0298 | .0328 | **.0220** `bp_ssn_bns_c20` |
| codrna | .0894 | .0584 | .0262 | **.0245** | .0297 `sketchysaga_ssn` b=512 |
| ijcnn1 | .0971 | .0659 | .0337 | **.0316** | .0382 `sketchysaga_ssn` b=2048 (8/10) |
| shuttle | .1852 | - | **.0882** | .1458 | .3796 `bp_ssn_bns` |
| seismic | .3411 | .2619 | .1734 | .1833 | **.1710** `bp_ssn_bns_c20` |
| connect4 | .3762 | .2966 | .1834 | **.1729** | .1860 `bp_ssn_bns_c20` |
| rcv1 | .9934 | .3691 | .1053 | **.0906** | .1023 `sag_ls` b=4096 |
| realsim | 1.6396 | .7586 | .2242 | **.1878** | .2869 `sag_ls` b=4096 |
| w8a | 1.6814 | - | 1.4390 | **1.1815** | 2.3975 `bp_ssn_bns` |
| sensorless | 1.9435 | - | **.9603** | 1.1860 | none reaches it |
| protein | .9633 | - | .7221 | .7518 | **.5304** `newton_cg_sub` |
| mnist | **2.4667** | - | not timed (64 passes) | f | 2.9373 `table_adam` |

Column b = 1024 is `fa_adam_one`; on w8a the same method with the learning rate of the other grid (`fa_ms_b4`) takes 1.0883.
Column b = 2048 is `fa_ms_b4`, except rcv1 and realsim (`fa_ms_bp`); `fa_adam_one` itself was not run at 2048. Its law
refresh there is the one of `fa_ms_b4`, only its learning-rate grid differs. The columns come from several exclusive
jobs, all on the same machine; for a method
timed several times the table gives the last figure for the family and the smallest for the published methods. Repeated
medians differ by up to 3 % for the methods of the table and by up to 8 % for one variant on codrna (`fa_big8`).

Other published methods timed the same way, never the fastest (seconds; "-" = target not reached in tuning or not run):

| dataset | `fc_slbfgs` | `zv_vradam_sr` | `lkatyusha` |
|---|---|---|---|
| mushrooms | .0696 (8/10) | .0409 | - |
| phishing | .0635 | - | - |
| codrna | .1125 | .1166 | .3580 |
| ijcnn1 | .0829 | .0764 | .1159 |
| connect4 | .3438 (6/10) | - | .4919 |
| seismic | .4841 | 1.2436 | .9134 |
| rcv1 | 1.2415 | .5938 | 1.1239 |
| realsim | 2.0909 | 1.1198 | 1.8582 |
| mnist | 4.4980 (7/10) | 3.5334 | 5.3053 |

`bp_dcd_lr` was timed on mushrooms (.5059) and codrna (13.69) only: it is an interpreted loop over single rows, so its
seconds say nothing about a compiled version. This is a real limit of every comparison in seconds in this study.

Datasets where the family is strictly faster than every published method timed: 4 with the original code at b = 128
(shuttle, w8a, sensorless, mnist); 7 at b = 1024 (codrna, ijcnn1, shuttle, connect4, realsim, w8a, sensorless); 8 at
b = 2048 (the same and rcv1). Cost in passes + matrix passes against the original at b = 128: at b = 1024 between -17 %
(mushrooms, connect4) and +13 % (phishing), except w8a (+35 % on the grid of `fa_adam_one`) and mnist (5.3 times); at
b = 2048 between -18 % (connect4) and +21 % (phishing), except shuttle (+62 %) and mnist (fails). Mnist is the price of a
single large b: the original at b = 128 wins it, and no large batch does.
Reading rule: choosing the better of 1024 and 2048 per dataset would be a tuning step that these counts do not include.

## 5. What was tried and dropped

- `fa_big`, `fa_big8` (second moment fed by the large batch): no gain in count; mushrooms at b = 2048 5/10 and 9.76 passes.
- No minimum of 1024 curvature rows (`fa_ms_b5`): fewer passes on phishing (8.25 to 7.35 at equal configuration, seeds 0
  to 9, b = 128), codrna (2.72 to 2.51), ijcnn1 (2.76 to 2.55), but shuttle goes from 5.20 to 21.06 (9/10).
- Law refreshed 4 times per pass instead of 20 at b = 128: shuttle 5.20 to 7.81. At b = 1024 the two settings give the
  same medians, except ijcnn1 at 0.71 times the learning rate (2.97 to 2.72) and phishing at 1.41 times (10.58 to 11.20).
- At b = 1024 shuttle fails at 1.41 times the selected learning rate for every variant: the margin is narrow.

These choices were made with the ten-seed medians of seeds 0 to 9 in view, not only with the tuning scores.

## 6. The timing tool

`adam/dev2/speed/timing_jobs.py` is meant to replace `adam/bench/timing_jobs.py`; the orchestrator installs it.

- `submit --datasets D --methods M1,M2 --minutes 8 --chunk 2` sends one job per dataset with `cluster.py submit --alone`,
  so that no other job of the study shares the machine. All methods of a group run in the same job, hence on the same
  processor.
- `work` runs inside the job: it calls `run.py time` on small groups of methods and records the load and the number of
  running processes before and after each group.
- `show` prints the seconds, marks the groups measured on a loaded machine, and warns when a comparison mixes two jobs.

Test: mushrooms, seed 10, 3 repetitions, machine load 0.03 before and 0.1 after. Seconds to 1e-6: `newton_cg_sub` 0.0328,
`fa_ms` 0.0616, `ms_adam_one_v2` 0.0723. Machines are recorded under pseudonyms.

## 7. Not checked

- Another processor. All seconds come from one model, so ratios between methods may move elsewhere.
- Seconds below 1e-6, at lam = 1e-2/n, or on the default track; problems with few rows; fresh or stage C datasets.
- `bp_dcd_lr` was timed on two datasets. `bp_mbsdca` was timed on rcv1 (.311), realsim (.804)
  and mushrooms (.0675) only. "Every published method" means every one timed here.
- Published methods other than `sketchysaga_ssn`, `sketchysaga_nys`, `sag_ls` and a few cells of `table_adam` and
  `saga_muon` were kept at their registered batch size.
- Significance of the leads below about 5 %.
- mnist: the loss at large b is unexplained. The diagonal shape on an ill-conditioned problem is a guess.
