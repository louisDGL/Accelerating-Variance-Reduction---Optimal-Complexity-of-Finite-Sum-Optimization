# Audit of CT-Adam before the freeze (independent auditor, night of 24 to 25 December 2026)

Development results only. "Cost" = passes + matrix passes at the first checkpoint whose relative gap is at or below the target, without interpolation, on a grid of
1/8 pass; it can be up to half a pass or more below a figure of the registered grid. b = 128, lam = 1/n and the default setting (kappa = 1) unless said otherwise.
The file changed ten times during the audit: v1 = `_ct_adam.py`, vN = `_ct_adamN.py`. **Every figure names its version.** The verdicts are for version 10
(SHA-256 of `_ct_adam10.py` 5dd99a4c..., of `ct_adam10.py` 4ede9a64...; the file was then changed to 345bae5a..., two sentences of the docstring only).
**Version 11** (e7d19f48...) appeared at the end of the audit and changes the wide shape only. Checked: same iterates and costs as version 10 on five dense problems (px_connect2k included); estimator of the wide shape right to rounding on three small problems.
Not checked on version 11: charges, robustness and cost of the wide shape. The dense and sparse verdicts carry over; the wide ones do not.

## 0. Overview: verdicts on version 10

| point | verdict | in one line |
|---|---|---|
| 1. charges | **pass** | harness = own recount on every problem tried; no row used without a charge |
| 2. estimator | **pass** | g, G, H, h equal a loop over the rows to rounding, in the three shapes |
| 3. label | **strict, with a sentence that must be printed** | plain Adam recovered bit for bit; exponent 1; V not averaged in the first pass (Section 3) |
| 4. rules A4.4 | **pass, with a reservation** | one tuned number; two constants rest mainly on w8a and its subsample |
| 5. robustness | **pass** | 436 runs of version 10 on real data, no failure to 1e-9; one unfavourable regime, and two problems with a worst seed near twice the median |
| 6. sizes of the fresh data | **pass in the dense shape; open at 5,000 features** | 137 runs without failure up to 350,000 rows; at 6,000 x 5,000 no run was completed, at about 100 s per pass |

**Four faults found during the audit, all corrected in version 10**: bias of H[W] - h left by unreliable logarithms (found by the author, v1); steps measured by a sampled matrix blind to rare features, which
makes runs diverge (v1, v2); drift of W along the class-constant direction (wide shape, v4); zeroings starved by the largest-first payment rule (v7).

**Known weak points of version 10**
1. With small ridge and many classes the largest-first payment is worse than the random draw: 50 % more on a synthetic problem with 26 classes, 23 % on shuttle at 1e-6 (Section 5.3).
2. Neither of Adam's two averages carries the performance (Section 3).
3. The number of data accesses is right, but the free arithmetic is large: figures in passes say nothing about seconds. px_highd: 36 to 59 s per pass (v4, shared machines); 24,300 x 2,048 with 5 classes: 39 s per pass (v8).
4. The validity radius is a guarantee for two classes only; the carried solution of the wide shape is approximate.
5. The spread over seeds is large on small problems (20 seeds, v10: px_connect2k median 9.7, worst 17.7; px_w8a2k 9.1 and 15.8).

## 1. Charges

Scripts `charges*.py` (one per version), `recount_old.py` (tool of the earlier audit, on v2). Every primitive is wrapped, rows are counted one by one; for each back-projection the rows with a nonzero coefficient must
have been charged. Seed 10.

- v10: mushrooms, phishing, shuttle, connect4, px_shuttle2k, rcv1, px_highd and a synthetic problem "wide" (24,000 x 2,000, 5 classes, rows of log-normal length). Earlier versions: also codrna, w8a, protein, mnist, px_protein2k.
  Harness minus recount: 0 passes and 0 matrix passes everywhere. A second run with the same seed gives the same iterates (v10: all eight).
- No direct read of features, labels, objective or reference outside `core.py`, and no write to a counter (v2, three problems; by search in the files up to v6).
- `Table.pay` back-projects rows that are not those of the running batch: each row it uses has a paid Gram item (0 exceptions). In the wide shape the first payment comes after the first pass and covers all rows at once, some read a
  whole pass earlier. NIM uses the same product.
- Zeroings on top of the budget (v8 and later) and ties at the cut are charged: the number of weights paid per row can exceed the stated maximum a little, the charge follows. Rounding dust (weights of order 1e-17) is sometimes "zeroed" and charged: 0.0005 matrix pass on shuttle.
- Free but not small: two back-projections per row, plus one when curvature is paid; 7.7 to 10.4 pass-equivalents over 7.3 to 9.0 passes (v10, table problems with curvature), where a plain table method spends half of its passes.
- `feature_stats` once per run; `probabilities` only on rows just read; drift control every ten passes, as in `core.saga_run`.
- Memory declared (v2): 0.87 to 1.18 times the arrays held (phishing 18 % under-declared, rcv1 13 % over-declared).

## 2. Estimator

### 2.1 Against a loop over the rows
Scripts `est.py`, `est10d.py`, `est10.py`: at every update g is recomputed from the docstring by a double loop, with an own count of the rows visited in the pass.

| shape | problems (random, small) | g, largest difference | table at the end |
|---|---|---|---|
| dense, v1 and v10 | five (K = 2, 3, 5; b = 16, 32), 20 passes, one of 8 | 2.3e-16 absolute | G, H, h: 4e-15 relative |
| wide, v4 and v6 to v10 | three (K = 2, 3, 5), 10 to 12 passes | 2.0e-16 absolute | G, H, h: 3e-15 relative |
| diagonal, v1 and v10 | dense K = 2, sparse K = 4, 20 passes | 4e-15 relative | G, S: 2.4e-14 relative |

Checked in the same runs: visit weight, rows read again (weight 1/n), refresh of h when curvature is paid, V after the first pass (dense), direction and length of the dense step. In the wide shape what is applied is what is stored: g and the
table both use the entry taken after the row's own move. x after three conjugate-gradient steps is a rough solution: relative error, median 1e-6 (K = 2), 4 % (K = 3), 19 % (K = 5), worst 56 % (v10).

### 2.2 Fixed point
Unpaid curvature does not bias a fixed point: H and h use the same weights. Only a weight whose logarithm is unreliable does.
- v1, shuttle, lam = 1e-2/n, at a fixed W with every row read again and paid: |H[W] - h| = 5.8e-7 and 4.5e-7 (seeds 12, 14), which costs a gap of 1.6e-8 and 6.4e-9, the plateaus observed. v2: 5e-15 and 3e-15. The author's reasoning is right.
- v7 let these zeroings compete with the largest changes: on shuttle at the small ridge (seed 14) 119 were delayed, one by 6.7 passes. v10: none delayed on shuttle (seed 14) and on syn26 (seed 20), and rounding level is reached on both.
- For the weights that the tolerance keeps, both probabilities are at least 1e-12, so the recovered logarithm is off by about 1e-4 at most: small bias left *(estimate, not proved)*.
- Can a wrong weight stay unpaid for ever? While the budget binds, yes: about 12 changes per row read were still waiting at 16 passes on syn26. It slows the method (Section 5.3); convergence was not stopped in any run.

### 2.3 Drift of the wide shape (v4), corrected in v6
The carried x, in single precision, kept a component along (1,...,1) in the classes that V does not see; W then drifted at constant speed, at the price lam/2 |W|^2. Synthetic 6,000 x 200, K = 5 (`gauge.py`): v4 gap 6.7e-13 at 12.5 passes, rising; v6: rounding level at 14.5.

## 3. Label

**strict** by A5.1 (a) and (b), if the text describes beta2 as varying in time: 0 in the first pass (V is recomputed), 1 between two refreshes, 1/2 at a refresh (about 20 per pass). `run_plain` = `adam.py`, difference 0 (400 updates, phishing, px_shuttle2k, px_connect2k, rcv1; v1, v2, v6, v8, v10).
In the wide shape the step solves V x + lam x = m approximately, starting from the previous x: it is not a function of V_t and m_t alone. A strict reader may call that shape `broad`; the text must say it.

Sentence to print next to the name: *"CT-Adam keeps Adam's three recurrences, but on dense data the exponent of the second moment is 1 after the first pass instead of 1/2, V is a matrix of curvatures and not of squared gradients, it is recomputed during the first pass and averaged only afterwards,
and beta1 = beta2 = 1/2 (0.9 and 1/2, with exponent 1/2, on sparse data): after the first pass, on dense data, the step is a damped Newton step. Setting both beta to 0 changes the cost by less than 10 %, so the gain comes from the table, not from Adam's averages."*

Evidence. beta1 = beta2 = 0 changes the median by -9 to +8 % on twelve problems (8 seeds; v1 on nine, v2 on w8a, connect4, px_sensorless2k), no failure; not repeated on v10. Adam's usual beta1 = 0.9 is worse on seven of nine problems (v1): px_shuttle2k 13.7, px_connect2k 17.4, and more than half of the runs fail on px_w8a2k. The first pass holds 35 to 77 % of the updates made before 1e-6 (nine problems, 2 or 3 seeds each, v1).
The exponent ends the first pass at 0.53 to 0.98 (five problems, v1), then jumps to 1.

## 4. Rules A4.4

One tuned number, kappa. The step is capped at 1/2, so kappa above 1.56 changes nothing at n = 2,000. No dataset name, clock, environment variable or reference value (by search). Ablations, 8 seeds, median cost to 1e-6 (v1; w8a and px_sensorless2k on v2; not repeated on v10):

| removed or changed | effect |
|---|---|
| decreasing step of the first pass (`first`) | 1.3 to 2.3 times the cost on mushrooms, phishing, codrna, ijcnn1, shuttle, px_codrna3k; -5 to +7 % on the other small ones |
| rows read again (`again` = 0) | 5 of 16 runs fail on px_shuttle2k and px_w8a2k; up to +58 % elsewhere, -4 % on px_connect2k |
| tolerance (`tol` = 0) | px_w8a2k 8.7 to 14.2, px_connect2k 11.1 to 14.9, others within 12 % |
| `start` = 0 | shuttle +18 %, px_shuttle2k +32 %, others within 13 % |
| `ramp` = 0 | w8a 6.5 to 9.0, px_w8a2k 8.7 to 12.7, mushrooms +18 %; shuttle -14 %, px_codrna3k -13 % |
| `long` = 0 | w8a one failure in 8, px_w8a2k +25 %, shuttle +9 %, px_shuttle2k +14 % |
| `prior` near 0 | px_w8a2k 8.7 to 11.7; within 13 % elsewhere, often better without |
| `guard` = 0 | medians within 12 %; worst seed worse on w8a (7.3 to 9.5) and px_w8a2k (10.1 to 14.0) |

**Reservation.** The weight of the prior and the first-pass ridge are supported, in these runs, by w8a and its own subsample only (the prior was tested on the subsample, not on w8a). Both have a reason that names no dataset: V is singular early in the first pass. To be said in the freeze.

## 5. Robustness

### 5.1 The divergence of v1 and v2, corrected by the mixed matrix (v4 and later)
w8a, lam = 1e-2/n (`div.py`, `pair.py`). Seed 59: Sigma is sampled once, from about 2 d rows. For features 210 and 188 (33 and 25 rows, 24 in common) the sampled block is [[1.04, 1.20], [1.20, 1.38]], singular; the true one is [[1, 0.84], [0.84, 1]].
A step along (1, -0.87) has a predicted length near 0 and the travel limit does not see it: the true move is 38, 72 and 940 times the predicted one at 3.25, 3.5 and 3.75 passes. Correction: measure steps with (1 - a) Sigma + a diag(rms^2), free.
Seeds 100 to 259, v2: as written 4 of 160 diverge (188, 197, 248, 257), median 7.79; a = 0.1: none, 7.78, worst 10.12; a = 0.5: none, 7.66, worst 8.63. With seeds 50 to 89: 5 of 200 against 0 of 200 on the same seeds. Only seed 59 was traced; the cause of the four others is inferred
from the same cure.

### 5.2 Version 10 and its neighbours
Version 10, seeds not used before in this audit (400 and above), cost, median [worst]; every run reaches 1e-9:

| problem | seeds | to 1e-6 | to 1e-9 |
|---|---|---|---|
| w8a, 1e-2/n | 100 | 7.78 [9.59] | 10.28 [12.61] |
| shuttle, 1e-2/n | 40 | 6.86 [7.33] | 8.27 [8.88] |
| w8a, 1/n | 20 | 6.43 [6.77] | 9.82 [11.13] |
| shuttle, 1/n | 20 | 4.06 [4.38] | 5.46 [5.78] |

With 0 failures in 100, a failure rate of up to 3 % on w8a at the small ridge is not excluded (95 %); v2 failed at 2.5 %. The five seeds that diverged in v2 converge in v8 and v9.

Wide shape on random data (`wideill.py`, `wideill10.py`; labels of strength 2, 5 seeds; median cost to 1e-6 / 1e-9): 60 of 60 runs of version 10 reach 1e-9. The change of version 10 (largest changes, more rows read again after the first pass) does not help here: -4 to +11 % at 1e-6 against version 6.

| problem | v6, lam = 1/n | **v10**, 1/n | v6, 1e-2/n | **v10**, 1e-2/n |
|---|---|---|---|---|
| 8,000 x 600, 3, gauss | 9.16 / 10.81 | **9.04 / 10.69** | 12.12 / 14.52 | **12.21 / 14.72** |
| 8,000 x 600, 3, long rows | 10.06 / 12.27 | **10.67 / 12.92** | 10.61 / 12.61 | **10.93 / 13.19** |
| 8,000 x 600, 3, binary | 10.47 / 12.23 | **10.03 / 11.79** | 11.46 / 13.61 | **11.30 / 13.26** |
| 6,000 x 1,500, 2, gauss | 13.03 / 15.63 | **13.16 / 15.67** | 21.40 / 25.33 | **21.72 / 25.86** |
| 6,000 x 1,500, 2, long rows | 15.06 / 18.69 | **16.25 / 19.76** | 19.47 / 25.19 | **21.57 / 26.55** |
| 6,000 x 1,500, 2, binary | 14.59 / 17.45 | **15.18 / 17.96** | 21.91 / 26.66 | **22.94 / 27.17** |

One run on px_highd (seed 10, charge recount): 1e-6 at 8.97, against a median of 10.70 for v4 (10 seeds).

Version 10, seeds 20 to 39 (20 to 27 on connect4 and protein), already used on earlier versions; every run reaches 1e-9:

| problem | to 1e-6 | to 1e-9 | problem | to 1e-6 | to 1e-9 |
|---|---|---|---|---|---|
| mushrooms | 3.29 [3.76] | 4.78 [5.44] | px_shuttle2k | 5.79 [6.75] | 7.61 [8.28] |
| phishing | 3.30 [3.62] | 4.64 [4.90] | px_connect2k | 9.74 [17.71] | 11.30 [19.09] |
| codrna | 1.87 [2.04] | 3.44 [3.59] | px_w8a2k | 9.12 [15.75] | 11.29 [17.17] |
| ijcnn1 | 2.18 [2.96] | 3.43 [3.90] | px_codrna3k | 4.30 [4.59] | 5.54 [5.85] |
| connect4 | 4.06 [4.53] | 6.10 [6.40] | px_sensorless2k | 14.45 [15.43] | 17.45 [18.00] |
| protein | 8.39 [9.16] | 10.24 [10.58] | px_protein2k | 11.16 [12.14] | 12.97 [14.12] |
| mushrooms, 1e-2/n | 4.39 [5.75] | 6.41 [7.12] | phishing, 1e-2/n | 4.99 [5.72] | 6.66 [7.36] |

Earlier versions, no failure except where said:
- v4, seeds 20 to 39 (10 on w8a, connect4, protein, px_highd; 8 on mnist): protein 9.78 [10.25], w8a 6.30 [6.65], shuttle 3.91 [4.22], mnist 7.01 [7.04], px_highd 10.70 [10.71]. The diagonal shape of v1 left px_highd at a gap of 0.11 after 30 passes, 0 of 10 seeds.
- kappa in {0.5, 0.7, 0.99, 1.01, 1.5, 2}, 8 seeds: phishing 3.31 to 3.62, px_shuttle2k 5.72 to 6.17, mushrooms 2.87 to 3.08, ijcnn1 2.19 to 2.42 (v4). kappa hardly matters. px_highd: only kappa = 0.5 was finished (10.70).
- b = 32 and 512 (v1, 8 seeds): mushrooms 2.94 and 4.64 (3.30 at 128), codrna 2.03 and 1.89, px_protein2k 12.39 and 14.48.
- Shuffled rows (v1, mushrooms, shuttle): medians within 1 %. Features x 0.1 with lam x 0.01, the same problem: v1 cost 25 % and 22 % more; with the ridge in the units of the features (v4 and later; tested on v2, 4 seeds) the costs agree to 0.01.
- Very long rows (v2; log-normal and Student lengths, K = 2, 3, 6, both lam, 10 seeds): 120 of 120 reach 1e-9, worst 9.19.

### 5.3 Which changes of curvature are paid: tables of the two options that were not kept
syn7, syn10, syn26: 20,000 rows, 6 features, log-normal row lengths (sigma 1.5), up to 7, 10, 26 classes. Seeds 20 to 27, medians, cost to 1e-6 / 1e-9 (v9). "Largest" is the rule of version 10.

| problem, lam | draw | **largest** | largest + rescaling | draw + rescaling |
|---|---|---|---|---|
| syn26, 1e-2/n | 7.05 / 10.16 | **10.25 / 15.06** | 10.41 / 15.28 | 7.04 / 10.16 |
| syn26, 1/n | 6.18 / 8.82 | **5.30 / 7.77** | 5.30 / 7.70 | 6.17 / 8.66 |
| syn10, 1e-2/n | 5.16 / 8.11 | **5.14 / 6.62** | 5.15 / 6.70 | 5.16 / 8.11 |
| syn10, 1/n | 4.92 / 7.72 | **4.83 / 6.39** | 4.83 / 6.39 | 4.99 / 7.79 |
| syn7, 1e-2/n | 4.51 / 7.31 | **4.43 / 5.90** | 4.50 / 5.90 | 4.51 / 7.45 |
| syn7, 1/n | 4.51 / 7.22 | **4.35 / 5.89** | 4.35 / 5.98 | 4.36 / 7.14 |

Backlog (v8: largest-first only when at most `backlog` x budget changes wait; 0 = draw, 1e9 = version 10):

| problem | 0 | 2 | 4 | 8 | 1e9 |
|---|---|---|---|---|---|
| syn26, 1e-2/n (8 seeds) | 7.05 / 10.16 | 7.05 / 10.16 | 7.05 / 10.16 | 7.05 / 10.16 | 10.25 / 15.06 |
| shuttle, 1e-2/n (20 seeds) | 5.57 / 7.98 | 5.57 / 7.98 | 5.64 / 8.13 | 6.78 / 8.18 | 6.78 / 8.18 |

The rest of the backlog table (syn26 at 1/n beyond 2, syn10, syn7) was stopped to run the rescaling. The largest-first rule is 12 to 19 % better at 1e-9 on five of the six synthetic cells. The coordinator's runs on real problems (4 to 6 seeds, not audited here) show the same direction, and decided.
The rescaling factor (exact trace over trace of H) is computed correctly (6e-15) and stays between 1 and 1.24.

**Why the rule loses at the small ridge.** Reading given to the coordinator as untested, then tested in part (`weakdir.py`, seeds 20 and 21, at 4 and 8 passes): H is compared with the exact mean curvature He at the table points, by the eigenvalues of (H + lam) against (He + lam); 1 is right.

| syn26 | smallest ratio | median ratio | share of the curvature held, 93 % of the rows with the smallest curvature (a quarter of the total) | same, other rows |
|---|---|---|---|---|
| draw, 1e-2/n | 0.09 to 0.33 | 0.90 to 0.91 | 0.88 to 0.90 | 0.97 to 0.98 |
| **largest**, 1e-2/n | 0.004 to 0.012 | 0.66 to 0.76 | 0.40 to 0.58 | 0.93 to 0.97 |
| draw, 1/n | 0.33 to 0.45 | 0.90 to 0.91 | 0.85 to 0.88 | 0.96 to 0.97 |
| **largest**, 1/n | 0.16 to 0.21 | 0.62 to 0.76 | 0.27 to 0.54 | 0.92 to 0.96 |

So the rule does leave V up to 250 times too small in a few weak directions, the missing part is in the many rows of small curvature, and a ridge of 1/n limits the error to a factor of about 6. This fits the costs, and explains why one common factor does not help.
*Not shown:* that this error causes the slowdown (no run in which only the weak directions are repaired). On syn10 at 1e-2/n the smallest ratio is 0.13 to 0.34 and the rule wins at 1e-9.

## 6. Sizes that the fresh datasets will bring
Random features, labels from a softmax model of strength 0 (pure noise), 1 or 4; no imitation of a dataset. `edge10.py`, version 10, signals 0, 1 and 4, seeds 20 to 24. Times on shared machines, one thread.

| n x d, classes | runs | cost to 1e-6, smallest to largest | to 1e-9 | s per pass |
|---|---|---|---|---|
| 3,000 x 3, 2 | 15 | 2.59 to 4.58 | 3.74 to 5.99 | 0.02 |
| 3,000 x 4, 2 (long rows) | 15 | 3.34 to 5.05 | 4.39 to 6.47 | 0.02 |
| 245,000 x 3, 2 | 15 | 1.75 to 4.52 | 2.02 to 5.15 | 1.1 |
| 245,000 x 4, 2 (long rows) | 15 | 1.85 to 3.54 | 3.41 to 4.28 | 1.2 |
| 25,000 x 10, 10 | 15 | 4.06 to 7.04 | 5.65 to 9.38 | 0.25 |
| 25,000 x 10, 10 (long rows) | 15 | 4.05 to 5.30 | 5.61 to 6.89 | 0.25 |
| 2,000 x 180, 3 (binary) | 15 | 8.93 to 12.65 | 10.69 to 14.59 | 0.2 |
| 2,300 x 19, 7 | 15 | 8.64 to 15.93 | 10.90 to 19.87 | 0.04 |
| 2,000 x 500, 2 | 15 | 7.87 to 10.72 | 9.25 to 12.96 | 0.4 |
| 350,000 x 254, 2 (signals 0 and 1, one seed) | 2 | 2.96 and 4.84 | not run (stopped at 1e-7) | 3.6 to 4.0 |

No failure in 137 runs. Peak memory at 350,000 x 254: 1.5 GB for 0.71 GB of data, reached while the test is prepared.

Wide shape: 24,300 x 2,048 with 5 classes reaches 1e-6 at 9.95 (**version 8**, one seed, signal 1; gap 9e-8 at the end of the run), at 39 s per pass, with 1.8 GB. **6,000 x 5,000 with 2 classes is not verified**: the job of version 8 reached its limit of 25 minutes without a result.
Version 10 (`edge5000.py`, one seed, signals 0 and 1) needs about 100 s for its first pass; at 2.5 passes (stopped by its limit of 6 minutes) the upper bound |grad F|^2 / (2 lam) of the relative gap was still above 1e3, which is loose and says nothing about convergence. A run of 30 passes at that speed takes about 50 minutes: to be planned before the fresh test.

The scripts are in `adam/dev2/auditor/ct/`; they are written for the folder of the bench and need the engine versions named in their imports (`jobs_*.json` are the lists of runs).

## 7. Docstring of version 10 against the code
The list sent during the audit was applied. Left: (1) "at most min(1, max(1/4, 25 D / n))" weights per row: the draw respects it in expectation only, and ties are paid beyond it; (2) V, x and the factor of the wide shape are in single precision: not said; (3) the sentence on rows read again in the wide shape was corrected in the last file.

## 8. Not checked
Theory notes beyond the radius (numerical check, K = 2: largest error 0.50 for a tolerance of 0.5; K = 3 and 5, measured as the code does: up to 56). Seconds on a quiet machine. b other than 128 after v1. Ablations on v10. lam = 1e-2/n on the validation problems. The effect of the new `again` in the wide shape apart from the runs of Section 5.2.
Sparse data beyond rcv1, realsim (v1: 4.13 and 3.38, 8 seeds), and news20. On two random problems of 300 rows the diagonal shape was still at |grad F| = 0.1 to 0.2 after 20 passes: small n in that shape is a doubt, not studied.
