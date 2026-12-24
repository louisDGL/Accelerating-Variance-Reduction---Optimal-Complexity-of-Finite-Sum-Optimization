# Audit of the integration engines and of the NIM target (auditor audit_integ, 24 December 2026)

Development results. A figure is passes + matrix passes to a relative gap of 1e-6 at b = 128, unless said otherwise. This note is written as the
audit goes; the points at the top are updated.

## 0. To act on now (final state, 22:56)
1. **No accounting fault found** in `_ig4.py`, `sd_lean.py` (`_sd_gate3.py`) or `_bp_nim.py` (Section 1; numerical and by reading).
2. **Do not use beta1 = 0.9 in F, nor a rule that sends beta1 to 0.9 at large n.** Section 4 of the brief proposes it. At lr = 10 b/n on connect4 (seeds 10 to 19): beta1 0.5: 10/10; 0.7: 10/10; 0.8: 9/10; 0.9: **7/10**
   (divergence). w8a: 0.5: 79/80; 0.7: 9/10; 0.9: 19/20. px_w8a2k at lr 0.25: 0.9 fails on 4 of 10. What 0.9 gains in the median at 10 b/n: codrna 28 % (1.98 against 2.74), w8a 16 % (6.0 against 7.1), ijcnn1 15 %, connect4 nothing.
3. **The step lr = min(1/2, 10 b/n) with beta1 = 0.5 is good** (five seeds, fine grid): w8a 7.2 (8.5 at lr 0.25), connect4 5.8 (7.1), codrna 2.74 (2.83), ijcnn1 3.18 (3.11), seismic 7.75, protein 9.4 and
   shuttle 9.9 (three seeds); 5 b/n and 20 b/n change the medians by at most 11 %. At lr 0.25, on the large problems, about 60 % of the steps have the length of the travel limit and not the length lr asks for.
   **F breaks on w8a at lam = 1e-2/n**: at lr = 10 b/n, seeds 20 to 59, 25 of 40 reach in 30 passes and **14 of 40 diverge**. At lam = 1/n: 1 failure in 80 seeds. Five remedies tried, none acceptable (Section 5): a floor 1/n on the ridge
   stops the divergences and costs a factor 2 to 3 on mushrooms, px_shuttle2k and px_w8a2k at that lam. The ten other problems tried at that lam reach on every seed (ten seeds each).
4. **The label of F is at risk, for two reasons.** (a) `run_few` has no setting that gives plain Adam (A5.1 (a) asks for one, checked against `adam.py`):
   the merged file needs it inside this branch, as the earlier two-branch files had. (b) On problems with few updates per pass neither of Adam's two averages does anything (beta1 = beta2 = 0:
   geometric mean x1.00 on seven problems, ten seeds, no failure). beta1 = 0.5 is worth 5 to 14 % on w8a, connect4 and codrna at the step of point 3; beta2 is worth nothing anywhere I looked. If the rule
   "remove every part worth less than 3 %" removed them, the method would be outside the round (A5.1). Keep both and say so in the text.
5. **theta (the regression coefficient) stays**: theta = 1 costs x1.01 on eight small problems, but 23 % on w8a (7.22 to 8.90, five seeds) and 17 % on protein (three seeds), at lr = 10 b/n. **imp stays too**:
   without it connect4 diverges on 2 seeds of 5.
6. **The NIM targets change: phishing 7.0 (was 9.018), w8a 12.0 (was 13.004).** Algorithm 1 of the paper visits one row at a time: `bp_nim_b1`, no tuned number, gives phishing 7.0 (ten seeds, registered grid). With the paper's second
   start (first pass by SGD, unit step after): `bp_nim_sgd`, registered procedure in my copy, w8a 12.0, 10 of 10, tuned and default alike. The reading of A7.2 (batch-one methods count) makes the first one count. mushrooms, codrna, ijcnn1,
   protein do not move. Files in `adam/dev2/auditor/integ/`; the evaluator has not run them. F and L keep phishing, F keeps w8a, L alone loses w8a by default (12.65, 15 seeds of 20).

## 1. Charges
Script `adam/dev2/auditor/integ/recount_integ.py METHOD DATASET CFG SEED PASSES` (every primitive wrapped, own tally, each free back-projection classed
by where its rows come from, row by row; run twice). Seed 10, default configuration.

| engine | problems recounted | harness = my tally | direct reads, counter writes, labels of other rows | second run |
|---|---|---|---|---|
| F (`_ig4`, setting of the brief) | mushrooms, phishing, w8a, codrna, connect4, px_w8a2k, px_shuttle2k, px_protein2k, px_codrna3k, px_connect2k | equal on the ten | 0, 0, 0 | identical |
| `sd_lean` | mushrooms, phishing, shuttle, w8a, protein, connect4, rcv1 | equal on the seven | 0, 0, 0 | identical |
| `bp_nim` | mushrooms, phishing, px_protein2k, px_shuttle2k | equal on the four | 0, 0, 0 | identical |

**The free uses of F, one by one** (by reading, and checked by the recount).
- `prob.backproject` line 85 (gradient change and predicted change of the batch and of the re-read rows): only rows of the residual call just
  made. Legitimate. It carries 2 K columns per row instead of K.
- `prob.backproject` line 55 (the vector c): rows visited since the last refresh. Its weights are functions of the stored log-probabilities, and every row with a
  nonzero weight is paid by a `weighted_gram` item in the same call. NIM uses the same product (its vector u) on the same rows. Legitimate.
- `H[W]`, `c`: matrices in memory, built from paid Gram items; the product reads no data. The solves of NIM and Newton have the same status.
- `prob.probabilities`: labels of the rows just computed, as NIM. `feature_stats`: free for all. `full_backproject` every ten passes: the drift control of `saga_run`.
- What is free but not small: F back-projects 3 K columns per charged row, a plain table method or NIM K. The excess is 0.93 to 1.00 pass-equivalents per charged pass
  (`sd_lean` 0.50 to 0.90; accepted before: up to 1.07 for `tad_floor`). The extra factor comes from the coefficient theta: with theta = 1 one product with K columns is
  enough, as in NIM. To be said next to any figure in passes; it matters for seconds only.

**The estimator is the docstring's** (numerical, `inv.py`: mushrooms, px_protein2k, px_shuttle2k, px_w8a2k, px_codrna3k). g_t recomputed from its definition with the data matrix: relative
difference at most 4e-11; Gbar, c and H against the sums over the table: at most 7e-15. One thing the docstring does not say: rows read again (importance
draws and expired rows) enter with weight 1/n each, and the visit weight applies to the other, not yet visited rows of the batch. With theta fixed this is unbiased for the
rows not yet visited in the pass; theta is fitted on the same batch, a small dependence that no proof may ignore.

## 2. NIM: verdict **pass** as an implementation, **doubt** as the target of phishing and w8a
Source read on the rendered pages 2 to 7 of the proceedings PDF.

**Faithful.** Model (3), step `x = alpha argmin m + (1 - alpha) x` (p. 2), H, u, g and their updates (6), (7) (p. 3), Algorithm 1 (p. 4), empty start without subtraction (third strategy,
Section 4.1), cyclic order (4.2), scalars instead of points for linear models (4.3), unit step, start 0, lam = 1/n, l2 term (p. 6). The softmax form is right (derived again: C l with l the
log-probabilities equals C z with z the logits, C kills constants). Second implementation (`nim_var.py`, other coordinates, written from the paper's formulas; I had read `_bp_nim.py` before, so it is not blind): the
same figures as `bp_nim` on phishing (fine 8.24 and 8.26, seeds 0 and 1). The inner solve is exact where the paper uses conjugate gradients. (Corrected on 25 Dec: this is not always in its favour; with the authors' inexact solver connect4 and w8a are reached where the exact solve fails, and codrna, ijcnn1 and seismic are slower; see `v3_check_baselines_a.md`, finding 2.)

**Charged like our methods.** One gradient per row, one Gram item per row and pair of classes, K columns of free back-projection per row. Equal to `newton_exact` and `bp_ssn_bns`. One asymmetry
is a design difference and not an accounting one: F pays a Gram item only when a weight has moved enough and at most one per row; NIM pays all K(K-1)/2 at every visit. The paper treats two classes only, so
for K > 2 the figures of NIM are those of our extension of it.

**Fair chance: not entirely.** Three freedoms the paper gives were not used. Seeds 10 to 19, registered grid, medians; `nim_var.py`, `brk.py`.

| variant | phishing | mushrooms | codrna | ijcnn1 | w8a | protein | connect4 | seismic |
|---|---|---|---|---|---|---|---|---|
| as filed, unit step | 9.02 | 10.0 | 4.0 | 4.0 | 0/10 | 20.0 (4/5) | 0/5 | 14.0 |
| as filed, alpha 0.136 | - | - | - | 6.0 (5 seeds) | 13.0 (8/10 within 24 passes) | 18.0 | 10.0 | 16.0 |
| batch 1 (Algorithm 1 as printed; p. 7: bigger batches "usually" need more iterations) | **7.0** | 10.0 (9/10) | 4.0 | 4.0 | - | - | - | - |
| batch 16 | **7.0** | 10.0 | 4.0 | 4.0 (5 seeds) | fails | 0/3 | 0/3 | 12.0 (3 seeds) |
| first pass by SGD (second strategy of Section 4.1), step 4/mean norm^2, then unit step | 10.0 | 12.0 | 7.0 | 5.0 | **12.0** (10/10, worst 14) | 22.0 | 10.0 | 18.0 |
| the same, SGD step ten times longer | **7.02** | 9.0 | 6.0 | 5.0 | - | - | - | - |
| alpha 0.1 in the first pass, then 1 (alpha_k in (0, 1], p. 2) | 9.5 (0.2) | 11.0 (0.2) | 5.0 (0.2) | 6.0 | 13.0 (9/10) | 18.0 | 8.0 | 16.0 |

(5 seeds for ijcnn1 rows other than batch 1, protein, connect4, seismic.) **Corrected targets: phishing 7.0, w8a 12.0** (`bp_nim_sgd` through `run.py tune`: phishing 8.0 with 9 of 10, w8a 12.0 with 10 of 10 at gam 1.30 and at the default 1, mushrooms 9.0); protein stays 16.0 (tuned constant step), the others do not move.
On stage P, w8a2k 16.0 (9/10, was 16.25) and protein2k 22.05 (was 24). These are the best of about ten variants that I looked at on these seeds, so slightly in
favour of the published side. With the SGD start NIM also stops failing on connect4, px_connect2k (22) and px_protein2k (24) with no tuned step.

## 3. Label of F
**In form strict**: m is an exponential average of g_t; V is an exponential average (beta2 = 0.5, twenty refreshes a pass) of the table's mean curvature, and in the first pass the running mean over the rows
seen; the step is along (V + lam)^(-p) m. A full matrix, a curvature statistic, exponent 1 and an estimator read from a table are allowed by A5.1 and were passed before
(`adam_curv_psi`, `table_adam_fisher`).
**Not certifiable today**: A5.1 (a). `adam_switch.py` gives plain Adam for `_sd_gate3.run_one` (2e-17), `_sd_gate3.run_diag` (last bit) and `_sn_gate.run_one`; `run_few` has no such setting. The
two-branch files passed before had one per branch.
**What the text must say (A5.1 (b))**: exponent 1 after the first pass, V a curvature and not a square, and what the averages are worth:

| change, everything else as in the brief | small problems, ten seeds, geometric mean of the ratios (fine grid) | failures |
|---|---|---|
| beta1 = 0 | 0.99 (mushrooms 0.93, phishing 1.10, codrna3k 1.01, connect2k 1.01, protein2k 1.01, shuttle2k 1.03, w8a2k 0.88) | 0 of 70 |
| beta2 = 0 | 1.01 | 0 of 70 |
| both 0 | 1.00 | 0 of 70 |
| beta1 = 0.9 | 2.15 | 4 of 60 |

At lr = 10 b/n, five seeds, beta1 = 0.5 against 0: w8a 7.22 / 8.38, connect4 5.83 / 6.16, codrna 2.74 / 2.92, ijcnn1 3.18 / 3.16. So the first moment is worth 5 to 14 % on three large problems and nothing elsewhere; the average of V
is worth nothing. With both at 0, lr = 1, theta = 1, the weight 1/n in place of the visit weight, V refreshed at every update and no travel limit, F is NIM (derived), up to the thinning of the payments and the first pass: the paper must present F as
NIM's table with a visit weight, a trust rule and Adam's two averages, and cite Rodomanov and Kropotov where the table is introduced.

## 4. `sd_lean` (`_sd_gate3.py`): verdict **pass**, qualified; weak on small problems
**Charges**: Section 1. The three new parts read nothing for free. *Trace law*: tr(V P) = sum h (h + delta)^(-p) from the eigenvalues of the factorization already made (the Kronecker shape: the same
sum over products of eigenvalues). It is the influence of the b rows on their own logits through one full step for any exponent p, so the docstring's "effective number of directions" holds
literally only at p = 1. *Row rule*: max(2 b, 4 (1 + psi) D), doubled at update 0, capped at n; psi from the row norms (free); rows drawn with replacement, distinct rows charged. *Implicit residual*:
a closed form in the residuals just computed, the stored entry and |x_i|^2; the back-projection that follows is the paired one. The table then stores the damped residual, which is not a gradient at
any iterate; the fixed point is unchanged (p = T gives q = p; checked by reading). **Deterministic**: identical when run twice (seven problems).
**Label**: strict in the sense already given to `acc_ms_gate`, with the same sentence (the gate resets the first moment). Plain Adam is reached in both shapes.
**One hyperparameter, two defaults** (0.06 or 1.5 by the shape rule): allowed; say it.
**Figures** (default, seeds 10 to 29, registered grid, median [worst]): mushrooms 7.29 [7.73], phishing 5.13 [6.93], w8a 12.65 with **15 seeds of 20** (17 at 0.99 c, 14 at 1.01 c). Seeds 10 to 19: connect4 5.06, px_codrna3k 4.75,
px_connect2k 48.6, px_w8a2k 49.5, px_sensorless2k 78.4, px_shuttle2k 63.7 (**6 of 10**), px_protein2k **0 of 10** within 60 passes. On small problems it loses to NIM and must not be the branch used there.

## 5. Trying to break F
Setting of the brief (`fresh`, ridge 1, imp 0.25, tau0 0.7, shr 1, beta1 = beta2 = 0.5). "fine": interpolated crossing on the 1/8 grid, as `many.py`; "reg.": the registered checkpoints.

**Default lr 0.25, seeds 10 to 29, lam = 1/n; then lr 0.2475 and 0.2525.**

| problem | seeds | fine: median, worst | reg.: median, worst | reg. median at 0.2475, 0.2525 | best published (corrected) |
|---|---|---|---|---|---|
| mushrooms | 20/20 | 3.46, 5.92 | 3.96, 6.42 | 4.31, 4.31 | 5.5 |
| phishing | 20/20 | 3.63, 3.77 | 4.08, 4.12 | 4.08, 4.08 | 7.0 |
| px_codrna3k | 20/20 | 3.39, 3.65 | 3.88, 3.98 | 3.86, 3.88 | 5.02 |
| px_connect2k | 20/20 | 10.9, 13.3 | 11.0, 13.3 | 11.5, 11.5 | 19.0 |
| px_protein2k | 20/20 | 12.4, 13.7 | 12.6, 13.7 | 12.7, 12.6 | 22.05 |
| px_shuttle2k | 20/20 | 9.27, 13.2 | 10.2, 13.2 | 10.0, 9.98 | 28.1 |
| px_w8a2k | 20/20 | 10.7, 17.1 | 10.8, 17.1 | 10.3, 10.3 | 16.0 |
| px_sensorless2k | 20/20 | 60.6, 64.4 | 61.9, 66.3 | 61.9, 61.9 | 535 |
| w8a | 20/20 | 9.28, 12.7 | 9.91, 12.9 | 9.90, 9.93 (**19/20**) | 12.0 |
| w8a, lr = 10 b/n | 20/20 | 7.11, 8.43 | 7.41, 8.54 | - | 12.0 |

**lam = 1e-2/n, seeds 10 to 19, lr 0.25**: w8a 9 of 10 (reg. 33.4); 10 of 10 on codrna 2.86, ijcnn1 3.43, seismic 8.14 and on mushrooms (reg. 4.31), phishing 5.11, px_codrna3k 4.70, px_connect2k 14.5, px_protein2k 16.4, px_shuttle2k 21.6, px_w8a2k 16.4. At 1e-9 px_protein2k is not
reached by a majority within the 60 passes.

**A hundred more seeds at the default lr 0.25** (seeds 100 to 199, lam = 1/n): mushrooms, phishing, px_codrna3k, px_connect2k, px_shuttle2k, px_w8a2k: **600 runs of 600 reach**; worst registered figures 6.43, 4.12, 3.98, 14.8, 17.7, 19.5.

**New subsets, not used by the designers** (`sub:DATASET:ROWS:777` in `brk.py`: 2,000 and 5,000 rows of nine stage A datasets drawn with another permutation; seeds 0 to 7; default rules; registered medians). F reaches on 8 of 8 on
all eighteen. Registered medians:

| rows | codrna | ijcnn1 | mushrooms | phishing | shuttle | protein | w8a | connect4 | seismic |
|---|---|---|---|---|---|---|---|---|---|
| F, 2,000 | 4.05 | 5.36 | 7.26 | 5.76 | 11.4 | 12.3 | 12.2 | 11.6 | 11.3 |
| `sd_lean`, 2,000 | 5.94 | 7.94 | 15.8 | 11.8 | 10.8 | 0/8 | 57.6 | 45.0 | 29.3 |
| NIM, unit step, 2,000 | 5.02 | 6.00 | 11.0 (6/8) | 9.02 | 0/8 | 0/8 | 0/8 | 4/8 | 19.0 |
| F, 5,000 | 3.25 | 4.45 | 5.48 | 4.32 | 10.2 | 11.3 | 9.45 | 10.1 | 10.4 |
| `sd_lean`, 5,000 | 4.51 | 5.06 | 8.96 | 7.33 | 7.01 | 68.1 | 42.5 | 22.0 | 17.2 |
| NIM, unit step, 5,000 | 5.02 | 6.00 | 10.0 | 9.02 | 0/8 | 0/8 | 0/8 | 0/8 | 17.0 |

F is first on sixteen of the eighteen; `sd_lean` is first on the two shuttle subsets. (NIM is run with its unit step, not with the variants of Section 2; no dual or subsampled Newton method was run there.)

**What the failures are** (`trace.py`, w8a: seed 10 at lr 0.2525, seed 153 at 10 b/n, seeds 10 and 11 at lam = 1e-2/n; one run each). In one direction the Hessian at W becomes 10^2 to 10^4 times larger than V + lam I: a long row, saturated at its visit
(stored curvature about zero), stops being saturated, and the step along it is far too long. The error of the gradient estimate stays near 100 % of the gradient and the gap swings between 1e-4 and 1. Nearly all steps have the length of the travel limit there. That limit is a root mean square
over the rows: it lets one single row move by up to 0.0129 sqrt(n) = 2.9 logits at every update (derived), and the rows are only looked at every n/(50 b) = 8 updates. This is the weakness that `tau0` was meant to close; it closes it on small problems and not entirely on w8a.

The rate of failure on w8a at lam = 1e-2/n, lr = 10 b/n, 30 passes (`_ig4s.py`, one switch each; same seeds in a row of the table):

| variant | seeds | reach | diverge | registered median |
|---|---|---|---|---|
| brief's setting | 20 to 59 | 25/40 | 14 | 21.0 |
| radii checked at every update (`eq` = 1) | 20 to 59 | 28/40 | 12 | 21.0 |
| brief's setting | 20 to 43 | 16/24 | 7 | |
| ridge max(lam, 1/n) after the first pass (`kr` = 1) | 20 to 43 | **20/24** | **0** | 20.0 |
| the same with 0.2/n | 20 to 43 | 18/24 | 3 | 20.0 |
| no row may move by more than 1 or 2 logits in one update (`one`) | 10 to 17 | 0/8, 0/8 | 0, 1 | too slow: also 19.5 and 13.4 against 7.4 at lam = 1/n |
| shrinkage of V towards the data's second moment kept after pass 1, weight D/(D + n) (`ks` = 1) | 10 to 17 | 0/8 | 1 | also x1.24 on seven small problems, w8a 12.0 against 7.4 |

Reading (heuristic): the ridge is what limits the step in a direction the table sees as flat. It is 1/(rows seen) in the first pass and falls to lam after it; at lam = 1/n the two agree and the failures are rare, at lam = 1e-2/n the ridge falls a
hundredfold and a third of the seeds diverge. Cost of the floor on other problems at lam = 1e-2/n: high. Fine medians without and with it (ten seeds, all reach): mushrooms 4.04 and **12.5**, px_shuttle2k 20.8 and **44.4**,
px_w8a2k 16.2 and **28.8**, px_connect2k 13.4 and 15.4, phishing 5.22 and 5.45, seismic and px_codrna3k equal. So it is a diagnosis and **not a fix**. The four w8a seeds that fail with the floor do not diverge, they still swing. No remedy found; open.

**Travel limit against lr.** Share of steps cut to the travel limit at lr 0.25: 0.01 (px_codrna3k), 0.4 to 0.6 (most), 0.93 (px_sensorless2k, where a change of lr of 1 % changes nothing). So "flat in lr between 0.1 and 0.5" partly means "lr is not used": the constants `trav` = 5 and
`tau0` = 0.7 are the real step size there, and a sensitivity study of the method must vary them. A third to a half of the charged rows are second reads (0.10 to 0.65 of the charged rows): they are charged.

**The one-half-pass remark of the brief (Section 5) is too kind above 8 passes**: the registered checkpoints are whole passes there and the matrix passes run on: px_shuttle2k 9.3 becomes 10.2, w8a at lr 0.25 9.3 becomes 9.9.

**Ablation, small problems** (ten seeds, geometric mean of the ratios of the fine medians to the brief's setting; mushrooms, phishing and the px problems but px_highd; "6": without px_protein2k):

| change | ratio | failures | remark |
|---|---|---|---|
| tau0 = 0 (6) | 1.90 | 1 of 60 | mushrooms x3.5, px_shuttle2k x3.5 |
| pm = 0 | 1.10 | 0 | px_w8a2k x1.49 |
| imp = 0 (6) | 1.05 | 0 | but 2 of 5 fail on connect4 at 10 b/n |
| shr = 0 (6) | 1.01 | 0 | px_w8a2k x1.11; below the 3 % rule |
| s0 = 16 instead of 4 | 1.02 | 0 | |
| theta = 1 | 1.01 | 0 | w8a x1.23, protein x1.17 |
| beta1 = 0 / beta2 = 0 / both | 0.99 / 1.01 / 1.00 | 0 | Section 3 |
| lr 0.5 / lr 1 | 1.02 / 1.05 | 0 | |

**A risk not tested**: `Sigma`, which measures the travel during the whole run, comes from 4 d rows drawn at the start. With 3 or 4 features that is 12 to 16 rows. Taking max(4 d, b) rows costs at most b/n matrix pass; s0 = 16 costs x1.02 on
the small problems.

## 6. Verdicts
| object | verdict | condition or flag |
|---|---|---|
| `_bp_nim.py`, `bp_nim`, `bp_nim_step` | **pass** (faithful, charges equal, deterministic) | not the most favourable NIM: phishing and w8a targets to be replaced by 7.0 and 12.0 |
| F, `_ig4.py`: charges | **pass** | three back-projections of K columns per row, free by the rule, to be said |
| F: estimator, determinism | **pass** | as the docstring, plus the weight 1/n of the rows read again |
| F: label strict | **doubt** until the branch has its own plain-Adam setting, checked, and the text says what the averages are worth | |
| F: robustness | **pass** at lam = 1/n with beta1 = 0.5; **fail on w8a at lam = 1e-2/n** | lam = 1/n: 1 failure in 80 at 10 b/n, 1 in 60 at lr within 1 % of 0.25; lam = 1e-2/n: **15 failures in 40** at 10 b/n |
| `sd_lean`, `_sd_gate3.py` | **pass**, qualified as `acc_ms_gate` | w8a 15 of 20 by default; unusable on small multi-class problems |

## 7. Not checked
F on sensorless, mnist (D above 1024) and at the registered tuning; seconds of any engine; bit equality between machines; `bp_nim_sgd` on other datasets than phishing, w8a, mushrooms and `bp_nim_b1` on
w8a, protein, seismic, connect4; the supplement of the NIM paper; later versions of the merged engine written after `_ig4.py` (md5 515fe56e...); a proof of anything.
