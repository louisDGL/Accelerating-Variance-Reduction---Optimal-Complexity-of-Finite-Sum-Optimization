# Audit of the integration engines and of the NIM target (auditor audit_integ, 24 December 2026)

Development results. A figure is passes + matrix passes to a relative gap of 1e-6 at b = 128, unless said otherwise. This note is written as the
audit goes; the verdicts at the top are updated.

## 0. To act on now (22:25; updated as the audit goes)
1. **No accounting fault found** in `_ig4.py`, `sd_lean.py` (`_sd_gate3.py`) or `_bp_nim.py` (Section 1; numerical and by reading).
2. **Do not use beta1 = 0.9 in F, nor a rule that sends beta1 to 0.9 at large n.** Section 4 of the brief proposes it. At lr = 10 b/n on connect4 (seeds 10 to 19): beta1 0.5: 10/10; 0.7: 10/10; 0.8: 9/10; 0.9: **7/10**
   (divergence). w8a: 0.5: 79/80; 0.7: 9/10; 0.9: 19/20. px_w8a2k at lr 0.25: 0.9 fails on 4 of 10. The medians gain at most 15 % (w8a 6.0 against 7.1) and nothing on connect4.
3. **The step lr = min(1/2, 10 b/n) with beta1 = 0.5 is good** (five seeds, fine grid): w8a 7.2 (8.5 at lr 0.25), connect4 5.8 (7.1), codrna 2.74 (2.83), ijcnn1 3.18 (3.11), seismic 7.75, protein 9.4 and
   shuttle 9.9 (three seeds); 5 b/n and 20 b/n change the medians by at most 13 %. At lr 0.25 more than half of the steps have the length of the travel limit and not the length lr asks for.
   **F does break on w8a at lam = 1e-2/n**: it diverges on seed 11 at lr 0.25 (8 of 9 reach, median 32.7, target 24.9) and on seed 10 at 10 b/n.
4. **The label of F is at risk, for two reasons.** (a) `run_few` has no setting that gives plain Adam (A5.1 (a) asks for one, checked against `adam.py`):
   the merged file needs it inside this branch, as the earlier two-branch files had. (b) On problems with few updates per pass neither of Adam's two averages does anything (beta1 = beta2 = 0:
   geometric mean x1.00 on seven problems, ten seeds, no failure). beta1 = 0.5 is worth 5 to 14 % on w8a, connect4 and codrna at the step of point 3; beta2 is worth nothing anywhere I looked. If the rule
   "remove every part worth less than 3 %" removed them, the method would be outside the round (A5.1). Keep both and say so in the text.
5. **theta (the regression coefficient) stays**: theta = 1 costs x1.01 on eight small problems, but 23 % on w8a (7.22 to 8.90, five seeds) and 17 % on protein (three seeds), at lr = 10 b/n. **imp stays too**:
   without it connect4 diverges on 2 seeds of 5.
6. **The NIM target is not the best NIM.** Algorithm 1 of the paper visits one row at a time. With batches of 1 to 16 rows, phishing falls from 9.02 to 7.0 (ten seeds,
   registered grid); with the paper's second start (first pass by SGD, unit step after) w8a falls from 13.0 to 12.0, ten seeds of ten. The reading of A7.2 (batch-one methods count) applies:
   use **7.0 on phishing and 12.0 on w8a**. mushrooms, codrna, ijcnn1, protein, px_codrna3k do not change.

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
log-probabilities equals C z with z the logits, C kills constants). Independent implementation (`nim_var.py`, reduced coordinates, written from the paper before running theirs): the
same figures as `bp_nim` on phishing (fine 8.24 and 8.26, seeds 0 and 1). The inner solve is exact where the paper uses conjugate gradients: in its favour.

**Charged like our methods.** One gradient per row, one Gram item per row and pair of classes, K columns of free back-projection per row. Equal to `newton_exact` and `bp_ssn_bns`. One asymmetry
is a design difference and not an accounting one: F pays a Gram item only when a weight has moved enough and at most one per row; NIM pays all K(K-1)/2 at every visit. The paper treats two classes only, so
for K > 2 the figures of NIM are those of our extension of it.

**Fair chance: not entirely.** Three freedoms the paper gives were not used. Seeds 10 to 19, registered grid, medians; `nim_var.py`, `brk.py`.

| variant | phishing | mushrooms | codrna | ijcnn1 | w8a | protein | connect4 | seismic |
|---|---|---|---|---|---|---|---|---|
| as filed, unit step | 9.02 | 10.0 | 4.0 | 4.0 | 0/10 | 20.0 (4/5) | 0/5 | 14.0 |
| as filed, alpha 0.136 | - | - | - | 6.0 (5 seeds) | 13.0 (8/10) | 18.0 | 10.0 | 16.0 |
| batch 1 (Algorithm 1 as printed; p. 7: bigger batches need more iterations) | **7.0** | 10.0 (9/10) | 4.0 | 4.0 | - | - | - | - |
| batch 16 | **7.0** | 10.0 | 4.0 | 4.0 | - | - | - | - |
| first pass by SGD (second strategy of Section 4.1), step 4/mean norm^2, then unit step | 10.0 | 12.0 | 7.0 | 5.0 | **12.0** (10/10, worst 14) | 22.0 | 10.0 | 18.0 |
| the same, SGD step ten times longer | **7.02** | 9.0 | 6.0 | 5.0 | - | - | - | - |
| alpha 0.1 in the first pass, then 1 (alpha_k in (0, 1], p. 2) | 9.5 (0.2) | 11.0 (0.2) | 5.0 (0.2) | 6.0 | 13.0 (9/10) | 18.0 | 8.0 | 16.0 |

(5 seeds for ijcnn1 rows other than batch 1, protein, connect4, seismic.) **Corrected targets: phishing 7.0, w8a 12.0**; protein stays 16.0 (tuned constant step), the others do not move.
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
is worth nothing. With both at 0, lr = 1, theta = 1 and the weight 1/n in place of the visit weight, F is NIM (derived), up to the thinning of the payments and the first pass: the paper must present F as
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

**lam = 1e-2/n, seeds 10 to 19, lr 0.25**: 10 of 10 on mushrooms (reg. 4.31), phishing 5.11, px_codrna3k 4.70, px_connect2k 14.5, px_protein2k 16.4, px_shuttle2k 21.6, px_w8a2k 16.4. At 1e-9 px_protein2k is not
reached by a majority within the 60 passes.
