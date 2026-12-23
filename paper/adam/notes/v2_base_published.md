# Second round, lineage base_published: raising the bar with published second-order methods

Agent of round 1 of the lineage, 23 Dec 2026 from 22:38. Every figure on the 13 counted datasets is a **development
result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic, open, refuted.
Files of the lineage: `adam/dev2/base_published/` (method files and engines exactly as submitted, scripts in
`scripts/`, printed tables in `outputs/`). Commands are run from the root of the private copy of base_published
unless said otherwise; "evaluator" = the figures of the evaluator's tree (`python3 adam/tools/dev_score.py --methods
M` run in the evaluator's private copy, read-only), ten-seed medians of the registered procedure (tuning on seeds 0
and 1, reporting seeds 10 to 19), passes + matrix passes to `1e-6` (A5.3).

## 0. Overview

**What the lineage found.**
1. `newton_exact` (agent diag_winners) is a faithful damped Newton method and is charged as the roster charges
   (Section 1; Boyd and Vandenberghe, Algorithms 9.2 and 9.5, read on the book's pages 464 and 487). No corrected
   file is needed. Independent check: my own loop (`bp_ssn_uniform` with a sample at least `n`) reproduces its
   iterates bit for bit on four datasets (numerical).
2. **Six targets of stage A were lowered by two files of one published method** (evaluator, label published,
   scoreboard of 22:59; the third submitted file, `bp_ssn_uniform`, lowers none; the auditor read both files and
   recounted their hits: pass): mushrooms 18.5 -> **13.18** (`bp_ssn_bns_c20`), phishing 17.0 -> **12.54**
   (`bp_ssn_bns_c20`), connect4 10.0 -> **7.085** (`bp_ssn_bns_c20`), w8a 25 (`newton_exact`) -> **20.68**
   (`bp_ssn_bns`), protein 33 (`newton_exact`) -> **32.75** (`bp_ssn_bns`), shuttle 75.0 -> **74.61**
   (`bp_ssn_bns`). The method: the sub-sampled Newton method of Xu, Yang, Roosta-Khorasani, Re and Mahoney (2016),
   whose Hessian is sampled in proportion to the per-sample curvature ("block norm squares"), with full gradients,
   an exact solve and the Armijo line search of Roosta-Khorasani and Mahoney (2016). Effect on the candidates (same
   scoreboard): `mf_merge1` 13 -> 12 (w8a 20.78 is no longer below 20.68), `adam_curv_psi` 10 -> 9, `mf_merge2`
   9 -> 8, `tad_floor` 8 -> 7 (connect4 7.5 against 7.085). Numerical, development result.
3. **The registered tuning selects on passes alone, the figure that counts is passes + matrix passes.** For a
   sample-size knob the selection drifts to the largest samples: the evaluator's tuned `bp_ssn_bns` is above its
   own default track on mushrooms (17.34 against 13.18), connect4 (14.13 against 7.085), seismic (29.72 against
   12.83), codrna, ijcnn1 (Section 4). This is why `bp_ssn_bns_c20` (the published default sample size, no tuned
   hyperparameter, the precedent of `lbfgs.py`) exists. The same drift hits every candidate that spends matrix
   passes. The orchestrator should decide by an amendment whether methods with matrix passes are selected on the
   counted figure. My emulation of such a selection (development, my copy) lowers five targets further: mushrooms
   11.93, phishing 11.71, connect4 6.51, protein **15.24** (uniform sampling, `c` = 6.5), w8a 18.35 (Section 4b).
4. Tried and not submitted (they lower no target, or cannot run at `lam = 1/n`): Regularized Newton with lazy
   Hessians (Doikov, Chayti, Jaggi 2023), Ada Newton (Mokhtari et al. 2016), and SVRN-HA / SN-HA (Derezinski 2022,
   Hessian averaging with and without variance-reduced inner steps) (Sections 3, 3b and 5). The stochastic Newton
   method of Kovalev, Mishchenko and Richtarik (2019) was not implemented: the paper's own experiment (Figure 1,
   page 15) shows it slower than full Newton in data passes, and full Newton is above every target it could touch.
5. **The published bar stays far above the best candidates.** On the scoreboard of 23:11 `mf_merge3` is strictly
   below the target on all 13 datasets (mushrooms 9.55 against 13.18, protein 13.22 against 32.75, shuttle 5.99
   against 74.61, sensorless 16.12 where no published method reaches). The largest further reduction I found is
   the protein target under a selection on the counted figure (15.24, Section 4b), still above 13.22. No published
   Newton-type method I tried reaches sensorless or gets near 6 on shuttle: each line-search trial costs a full pass
   (heuristic reading of Sections 2, 3, 3b).

**Best method of the lineage** (a baseline, not a candidate): `bp_ssn_bns` and its default-size form
`bp_ssn_bns_c20`; they hold the targets of six datasets between them. They count 0 datasets "better" (a published
method is compared with targets that include its own figures).

**Ingredients for the integrators.** (a) Block-norm-squares sampling of the Hessian rows, `q_i = min(s p_i, 1)`
with `p_i` proportional to `(1 - ||p_i||^2) ||x_i||^2` (the trace of the per-sample Hessian block, read free from
the residuals), Poisson inclusion with weights `1/q_i`: at a large `s` it keeps every row whose curvature matters
and drops the separated rows, which is what takes w8a from 25 (exact Newton) to 20.68 (`_bp_ssn.py`,
`draw_rows`). (b) The softmax Hessian on a row subset from `K (K - 1)/2` weighted Gram matrices
(`_bp_ssn.sampled_hessian`). (c) The sample size in units of `(K - 1) d`.

## 1. Review of `newton_exact` (agent diag_winners; file `adam/dev2/diag_winners/newton_exact.py`)

Read line by line against the roster and the textbook.
- **Algorithm.** Newton direction from the exact Hessian by Cholesky, backtracking from the unit step with
  `alpha = 1e-4`, `beta = 1/2`, at most 40 trials, stop when no decrease is representable: this is Algorithm 9.5
  with the line search of Algorithm 9.2 of Boyd and Vandenberghe, *Convex Optimization* (read on the rendered pages
  of the authors' PDF: Algorithm 9.2, book page 464, "given a descent direction `Delta x` ..., `alpha in (0, 0.5)`,
  `beta in (0, 1)`; `t := 1`; while `f(x + t Delta x) > f(x) + alpha t grad f(x)^T Delta x`, `t := beta t`";
  Algorithm 9.5, book page 487, Newton step `-grad^2 f(x)^{-1} grad f(x)`, decrement, backtracking, update). The
  stopping test of the book (Newton decrement) is replaced by the harness's stop, as for every method, and the
  cap of 40 trials is an addition. `alpha = 1e-4` is inside `(0, 0.5)` but below the range the book calls typical
  ("between 0.01 and 0.3", `beta` "between 0.1 and 0.8", book page 466); it is the constant of the roster's
  `newton_cg.py`. At a given iterate and direction a smaller `alpha` accepts every step that a larger one accepts,
  so it can only save trials, i.e. passes, in that iteration (derived from the acceptance test); its effect over a
  whole run (the iterates then differ) was not measured.
- **Charges, against `newton_cg.py` and `lbfgs.py`.** One pass for the gradient at `W_0`
  (`newton_cg.full_value_grad`); one pass per trial value (`newton_cg.full_value_residuals`, the helper that both
  roster files use, charged `n`); the next gradient from the residuals of the accepted trial, free, as in
  `newton_cg.py`; the Hessian from `K (K - 1)/2` weighted Gram matrices on all rows, one matrix pass each, the
  diagonal blocks from the zero row sums (the assembly that `sketchysaga_ssn.py` pays for on its batch). Correct
  (derived from the code). The probabilities of the Hessian are those of the residuals at the current iterate
  (free). The matrix passes of the Hessian of the step that reaches the target are in the checkpoint that records
  it. Memory noted `nK + (Kd)^2 + 5Kd`: right.
- **Numerical check.** `bp_ssn_uniform` (my engine, written independently) with `c = 1e9` (all rows, weights
  `1/n`) against `newton_exact`, seed 0, phishing, protein, mushrooms, w8a: same number of checkpoints, identical
  passes, matrix passes and updates at every checkpoint, largest relative difference of the gaps **0** (bit for
  bit), sums 19, 33, 21, 25 = the figures of the diag_winners note (command: `python3 adam/tools/cluster.py run -c 8
  -t 9 -n base_published-q -- python3 work/scan_ssn.py --datasets phishing,protein,mushrooms,w8a --methods
  newton_exact,bp_ssn_uniform --cs 1e9 --seeds 0 --points`; one run each; numerical).
- **Weakness (not a defect).** Under the count of A5.3 the full Hessian on all rows is the expensive part: on w8a
  most rows are separated (`p_i (1 - p_i)` tiny) and contribute nothing to the Hessian but are charged. The
  published block-norm-squares sampling drops them (Section 2): 20.68 against 25 on w8a (evaluator). On shuttle
  and sensorless the damped phase (steps 1/8 to 1/64, diag_winners note, Section 3) is the problem; no Hessian
  sampling fixes it (Section 2).
- **Conclusion.** Faithful and correctly charged; no corrected file. Status: derived (charges, from the code) and
  numerical (bit-for-bit agreement with an independent implementation).

## 2. Sub-sampled Newton methods: `bp_ssn_bns`, `bp_ssn_uniform`, `bp_ssn_bns_c20`

**Sources, read on the rendered pages of the arXiv PDFs.**
- Roosta-Khorasani and Mahoney, "Sub-Sampled Newton Methods I: Globally Convergent Algorithms", arXiv:1601.04737v3:
  eq. (8), page 8 (`H(x) = (1/|S|) sum_{j in S} grad^2 f_j(x)`, `S` drawn uniformly "with or without
  replacement"); Section 2.1.1 and Algorithm 1, page 10 (exact update (11a) to (11c): `p_k = -H^{-1} grad F`,
  `alpha_k` the largest `alpha <= alpha_hat` with `F(x + alpha p) <= F(x) + alpha beta p^T grad F`, "approximately
  solved using ... Armijo backtracking"; a fresh sample at every iteration); Theorem 2, page 11 (`alpha_hat = 1`,
  `0 < beta < 1/2`).
- Xu, Yang, Roosta-Khorasani, Re, Mahoney, "Sub-sampled Newton Methods with Non-uniform Sampling",
  arXiv:1607.00559v2: Algorithm 1, page 7 (`q_i = min{s p_i, 1}`, block `i` kept with probability `q_i` and
  scaled by `1/sqrt(q_i)`, `H~ = sum A_i^T A_i / q_i + Q`); block norm squares, eq. (9), page 8
  (`p_i = ||A_i||_F^2 / ||A||_F^2`); footnote 3, page 8 (the analysis is local; "to ensure global convergence, one
  can incorporate an existing globally convergent method, e.g. [RKM16b]" = arXiv:1601.04737); experiments pages
  15 to 18 (ridge logistic regression, `w_0 = 0`, CG to relative residual `1e-6`, sample size chosen from
  `{10d, ..., 1000d}`, footnote 11 page 17; selected sizes in Figure 3, page 18).

**What is implemented** (`adam/dev2/base_published/_bp_ssn.py`, function `ssn_loop`). Softmax form: per-sample
Hessian `(diag(p_i) - p_i p_i^T) (x) x_i x_i^T = A_i^T A_i` with `||A_i||_F^2 = (1 - ||p_i||^2) ||x_i||^2`
(derived; for `K = 2` it is `2 p_i0 p_i1 ||x_i||^2`, the paper's `psi'' ||x_i||^2` up to the factor). At each
iteration: probabilities of all rows from the residuals of the accepted trial (free), the sample (uniform: `s`
distinct rows without replacement, weights `1/s`; bns: Poisson inclusion with `q_i = min(s p_i, 1)`, weights
`1/(n q_i)`), the sampled Hessian plus `lam I` (exact regularizer), Cholesky, Armijo backtracking from the unit step
(`beta = 1e-4`, halving, 40 trials: the constants of `newton_cg.py`). Sample size `s = c (K - 1) d` (the paper's
`c d` for binary problems; `(K - 1) d` is the dimension of the gauge subspace). Resource rule fixed before any run:
`K d > 4096` (MNIST) is not attempted (the run makes no update; the registered run of `newton_exact` on MNIST ran out
of memory and time).

**Charges.** As `newton_exact`: one pass at `W_0`, one pass per trial value, `K (K - 1)/2 |I|/n` matrix passes per
sampled Hessian (`prob.weighted_gram` on the sampled rows), Cholesky in seconds. Checked: at `s >= n` the uniform
form equals `newton_exact` bit for bit (Section 1).

**Files and hyperparameters.** `bp_ssn_bns` and `bp_ssn_uniform`: one tuned `c`, box centred on 40 (ratio 4:
coarse 0.31 to 5120, which contains the paper's grid 10 to 1000); defaults `c = 20` (bns: geometric mean 22.1 of
the paper's selected sizes 10 d, 60 d, 20 d, 20 d, Figure 3 page 18) and `c = 200` (uniform: geometric mean 178 of
20 d, 500 d, 200 d, 500 d, same figure). `bp_ssn_bns_c20`: the same algorithm at `c = 20`, no tuned
hyperparameter (Section 4).

**Development scan before submission** (one job, `python3 work/scan_ssn.py --datasets ... --methods
bp_ssn_bns,bp_ssn_uniform --cs 0.3125,1.25,5,20,80,320 --seeds 0,1`, tuning seeds; full table
`adam/dev2/base_published/outputs/scan1_ssn_tuning_seeds.txt`). Best sum per dataset on the two tuning seeds
(passes + matrix passes): mushrooms bns `c = 5`: 11.6, 12.7; phishing bns `c = 20`: 9.98, 9.97; connect4 bns
`c = 20`: 7.09, 7.08; protein **uniform** `c = 5`: 15.4, 17.0 (bns at best 28.3 to 35.0); seismic bns `c = 80`:
11.4, 11.4; codrna, ijcnn1: 6.2 to 7.3; w8a: only the exact Hessian reaches on this grid (25); shuttle bns
`c = 80`: 76.4, 34.7 (seed to seed spread); sensorless: no configuration reaches (final gap 0.08 to 0.25).

**Evaluator's figures** (ten seeds, label published; from `dev_score.py` in the evaluator's tree at about 23:00;
selected `c` in brackets):

| dataset | old target | `bp_ssn_bns` (tuned) | `bp_ssn_bns` default (`c = 20`) | `bp_ssn_bns_c20` | `bp_ssn_uniform` (tuned) | new target |
|---|---|---|---|---|---|---|
| mushrooms | 18.5 | 17.34 (80) | 13.18 | **13.18** (11 + 2.21) | 21 (80) | 13.18 |
| phishing | 17.0 | 13.14 (21.8) | 12.54 | **12.54** (12 + 1.35) | 15.74 (104) | 12.54 |
| codrna | 4.5 | 8.13 (1396) | 7.52 | 7.52 | 12.35 | 4.5 |
| shuttle | 75.0 | **74.61** (36.7) (64 + 22.95) | 78.26 | 78.26 (8/10) | 538.5 (9/10) | 74.61 |
| ijcnn1 | 5.5 | 9.75 (1396) | 8.06 | 8.06 | 13 | 5.5 |
| protein | 33 (`newton_exact`) | **32.75** (207) (9 + 26.71) | 39.1 | 39.1 | 33 (80) | 32.75 |
| w8a | 25 (`newton_exact`) | **20.68** (75121) (13 + 7.68) | not reached | not reached | 25 (320) | 20.68 |
| seismic | 10.0 | 29.72 (1974) | 12.83 | 12.83 | 33 | 10.0 |
| connect4 | 10.0 | 14.13 (293) | 7.085 | **7.085** (6 + 1.10) | 16.05 | 7.085 |
| sensorless | none | fails | fails | fails | fails | none |
| mnist | 14 | cannot run (`K d > 4096`) | | | | 14 |
| rcv1, realsim | 9.0, 8.0 | cannot run (dense data only) | | | | |

Passes alone (A5.3 prints them): `bp_ssn_bns_c20` mushrooms 11, phishing 12, connect4 6; `bp_ssn_bns` protein 9,
w8a 13, shuttle 64. Loop seconds (evaluator's pool, indicative): `bp_ssn_bns_c20` 0.077 s (mushrooms), 0.073 s
(phishing), 0.54 s (connect4); `bp_ssn_bns` 0.60 s (shuttle), 9.5 s (protein), 3.7 s (w8a). Every figure:
numerical, development result.

**Audit.** The auditor read `bp_ssn_bns` and `bp_ssn_bns_c20` (with `_bp_ssn.py`, hashes checked) between 22:51 and
23:09: pass on the charges and on the figures, recount of seed 10 equal to the evaluator's hits (e.g. w8a 13 +
7.678 = 20.678); the papers were not opened by the auditor (reports `audits/bp_ssn_bns.md`, `audits/bp_ssn_bns_c20.md`
in the shared evaluation folder).

**Reading.** The block-norm-squares law is what makes the sampled Hessian cheap where many rows are separated
(w8a: 7.68 matrix passes against 12 for exact Newton with the same 13 passes, i.e. about 64 % of the rows per
Hessian on average if the iterations are the same twelve: derived from the counts, not traced); under the tuned
selection uniform sampling stays at or near the exact-Hessian figure (equal on mushrooms, protein, w8a; 15.74
against 19 on phishing, 16.05 against 17 on connect4, 12.35 against 13 on codrna), although on protein a small
sample does much better on the tuning seeds (`c = 5`: 15.4, 17.0), a value the passes-only selection does not choose
(Section 4). Heuristic: the gain is limited by one
full pass per Newton iteration plus one per rejected trial, so these methods cannot go below about 7 on the easy
datasets (codrna, ijcnn1: 7 to 8 passes) where SketchySAGA holds the targets.

## 3. Regularized Newton with lazy Hessians (Doikov, Chayti, Jaggi 2023): tried, not submitted

Source (rendered pages of arXiv:2212.00781v3): Algorithm 2, page 6 (`z_k = x_{pi(k)}`, `lambda_k =
sqrt(M ||grad f(x_k)||_*)`, `x_{k+1} = x_k - (grad^2 f(z_k) + lambda_k B)^{-1} grad f(x_k)`); `pi(k) = k - k mod m`,
eq. (10), page 4; norm of `B`, eq. (2), page 3; `B := A^T A` recommended for generalized linear models, page 5;
`m = d` optimal, Corollary 3.6, page 5; Section 6.1, page 7 (one factorization per snapshot); experiments page 8
(`M = 1`, `B = sum a_i a_i^T + delta I`, eq. (31)). Implemented in `adam/dev2/base_published/_bp_lazy.py` and
`bp_lazy_newton.py` (`B = I_K (x) (X^T X/n + lam I)`, one matrix pass; exact Hessian every `m` iterations; one pass
per iteration; no line search, as the algorithm). Scans (seed 0; the method is deterministic; tables in
`outputs/lazy_and_ada_scans_seed0.txt`): with the paper's `M = 1` and above nothing reaches on w8a, shuttle,
sensorless; the figures improve as `M` falls and stop improving near `M = 2^-12`; best sums: protein 29 (`M <= 2^-12`,
`m = 4`), connect4 15, phishing 19, mushrooms 23, seismic 34, w8a 39; shuttle and sensorless do not reach. **No
target is lowered** (protein 29 < 32.75 only at `m = 4`, which the passes-only selection would not choose: `m = 1`
gives 8 passes + 25 = 33). Reading (heuristic): every lazy step costs a full pass and converges linearly, while a
fresh Hessian costs `K (K - 1)/2` matrix passes only, so reuse saves little in this count. Not submitted.

## 3b. SVRN-HA and SN-HA (Derezinski 2022): tried, not submitted

**Source** (rendered pages of arXiv:2206.02702v2, "Stochastic Variance-Reduced Newton: Accelerating Finite-Sum
Minimization with Large Batches"): Algorithm 1, page 9 (SVRN-HA: Hessian estimate `H^_s` from `k` sampled
components at the outer point, running average `H~_s = s/(s+1) H~_{s-1} + 1/(s+1) H^_s`, full gradient at the outer
point; while the last Armijo step was below 1 the step is the averaged-Hessian Newton step, otherwise `t_max` inner
steps `x_{t+1} = x_t - H~_s^{-1} (g^_t(x_t) - g^_t(x~_s) + g~_s)` with `m` sampled components, then an Armijo step on
the outer direction); page 8 (`t_max = floor(log2(n/d))`, `m = floor(n/log2(n/d))`); page 9 (`k = 4d` for both
methods; SN-HA = the global phase alone).

**What is implemented** (`adam/dev2/base_published/_bp_svrn.py`, `bp_svrn_ha.py`, `bp_sn_ha.py`). The paper's `d` read
as `(K - 1) d`; uniform sampling of `k` distinct rows (the paper's experiments sample uniformly); the regularizer
exact in every Hessian; Armijo with the constants of `newton_cg.py` (the paper does not print them). No tuned
hyperparameter (the paper fixes `k`, `m`, `t_max`); the scan varies `k` only to see whether the paper's value is the
problem. **Charges**: one pass per trial value at the outer point (`newton_cg.full_value_residuals`), the gradient
free from the accepted residuals; `m` component gradients per inner step (`prob.residuals`), the reference gradients
at `x~_s` read from the stored full residuals (the stored-residual form of the roster's `lsvrg_sr`, README Section
12); `K (K - 1)/2 k/n` matrix passes per outer Hessian sample (`_bp_ssn.sampled_hessian`).

**Scan** (tuning seeds 0 and 1, one run each; `python3 adam/tools/cluster.py submit -c 12 -t 25 -n base_published-svrn
-- python3 work/scan_ssn.py --datasets sensorless,shuttle,protein,w8a,seismic,connect4,codrna,ijcnn1,phishing,mushrooms
--methods bp_svrn_ha,bp_sn_ha --key k --cs 1,4,16 --seeds 0,1`; full table
`adam/dev2/base_published/outputs/svrn_scan_tuning_seeds.txt`). At the paper's `k = 4 (K - 1) d`, SVRN-HA reaches on
codrna (9.73, 11.67), ijcnn1 (15.92, 13.93), phishing (63.3, 53.4), protein (61.2, 73.0), seismic (78.1, 93.7);
SN-HA on codrna (23.0, 25.0), ijcnn1 (31.1, 30.1), protein (95.8, 113.6), phishing on one seed (96.3). Neither
reaches on mushrooms, shuttle, w8a, connect4, sensorless (final gaps 3e-4 to 1.0 after 100 passes). The best cell
of either method on any dataset over `k` in {1, 4, 16} (connect4 SN-HA `k = 16`: 13.97; codrna SVRN-HA: 9.73) is
above the present target and above `bp_ssn_bns_c20`. **No target is lowered**; not submitted. Numerical, one run per
cell, development result.

**Reading** (heuristic, not traced). Two things act against the method at `lam = 1/n`. (i) A uniform sample of
`4 (K - 1) d` rows gives a Hessian whose small eigenvalues are close to `lam` in directions few sampled rows touch, so
the first steps are long and the Armijo search spends one full pass per halving (w8a: 94 to 100 passes for a gap
still near 1). (ii) The average gives the early Hessians, taken where the per-row curvature `p_i (1 - p_i)` is large,
the same weight as the late ones; on nearly separable data (mushrooms, w8a, connect4) the curvature at the solution
is orders of magnitude smaller, so the averaged Hessian overestimates it and the unit steps are too short (protein
SN-HA `k = 16`, seed 0: 66 outer iterations before `1e-6`, each accepting the unit step at its first trial; derived
from the counts, 67 passes = 1 + 66 trials and 127 matrix passes = 66 x 3 x 11392/17766). The SVRN inner phase helps
where the averaged Hessian is already good (codrna 9.7 against 23 for SN-HA), as the paper says.

## 4. The tuning selection and the count of A5.3

Protocol Section 5 selects the configuration with the fewest median **passes** on the tuning seeds; A5.3 and A6.2
make the figure of an added method passes **plus matrix passes**; the selection was not amended. For a knob that
trades passes for matrix passes the selection goes to the end that spends the most matrix passes for one pass less
(or for a tie broken by the interpolated crossing). Evaluator, `bp_ssn_bns`: selected `c` = 80 (mushrooms), 21.8
(phishing), 1396 (codrna, ijcnn1), 36.7 (shuttle), 207 (protein), 75121 (w8a), 1974 (seismic), 293 (connect4); its
tuned figure is above its default figure on mushrooms (17.34 / 13.18), codrna (8.13 / 7.52), ijcnn1 (9.75 / 8.06),
seismic (29.72 / 12.83), connect4 (14.13 / 7.085); below it on shuttle, protein, w8a. The evaluator's feedback says
the same. The drift is not specific to baselines: a candidate whose knob trades passes for matrix passes is
selected in the same way (e.g. a metric refreshed more often).

What I did about it, inside the rules: `bp_ssn_bns_c20`, the published default as a method with no tuned
hyperparameter (its tuned track is the method as it is). Precedent: the docstring of the roster file `lbfgs.py`
("the L-BFGS line of the tuned table is the better of the two stored tracks by passes to 1e-6"). The minimum over
two files of one family favours the methods to beat, as README Section 12 says of the Katyusha and covariance-SAGA
families: disclosed here and in the file.

What would settle it (for the orchestrator, not done): an amendment that selects every method with matrix passes on
the mean of passes + matrix passes over the tuning seeds. My emulation of that selection (script
`scripts/tune_sum.py`: the registered grid of README Section 4, coarse 8 values, extension once, 16 refined values,
seeds 0 and 1 with the stall rule, then seeds 10 to 19; the only change is the score) is in Section 4b.

### 4b. Emulated selection on the counted figure (development, my private copy, not the evaluator's)

Commands: `python3 adam/tools/cluster.py submit -c 16 -t 45 -n base_published-tsum-bns -- python3 work/tune_sum.py
--method bp_ssn_bns --datasets sensorless,shuttle,protein,w8a,seismic,connect4,codrna,ijcnn1,phishing,mushrooms` and
the same with `-c 12 -t 50`, `--method bp_ssn_uniform` (outputs `outputs/tune_sum_bp_ssn_bns.jsonl`,
`outputs/tune_sum_bp_ssn_uniform.jsonl`). 24 configurations per dataset (no extension was triggered), selection on
the mean of passes + matrix passes over seeds 0 and 1, then the median of passes + matrix passes over seeds 10 to 19
(all reported datasets reach with 10/10 except shuttle uniform 9/10). Numerical, development result; the
registered procedure is NOT this one.

| dataset | present target (evaluator) | bns, sum-selected `c`: ten-seed median | uniform, sum-selected `c`: ten-seed median |
|---|---|---|---|
| mushrooms | 13.18 | **11.93** (`c` 7.7; 11 + 0.93) | 20.93 (61.7) |
| phishing | 12.54 | 12.54 (20) | **11.71** (30.8; 10 + 1.71) |
| codrna | 4.5 | 7.26 (320) | 7.05 (61.7) |
| shuttle | 74.61 | 74.61 (36.7) | 538.5 (698; 9/10) |
| ijcnn1 | 5.5 | 8.11 (36.7) | 7.39 (147) |
| protein | 32.75 | 37.92 (73.4) | **15.24** (6.48; 9 + 6.24) |
| w8a | 20.68 | **18.35** (1280; 13 + 5.35) | 25 (320) |
| seismic | 10.0 | 11.44 (80) | 12.11 (61.7) |
| connect4 | 7.085 | **6.51** (9.17; 6 + 0.51) | 8.58 (80) |
| sensorless | none | fails | fails |

Reading. With the selection on the counted figure, five targets would fall further: mushrooms 13.18 -> 11.93,
phishing 12.54 -> 11.71, connect4 7.085 -> 6.51, protein 32.75 -> 15.24, w8a 20.68 -> 18.35 (numerical, my copy,
one emulation each; the protein value of bns shows the noise of a two-seed selection: 30.2 on the tuning seeds,
37.9 on the reporting seeds). Against the scoreboard of 22:59 this would take protein from `hyb_grow` (20.63) and
would leave the protein figures of `mf_merge1`, `adam_curv_psi` (13.22) and `table_adam_fisher` (8.72) below the
target. These are not figures of the registered procedure and lower no target until the orchestrator amends the
selection (or rejects the idea); they say how much the passes-only selection flatters the candidates on these
datasets.

## 5. Published methods considered and not implemented, or implemented and dropped

- **Ada Newton** (Mokhtari, Daneshmand, Lucchi, Hofmann, Ribeiro, NeurIPS 2016, arXiv:1605.07659v1; rendered pages
  2, 3, 4, 7, 8 read): implemented (`_bp_ada.py`, `bp_ada_newton.py`; Algorithm 1 page 4, whose box prints
  `n = max{alpha m, N}` and "until `||grad R_n(w_n)|| > sqrt(2c) V_n`", read as min and `<=` from the text of page 4
  and eq. (12)). To make the last problem the benchmark's objective with the paper's `V_n = 1/n`, `c = lam N = 1`,
  against `c = 200` in the paper's experiment (page 7) and `c > 64 (sqrt(M) + 2)^2` in Proposition 2 (page 3) for
  `alpha = 2`. Scan (seed 0, 6 configurations of `(m_0, alpha_0)`, 10 datasets; `outputs/lazy_and_ada_scans_seed0.txt`):
  the unit-step Newton stages diverge (w8a, seismic, connect4, protein at small `m_0`, ijcnn1 at small `m_0`) or the
  run stalls above `1e-2` (shuttle, codrna, phishing, sensorless); mushrooms reaches only at 102 to 140. The stalls
  come from the statistical-accuracy test (`||grad R_n|| <= sqrt(2c)/n`, i.e. 2.4e-5 on codrna at `n = N`), which
  fails at every stage: `alpha` falls to 1 and my guard (not in the paper) then accepts a growth of one row per stage,
  so the budget is spent before `n = N`; the algorithm as printed would not leave its backtracking loop. **Ada
  Newton as published does not apply at `lam = 1/n`** (numerical, consistent with the paper's condition on `c`).
  Its useful idea, Newton on a growing sample with a line search, is the design of the lineage hybrid (`hyb_grow`,
  label other), which is not a published method. Not submitted.
- **Lazy Hessians**: Section 3.
- **Marteau-Ferey, Bach, Rudi 2019** (arXiv:1907.01771; rendered pages 6, 7, 10 read, algorithm of Appendix E
  page 50 read in extracted text only): path following on `lam` with two approximate Newton steps per stage; each
  approximate step is three preconditioned conjugate-gradient iterations with the full Hessian (Algorithm 1, page
  50), i.e. one gradient pass plus three Hessian-vector passes per step in this harness's charges, with about
  `log2(mu_0/lam)` stages (15 to 20 here at `q = 1/2`; the theorem's `q_k` is closer to 1). Derived estimate: more
  than 100 passes before the last stage. Not implemented.
- **SDCA** (Shalev-Shwartz and Zhang 2013) and its minibatch or accelerated forms: not implemented (time). Its rate
  is that of SAGA in the same terms (`(n + L/lam) log(1/eps)` component gradients, recalled, not re-read); the
  roster's SAGA, SAG with line search and four loopless Katyusha files all lose to the present targets on every
  dataset. Heuristic expectation: it would lower no target. Open.
- **Trust-region Newton of LIBLINEAR** (Lin, Weng, Keerthi 2008): not implemented. Its inner solver is CG with
  full Hessian-vector products, each a full pass in this harness, as in the roster's `newton_cg` (37 to 89 passes
  where it reaches; it fails on shuttle, protein, w8a, sensorless); the trust region changes the globalization,
  not the cost of the inner solves. Heuristic expectation: no target lowered. Open.
- **Full-batch L-BFGS with a strong Wolfe line search**: not needed. The roster's `lbfgs.py` is scipy's L-BFGS-B,
  whose line search is the Fortran routine of the L-BFGS-B code (Moré-Thuente type, as its docstring says; I did
  not re-read the Fortran), with memory 30 (tuned track) and 10 (default).
- **Stochastic Newton (SN) of Kovalev, Mishchenko, Richtarik 2019** (arXiv:1912.01597v1, rendered pages 3, 4 and 15
  read): Algorithm 1, page 3 (`x^{k+1} = [(1/n) sum grad^2 f_i(w_i^k)]^{-1} [(1/n) sum (grad^2 f_i(w_i^k) w_i^k -
  grad f_i(w_i^k))]`, then `w_i^{k+1} = x^{k+1}` on a uniform subset of size `tau`); Theorem 1, page 4 (local rate
  `E W^{k+1} <= (1 - 3 tau/(4n)) W^k` for `||w_i^0 - x*|| <= mu/H`, i.e. a factor of about `e^{-3/4}` per pass of
  refreshes); Appendix E, page 15 (ridge logistic regression on madelon and a8a, `lam` in `{0, 1/(10000 n), 1/(100
  n)}`, all from `x^0 = 0`: "the incremental variant outperforms the full-batch Newton only by a slight margin and the
  stochastic method is even worse", in data passes, Hessian work not counted). Not implemented: in this count the
  method also pays `K (K - 1)/2` matrix passes per pass of refreshes (the per-row Hessian blocks change), and full
  Newton (`newton_exact`) is already above the targets of every dataset it reaches. Expectation (heuristic, supported
  by the paper's own figure): no target lowered. **SAN** (Chen, Yuan, Garrigos, Gower): not opened, not implemented.
  Open.

## 6. What was not checked

- Boyd and Vandenberghe: pages 464, 466 and 487 opened (Section 1); the effect of `beta = 1/2` against other
  values of the book's range on the count was not measured.
- The evaluator's figures of `bp_ssn_uniform` and `bp_ssn_bns` are as of about 23:00; the scoreboard may change as
  other lineages add baselines.
- No figure at `lam = 1e-2/n`, at `1e-9` beyond what `dev_score.py` prints, or in protocol seconds (pool seconds
  only).
- The block-norm-squares sampler draws with the seed's second stream; the spread over seeds on shuttle (40 to 119)
  and phishing (10 to 20) was not analysed.
- Second reading (A6.2): the auditor read `bp_ssn_bns` and `bp_ssn_bns_c20` with `_bp_ssn.py` (verdict pass on the
  charges and the figures; recounts of seed 10 equal to the evaluator's hits; the two papers not opened by the
  auditor; flags: w8a selected at `c` = 75121, far outside the paper's grid, so the method is exact Newton on the
  rows that carry curvature there; w8a and shuttle lowered by less than one checkpoint spacing). Nobody has read
  `bp_ssn_uniform` (it sets no target) or my reading of the papers' pages. The auditor's own five-seed emulation of
  a selection on the sum (w8a 18.35, connect4 6.55) agrees with mine of Section 4b (18.35, 6.51; independent script,
  different reporting seeds).
- SAN (Chen, Yuan, Garrigos, Gower), SDCA and LIBLINEAR's TRON were neither opened nor implemented; their
  expectations in Section 5 are heuristic.
- SVRN-HA / SN-HA: only the tuning seeds, one run per cell; the reading of their failure (Section 3b) is not traced
  iteration by iteration; the paper's own regularization in its experiments was not compared with `lam = 1/n`.

**Jobs.** All my jobs have ended (ids 2224, 2386, 2493, 2735, 2743, 3121; 2376 was a mistaken submission that I
cancelled). Nothing of this lineage is queued or running when the note is handed over.
