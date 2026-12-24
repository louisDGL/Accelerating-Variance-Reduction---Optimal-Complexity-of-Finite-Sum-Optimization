# Second round, lineage base_published: raising the bar with published methods

Agent of round 1 of the lineage, 23 Dec 2026 from 22:38 (Sections 0 to 6); agent of round 2 from 23:23 (Section 0R
and Section 7, which supersede Section 0 where they differ). Every figure on the 13 counted datasets is a
**development result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic, open,
refuted.

## 0R. Overview of round 2 (read this first)

**Choice.** Option (a) of the task: push the lineage (published methods missing from the roster), because the
scoreboard shows the bar far below the leaders (the first six methods count 12 or 13 of 13 at 23:17). No candidate
is designed here.

**What round 2 found (development results; the evaluator's ten-seed figures of the four round-2 submissions were
still pending at the time of writing, Section 7).**
1. **LIBLINEAR's dual coordinate descent for logistic regression (solver `-s 7`; Yu, Huang, Lin 2011), which is
   SDCA-Perm for the log loss of Shalev-Shwartz and Zhang (2013) with an exact inner Newton solver, is far below three
   present targets** on my runs of the tuning seeds: mushrooms **5.0** passes (seed 0; target 13.18), rcv1 **5.5** and
   **5.5** (seeds 0, 1; target 9.003), realsim **5.5** and **5.5** (seeds 0, 1; target 8.0). No matrix pass. It is
   also below the best candidate figures of the 23:17 scoreboard on these three datasets (mushrooms 9.546 except
   `tad_floor` 4.013; rcv1 6.005; realsim 5.501, against which 5.5 is a tie to within the checkpoint resolution).
   It fails on phishing and w8a (gap 3e-5 and 1e-2 after 100 passes) and is slow on codrna (22) and ijcnn1 (89).
   File `bp_dcd_lr` (binary only), submitted as `1223-234215_base_published_bp_dcd_lr`, label published.
2. **It is sequential (one row per update, batch size 1), as published.** The protocol fixes `b = 128` for the
   stochastic methods (Section 2); its Section 6, item 11, lists scikit-learn's `sag` and `saga` solvers, which are
   also sequential, "in seconds and epochs". Whether a batch-1 published method may set a target of the `b = 128`
   table is a decision for the orchestrator. The count (passes) does not depend on the batch size; the advantage
   of this method comes from updating after every row with an exact one-dimensional solve, which a `b = 128` method
   cannot do. The seconds of my Python loop over single rows are not comparable (LIBLINEAR is compiled).
   **Settled at `b = 128` (Sections 7.10 and 7.11):** the published mini-batch form of the same dual update
   (mini-batch SDCA, Takac, Richtarik, Srebro 2015: each row of the batch solves LIBLINEAR's one-dimensional problem
   with `||x_i||^2` scaled by a factor `beta`, updates summed) **keeps the advantage at the protocol's batch size when
   its batches are reshuffled and `beta` is tuned**: seed 0, mushrooms **7.50** (`beta` = 1.5), rcv1 **5.506**, realsim
   **5.501** (`beta` 1.5 or 2), against targets 13.18, 9.003, 8.0 and leaders 9.546, 6.005, 5.501. With the paper's
   own sampling (independent subsets) and its safe `beta` it needs 14.0 and 12.0 on rcv1 and realsim; with
   reshuffling and the safe `beta`, 9.005 (estimate charged) and 6.501. File `bp_mbsdca` (one tuned hyperparameter,
   `beta`, centred on the paper's safe value), submitted as `1224-002722_base_published_bp_mbsdca`. If its
   ten-seed figures confirm, the three targets fall without admitting a batch-1 method. **Ten-seed medians in my
   copy** (registered procedure, Section 7.11): mushrooms **7.752** [7.504, 9.001] 8/10, rcv1 **5.506** [5, 5.506],
   realsim **5.501** [5.501, 5.501]; the leader `ms_adam_one_v2` would lose mushrooms (9.546) and rcv1 (6.005) and be
   level on realsim (5.501) to the printed precision.
3. The multinomial (maximum-entropy) form of the same paper (`bp_dcd_me`, Algorithms 6 and 7) reproduces the binary
   solver on mushrooms and codrna (5.0 and 23 against 5.0 and 22, seed 0) and **lowers no multiclass target**: on
   seed 0 it fails on protein, seismic, connect4 and shuttle within 100 passes and needs 33 on MNIST (target 14).
4. Round 1's results stand (Section 0 below): `bp_ssn_bns` and `bp_ssn_bns_c20` hold six targets; the registered
   tuning selects on passes alone (decision still needed, Section 4).
5. Two more published methods, both submitted (low priority), **lower no target**: Newton-CG with dynamic sampling
   (Byrd, Chin, Nocedal, Wu 2012; `bp_dss_ncg`, Section 7.6; best seed-0 figures codrna 14.0, ijcnn1 11.1) and TRON,
   LIBLINEAR's trust-region Newton method (Lin, Weng, Keerthi 2008; `bp_tron`, Section 7.9; 31 to 90 passes where it
   reaches, the class of the roster's `newton_cg`).
6. **Ill track** (Section 7.8, my copy, ten seeds): the published Newton-type methods reach where the stored ill
   targets say "none reaches" (`newton_exact`: shuttle 514 counted, protein 37, w8a 29; `bp_ssn_bns_c20`: protein
   48.68) and `bp_dcd_lr` takes mushrooms from 20 to 4.0. The evaluator's ill scoreboard should include them before
   the ill count breaks a tie (A6.4).
Files of the lineage: `adam/dev2/base_published/` (method files and engines exactly as submitted, scripts in
`scripts/`, printed tables in `outputs/`). Commands are run from the root of the private copy of base_published
unless said otherwise; "evaluator" = the figures of the evaluator's tree (`python3 adam/tools/dev_score.py --methods
M` run in the evaluator's private copy, read-only), ten-seed medians of the registered procedure (tuning on seeds 0
and 1, reporting seeds 10 to 19), passes + matrix passes to `1e-6` (A5.3).

## 0. Overview of round 1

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

## 7. Round 2: dual coordinate descent (LIBLINEAR `-s 7`, SDCA for the log loss, and its maximum-entropy form)

### 7.1 Sources (rendered pages read)

- Yu, Huang, Lin, "Dual coordinate descent methods for logistic regression and maximum entropy models", Machine
  Learning 85 (2011) 41-75, authors' PDF (www.csie.ntu.edu.tw/~cjlin/papers/maxent_dual.pdf). Page 2: primal (1)
  `min_w (1/2) w^T w + C sum_i log(1 + exp(-y_i w^T x_i))` and dual (2)-(3) `min (1/2) alpha^T Q alpha + sum alpha_i log
  alpha_i + (C - alpha_i) log(C - alpha_i)`, `0 <= alpha_i <= C`, `Q_ij = y_i y_j x_i^T x_j`. Page 7: sub-problem (18)
  `g(z) = (c1 + z) log(c1 + z) + (c2 - z) log(c2 - z) + (a/2) z^2 + b z`, `c1 = alpha_i`, `c2 = C - alpha_i`, `a = Q_ii`,
  `b = (Q alpha)_i`. Page 8: `w(alpha) = sum y_i alpha_i x_i`, (22)-(24). Page 11: Algorithm 3 and (30). Page 12:
  the reformulation on the distance to the nearer bound, (31)-(34). Page 13: Algorithm 4 (choice of `t` by `z_m` against
  `-b/a`, start (35), Newton on `g_t`, `Z <- xi Z` when `Z + d <= 0`). Page 14: Algorithm 5 and the initial point (36).
  Page 21: the settings of the experiments (`eps1 = 1e-3`, `eps2 = 1e-8`, random permutation at every outer iteration,
  `xi = 0.1`, inner stop `|g_t'(Z_t)| <= eps'` with `eps' = 1e-2` reduced gradually to `1e-8`). Maximum entropy: primal
  (5), page 3; dual (38)-(40), page 15; (42)-(44), page 16; Algorithm 6 and (47), page 17; (48)-(49) and Algorithm 7,
  page 18; (50)-(51), page 19; `eps = 1e-10` in (51) for the experiments, page 24.
- LIBLINEAR, `linear.cpp`, function `solve_l2r_lr_dual` (github.com/cjlin1/liblinear, master; read as text, never
  executed): initial `alpha_i = min(1e-3 C, 1e-8)`; the choice of `g_1` or `g_2` by the sign of
  `0.5 a (alpha'_i - alpha_i) + b`; start `z = alpha_old`, times 0.1 when `C - z < C/2`; at most 100 inner Newton steps;
  `eps'` divided by 10 after an outer iteration with at most `l/10` inner Newton steps, floor `min(1e-8, eps)`.
- Shalev-Shwartz and Zhang, "Stochastic dual coordinate ascent methods for regularized loss minimization", JMLR 14
  (2013) 567-599 (JMLR PDF). Procedure SDCA-Perm, journal page 576 (a fresh random permutation per epoch, step (*)
  "find `Delta alpha_i` to increase dual"); Section 6.2, journal page 577: for the log loss, `phi_i^*(-a) = a y_i log(a
  y_i) + (1 - a y_i) log(1 - a y_i)`, step (*) "does not have a closed form solution", start from an approximate
  solution "and further use several steps of Newton's update". **Reading** (derived): LIBLINEAR's solver is
  SDCA-Perm for the log loss with an exact one-dimensional Newton solve (the two duals coincide up to the scaling
  `alpha_LIBLINEAR = C a`); no separate SDCA file is needed. The closed-form steps of SDCA (Options of its later
  papers) are slower than the exact solve by construction and were not implemented.

### 7.2 What is implemented

`adam/dev2/base_published/_bp_dcd.py` and `bp_dcd_lr.py` (binary), `_bp_dcd_me.py` and `bp_dcd_me.py` (all `K`;
the multinomial form). Everything below is in the docstrings.
- **The benchmark as LIBLINEAR's problem** (derived). For `K = 2` the softmax loss depends on `w = W_1 - W_0` only and
  the regularizer is smallest at `W_0 = -W_1`, where `||W||_F^2 = ||w||^2/2`; with `W = (-w/2, w/2)`,
  `(2/lam) F = C sum log(1 + exp(-y_i w^T x_i)) + (1/2) ||w||^2`, `C = 2/(lam n)` (2 on the main track, 200 on the ill
  track). The multinomial form uses `f(x, y) = e_y (x) x`, `P(x_i) = 1/n`, `sigma^2 = 1/lam`, which makes (5) exactly
  the benchmark objective for every `K`.
- **Charges.** Per coordinate step: `prob.residuals` on the row (one component gradient); the margin (or the logits up
  to a constant) is read from the probabilities (the residual of a class other than the label is its probability
  exactly); when the label's probability is below `1e-6` or a probability is 0, the margin is read instead by
  `prob.project` of the row (charged `r/(2K)` more: 1/4 gradient for the margin, 1/2 for the `K` logits), counted in
  the engine's `LAST["fallbacks"]`; the update by `prob.backproject` on the same row (no charge). One epoch = one pass;
  no matrix pass. `Q_ii = ||x_i||^2` from `prob.feature_stats`.
- **Deviations, all stated in the files.** (i) The initial point: the harness starts at `W_0 = 0`; a row not yet visited
  holds `alpha_i = 0` (binary) or `onehot/n` (multinomial) in `W`, its first visit solves the sub-problem as LIBLINEAR
  would from its initial value (the term `W` lacks is added to `b`), and `W` then receives the whole new `alpha_i`. This
  avoids the pass LIBLINEAR's initial `w = sum y_i alpha_i x_i` would cost (in favour of the baseline). (ii) A
  floating-point floor `1e-300` on the inner variable (LIBLINEAR would produce NaN after an underflow). (iii) The
  multinomial form only: the paper's "if `max_y G_y = min_y G_y`, break" (Algorithm 6) is read as `max G - min G <= eps'`
  with at most 100 pair updates per row, and the `eps'` schedule of the binary solver is used (the paper gives none for
  its ME experiments).
- **No tuned hyperparameter** (LIBLINEAR's solver has none: `C` is the problem's). Tuned track = default track = the
  method as it is. Deterministic given the seed (permutations from the seed's second stream).
- **Batch size 1** (sequential), as published; `prob.b` is not used.

### 7.3 Development runs (mine; tuning seeds only)

Command (from the root of the private copy): `python3 adam/tools/cluster.py submit -c 8 -t 50 -n base_published-dcd1 --
python3 work/diag_dcd.py rcv1,realsim,w8a,phishing 0,1` and `... run -c 4 -t 9 ... python3 work/scan_ssn.py --datasets
mushrooms,phishing,codrna,ijcnn1 --methods bp_dcd_lr --seeds 0` (scripts in `adam/dev2/base_published/scripts/`).
One run per cell, passes to `1e-6` (the first checkpoint at or below it), main track:

| dataset | target (scoreboard 23:17) | `bp_dcd_lr` seed 0 | seed 1 | gap after 100 passes if not reached | best candidate at 23:17 |
|---|---|---|---|---|---|
| mushrooms | 13.18 | **5.0** (1e-9 at 25) | | | 4.013 `tad_floor`, 9.546 the leaders |
| phishing | 12.54 | fails | fails | 3.05e-5, 2.93e-5 | 5.966 |
| codrna | 4.501 | 22 | | | 2.205 |
| ijcnn1 | 5.502 | 89 | | | 2.575 |
| w8a | 20.68 | fails | fails | 2.6e-2, 1.2e-2 | 13.25 |
| rcv1 | 9.003 | **5.5** (1e-9 at 10) | **5.5** (10) | | 6.005 |
| realsim | 8.0 | **5.5** (1e-9 at 10) | **5.5** (10) | | 5.501 |

Why it fails on phishing and w8a (numerical, from `LAST`): `eps'` never leaves `1e-2`, because every epoch makes more
than `n/10` inner Newton steps (phishing: 1.62e6 steps in 99 epochs, 16,400 per epoch for `n` = 11,055), and the primal
gap of `w(alpha)` oscillates (phishing seed 0: 9.6e-3 at 20 passes, 1.3e-2 at 25, 2.6e-3 at 30). This is LIBLINEAR's
rule as written; it is not tuned here. On w8a 3,944 margins were read by the fallback (`p` of the label below `1e-6`).

The multinomial form (`python3 adam/tools/cluster.py submit -c 10 -t 40 -n base_published-me2 -- python3
work/diag_dcd.py shuttle,connect4,protein,seismic,sensorless,codrna,phishing,ijcnn1,mnist 0 bp_dcd_me 1e-6`, seed 0):
mushrooms 5.0 (binary solver 5.0, gap 7.075e-7 against 7.061e-7), codrna 23 (22), ijcnn1 89 (89), MNIST 33 (target
14); not reached within 100 passes: phishing, protein (primal gap still 0.34 at 50 passes), seismic, connect4, shuttle.
It lowers no target; the agreement with the binary solver on three datasets is a check of both engines (numerical).

### 7.4 Ten-seed medians in my copy (registered procedure run by the driver of my private copy; not the evaluator's)

Command: `python3 adam/bench/drive.py submit --stage A --methods bp_dcd_lr --only mushrooms,rcv1,realsim,codrna,phishing
--max-jobs 5 --cores 10 --minutes 50`, then `python3 adam/tools/dev_score.py --methods bp_dcd_lr` (root of the private
copy). The method has no tuned hyperparameter, so the procedure is the ten reporting seeds 10 to 19. Passes to `1e-6`,
median [min, max], seeds reaching; no matrix pass; loop seconds of the median run (Python loop over single rows):

| dataset | target | `bp_dcd_lr` | at `1e-9` (target at `1e-9`) | loop s (target holder's) |
|---|---|---|---|---|
| mushrooms | 13.18 | **5.5** [4.5, 6.5] 10/10 | 22 (14.37): not better | 1.58 (0.077) |
| phishing | 12.54 | not reached 0/10 | not reached | |
| codrna | 4.501 | 22.5 [19, 26] 10/10 | 41 (7.502) | 34.7 |
| rcv1 | 9.003 | **5.5** [5.5, 5.501] 10/10 | **11** (14): better | 53.8 (6.5) |
| realsim | 8.0 | **5.5** [5.5, 5.5] 10/10 | **11** (13.03): better | 120 (12.0) |

`dev_score.py` prints: better than the best published method on 3 of the 5 datasets run (mushrooms, rcv1, realsim),
2 at `1e-9` (rcv1, realsim). Status: numerical, development result, my copy (the evaluator's figures are the ones
that count, A6.3). Loop seconds: 10 to 20 times those of the target holders (Python loop over single rows).

### 7.5 Is a batch-1 published method admissible as a target? (for the orchestrator)

For: the protocol counts passes, which do not depend on the batch size; Section 6, item 11 of the protocol already
lists sequential solvers (scikit-learn's `sag`, `saga`) as references "in seconds and epochs"; LIBLINEAR is what a
practitioner runs on this exact problem (its default `C = 1` is this benchmark's `lam = 1/n` up to the factor 2 of the
softmax parametrization). A referee would ask for it. Against: Section 2 of the protocol fixes `b = 128` for the
main table, and the second-round methods are held to it; the gain of the dual method comes precisely from updating
after every row with an exact one-dimensional solve, which no `b = 128` method can do; a minibatch form of the same
dual update (mini-batch SDCA with a safe aggregation) has to damp each coordinate by a factor that grows with `b`
(about `b` for dense data; heuristic, from the expected-separable-overapproximation argument, not measured here).
Suggestion (not a decision): print both counts, with and without batch-1 published methods among the targets, as
A5.3 does for the matrix passes.

### 7.6 Newton-CG with dynamic sampling (Byrd, Chin, Nocedal, Wu 2012): implemented, lowers no target

Source: "Sample size selection in optimization methods for machine learning", Mathematical Programming 134 (2012)
127-155, authors' PDF, rendered pages 4 to 6 and 15 to 19 read: the norm test (3.9) on the sample variance (3.6) and
the new size (3.12), page 5; Algorithm 3.1, page 6 (a new sample of the same size at every iteration while the test
holds, page 4); Algorithm 5.1 (CG stopped by the variance of the sampled Hessian-vector products, computed once at the
start), page 17; Algorithm 5.2 (Wolfe conditions on `J_S`, `|H| = R |S|`), page 18; `R = 0.1`, `S_0` = 1 % of the
data, `theta = 0.5`, page 19. Files `_bp_dss.py`, `bp_dss_ncg.py`: tuned `R` (centre 0.1) and `theta` (centre 0.5,
kind log1m), default the published values; not in the paper and chosen before any run: Wolfe constants 1e-4 and 0.9,
a bisection Wolfe search, uniform sampling without replacement, a cap of `2 K d` CG iterations. Charges: every
function value, gradient and Hessian-vector product as component gradients (`|S|` or `|H|` per evaluation; function
values by the sampled form of the helper of `newton_cg.py`); no matrix pass. Submitted as
`1223-235851_base_published_bp_dss_ncg` (low priority).

Development scan (seed 0, one run per cell; `python3 adam/tools/cluster.py submit -c 16 -t 35 -n base_published-dss1 --
python3 work/scan_ssn.py --datasets ... --methods bp_dss_ncg --grid '[{"R":0.1,"theta":0.5},{"R":0.2,"theta":0.5},
{"R":0.8,"theta":0.5},{"R":0.1,"theta":0.75},{"R":0.1,"theta":0.0}]' --seeds 0`), best of the five configurations:
codrna 14.0, ijcnn1 11.1, mushrooms 27.1, phishing 66.8, connect4 19.8, seismic 75.9, rcv1 17.9, realsim 24.6; no
configuration reaches on shuttle, protein, w8a, sensorless, MNIST. **No target lowered.** Why (numerical, engine
diagnostics, seed 0, published `R`, `theta`): the sample reaches all rows after 6 to 15 iterations (codrna: 596, 2810,
9196, 13396, then 59535), every step is accepted at the unit length on codrna and ijcnn1 (on mushrooms 13 of 41
steps are shortened to 1/8 to 1/2), but the variance-based CG test stops CG after 1 to 5 iterations, so the steps are poor Newton steps and each costs a full pass once the sample is complete (codrna: 15
iterations, mushrooms: 41).

### 7.7 Considered and not implemented (round 2)

- **LIBLINEAR's present primal solver (`-s 0`, version 2.40 and later)**: a line-search Newton method with
  preconditioned CG (`newton.cpp` of the public code, read as text: preconditioner `(1 - 0.01) I + 0.01 diag(H)`, CG
  tolerance `min(eps_cg, sqrt(||g||_{M^-1}))`, Armijo constant 0.01, halving, at most 20 trials). Not implemented: its
  predecessor, the trust-region Newton method of the 2008 paper, is implemented in 7.9 and lands in the class of the
  roster's `newton_cg`; a diagonal preconditioner can at best cut the CG iterations, each a full pass, and the
  targets are 3 to 10 times lower (heuristic). No paper behind `newton.cpp` was opened.
- **Mini-batch SDCA at `b = 128`** (the protocol's batch size): see 7.5; expected to be slower than the sequential
  form by a factor that grows with `b` on dense data (heuristic). Not implemented.
- **SAN** (Chen, Yuan, Garrigos, Gower), **Kovalev et al.'s stochastic Newton**: as in Section 5 (not opened in round
  2).

### 7.8 The ill track (`lam = 1e-2/n`): published baselines that the ill scoreboard does not have yet

At 23:17 the evaluator's ill scoreboard had two methods on two datasets and its targets are the stored stage-B
cells, with "none reaches" on shuttle, protein, w8a and sensorless; A6.4 breaks ties with the count at
`lam = 1e-2/n`. My copy's driver (`python3 adam/bench/drive.py submit --stage B --methods
bp_ssn_bns_c20,newton_exact,bp_dcd_lr --skip mnist,news20 ...`, then `python3 adam/tools/dev_score.py --lam ill
--methods bp_ssn_bns_c20,newton_exact,bp_dcd_lr`; ten reporting seeds, no tuned hyperparameter in any of the three;
development, my copy, NOT the evaluator's), passes + matrix passes to `1e-6`:

| dataset | ill target (stored) | `bp_dcd_lr` | `bp_ssn_bns_c20` | `newton_exact` | `bp_tron` (one run, deterministic) |
|---|---|---|---|---|---|
| mushrooms | 20 (`lbfgs`) | **4.0** [3.5, 4] 10/10 | **16.63** [15.57, 17.5] | 27 | 78 |
| phishing | 20 (`table_adam`) | not reached 0/10 | 21.89 [17.22, 29.59] | 23 | not reached |
| codrna | 4.501 (`sketchysaga_nys`) | not reached 0/10 | 7.017 [7.016, 9.021] | 13 | 42 |
| shuttle | none reaches | (binary only) | not reached 0/10 | **514** (73 + 441; reaches within 100 passes) | not reached |
| ijcnn1 | 5.502 (`sketchysaga_ssn`) | not reached 0/10 | 8.062 [7.053, 8.063] | 13 | 40 |
| protein | none reaches | (binary only) | **48.68** [32.98, 70.52] | **37** (10 + 27) | not reached |
| w8a | none reaches | not reached 0/10 | not reached 0/10 | **29** (15 + 14) | not reached |
| seismic | 11 | (binary only) | 12.84 [11.76, 17.06] | 33 | not reached |
| connect4 | incomplete | (binary only) | 7.085 [7.073, 7.1] | 17 | 37 |
| sensorless | none reaches | (binary only) | not reached 0/10 | not reached 0/10 | not reached |
| rcv1, realsim | incomplete | not reached (seed 0 only: gap 6e-5 and 5e-5 after 65 passes) | running at hand-over time | running | not reached |

The `bp_tron` column: `python3 adam/tools/cluster.py submit -c 14 -t 20 -n base_published-tronill -- env LAM=ill
python3 work/diag_dcd.py <13 datasets> 0 bp_tron 1e-9`; one run of a deterministic method (the ten seeds would give
the same figure). The `bp_dcd_lr` rcv1 and realsim entries: `... -n base_published-dcdill -- env LAM=ill python3
work/diag_dcd.py mushrooms,phishing,w8a,ijcnn1,codrna,rcv1,realsim 0` (seed 0; mushrooms 4.5 there, the other six not
reached in 100 passes: numerical, one seed; at `C = 200` the primal gap of `w(alpha)` oscillates between 0.04 and
0.45 on codrna and ijcnn1 after 15 passes, and `eps'` stays at `1e-2` in the first 60 epochs, the part of the
schedule the script prints, as on phishing at the main track).

Reading: on the ill track the published Newton-type methods would set targets where none exists (protein 37,
shuttle 514) and the dual method would take mushrooms from 20 to 4.0 (the two methods on the ill scoreboard at
23:17 have 13.51 and 14.77 there). The evaluator should run these baselines at `lam = 1e-2/n` before the ill count
is used to break a tie.

### 7.9 TRON, the trust-region Newton method of LIBLINEAR (Lin, Weng, Keerthi 2008): implemented, lowers no target

Sources: Lin, Weng, Keerthi, "Trust region Newton method for large-scale logistic regression", JMLR 9 (2008)
627-650, JMLR PDF, rendered pages 631 (Algorithm 1, ratio (8), acceptance (9), radius intervals (10)), 632
(Algorithm 2: CG with the stop (12) `||r|| <= xi ||g||` and the boundary step (13)) and 635 (`Delta_0 = ||grad
f(w_0)||`, `eta_0 = 1e-4`, `eta_1 = 0.25`, `eta_2 = 0.75`, `sigma_1 = 0.25`, `sigma_2 = 0.5`, `sigma_3 = 4`, `xi = 0.1`;
the choice of `Delta_{k+1}` inside (10) is deferred to Lin and More 1999, not opened). That choice is taken from the
authors' code, LIBLINEAR 1.94 `tron.cpp` (github.com/cjlin1/liblinear, tag v194, read as text: the release of the
paper's algorithm, before the preconditioner of later releases), functions `TRON::tron` and `TRON::trcg`.

Files `_bp_tron.py`, `bp_tron.py` (copies in `adam/dev2/base_published/`). No tuned hyperparameter, deterministic.
Charges: one pass per function value (the helper of `newton_cg.py`) and per Hessian-vector product; the gradient of an
accepted point comes from the residuals of its function value at no extra charge; no matrix pass. One choice: TRON's
only scale-dependent constant, `Delta_0`, is taken on LIBLINEAR's scaling of the objective (`f = F/lam`, i.e.
`Delta_0 = ||grad F(W_0)||/lam`); for `K = 2` this makes the iterates those of LIBLINEAR's binary TRON without bias
(derived in the engine's docstring, not checked against the binary), and in practice the first CG step is inside the
region on every dataset (the region binds only on shuttle, sensorless, MNIST and once on seismic and protein).
Submitted as `1224-000929_base_published_bp_tron` (low priority).

Development run (`python3 adam/tools/cluster.py submit -c 16 -t 40 -n base_published-tron1 -- python3
work/diag_dcd.py <13 datasets> 0 bp_tron 1e-9`, seed 0; the method is deterministic, so the ten reporting seeds would
give the same figure), passes to `1e-6`, main track, against the roster's line-search `newton_cg` (stage A table,
ten-seed median, identical seeds) and the target:

| dataset | `bp_tron` | `newton_cg` | target |
|---|---|---|---|
| mushrooms | 63 | 75 | 13.18 |
| phishing | 90 | 89 | 12.54 |
| codrna | 42 | 41 | 4.501 |
| ijcnn1 | 40 | 37 | 5.502 |
| connect4 | 37 | 41 | 7.085 |
| rcv1 | 31 | 47 | 9.003 |
| realsim | 44 | 53 | 8.0 |
| shuttle, protein, w8a, seismic, sensorless, MNIST | not reached in 100 passes | not reached | |

**No target lowered** (numerical, one run of a deterministic method, my copy). CG iterations per outer iteration grow
from 2 to 4 at the start to 10 to 30 near the end (`LAST["cg"]`), each a full pass, so the trust region changes the
count by at most a factor 1.5 either way against `newton_cg` (rcv1 31 against 47, ijcnn1 40 against 37); the
globalization is not what keeps these methods above the targets, the full pass per Hessian-vector product is
(heuristic reading). This settles the heuristic expectation of Sections 5 and 7.7 for this method.

### 7.10 The dual method at the protocol's batch size: the sampling, not the batch size, costs the advantage (development experiments)

Question of 7.5: does the advantage of `bp_dcd_lr` survive at `b = 128`? Source: Takac, Richtarik, Srebro,
"Distributed mini-batch SDCA", arXiv:1507.08322v1 (2015), rendered pages 3 to 5: the update (2) (each row of the
batch solves the one-dimensional dual problem with `||x_i||^2` replaced by a weight `v_i`, all from the same
`w_alpha`, updates summed; Algorithm 1, page 4), "standard mini-batch SDCA" (uniform subsets of size `b`, page 3),
and the safe weights of page 5, `v_i = (1 + (b - 1)(n sigma^2 - 1)/max(1, n - 1)) ||x_i||^2`, `sigma^2` the largest
eigenvalue of the row-normalised Gram matrix over `n` ("we can estimate it using e.g. power method"). The same page
prints a sparse variant whose factor uses `||x_i||_0` (the non-zeros of the row), which I read as a misprint for the
non-zeros of the feature columns (with the row count, two identical rows of one non-zero each would get the unsafe
weight `||x_i||^2`); not used.

Files `_bp_msdca.py`, `bp_msdca_dev.py` (copies in `adam/dev2/base_published/`; the option `perm` was added after the
first run below), **development only, not submitted**:
the constant `n sigma^2` is computed by an **uncharged oracle** (power iteration on the data), which favours the
method; the one-dimensional problems are solved by LIBLINEAR's Algorithm 4 with `a = v_i` to `|g'| < 1e-8` (the paper's
argmax is exact); initial point and charges as in `bp_dcd_lr` (`b` component gradients per iteration).

Runs (`python3 adam/tools/cluster.py submit -c 8 -t 30 -n base_published-msdca1 -- python3 work/diag_dcd.py
mushrooms,rcv1,realsim,phishing,w8a,codrna,ijcnn1 0 bp_msdca_dev 1e-9 '{}'`, seed 0, `b = 128`, main track; passes to
`1e-6`):

| dataset | `n sigma^2` (oracle) | factor `v_i/||x_i||^2` | mini-batch SDCA, `b = 128` | `bp_dcd_lr` (`b = 1`), ten-seed median | target |
|---|---|---|---|---|---|
| rcv1 | 449 | 3.81 | 14.0 | 5.5 | 9.003 |
| realsim | 921 | 2.62 | 12.0 | 5.5 | 8.0 |
| mushrooms | 2192 | 35.3 | not reached in 100 passes | 5.5 | 13.18 |
| phishing | 5357 | 62.5 | not reached | not reached | 12.54 |
| ijcnn1 | 5597 | 15.2 | not reached (gap 6.4e-3 at 95) | 89 (seed 0) | 5.502 |
| w8a | 3888 | 10.9 | not reached (gap 2.5e-2 at 95) | not reached | 20.68 |
| codrna | 56919 | 122 | not reached (gap 1.0e-2 at 95) | 22.5 | 4.501 |

Check of the engine: with `b = 1` (factor 1, uniform sampling with replacement across iterations, tolerance `1e-8`)
it gives mushrooms 6.5 (seed 0), against 5.0 for `bp_dcd_lr` on the same seed (permutations and LIBLINEAR's
tolerance schedule) and 5.5 [4.5, 6.5] over its ten seeds.

**Reading, first version, REFUTED by the next runs** (kept for the record): "at the protocol's batch size the published
mini-batch form is above the targets on all seven binary datasets; the advantage of `bp_dcd_lr` is an advantage of
sequential updates". What the runs below show instead (numerical, seed 0): the loss came from the paper's sampling,
not from the batch size.

Sampling and tolerance, separated (`... -n base_published-msdcaA/B/C -- python3 work/diag_dcd.py ... 0 bp_msdca_dev
1e-9 '{"perm": true}'`, `'{"perm": true, "schedule": true}'`, `'{"perm": true, "b": 1}'`; the option `perm` draws the
batches as consecutive blocks of a fresh permutation per pass, the harness's "rr"), oracle safe factor:

| dataset | `b = 128`, independent subsets (paper) | `b = 128`, reshuffled | `b = 128`, reshuffled, LIBLINEAR's tolerance schedule | `b = 1`, independent draws | `b = 1`, reshuffled |
|---|---|---|---|---|---|
| rcv1 | 14.0 | **8.006** | 8.006 | 11.0 | 5.5 |
| realsim | 12.0 | **6.001** | 6.001 | | |
| mushrooms | not reached | not reached | not reached | 6.5 | 5.0 |
| codrna | not reached | | | 21.0 | |

So reshuffling halves the passes at both batch sizes (rcv1: 11.0 to 5.5 at `b = 1`, 14.0 to 8.0 at `b = 128`), the
inner tolerance does not matter, and at `b = 128` the remaining cost is the safe factor. A scan of the factor with
reshuffled batches (`... -n base_published-msdcascan -- python3 work/scan_ssn.py --datasets
mushrooms,rcv1,realsim,phishing,w8a,codrna,ijcnn1 --methods bp_msdca_dev --grid <beta in 0.5 ... 64, perm> --seeds 0`)
gives rcv1 5.5 and realsim 5.5 for every `beta` from 0.5 to 2 (6.5 and 7.0 at 3; 8.0 at 4), mushrooms 8.0 at 1.5
and 9.0 at 2 (diverges at 1 and below), and no value reaches on phishing, codrna, ijcnn1, w8a. This led to the method
of 7.11.

### 7.11 `bp_mbsdca`: mini-batch SDCA at `b = 128` (submitted; three targets may fall at the protocol's batch size)

Files `_bp_mbsdca.py`, `bp_mbsdca.py` (copies in `adam/dev2/base_published/`; submitted as
`1224-002722_base_published_bp_mbsdca`, label published). Everything is in the engine's docstring:
- **Method**: Algorithm 1 of Takac, Richtarik, Srebro (arXiv:1507.08322v1, page 4) with the update (2) (page 3) and
  weights `v_i = beta ||x_i||^2` (the paper's own form, "proportional to the squared magnitudes", page 3); for the log
  loss (2) is LIBLINEAR's sub-problem (18) (Yu, Huang, Lin, page 7) with `a = beta Q_ii`, solved by their
  Algorithm 4 (page 13) to `|g'| < 1e-8`; LIBLINEAR's `alpha_init`; binary problems only.
- **One tuned hyperparameter**, `beta`, on the protocol's box (kind log) centred on the paper's safe value
  `beta_ESO = 1 + (b - 1)(n sigma^2 - 1)/max(1, n - 1)` (page 5). `n sigma^2` is estimated by 10 power iterations on
  the row-normalised Gram matrix of a fixed 2048-row subsample, times `n/m` (the recipe of the roster's
  `saga.smoothness`), each iteration a `prob.project` of the subsample on one vector; the default track is
  `beta_ESO`, its estimate charged to the run (0.63, 0.46, 0.25, 0.07, 0.10, 0.10, 0.09 pass on mushrooms, phishing,
  rcv1, realsim, w8a, ijcnn1, codrna). Estimates against the oracle of 7.10: 2184 (2192), 5309 (5357), 468 (449), 932
  (921), 3940 (3888), 5571 (5597), 56910 (56919).
- **One deviation**: the batches are the harness's random reshuffling (`core.batches(..., "rr")`, as for the roster's
  `sketchysaga` methods) instead of the paper's independent subsets; reason and measurement in 7.10. Replacing the
  paper's safe rule by a tuned factor of the same form is the second departure, of the kind the roster makes for
  SAGA's step size.
- **Charges**: `b` component gradients per iteration (`prob.residuals` of the batch), `1/(2K)` more per row whose margin
  has lost its digits (`prob.project`), the update by `prob.backproject` (no charge); no matrix pass.

Check of the method file (`python3 adam/tools/cluster.py submit -c 16 -t 20 -n base_published-mbcheck -- python3
work/check_mbsdca.py mushrooms,rcv1,realsim,phishing,w8a,codrna,ijcnn1`, seed 0, main track; passes to `1e-6`):

| dataset | `beta` = 1.5 | `beta` = 2 | default (`beta_ESO`, estimate charged) | target | leader `ms_adam_one_v2` |
|---|---|---|---|---|---|
| mushrooms | **7.504** | 9.0 | not reached (9.6e-6 at 100) | 13.18 | 9.546 |
| rcv1 | **5.506** | **5.506** | 9.005 (`beta` 3.93) | 9.003 | 6.005 |
| realsim | **5.501** | **5.501** | 6.501 (`beta` 2.64) | 8.0 | 5.501 |
| phishing | diverges | diverges | not reached (2.7e-2) | 12.54 | 7.374 |
| codrna | diverges | diverges | not reached (9.5e-3) | 4.501 | 2.72 |
| ijcnn1 | diverges | diverges | not reached (5.9e-3) | 5.502 | 3.283 |
| w8a | not reached (1.4e-2) | not reached (1.4e-2) | not reached (2.6e-2) | 20.68 | 15.42 |

Status of the table: numerical, one seed, development.

**Ten-seed medians in my copy** (registered procedure: tuning of `beta` on seeds 0 and 1, reporting seeds 10 to 19;
`python3 adam/bench/drive.py submit --stage A --methods bp_mbsdca --only mushrooms,rcv1,realsim,phishing,w8a,codrna,ijcnn1
--max-jobs 5 --cores 10 --minutes 40`, then `python3 adam/tools/dev_score.py --methods bp_mbsdca`; development, my copy,
NOT the evaluator's), passes to `1e-6` (no matrix pass):

| dataset | `bp_mbsdca` median [min, max], seeds | selected `beta` | at `1e-9` (target at `1e-9`) | default track | target | leader `ms_adam_one_v2` |
|---|---|---|---|---|---|---|
| mushrooms | **7.752** [7.504, 9.001] 8/10 | 1.693 | 43.5 (14.37): not better | not reached | 13.18 | 9.546 |
| rcv1 | **5.506** [5, 5.506] 10/10 | 1.515 | **8** (14): better | 9.005 | 9.003 | 6.005 |
| realsim | **5.501** [5.501, 5.501] 10/10 | 1.209 | **9** (13.03): better | 6.501 | 8.0 | 5.501 |
| phishing | not reached 0/10 | 40.19 | | not reached | 12.54 | 7.374 |
| codrna | not reached 0/10 | 1510 | | not reached | 4.501 | 2.72 |
| ijcnn1 | not reached 0/10 | 6.947 | | not reached | 5.502 | 3.283 |
| w8a | not reached 0/10 | 2.535 | | not reached | 20.68 | 15.42 |

`dev_score.py` prints: better than the best published method on 3 of the 7 datasets run (mushrooms, rcv1, realsim),
2 at `1e-9`; default track against the tuned published best: 1 (realsim 6.501 < 8.0; rcv1's 9.005 misses 9.003 by
0.002). Loop seconds of the median run: mushrooms 0.16, rcv1 1.0, realsim 1.9 (vectorised over the batch; comparable
in kind with the other `b = 128` methods). On mushrooms two of the ten seeds do not reach `1e-6`: the selected `beta`
(1.69) sits near the divergence edge (the method diverges at `beta` = 1 on seed 0). **If the evaluator confirms**, the
targets of mushrooms, rcv1 and realsim become 7.752, 5.506 and 5.501 at the protocol's batch size, and the leader
`ms_adam_one_v2` (13 of 13 at 23:17) loses mushrooms and rcv1 and is level on realsim to the printed precision.
