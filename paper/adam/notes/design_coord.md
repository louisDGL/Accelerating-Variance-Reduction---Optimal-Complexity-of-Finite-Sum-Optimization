# Design "coord": Rprop revived by a SAGA table. Verdict: NARROW (the literal step-level form: negative)
Agent "coord" of the design panel, 22 Dec 2026, 19:57-21:20 CET. Status of everything below: unreviewed. Every number is
printed by `python3 adam/experiments/proto_coord.py report` from `adam/results/proto_coord.json`, or is a ratio or
product of printed numbers. Names there: A = `SAGA-Rprop`, B = `SAGA-Rprop-pass-u`, B-std = `SAGA-Rprop-pass`.

## 0. Verdict
Seed S1 ("the table revives Rprop"): two forms, six tuned baselines, four problems (a fifth in part). **No form beats the strongest
baseline in passes on the paper's benchmark (criterion 2 of the task is not met); B is an automatic cooldown that equals
the tuned one on MNIST with nothing tuned.** Passes to 1e-6, median of seeds 10-14, independent batches / permutation:

- **A, step level, one step per coordinate (the literal S1): negative.** MNIST 52 / 46 tuned, 54 / 48 by default; SAGA
  61 / 62, the tuned cooldowns 24 / 18 (SAGA-Muon) and 24 / 22 (Adam(0.7,0.7)), covariance-metric SAGA 19 / 18. It
  converges linearly with no schedule (to rounding error on the synthetic instances), but its two factors hide a cooldown
  rate (D2): the best gain differs by a factor of more than 20 between problems, and on `digits` it does not converge.
- **B, pass level, one scalar step driven by the signs of the table mean, Rprop's classical factors (1.2, 0.5): narrow.**
  With nothing tuned: MNIST 24 / 22, equal to the tuned cooldown of the same step (24 / 22) and to SAGA-Muon with
  independent batches (24); behind covariance-metric SAGA (19 / 18) and SAGA-Muon with a permutation (18). `digits`:
  lowest gap of all methods after 200 passes (2.5e-4 / 1.5e-4; cov-SAGA 3.0e-4 / 2.1e-4), but 1e-3 is reached later
  (113.5 / 65.5 passes against 48.5 / 32.5). Axis-aligned instance: 23 / 27 (best method 20 / 17). Rotated instance:
  **fails by default** (1.3e-4 / 8.2e-5 at 300 passes); 45 / 60 with `down` = 0.7 from its grid of 14 (SAGA-Muon
  23 / 20, cov-SAGA 19 / 20). a9a (partial run, Section 6): 22.5, behind the four tuned baselines run there (10.5 to
  18.5). Defaults fixed on MNIST's tuning seeds (100 screened configurations), then run unchanged elsewhere.
- By-products: table diagonal metric 34 passes against more than 65 for standardization (MNIST); a permutation per pass
  takes SAGA-Muon from 24 to 18 (MNIST); on rotated features coordinatewise methods need 2.4 to 8.7 times cov-SAGA's passes.

## 1. The algorithms
Common part (as `adam/experiments/n3_mnist.py`): ridge softmax, `W in R^{K x d}`, `W_0 = 0`; table `R in R^{n x K}` of
residuals at the last visit of each sample, `mean = R^T X / n`; batch `B` of `b` indices (independent batches, or
consecutive blocks of a fresh permutation per pass); `omega = mean + lam W + (R_new - R_B)^T X_B / |B|`; after the
step, `mean += (R_new - R_B)^T X_B / n`, `R_B = R_new`. `s_j = (mean_i x_ij^2)^(1/2)` (one pass over the features,
not counted; coordinates with `s_j = 0` never move), `s_med` its median. `gauge` = centering over the K rows.

**A. SAGA-Rprop (step level).** Buffers besides SAGA's: `Delta` (K x d), `sigma_prev` (K x d signs). Hyperparameters:
gain `a` (default 0.0125), agreement target `p*` (default 0.53), `Delta_kj(0) = 1 / (d s_j)`, cap
`Delta_kj <= d^(-1/2) / s_j` (a sign step then moves a logit by about 1 at most). Rprop's classical factors (1.2, 0.5)
are `a = ln 2.4 = 0.875`, `p* = ln 2 / ln 2.4 = 0.792`. Per update:

    sigma = sign(omega)
    Delta *= exp(a (1 - p*)) where sigma * sigma_prev > 0;  Delta *= exp(-a p*) where sigma * sigma_prev < 0
    Delta = min(Delta, cap);  W -= gauge(Delta o sigma);  sigma_prev = sigma;  update the table

**B. SAGA-Rprop-pass (pass level).** Buffers besides SAGA's: `m, v` (K x d each), `tau_prev` (K x d signs), scalar
`eta`. Defaults, none tuned: `beta = 0.7`, `up = 1.2`, `down = 0.5`, check period `T = 1/4` pass, `eta(0) = 1/d`, cap
`d^(-1/2)`. Per update: `m, v` = Adam averages of `omega`, `omega^2` with `beta1 = beta2 = beta`, bias-corrected,
`eps = 0`; `W -= gauge((eta / s_med) m / sqrt(v))`; update the table. Then, every `T n / b` updates:

    tau = sign(mean + lam W);  f = fraction of the nonzero entries of tau * tau_prev that are positive
    eta = min(eta * up^f * down^(1-f), cap);  tau_prev = tau        (tau_prev(0) = sign of the gradient at W_0)

The table mean is a gradient averaged over n samples that SAGA already holds, so its signs can be compared at no cost
in gradients, which minibatch gradients do not allow. **B-std**, the first version (steps `eta / s_j`,
`eta(0) = d^(-1/2)`), is invariant to feature scaling but slower (Section 3); B is invariant to a common scaling only.

**Cost and memory.** O(Kd) extra work per update on top of SAGA's dense update, no extra gradient. Time per update on
MNIST (one node, one thread, 3 passes, independent batches, loop only): SAGA 323 us, B 411, B-std 412, Adam-cool 406,
A 425-428, SAGA-Muon 526, diagG-SAGA 532, cov-SAGA 896 (a d x d product per update; plus X^T X 1.5 s and its
eigendecomposition 0.11 s once). Memory: SAGA stores `nK + 2Kd` numbers; A adds `2Kd` (one of them signs), B adds
`3Kd + 1`. A sparse O(nonzeros) update (lazy steps on absent coordinates) was not implemented: open.

**Special cases.** A with `a = 0`: sign steps of fixed length fed by the table (floor proportional to the step, note
T4); A with `b = n` and factors (1.2, 0.5): Rprop without backtracking on the exact gradient (up to the cap). B with
`up = down = q^T`: the geometric cooldown of table-fed Adam(beta, beta) of note N3.

## 2. Prior art (opened on 22 Dec 2026 through the arXiv API: title, authors, abstract; no full text was read)
| Source | Same | Different |
|---|---|---|
| Rprop, Riedmiller and Braun 1993 (**not opened**, factors as quoted in the task); Mosca, Magoulas, "Adapting Resilient Propagation for Deep Learning", arXiv:1509.04612 | sign agreement multiplies a per-coordinate step | full-batch gradients; the 2015 paper adds a dropout technique, no variance reduction |
| Pesme, Dieuleveut, Flammarion, "On Convergence-Diagnostic based Step Sizes for SGD", arXiv:2007.00534 | abstract: Pflug's test "based on the inner product between consecutive stochastic gradients" decides when to decrease the step | SGD, global step; the abstract states that this test "cannot lead to an adequate convergence diagnostic" even on quadratics: the closest published warning to D2-D3. Also Chee, Toulis, arXiv:1710.06382 (a test that detects the stationary phase of constant-step SGD) |
| Baydin, Cornish, Martinez Rubio, Schmidt, Wood, "Online Learning Rate Adaptation with Hypergradient Descent", arXiv:1703.04782 | the learning rate is updated online "using the gradient with respect to the learning rate of the update rule itself" | applied to SGD, Nesterov momentum and Adam; no finite-sum estimator |
| Tan, Ma, Dai, Qian, "Barzilai-Borwein Step Size for SGD", arXiv:1605.04131; Xie, Jin, Zhou, Cheng, Meng, "An Adaptive Incremental Gradient Method With Support for Non-Euclidean Norms", arXiv:2205.02273 | SVRG with an automatic step, linear rate for strongly convex objectives (first abstract); SAGA without a tuned step, a BB step tailored to the table (second): **closest "SAGA without step size"** | Barzilai-Borwein steps on plain variance-reduced directions, no sign statistic |
| Dubois-Taine et al., AdaSVRG, arXiv:2102.09645; Shi et al., AI-SARAH, arXiv:2102.09700; Batardiere, Kwon, arXiv:2307.12615; Qin, Liu, Xu, "Convergence of Sign-based Random Reshuffling Algorithms", arXiv:2310.15976 | variance reduction with adaptive or tune-free steps (first three); sign steps with reshuffling (last) | AdaGrad-type or implicit steps; last abstract: reshuffling does not repair the sign bias |
| OSGM-SVRG (in `lit_vr_adaptive.md`, item 5 of its baseline list; **not opened by me**) | a diagonal step learned at the snapshot each epoch: closest to B | hypergradient, SVRG |

Queries (arXiv API, 22 Dec; number of results): `all:Rprop AND (all:"variance reduction" OR all:SAGA OR all:SVRG OR
all:"variance reduced")` (0); `ti:Rprop OR ti:"resilient backpropagation" OR ti:"resilient propagation"` (3);
`abs:sign AND (abs:SVRG OR abs:SAGA) AND abs:"finite-sum"` (1); `(abs:hypergradient OR abs:"hyper-gradient") AND
(abs:SVRG OR abs:SAGA OR abs:SARAH)` (0); `abs:"step size" AND abs:SAGA AND (abs:"Barzilai" OR abs:"line search" OR
abs:"tune-free" OR abs:"parameter-free")` (4); `abs:Pflug AND (abs:"step size" OR abs:"learning rate")` (1); two web
searches (Rprop with SAGA or SVRG; hypergradient steps with SVRG or SAGA), which pointed to a journal paper on
hypergradient variance-reduced methods (doi 10.1007/s10489-023-05025-1, **not opened**); grep of the four `lit_*.md`
notes. A sign-agreement control on a SAGA estimator or on the signs of the table mean was **not found**. The search is
short and stops at abstracts: the novelty of B is unverified until OSGM-SVRG and the BB-SAGA paper are read in full.

## 3. Measurements
Protocol (deviations in Section 6). Baselines: coarse scan of the step (9 values of ratio 4, 4 passes, seed 0),
ratio-2 grid of 12 around its best value (4 steps x 3 values of `q` in {0.65, 0.75, 0.85} or of the damping), two more
step values when the selection sits on the edge of the step axis (at most twice), then the two sqrt(2) neighbours: 14
to 26 configurations each (column "cfgs" of the report). A, B, B-std: fixed grids of 12 (A: `a` in {0.0125, 0.05, 0.2}
x `p*` in {0.51, 0.53, 0.55, 0.65}; B: `T` in {1/8, 1/4, 1/2, 1} x `down` in {0.35, 0.5, 0.7}) + 2 = 14; defaults: 0.
Selection: median over seeds 0, 1 of the metric after 16 passes (MNIST) or 60 passes (others); report: seeds 10-14.
Baselines (formulas in the script): SAGA; SAGA-Muon; Adam(0.7,0.7)-cool (N3's best table-fed coordinatewise step);
cov-SAGA; std-SAGA (standardized features); diagG-SAGA-p0.5 (N3's best diagonal table metric). Only the designs were
screened beforehand on MNIST's tuning seeds (four rounds, 100 configurations, listed by `report`).

**B1, MNIST** (60000 x 784, K = 10, lam = 1e-4, b = 128; passes to a gap of 1e-6, 65 passes, 5/5 seeds unless noted):

| method | independent batches | permutation per pass | gap at 65 passes |
|---|---|---|---|
| SAGA | 61 | 62 | 5.8e-7 / 6.6e-7 |
| SAGA-Muon | 24 | 18 | 8.8e-13 / 8.1e-9 |
| Adam(0.7,0.7)-cool | 24 | 22 | 3.5e-9 / 1.2e-7 |
| cov-SAGA | 19 | 18 | within the accuracy of the reference (1.4e-11) |
| std-SAGA | not reached (0/5) | 50 | 1.4e-6 / 1.4e-7 |
| diagG-SAGA-p0.5 | 34 | 35 | 9.8e-10 / 1.2e-9 |
| **A** tuned (`a` = 0.0088, `p*` = 0.53) / default | 52 / 54 | 46 / 48 | 1.1e-7 / 2.7e-8 (tuned) |
| **B** default (nothing tuned) | 24 | 22 | 4.3e-10 / 4.9e-11 |
| **B** selected by the 16-pass rule (`down` = 0.35, `T` = 0.71 / 0.5) | 25 | 23 | 5.4e-8 / 9.4e-8 |
| B-std default / selected by the 16-pass rule | 41 / not reached (0/5) | 31 / not reached (0/5) | 5.9e-7 / 1.4e-7 (default) |

Per-seed spread: 5 passes for B-std (39 to 44), at most 2 for the others. B is 3 passes behind at 1e-3 (12 / 12
against 9 / 9 for Adam-cool and cov-SAGA): its start is small. Loop time, passes x 469 updates x time per update
(one timing run, indicative): B 4.6 / 4.2 s, Adam-cool 4.6 / 4.2 s, SAGA-Muon 5.9 / 4.4 s, cov-SAGA 8.0 / 7.6 s plus
1.7 s of set-up, SAGA 9.2 / 9.4 s. The harness reproduces N3's stored runs (first 6 passes) to a relative 3.1e-6 of
the gap (2.3e-5 for Adam(0.7,0.7)); for SAGA, SAGA-Muon, Adam(0.7,0.7), cov-SAGA it gives 61, 24, 24, 19 (N3: 58, 21, 23, 19).

**B2, the paper's softmax instance** (n = 200, 8 x 40, kappa = 1e4, alpha = 2, seed 0, b = 16; passes to a relative
squared distance of 1e-6, 300 passes; independent batches / permutation):

| method | rotated features (soft-cond) | axis-aligned twin (soft-axis) |
|---|---|---|
| SAGA | 79 / 76 | 109 / 105 |
| SAGA-Muon | 23 / 20 | 24 / 24 |
| Adam(0.7,0.7)-cool | 49 / 62 (3 of 5 seeds) | 20 / 23 |
| cov-SAGA | 19 / 20 | 21 / 17 |
| std-SAGA | 166 / 161 | 22 / 22 |
| diagG-SAGA-p0.5 | 79 / 76 | 20 / 21 |
| **A** tuned | 56 / 57 (`a` = 0.14-0.2, `p*` = 0.55) | 20 / 20 (`a` = 0.2-0.28, `p*` = 0.65) |
| **A** default (MNIST's pair) | 229 / 262 | not reached (2.6e-6 / 3.5e-5 at 300) |
| **B** default | not reached (1.3e-4 / 8.2e-5) | 23 / 27 |
| **B** tuned | 45 / 60 (`down` = 0.7, `T` = 0.5 / 0.35) | 20 / 24 |
| B-std default | not reached (5.6e-3 / 3.6e-3) | 20 / not reached (2.8e-5) |
| B-std tuned | not reached (2.6e-6) / 100 (1 of 5 seeds) | 24 / 37 |

**B3, sklearn `digits`** (1797 x 64, raw pixel values 0-16, K = 10, lam = 1e-4, b = 16, F* = 0.00304): no method
reaches 1e-6 in 200 passes. Median gap after 200 passes (independent / permutation): **B default 2.5e-4 / 1.5e-4**, B
tuned 1.6e-4 / 1.5e-4, cov-SAGA 3.0e-4 / 2.1e-4, B-std default 1.1e-3 / 5.7e-4, SAGA-Muon 1.3e-3 / 4.8e-4, SAGA
1.3e-3 / 1.5e-3, std-SAGA 1.2e-3 / 1.2e-3, diagG-SAGA 1.2e-3 / 2.2e-3, Adam-cool 2.9e-3 / 1.8e-3; **A: 3.9 / 4.4
(tuned), 3.0 / 4.4 (default), above the initial gap 2.30: failure.** LIBSVM a9a: Section 6.

**Answers to the questions of the task.**
1. *Linear convergence without a schedule?* Yes for A on B2 (to rounding error: 2.8e-29, 6.3e-30) and on MNIST (1e-4 to
   1e-6 in 28 passes, SAGA 32: SAGA's rate); no on `digits`. Passes relative to the best tuned cooldown (independent /
   permutation), A: 2.2 / 2.6 (MNIST), 1.0 / 0.87 (twin), 2.4 / 2.9 (rotated); B by default: 1.0 / 1.2, 1.15 / 1.17,
   no convergence (2.0 / 3.0 once tuned). A relative to tuned SAGA: 0.85 / 0.74, 0.18 / 0.19, 0.71 / 0.75.
2. *Sensitivity to the two factors?* High for A. MNIST, gap after 16 passes (independent batches, seeds 0-1): 6.3e-4
   at (`a`, `p*`) = (0.0125, 0.51 or 0.53), 8.2e-3 at (0.05, 0.6), 2.7e-2 at (0.1, 0.7), 6.3e-2 with Rprop's classical
   factors, 0.11 at (0.4, 0.9); no step-level configuration reaches 1e-6 in 40 passes. Best pair: (0.0088, 0.53) on
   MNIST, (0.2-0.28, 0.65) on the twin. B (measured on B-std, MNIST): (1.5, 0.5) and (1.2, 0.7) do not converge in 40
   passes (gap above 4e-3), (1.2, 0.5) and (1.1, 0.7) do at `T` = 1/4; yet the rotated instance needs `down` = 0.7 (D2, D4).
3. *Table metric against standardization?* diagG-SAGA against std-SAGA: MNIST 34 / 35 against more than 65 / 50;
   rotated features 79 / 76 (equal to SAGA) against 166 / 161; level on the twin (20 / 21 against 22 / 22), not better
   on `digits`. For B (round 4, MNIST's tuning seeds): standardized steps cost at least 3 passes at each of three
   starts; with uniform steps a start at the cap instead of 1/d costs 4 to 7 passes.
4. *A permutation per pass?* MNIST: SAGA-Muon 24 -> 18, Adam-cool 24 -> 22, B 24 -> 22, cov-SAGA 19 -> 18, std-SAGA
   > 65 -> 50, A 52 -> 46; nothing for SAGA and diagG-SAGA. On B2 (n/b = 12.5) the baselines move by at most 5 passes
   either way, except Adam-cool on rotated features; B is slower with it there. **SAGA-Muon with a permutation ties
   cov-SAGA on MNIST (18): the paper's finding M7 on its own benchmark, not a new method.**
5. *Rotated features (the known weakness).* Table B2: the best coordinatewise methods need 45 (B tuned), 49
   (Adam-cool), 56 (A) passes, the diagonal metrics 79 to 166, against 19 for cov-SAGA: 2.4 to 8.7 times more.

## 4. Theory (statuses)
- **D1 (proved here, by inspection; least squares, cap inactive).** For `f_i(W) = |W x_i - y_i|^2 / 2`, write
  `S = (W - W_*, R - R_*, Delta)` with `R_*` the residuals at the minimizer. Given the batch, one update of A maps
  `c S` to `c` times the image of `S` for every `c > 0`: `omega` is linear in `(W - W_*, R - R_*)` because
  `R_*^T X / n + lam W_* = 0`; signs, agreements and the factors applied to `Delta` do not change; the step
  `Delta o sigma` scales by `c`. Hence, with independent batches, `S_t / |S_t|` is a time-homogeneous Markov chain and
  `log |S_t|` an additive functional of it, for every pair of factors, with no schedule (in the paper's Prop. schedule
  (c) and in note T4 the cooldown is put in by hand). Same for B with the state `(W - W_*, R - R_*, m, sqrt(v), eta)`,
  up to the bias corrections. **Derived:** if that chain has a unique invariant law, `log |S_t| / t` tends to a
  constant `rho`. **Numerical:** `rho < 0` in the runs that converge (softmax: heuristic). **Open:** ergodicity, sign of `rho`.
- **D2 (derived; exact while no cap is active).** Both controls are integral controllers of an agreement rate.
  A: `log Delta_kj` moves by `a (1{agree} - p*)` per update, so the geometric mean of the steps is multiplied per pass by
  `exp(-a (p* - pbar) n / b)`, `pbar` = mean agreement rate. B: `log eta` moves by `a (f - f*)` per check, `a =
  ln(up/down)`, `f* = ln(1/down) / a` (0.875 and 0.792 for (1.2, 0.5); 0.539 and 0.662 for (1.2, 0.7)), i.e. a factor
  `exp(-a (f* - fbar) / T)` per pass: the factors are a cooldown rate in disguise. Numerical, MNIST, seed 10: A's
  default runs at `pbar` = 0.45 to 0.50, below 1/2 (factors 0.62 to 0.82 per pass); with Rprop's classical factors a
  deficit of 0.01 in `pbar` is a factor `exp(-4.1)` per pass: the step collapses unless nearly all signs agree (the
  full-batch regime). B's default runs at `fbar` = 0.88, 0.75, 0.66, 0.71 over passes 1-4, 4-8, 8-16, 16-30: factors
  1.35 (growth from the small start), 0.87, 0.64, 0.74 per pass; the tuned cooldown of the same step has `q` = 0.75 /
  0.65. (1.5, 0.5) and (1.2, 0.7), `f*` = 0.63 and 0.66, lie below that agreement and fail on MNIST; (1.1, 0.7), 0.79, works.
- **D3 (heuristic, with measurements).** Sign agreement of successive SAGA estimators does not measure progress: the
  two estimators share the table mean and agree in most coordinates whatever the step (0.61 to 0.74 along the tuned
  SAGA run). On `digits` A's agreement climbs from 0.57 to 0.78 while the gap rises from 0.50 to 2.4-3.1, the 95 %
  quantile of the step sizes sits at the cap from pass 7 and the 5 % quantile falls to 7e-18 (trace in the report).
- **D4 (heuristic, numerical).** A per-coordinate control has no restoring force of its own: the noise seen by one
  coordinate comes from the steps of all the others (D3's trace). A pooled vote is stable but blind to a minority of
  lagging coordinates, whose signs persist while the converged majority votes at random: B-std freezes on the twin
  with a permutation (distance stalled at 2.8e-5 from pass 35 while `eta` falls from 1.5e-6 to 1.1e-14 at an agreement
  of 0.70, below `f*` = 0.79) and B fails by default on rotated features. The freeze is silent: no divergence, no recovery.
- **D5 (proved, elementary).** A and B-std commute with a positive rescaling of the features, the penalty being written
  in the rescaled variable (signs, agreements and `Delta_kj s_j` are invariant); B only with a common factor. From the
  study: no diagonal metric improves the worst-case condition number (note T4, unreviewed); B2's rotated column agrees.

## 5. What failed
- The literal S1 (A) as a state-of-the-art method. On MNIST (gap after 16 passes, independent batches): its step-level
  global form (6.3e-4 at `p*` = 0.54, 2.6e-3 at 0.56, 0.21 to 0.39 at 0.52, no descent at 0.50: a cliff); Adam(0.7,0.7)
  directions per coordinate (3.5e-2 to 0.18); agreement with the momentum's sign (1.6e-2 at best); the pass-level
  control per coordinate (best: 4.4e-4 at 40 passes, permutation); a check period of one pass (B-std: 39 passes, 30-31 at 1/4).
- No universal pair of factors: A's MNIST pair fails on the axis-aligned instance and on `digits`; B's (1.2, 0.5)
  fails on rotated features, and the pair that works there, (1.2, 0.7), does not converge on MNIST (run on B-std).
- The 16-pass selection rule: it picks for B-std a configuration that freezes and for B one slower than its default;
  on B2 it picked unstable steps for SAGA (not reached in 300 passes, 79 with the 60-pass rule).

## 6. Risks, caveats, deviations
- B's defaults (uniform steps, start 1/d, `T` = 1/4, `beta` = 0.7) were chosen on MNIST's tuning seeds after 100
  screened configurations; against a fit to MNIST there are only three small problems (one fails) and a9a (slow).
- One instance draw for B2, one lam and one batch size per problem, 5 report seeds, 2 tuning seeds; timings: one node,
  one run of 3 passes, cov-SAGA with a dense d x d product per update; `digits` separates no method at the target.
- Deviations from the task's protocol: selection after 60 passes on B2 and B3; SAGA's 14 step values have ratio
  sqrt(2) (one parameter); `q` and the dampings have 3 values and are not extended (selections at `q` = 0.65 or 0.85).
- a9a (LIBSVM, 32561 x 123, K = 2, lam = 1e-4, b = 16; downloaded at the first attempt, run locally with two
  processes; independent batches, 30 passes; tuning interrupted after five baselines, four selections confirmed).
  Passes to 1e-6, 5/5 seeds each: cov-SAGA 10.5, SAGA 13.5, diagG-SAGA 15.5, Adam-cool 18.5, **B default 22.5**: B
  converges untuned but behind every tuned baseline, plain SAGA included. Not run: SAGA-Muon, std-SAGA, A, B-std, tuned B.
- N2, N3 and T4, on which the comparison leans, are unreviewed; my baselines are up to 3 passes behind N3's (grids).

## 7. Next steps
(i) Read OSGM-SVRG and the BB-SAGA paper in full; rerun B in N3's harness against N3's better-tuned baselines.
(ii) Repair the freeze: weight the vote by gradient magnitudes, so that lagging coordinates outvote converged ones.
(iii) Put B's control on the steps that win in passes (SAGA-Muon, whitened steps, permutation). (iv) Ergodicity in D1.
