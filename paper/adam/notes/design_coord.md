# Design "coord": a SAGA table driving multiplicative step sizes (SAGA-Rprop). Verdict: NEGATIVE

Agent "coord" of the design panel, 22 Dec 2026, 19:57-21:20 CET. Status of everything below: unreviewed. Every number is
printed by `python3 adam/experiments/proto_coord.py report` from `adam/results/proto_coord.json`.

## 0. Verdict

Seed S1 ("the table revives Rprop") was built in two forms and measured against six tuned baselines on four problems.
**Neither form beats the strongest baseline on any problem, and neither is free of tuning.**

- MNIST ridge softmax (the paper's benchmark; passes to a gap of 1e-6, median of seeds 10-14, independent batches /
  a permutation per pass): SAGA-Rprop 52 / 46 tuned and 54 / 48 with its default; its pass-level form 41 / 31 with its
  default; against SAGA 61 / 62, the best tuned cooldowns 24 / 18 (SAGA-Muon), 24 / 22 (Adam(0.7,0.7)), and
  covariance-metric SAGA 19 / 18. The gain is over SAGA only (1.2 to 2.0 times fewer passes). The pass-level form
  needs 1.4 to 1.7 times the passes of the tuned cooldown of the same direction, SAGA-Rprop 2.2 to 2.6 times those of
  the best cooled method, and both need 1.7 to 2.8 times those of covariance-metric SAGA.
- What holds (numerical): the multiplicative control does converge linearly with no schedule, down to rounding error on
  the two synthetic instances (2.8e-29 and 6.3e-30 in relative squared distance), and on the axis-aligned instance it
  is level with the best methods (20 passes; covariance-metric SAGA 21 / 17). But its two factors hide a cooldown rate
  (Section 4, D2): the best gain differs by a factor of more than 20 between problems, and MNIST's pair needs more
  than 300 passes on the axis-aligned instance. On `digits` with raw pixel values the per-coordinate form does not converge at all.
- Useful by-products for the study: the table's diagonal metric beats feature standardization on MNIST (34 against
  more than 65 passes); a permutation per pass brings SAGA-Muon from 24 to 18 passes on MNIST, level with
  covariance-metric SAGA at half its time per update; on rotated features every coordinatewise method needs 2.6 to 8.7
  times the passes of the covariance metric.

## 1. The two algorithms

Common part (as `adam/experiments/n3_mnist.py`): ridge softmax, `W in R^{K x d}`, `W_0 = 0`; table `R in R^{n x K}` of
residuals at the last visit of each sample, `mean = R^T X / n`; batch `B` of `b` indices (independent batches, or
consecutive blocks of a fresh permutation per pass); `omega = mean + lam W + (R_new - R_B)^T X_B / |B|`; after the
step, `mean += (R_new - R_B)^T X_B / n`, `R_B = R_new`. `s_j = (mean_i x_ij^2)^(1/2)` (one pass over the features,
not counted; coordinates with `s_j = 0` never move). `gauge` = centering over the K rows (softmax only).

**A. SAGA-Rprop (step level, one step size per coordinate; the literal S1).** Buffers besides SAGA's: `Delta` (K x d),
`sigma_prev` (K x d signs). Hyperparameters: gain `a` (default 0.0125), agreement target `p*` (default 0.53),
`Delta_kj(0) = delta_0 / s_j` with `delta_0 = 1/d`, cap `Delta_kj <= d^(-1/2) / s_j` (a sign step then moves a logit by
about 1 at most). Per update, in this order:

    sigma = sign(omega)
    Delta *= exp(a (1 - p*)) where sigma * sigma_prev > 0;  Delta *= exp(-a p*) where sigma * sigma_prev < 0
    Delta = min(Delta, cap);  W -= gauge(Delta o sigma);  sigma_prev = sigma;  update the table

Classic Rprop factors (1.2, 0.5) are `a = ln 2.4 = 0.875`, `p* = ln 2 / ln 2.4 = 0.792`.

**B. SAGA-Rprop-pass (pass level, one scalar step, on the table mean).** Buffers besides SAGA's: `m, v` (K x d each),
`tau_prev` (K x d signs), scalar `eta`. Hyperparameters: `beta = 0.7`, factors `up = 1.2`, `down = 0.5` (Rprop's), check
period `T = 1/4` pass, `eta(0) = d^(-1/2)` (also its cap). Per update: `m, v` = Adam averages of `omega`, `omega^2`
with `beta1 = beta2 = beta`, bias-corrected, `eps = 0`; `W -= gauge((eta / s_j) m / sqrt(v))`. Every `T n / b` updates:

    tau = sign(mean + lam W);  f = fraction of the nonzero entries of tau * tau_prev that are positive
    eta = min(eta * up^f * down^(1-f), cap);  tau_prev = tau        (tau_prev(0) = sign of the gradient at W_0)

The table mean is a gradient averaged over n samples that SAGA already holds: sign comparisons that are meaningless on
minibatch gradients are well defined on it, at no cost in gradients. A per-coordinate version of B was also run.

**Cost and memory.** Both are O(Kd) extra work per update on top of SAGA's dense update, no extra gradient. Time per
update on MNIST (one node, one thread, 3 passes, loop only): SAGA 370 us, A 456-462, B 432-435, Adam(0.7,0.7)-cool 428,
diagG-SAGA 626, SAGA-Muon 533, covariance-metric SAGA 1091 (plus X^T X 1.6 s and its eigendecomposition 0.12 s once).
Memory: SAGA stores `nK + 2Kd` numbers; A adds `2Kd` (one of them signs), B adds `3Kd + 1`. A sparse O(nonzeros)
update (lazy steps on the coordinates absent from the batch) was not implemented: status open.

**Special cases.** A with `a = 0`: sign steps of fixed length fed by the table (floor proportional to `delta_0`, note
T4). A with `b = n` and factors (1.2, 0.5): Rprop without backtracking on the exact gradient. B with
`up = down = q^T`: the geometric cooldown of table-fed Adam(beta, beta) of note N3, in standardized coordinates.

## 2. Prior art (opened on 22 Dec 2026 through the arXiv API: title, authors, abstract; no full text was read)

| Source | Same | Different |
|---|---|---|
| Rprop, Riedmiller and Braun 1993 (**not opened**, factors as quoted in the task) | sign agreement multiplies a per-coordinate step | full-batch gradients |
| Mosca, Magoulas, "Adapting Resilient Propagation for Deep Learning", arXiv:1509.04612 | Rprop outside full batch | dropout-based fix, no variance reduction |
| Pesme, Dieuleveut, Flammarion, "On Convergence-Diagnostic based Step Sizes for SGD", arXiv:2007.00534 | abstract: Pflug's test "based on the inner product between consecutive stochastic gradients" decides when to decrease the step | SGD, global step; the abstract states that this test "cannot lead to an adequate convergence diagnostic" even on quadratics: the closest published warning to D2-D3 below |
| Chee, Toulis, "Convergence diagnostics for SGD with constant step size", arXiv:1710.06382 | a statistical test detects the stationary phase of constant-step SGD | SGD, no table |
| Baydin, Cornish, Martinez Rubio, Schmidt, Wood, "Online Learning Rate Adaptation with Hypergradient Descent", arXiv:1703.04782 | the learning rate is updated online "using the gradient with respect to the learning rate of the update rule itself" | applied to SGD, Nesterov momentum and Adam; no finite-sum estimator |
| Tan, Ma, Dai, Qian, "Barzilai-Borwein Step Size for SGD", arXiv:1605.04131 | SVRG with an automatic step, linear rate for strongly convex objectives (abstract) | a Barzilai-Borwein step, no sign statistic |
| Xie, Jin, Zhou, Cheng, Meng, "An Adaptive Incremental Gradient Method With Support for Non-Euclidean Norms", arXiv:2205.02273 | SAGA without a tuned step (a BB step tailored to the table); **closest "SAGA without step size"** | Barzilai-Borwein step, no sign statistic |
| Dubois-Taine et al., AdaSVRG, arXiv:2102.09645; Shi et al., AI-SARAH, arXiv:2102.09700; Batardiere, Kwon, arXiv:2307.12615 | variance reduction with adaptive or tune-free steps | AdaGrad-type or implicit steps |
| Qin, Liu, Xu, "Convergence of Sign-based Random Reshuffling Algorithms", arXiv:2310.15976 | sign steps with reshuffling | abstract: reshuffling does not repair the sign bias |
| OSGM-SVRG (in `lit_vr_adaptive.md`, item 5 of its baseline list; **not opened by me**) | a diagonal step learned at the snapshot each epoch: closest to the per-coordinate form of B | hypergradient, SVRG |

Queries (arXiv API, 22 Dec): `all:Rprop AND (all:"variance reduction" OR all:SAGA OR all:SVRG OR all:"variance
reduced")` (0 results); `ti:Rprop OR ti:"resilient backpropagation" OR ti:"resilient propagation"` (3);
`abs:sign AND (abs:SVRG OR abs:SAGA) AND abs:"finite-sum"` (1); `(abs:hypergradient OR abs:"hyper-gradient") AND
(abs:SVRG OR abs:SAGA OR abs:SARAH)` (0); `abs:"step size" AND abs:SAGA AND (abs:"Barzilai" OR abs:"line search" OR
abs:"tune-free" OR abs:"parameter-free")` (4); `abs:Pflug AND (abs:"step size" OR abs:"learning rate")` (1); two web
searches ("Rprop sign-based per-coordinate step size adaptation with variance reduction SAGA SVRG", "hypergradient
descent step size adaptation SVRG SAGA"), which pointed to a journal paper on hypergradient variance-reduced methods
(doi 10.1007/s10489-023-05025-1, **not opened**); grep of the four `lit_*.md` notes for Rprop, hypergradient,
Barzilai, Pflug. A sign-agreement control on a SAGA estimator, or on the table mean, was **not found**. Since the
result is negative, this novelty has no value beyond the record.

## 3. Measurements

Protocol (same for every method; deviations in Section 6). Coarse scan of the step (9 values of ratio 4, 4 passes,
seed 0), ratio-2 grid of 12 configurations around its best value (4 steps x 3 values of the second parameter: `q` in
{0.65, 0.75, 0.85}, or the damping), two more step values when the selection sits on the edge of the step axis (at most
twice), then the two sqrt(2) neighbours: 14 to 26 configurations per baseline (column "cfgs" of the report). Designs A
and B: fixed grids of 12 (A: `a` in {0.0125, 0.05, 0.2} x `p*` in {0.51, 0.53, 0.55, 0.65}; B: `T` in {1/8, 1/4, 1/2,
1} x `down` in {0.35, 0.5, 0.7}) + 2 = 14, and their defaults with 0. Selection: median over seeds 0, 1 of the metric
after 16 passes (MNIST) or 60 passes (others); report: seeds 10-14. Baselines: SAGA; SAGA-Muon (polar step, cooldown);
Adam(0.7,0.7)-cool (N3's best table-fed coordinatewise step); cov-SAGA (`omega (Sigma + delta I)^-1`); std-SAGA
(`omega / (s_j^2 + delta)`); diagG-SAGA-p0.5 (N3's best diagonal metric of the table, squared per-sample gradients,
power 1/2). Before the grids of A and B were fixed, 94 configurations of them were screened on MNIST's tuning seeds
(three rounds, listed by `report`); the baselines had no such screening.

**B1, MNIST** (60000 x 784, K = 10, lam = 1e-4, b = 128; passes to a gap of 1e-6, 65 passes, 5/5 seeds unless noted):

| method | independent batches | permutation per pass | us / update |
|---|---|---|---|
| SAGA | 61 | 62 | 370 |
| SAGA-Muon | 24 | 18 | 533 |
| Adam(0.7,0.7)-cool | 24 | 22 | 428 |
| cov-SAGA | 19 | 18 | 1091 |
| std-SAGA | not reached (0/5; 1.4e-6 at 65) | 50 | 399 |
| diagG-SAGA-p0.5 | 34 | 35 | 626 |
| **A** tuned (`a` = 0.0088, `p*` = 0.53) | 52 | 46 | 462 |
| **A** default | 54 | 48 | 456 |
| **B** default | 41 | 31 | 432 |
| **B** selected by the 16-pass rule (`down` = 0.35, `T` = 1/2) | not reached (2.1e-5 at 65) | not reached (3.0e-6) | 435 |

Per-seed spread at most 5 passes (B default, independent batches: 39 to 44); at most 2 for the others. My harness gives
SAGA 61, SAGA-Muon 24, cov-SAGA 19 where N3 reports 58, 21-23, 19 with larger grids: same ordering.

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
| **B** default | not reached (5.6e-3 / 3.6e-3) | 20 / not reached (2.8e-5) |
| **B** tuned | not reached (2.6e-6) / 100 (1 of 5) | 24 / 37 |

**B3, sklearn `digits`** (1797 x 64, raw pixel values 0-16, K = 10, lam = 1e-4, b = 16, F* = 0.00304): no method
reaches 1e-6 in 200 passes. Median gap after 200 passes (independent / permutation): cov-SAGA 3.0e-4 / 2.1e-4; B tuned
6.4e-4 / 3.7e-4; B default 1.1e-3 / 5.7e-4; SAGA-Muon 1.3e-3 / 4.8e-4; SAGA 1.3e-3 / 1.5e-3; std-SAGA 1.2e-3 / 1.2e-3;
diagG-SAGA 1.2e-3 / 2.2e-3; Adam-cool 2.9e-3 / 1.8e-3; **A: 3.9 / 4.4 (tuned) and 3.0 / 4.4 (default), above the
initial gap 2.30: failure.** LIBSVM a9a: see Section 6.

**Answers to the four questions of the task.**
1. *Linear convergence without a schedule?* Yes for A on B2 (to rounding error) and on MNIST (1.1e-7 at 65 passes,
   1e-4 to 1e-6 in 28 passes, where SAGA takes 32: SAGA's rate); no on `digits`. Passes relative to the best tuned
   cooldown (SAGA-Muon or Adam-cool; independent / permutation): 2.2 / 2.6 (MNIST), 1.0 / 0.87 (axis-aligned),
   2.4 / 2.9 (rotated); relative to tuned SAGA: 0.85 / 0.74, 0.18 / 0.19, 0.71 / 0.75.
2. *Sensitivity to the two factors?* High. MNIST, gap after 16 passes (independent batches, seeds 0-1): 6.3e-4 at
   (`a`, `p*`) = (0.0125, 0.51 or 0.53), 8.2e-3 at (0.05, 0.6), 2.7e-2 at (0.1, 0.7), 6.3e-2 with Rprop's classic factors,
   0.11 at (0.4, 0.9); tuned SAGA has 7.3e-4, Adam-cool 2.4e-5. The best pair is (0.0088, 0.53) on MNIST and
   (0.2-0.28, 0.65) on the axis-aligned instance. Insensitive on MNIST, at (0.1, 0.7), to `delta_0` (1e-5 to 1e-2:
   2.7e-2 to 2.8e-2) and to the cap (1/d, d^(-1/2), 1: 2.6e-2 to 2.7e-2).
3. *Table metric against standardization?* On MNIST the table's squared-gradient diagonal at power 1/2 needs 34 / 35
   passes, standardization more than 65 / 50; on rotated features 79 / 76 (equal to SAGA) against 166 / 161; level on the
   axis-aligned instance (20 / 21 against 22 / 22); on `digits` 1.2e-3 / 2.2e-3 against 1.2e-3 / 1.2e-3. On MNIST it
   stays behind Adam-cool (24 / 22).
4. *A permutation per pass?* MNIST: SAGA-Muon 24 -> 18, Adam-cool 24 -> 22, cov-SAGA 19 -> 18, std-SAGA > 65 -> 50,
   A 52 -> 46, B 41 -> 31; nothing for SAGA (61 -> 62) and diagG-SAGA (34 -> 35). On B2 (n/b = 12.5) the baselines
   move by at most 5 passes either way, except Adam-cool on rotated features (49 -> 62, 3 of 5 seeds); B gets worse on
   the axis-aligned instance. **SAGA-Muon with a permutation ties cov-SAGA on MNIST
   (18) at 533 against 1091 us per update; this is the paper's finding M7 on its own benchmark, not a new method.**

Rotated features (the known weakness): on soft-cond the best coordinatewise method needs 49 passes (Adam-cool), A 56,
the diagonal metrics 79 to 166, against 19 (cov-SAGA): 2.6 to 8.7 times more (independent batches; 2.9 to 8.1 with a
permutation). On the twin all tuned methods but SAGA are within 17 to 24 (B with a permutation: 37).

## 4. Theory (statuses)

- **D1 (proved here, by inspection; least squares, cap inactive).** For `f_i(W) = |W x_i - y_i|^2 / 2`, write
  `S = (W - W_*, R - R_*, Delta)` with `R_*` the residuals at the minimizer. Given the batch, one update of A maps
  `c S` to `c` times the image of `S` for every `c > 0`: `omega` is linear in `(W - W_*, R - R_*)` because
  `R_*^T X / n + lam W_* = 0`; signs and agreements do not change; `Delta` is multiplied by factors that do not
  change; the step `Delta o sigma` scales by `c`. Hence, with independent batches, `S_t / |S_t|` is a
  time-homogeneous Markov chain and `log |S_t|` an additive functional of it, for every `(a, p*)`, with no schedule
  (compare Prop. schedule (c) of the paper and note T4, where the cooldown factor had to be put in by hand). The same
  holds for B at check times. **Derived:** if that chain has a unique invariant law, `log |S_t| / t` converges to a
  constant `rho`. **Numerical:** `rho < 0` on B2 for the tuned factors (decrease to 1e-29); the softmax case is the
  linearization (heuristic). Not proved: ergodicity, the sign of `rho`.
- **D2 (derived; exact while no cap is active).** `log Delta_kj` moves by `a (1{agree} - p*)` per update, so over a
  pass the geometric mean of the step sizes is multiplied by `exp(-a (p* - pbar) n / b)`, `pbar` = mean agreement rate.
  The two factors are therefore a cooldown rate in disguise: a method that contracts by `q` per pass must run at
  `pbar = p* - (b / (a n)) ln(1/q)`. Numerical: A's default on MNIST runs at `pbar` = 0.45 to 0.50 (passes 1-4 to
  16-30), i.e. below 1/2, where `0.0125 x 469 x (0.53 - pbar)` gives factors 0.62 to 0.82 per pass; the tuned SAGA
  run has `pbar` = 0.61 to 0.74, Adam-cool 0.55. With Rprop's classic factors a deficit of 0.01 in agreement is a
  factor `exp(-4.1)` per pass on MNIST: the step collapses unless nearly all signs agree, which is the full-batch regime.
- **D3 (heuristic, with one measurement).** Sign agreement of successive SAGA estimators is not a measure of progress:
  the two estimators share the table mean, so they agree in most coordinates whatever the step (0.61 to 0.74 along the
  tuned SAGA run). On `digits` A's mean agreement climbs from 0.57 to 0.78 while the gap rises from 0.50 to 2.4-3.1,
  the 95 % quantile of the step sizes sits at the cap from pass 7 and the 5 % quantile falls to 7e-18 (trace in the
  report: seed 0, `a` = 0.1, `p*` = 0.65; the step-level global control on the same run holds 0.65 and descends).
- **D4 (heuristic, numerical).** The per-coordinate control has no restoring force of its own: the noise seen by one
  coordinate is produced by the steps of all the others. Observed on `digits` after 200 passes (first report seed):
  5 % quantile of `Delta s_j` 5e-16 to 2.5e-15, median at the cap 0.125. A pooled (global) control is stable but blind
  to the minority of lagging coordinates: B freezes on the axis-aligned instance with a permutation (seed 10: the
  distance stalls at 2.8e-5 from pass 27 on, `eta` falls from 1.7e-5 to 1.1e-14, the agreement rate stays at 0.70);
  with one step per coordinate and the same factors it does not freeze there (1.9e-10 at 99 passes, 1e-6 near pass
  70), but that form fails on MNIST (Section 5).
- **D5 (proved, elementary).** A commutes with any positive diagonal rescaling of the coordinates of `W` (the signs,
  the agreements and `Delta_kj s_j` are invariant; the gauge projection acts across classes for a fixed feature).
- From the study: no diagonal metric improves the worst-case condition number (T4, proved according to its author,
  under attack); consistent with the rotated column of B2 (numerical).

## 5. What failed

- The literal S1 as a state-of-the-art method (Section 3); its step-level global form (MNIST, gap after 16 passes:
  6.3e-4 at `p*` = 0.54, 0.21 to 0.39 at 0.52, no descent at 0.50, 2.6e-3 at 0.56: a cliff on one side);
  Adam(0.7,0.7) directions under the per-coordinate control (3.5e-2 to 0.18); agreement with the sign of the momentum
  (1.6e-2 at best); the pass-level control per coordinate (gap at 40 passes 4.4e-4 at best); pass-level factors
  (1.5, 0.5) and (1.2, 0.7) (gap above 4e-3 at 40 passes); a check period of one pass (39 passes on the tuning seeds
  with a permutation, against 30-31 at 1/4).
- The 16-pass selection rule picks for B a configuration that freezes (table B1); on B2 it picked unstable steps for
  SAGA (not reached in 300 passes, against 79 with selection after 60 passes), hence the 60-pass rule there.
- No universal default: the pair chosen on MNIST fails on the axis-aligned instance and on `digits`.

## 6. Risks, caveats, deviations

- One instance draw for B2, one lam, one batch size per problem, 5 report seeds, 2 tuning seeds; timings from one node.
- Deviations from the task's protocol: selection after 60 passes on B2 and B3; SAGA's 14 step values have ratio
  sqrt(2) (one parameter); `q` and the dampings have 3 values and are not extended (selections at `q` = 0.65 or 0.85
  occur); the defaults of A and B were chosen on MNIST's tuning seeds after 94 screened configurations.
- `digits` at lam = 1e-4 separates no method at the target; it only shows the failure of A.
- a9a (LIBSVM, 32561 x 123, binary 0/1 features, downloaded at the first attempt into the temporary directory, run
  locally with two processes): A9A_PLACEHOLDER
- N2, N3 and T4, on which the comparison leans, are unreviewed; my MNIST harness is a copy of N3's loop and reproduces
  its ordering, not its exact numbers (different grids).

## 7. Next steps (if any)

None for Rprop as a state-of-the-art candidate. Worth one check each: (i) SAGA-Muon and the whitened steps of N3 with
a permutation per pass in N3's harness (18 passes here); (ii) the sign pattern of the table mean per coordinate as a
detector of the freeze of a cooled method below its critical factor (persistent signs = lagging coordinates), in place
of the pooled vote that fails in B; (iii) ergodicity of the projective chain of D1 on least squares.
