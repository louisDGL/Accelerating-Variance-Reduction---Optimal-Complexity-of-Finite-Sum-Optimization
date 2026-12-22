# Design "matrix": polar steps in a low-rank feature metric, SAGA table, permuted passes (WP-SAGA-Muon)

Status: NUMERICAL, unreviewed (agent design-matrix, 22 Dec 2026, 19:57-21:20 CET). Own verdict: **narrow** (Section 9).
Every number below is printed by `python3 adam/experiments/proto_matrix.py report` from
`adam/results/proto_matrix.json` (prototype: `adam/experiments/proto_matrix.py`, self-contained numpy/scipy, one loop).
"Passes" = component gradients / n, the full gradient that fills the table being the first pass; half-pass resolution.

## 1. Result in eight lines

1. On the MNIST benchmark of the paper (b = 128, gap 1e-6, seeds 10-14) the design needs **13.0 passes** (dense metric,
   automatic cooldown), **13.5** (rank 32 or 8, automatic) and **14.5** (rank 32 or dense, geometric cooldown), against
   **19.0** for covariance-metric SAGA (18.5 with permutations) at the same tuning budget: 21 to 32 % fewer passes.
2. On MNIST the three ingredients are needed together: metric + polar step with independent batches 21.0 (17.5 with
   the automatic rule); polar step + permutation without metric 19.0 (19.5 automatic); metric + permutation with the
   linear step 18.5.
3. In time on one thread the design does NOT win: rank-32 SAGA with permutations (18.5 passes) takes 3.2 s to 1e-6, the
   design 3.9 s (rank 32, automatic), SAGA-Muon 4.4 s, SAGA 6.8 s, dense covariance-metric SAGA 7.2 s (Section 3).
4. **The gain is not robust.** Same data at b = 16: the design needs 30.5 passes, rank-32 covariance SAGA 19.0.
   Digits: 51.0 against 43.5 for the paper's recipe at b = 4; 27.0 against 42.0 at b = 16. USPS (b = 16 and 128): with
   the mandated 16-pass selection the design freezes near 3e-4 to 4e-4, while the same step with independent batches is
   the only family that reaches 1e-6 within 65 passes (55 to 62); the design reaches it (61.5) only at b = 128 with
   the second selection rule.
5. The automatic cooldown is wide in its two parameters on MNIST at b = 128 (27 of 33 tuning configurations below 1e-6
   after 16 passes, against 4 of 29 for the geometric cooldown and 0 of 31 for covariance-metric SAGA) and **fails in
   the nine other settings tried** (MNIST at b = 16, digits and USPS at two batch sizes, four instances at b = 1).
6. A metric read off the table (curvature-weighted covariance, dense or low rank) does not beat the fixed covariance
   metric on MNIST (19.5 to 21.5 passes); it gains 2.5 passes on the small softmax instance with permutations.
7. On least squares the permutation alone gives most of the gain (linear step 12.0, polar 11.5, against 16.5).
8. What holds on every softmax data set but MNIST at b = 16: a polar step in the (low-rank) covariance metric beats
   covariance-metric SAGA; which sampling order and cooldown it needs changes from one setting to the next.

## 2. The algorithm

Data x_i in R^d, residual r_i(W) in R^K (softmax: p_i - e_{y_i}; least squares: W x_i - y_i), ridge lam, W in R^{K x d}.

    hyperparameters: rank r = 32, subsample m = 4000, damping delta (MNIST: 1.0, see Section 4),
                     either (lr_0, q) [geometric] or (lr_0, gamma) [automatic]; batch b
    buffers: table R (n x K), its mean Gbar = R^T X / n (K x d), V (d x r), c (r), U_prev (K x d), lr
    set-up:  W = 0;  R_i = r_i(W) for all i;  Gbar = R^T X / n                      (first pass)
             X_s = m rows of X drawn uniformly;  (V, h) = top-r eigenpairs of X_s^T X_s / m by randomized subspace
             iteration (oversampling 8, one power step);  c_j = 1 - (delta / (h_j + delta))^(1/2)
             half(G) := (G - ((G V) * c) V^T) / delta^(1/2)          [G M^(1/2), M = (V diag(h) V^T + delta I)^(-1)]
    every pass: draw a fresh permutation of 1..n and cut it into consecutive batches B of b indices; for each B:
        1. cur_i = r_i(W) for i in B;   D = sum_{i in B} (cur_i - R_i) x_i^T
        2. omega = Gbar + lam W + D / |B|                                  (SAGA estimator, table not yet updated)
        3. U = polar(half(omega))       (softmax: polar factor on the gauge subspace 1^T W = 0, as in the paper)
        4. geometric: lr = lr_0 q^(passes of updates done)
           automatic: if U_prev exists: lr = lr * exp(gamma <U, U_prev> / rank(U));   U_prev = U
        5. W = W - lr * half(U)
        6. Gbar = Gbar + D / n;   R_i = cur_i for i in B

Defaults used in the runs: r = 32, m = 4000, one power step. Tuned: delta, lr_0 and q or gamma. Selected on MNIST:
(lr_0, q, delta) = (0.08, 0.75, 1.0); automatic (0.02, 0.052, 1.0) at rank 32 and (0.32, 0.052, 1.0) dense.

## 3. Cost next to SAGA (MNIST, K = 10, d = 784, b = 128; one process, one BLAS thread, loop only)

| | flops per update | memory | set-up | us/update | passes | seconds to 1e-6 |
|---|---|---|---|---|---|---|
| SAGA | 2 b d K | n K + K d | none | 279 | 52.0 | 6.8 |
| SAGA-Muon (independent batches / permutation) | + SVD of (K-1) x d | same | none | 452 / 513 | 30.0 (21.0 with N3's rule) / 19.0 | 6.3 (4.4) / 4.4 |
| covariance-metric SAGA, dense | + K d^2 | + d^2 | X^T X / n 0.62 s + eigh 0.07 s | 757 | 19.0 | 7.2 |
| rank-32 covariance SAGA, permutation | + 2 K d r | + d r | sketch 0.036 s | 370 | 18.5 | 3.2 |
| design, rank 32, geometric | + 4 K d r + SVD | + d r + K d | sketch 0.035 s | 641 | 14.5 | 4.2 |
| design, rank 32, automatic | same + K d | same | same | 646 | 13.5 | 3.9 |
| design, dense metric, automatic | + 2 K d^2 + SVD | + d^2 | 0.72 s | 1638 | 13.0 | 10.0 |

One full gradient takes 0.107 s on the same thread; the parenthesis (4.4) is derived (20 passes x 452 us). The SVD
of the (K-1) x d matrix is about 170 us of the 646 (452 - 279); a polar factor from the (K-1) x (K-1) Gram matrix is
2.5 times cheaper in the micro-benchmark of `report` (loaded host) and agrees to 5e-16 on a well-conditioned matrix
(not used in the runs, not validated near convergence): with it the design would need about 3.3 s (derived, not
measured), still not less than rank-32 SAGA. The dense variant is not competitive in time.

## 4. Special cases

r = 0, independent batches, geometric cooldown: the SAGA-Muon recipe of the paper (M5-M8); with permutations: its
finding M7. Linear step instead of step 3-5: SAGA in a rank-r sketch of the feature covariance (r = d: the
covariance-metric SAGA of the paper; with a Hessian sketch: SketchySAGA). K = 1: a normalized SAGA step in the
metric. No table (minibatch gradient, momentum): the step of FISMO with its left factor set to I and its right factor
taken from the features. After W~ = W M^(-1/2), x~ = M^(1/2) x the design is exactly the recipe of the paper on the
whitened instance (ridge (lam/2) |W~ M^(1/2)|^2, no longer isotropic).

## 5. Closest prior art (opened in this session unless marked)

- The project's paper (`paper/paper_saga_to_muon.tex`): table, polar step, cooldown (M5), permutation on four
  synthetic instances (M7), MNIST with independent batches only (M8). Same estimator and step; differs: no metric, no
  automatic rule. Note N3 (this study) ran the polar step in the dense covariance metric with independent batches:
  19-20 passes on MNIST, no gain (reproduced here: 20.0 with N3's rule).
- FISMO, Xu, Yan, Zhang, arXiv:2601.21750 (29 Jan 2026) [HTML through a summarizing fetch; formulas not checked on
  rendered pages]: step P^(-1/2) polar(M) Q^(-1/2), M the momentum of the whitened gradient, Kronecker factors P, Q
  estimated from gradients; minibatches; rate O(1/sqrt T) plus a term sigma sqrt(r)/sqrt(B) that does not vanish.
  Same step form; differs: no finite-sum table (so a floor), no cooldown, no permutation, factors from gradients.
- PROMISE (SketchySVRG/SAGA/Katyusha), Frangella, Rathore, Zhao, Udell, arXiv:2309.02014 [abstract here; Algorithm 4
  as transcribed in `lit_matrix_family_sota.md`]: SAGA with a sketched Hessian preconditioner refreshed lazily. Same
  low-rank-plus-damping metric; differs: linear step, independent sampling, vector parameters.
- Stochastic Newton, Kovalev, Mishchenko, Richtarik, arXiv:1912.01597 [ar5iv HTML through a summarizing fetch]: a
  table of points and the mean of the Hessians at the table; local rate independent of conditioning. Closest to the
  "metric read off the table" rejected here, which keeps one scalar weight per sample and a d x d right factor.
- Variance reduction under reshuffling: Ying, Yuan, Sayed, arXiv:1708.01383; Malinovsky, Sailanbayev, Richtarik,
  arXiv:2104.09342 [abstracts]. Step length from the agreement of successive directions: hypergradient descent,
  Baydin et al., arXiv:1703.04782 [abstract only; the multiplicative cosine form is recalled, not verified].
- Not opened here: Yang et al., arXiv:1408.3115 (leverage scores and preconditioned finite sums; read by the
  literature agent of the paper, `muon/literature_check.md`); Rprop, delta-bar-delta (recalled).

Queries: web search "SAGA OR SVRG variance reduction polar factor OR orthogonalized OR Muon steps in whitened
coordinates feature covariance preconditioner random reshuffling linear convergence finite sum matrix parameters"
(FISMO, MARS-type momentum variance reduction for Muon, nothing with a table); web search on the Stochastic Newton
title; five arXiv API queries (Muon + variance reduction + SAGA/SVRG: 0 entries; four refused, HTTP 429); `grep` of
`lit_vr_adaptive.md`, `lit_matrix_family_sota.md`, `muon/literature_check.md` (queries S16, S17: no polar step with a
table in a whitened or Kronecker metric). **Novelty claimed: the combination and its measured interplay only.**

## 6. MNIST (B1): n = 60,000, d = 784, K = 10, lam = 1e-4, b = 128, W_0 = 0, budget 65 passes

Protocol, identical for every family: scan (lr = base 4^k, k = -4..4, 4 passes, seed 0) for each of 5 values of the
second parameter (delta in {1e-3..10}, q in {0.3, 0.45, 0.6, 0.75, 0.9}, gamma in {0.01..1}) -> ratio-2 grid of 5 lr
around the scan's best (25 configurations), seeds 0 and 1, score = median gap after 16 passes -> up to two extensions
at an edge -> refinement (lr x 2^(+-1/2), second parameter one half step) -> seeds 10-14. Configurations per
family: 29 to 36 (SAGA: 7 to 9, one parameter). Polar steps inherit delta from the linear step in the same metric.
The loop reproduces N3 and the paper: SAGA at 1.25: 58.0; SAGA-Muon at (0.04, 0.85): 23.0; at N3's (0.226, 0.75):
21.0; covariance-metric SAGA at N3's (8.192, 1.6): 19.0 (medians, seeds 10-14).

| family | independent batches | fresh permutation |
|---|---|---|
| SAGA | 52.0 | 53.0 |
| SAGA on standardized features (diag(X^T X/n) + delta) | 48.0 | 56.0 |
| best diagonal table method of N3 (squared gradients, power 1/2) | 33.5 | 34.0 |
| SAGA-Muon recipe | 30.0 (this grid); 21.0 (N3's rule); 23.0 (paper's rule) | 19.0 |
| covariance-metric SAGA, dense / rank 32 | 19.0 / 19.5 | 18.5 / 18.5 |
| table metric S_w, linear step: dense / rank 32 / rank 8 | 20.0 / 21.0 / 21.0 | 19.5 / 21.5 / 21.5 |
| polar step in the covariance metric, geometric: dense / rank 32 | 21.0 / 21.0 | **14.5 / 14.5** |
| polar step in the covariance metric, automatic: dense / rank 32 | 17.5 / - | **13.0 / 13.5** |
| polar step in the rank-32 table metric: geometric / automatic | 17.5 / 18.0 | 16.0 / 15.5 |

Per-seed spread at most 1.5 passes in every row (design: 13.0 on five seeds; 13.5 on five seeds). The rank-32 automatic
row was run with delta fixed at 1.0, the value its parent family selected (group E1, same grid otherwise). Post hoc,
not equal budget: smaller dampings for the polar step are worse (rank 32, delta = 0.1: 20.5; 0.01: never).
Rank 8 with permutations (group D2): linear step 21.5, polar geometric 15.5, polar automatic **13.5**; the automatic
rule without any metric: 19.5. So rank 8 keeps the gain of the automatic variant, and the metric is needed.
Same data at b = 16 (group C16, rank 32, same protocol, 29 to 41 configurations): **the gain is gone.** Rank-32
covariance SAGA 19.0 (independent batches) and 19.5 (permutations); polar step in the metric 24.0 with independent
batches and **30.5 for the design** (permutations; seeds 26.5 to 39.0; q = 0.9 selected in both); automatic rule: never.

## 7. Instances of the paper (B2): n = 200, K x d = 8 x 40, kappa = 1e4, b = 1, relative squared distance 1e-6

Same protocol (dampings {1e-6..1e-2}), budget 100 passes; medians over seeds 10-14 ("-": fewer than 3 seeds reach it).

| family (order) | soft-cond (rotated) | soft-axis | ls-cond (rotated) | ls-axis |
|---|---|---|---|---|
| SAGA (iid) | - | - | 99.0 | 97.0 |
| SAGA-Muon recipe (iid) | 25.75 (4/5) | 27.5 (4/5) | 48.5 | 47.5 |
| standardized SAGA (iid / perm) | 58.0 / 96.0 | 18.5 / 17.0 | - / - | 19.0 / 13.5 |
| diagonal table metric (iid / perm) | 55.0 / 48.5 | 18.5 / 15.5 | 84.5 / 85.0 | 19.0 / 14.5 |
| covariance-metric SAGA (iid / perm) | 18.0 / 17.0 | 18.0 / 17.0 | 16.5 / 12.0 | 17.5 / 12.0 |
| table metric S_w, linear (perm): dense / rank 8 | 14.5 / 14.0 | 15.5 / 16.5 | n/a | n/a |
| **design, geometric (perm): dense / rank 8** | **10.5 / 12.0** | **12.0 / 12.0** | **11.5 / 15.5** | **11.0 / 15.0** |
| design, automatic (perm) | never | never | never | never |

soft-cond, dense: seeds 10, 10, 10.5, 10.5, 17 (one slow seed: the selected q = 0.45 is next to the freezing
threshold). The 16-pass rule is harsh for the slow baselines; with the rule "passes to 1e-6 on the tuning seeds":
soft-cond: SAGA 50.0 (N2: 50.2), SAGA-Muon recipe 28.5 (4/5), covariance-metric SAGA 18.0 / 17.0, design 10.5 (dense,
same selection) and 10.5 on 3 seeds of 5 at rank 8 (two frozen); ls-cond: SAGA 99.0, SAGA-Muon 45.5,
covariance-metric SAGA 16.5 / 12.0, design 11.5 / 15.5; soft-axis: SAGA 69.0 with permutations (2 seeds of 5 with
independent batches), recipe 42.5 (5/5; it was 27.5 on 4/5 above), covariance-metric SAGA 18.0 / 17.0, design 12.0
(dense and rank 8); ls-axis: SAGA 97.0, recipe 45.0, covariance-metric SAGA 17.5 / 12.0, design 11.0 / 15.0.

## 8. Digits and USPS (B3): same model, K = 10, lam = 1e-4, budget 65 passes, gap 1e-6

Digits (sklearn load_digits, 1797 x 64, pixels / 16; L-BFGS reference, certificate 2.3e-12), b = 4. 16-pass rule: the
design FAILS: its selected cooldown (q = 0.75) is the best after 16 passes (1.8e-4 against 5.5e-4 for covariance-metric
SAGA and 8.4e-4 for the polar step with independent batches) and freezes at 3.4e-5 (0 seeds of 5); with independent
batches and q = 0.9 the polar steps reach 1e-6 in 46.0 (dense metric), 46.5 (rank 8) and 47.5 (no metric) passes, the
table metric with the linear step in 60.0, covariance-metric SAGA on 1 seed of 5, SAGA and the diagonal metrics never.
Rule "passes to 1e-6 on the tuning seeds": recipe with independent batches 43.5, polar steps in the metric with
independent batches 46.0 (rank 8: 46.5), **design 51.0 (dense and rank 8): 17 % MORE passes than the recipe**;
covariance-metric SAGA 55.0 with permutations. At b = 16, same rule: design 27.0 at rank 8 (5 seeds of 5) and 26.5
dense (3 of 5, two frozen); recipe 42.0 (independent batches), 31.25 (permutations, 4 of 5); covariance-metric SAGA
54.5; with the 16-pass rule the design reaches 1e-6 on 3 seeds of 5 (26.5, 27.0).

USPS: LIBSVM "usps" (training part, 7291 x 256, features in [-1, 1] as distributed). I downloaded nothing: the file
`adam/data/usps.npz` was fetched by another agent of the study (its field `source` holds the LIBSVM URL). L-BFGS
reference (certificate 2.9e-11); b = 16 set a priori (456 updates per pass, as MNIST), b = 128 added; group U (ten
families, two orders; table metrics not run). Median gap after 65 passes; in parentheses the passes to 1e-6 when at
least 3 seeds reach it (on 5 seeds unless noted).

| family | b = 16, 16-pass rule | b = 16, target rule | b = 128, 16-pass rule | b = 128, target rule |
|---|---|---|---|---|
| SAGA (iid) | 1.5e-3 | 1.5e-3 | 9.0e-3 | 5.4e-3 |
| standardized / diagonal table metric (iid) | 9.1e-4 / 1.2e-3 | 9.1e-4 / 1.2e-3 | 7.9e-3 / 5.6e-3 | 7.9e-3 / 6.1e-3 |
| SAGA-Muon recipe (iid / perm) | 7.2e-5 / 2.1e-3 | 4.7e-6 / 1.1e-4 | 1.9e-5 / 9.5e-4 | 7.2e-6 / 8.8e-6 |
| covariance-metric SAGA (iid / perm) | 4.5e-4 / 2.6e-3 | 3.2e-4 / 2.9e-4 | 6.3e-4 / 3.2e-4 | 3.5e-4 / 3.2e-4 |
| polar step in the metric, iid: dense / rank 32 | 9.6e-7 (62.0, 3 seeds) / 1.1e-6 | 2.1e-6 / 2.1e-6 | 4.2e-7 (55.0) / 5.3e-7 (57.0) | 1.1e-6 / 9.8e-7 (64.0, 3 seeds) |
| **design (perm), geometric: dense / rank 32** | 4.1e-4 / 4.2e-4 | 7.3e-6 / 6.6e-6 | 2.9e-4 / 3.1e-4 | 7.0e-7 (61.5) / 7.3e-7 (62.5) |
| design (perm), automatic: dense / rank 32 | 11 / 11 | 12 / 12 | 1.9e-3 / 1.8e-3 | 1.7e-4 / 1.9e-4 |

Reading: (i) polar steps in the covariance metric are the only family that reaches 1e-6 within the budget, where
covariance-metric SAGA stays above 2.9e-4 and the recipe above 4.7e-6; rank 32 does as well as the dense metric.
(ii) The permutation helps only at b = 128 under the target rule; under the 16-pass rule it selects q = 0.75 (best
after 16 passes: 1.0e-3 against 2.1e-3 with independent batches and 4.4e-3 for covariance-metric SAGA) and freezes.
(iii) The automatic rule never reaches 1e-6 (best: 2.4e-6 with independent batches at b = 128, target rule).
(iv) The budget of 65 passes is too short for this data set: most cells are "not reached", not ratios.

## 9. Theory, with statuses

- (derived) After W~ = W M^(-1/2) the design is the recipe of the paper on whitened features; with independent
  batches the estimator is unbiased for every fixed M (nothing is claimed for permutations) and the minimizer is the
  only point where the table and the iterate can rest (Prop. comp (c) of the paper, T4 of this study; their
  hypotheses on the regularizer were not re-checked for the non-isotropic ridge).
- (derived; numerically close) Why linear steps stall near 19 passes on MNIST: in directions whose data curvature is
  below lam the step contracts by lr lam/delta per update, so the gap shrinks by exp(-2 (n/b) lr lam/delta) per pass:
  0.47 at the selected (8.0, 1.0); measured between passes 12 and 18: 0.52 (dense), 0.51 (rank 32). A smaller delta
  needs a smaller lr, so the selection stays at delta = 1: the limit is conditioning in the weak directions, not the
  memory of the table, which is why permutations alone gain 0.5 pass.
- (heuristic) The polar step gives every singular direction of the K x d estimator the same length, so the weak
  directions are not slowed by lam/delta; with independent batches its cooldown cannot be faster than the memory
  factor e^(-1) per pass (paper, M3), with permutations e^(-2) (M7, note B4, proved for a scalar model). Selected with
  permutations: q = 0.75 on MNIST at b = 128, 0.45 on soft-cond, and 0.9 (the slowest of the grid) on MNIST at
  b = 16 and on USPS under the target rule, where the design loses: there the memory factor is not what limits.
- (derived) On least squares the automatic rule is scale invariant: multiplying W - W*, R - R* and lr by a constant
  multiplies omega by it and leaves U and the cosine unchanged, so the rescaled state is a time-homogeneous Markov
  chain (as Prop. schedule (c) of the paper); (open) the sign of the drift of log lr, hence a rate.
- (open) Why the automatic rule fails outside MNIST at b = 128, and why the gain of the design depends on b. For
  b < rank(U) the batch correction has rank at most b, so rank - b singular directions of omega come from the term
  Gbar + lam W shared by successive estimators and the cosine stays positive: this fits b = 1 and b = 4 but NOT
  b = 16 > 9 (digits, USPS, MNIST) nor USPS at b = 128. A polar step moves by lr per update whatever b, so the path
  per pass is (n/b) lr; no law in b was derived or tested here.
- (numerical) Everything in Sections 6-8: one data set or one instance draw each, 2 tuning and 5 reporting seeds.

## 10. What failed, risks, next steps

Failed: the design itself at b = 16 on MNIST, at b = 4 on digits and under the 16-pass rule on USPS; the automatic
rule in 9 settings of 10; the table-read metric on MNIST (trace weights 1 - |p_i|^2, importance subsample of 4000
rows per pass: 19.5-21.5 passes; the per-class variant was not run); a second automatic rule (normalized
hypergradient <omega M^(1/2), U_prev> / |omega M^(1/2)|_*), which diverged in a smoke test at b = 1 and was not
pursued; smaller dampings for polar steps; the 16-pass selection for every cooled method on digits and USPS.
Risks: (i) the gain is in passes, not in time, and it was found at one batch size of one data set; (ii) the geometric
variant is tuned next to its freezing threshold (one slow seed on soft-cond, frozen seeds on digits) and the tuning
rule cannot see it; (iii) the SAGA-Muon baseline is weak under this grid on MNIST (30.0), so the comparison must use
21.0 (N3); (iv) polar families had a scan of their own but inherited delta; (v) batch sizes 16 (MNIST, digits) and
128 (USPS) and the target rule were added after seeing results: they are reported in full, not selected; (vi) the
stored times of the confirmation runs were taken on loaded nodes (use the single-process table).
Next: a law for lr and q in b (path per pass (n/b) lr); a cooldown that detects freezing (per-pass average of the
cosine, or a restart of lr when the table stops moving); USPS and digits with a budget of 200 passes; the
Gram-matrix polar factor inside the loop; LIBSVM data beyond USPS; acceleration for the weak directions.
