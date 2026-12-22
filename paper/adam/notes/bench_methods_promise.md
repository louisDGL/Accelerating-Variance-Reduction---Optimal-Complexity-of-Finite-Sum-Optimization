# Benchmark baselines, group "promise": SketchySAGA (SSN and Nystrom preconditioners)

Written 2026-12-22 by the agent of the group. Files: `adam/bench/methods/sketchysaga_ssn.py`,
`adam/bench/methods/sketchysaga_nys.py`, `adam/bench/tests/test_promise.py`. Every number below is *numerical*
(one run per seed, harness of `adam/bench/`, scaled track and `lam = 1/n` unless said otherwise, `b = 128`).

## 1. Source, and what was read

Frangella, Rathore, Zhao, Udell, "PROMISE: Preconditioned Stochastic Optimization Methods by Incorporating Scalable
Curvature Estimates", arXiv:2309.02014v3 (title, authors and version checked through the arXiv API; 52 pages).
Read on rendered pages (`pdftoppm -r 110`): p. 8 (SSN, eq. (1)-(2), Lemma 1, phase 2 = largest eigenvalue of
`H_S2 P^-1` "via powering", scipy `eigs`), p. 9 (Algorithms 1-2; Nystrom eq. (3)), p. 10 (eq. (4), Woodbury formula),
p. 11 (defaults `rho = 1e-3`, `r = 10`, `b_H = floor(sqrt(n))`), p. 12 (Table 5: which preconditioner where),
p. 17 (Algorithm 4, SketchySAGA; update period `u = ceil(n/b_g)` for a non-constant Hessian; `b_g = 256`),
p. 18 (table stored as scalars with the regularization kept apart; step actually used
`eta = max{1/(2(nu n + lambda_P)), 1/(3 lambda_P)}`). Located with `pdftotext` only, not read on the page: Section 6
setup (`nu = 1e-2/n`, stop at absolute gap 1e-4) and Table 10 (p. 39). The paper treats binary GLMs only (logistic
and ridge regression); it has no multiclass experiment and no multiclass rule.
The authors' code (github.com/udellgroup/PROMISE, fetched as text, never executed) was read for what the paper
leaves open: table and average start at zero, one permutation per epoch cut into batches, Hessian weights divided
by `b_H`, `eigs(k=1, 'LM')` with scipy defaults, and the stable Nystrom construction (shift, Cholesky, SVD).

## 2. What is implemented

One loop for both files (`sketchy_saga` in `sketchysaga_ssn.py`), Algorithm 4: table of residuals at zero (no
initial pass); once per pass, starting at update 0, two independent Hessian batches of `floor(sqrt(n))` rows, the
preconditioner `P` on the first, `lambda_P = lambda_max((H_S2 + lam I) P^-1)` on the second, the step above; then
`W <- W - eta P^-1 (g + lam W)` with the SAGA estimator `g`. Batches reshuffled per pass (public code).

**Adaptation to K classes (the choice that matters).** Eq. (1) of the paper defines `P = (1/b_H) sum hess f_i(w)
+ rho I` for general `f_i`. With the softmax loss, `hess f_i(W) = (diag(p_i) - p_i p_i^T) (x) x_i x_i^T`, a
`Kd x Kd` matrix that couples the classes. Both files use this full subsampled Hessian, not a per-class
block-diagonal surrogate: the block diagonal drops the terms `-p_ik p_il` and only bounds the Hessian from above up
to a factor 2, so it would be a weaker method than the published one. For `K = 2` the Hessian lives on
`w = w_1 - w_0` and this `P` is exactly the paper's binary preconditioner with `rho_binary = rho/2` (and
`nu_binary = lam/2`): the benchmark's two-class problems are the paper's problems up to these factors 2.
- `sketchysaga_ssn` (dense only): exact `P^-1`. The blocks of the Hessian are weighted Gram matrices (primitive
  `weighted_gram`, `K(K-1)/2` per batch; diagonal blocks from the zero row sums). When `b_H < d` they are written
  in an orthonormal basis `V` of the row space of `X_S`, and `P^-1 G = [(H_red + rho I)^-1 (G V)] V^T + (G - G V
  V^T)/rho`: the same operator as the paper's Woodbury form, factorized differently because the harness gives no
  access to rows. `lambda_P` from dense blocks of the second batch (no Hessian-vector product charged as a
  gradient). Charged per pass: `2 b_H` gradients and `(K(K-1) + 2) b_H/n` matrix passes (only `K(K-1)` if `b_H >= d`).
- `sketchysaga_nys` (dense and sparse): rank-10 randomized Nystrom approximation of the same `Kd x Kd` Hessian,
  sketch = 10 Hessian-matrix products on `b_H` rows, construction of the public code, inverse by the Woodbury
  formula of p. 10; `lambda_P` by ARPACK on matrix-free products, as in the paper.

Hyperparameters. Tuned: `step_scale` (multiplier of the automatic step; box centred on 1, coarse ratio 2) and
`rho` (centre 1e-3, coarse ratio 16; `max(rho, lam)` is used since the paper requires `rho >= nu`). Default track:
`step_scale = 1`, `rho = 1e-3` (published). Fixed: `b_H`, period one pass, `r = 10`, table at zero, reshuffling.

## 3. Deviations from the source

1. Gradient batch `b = prob.b = 128` (cell of the benchmark); the paper suggests 256.
2. SSN factorization in the row space instead of Cholesky of `X X^T` (same `P^-1`, checked to 1e-13, Section 4).
3. SSN: `lambda_P` from Gram blocks of the second batch with `eigs` tolerance 1e-4 instead of matrix-free products
   at machine precision (same quantity; avoids charging about 30 `b_H` gradients per pass under the protocol).
4. Nystrom: `eigs` with `ncv = 6`, `tol = 1e-2` instead of the scipy defaults (`ncv = 20`, `tol = 0`): 6 to 9 products
   instead of 30, `lambda_P` within 0.1 % (Section 4). The protocol charges every Hessian product on a sample as a
   gradient, which the paper does not: per pass `(10 + about 8) b_H` extra gradients, i.e. 11 to 16 % of the
   counted passes on phishing, pendigits and rcv1. This is a cost of the protocol, not of my implementation.
5. `r = 10` is kept for the whole `Kd`-dimensional Hessian (about one direction per class when `K = 10`).
6. The start vector of `eigs`, the Hessian batches and the test matrix come from a seeded generator (reproducible).
7. The table mean is recomputed from the table every `core.REMEAN_PASSES` pass, like `core.saga_run`.
8. Not done: SSN on sparse data. The paper recommends SSN there (Table 5, p. 12), but it needs the rows of the
   Hessian batch (`X_S X_S^T`), which the primitives do not give. Only the Nystrom file runs on rcv1/realsim/news20.

## 4. Tests

`python3 adam/bench/tests/test_promise.py unit` (local, seconds; reference = dense Hessians rebuilt from `Kd`
Hessian-vector products, an independent primitive). pendigits (K = 10) and phishing (K = 2): SSN `P^-1 G` against a
dense solve, relative error 3.4e-14 / 3.1e-13 (`b_H >= d`) and 3.5e-14 / 1.7e-13 (row-space form, `b_H < d`);
`lambda_P` against dense eigenvalues 5e-10 or better; Nystrom `U^T U = I` to 2e-15, `P P^-1 = I` to 3e-13,
`H_nys <= H` (largest eigenvalue of the difference 5e-15), exact (5e-14) when the rank exceeds rank(H);
`lambda_P` of the benchmark setting against dense: 1.0e-3 and 1.9e-4 relative, in 6 and 9 products (30 with the
scipy defaults).

Benchmark cells through `python3 adam/bench/run.py tune` (24 configurations plus counted extensions, seeds 0-1,
then seeds 10-14; printed by `python3 adam/bench/run.py report`). Passes to the relative gap 1e-6, median [min, max]:

| dataset | method | tuned | default | best other method stored (tuned) |
|---|---|---|---|---|
| phishing | sketchysaga_ssn | 17 [15, 20] (1.30, 6.3e-3) | 24 [19, 84] | saga_muon 32, saga 48 |
| phishing | sketchysaga_nys | 21 [20, 23] (3.08, 0.10) | 39 [34, 41] | |
| pendigits | sketchysaga_ssn | 10 [10, 11] (1.83, 1e-3) | 13 [13, 16] | sag_ls 32 |
| pendigits | sketchysaga_nys | 57 [32, 96] (3.08, 1.6e-4) | 91 [88, 95] | |
| a9a | sketchysaga_ssn | 81 [74, 92] (0.46, 0.256) | fails (1e-3 on 4/5 seeds) | |
| a9a | sketchysaga_nys | 100 [91, 100], 3/5 seeds (0.39, edge) | fails (1e-3 in 15) | |
| rcv1 | sketchysaga_nys | 9 [9, 9] (1.09, 1e-3) | 9 [9, 9] | saga default 28 (harness author) |

All seeds reach 1e-6 except where stated. The required test (1e-6 on phishing and pendigits with a tuned step)
passes for both files; SSN also passes with the published defaults and is the fastest method stored on both.
pendigits/Nystrom: the selection (32 passes on the tuning seeds) sits near the stability edge of the step, hence
the spread on the reporting seeds.

**a9a, scaled track: a real weakness of the method on this preprocessing, not a bug.** Dividing one-hot features by
their root mean square makes the rows of a9a very unequal (squared norms: mean 123, median 71, max 32,660; raw: 14
for every row). A Hessian batch of 180 uniformly sampled rows misses the rare, amplified features, `P^-1 = 1/rho`
in those directions and `lambda_P` (another 180 rows) does not see them either: the automatic step is too large.
Check on the raw track (`test_promise.py runs --datasets a9a --track raw`, defaults, seeds 10-12): SSN reaches 1e-6
in 7.5, 9, 9 passes and Nystrom in 38, 57, 35. The paper normalizes the rows of its data (public code), the benign
case. The same is to be expected on w8a and mushrooms (one-hot features); reviewers should know it before reading
the scaled-track table as "SketchySAGA is slow".

Comparison with a number of the source: Table 10 (p. 39): SketchySAGA-NySSN, defaults, rcv1 (same 20,242 rows),
`nu = 1e-2/n`, `b_g = 256`, 49 epochs to the absolute gap 1e-4. Here (`test_promise.py runs --datasets rcv1
--methods sketchysaga_nys --lam ill --b 256 --abs 1e-4 --passes 200`, seeds 10-12): 58.5, 58.2, 62.7 epochs of
stochastic gradients (65, 65, 70 counted passes). Same order, about 20-28 % more; the problems differ by the
factors 2 of Section 2 (the benchmark's `lam = 1e-2/n` is `nu_binary = 0.5e-2/n`, a harder problem, with
`rho_binary = 5e-4`), so this is a consistency check, not a reproduction.

MNIST (development data; `test_promise.py runs --datasets mnist --scales 1,2`, seeds 10-12; reference of
`paper/adam/notes/n3_mnist.md`: cov-SAGA 19 passes to the absolute gap 1e-6, SAGA-Muon 21, SAGA 58-59):
MNIST_RESULTS

## 5. Status and limits

- `sketchysaga_ssn`: faithful to eq. (1) and Algorithms 1, 2, 4 for the operator and the step rule; the
  factorization and the batch size differ (Section 3). Cost: `K(K-1)/2` Gram matrices per Hessian batch, heavy when
  `Kd` is large (MNIST: 0.4 matrix passes per pass, each worth about `d/K = 78` gradient passes of arithmetic).
- `sketchysaga_nys`: faithful to eq. (3)-(4), Algorithm 4 and the public construction; weak when `K` is large
  because rank 10 is shared by `K - 1` classes, and taxed by the protocol's charge on Hessian products.
- Not run: the `time` command (it rewrites the `_timing.json` shared with other groups), the raw track and
  `lam = 1e-2/n` cells, the sensitivity in `b`, news20 (K = 20, `Kd` = 1.24e6: the Nystrom factor holds 1.2e7 floats).
- Reference values created for these tests with `run.py ref`: a9a (scaled and raw, main), rcv1 (ill).
