# Benchmark baselines, group "promise": SketchySAGA (SSN and Nystrom preconditioners)

Written 2026-12-22. Files: `adam/bench/methods/sketchysaga_ssn.py`, `sketchysaga_nys.py` (same folder),
`adam/bench/tests/test_promise.py`. Numbers are *numerical* (scaled track, `lam = 1/n`, `b = 128` unless said).

## 1. Source, and what was read

Frangella, Rathore, Zhao, Udell, "PROMISE: Preconditioned Stochastic Optimization Methods by Incorporating Scalable
Curvature Estimates", arXiv:2309.02014v3 (title, authors, version checked through the arXiv API; 52 pages).
Read on rendered pages (`pdftoppm -r 110`): p. 8 (SSN, eq. (1)-(2), Lemma 1; largest eigenvalue of `H_S2 P^-1`
"via powering", scipy `eigs`), p. 9 (Algorithms 1-2; Nystrom eq. (3)), p. 10 (eq. (4), Woodbury formula), p. 11
(defaults `rho = 1e-3`, `r = 10`, `b_H = floor(sqrt(n))`), p. 12 (Table 5), p. 17 (Algorithm 4; update period
`u = ceil(n/b_g)` for a non-constant Hessian; `b_g = 256`), p. 18 (table stored as scalars, regularization apart;
step actually used `eta = max{1/(2(nu n + lambda_P)), 1/(3 lambda_P)}`), p. 33 (setup of Section 6: `nu = 1e-2/n`,
stop at the absolute gap 1e-4, epochs = data passes of gradients), p. 39 (Table 10). The paper treats binary GLMs
only (logistic and ridge regression): no multiclass experiment, no multiclass rule.
The authors' code (github.com/udellgroup/PROMISE, fetched as text, never executed) gave what the paper leaves open:
table at zero, one permutation per epoch, Hessian weights `/b_H`, `eigs` defaults, normalized rows, stable Nystrom.

## 2. What is implemented

One loop for both files (`sketchy_saga` in `sketchysaga_ssn.py`), Algorithm 4: table of residuals at zero (no
initial pass); once per pass, from update 0, two independent Hessian batches of `floor(sqrt(n))` rows, the
preconditioner `P` on the first, `lambda_P = lambda_max((H_S2 + lam I) P^-1)` on the second, the step above; then
`W <- W - eta P^-1 (g + lam W)` with the SAGA estimator `g`. Batches reshuffled per pass (public code).

**Adaptation to K classes (the choice that matters).** Eq. (1) defines `P = (1/b_H) sum hess f_i(w) + rho I` for
general `f_i`. For the softmax loss `hess f_i(W) = (diag(p_i) - p_i p_i^T) (x) x_i x_i^T`, a `Kd x Kd` matrix that
couples the classes. Both files use this full subsampled Hessian, not a per-class block diagonal: the block
diagonal drops the terms `-p_ik p_il` and only bounds the Hessian from above up to a factor 2, so it would be a
weaker method than the published one. For `K = 2` the Hessian lives on `w = w_1 - w_0`, where the update is
exactly the paper's binary update with `nu_binary = lam/2` and `rho_binary = rho/2` (*derived*, change of
variables); the step rule uses `nu = lam`, at most 17 % below the binary rule on the main track.
- `sketchysaga_ssn` (dense only): exact `P^-1`. The Hessian blocks are weighted Gram matrices (`weighted_gram`,
  `K(K-1)/2` per batch; diagonal blocks from the zero row sums). When `b_H < d` they are written in an orthonormal
  basis `V` of the row space of `X_S`: `P^-1 G = [(H_red + rho I)^-1 (G V)] V^T + (G - G V V^T)/rho`, the operator
  of the paper's Woodbury form, factorized differently because the harness gives no access to rows. `lambda_P`
  from dense blocks of the second batch. Charged per pass: `2 b_H` gradients and `(K(K-1) + 2) b_H/n` matrix passes.
- `sketchysaga_nys` (dense and sparse): rank-10 randomized Nystrom approximation of the same `Kd x Kd` Hessian
  (sketch: 10 Hessian-matrix products on `b_H` rows; construction of the public code; Woodbury inverse of p. 10);
  `lambda_P` by ARPACK on matrix-free products, as in the paper.

Tuned: `step_scale` (multiplier of the automatic step; centre 1, coarse ratio 2) and `rho` (centre 1e-3, ratio 16;
`max(rho, lam)` is used: the paper requires `rho >= nu`). Default track: `step_scale = 1`, `rho = 1e-3` (published).

## 3. Deviations from the source

1. Gradient batch `b = prob.b = 128` (cell of the benchmark); the paper suggests 256.
2. SSN factorization in the row space instead of Cholesky of `X X^T` (same `P^-1`, checked to 3e-13, Section 4).
3. SSN: `lambda_P` from Gram blocks of the second batch, `eigs` tolerance 1e-4, instead of matrix-free products at
   machine precision (same quantity; avoids about 30 `b_H` charged gradients per pass).
4. Nystrom: `eigs` with `ncv = 6`, `tol = 1e-2` instead of the scipy defaults: 6 to 9 products instead of 30,
   `lambda_P` within 0.1 % (Section 4). The protocol charges each Hessian product on a sample as a gradient, the
   paper does not: per pass about `(10 + 8) b_H` extra gradients, 12 to 16 % of the counted passes on phishing,
   pendigits and rcv1 (a cost of the protocol's accounting).
5. `r = 10` is kept for the whole `Kd`-dimensional Hessian (about one direction per class when `K = 10`).
6. Seeded `eigs` start vector, Hessian batches, test matrix; table mean recomputed as in `core.saga_run`.
7. Not done: SSN on sparse data, although the paper recommends SSN there (Table 5, p. 12): it needs the rows of
   the Hessian batch (`X_S X_S^T`), which the primitives do not give. Only the Nystrom file runs on sparse data.

## 4. Tests

`python3 adam/bench/tests/test_promise.py unit` (local, seconds; reference = dense Hessians rebuilt from `Kd`
Hessian-vector products, an independent primitive), pendigits (K = 10) / phishing (K = 2): SSN `P^-1 G` against a
dense solve 3.4e-14 / 3.1e-13 (`b_H >= d`) and 3.5e-14 / 1.7e-13 (row-space form); `lambda_P` against dense
eigenvalues 5e-10 or better; Nystrom `U^T U = I` to 2e-15, `P P^-1 = I` to 3e-13, `H_nys <= H` to 5e-15, exact
(5e-14) when the rank exceeds rank(H); its `lambda_P` 1.0e-3 / 1.9e-4 from the dense value in 6 / 9 products.

Cells run with `python3 adam/bench/run.py tune` (printed by `run.py report`). Passes to the relative gap 1e-6,
median [min, max] over seeds 10-14, selected (step_scale, rho) in parentheses:

| dataset | method | tuned | default | best other method stored (tuned) |
|---|---|---|---|---|
| phishing | sketchysaga_ssn | 17 [15, 20] (1.30, 6.3e-3) | 24 [19, 84] | saga_muon 32, saga 48 |
| phishing | sketchysaga_nys | 21 [20, 23] (3.08, 0.10) | 39 [34, 41] | |
| pendigits | sketchysaga_ssn | 10 [10, 11] (1.83, 1e-3) | 13 [13, 16] | sag_ls 32 |
| pendigits | sketchysaga_nys | 57 [32, 96] (3.08, 1.6e-4) | 91 [88, 95] | |
| a9a | sketchysaga_ssn | 81 [74, 92] (0.46, 0.256) | fails (1e-3 on 4 of 5 seeds) | none stored yet |
| a9a | sketchysaga_nys | 100 [91, 100], 3 of 5 seeds (0.39, edge) | fails (1e-3 in 15) | |
| rcv1 | sketchysaga_nys | 9 [9, 9] (1.09, 1e-3) | 9 [9, 10] | saga default 28 (one seed, harness author) |

All five seeds reach 1e-6 except where stated. The required test (phishing and pendigits, tuned step) passes for
both files; SSN also passes with the published defaults and has the fewest passes stored on both. pendigits/Nystrom:
the selection (32 passes on the tuning seeds) is next to the stability edge; a9a/Nystrom: `rho < lam` is clipped.

**a9a, scaled track: a weakness of the method on this preprocessing, not a bug.** Dividing one-hot features by
their root mean square makes the rows very unequal (squared norms: mean 123, median 71, max 32,660; raw track: at
most 14). A Hessian batch of 180 uniformly sampled rows misses the rare, amplified features; there `P^-1 = 1/rho`
and `lambda_P` (180 other rows) does not see them either: the automatic step is too large (*heuristic* reading).
Check on the raw track (`test_promise.py runs --datasets a9a --track raw`, defaults, seeds 10-12): SSN reaches 1e-6
in 7.5, 9, 9 passes, Nystrom in 38, 57, 35. The paper's code normalizes the rows. The same is likely on the other
one-hot datasets (w8a, mushrooms; *not tested*).

**Number of the source** (Table 10, p. 39): SketchySAGA-NySSN, defaults, rcv1 (the same 20,242 rows), `nu = 1e-2/n`,
`b_g = 256`: 49 epochs to the absolute gap 1e-4. Here (`test_promise.py runs --datasets rcv1 --methods
sketchysaga_nys --lam ill --b 256 --abs 1e-4 --passes 200`, seeds 10-12): 58.5, 58.2, 62.7 epochs of stochastic
gradients (65, 65, 70 counted passes): 19 to 28 % more, on a harder problem (the benchmark's `lam = 1e-2/n` is
`nu_binary = 0.5e-2/n`, with `rho_binary = 5e-4`): a consistency check, not a reproduction.

**MNIST** (development data; `test_promise.py runs --datasets mnist --scales 1,2 [--rhos ..]`, seeds 10-12;
`paper/adam/notes/n3_mnist.md`, passes to the absolute gap 1e-6 on seeds 10-14: cov-Adam 18 (17 with a post hoc
damping), cov-SAGA 19, SAGA-Muon 21, SAGA 58). Passes to the relative gap 1e-6 / to the absolute gap 1e-6:
- SSN, published defaults: 16 / 17 on the three seeds. Other (step_scale, rho), no full tuning: (2, 1e-3) 20-21 /
  21-22; seeds 10-11: (2, 1.6e-2) 15 / 16; (1, 1.6e-2) 27-28 / 30-31; (2, 0.256) 35-36 / 39; (1, 0.256) not reached.
- Nystrom, defaults: 67-68 / 73-74; `step_scale = 2`: 34-36 / 37-39 (identical numbers on two nodes).
- So SSN without tuning is level with the best of n3 in passes (17 against 17 to 19), ahead of SAGA-Muon (21), and
  far behind in time: 119 to 129 s of loop time to 1e-6 in a pool of 12 (n3, other conditions: cov-SAGA 7.5 s,
  SAGA-Muon 5.2 s), 6.4 matrix passes. Of the loop time (3 passes, one loaded core, throwaway probe) 61 % is in the
  solves of the updates (size `K b_H = 2440`: inherent to exact subsampled Newton on `Kd` variables) and 30 % in the
  Hessian blocks (in part an artefact of the interface, item 7 of Section 3).

## 5. Status and limits

- `sketchysaga_ssn`: faithful for `P^-1`, the step rule and the schedule; factorization, `lambda_P` route and
  batch size differ (Section 3). Expensive in time when `K b_H` or `Kd` is large.
- `sketchysaga_nys`: faithful to eq. (3)-(4), Algorithm 4 and the public construction; weak when `K` is large
  (rank 10 for `K - 1` classes) and taxed by the protocol's charge on Hessian products.
- Not run: `run.py time` (it rewrites the `_timing.json` shared with other groups), the raw-track and
  `lam = 1e-2/n` cells, `b` = 16 and 1024, news20 (`Kd` = 1.24e6), the official `tune` on MNIST (minutes per run).
- Reference values created with `run.py ref` for these tests: a9a (scaled and raw, main `lam`), rcv1 (ill).
