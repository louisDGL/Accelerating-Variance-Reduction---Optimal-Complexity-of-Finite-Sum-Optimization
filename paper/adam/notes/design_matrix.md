# Design "matrix": table methods for matrix parameters (finite sums)

Status: DRAFT in progress (agent design-matrix, 22 Dec 2026, started 19:57 CET). Numbers: none final yet; the jobs
`adam-pm-mnist-A..D` are running. Everything below is the plan and the first, unconfirmed observations.

Files: prototype `adam/experiments/proto_matrix.py` (self-contained numpy/scipy; one loop, see its docstring), results
`adam/results/proto_matrix.json` (written by `merge`), this note.

## Candidates under test (one SAGA table of the n x K residuals, estimator omega as in the paper)

- order: independent batches (`iid`, the paper's stream) or a fresh permutation per pass (`perm`);
- metric (right factor, d x d): identity; diag(X^T X/n) + delta; the diagonal squared-gradient metric of the table (N3);
  the feature covariance X^T X/n + delta I, dense or rank r from a subsample; the curvature-weighted covariance read
  off the table, S_w = (1/n) sum_i (1 - |p_i|^2) x_i x_i^T + delta I, dense or rank r, refreshed once per pass; one
  rank-r metric per class;
- step: linear (constant lr); polar in the coordinates of the metric on a geometric cooldown; polar with an automatic
  cooldown (lr multiplied by exp(gamma cos(U_t, U_{t-1}))).

## Protocol

Same for every family: scan (lr = base 4^k, 4 passes, seed 0) -> ratio-2 grid of 5 lr x 5 values of the second
parameter (delta, q or gamma), tuning seeds 0 and 1, score = median value after 16 passes -> extensions at an edge ->
refinement by sqrt 2 -> seeds 10..14, 65 passes. MNIST: the benchmark of note N3 (the loop reproduces N3's stored runs
of SAGA and of covariance-metric SAGA on seed 10 to the 3 digits printed).

## First observations (unconfirmed)

- MNIST, linear steps: the selected dampings of every covariance-type metric are about 1 and the 16-pass gaps about
  4e-6 to 1e-5, with or without permutations, dense or rank 32: the limit is not the memory of the table but the
  directions whose curvature is the ridge alone, which contract at lr lam/delta per update.
- soft-cond (b = 1): polar steps in the covariance metric with a permutation and q = 0.45 reach 1e-6 in about 10
  passes on 4 seeds of 5, against 15 to 18 for covariance-metric SAGA.
