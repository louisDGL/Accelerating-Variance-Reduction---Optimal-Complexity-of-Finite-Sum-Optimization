# N2: screening of SAGA-table estimators inside Adam-type steps (hypothesis H7)

Status: NUMERICAL, unreviewed (agent N2, 21 Dec 2026, 16:40 CET). First version: coarse pass only; the refined pass
(finer grids, 5 tuning and 10 confirmation seeds) is being added below as it comes in.

Files: library `adam/lab/vradam.py`, script `adam/experiments/n2_screen.py`, results `adam/results/n2_screen.json`
(top level: coarse pass; key `fine`: refined pass). Every number below is printed by
`python3 adam/experiments/n2_screen.py table` (coarse) or read from the JSON.

## 1. Benchmark, methods, validations

Benchmark of `paper/paper_saga_to_muon.tex`: the two non-square conditioning-limited instances `soft-cond` (ridge
softmax) and `ls-cond` (ridge least squares), n = 200, K x d = 8 x 40, kappa = 1e4, alpha = 2, built by
`muon/experiments/common.py` with their exact minimizers; W_0 = 0; cost in passes over the data (the initial full table
counts as 1 pass; plain minibatch Adam has no table and starts at 0); target: relative squared distance
||W - W_*||_F^2 / ||W_0 - W_*||_F^2 = 1e-6. Batches: independent uniform batches of b distinct indices (the index stream
of `muon/lab/vrmuon._draws`), b = 1 and b = 16.

Methods (W <- W - step; omega = SAGA estimator of muon/lab: zbar + lam W + (1/b) sum_B (r_j(W) - rtab_j) x_j^T):

- (A) `adam-vr`: m, v exponential averages of omega and omega^2 (entrywise), Kingma-Ba bias corrections,
  step lr_t m_hat / (sqrt(v_hat) + eps), eps in {0 (0/0 -> 0), 1e-8}; lr_t = lr_0 q^(passes), q = 1 constant.
  With (beta1, beta2) = (0, 0) and eps = 0 this is the sign control of the paper (validated, below).
  **AdamSAGA** (Batardiere and Kwon, arXiv:2307.12615, as reported by `paper/adam/notes/lit_vr_adaptive.md`: Adam fed
  by the SAGA estimator, beta = (0.9, 0.999), constant learning rate, no theory) is method (A) with
  (0.9, 0.999) at q = 1. It is a published baseline and is tuned as its own family: with eps = 1e-8 and bias
  corrections (coarse and refined pass), and "as written" in that source (no eps, no bias correction; refined pass).
- (B) `adam-rawv`: m from omega, v from the squares of the RAW minibatch gradient (1/b) sum_B r_j(W) x_j^T + lam W,
  eps = 1e-8; constant learning rate and cooldown.
- (C) `table-metric`: SAGA with a constant step gamma in the diagonal metric (V + delta)^(-p), normalized to mean one,
  V = (1/n) sum_i (r_i x_i^T + lam W)^2 from the table (= (R o R)^T (X o X)/n + 2 lam W o zbar + lam^2 W o W),
  delta = 1e-6 mean(V), p in {1/2, 1}, V refreshed once per pass (`pass`) or at every table write (`inc`).
- (D) sign control: identical to (A) at (0, 0), eps = 0 (not run twice).
- (E) baselines through `muon/lab/vrmuon.vr_muon`: SAGA (constant step), B-SAGA (damped innovation theta), the
  paper's SAGA-Muon recipe (exact polar factor, fixed length, geometric cooldown, no momentum), the covariance-metric
  SAGA of the paper (`placement='metric', metric_source='cov'`); plain minibatch Adam (no table, (0.9, 0.999, 1e-8))
  with the same cooldown grid.

Softmax: the per-sample gradients sum to zero over the K rows; as `vr_muon` does for its sign control, every
estimator is centred over the rows before it enters m and v, and the step is centred again (gauge direction kept at 0).

**Validations (command `validate`, seed 3, 20 passes, both instances, b in {1, 16}; also rerun inside the first
cluster job): PASSED.**
- SAGA through the new loop vs `vr_muon(estimator='saga', placement='euclid')`: bitwise identical trajectories and
  final iterates (4/4 cells); vs `algorithms.saga` (b = 1): max relative difference of the recorded distances
  4.5e-16 (softmax) and 2.5e-15 (least squares) (different summation order, same indices).
- (A) with beta1 = beta2 = 0, eps = 0 vs `vr_muon(orth='sign', length='const', schedule='geometric')`: bitwise identical
  (4 cells x q in {0.8, 1}).

## 2. Protocol as run

Coarse pass (the saved prompt's protocol; 2 cluster jobs of 28 cores, 67 s and 110 s of wall time):
- grids: lr_0 of ratio 2 over 9 values, 0.4 x 2^(-5..3) at b = 16 and 0.1 x 2^(-5..3) at b = 1 (sign-type and Adam
  steps), 2.0 x / 0.2 x 2^(-5..3) for the polar recipe, q in {0.6, 0.7, 0.8, 0.9, 1}; gamma R^2 of ratio 2
  (2^(1..9) at b = 16, 2^(-2..6) at b = 1; B-SAGA 2^(3..11) / 2^(0..8), theta in {0.3, 0.2, 0.1}); c_metric
  2^(-2..5) / 2^(-4..3), metric floor in {0, 0.01}; (beta1, beta2) in {(0,0), (0.9,0.99), (0.9,0.999), (0.9,0.9),
  (0,0.9)} for (A) (eps 0 and 1e-8) and (B);
- tuning: 3 seeds (0, 1, 2), 60 passes, a run stops at 1e-9 or on divergence; score = geometric mean over seeds of the
  passes to 1e-6, a miss counting 60 (1 + log10(lowest rel / 1e-6)), a divergence infinity; when the selected point is
  on an edge of the step axis, two values of ratio 2 are added beyond it (at most 2 rounds); in the end no selection
  sits on an edge of its step axis;
- confirmation: the selected point of every family on 5 fresh seeds (10..14), 300 passes, no stop;
- H7 (i): (A) with eps = 0 at a constant learning rate, lr1 = best constant lr of the tuning, lr1/2, lr1/4, seeds 10-12,
  300 passes from W_0 = 0 (floor = median rel over the last 100 passes) and 100 passes from W_* + 0.1 lr G/||G||_F
  (floor = median over the last 50); H7 (ii): (B) at the same three constant learning rates.

Changes to the saved prompt: the sign control is not run twice (bitwise identical to (A) at (0,0), eps = 0); AdamSAGA
added as its own family. Nothing else was reduced: the four cells, the five (beta1, beta2) pairs, both eps, the five
q values, 3 tuning and 5 confirmation seeds, 60 and 300 passes were all run.

## 3. Coarse results (5 confirmation seeds, 300 passes)

"Passes to 1e-3 / 1e-9 / 1e-12" and "lowest rel" show where a method stalls; "—" = not reached by the median seed.

#### soft-cond|b=1

| method | passes to 1e-6: median [min, max] | seeds | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | selected point | edge |
|---|---|---|---|---|---|---|
| cov-metric SAGA | 18.0 [16.4, 20.6] | 5/5 | 8.2 / 29.6 / 44.4 | 1.1e-30 (2.4e-30) | c_metric=1, metric_floor=0.01 | - |
| SAGA-Muon recipe (polar, vr_muon) | 27.5 [26.7, 28.2] | 5/5 | 12.4 / 42.3 / 58.2 | 2.8e-29 (4.5e-29) | lr=0.1, q=0.8 | - |
| adam-vr b=(0,0) eps=0 | 28.4 [27.3, 29.6] | 5/5 | 13.3 / 43.3 / 58.8 | 2.4e-29 (2.4e-29) | lr=0.05, q=0.8 | - |
| adam-vr b=(0,0) eps=1e-08 | 28.7 [27.1, 29.3] | 5/5 | 13.2 / 42.3 / 55.3 | 6.3e-14 (8.4e-14) | lr=0.05, q=0.8 | - |
| adam-vr b=(0,0.9) eps=0 | 30.1 [29.8, 31.0] | 5/5 | 13.9 / 47.6 / 66.9 | 3.6e-15 (4.1e-14) | lr=0.2, q=0.8 | - |
| adam-vr b=(0,0.9) eps=1e-08 | 30.1 [29.8, 31.0] | 5/5 | 13.9 / 47.6 / — | 1.7e-12 (3.7e-12) | lr=0.2, q=0.8 | - |
| adam-vr b=(0.9,0.9) eps=0 | 32.2 [32.0, 33.0] | 5/5 | 15.0 / 54.3 / — | 3.9e-11 (9.6e-11) | lr=0.2, q=0.8 | - |
| adam-vr b=(0.9,0.9) eps=1e-08 | 32.2 [32.0, 33.0] | 5/5 | 15.0 / 54.4 / — | 7.6e-11 (1.5e-10) | lr=0.2, q=0.8 | - |
| B-SAGA | 38.3 [28.4, 46.3] | 5/5 | 15.0 / 58.0 / 76.0 | 5.5e-30 (6.0e-30) | gamma=16, theta=0.2 | - |
| adam-rawv b=(0,0.9) | 43.6 [42.9, 45.6] | 5/5 | 20.0 / 70.9 / 98.7 | 4.0e-28 (4.8e-28) | lr=0.2, q=1 | - |
| adam-rawv b=(0.9,0.9) | 43.8 [42.7, 45.2] | 5/5 | 19.6 / 70.5 / 97.6 | 5.8e-28 (6.3e-28) | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.99) eps=0 | 45.5 [44.9, 49.4] | 5/5 | 20.9 / 75.2 / 107.0 | 1.9e-29 (2.5e-29) | lr=0.05, q=0.9 | - |
| adam-vr b=(0.9,0.99) eps=1e-08 | 45.5 [44.9, 49.4] | 5/5 | 20.9 / 75.2 / 105.4 | 3.1e-16 (1.2e-15) | lr=0.05, q=0.9 | - |
| adam-rawv b=(0.9,0.99) | 53.9 [51.9, 55.5] | 5/5 | 23.6 / 86.4 / 119.3 | 1.5e-27 (4.9e-27) | lr=0.2, q=1 | - |
| adam-rawv b=(0.9,0.999) | 55.9 [53.7, 58.0] | 5/5 | 25.0 / 89.5 / 123.2 | 2.6e-27 (1.5e-26) | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | 56.4 [48.4, 65.8] | 5/5 | 26.4 / 116.0 / — | 8.3e-12 (2.4e-10) | lr=0.8, q=0.9 | - |
| adam-vr b=(0.9,0.999) eps=1e-08 | 56.4 [48.2, 65.8] | 5/5 | 26.4 / 116.1 / — | 2.9e-11 (3.5e-10) | lr=0.8, q=0.9 | - |
| table-metric p=0.5 inc | 60.4 [60.3, 60.6] | 5/5 | 25.8 / 97.3 / 135.1 | 1.9e-25 (3.7e-25) | gamma=8 | - |
| table-metric p=0.5 pass | 60.5 [60.3, 60.6] | 5/5 | 25.8 / 97.4 / 135.1 | 1.9e-25 (3.7e-25) | gamma=8 | - |
| SAGA | 69.6 [69.5, 69.7] | 5/5 | 32.6 / 108.0 / 147.1 | 3.2e-24 (3.3e-24) | gamma=4 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/5 | 47.1 / — / — | 3.4e-06 (4.1e-06) | lr=0.003125, q=1 | - |
| table-metric p=1 pass | — [—, —] | 0/5 | 61.7 / — / — | 1.2e-05 (1.3e-04) | gamma=16 | - |
| table-metric p=1 inc | — [—, —] | 0/5 | 63.6 / — / — | 1.3e-04 (4.3e-04) | gamma=16 | - |
| Adam minibatch (no table) b=(0.9,0.999) | — [—, —] | 0/5 | — / — / — | 1.9e-02 (2.2e-02) | lr=0.8, q=0.9 | - |
| adam-rawv b=(0,0) | — [—, —] | 0/5 | — / — / — | 2.1e-02 (9.8e-01) | lr=0.0003906, q=1 | - |

#### ls-cond|b=1

| method | passes to 1e-6: median [min, max] | seeds | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | selected point | edge |
|---|---|---|---|---|---|---|
| cov-metric SAGA | 16.6 [14.7, 21.1] | 5/5 | 8.7 / 23.3 / 29.3 | 1.6e-30 (1.7e-30) | c_metric=0.25, metric_floor=0 | - |
| adam-vr b=(0,0) eps=0 | 31.5 [30.9, 32.1] | 5/5 | 16.7 / 47.0 / 62.2 | 5.9e-30 (6.7e-30) | lr=0.1, q=0.8 | - |
| adam-vr b=(0,0) eps=1e-08 | 31.5 [31.0, 32.4] | 5/5 | 16.4 / 46.9 / 61.0 | 5.1e-14 (8.9e-14) | lr=0.1, q=0.8 | - |
| B-SAGA | 32.1 [30.7, 34.1] | 5/5 | 19.1 / 44.7 / 58.3 | 3.5e-28 (6.0e-28) | gamma=8, theta=0.1 | - |
| SAGA-Muon recipe (polar, vr_muon) | 34.7 [34.5, 35.0] | 5/5 | 18.8 / 49.8 / 65.2 | 2.3e-29 (2.4e-29) | lr=0.2, q=0.8 | - |
| adam-vr b=(0,0.9) eps=0 | 57.9 [57.6, 59.1] | 5/5 | 25.7 / 91.6 / 125.5 | 5.9e-28 (7.0e-28) | lr=0.05, q=0.9 | - |
| adam-vr b=(0,0.9) eps=1e-08 | 57.9 [57.6, 59.1] | 5/5 | 25.7 / 91.5 / 125.8 | 3.3e-14 (3.6e-14) | lr=0.05, q=0.9 | - |
| adam-vr b=(0.9,0.9) eps=0 | 60.2 [58.5, 60.5] | 5/5 | 26.6 / 94.8 / 130.5 | 1.9e-25 (5.4e-24) | lr=0.05, q=0.9 | - |
| adam-vr b=(0.9,0.9) eps=1e-08 | 60.2 [58.6, 60.5] | 5/5 | 26.6 / 94.7 / 130.8 | 9.0e-14 (1.3e-13) | lr=0.05, q=0.9 | - |
| adam-vr b=(0.9,0.99) eps=0 | 74.2 [72.6, 75.3] | 5/5 | 32.0 / 122.1 / 190.1 | 8.0e-13 (2.6e-12) | lr=0.2, q=0.9 | - |
| adam-vr b=(0.9,0.99) eps=1e-08 | 74.2 [72.6, 75.3] | 5/5 | 32.0 / 122.1 / — | 8.6e-12 (1.6e-11) | lr=0.2, q=0.9 | - |
| SAGA | 98.8 [98.3, 99.1] | 5/5 | 42.4 / 158.7 / 220.0 | 1.3e-16 (1.4e-16) | gamma=2 | - |
| adam-rawv b=(0,0.9) | 127.4 [126.6, 131.3] | 5/5 | 52.2 / 208.3 / 291.6 | 5.0e-13 (8.3e-13) | lr=0.05, q=1 | - |
| adam-rawv b=(0.9,0.9) | 127.5 [126.1, 130.9] | 5/5 | 51.8 / 208.2 / 291.1 | 4.8e-13 (8.0e-13) | lr=0.05, q=1 | - |
| table-metric p=1 pass | 201.5 [200.1, 202.8] | 5/5 | 71.7 / — / — | 9.9e-09 (1.1e-08) | gamma=4 | - |
| table-metric p=1 inc | 201.6 [200.0, 203.5] | 5/5 | 71.5 / — / — | 1.0e-08 (1.1e-08) | gamma=4 | - |
| adam-rawv b=(0.9,0.999) | — [211.3, —] | 2/5 | 39.6 / — / — | 2.0e-06 (2.8e-05) | lr=0.1, q=1 | - |
| adam-rawv b=(0.9,0.99) | — [296.6, —] | 1/5 | 41.6 / — / — | 1.2e-05 (4.6e-05) | lr=0.1, q=1 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/5 | 47.4 / — / — | 3.1e-05 (4.0e-05) | lr=0.00625, q=1 | - |
| adam-vr b=(0.9,0.999) eps=1e-08 | — [—, —] | 0/5 | 47.4 / — / — | 3.1e-05 (4.0e-05) | lr=0.00625, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | — [—, —] | 0/5 | 47.4 / — / — | 3.2e-05 (4.0e-05) | lr=0.00625, q=1 | - |
| table-metric p=0.5 inc | — [251.6, —] | 1/5 | 50.0 / — / — | 3.9e-05 (9.3e-05) | gamma=4 | - |
| table-metric p=0.5 pass | — [252.5, —] | 1/5 | 49.9 / — / — | 4.2e-05 (1.0e-04) | gamma=4 | - |
| Adam minibatch (no table) b=(0.9,0.999) | — [—, —] | 0/5 | — / — / — | 1.1e-02 (1.4e-02) | lr=0.8, q=0.9 | - |
| adam-rawv b=(0,0) | — [—, —] | 0/5 | — / — / — | 1.0e+00 (1.0e+00) | lr=0.0007813, q=0.9 | - |

#### soft-cond|b=16

| method | passes to 1e-6: median [min, max] | seeds | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | selected point | edge |
|---|---|---|---|---|---|---|
| cov-metric SAGA | 17.1 [16.1, 17.4] | 5/5 | 7.8 / 27.6 / 39.8 | 6.2e-31 (6.7e-31) | c_metric=16, metric_floor=0.01 | - |
| SAGA-Muon recipe (polar, vr_muon) | 21.3 [21.1, 22.4] | 5/5 | 11.5 / 31.4 / 43.6 | 5.4e-14 (6.5e-12) | lr=8, q=0.7 | - |
| B-SAGA | 35.1 [34.7, 35.4] | 5/5 | 17.0 / 54.0 / 73.2 | 8.7e-30 (8.9e-30) | gamma=128, theta=0.2 | - |
| adam-vr b=(0.9,0.9) eps=0 | 44.5 [41.8, 46.4] | 5/5 | 21.5 / 73.4 / 104.8 | 4.2e-30 (5.3e-30) | lr=0.2, q=0.9 | - |
| adam-vr b=(0.9,0.9) eps=1e-08 | 44.5 [41.8, 46.4] | 5/5 | 21.5 / 72.2 / 101.2 | 2.1e-15 (6.1e-15) | lr=0.2, q=0.9 | - |
| adam-rawv b=(0.9,0.9) | 50.9 [45.9, 53.6] | 5/5 | 24.5 / 77.2 / 106.0 | 1.3e-29 (2.0e-29) | lr=0.8, q=1 | - |
| adam-rawv b=(0.9,0.99) | 53.5 [49.4, 57.9] | 5/5 | 25.7 / 83.2 / 112.5 | 2.1e-29 (1.0e-28) | lr=0.8, q=1 | - |
| adam-rawv b=(0.9,0.999) | 58.4 [51.2, 62.6] | 5/5 | 27.4 / 90.0 / 121.3 | 2.8e-29 (7.7e-28) | lr=0.8, q=1 | - |
| adam-vr b=(0,0) eps=0 | 63.7 [60.9, 65.0] | 5/5 | 26.6 / 111.6 / — | 3.2e-10 (1.2e-09) | lr=0.4, q=0.9 | - |
| adam-vr b=(0,0) eps=1e-08 | 64.0 [63.3, 68.9] | 5/5 | 28.2 / 109.6 / — | 3.5e-10 (1.9e-08) | lr=0.4, q=0.9 | - |
| SAGA | 70.7 [69.4, 71.6] | 5/5 | 32.7 / 109.5 / 148.0 | 3.6e-24 (3.0e-16) | gamma=64 | - |
| adam-vr b=(0,0.9) eps=0 | 76.4 [71.5, 77.9] | 5/5 | 30.2 / — / — | 3.7e-08 (7.3e-08) | lr=0.8, q=0.9 | - |
| adam-vr b=(0,0.9) eps=1e-08 | 76.4 [71.4, 77.9] | 5/5 | 30.2 / — / — | 3.7e-08 (7.3e-08) | lr=0.8, q=0.9 | - |
| adam-rawv b=(0,0.9) | 100.7 [99.7, 106.5] | 5/5 | 43.9 / 162.0 / 223.9 | 2.6e-16 (6.3e-16) | lr=0.4, q=1 | - |
| table-metric p=0.5 inc | 119.3 [119.2, 119.5] | 5/5 | 49.9 / 193.3 / 269.2 | 6.2e-14 (6.3e-14) | gamma=64 | - |
| table-metric p=0.5 pass | 119.4 [119.2, 119.5] | 5/5 | 50.0 / 193.3 / 269.2 | 6.2e-14 (6.2e-14) | gamma=64 | - |
| table-metric p=1 pass | 168.0 [167.8, 168.2] | 5/5 | 61.6 / 279.7 / — | 2.9e-10 (3.0e-10) | gamma=128 | - |
| table-metric p=1 inc | 168.1 [167.7, 168.2] | 5/5 | 61.6 / 279.9 / — | 2.9e-10 (3.1e-10) | gamma=128 | - |
| adam-vr b=(0.9,0.99) eps=0 | — [—, —] | 0/5 | 28.4 / — / — | 2.0e-06 (2.4e-05) | lr=6.4, q=0.9 | - |
| adam-vr b=(0.9,0.99) eps=1e-08 | — [—, —] | 0/5 | 35.4 / — / — | 7.1e-06 (1.5e-05) | lr=12.8, q=0.9 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/5 | 32.4 / — / — | 5.2e-05 (7.9e-05) | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | — [—, —] | 0/5 | 32.4 / — / — | 5.2e-05 (7.6e-05) | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.999) eps=1e-08 | — [—, —] | 0/5 | 32.4 / — / — | 5.2e-05 (7.9e-05) | lr=0.2, q=1 | - |
| Adam minibatch (no table) b=(0.9,0.999) | — [—, —] | 0/5 | — / — / — | 1.8e-02 (2.0e-02) | lr=3.2, q=0.9 | - |
| adam-rawv b=(0,0) | — [—, —] | 0/5 | — / — / — | 9.5e-01 (9.9e-01) | lr=0.00625, q=0.9 | - |

#### ls-cond|b=16

| method | passes to 1e-6: median [min, max] | seeds | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | selected point | edge |
|---|---|---|---|---|---|---|
| cov-metric SAGA | 15.0 [14.0, 16.1] | 5/5 | 8.7 / 21.8 / 27.8 | 1.6e-30 (1.6e-30) | c_metric=4, metric_floor=0 | - |
| SAGA-Muon recipe (polar, vr_muon) | 30.0 [26.4, 34.2] | 5/5 | 16.0 / 41.4 / 56.0 | 3.4e-30 (5.9e-08) | lr=1, q=0.8 | - |
| B-SAGA | 50.8 [50.1, 51.6] | 5/5 | 25.1 / 79.2 / 108.8 | 6.7e-30 (7.2e-30) | gamma=64, theta=0.2 | - |
| adam-vr b=(0.9,0.9) eps=0 | 78.1 [74.8, 82.8] | 5/5 | 36.2 / 142.6 / — | 7.3e-10 (7.5e-09) | lr=0.8, q=0.9 | - |
| adam-rawv b=(0.9,0.9) | 80.6 [70.2, 253.9] | 5/5 | 42.2 / 205.0 / — | 1.9e-10 (4.1e-07) | lr=0.4, q=1 | - |
| adam-vr b=(0.9,0.9) eps=1e-08 | 81.9 [74.9, 84.2] | 5/5 | 36.2 / — / — | 5.8e-09 (2.0e-08) | lr=0.8, q=0.9 | - |
| adam-rawv b=(0.9,0.99) | 104.0 [74.6, 118.6] | 5/5 | 42.6 / 159.0 / 201.2 | 6.2e-17 (1.3e-12) | lr=0.4, q=1 | - |
| adam-rawv b=(0.9,0.999) | 165.6 [158.9, 212.5] | 5/5 | 72.6 / 254.6 / — | 2.8e-11 (1.0e-09) | lr=0.2, q=1 | - |
| adam-rawv b=(0,0.9) | 262.6 [258.3, 265.7] | 5/5 | 106.3 / — / — | 2.1e-07 (2.4e-07) | lr=0.1, q=1 | - |
| table-metric p=0.5 inc | — [—, —] | 0/5 | 121.5 / — / — | 1.4e-06 (1.5e-06) | gamma=16 | - |
| table-metric p=0.5 pass | — [—, —] | 0/5 | 121.6 / — / — | 1.4e-06 (1.5e-06) | gamma=16 | - |
| table-metric p=1 inc | — [—, —] | 0/5 | 142.4 / — / — | 1.3e-05 (1.8e-05) | gamma=32 | - |
| SAGA | — [—, —] | 0/5 | 164.8 / — / — | 1.5e-05 (1.5e-05) | gamma=8 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/5 | 50.4 / — / — | 4.6e-05 (5.9e-05) | lr=0.4, q=1 | - |
| adam-vr b=(0.9,0.999) eps=1e-08 | — [—, —] | 0/5 | 50.4 / — / — | 4.6e-05 (5.9e-05) | lr=0.4, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | — [—, —] | 0/5 | 50.4 / — / — | 4.6e-05 (5.8e-05) | lr=0.4, q=1 | - |
| adam-vr b=(0.9,0.99) eps=0 | — [—, —] | 0/5 | 53.6 / — / — | 1.8e-04 (3.2e-04) | lr=0.1, q=1 | - |
| adam-vr b=(0.9,0.99) eps=1e-08 | — [—, —] | 0/5 | 53.6 / — / — | 2.7e-04 (3.1e-04) | lr=0.1, q=1 | - |
| table-metric p=1 pass | — [—, —] | 0/5 | 280.6 / — / — | 7.4e-04 (7.5e-04) | gamma=16 | - |
| adam-vr b=(0,0.9) eps=0 | — [—, —] | 0/5 | — / — / — | 1.6e-03 (1.8e-03) | lr=0.8, q=0.9 | - |
| adam-vr b=(0,0.9) eps=1e-08 | — [—, —] | 0/5 | — / — / — | 1.6e-03 (1.8e-03) | lr=0.8, q=0.9 | - |
| adam-vr b=(0,0) eps=1e-08 | — [—, —] | 0/5 | — / — / — | 5.2e-03 (5.4e-03) | lr=0.4, q=0.9 | - |
| adam-vr b=(0,0) eps=0 | — [—, —] | 0/5 | — / — / — | 6.1e-03 (7.4e-03) | lr=0.4, q=0.9 | - |
| Adam minibatch (no table) b=(0.9,0.999) | — [—, —] | 0/5 | — / — / — | 2.1e-02 (2.4e-02) | lr=0.2, q=1 | - |
| adam-rawv b=(0,0) | — [—, —] | 0/5 | — / — / — | 9.9e-01 (1.0e+00) | lr=0.025, q=0.7 | - |

(H7 table: Section 5.)
