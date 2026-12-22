# N2: screening of SAGA-table estimators inside Adam-type steps (hypothesis H7)

Status: NUMERICAL, reviewed once (agent N2; coarse pass 21 Dec 2026; refined pass, axis-aligned control and this record
completed 22 Dec 2026; contradiction phase 22 Dec 2026: one referee report, 7 findings, all valid or partly valid, see
the review log at the end). Every statement below is a measurement on two synthetic instances (plus their axis-aligned
variants), with one instance draw each; nothing here is proved. Changes of the contradiction phase: the "unexplained
stall" of H7 (ii) is resolved (horizon and stability, no exception left); the 60-pass tuning horizon is disclosed and
its effect measured (ranking unchanged; several per-family entries change); the bounds of the lr^2 law are corrected
and fitted exponents added; q* is now stated with its lr_0 dependence; B-SAGA's theta edge is disclosed; the AdamSAGA
source is verified. Numbers of the review reruns come from `adam/checks/n2_review.py` (subcommands named where used).

Files: library `adam/lab/vradam.py`, script `adam/experiments/n2_screen.py`, results `adam/results/n2_screen.json`
(compact form, 1.8-2 MB; top level: coarse pass on the paper's instances; key `fine`: refined pass on them; key
`axis`: coarse pass on the axis-aligned control; key `axisfine`: refined pass on the control; key `qsweep`: cooldown
sweep of Section 5.2). Every table below is printed by `python3 adam/experiments/n2_screen.py table --md [--section
fine|axis|axisfine]` (no section: coarse pass); the commands that produced the data are in Section 9.

**Summary.** (1) On the paper's two instances (Haar-rotated features), no table-fed Adam-type step beats the paper's
own methods: the covariance-metric SAGA (15-18 passes to 1e-6) wins every cell, the SAGA-Muon recipe (21-33) is second
or tied for second (with B-SAGA, whose damping axis sits at a grid edge on ls b = 1); the best Adam-type variant other than the paper's sign control is 1.1x (softmax, b = 1) to 3.0x
(least squares, b = 16) slower than the recipe (3.1x with a 300-pass tuning horizon, Section 4). (2) On the same instances AdamSAGA (the published heuristic: Adam on
the SAGA estimator, constant learning rate) stays below 1e-6 from some pass on 0/10 seeds in every cell, both with eps
= 1e-8 and bias corrections and as written in its source (no eps, no bias correction); its passages below 1e-6 (3/10
seeds in one cell; as written, 10/10 and 7/10 seeds at b = 16) are followed by a return above 1e-6: its constant-lr
level is the lr^2 floor of H7 (i) (on the axis-aligned control at b = 16 the form as written stays below 1e-6 within
300 passes, through a transient of its stale second moment, Section 6). (3) H7 (i) is confirmed where the runs are
stationary (fitted exponent of level against lr between 1.87 and 2.07 in the refined passes, sign step on ls b = 16
excluded; level / lr^2 constant within 13 % over a factor 4 in lr at b = 1 from W_0 = 0, 25 % for the sign step from
W_* and 22 % at b = 16 from W_* (Section 5.1); exact on least squares by scale invariance); a
geometric cooldown lr_0 q^t converges linearly down to rounding error for q above a threshold q* and freezes below
it; at fixed lr_0 the transition is about 0.02 wide in q, q* moves with lr_0 (a larger lr_0 allows a faster cooldown)
and is seed-dependent at the edge (0.7 to 0.95 on the 0.05 grid at the tuned lr_0, above 0.95 in 6 of 40 cases); the
60-pass tuning picked q below q*, or q = 1, in 13 of the 20 cases on the paper's instances, which costs rounding-error
reach; in the 2 cases measured, both within 0.04 of the threshold, it hardly changes the passes to 1e-6. The threshold phenomenon itself is already reported for the polar recipe
in `paper/paper_saga_to_muon.tex` ((M5), (M7)); N2 measures it for table-fed Adam-type steps. H7 (ii) is confirmed
for every beta2 > 0 pair tested (raw-v variant: linear convergence at a constant lr below its stability limit, with a
rate proportional to lr; at the largest lr tested, 1e-23 to 2e-31 after 300 passes on softmax and on the axis-aligned
control (except (0,0.9) on soft b = 16: 2.3e-12), 7.6e-16 to 1.6e-7 and still decreasing on the rotated least squares
instance; the case (0,0.9) on ls b = 16, reported as an unexplained stall in an earlier version, converges linearly at
lr1/2 and lr1/4 when run to 1000 passes; at lr1 it neither converges nor diverges within 1000 passes). (4) On the axis-aligned control
(same generators without the feature rotation) the picture flips: table-fed Adam-type steps and the fixed table metric
are level with the covariance-metric SAGA (16 % fewer to 32 % more passes) and need 1.2-1.8x fewer passes than the
SAGA-Muon recipe (Section 6). The gain comes from diagonal preconditioning on coordinate-aligned conditioning, not
from Adam's dynamics: the fixed table metric does as well.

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
- Rerun on 22 Dec 2026 with the axis-aligned instances added (command `validate`, local, one process): the 14 rows above
  are reproduced exactly; on soft-axis and ls-axis the same comparisons are bitwise identical (vr_muon, 12 rows) or
  within 1.2e-15 (algorithms.saga, 2 rows).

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
  sits on an edge of its step axis (but other axes are not extended: B-SAGA's damping theta sits at the edge 0.1 of
  its grid {0.3, 0.2, 0.1} on ls-cond b = 1 (coarse and refined) and on soft-axis b = 1 and ls-axis b = 1 (refined);
  extending that axis can only lower the tuning score of that baseline; not run);
- tuning horizon (added in the contradiction phase): a tuning run lasts 60 passes, shorter than the confirmed passes
  to 1e-6 of many selections. 36 refined selections (32 on the paper's instances, key `fine`, 7 of them AdamSAGA; 4 on
  the control, key `axisfine`, all SAGA) were chosen with 0 of their 5 tuning seeds reaching 1e-6 within 60 passes,
  so they rest entirely on the miss penalty (e.g. ls b = 16: 13 families including the best Adam-type step adam-vr
  (0.9,0.9) and SAGA; SAGA in 3 rotated and 4 control cells); list printed by
  `python3 adam/checks/n2_review.py headline`. The
  effect of a 300-pass horizon is reported where it was measured (Sections 4, 5.3, 6);
- confirmation: the selected point of every family on 5 fresh seeds (10..14), 300 passes, no stop;
- H7 (i): (A) with eps = 0 at a constant learning rate, lr1 = best constant lr of the tuning, lr1/2, lr1/4, seeds 10-12,
  300 passes from W_0 = 0 (floor = median rel over the last 100 passes) and 100 passes from W_* + 0.1 lr G/||G||_F
  (floor = median over the last 50); H7 (ii): (B) at the same three constant learning rates.

Changes to the saved prompt: the sign control is not run twice (bitwise identical to (A) at (0,0), eps = 0); AdamSAGA
added as its own family. Nothing else was reduced: the four cells, the five (beta1, beta2) pairs, both eps, the five
q values, 3 tuning and 5 confirmation seeds, 60 and 300 passes were all run.

Refined pass (key `fine`; 4 cluster jobs of 28 cores; same selection rule, written before the runs in the docstring
of `fine_families`): 16 families (the eps = 1e-8 copies of (A), the `inc` refreshes, table-metric p = 1, the minibatch
Adam and the raw-v (0,0) variant were dropped after the coarse pass: identical to their kept twin or dead); AdamSAGA
"as written" in its source (no eps, no bias correction) added; cooled families: q in {0.5, 0.55, ..., 1} (11 values)
x lr_0 of ratio 2^(1/2) (11 values centred on the best coarse point with q < 1); constant-step families: 17 values of
ratio 2^(1/4) centred on the coarse selection (B-SAGA x theta in {0.3, 0.2, 0.1}, covariance metric x floor in
{0, 0.01}); 5 tuning seeds (0-4), 60 passes; confirmation on 10 fresh seeds (20-29), 300 passes; H7 runs as above
(seeds 10-12). Edge extensions: as in the coarse pass; no final selection sits on an edge of its step axis or at
q = 0.5.

Axis-aligned control (keys `axis`, `axisfine`; added 22 Dec 2026, Section 6): instances `soft-axis` and `ls-axis` built
by the same generators with `rotate=False` (feature covariance diag(j^-2), kappa = 1e4, n = 200, 8 x 40, instance seed
0; the planted model and the labels are other draws of the same laws, because the QR draw is skipped). Coarse pass
with the coarse protocol above minus the near-duplicate families (eps = 1e-8 copies of (A), `inc` refreshes: option
`--skip-redundant`), then a refined pass with the refined protocol, centred on the control's own coarse selection.

## 3. Coarse results (5 confirmation seeds, 300 passes)

"Passes to 1e-3 / 1e-9 / 1e-12", "lowest rel" and "final rel" show where a method stalls; "stays below 1e-6 from
pass" is defined in Section 4; "—" = not reached by the median seed. Command: `python3 adam/experiments/n2_screen.py
table --md`.

#### soft-cond|b=1

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 18.0 [16.4, 20.6] | 5/5 | 18.0 [17.0, 21.0] (5/5) | 8.2 / 29.6 / 44.4 | 1.1e-30 (2.4e-30) | 1.3e-30 | c_metric=1, metric_floor=0.01 | - |
| SAGA-Muon recipe (polar, vr_muon) | 27.5 [26.7, 28.2] | 5/5 | 28.0 [27.0, 29.0] (5/5) | 12.4 / 42.3 / 58.2 | 2.8e-29 (4.5e-29) | 2.9e-29 | lr=0.1, q=0.8 | - |
| adam-vr b=(0,0) eps=0 | 28.4 [27.3, 29.6] | 5/5 | 29.0 [28.0, 30.0] (5/5) | 13.3 / 43.3 / 58.8 | 2.4e-29 (2.4e-29) | 2.4e-29 | lr=0.05, q=0.8 | - |
| adam-vr b=(0,0) eps=1e-08 | 28.7 [27.1, 29.3] | 5/5 | 29.0 [28.0, 30.0] (5/5) | 13.2 / 42.3 / 55.3 | 6.3e-14 (8.4e-14) | 6.3e-14 | lr=0.05, q=0.8 | - |
| adam-vr b=(0,0.9) eps=0 | 30.1 [29.8, 31.0] | 5/5 | 31.0 [30.0, 31.0] (5/5) | 13.9 / 47.6 / 66.9 | 3.6e-15 (4.1e-14) | 3.6e-15 | lr=0.2, q=0.8 | - |
| adam-vr b=(0,0.9) eps=1e-08 | 30.1 [29.8, 31.0] | 5/5 | 31.0 [30.0, 31.0] (5/5) | 13.9 / 47.6 / — | 1.7e-12 (3.7e-12) | 1.7e-12 | lr=0.2, q=0.8 | - |
| adam-vr b=(0.9,0.9) eps=0 | 32.2 [32.0, 33.0] | 5/5 | 33.0 [32.0, 33.0] (5/5) | 15.0 / 54.3 / — | 3.9e-11 (9.6e-11) | 3.9e-11 | lr=0.2, q=0.8 | - |
| adam-vr b=(0.9,0.9) eps=1e-08 | 32.2 [32.0, 33.0] | 5/5 | 33.0 [32.0, 33.0] (5/5) | 15.0 / 54.4 / — | 7.6e-11 (1.5e-10) | 7.6e-11 | lr=0.2, q=0.8 | - |
| B-SAGA | 38.3 [28.4, 46.3] | 5/5 | 39.0 [29.0, 47.0] (5/5) | 15.0 / 58.0 / 76.0 | 5.5e-30 (6.0e-30) | 5.5e-30 | gamma=16, theta=0.2 | - |
| adam-rawv b=(0,0.9) | 43.6 [42.9, 45.6] | 5/5 | 44.0 [43.0, 46.0] (5/5) | 20.0 / 70.9 / 98.7 | 4.0e-28 (4.8e-28) | 4.0e-28 | lr=0.2, q=1 | - |
| adam-rawv b=(0.9,0.9) | 43.8 [42.7, 45.2] | 5/5 | 44.0 [43.0, 46.0] (5/5) | 19.6 / 70.5 / 97.6 | 5.8e-28 (6.3e-28) | 5.9e-28 | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.99) eps=0 | 45.5 [44.9, 49.4] | 5/5 | 46.0 [45.0, 50.0] (5/5) | 20.9 / 75.2 / 107.0 | 1.9e-29 (2.5e-29) | 2.1e-29 | lr=0.05, q=0.9 | - |
| adam-vr b=(0.9,0.99) eps=1e-08 | 45.5 [44.9, 49.4] | 5/5 | 46.0 [45.0, 50.0] (5/5) | 20.9 / 75.2 / 105.4 | 3.1e-16 (1.2e-15) | 3.1e-16 | lr=0.05, q=0.9 | - |
| adam-rawv b=(0.9,0.99) | 53.9 [51.9, 55.5] | 5/5 | 54.0 [52.0, 56.0] (5/5) | 23.6 / 86.4 / 119.3 | 1.5e-27 (4.9e-27) | 1.5e-27 | lr=0.2, q=1 | - |
| adam-rawv b=(0.9,0.999) | 55.9 [53.7, 58.0] | 5/5 | 56.0 [54.0, 58.0] (5/5) | 25.0 / 89.5 / 123.2 | 2.6e-27 (1.5e-26) | 2.6e-27 | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | 56.4 [48.4, 65.8] | 5/5 | 57.0 [49.0, 66.0] (5/5) | 26.4 / 116.0 / — | 8.3e-12 (2.4e-10) | 8.3e-12 | lr=0.8, q=0.9 | - |
| adam-vr b=(0.9,0.999) eps=1e-08 | 56.4 [48.2, 65.8] | 5/5 | 57.0 [49.0, 66.0] (5/5) | 26.4 / 116.1 / — | 2.9e-11 (3.5e-10) | 2.9e-11 | lr=0.8, q=0.9 | - |
| table-metric p=0.5 inc | 60.4 [60.3, 60.6] | 5/5 | 61.0 [61.0, 61.0] (5/5) | 25.8 / 97.3 / 135.1 | 1.9e-25 (3.7e-25) | 1.9e-25 | gamma=8 | - |
| table-metric p=0.5 pass | 60.5 [60.3, 60.6] | 5/5 | 61.0 [61.0, 61.0] (5/5) | 25.8 / 97.4 / 135.1 | 1.9e-25 (3.7e-25) | 1.9e-25 | gamma=8 | - |
| SAGA | 69.6 [69.5, 69.7] | 5/5 | 70.0 [70.0, 70.0] (5/5) | 32.6 / 108.0 / 147.1 | 3.2e-24 (3.3e-24) | 3.2e-24 | gamma=4 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/5 | — [—, —] (0/5) | 47.1 / — / — | 3.4e-06 (4.1e-06) | 8.7e-06 | lr=0.003125, q=1 | - |
| table-metric p=1 pass | — [—, —] | 0/5 | — [—, —] (0/5) | 61.7 / — / — | 1.2e-05 (1.3e-04) | 4.8e-03 | gamma=16 | - |
| table-metric p=1 inc | — [—, —] | 0/5 | — [—, —] (0/5) | 63.6 / — / — | 1.3e-04 (4.3e-04) | 2.1e-03 | gamma=16 | - |
| Adam minibatch (no table) b=(0.9,0.999) | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 1.9e-02 (2.2e-02) | 1.9e-02 | lr=0.8, q=0.9 | - |
| adam-rawv b=(0,0) | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 2.1e-02 (9.8e-01) | 2.1e-02 | lr=0.0003906, q=1 | - |

#### ls-cond|b=1

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 16.6 [14.7, 21.1] | 5/5 | 17.0 [15.0, 22.0] (5/5) | 8.7 / 23.3 / 29.3 | 1.6e-30 (1.7e-30) | 2.0e-30 | c_metric=0.25, metric_floor=0 | - |
| adam-vr b=(0,0) eps=0 | 31.5 [30.9, 32.1] | 5/5 | 32.0 [31.0, 33.0] (5/5) | 16.7 / 47.0 / 62.2 | 5.9e-30 (6.7e-30) | 6.2e-30 | lr=0.1, q=0.8 | - |
| adam-vr b=(0,0) eps=1e-08 | 31.5 [31.0, 32.4] | 5/5 | 32.0 [31.0, 33.0] (5/5) | 16.4 / 46.9 / 61.0 | 5.1e-14 (8.9e-14) | 5.1e-14 | lr=0.1, q=0.8 | - |
| B-SAGA | 32.1 [30.7, 34.1] | 5/5 | 33.0 [31.0, 35.0] (5/5) | 19.1 / 44.7 / 58.3 | 3.5e-28 (6.0e-28) | 3.5e-28 | gamma=8, theta=0.1 | - |
| SAGA-Muon recipe (polar, vr_muon) | 34.7 [34.5, 35.0] | 5/5 | 35.0 [35.0, 35.0] (5/5) | 18.8 / 49.8 / 65.2 | 2.3e-29 (2.4e-29) | 2.3e-29 | lr=0.2, q=0.8 | - |
| adam-vr b=(0,0.9) eps=0 | 57.9 [57.6, 59.1] | 5/5 | 58.0 [58.0, 60.0] (5/5) | 25.7 / 91.6 / 125.5 | 5.9e-28 (7.0e-28) | 5.9e-28 | lr=0.05, q=0.9 | - |
| adam-vr b=(0,0.9) eps=1e-08 | 57.9 [57.6, 59.1] | 5/5 | 58.0 [58.0, 60.0] (5/5) | 25.7 / 91.5 / 125.8 | 3.3e-14 (3.6e-14) | 3.3e-14 | lr=0.05, q=0.9 | - |
| adam-vr b=(0.9,0.9) eps=0 | 60.2 [58.5, 60.5] | 5/5 | 61.0 [59.0, 61.0] (5/5) | 26.6 / 94.8 / 130.5 | 1.9e-25 (5.4e-24) | 1.9e-25 | lr=0.05, q=0.9 | - |
| adam-vr b=(0.9,0.9) eps=1e-08 | 60.2 [58.6, 60.5] | 5/5 | 61.0 [59.0, 61.0] (5/5) | 26.6 / 94.7 / 130.8 | 9.0e-14 (1.3e-13) | 9.0e-14 | lr=0.05, q=0.9 | - |
| adam-vr b=(0.9,0.99) eps=0 | 74.2 [72.6, 75.3] | 5/5 | 75.0 [73.0, 76.0] (5/5) | 32.0 / 122.1 / 190.1 | 8.0e-13 (2.6e-12) | 8.0e-13 | lr=0.2, q=0.9 | - |
| adam-vr b=(0.9,0.99) eps=1e-08 | 74.2 [72.6, 75.3] | 5/5 | 75.0 [73.0, 76.0] (5/5) | 32.0 / 122.1 / — | 8.6e-12 (1.6e-11) | 8.6e-12 | lr=0.2, q=0.9 | - |
| SAGA | 98.8 [98.3, 99.1] | 5/5 | 99.0 [99.0, 100.0] (5/5) | 42.4 / 158.7 / 220.0 | 1.3e-16 (1.4e-16) | 1.3e-16 | gamma=2 | - |
| adam-rawv b=(0,0.9) | 127.4 [126.6, 131.3] | 5/5 | 128.0 [127.0, 132.0] (5/5) | 52.2 / 208.3 / 291.6 | 5.0e-13 (8.3e-13) | 5.0e-13 | lr=0.05, q=1 | - |
| adam-rawv b=(0.9,0.9) | 127.5 [126.1, 130.9] | 5/5 | 128.0 [127.0, 131.0] (5/5) | 51.8 / 208.2 / 291.1 | 4.8e-13 (8.0e-13) | 4.8e-13 | lr=0.05, q=1 | - |
| table-metric p=1 pass | 201.5 [200.1, 202.8] | 5/5 | 202.0 [200.0, 203.0] (5/5) | 71.7 / — / — | 9.9e-09 (1.1e-08) | 9.9e-09 | gamma=4 | - |
| table-metric p=1 inc | 201.6 [200.0, 203.5] | 5/5 | 202.0 [200.0, 204.0] (5/5) | 71.5 / — / — | 1.0e-08 (1.1e-08) | 1.0e-08 | gamma=4 | - |
| adam-rawv b=(0.9,0.999) | — [211.3, —] | 2/5 | — [272.0, —] (1/5) | 39.6 / — / — | 2.0e-06 (2.8e-05) | 1.1e-04 | lr=0.1, q=1 | - |
| adam-rawv b=(0.9,0.99) | — [296.6, —] | 1/5 | — [—, —] (0/5) | 41.6 / — / — | 1.2e-05 (4.6e-05) | 1.9e-04 | lr=0.1, q=1 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/5 | — [—, —] (0/5) | 47.4 / — / — | 3.1e-05 (4.0e-05) | 1.8e-04 | lr=0.00625, q=1 | - |
| adam-vr b=(0.9,0.999) eps=1e-08 | — [—, —] | 0/5 | — [—, —] (0/5) | 47.4 / — / — | 3.1e-05 (4.0e-05) | 1.8e-04 | lr=0.00625, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | — [—, —] | 0/5 | — [—, —] (0/5) | 47.4 / — / — | 3.2e-05 (4.0e-05) | 1.8e-04 | lr=0.00625, q=1 | - |
| table-metric p=0.5 inc | — [251.6, —] | 1/5 | — [274.0, —] (1/5) | 50.0 / — / — | 3.9e-05 (9.3e-05) | 4.5e-04 | gamma=4 | - |
| table-metric p=0.5 pass | — [252.5, —] | 1/5 | — [275.0, —] (1/5) | 49.9 / — / — | 4.2e-05 (1.0e-04) | 5.9e-04 | gamma=4 | - |
| Adam minibatch (no table) b=(0.9,0.999) | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 1.1e-02 (1.4e-02) | 1.1e-02 | lr=0.8, q=0.9 | - |
| adam-rawv b=(0,0) | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 1.0e+00 (1.0e+00) | 1.3e+02 | lr=0.0007813, q=0.9 | - |

#### soft-cond|b=16

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 17.1 [16.1, 17.4] | 5/5 | 18.0 [17.0, 18.0] (5/5) | 7.8 / 27.6 / 39.8 | 6.2e-31 (6.7e-31) | 9.7e-31 | c_metric=16, metric_floor=0.01 | - |
| SAGA-Muon recipe (polar, vr_muon) | 21.3 [21.1, 22.4] | 5/5 | 22.0 [22.0, 23.0] (5/5) | 11.5 / 31.4 / 43.6 | 5.4e-14 (6.5e-12) | 5.4e-14 | lr=8, q=0.7 | - |
| B-SAGA | 35.1 [34.7, 35.4] | 5/5 | 36.0 [35.0, 36.0] (5/5) | 17.0 / 54.0 / 73.2 | 8.7e-30 (8.9e-30) | 8.7e-30 | gamma=128, theta=0.2 | - |
| adam-vr b=(0.9,0.9) eps=0 | 44.5 [41.8, 46.4] | 5/5 | 45.0 [42.0, 47.0] (5/5) | 21.5 / 73.4 / 104.8 | 4.2e-30 (5.3e-30) | 4.4e-30 | lr=0.2, q=0.9 | - |
| adam-vr b=(0.9,0.9) eps=1e-08 | 44.5 [41.8, 46.4] | 5/5 | 45.0 [42.0, 47.0] (5/5) | 21.5 / 72.2 / 101.2 | 2.1e-15 (6.1e-15) | 2.1e-15 | lr=0.2, q=0.9 | - |
| adam-rawv b=(0.9,0.9) | 50.9 [45.9, 53.6] | 5/5 | 51.0 [46.0, 54.0] (5/5) | 24.5 / 77.2 / 106.0 | 1.3e-29 (2.0e-29) | 1.3e-29 | lr=0.8, q=1 | - |
| adam-rawv b=(0.9,0.99) | 53.5 [49.4, 57.9] | 5/5 | 54.0 [50.0, 58.0] (5/5) | 25.7 / 83.2 / 112.5 | 2.1e-29 (1.0e-28) | 2.1e-29 | lr=0.8, q=1 | - |
| adam-rawv b=(0.9,0.999) | 58.4 [51.2, 62.6] | 5/5 | 59.0 [52.0, 63.0] (5/5) | 27.4 / 90.0 / 121.3 | 2.8e-29 (7.7e-28) | 2.8e-29 | lr=0.8, q=1 | - |
| adam-vr b=(0,0) eps=0 | 63.7 [60.9, 65.0] | 5/5 | 64.0 [61.0, 65.0] (5/5) | 26.6 / 111.6 / — | 3.2e-10 (1.2e-09) | 3.2e-10 | lr=0.4, q=0.9 | - |
| adam-vr b=(0,0) eps=1e-08 | 64.0 [63.3, 68.9] | 5/5 | 64.0 [64.0, 69.0] (5/5) | 28.2 / 109.6 / — | 3.5e-10 (1.9e-08) | 3.5e-10 | lr=0.4, q=0.9 | - |
| SAGA | 70.7 [69.4, 71.6] | 5/5 | 71.0 [70.0, 73.0] (5/5) | 32.7 / 109.5 / 148.0 | 3.6e-24 (3.0e-16) | 3.6e-24 | gamma=64 | - |
| adam-vr b=(0,0.9) eps=0 | 76.4 [71.5, 77.9] | 5/5 | 77.0 [72.0, 78.0] (5/5) | 30.2 / — / — | 3.7e-08 (7.3e-08) | 3.7e-08 | lr=0.8, q=0.9 | - |
| adam-vr b=(0,0.9) eps=1e-08 | 76.4 [71.4, 77.9] | 5/5 | 77.0 [72.0, 78.0] (5/5) | 30.2 / — / — | 3.7e-08 (7.3e-08) | 3.7e-08 | lr=0.8, q=0.9 | - |
| adam-rawv b=(0,0.9) | 100.7 [99.7, 106.5] | 5/5 | 101.0 [100.0, 107.0] (5/5) | 43.9 / 162.0 / 223.9 | 2.6e-16 (6.3e-16) | 2.6e-16 | lr=0.4, q=1 | - |
| table-metric p=0.5 inc | 119.3 [119.2, 119.5] | 5/5 | 120.0 [120.0, 120.0] (5/5) | 49.9 / 193.3 / 269.2 | 6.2e-14 (6.3e-14) | 6.2e-14 | gamma=64 | - |
| table-metric p=0.5 pass | 119.4 [119.2, 119.5] | 5/5 | 120.0 [120.0, 120.0] (5/5) | 50.0 / 193.3 / 269.2 | 6.2e-14 (6.2e-14) | 6.2e-14 | gamma=64 | - |
| table-metric p=1 pass | 168.0 [167.8, 168.2] | 5/5 | 168.0 [168.0, 169.0] (5/5) | 61.6 / 279.7 / — | 2.9e-10 (3.0e-10) | 2.9e-10 | gamma=128 | - |
| table-metric p=1 inc | 168.1 [167.7, 168.2] | 5/5 | 169.0 [168.0, 169.0] (5/5) | 61.6 / 279.9 / — | 2.9e-10 (3.1e-10) | 2.9e-10 | gamma=128 | - |
| adam-vr b=(0.9,0.99) eps=0 | — [—, —] | 0/5 | — [—, —] (0/5) | 28.4 / — / — | 2.0e-06 (2.4e-05) | 2.0e-06 | lr=6.4, q=0.9 | - |
| adam-vr b=(0.9,0.99) eps=1e-08 | — [—, —] | 0/5 | — [—, —] (0/5) | 35.4 / — / — | 7.1e-06 (1.5e-05) | 7.1e-06 | lr=12.8, q=0.9 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/5 | — [—, —] (0/5) | 32.4 / — / — | 5.2e-05 (7.9e-05) | 8.4e-04 | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | — [—, —] | 0/5 | — [—, —] (0/5) | 32.4 / — / — | 5.2e-05 (7.6e-05) | 1.1e-03 | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.999) eps=1e-08 | — [—, —] | 0/5 | — [—, —] (0/5) | 32.4 / — / — | 5.2e-05 (7.9e-05) | 8.4e-04 | lr=0.2, q=1 | - |
| Adam minibatch (no table) b=(0.9,0.999) | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 1.8e-02 (2.0e-02) | 1.8e-02 | lr=3.2, q=0.9 | - |
| adam-rawv b=(0,0) | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 9.5e-01 (9.9e-01) | 1.1e+00 | lr=0.00625, q=0.9 | - |

#### ls-cond|b=16

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 15.0 [14.0, 16.1] | 5/5 | 15.0 [14.0, 17.0] (5/5) | 8.7 / 21.8 / 27.8 | 1.6e-30 (1.6e-30) | 2.2e-30 | c_metric=4, metric_floor=0 | - |
| SAGA-Muon recipe (polar, vr_muon) | 30.0 [26.4, 34.2] | 5/5 | 30.0 [27.0, 35.0] (5/5) | 16.0 / 41.4 / 56.0 | 3.4e-30 (5.9e-08) | 3.4e-30 | lr=1, q=0.8 | - |
| B-SAGA | 50.8 [50.1, 51.6] | 5/5 | 51.0 [51.0, 52.0] (5/5) | 25.1 / 79.2 / 108.8 | 6.7e-30 (7.2e-30) | 6.7e-30 | gamma=64, theta=0.2 | - |
| adam-vr b=(0.9,0.9) eps=0 | 78.1 [74.8, 82.8] | 5/5 | 79.0 [75.0, 83.0] (5/5) | 36.2 / 142.6 / — | 7.3e-10 (7.5e-09) | 7.3e-10 | lr=0.8, q=0.9 | - |
| adam-rawv b=(0.9,0.9) | 80.6 [70.2, 253.9] | 5/5 | 163.0 [81.0, —] (4/5) | 42.2 / 205.0 / — | 1.9e-10 (4.1e-07) | 2.8e-10 | lr=0.4, q=1 | - |
| adam-vr b=(0.9,0.9) eps=1e-08 | 81.9 [74.9, 84.2] | 5/5 | 82.0 [75.0, 85.0] (5/5) | 36.2 / — / — | 5.8e-09 (2.0e-08) | 5.8e-09 | lr=0.8, q=0.9 | - |
| adam-rawv b=(0.9,0.99) | 104.0 [74.6, 118.6] | 5/5 | 104.0 [75.0, 120.0] (5/5) | 42.6 / 159.0 / 201.2 | 6.2e-17 (1.3e-12) | 1.4e-15 | lr=0.4, q=1 | - |
| adam-rawv b=(0.9,0.999) | 165.6 [158.9, 212.5] | 5/5 | 166.0 [159.0, 213.0] (5/5) | 72.6 / 254.6 / — | 2.8e-11 (1.0e-09) | 2.8e-11 | lr=0.2, q=1 | - |
| adam-rawv b=(0,0.9) | 262.6 [258.3, 265.7] | 5/5 | 263.0 [259.0, 266.0] (5/5) | 106.3 / — / — | 2.1e-07 (2.4e-07) | 2.1e-07 | lr=0.1, q=1 | - |
| table-metric p=0.5 inc | — [—, —] | 0/5 | — [—, —] (0/5) | 121.5 / — / — | 1.4e-06 (1.5e-06) | 1.4e-06 | gamma=16 | - |
| table-metric p=0.5 pass | — [—, —] | 0/5 | — [—, —] (0/5) | 121.6 / — / — | 1.4e-06 (1.5e-06) | 1.4e-06 | gamma=16 | - |
| table-metric p=1 inc | — [—, —] | 0/5 | — [—, —] (0/5) | 142.4 / — / — | 1.3e-05 (1.8e-05) | 1.3e-05 | gamma=32 | - |
| SAGA | — [—, —] | 0/5 | — [—, —] (0/5) | 164.8 / — / — | 1.5e-05 (1.5e-05) | 1.5e-05 | gamma=8 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/5 | — [—, —] (0/5) | 50.4 / — / — | 4.6e-05 (5.9e-05) | 1.3e-02 | lr=0.4, q=1 | - |
| adam-vr b=(0.9,0.999) eps=1e-08 | — [—, —] | 0/5 | — [—, —] (0/5) | 50.4 / — / — | 4.6e-05 (5.9e-05) | 1.3e-02 | lr=0.4, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | — [—, —] | 0/5 | — [—, —] (0/5) | 50.4 / — / — | 4.6e-05 (5.8e-05) | 1.3e-02 | lr=0.4, q=1 | - |
| adam-vr b=(0.9,0.99) eps=0 | — [—, —] | 0/5 | — [—, —] (0/5) | 53.6 / — / — | 1.8e-04 (3.2e-04) | 6.4e-04 | lr=0.1, q=1 | - |
| adam-vr b=(0.9,0.99) eps=1e-08 | — [—, —] | 0/5 | — [—, —] (0/5) | 53.6 / — / — | 2.7e-04 (3.1e-04) | 1.0e-03 | lr=0.1, q=1 | - |
| table-metric p=1 pass | — [—, —] | 0/5 | — [—, —] (0/5) | 280.6 / — / — | 7.4e-04 (7.5e-04) | 7.4e-04 | gamma=16 | - |
| adam-vr b=(0,0.9) eps=0 | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 1.6e-03 (1.8e-03) | 1.6e-03 | lr=0.8, q=0.9 | - |
| adam-vr b=(0,0.9) eps=1e-08 | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 1.6e-03 (1.8e-03) | 1.6e-03 | lr=0.8, q=0.9 | - |
| adam-vr b=(0,0) eps=1e-08 | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 5.2e-03 (5.4e-03) | 5.2e-03 | lr=0.4, q=0.9 | - |
| adam-vr b=(0,0) eps=0 | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 6.1e-03 (7.4e-03) | 6.1e-03 | lr=0.4, q=0.9 | - |
| Adam minibatch (no table) b=(0.9,0.999) | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 2.1e-02 (2.4e-02) | 2.8e-02 | lr=0.2, q=1 | - |
| adam-rawv b=(0,0) | — [—, —] | 0/5 | — [—, —] (0/5) | — / — / — | 9.9e-01 (1.0e+00) | 2.0e+01 | lr=0.025, q=0.7 | - |


## 4. Refined results on the paper's instances (10 confirmation seeds, 300 passes; key `fine`)

Columns as in Section 3, plus "stays below 1e-6 from pass" (the last-passage companion of the first-passage metric:
the first whole pass after which rel never exceeds 1e-6 again within 300 passes; it differs from the first passage
when a run dips below 1e-6 and comes back, as AdamSAGA does) and the final rel at 300 passes. "—" = not reached by
the median seed (or by any seed, in brackets). Command: `python3 adam/experiments/n2_screen.py table --md --section
fine`.

#### soft-cond|b=1

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 18.1 [16.6, 21.2] | 10/10 | 19.0 [17.0, 22.0] (10/10) | 8.1 / 29.7 / 42.1 | 9.8e-31 (1.7e-30) | 1.1e-30 | c_metric=1, metric_floor=0.01 | - |
| adam-vr b=(0,0) eps=0 | 26.2 [24.1, —] | 8/10 | 27.0 [25.0, —] (8/10) | 13.7 / — / — | 6.5e-09 (1.5e-05) | 6.5e-09 | lr=0.07071, q=0.75 | - |
| B-SAGA | 27.5 [26.5, 29.1] | 10/10 | 28.0 [27.0, 30.0] (10/10) | 14.2 / 41.8 / 54.8 | 4.5e-28 (9.8e-28) | 4.5e-28 | gamma=11.31, theta=0.2 | - |
| SAGA-Muon recipe (polar, vr_muon) | 27.8 [26.9, 30.3] | 10/10 | 28.0 [27.0, 31.0] (10/10) | 12.8 / 43.0 / 58.0 | 2.3e-29 (4.1e-29) | 2.3e-29 | lr=0.1, q=0.8 | - |
| adam-vr b=(0,0.9) eps=0 | 29.9 [28.8, 31.8] | 10/10 | 30.0 [29.0, 32.0] (10/10) | 14.2 / 47.9 / 67.8 | 5.8e-15 (3.3e-13) | 5.8e-15 | lr=0.2, q=0.8 | - |
| adam-vr b=(0.9,0.9) eps=0 | 33.7 [31.3, 34.7] | 10/10 | 34.0 [32.0, 35.0] (10/10) | 15.2 / 56.7 / — | 7.2e-11 (7.1e-10) | 7.2e-11 | lr=0.2828, q=0.8 | - |
| adam-rawv b=(0,0.9) | 44.7 [43.3, 47.8] | 10/10 | 45.0 [44.0, 48.0] (10/10) | 20.4 / 72.0 / 100.8 | 4.2e-28 (6.5e-28) | 4.2e-28 | lr=0.2, q=1 | - |
| adam-rawv b=(0.9,0.9) | 45.8 [43.6, 47.4] | 10/10 | 46.0 [44.0, 48.0] (10/10) | 20.0 / 72.1 / 101.2 | 4.4e-28 (6.0e-28) | 4.4e-28 | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.99) eps=0 | 46.2 [42.9, 52.0] | 10/10 | 47.0 [43.0, 52.0] (10/10) | 20.9 / — / — | 6.0e-08 (3.7e-07) | 6.0e-08 | lr=1.131, q=0.8 | - |
| SAGA | 50.2 [49.3, 62.8] | 10/10 | 51.0 [50.0, 63.0] (10/10) | 23.6 / 77.7 / 106.4 | 1.2e-27 (2.6e-27) | 1.2e-27 | gamma=5.657 | - |
| adam-rawv b=(0.9,0.99) | 54.2 [52.4, 57.9] | 10/10 | 55.0 [53.0, 58.0] (10/10) | 23.8 / 87.0 / 120.7 | 2.7e-27 (5.5e-26) | 2.7e-27 | lr=0.2, q=1 | - |
| adam-rawv b=(0.9,0.999) | 56.2 [54.2, 61.5] | 10/10 | 56.5 [55.0, 109.0] (10/10) | 24.6 / 89.8 / 124.8 | 7.2e-27 (2.4e-23) | 7.2e-27 | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | 57.0 [48.3, 62.4] | 10/10 | 57.5 [49.0, 63.0] (10/10) | 26.0 / 115.5 / — | 9.2e-12 (7.0e-11) | 9.2e-12 | lr=0.8, q=0.9 | - |
| table-metric p=0.5 pass | 60.5 [60.0, 61.1] | 10/10 | 61.0 [60.0, 62.0] (10/10) | 25.9 / 97.4 / 135.2 | 2.2e-25 (1.0e-24) | 2.2e-25 | gamma=8 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/10 | — [—, —] (0/10) | 44.3 / — / — | 4.7e-06 (6.5e-06) | 1.8e-05 | lr=0.003716, q=1 | - |
| AdamSAGA as written (no bias corr., eps=0) q=1 | — [—, —] | 0/10 | — [—, —] (0/10) | 45.0 / — / — | 5.0e-06 (7.0e-06) | 2.1e-05 | lr=0.003716, q=1 | - |

#### ls-cond|b=1

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 16.4 [13.9, 21.2] | 10/10 | 17.0 [14.0, 22.0] (10/10) | 9.2 / 22.6 / 29.4 | 1.9e-30 (2.5e-30) | 2.3e-30 | c_metric=0.2102, metric_floor=0 | - |
| adam-vr b=(0,0) eps=0 | 30.5 [29.6, —] | 9/10 | 31.0 [30.0, —] (9/10) | 16.1 / 45.8 / 61.0 | 7.3e-30 (2.1e-06) | 7.7e-30 | lr=0.07071, q=0.8 | - |
| B-SAGA | 32.1 [30.8, 33.9] | 10/10 | 32.5 [31.0, 34.0] (10/10) | 18.6 / 45.8 / 59.7 | 4.6e-28 (6.0e-28) | 4.6e-28 | gamma=8, theta=0.1 | - |
| SAGA-Muon recipe (polar, vr_muon) | 32.8 [31.9, —] | 9/10 | 33.0 [32.0, —] (9/10) | 17.6 / 48.2 / 63.8 | 2.3e-29 (2.7e-03) | 2.3e-29 | lr=0.1414, q=0.8 | - |
| adam-vr b=(0,0.9) eps=0 | 58.8 [57.8, 59.7] | 10/10 | 59.0 [58.0, 60.0] (10/10) | 25.9 / 92.3 / 125.8 | 5.6e-28 (1.2e-27) | 5.6e-28 | lr=0.07071, q=0.9 | - |
| adam-vr b=(0.9,0.9) eps=0 | 61.0 [59.0, 62.3] | 10/10 | 61.5 [59.0, 63.0] (10/10) | 26.9 / 95.5 / 130.6 | 9.9e-27 (3.4e-26) | 9.9e-27 | lr=0.1, q=0.9 | - |
| adam-vr b=(0.9,0.99) eps=0 | 74.5 [72.0, 77.7] | 10/10 | 75.0 [72.0, 78.0] (10/10) | 31.4 / 120.9 / — | 2.4e-12 (1.1e-11) | 2.4e-12 | lr=0.1414, q=0.9 | - |
| SAGA | 84.0 [83.2, 84.9] | 10/10 | 84.0 [84.0, 85.0] (10/10) | 37.3 / 133.8 / 185.1 | 2.4e-19 (3.1e-19) | 2.4e-19 | gamma=2.378 | - |
| adam-rawv b=(0.9,0.9) | 91.1 [89.5, 105.6] | 10/10 | 91.5 [90.0, 106.0] (10/10) | 38.4 / 148.6 / 206.9 | 1.9e-17 (1.6e-16) | 1.9e-17 | lr=0.07071, q=1 | - |
| adam-rawv b=(0,0.9) | 91.7 [89.9, 106.0] | 10/10 | 92.0 [90.0, 106.0] (10/10) | 38.6 / 148.8 / 207.6 | 2.2e-17 (1.5e-16) | 2.2e-17 | lr=0.07071, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | 92.0 [87.5, 95.3] | 10/10 | 95.5 [93.0, 101.0] (10/10) | 37.6 / 156.6 / 224.1 | 4.3e-16 (6.9e-16) | 4.4e-16 | lr=0.07071, q=0.95 | - |
| table-metric p=0.5 pass | 93.5 [93.0, 94.7] | 10/10 | 94.0 [93.0, 95.0] (10/10) | 37.7 / 154.1 / 216.3 | 1.1e-16 (1.4e-16) | 1.1e-16 | gamma=3.364 | - |
| adam-rawv b=(0.9,0.99) | 100.7 [98.9, 118.8] | 10/10 | 101.0 [99.0, 119.0] (10/10) | 42.4 / 164.1 / 229.9 | 6.7e-16 (6.8e-15) | 6.7e-16 | lr=0.07071, q=1 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/10 | — [—, —] (0/10) | 46.5 / — / — | 4.4e-05 (6.6e-05) | 2.0e-04 | lr=0.007433, q=1 | - |
| AdamSAGA as written (no bias corr., eps=0) q=1 | — [—, —] | 0/10 | — [—, —] (0/10) | 47.1 / — / — | 4.5e-05 (5.7e-05) | 2.0e-04 | lr=0.007433, q=1 | - |
| adam-rawv b=(0.9,0.999) | — [—, —] | 0/10 | — [—, —] (0/10) | 54.7 / — / — | 2.7e-04 (1.0e+00) | 2.7e-04 | lr=0.5657, q=0.95 | - |

#### soft-cond|b=16

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 18.1 [16.0, 19.9] | 10/10 | 18.5 [16.0, 20.0] (10/10) | 8.0 / 28.8 / 40.5 | 6.6e-31 (7.7e-31) | 1.0e-30 | c_metric=16, metric_floor=0.01 | - |
| SAGA-Muon recipe (polar, vr_muon) | 21.3 [20.6, 22.6] | 10/10 | 22.0 [21.0, 23.0] (10/10) | 10.7 / 33.4 / — | 1.4e-10 (1.3e-07) | 1.4e-10 | lr=5.657, q=0.7 | - |
| B-SAGA | 32.2 [28.2, 39.7] | 10/10 | 32.5 [29.0, 40.0] (10/10) | 15.2 / 48.1 / 65.5 | 7.8e-31 (9.1e-31) | 8.7e-31 | gamma=181, theta=0.2 | - |
| adam-vr b=(0.9,0.9) eps=0 | 45.2 [42.4, 49.8] | 10/10 | 46.0 [43.0, 50.0] (10/10) | 22.8 / 73.8 / 105.9 | 3.7e-30 (4.6e-30) | 3.7e-30 | lr=0.2, q=0.9 | - |
| adam-rawv b=(0.9,0.9) | 57.6 [47.2, —] | 9/10 | 58.5 [48.0, —] (9/10) | 25.4 / 85.4 / 113.0 | 9.6e-30 (1.0e+00) | 9.6e-30 | lr=0.8, q=1 | - |
| adam-rawv b=(0.9,0.99) | 58.5 [50.9, —] | 9/10 | 59.0 [51.0, —] (9/10) | 31.4 / 86.0 / 115.6 | 3.9e-29 (1.0e+00) | 3.9e-29 | lr=0.8, q=1 | - |
| AdamSAGA as written (no bias corr., eps=0) q=1 | 60.0 [51.1, 66.4] | 10/10 | — [—, —] (0/10) | 24.8 / — / — | 1.6e-09 (6.2e-08) | 1.9e-04 | lr=0.1414, q=1 | - |
| adam-vr b=(0,0) eps=0 | 62.2 [59.9, 65.7] | 10/10 | 62.5 [60.0, 66.0] (10/10) | 26.6 / 114.2 / — | 5.3e-10 (5.4e-09) | 5.3e-10 | lr=0.2828, q=0.9 | - |
| adam-rawv b=(0.9,0.999) | 66.2 [53.2, —] | 8/10 | 66.5 [54.0, —] (8/10) | 35.4 / 90.2 / 120.2 | 1.2e-28 (1.0e+00) | 1.2e-28 | lr=0.8, q=1 | - |
| SAGA | 69.8 [69.2, 73.6] | 10/10 | 70.0 [70.0, 145.0] (10/10) | 32.8 / 108.0 / 150.2 | 1.0e-20 (5.9e-17) | 1.0e-20 | gamma=64 | - |
| adam-vr b=(0.9,0.99) eps=0 | 69.9 [62.8, 76.6] | 10/10 | 70.5 [63.0, 77.0] (10/10) | 33.8 / 125.5 / 194.0 | 8.1e-18 (4.1e-17) | 1.5e-17 | lr=0.2828, q=0.95 | - |
| table-metric p=0.5 pass | 82.4 [72.2, 264.9] | 10/10 | 295.5 [73.0, —] (6/10) | 31.6 / — / — | 1.1e-09 (2.7e-07) | 4.9e-07 | gamma=107.6 | - |
| adam-vr b=(0.9,0.999) eps=0 | 87.7 [48.9, —] | 8/10 | 88.0 [49.0, —] (8/10) | 24.3 / — / — | 6.2e-07 (1.9e-06) | 6.2e-07 | lr=1.6, q=0.95 | - |
| adam-rawv b=(0,0.9) | 134.0 [74.8, —] | 9/10 | 255.5 [75.0, —] (7/10) | 37.3 / — / — | 1.1e-08 (1.0e+00) | 3.8e-08 | lr=0.5657, q=1 | - |
| adam-vr b=(0,0.9) eps=0 | — [69.5, —] | 3/10 | — [70.0, —] (3/10) | 26.9 / — / — | 1.5e-06 (3.0e-06) | 1.5e-06 | lr=3.2, q=0.85 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [64.8, —] | 3/10 | — [—, —] (0/10) | 35.0 / — / — | 5.0e-06 (2.4e-05) | 7.2e-04 | lr=0.1682, q=1 | - |

#### ls-cond|b=16

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 15.1 [14.4, 21.2] | 10/10 | 16.0 [15.0, 22.0] (10/10) | 8.6 / 22.2 / 28.4 | 1.6e-30 (1.8e-30) | 2.4e-30 | c_metric=3.364, metric_floor=0 | - |
| SAGA-Muon recipe (polar, vr_muon) | 25.3 [24.6, 28.4] | 10/10 | 26.0 [25.0, 29.0] (10/10) | 13.3 / 37.6 / 49.6 | 9.8e-28 (2.1e-08) | 9.8e-28 | lr=2.828, q=0.75 | - |
| B-SAGA | 52.0 [49.7, 59.4] | 10/10 | 52.5 [50.0, 60.0] (10/10) | 25.5 / 80.5 / 110.0 | 7.2e-30 (8.6e-30) | 7.2e-30 | gamma=64, theta=0.2 | - |
| adam-vr b=(0.9,0.9) eps=0 | 75.7 [73.8, 81.1] | 10/10 | 76.0 [74.0, 82.0] (10/10) | 33.3 / — / — | 1.4e-09 (6.9e-09) | 1.4e-09 | lr=0.8, q=0.9 | - |
| adam-rawv b=(0.9,0.9) | 84.9 [68.3, 297.9] | 10/10 | 156.0 [69.0, 298.0] (10/10) | 36.7 / 202.5 / — | 2.1e-12 (3.7e-07) | 2.1e-12 | lr=0.4, q=1 | - |
| adam-rawv b=(0.9,0.99) | 92.7 [75.6, 131.2] | 10/10 | 105.0 [76.0, 286.0] (10/10) | 40.3 / 144.8 / 195.3 | 1.1e-17 (1.6e-10) | 2.9e-17 | lr=0.4, q=1 | - |
| adam-vr b=(0.9,0.99) eps=0 | 96.5 [87.4, 109.6] | 10/10 | 100.0 [88.0, 116.0] (10/10) | 43.3 / 157.7 / 220.0 | 2.8e-16 (1.9e-15) | 2.9e-16 | lr=0.8, q=0.95 | - |
| AdamSAGA as written (no bias corr., eps=0) q=1 | 103.3 [88.0, —] | 7/10 | — [—, —] (0/10) | 44.8 / — / — | 2.1e-07 (1.4e-04) | 2.7e-03 | lr=0.4757, q=1 | - |
| adam-rawv b=(0.9,0.999) | 213.4 [208.0, —] | 9/10 | 213.5 [208.0, —] (9/10) | 93.6 / — / — | 8.0e-09 (3.7e-05) | 8.0e-09 | lr=0.1414, q=1 | - |
| SAGA | 232.5 [232.2, 233.5] | 10/10 | 233.0 [233.0, 234.0] (10/10) | 98.4 / — / — | 3.7e-08 (3.8e-08) | 3.7e-08 | gamma=13.45 | - |
| table-metric p=0.5 pass | 261.0 [260.4, 261.4] | 10/10 | 261.5 [261.0, 262.0] (10/10) | 102.2 / — / — | 2.0e-07 (2.0e-07) | 2.0e-07 | gamma=19.03 | - |
| adam-vr b=(0,0.9) eps=0 | — [—, —] | 0/10 | — [—, —] (0/10) | 81.9 / — / — | 2.4e-06 (3.7e-06) | 2.4e-06 | lr=0.2828, q=0.95 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | — [—, —] | 0/10 | — [—, —] (0/10) | 58.5 / — / — | 1.4e-04 (3.1e-04) | 1.0e-02 | lr=0.3364, q=1 | - |
| adam-rawv b=(0,0.9) | — [—, —] | 0/10 | — [—, —] (0/10) | 102.0 / — / — | 3.0e-04 (4.3e-04) | 1.1e-03 | lr=0.1414, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | — [—, —] | 0/10 | — [—, —] (0/10) | 91.4 / — / — | 3.3e-04 (9.2e-04) | 6.7e-03 | lr=0.4, q=1 | - |
| adam-vr b=(0,0) eps=0 | — [—, —] | 0/10 | — [—, —] (0/10) | 96.4 / — / — | 4.2e-04 (6.0e-04) | 4.2e-04 | lr=0.03536, q=0.95 | - |


Reading of the refined pass.

- Ranking, robust over the four cells: covariance-metric SAGA (15.1-18.1 passes) < SAGA-Muon recipe (21.3-32.8) and
  B-SAGA (27.5-52.0; tied with the recipe on soft b = 1) < every table-fed Adam-type step except the sign control at
  b = 1. The best Adam-type step that is not the paper's sign control is
  1.08x (soft b = 1: adam-vr (0,0.9), 29.9 vs 27.8), 1.79x (ls b = 1: 58.8 vs 32.8), 2.12x (soft b = 16: adam-vr
  (0.9,0.9), 45.2 vs 21.3) and 2.99x (ls b = 16: 75.7 vs 25.3) slower than the recipe, and 1.65x to 5.0x slower than
  the covariance-metric SAGA. The sign control (adam-vr (0,0), eps = 0) is level with the recipe at b = 1 (26.2 vs 27.8
  and 30.5 vs 32.8, but 8/10 and 9/10 seeds) and far behind at b = 16 (62.2; no seed reaches 1e-6 on ls b = 16).
  The order recipe vs B-SAGA on ls b = 1 (32.8 with 9/10 vs 32.1) is not settled: B-SAGA's theta is at the edge of
  its grid there (Section 2).
- Tuning horizon (contradiction phase; `python3 adam/checks/n2_review.py horizon`, same grids, same tuning seeds 0-4,
  same score rule, 300-pass instead of 60-pass tuning runs, confirmation on seeds 20-29). ls b = 16, all 16 families:
  cov-metric 15.1, recipe 25.3, B-SAGA 52.0, SAGA 232.5 and the table metric 261.0 keep their selections; the best
  Adam-type step becomes adam-vr (0.9,0.9) at lr = 1.13, q = 0.9 with 79.3 passes (75.7 before), ratio to the recipe
  3.13 (2.99 before). Per-family entries change: adam-vr (0,0.9) 0/10 -> 212.6 (10/10), raw-v (0,0.9) 0/10 -> 262.2
  (10/10), raw-v (0.9,0.999) 213.4 -> 105.9 (9/10), raw-v (0.9,0.9) 84.9 -> 94.3. ls b = 1: adam-vr (0,0.9) and
  (0.9,0.9) keep their selections (58.8, 61.0). The two softmax rotated cells were not retuned (their best Adam-type
  step had 5/5 tuning seeds at target). So the ranking is robust to the horizon; the per-family 0/10 entries of
  adam-vr (0,0.9) and raw-v (0,0.9) on ls b = 16 in the table above are horizon artifacts, not failures.
- AdamSAGA at a constant learning rate (eps = 1e-8, bias corrections) reaches 1e-6 on 0/10 seeds in three cells (lowest
  rel, median: 4.7e-6 soft b = 1, 4.4e-5 ls b = 1, 1.4e-4 ls b = 16) and dips below it on 3/10 seeds on soft b = 16
  without staying there (final rel 7.2e-4). "As written" (no eps, no bias correction) it dips below 1e-6 on soft b = 16
  (60.0 passes, 10/10) and ls b = 16 (103.3, 7/10) but stays below on 0/10 seeds (final rel 1.9e-4 and 2.7e-3): a
  transient of the stale second moment (Section 5.1), followed by the climb back to the lr^2 level. With the
  geometric cooldown, the same (0.9, 0.999) step (adam-vr (0.9,0.999)) reaches 1e-6 on 10/10 seeds at b = 1 (57.0
  and 92.0 passes), 8/10 on soft b = 16 and 0/10 on ls b = 16.
- Plain minibatch Adam (coarse pass only): lowest rel 1e-2 in all cells (no table, no convergence), as expected.
- Grid resolution matters at the 30 % level announced in the caveats: from the coarse to the refined pass (other
  confirmation seeds, so seed noise is included) SAGA moved from 69.6 to 50.2 passes on soft b = 1 (gamma R^2 = 5.66,
  between the coarse values 4 and 8) and from "not reached" to 232.5 on ls b = 16, B-SAGA from 38.3 to 27.5 on soft
  b = 1; the other baselines moved by at most 16 % (covariance metric <= 6 %, recipe <= 16 %: 30.0 to 25.3 on
  ls b = 16). Adam-type selections moved by up to 33 % (raw-v and the table metric), and several changed between
  "reached" and "not reached" (e.g. soft b = 16: adam-vr (0.9,0.99) from 0/5 to 10/10 seeds, adam-vr (0,0.9) from 5/5
  to 3/10): differences of that size between Adam-type variants are not resolved by this screening.
- Selections that fail on fresh seeds (the rule optimizes a geometric mean over 5 tuning seeds and accepts aggressive
  points): sign control soft b = 1 (8/10; q = 0.75), ls b = 1 (9/10); recipe ls b = 1 (9/10, one seed frozen at
  2.7e-3); raw-v at lr = 0.8 on soft b = 16 (8-9/10: the failing seeds diverge); AdamSAGA as written ls b = 16 (7/10);
  adam-vr (0.9,0.999) soft b = 16 (8/10). Constant-step selections close to their stability limit also make late
  excursions above 1e-6: raw-v (0.9,0.9) on ls b = 16 (stays below from pass 156 in the median, against a first
  passage at 84.9), table-metric on soft b = 16 (stays below on 6/10 seeds only), raw-v (0,0.9) on soft b = 16 (7/10).
  These failures are part of the comparison: they are what the tuned configuration does on new seeds.

## 5. Hypothesis H7

### 5.1 H7 (i), table estimator in both moments, eps = 0: the constant-lr level scales as lr^2

Protocol: `h7` in the docstring of the script; lr1 = best constant learning rate of the tuning, then lr1/2, lr1/4;
seeds 10-12; level = median over seeds of the median rel over the last 100 of 300 passes from W_0 = 0, and over the last
50 of 100 passes from W_* + 0.1 lr G/||G||_F (same normalization ||W_*||_F^2). C = level / lr^2 (lr in the units of
the code; the scale factor max(1, K/d)^(1/2) of vrmuon is 1 here). Refined pass, paper's instances (command
`python3 adam/experiments/n2_screen.py table --md --section fine` prints the full H7 table; this is a selection):

| cell | (beta1, beta2) | lr1 | C = tail/lr^2 from W_0 = 0 at lr1, lr1/2, lr1/4 | max/min | C from W_* + 0.1 lr G | max/min |
|---|---|---|---|---|---|---|
| soft-cond|b=1 | (0,0) | 0.00884 | 8.7, 9.68, 9.39 | 1.11 | 8.58, 8.14, 10.2 | 1.25 |
| soft-cond|b=1 | (0,0.9) | 0.0354 | 1.05, 1.04, 1.04 | 1.01 | 1.06, 1.02, 1.03 | 1.04 |
| soft-cond|b=1 | (0.9,0.9) | 0.0354 | 1.34, 1.35, 1.36 | 1.02 | 1.3, 1.38, 1.36 | 1.06 |
| soft-cond|b=1 | (0.9,0.99) | 0.00884 | 1.22, 1.22, 1.23 | 1.01 | 1.22, 1.22, 1.22 | 1.00 |
| soft-cond|b=1 | (0.9,0.999) | 0.141 | 1.25, 1.23, 1.24 | 1.01 | 1.32, 1.24, 1.27 | 1.06 |
| soft-cond|b=1 | AdamSAGA as written (0.9,0.999) | 0.00372 | 1.26, 1.23, 1.24 | 1.02 | 1.28, 1.32, 1.33 | 1.04 |
| ls-cond|b=1 | (0,0) | 0.0177 | 17.2, 16.9, 17.2 | 1.02 | 16.9, 16.9, 16.9 | 1.00 |
| ls-cond|b=1 | (0,0.9) | 0.00884 | 4.12, 4.14, 4.15 | 1.01 | 4.11, 4.11, 4.11 | 1.00 |
| ls-cond|b=1 | (0.9,0.9) | 0.00884 | 4.35, 4.39, 4.43 | 1.02 | 4.46, 4.45, 4.45 | 1.00 |
| ls-cond|b=1 | (0.9,0.99) | 0.0354 | 3.73, 3.79, 3.79 | 1.02 | 4.08, 4.08, 4.08 | 1.00 |
| ls-cond|b=1 | (0.9,0.999) | 0.0177 | 3.61, 3.61, 3.69 | 1.02 | 3.86, 3.86, 3.86 | 1.00 |
| ls-cond|b=1 | AdamSAGA as written (0.9,0.999) | 0.00743 | 3.61, 3.56, 3.63 | 1.02 | 3.87, 3.87, 3.87 | 1.00 |
| soft-cond|b=16 | (0,0) | 0.0707 | 0.32, 0.314, 0.324 | 1.03 | 0.318, 0.314, 0.319 | 1.01 |
| soft-cond|b=16 | (0,0.9) | 0.141 | 0.0915, 0.0928, 0.092 | 1.01 | 0.0924, 0.0895, 0.0927 | 1.04 |
| soft-cond|b=16 | (0.9,0.9) | 0.0354 | 0.0498, 0.0487, 0.0488 | 1.02 | 0.0484, 0.05, 0.0496 | 1.03 |
| soft-cond|b=16 | (0.9,0.99) | 0.0707 | 0.0408, 0.0404, 0.0373 | 1.09 | 0.0404, 0.0415, 0.0418 | 1.03 |
| soft-cond|b=16 | (0.9,0.999) | 0.566 | 0.0262, 0.0347, 0.0116 | 2.98 | 0.0165, 0.0402, 0.0151 | 2.66 |
| soft-cond|b=16 | AdamSAGA as written (0.9,0.999) | 0.141 | 0.0222, 0.00592, 8.39e-08 | 264867.58 | 0.000372, 1.01e-07, 1.35e-06 | 3660.49 |
| ls-cond|b=16 | (0,0) | 0.0177 | 2.95, 3.16, 3.86 | 1.31 | 2.77, 2.77, 2.77 | 1.00 |
| ls-cond|b=16 | (0,0.9) | 0.141 | 0.32, 0.313, 0.318 | 1.02 | 0.314, 0.314, 0.314 | 1.00 |
| ls-cond|b=16 | (0.9,0.9) | 0.141 | 0.106, 0.112, 0.108 | 1.06 | 0.106, 0.107, 0.109 | 1.03 |
| ls-cond|b=16 | (0.9,0.99) | 0.283 | 0.0905, 0.0877, 0.0849 | 1.07 | 0.0784, 0.0784, 0.0784 | 1.00 |
| ls-cond|b=16 | (0.9,0.999) | 0.4 | 0.022, 0.0698, 0.0745 | 3.39 | 0.0435, 0.0435, 0.0435 | 1.00 |
| ls-cond|b=16 | AdamSAGA as written (0.9,0.999) | 0.476 | 0.0721, 0.0973, 0.0191 | 5.11 | 1.07e-05, 1.07e-05, 1.07e-05 | 1.00 |

Verdict on H7 (i), floor part: **numerical, confirmed where the runs are stationary.** Least-squares slope of
log(level) against log(lr) over the three lr (`python3 adam/checks/n2_review.py exponent`, refined passes `fine` and
`axisfine`, 2 = the lr^2 law): at b = 1, 1.945-2.014 from W_0 = 0 and 1.874-2.030 from W_* (24 rows each); at b = 16
with beta2 <= 0.99, 1.978-2.064 from W_0 = 0 (15 rows; the sign step on ls-cond b = 16 gives 1.81) and 1.976-2.057 from
W_* (16 rows); at b = 16 with beta2 = 0.999 no power law (slopes -12.6 to 44). In terms of C = level / lr^2, over all
four passes: at b = 1 (both instances, every (beta1, beta2), both starts, and the axis-aligned control of Section 6)
C varies by at most 13 % over a factor 4 in lr from W_0 = 0 (max/min 1.125, the sign step; at most 6 % for beta2 >=
0.9) and by 25 % for the sign step from W_*, softmax; the two starts agree within 11 % for beta2 >= 0.9 (worst 1.104)
and within 23 % for the sign step (soft-axis 1.23, soft-cond 1.19). At b = 16 the same holds for beta2 <= 0.99
(max/min from W_0 = 0 at most 1.13 over all passes; starts within 20 %: ls-cond (0.9,0.99) 1.155 refined, 1.196
coarse), except the sign step on ls b = 16 from W_0 = 0 (max/min 1.31 refined, 1.96 coarse; starts 1.40 refined, 2.1
coarse: the smallest lr has not equilibrated in 300 passes; from W_* the ratio is constant). (An earlier version gave
"at most 12 %" and "starts within 8 %" at b = 1 and "starts within 12 %" at b = 16; the stored data contradict these
bounds, recomputed in this phase from the key `h7` of every pass.) For
beta2 = 0.999 at b = 16 (memory 1/(1-beta2) = 1000 iterations = 80 passes) there is no lr^2 law within 300 passes
(max/min about 3; for AdamSAGA as written, levels far BELOW C lr^2 at small lr): the second moment still remembers the
large early estimates and the step behaves like SAGA in a stale diagonal metric, which keeps contracting. This
transient is what lets AdamSAGA as written reach 1e-6 on soft b = 16; it is not a stationary property. On least squares
the star runs at the three learning rates give the same C to three digits in every cell: the exact scale invariance
of H7 (i) (eps = 0, same seeds, same rescaled initial state: (W_t - W_*)/lr has the same law for every lr), checked to
rounding; it says nothing about stationarity. The constant depends strongly on the step: at b = 1, C = 17 (ls) and 9
(soft) for the sign step against 3.6-4.5 (ls) and 1.0-1.4 (soft) for beta2 >= 0.9; at b = 16, 2.8 / 0.32 against
0.08-0.32 / 0.04-0.09. So the floor that AdamSAGA pays is C lr^2 with C of order one at b = 1: reaching 1e-6 needs
lr of order 1e-3, hence its slowness at a constant lr.

### 5.2 H7 (i), geometric cooldown

Tuned configurations. With the tuned (lr_0, q), the table-fed Adam steps (eps = 0) follow the schedule to rounding
error (lowest rel <= 1e-25 in 300 passes, median over the confirmation seeds) in 4 of the 20 (cell, (beta1, beta2))
cases of the refined pass ((0,0), (0,0.9), (0.9,0.9) on ls b = 1; (0.9,0.9) on soft b = 16) and in 6 of 20 in the
coarse pass (the same plus (0,0) and (0.9,0.99) on soft b = 1). In the others the iterate freezes between 8e-18 and
4e-4 (e.g. soft b = 1: (0.9,0.9) 7.2e-11, (0.9,0.99) 6.0e-8, sign 6.5e-9; soft b = 16: (0,0.9) 1.5e-6; ls b = 16:
(0.9,0.9) 1.4e-9; on ls b = 16 the tuning picked q >= 0.95 for four pairs, three of which stop at 2.4e-6-4.2e-4). The
selection targets 1e-6 within 60 passes, so a q that is too fast for later passes is not penalized.

q sweep (key `qsweep`, one cluster job on 22 Dec; rule written in the docstrings of `qsweep` and `tracking_ratio`
before the run): every adam-vr eps = 0 family of the two refined passes (paper's instances and axis-aligned control:
40 (cell, pair) cases), at the lr_0 of its refined selection, q in {0.5, 0.55, ..., 0.95}, seeds 10-12, 300 passes
from W_0 = 0, no stop. Tracking ratio of a run: slope of ln rel per pass over the last 100 passes before its first
pass below 1e-25 (or before pass 300), starting no earlier than its first pass below 1e-8, divided by 2 ln q; 1 means
that rel decreases as q^(2t), i.e. the error follows the lr^2 level down the schedule; 0 means frozen. q* = smallest q
of the grid from which every larger q has a median ratio >= 0.8. A run that follows the schedule loses a factor q^600
in rel over 300 passes (4.4e-14 at q = 0.95), so q = 0.95 can show tracking but not rounding error (those runs end at
1e-18 to 7e-14). Printed by `python3 adam/experiments/n2_screen.py table --qsweep` (`--full` adds the whole grid):

| cell | (beta1, beta2) | lr_0 | q selected by the tuning | q* | tracking ratio for q >= q* (medians) | largest median ratio for q < q* | lowest rel at q*: median (seeds <= 1e-25) | lowest rel at q = 0.95 | lowest rel at the selected q |
|---|---|---|---|---|---|---|---|---|---|
| ls-cond|b=1 | b=(0,0) | 0.07071 | 0.8 | 0.8 | 0.99-1.01 | 0.00 | 6.1e-30 (2/3) | 4.5e-15 | 6.1e-30 |
| ls-cond|b=1 | b=(0.9,0.99) | 0.1414 | 0.9 | 0.95 | 1.00-1.00 | 0.00 | 3.6e-15 (0/3) | 3.6e-15 | 2.7e-12 |
| ls-cond|b=1 | b=(0.9,0.999) | 0.07071 | 0.95 | 0.95 | 0.97-0.97 | 0.00 | 4.7e-16 (0/3) | 4.7e-16 | 4.7e-16 |
| ls-cond|b=1 | b=(0.9,0.9) | 0.1 | 0.9 | 0.9 | 0.91-1.00 | 0.00 | 2.9e-27 (3/3) | 2.3e-15 | 2.9e-27 |
| ls-cond|b=1 | b=(0,0.9) | 0.07071 | 0.9 | 0.9 | 0.97-0.98 | 0.00 | 6.4e-28 (3/3) | 1.2e-15 | 6.4e-28 |
| soft-cond|b=16 | b=(0,0) | 0.2828 | 0.9 | 0.95 | 1.00-1.00 | 0.00 | 1.5e-15 (0/3) | 1.5e-15 | 4.8e-11 |
| soft-cond|b=16 | b=(0.9,0.99) | 0.2828 | 0.95 | 0.95 | 1.00-1.00 | 0.00 | 1.1e-17 (0/3) | 1.1e-17 | 1.1e-17 |
| soft-cond|b=16 | b=(0.9,0.999) | 1.6 | 0.95 | > 0.95 | — | 0.00 | — | 4.4e-07 | 4.4e-07 |
| soft-cond|b=16 | b=(0.9,0.9) | 0.2 | 0.9 | 0.9 | 0.99-0.99 | 0.00 | 4.2e-30 (3/3) | 1.1e-16 | 4.2e-30 |
| soft-cond|b=16 | b=(0,0.9) | 3.2 | 0.85 | 0.95 | 0.98-0.98 | 0.00 | 3.8e-14 (0/3) | 3.8e-14 | 1.6e-06 |
| soft-cond|b=1 | b=(0,0) | 0.07071 | 0.75 | 0.8 | 0.97-1.03 | 0.00 | 1.8e-29 (3/3) | 3.1e-15 | 4.9e-10 |
| soft-cond|b=1 | b=(0.9,0.99) | 1.131 | 0.8 | 0.9 | 0.98-1.00 | 0.00 | 8.7e-28 (3/3) | 7.4e-14 | 6.0e-08 |
| soft-cond|b=1 | b=(0.9,0.999) | 0.8 | 0.9 | 0.95 | 0.99-0.99 | 0.01 | 6.8e-15 (0/3) | 6.8e-15 | 9.3e-13 |
| soft-cond|b=1 | b=(0.9,0.9) | 0.2828 | 0.8 | 0.85 | 1.00-1.00 | 0.00 | 1.4e-29 (3/3) | 5.8e-15 | 7.4e-13 |
| soft-cond|b=1 | b=(0,0.9) | 0.2 | 0.8 | 0.85 | 1.00-1.01 | 0.00 | 1.4e-29 (3/3) | 2.2e-15 | 3.6e-15 |
| ls-cond|b=16 | b=(0,0) | 0.03536 | 0.95 | > 0.95 | — | 0.00 | — | 4.4e-04 | 4.4e-04 |
| ls-cond|b=16 | b=(0.9,0.99) | 0.8 | 0.95 | 0.95 | 0.90-0.90 | 0.00 | 8.6e-16 (0/3) | 8.6e-16 | 8.6e-16 |
| ls-cond|b=16 | b=(0.9,0.999) | 0.4 | 1 | > 0.95 | — | 0.00 | — | 7.8e-03 | — (q = 1) |
| ls-cond|b=16 | b=(0.9,0.9) | 0.8 | 0.9 | 0.95 | 0.97-0.97 | 0.00 | 5.0e-15 (0/3) | 5.0e-15 | 3.9e-09 |
| ls-cond|b=16 | b=(0,0.9) | 0.2828 | 0.95 | > 0.95 | — | 0.04 | — | 2.7e-06 | 2.7e-06 |
| soft-axis|b=1 | b=(0,0) | 0.025 | 0.75 | 0.75 | 0.92-1.01 | 0.00 | 3.5e-29 (2/3) | 4.0e-16 | 3.5e-29 |
| soft-axis|b=1 | b=(0.9,0.99) | 0.1414 | 0.7 | 0.7 | 0.99-1.02 | 0.00 | 1.5e-29 (2/3) | 1.2e-15 | 1.5e-29 |
| soft-axis|b=1 | b=(0.9,0.999) | 0.1 | 0.9 | 0.9 | 0.96-3.04 | 0.00 | 3.9e-28 (3/3) | 3.1e-16 | 3.9e-28 |
| soft-axis|b=1 | b=(0.9,0.9) | 0.07071 | 0.7 | 0.7 | 0.99-1.02 | 0.00 | 1.6e-29 (3/3) | 2.8e-16 | 1.6e-29 |
| soft-axis|b=1 | b=(0,0.9) | 0.2 | 0.65 | 0.7 | 0.99-1.01 | 0.00 | 5.6e-30 (3/3) | 1.6e-15 | 1.0e-19 |
| ls-axis|b=1 | b=(0,0) | 0.1 | 0.7 | 0.7 | 0.99-1.01 | 0.00 | 8.5e-30 (3/3) | 4.6e-15 | 8.5e-30 |
| ls-axis|b=1 | b=(0.9,0.99) | 0.1414 | 0.7 | 0.7 | 0.99-1.01 | 0.00 | 1.9e-30 (3/3) | 3.7e-15 | 1.9e-30 |
| ls-axis|b=1 | b=(0.9,0.999) | 0.1414 | 0.9 | 0.9 | 0.91-3.26 | 0.00 | 1.0e-28 (3/3) | 1.1e-15 | 1.0e-28 |
| ls-axis|b=1 | b=(0.9,0.9) | 0.07071 | 0.7 | 0.7 | 1.00-1.01 | 0.00 | 3.1e-30 (3/3) | 1.0e-15 | 3.1e-30 |
| ls-axis|b=1 | b=(0,0.9) | 0.07071 | 0.7 | 0.7 | 1.00-1.01 | 0.00 | 5.3e-31 (3/3) | 9.8e-16 | 5.3e-31 |
| soft-axis|b=16 | b=(0,0) | 0.8 | 0.65 | 0.7 | 0.99-1.00 | 0.00 | 8.7e-31 (2/3) | 4.5e-15 | 4.3e-05 |
| soft-axis|b=16 | b=(0.9,0.99) | 0.4 | 0.9 | 0.95 | 1.16-1.16 | 0.00 | 8.1e-17 (0/3) | 8.1e-17 | 1.4e-13 |
| soft-axis|b=16 | b=(0.9,0.999) | 0.4 | 0.9 | > 0.95 | — | 0.00 | — | 7.2e-19 | 1.7e-08 |
| soft-axis|b=16 | b=(0.9,0.9) | 0.8 | 0.7 | 0.75 | 1.00-1.01 | 0.00 | 1.0e-30 (3/3) | 2.5e-15 | 8.8e-12 |
| soft-axis|b=16 | b=(0,0.9) | 0.8 | 0.7 | 0.75 | 1.00-1.00 | 0.00 | 8.1e-31 (3/3) | 2.8e-15 | 4.1e-09 |
| ls-axis|b=16 | b=(0,0) | 0.5657 | 0.7 | 0.7 | 1.00-1.00 | 0.00 | 3.1e-31 (3/3) | 9.4e-15 | 3.1e-31 |
| ls-axis|b=16 | b=(0.9,0.99) | 0.2 | 0.95 | 0.95 | 0.86-0.86 | 0.00 | 1.2e-18 (0/3) | 1.2e-18 | 1.2e-18 |
| ls-axis|b=16 | b=(0.9,0.999) | 0.2828 | 0.95 | > 0.95 | — | 0.00 | — | 8.4e-13 | 8.4e-13 |
| ls-axis|b=16 | b=(0.9,0.9) | 0.4 | 0.75 | 0.75 | 0.99-1.01 | 0.00 | 4.0e-31 (2/3) | 1.6e-15 | 4.0e-31 |
| ls-axis|b=16 | b=(0,0.9) | 1.6 | 0.65 | 0.7 | 0.99-1.01 | 0.00 | 2.2e-31 (3/3) | 3.7e-14 | 9.5e-13 |

- The transition is sharp in all 40 cases: the median tracking ratio is at most 0.04 for every q below q* and between
  0.86 and 1.16 for every q >= q* (except 3.0 and 3.3 at q = 0.9 for (0.9,0.999) at b = 1 on the control, where the
  run outpaces the schedule before reaching 1e-25). Above the threshold the convergence is linear at the rate set by
  the schedule, down to rounding error when q* <= 0.9 (medians 3e-27 to 2e-31 at q*, with 2 or 3 of the 3 seeds below
  1e-25); below it the iterate freezes.
- q* at the tuned lr_0: on the rotated instances 0.8 (2 cases), 0.85 (2), 0.9 (4), 0.95 (8) and above 0.95 (4:
  (0.9,0.999) on soft b = 16; (0,0), (0,0.9) and (0.9,0.999) on ls b = 16); on the axis-aligned control 0.7 (10
  cases), 0.75 (4), 0.9 (2: (0.9,0.999) at b = 1), 0.95 (2: (0.9,0.99) at b = 16) and above 0.95 (2: (0.9,0.999) at b
  = 16). These are grid values: q* = 0.95 means a threshold somewhere in (0.9, 0.95]. Observed patterns, NOT
  established because each case is at its own tuned lr_0 (up to 16x apart between a rotated case and its
  control: (0,0) on ls b = 16, 0.035 vs 0.57) and q* depends on lr_0 (next bullet): for beta1 = 0.9 the tabulated threshold never decreases with beta2,
  and for every (loss, b, pair) it is at least as high on the rotated instance as on its axis-aligned control.
- Finer grid and other lr_0 (contradiction phase; `python3 adam/checks/n2_review.py qstar`, 300 passes, 8 seeds at
  b = 16, 6 at b = 1, lr_0/2, lr_0, 2 lr_0 of the tuned value). soft-cond b = 16 (0.9,0.9): q* in (0.9, 0.92] at
  lr_0 = 0.1, (0.88, 0.9] at 0.2, (0.86, 0.88] at 0.4 (2/8 seeds still frozen at 0.88). soft-cond b = 1 sign step:
  (0.775, 0.8] at lr_0 = 0.035, (0.75, 0.775] at 0.071 and 0.141 (2/6 seeds frozen at 0.775). ls-cond b = 16
  (0.9,0.99): (0.94, 0.95] at 0.4; at 0.8 and 1.6 the per-seed ratios at q = 0.94 spread over 0.02-1.00 (medians 0.28,
  0.73). ls-cond b = 16 (0.9,0.9): (0.9, 0.92] at all three lr_0 (tabulated 0.95 above). ls-cond b = 1 (0,0.9):
  (0.875, 0.9] at all three lr_0. So: at fixed lr_0 the median ratio jumps from 0 to about 1 within 0.02-0.025 in q;
  q* decreases weakly as lr_0 grows; near q* the outcome is seed-dependent. Passes to 1e-6 hardly change across the
  threshold (soft b = 16 (0.9,0.9), lr_0 = 0.2: 53.5 (6/8) / 42.6 / 48.5 at q = 0.88 / 0.9 / 0.92; ls b = 16
  (0.9,0.9), lr_0 = 0.8: 78.0 / 76.7 at q = 0.9 / 0.92): picking q < q* costs rounding-error reach, not the 1e-6
  ranking.
- The 60-pass tuning picked q below q* (or q = 1) in 13 of the 20 rotated cases and 8 of the 20 control cases. On the
  rotated instances the refined confirmation runs that reach rounding error are exactly the four tuned configurations
  with q* <= q <= 0.9, and the three with q = 0.95 >= q* follow the schedule to 4.3e-16, 8.1e-18 and 2.8e-16 (ls b = 1
  (0.9,0.999), soft b = 16 (0.9,0.99), ls b = 16 (0.9,0.99)).

Status: **numerical, confirmed at fixed lr_0**: linear convergence down the schedule to rounding error above a
threshold q*, freezing below it; the transition is about 0.02 wide and q* shifts weakly with lr_0 (measured on 5
cases x 3 lr_0). Limits: the other 35 cases at one lr_0 and 3 seeds, resolution 0.05 in q, 300 passes (for q* > 0.95
the sweep only says that 0.95 is below the threshold); cross-case comparisons are confounded by lr_0. Prior art: a
sharp stability threshold in q for the polar recipe and the fastest followed cooldown rho* are reported in
`paper/paper_saga_to_muon.tex` ((M5), (M7)); what N2 adds is the measurement for table-fed Adam-type steps.

### 5.3 H7 (ii), raw second moment: linear convergence at a constant learning rate

Raw-v variant (m from the table estimator, v from the raw minibatch gradient, eps = 1e-8), constant lr, seeds 10-12,
300 passes from W_0 = 0; rate = log of the decrease of rel between its first passage below 1e-2 and below 1e-8, per
pass (median over seeds; "—" if 1e-8 is not reached):

| cell | (beta1, beta2) | lr1 | rate (nats/pass, rel from 1e-2 to 1e-8; median of 3 seeds) at lr1, lr1/2, lr1/4 | rate/lr | tail level at lr1, lr1/2, lr1/4 |
|---|---|---|---|---|---|
| soft-cond|b=1 | (0,0.9) | 0.2 | 0.285, 0.140, 0.070 | 1.42, 1.40, 1.41 | 4.3e-27, 8.1e-16, 4.5e-09 |
| soft-cond|b=1 | (0.9,0.9) | 0.2 | 0.285, 0.140, 0.071 | 1.43, 1.40, 1.41 | 1.1e-27, 7.2e-16, 4.3e-09 |
| soft-cond|b=1 | (0.9,0.99) | 0.2 | 0.228, 0.113, 0.057 | 1.14, 1.13, 1.14 | 2.1e-24, 2.7e-13, 1.2e-07 |
| soft-cond|b=1 | (0.9,0.999) | 0.2 | 0.221, 0.110, — | 1.11, 1.10 | 1.0e-23, 6.4e-13, 1.8e-07 |
| ls-cond|b=1 | (0,0.9) | 0.0707 | 0.130, 0.064, — | 1.83, 1.82 | 7.4e-15, 1.4e-08, 2.6e-05 |
| ls-cond|b=1 | (0.9,0.9) | 0.0707 | 0.128, 0.065, — | 1.81, 1.83 | 6.7e-15, 1.3e-08, 2.6e-05 |
| ls-cond|b=1 | (0.9,0.99) | 0.0707 | 0.116, 0.058, — | 1.64, 1.65 | 1.4e-13, 5.5e-08, 5.5e-05 |
| ls-cond|b=1 | (0.9,0.999) | 0.141 | —, 0.114, 0.058 | 1.62, 1.63 | 5.9e-02, 2.0e-13, 6.7e-08 |
| soft-cond|b=16 | (0,0.9) | 0.566 | 0.125, 0.085, — | 0.22, 0.30 | 2.3e-12, 1.7e-10, 3.6e-06 |
| soft-cond|b=16 | (0.9,0.9) | 0.8 | 0.258, 0.124, 0.061 | 0.32, 0.31, 0.31 | 3.5e-27, 1.7e-14, 4.0e-08 |
| soft-cond|b=16 | (0.9,0.99) | 0.8 | 0.252, 0.119, 0.058 | 0.31, 0.30, 0.29 | 8.6e-26, 7.1e-14, 7.8e-08 |
| soft-cond|b=16 | (0.9,0.999) | 0.8 | 0.245, 0.118, 0.058 | 0.31, 0.29, 0.29 | 3.9e-25, 1.0e-13, 1.1e-07 |
| ls-cond|b=16 | (0,0.9) | 0.141 | —, —, — | — | 8.9e-04, 3.6e-05, 2.0e-03 |
| ls-cond|b=16 | (0.9,0.9) | 0.4 | 0.152, 0.091, — | 0.38, 0.46 | 1.1e-09, 4.3e-11, 1.4e-06 |
| ls-cond|b=16 | (0.9,0.99) | 0.4 | 0.175, 0.087, — | 0.44, 0.44 | 7.6e-16, 1.4e-10, 2.7e-06 |
| ls-cond|b=16 | (0.9,0.999) | 0.141 | 0.057, —, — | 0.41 | 1.6e-07, 9.7e-05, 3.8e-03 |

Verdict on H7 (ii): **numerical, confirmed for every beta2 > 0 pair tested.** At a constant lr the raw-v
step converges linearly, with no floor: to 1e-23 to 2e-31 within 300 passes at the largest lr on softmax (b = 1 and
16, except (0,0.9) at b = 16: 2.3e-12) and on all four axis-aligned cells; on the rotated least squares instance more
slowly (levels at 300 passes 6.7e-15 to 1.4e-13 at b = 1, 7.6e-16 to 1.6e-7 at b = 16 for beta1 = 0.9, still
decreasing; (0.9,0.999) at lr1 on ls b = 1 does not converge, 5.9e-2: lr1 is beyond its stability limit on those
seeds). The case (0,0.9) on ls b = 16 (tail levels 3.6e-5 to 2.0e-3 at 300 passes, called an unexplained stall in an
earlier version) is not a stall (`python3 adam/checks/n2_review.py stall`, seeds 10-12, which reproduces the stored
values at 300 passes): run to 1000 passes, lr1/2 = 0.0707 gives 8e-6, 1.3e-9, 1.6e-14 at passes 300, 600, 1000 and
lr1/4 = 0.0354 gives 8.6e-4, 7.6e-6, 2e-8 (3/3 seeds), i.e. rate/lr = 0.40 and 0.43 between passes 300 and 1000, in
the range 0.38-0.46 of the beta1 = 0.9 pairs on this cell; lr1 = 0.141 stays between 1.5e-4 and 2.5e-3 up to pass
1000 (it neither diverges nor converges; with beta1 = 0.5 the same lr reaches 1.3e-9 at 300 passes, with beta2 = 0.99
it does not converge either; that lr1 is above a stability limit is an interpretation, not a measurement); a v lagged
by one step changes little (1.1e-5 at pass 300 at lr1/2, minimum 8e-6, not run past 300 passes), so the correlation
of m and v within a batch does not seem to be the cause; retuned
with a 300-pass horizon the family reaches 1e-6 in 262.2 passes on 10/10 seeds (Section 4). Where
measured, the rate is proportional to lr: rate/lr constant within 7 % over a factor 4 in lr for beta1 = 0.9 on softmax
(b = 1 and 16), within 1 % over a factor 2 on ls b = 1, and on the axis-aligned cells within 1-6 % between lr1/2 and
lr1/4 (sub-proportional at lr1; two exceptions on ls-axis b = 16, 20 % and 65 %); less so on ls b = 16 (0.38 vs 0.46)
and for (0,0.9) on soft b = 16 (0.22 vs 0.30). This is the signature of SAGA in a fixed metric below its stability
limit; the selected lr sits close to that limit (at soft b = 16 the selected lr = 0.8 diverges on 1-2 of 10 fresh
seeds). With beta2 = 0 (no averaging of v) the step |omega|/|g_raw| is unbounded (raw per-sample gradient entries
cross zero) and the method fails everywhere: no convergence in any cell, tail levels at lr1, lr1/2, lr1/4 from 1.6e-4 (ls-axis b = 1, at the
edge selection lr = 1.95e-4) and 1.3e-2 (soft-cond b = 1) up to 1.4e4 (an earlier version wrote "0.1 to 1e4", too
narrow at the low end; key `h7` of the coarse and `axis` passes). That the preconditioner converges to a fixed diagonal
metric was not measured directly. Speed: raw-v (0.9,0.9) at a constant lr against SAGA, refined pass: 45.8 vs 50.2
(soft b = 1), 91.1 vs 84.0 (ls b = 1, slower), 57.6 (9/10) vs 69.8 (soft b = 16), 84.9 vs 232.5 (ls b = 16); it loses
to B-SAGA in all four cells and to the recipe and the covariance metric everywhere.

## 6. Axis-aligned control (keys `axis` and `axisfine`)

Why: the paper's instances rotate the features by a Haar matrix (`muon/lab/problems.make_features`, `rotate=True`), so
the feature covariance diag(j^-2) is not diagonal in the coordinates of W. An entrywise metric (every Adam-type step,
the table metric) cannot match it, while the covariance metric and the polar factor are rotation-equivariant. The
control removes the rotation and keeps everything else (Section 2). Refined pass, 10 confirmation seeds (20-29), 300
passes; command `python3 adam/experiments/n2_screen.py table --md --section axisfine`. The coarse control pass
(`--section axis`, 5 seeds) gives the same conclusions, but its raw-v selections on ls-axis b = 16 were 39-76 % slower
(37-89 passes against 20-23) and the coarse recipe missed 1e-6 on 2/5 seeds of soft-axis b = 16 (10/10 in the
refined pass); the only selection on
a grid edge of its step axis in either control pass is the dead raw-v (0,0) on ls-axis b = 1 (coarse); B-SAGA's
theta is at the edge 0.1 of its grid on soft-axis b = 1 and ls-axis b = 1 (Section 2).


#### soft-axis|b=1

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| adam-rawv b=(0,0.9) | 17.5 [16.0, 20.6] | 10/10 | 18.0 [16.0, 21.0] (10/10) | 9.1 / 25.9 / 34.7 | 7.3e-29 (1.1e-28) | 7.3e-29 | lr=0.1414, q=1 | - |
| adam-rawv b=(0.9,0.9) | 17.5 [15.8, 20.8] | 10/10 | 18.0 [16.0, 21.0] (10/10) | 9.1 / 26.6 / 35.0 | 6.7e-29 (1.0e-28) | 6.7e-29 | lr=0.1414, q=1 | - |
| adam-vr b=(0.9,0.9) eps=0 | 18.6 [17.1, —] | 9/10 | 19.0 [18.0, —] (9/10) | 9.4 / 28.5 / 36.7 | 4.8e-23 (6.4e-04) | 4.8e-23 | lr=0.07071, q=0.7 | - |
| adam-rawv b=(0.9,0.99) | 18.8 [17.6, 21.3] | 10/10 | 19.0 [18.0, 22.0] (10/10) | 9.0 / 29.4 / 39.8 | 1.4e-29 (2.1e-29) | 1.4e-29 | lr=0.2, q=1 | - |
| adam-vr b=(0.9,0.99) eps=0 | 18.8 [16.5, —] | 9/10 | 19.5 [17.0, —] (9/10) | 9.2 / 27.7 / 36.6 | 1.5e-21 (4.0e-04) | 1.5e-21 | lr=0.1414, q=0.7 | - |
| adam-vr b=(0,0.9) eps=0 | 18.8 [16.9, —] | 6/10 | 19.0 [17.0, —] (6/10) | 9.7 / — / — | 1.5e-09 (6.0e-04) | 1.5e-09 | lr=0.2, q=0.65 | - |
| adam-rawv b=(0.9,0.999) | 18.9 [17.5, 21.2] | 10/10 | 19.5 [18.0, 22.0] (10/10) | 8.9 / 29.5 / 41.0 | 1.3e-29 (2.5e-29) | 1.3e-29 | lr=0.2, q=1 | - |
| table-metric p=0.5 pass | 19.0 [17.7, 20.9] | 10/10 | 19.5 [18.0, 21.0] (10/10) | 9.1 / 28.9 / 38.7 | 1.9e-28 (2.7e-28) | 2.0e-28 | gamma=22.63 | - |
| adam-vr b=(0.9,0.999) eps=0 | 19.3 [17.4, 23.0] | 10/10 | 20.0 [18.0, 23.0] (10/10) | 8.8 / 31.1 / 43.0 | 4.5e-28 (9.7e-28) | 4.6e-28 | lr=0.1, q=0.9 | - |
| cov-metric SAGA | 20.7 [19.3, 22.6] | 10/10 | 21.5 [20.0, 23.0] (10/10) | 9.2 / 31.4 / 41.5 | 2.5e-29 (4.0e-29) | 2.5e-29 | c_metric=1.189, metric_floor=0.01 | - |
| adam-vr b=(0,0) eps=0 | 21.1 [20.4, —] | 9/10 | 22.0 [21.0, —] (9/10) | 10.1 / 32.9 / 44.8 | 4.7e-29 (6.1e-04) | 4.9e-29 | lr=0.025, q=0.75 | - |
| AdamSAGA as written (no bias corr., eps=0) q=1 | 22.0 [21.3, 25.0] | 10/10 | — [—, —] (0/10) | 13.6 / — / — | 3.4e-07 (8.6e-07) | 3.8e-04 | lr=0.01487, q=1 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | 25.1 [24.6, —] | 7/10 | — [—, —] (0/10) | 16.6 / — / — | 7.7e-07 (2.6e-06) | 2.0e-04 | lr=0.01051, q=1 | - |
| B-SAGA | 32.1 [31.0, 35.3] | 10/10 | 32.5 [31.0, 36.0] (10/10) | 16.2 / 50.0 / 69.5 | 3.2e-28 (1.2e-27) | 3.2e-28 | gamma=9.514, theta=0.1 | - |
| SAGA | 98.4 [68.7, 137.4] | 10/10 | 107.0 [69.0, 291.0] (10/10) | 32.1 / 147.6 / 203.2 | 2.0e-14 (6.7e-09) | 2.0e-14 | gamma=4 | - |
| SAGA-Muon recipe (polar, vr_muon) | — [25.7, —] | 5/10 | — [26.0, —] (5/10) | 15.7 / — / — | 5.4e-07 (1.2e-04) | 5.4e-07 | lr=0.07071, q=0.8 | - |

#### ls-axis|b=1

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 16.4 [13.9, 21.2] | 10/10 | 17.0 [14.0, 22.0] (10/10) | 8.6 / 22.6 / 29.3 | 2.0e-30 (2.6e-30) | 2.0e-30 | c_metric=0.2102, metric_floor=0 | - |
| table-metric p=0.5 pass | 18.7 [17.3, 23.0] | 10/10 | 19.0 [18.0, 23.0] (10/10) | 10.4 / 27.0 / 35.0 | 1.1e-30 (1.6e-30) | 1.1e-30 | gamma=11.31 | - |
| adam-vr b=(0,0.9) eps=0 | 18.8 [17.8, —] | 7/10 | 19.0 [18.0, —] (7/10) | 10.9 / 28.2 / 36.5 | 5.3e-31 (1.9e-03) | 5.3e-31 | lr=0.07071, q=0.7 | - |
| adam-vr b=(0.9,0.9) eps=0 | 19.0 [17.8, —] | 8/10 | 19.5 [18.0, —] (8/10) | 10.8 / 27.8 / 36.7 | 3.4e-30 (2.1e-03) | 3.5e-30 | lr=0.07071, q=0.7 | - |
| adam-rawv b=(0.9,0.99) | 19.2 [17.3, 25.4] | 10/10 | 19.5 [18.0, 26.0] (10/10) | 10.7 / 27.4 / 36.0 | 2.4e-29 (4.4e-29) | 2.4e-29 | lr=0.07071, q=1 | - |
| adam-rawv b=(0.9,0.999) | 19.2 [17.4, 35.1] | 10/10 | 19.5 [18.0, 36.0] (10/10) | 10.6 / 27.2 / 35.8 | 3.0e-29 (5.4e-29) | 3.0e-29 | lr=0.07071, q=1 | - |
| adam-rawv b=(0.9,0.9) | 19.5 [17.6, 22.7] | 10/10 | 20.0 [18.0, 23.0] (10/10) | 10.9 / 28.2 / 36.4 | 6.8e-30 (1.3e-29) | 6.8e-30 | lr=0.07071, q=1 | - |
| adam-vr b=(0.9,0.99) eps=0 | 19.7 [18.2, —] | 9/10 | 20.0 [19.0, —] (9/10) | 10.8 / 29.0 / 37.6 | 1.9e-30 (1.7e-03) | 1.9e-30 | lr=0.1414, q=0.7 | - |
| adam-vr b=(0.9,0.999) eps=0 | 19.8 [18.9, 22.8] | 10/10 | 20.0 [19.0, 23.0] (10/10) | 10.5 / 29.9 / 40.7 | 1.1e-28 (2.2e-28) | 1.1e-28 | lr=0.1414, q=0.9 | - |
| adam-rawv b=(0,0.9) | 20.1 [17.7, 22.9] | 10/10 | 20.5 [18.0, 23.0] (10/10) | 10.6 / 28.8 / 36.5 | 1.2e-30 (2.1e-30) | 1.2e-30 | lr=0.07071, q=1 | - |
| AdamSAGA as written (no bias corr., eps=0) q=1 | 20.5 [18.7, —] | 7/10 | — [—, —] (0/10) | 11.9 / — / — | 4.6e-07 (4.5e-06) | 4.6e-03 | lr=0.02973, q=1 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | 21.5 [20.3, —] | 8/10 | — [—, —] (0/10) | 13.2 / — / — | 5.5e-07 (5.1e-06) | 2.3e-03 | lr=0.02102, q=1 | - |
| adam-vr b=(0,0) eps=0 | 22.0 [21.0, —] | 6/10 | 22.5 [21.0, —] (6/10) | 12.9 / 31.3 / 41.3 | 9.3e-30 (8.8e-04) | 9.4e-30 | lr=0.1, q=0.7 | - |
| B-SAGA | 31.4 [30.9, 33.4] | 10/10 | 32.0 [31.0, 34.0] (10/10) | 18.2 / 45.0 / 59.2 | 7.4e-28 (9.0e-28) | 7.4e-28 | gamma=8, theta=0.1 | - |
| SAGA-Muon recipe (polar, vr_muon) | 32.1 [31.6, —] | 9/10 | 33.0 [32.0, —] (9/10) | 17.1 / 47.5 / 63.2 | 3.9e-29 (8.9e-03) | 3.9e-29 | lr=0.1414, q=0.8 | - |
| SAGA | 82.2 [81.5, 82.8] | 10/10 | 83.0 [82.0, 83.0] (10/10) | 36.9 / 131.3 / 182.3 | 1.7e-19 (1.9e-19) | 1.7e-19 | gamma=2.378 | - |

#### soft-axis|b=16

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| adam-vr b=(0,0) eps=0 | 17.6 [16.3, —] | 6/10 | 18.5 [17.0, —] (6/10) | 9.1 / — / — | 8.3e-09 (6.9e-05) | 8.3e-09 | lr=0.8, q=0.65 | - |
| adam-vr b=(0,0.9) eps=0 | 18.2 [16.4, —] | 9/10 | 18.5 [17.0, —] (9/10) | 8.5 / 29.4 / — | 4.4e-11 (5.1e-06) | 4.4e-11 | lr=0.8, q=0.7 | - |
| table-metric p=0.5 pass | 18.4 [17.5, 22.1] | 10/10 | 19.0 [18.0, 23.0] (10/10) | 8.7 / 28.8 / 38.9 | 8.3e-31 (1.3e-30) | 1.2e-30 | gamma=362 | - |
| AdamSAGA as written (no bias corr., eps=0) q=1 | 18.6 [17.7, 22.5] | 10/10 | 19.0 [18.0, 23.0] (10/10) | 9.5 / 28.6 / 38.7 | 9.1e-31 (1.1e-30) | 8.6e-23 | lr=0.05, q=1 | - |
| adam-vr b=(0.9,0.99) eps=0 | 18.7 [18.0, 23.1] | 10/10 | 19.0 [18.0, 24.0] (10/10) | 9.2 / 28.5 / 47.5 | 2.2e-14 (8.2e-13) | 2.2e-14 | lr=0.4, q=0.9 | - |
| adam-vr b=(0.9,0.999) eps=0 | 18.7 [17.2, 23.9] | 10/10 | 19.0 [18.0, 24.0] (10/10) | 9.1 / — / — | 4.4e-09 (3.8e-08) | 4.4e-09 | lr=0.4, q=0.9 | - |
| adam-vr b=(0.9,0.9) eps=0 | 19.4 [18.4, —] | 8/10 | 20.0 [19.0, —] (8/10) | 9.7 / 29.2 / 39.0 | 3.9e-16 (3.3e-06) | 3.9e-16 | lr=0.8, q=0.7 | - |
| cov-metric SAGA | 19.6 [18.3, 23.2] | 10/10 | 20.0 [19.0, 24.0] (10/10) | 8.8 / 30.4 / 41.2 | 2.1e-31 (2.9e-31) | 3.6e-31 | c_metric=19.03, metric_floor=0.01 | - |
| adam-rawv b=(0.9,0.9) | 21.4 [17.4, 59.2] | 10/10 | 21.5 [18.0, 60.0] (10/10) | 12.0 / 30.3 / 40.4 | 1.1e-30 (2.5e-30) | 1.1e-30 | lr=0.5657, q=1 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | 21.6 [19.0, 24.0] | 10/10 | — [—, —] (0/10) | 11.1 / 43.0 / — | 1.6e-10 (1.7e-08) | 1.4e-03 | lr=0.1682, q=1 | - |
| SAGA-Muon recipe (polar, vr_muon) | 22.3 [20.9, 26.7] | 10/10 | 23.0 [21.0, 27.0] (10/10) | 10.5 / 34.6 / 47.7 | 8.5e-16 (3.0e-08) | 8.5e-16 | lr=2.828, q=0.75 | - |
| adam-rawv b=(0,0.9) | 22.3 [19.5, 62.6] | 10/10 | 22.5 [20.0, 63.0] (10/10) | 13.2 / 32.6 / 42.6 | 1.5e-30 (4.3e-30) | 2.2e-30 | lr=0.5657, q=1 | - |
| adam-rawv b=(0.9,0.99) | 23.2 [16.8, 74.4] | 10/10 | 24.0 [17.0, 75.0] (10/10) | 15.8 / 30.6 / 40.4 | 1.3e-30 (1.0e-29) | 1.3e-30 | lr=0.5657, q=1 | - |
| adam-rawv b=(0.9,0.999) | 26.3 [16.8, 111.8] | 10/10 | 27.0 [17.0, 112.0] (10/10) | 16.9 / 34.5 / 43.2 | 1.4e-30 (6.0e-30) | 1.4e-30 | lr=0.5657, q=1 | - |
| B-SAGA | 40.8 [40.5, 42.6] | 10/10 | 41.0 [41.0, 43.0] (10/10) | 19.1 / 63.6 / 86.7 | 1.3e-29 (1.4e-29) | 1.3e-29 | gamma=107.6, theta=0.2 | - |
| SAGA | — [123.7, —] | 5/10 | — [195.0, —] (2/10) | 47.0 / — / — | 1.9e-06 (1.5e-05) | 2.7e-04 | gamma=45.25 | - |

#### ls-axis|b=16

| method | passes to 1e-6: median [min, max] | seeds | stays below 1e-6 from pass: median [min, max] (seeds) | passes to 1e-3 / 1e-9 / 1e-12 (median) | lowest rel: median (max) | final rel: median | selected point | edge |
|---|---|---|---|---|---|---|---|---|
| cov-metric SAGA | 15.6 [14.0, 21.2] | 10/10 | 16.0 [14.0, 22.0] (10/10) | 8.5 / 22.1 / 29.1 | 1.5e-31 (1.6e-31) | 1.8e-31 | c_metric=2.828, metric_floor=0 | - |
| table-metric p=0.5 pass | 18.4 [17.7, 20.9] | 10/10 | 19.0 [18.0, 21.0] (10/10) | 10.1 / 27.4 / 36.0 | 1.3e-31 (1.4e-31) | 1.7e-31 | gamma=152.2 | - |
| adam-rawv b=(0,0.9) | 20.2 [18.1, 37.5] | 10/10 | 20.5 [19.0, 38.0] (10/10) | 10.7 / 29.4 / 39.4 | 1.4e-31 (1.5e-31) | 2.0e-31 | lr=0.2828, q=1 | - |
| AdamSAGA as written (no bias corr., eps=0) q=1 | 20.4 [19.6, 23.2] | 10/10 | 21.0 [20.0, 24.0] (10/10) | 11.5 / 30.8 / 41.1 | 2.0e-31 (2.6e-31) | 2.6e-24 | lr=0.07071, q=1 | - |
| AdamSAGA const lr = adam-vr b=(0.9,0.999) eps=1e-08 q=1 | 20.5 [19.4, 22.4] | 10/10 | — [—, —] (0/10) | 12.0 / 32.9 / 52.4 | 1.6e-14 (2.8e-12) | 5.5e-03 | lr=0.1414, q=1 | - |
| adam-vr b=(0.9,0.999) eps=0 | 20.6 [19.2, 24.1] | 10/10 | 21.0 [20.0, 25.0] (10/10) | 11.3 / 33.1 / 67.9 | 1.4e-13 (3.4e-13) | 1.4e-13 | lr=0.2828, q=0.95 | - |
| adam-vr b=(0.9,0.99) eps=0 | 20.9 [19.0, 24.0] | 10/10 | 21.0 [19.0, 24.0] (10/10) | 11.8 / 30.1 / 44.0 | 3.4e-20 (2.3e-17) | 3.7e-17 | lr=0.2, q=0.95 | - |
| adam-vr b=(0,0) eps=0 | 21.3 [19.6, 27.0] | 10/10 | 22.0 [20.0, 27.0] (10/10) | 11.2 / 29.9 / 39.9 | 4.6e-31 (8.3e-07) | 4.6e-31 | lr=0.5657, q=0.7 | - |
| adam-rawv b=(0.9,0.999) | 21.8 [19.4, 86.3] | 10/10 | 22.5 [20.0, 87.0] (10/10) | 11.6 / 31.0 / 40.4 | 4.2e-31 (5.2e-31) | 4.2e-31 | lr=0.2828, q=1 | - |
| adam-vr b=(0.9,0.9) eps=0 | 22.4 [21.4, —] | 7/10 | 23.0 [22.0, —] (7/10) | 12.1 / 33.7 / 45.7 | 5.4e-31 (1.5e-04) | 5.5e-31 | lr=0.4, q=0.75 | - |
| adam-rawv b=(0.9,0.99) | 22.7 [20.0, 50.6] | 10/10 | 23.0 [20.0, 51.0] (10/10) | 11.6 / 31.7 / 42.3 | 3.7e-31 (4.3e-31) | 3.7e-31 | lr=0.2828, q=1 | - |
| adam-rawv b=(0.9,0.9) | 23.0 [21.2, 35.4] | 10/10 | 23.5 [22.0, 36.0] (10/10) | 12.2 / 33.8 / 44.3 | 2.3e-31 (2.9e-31) | 2.3e-31 | lr=0.2828, q=1 | - |
| SAGA-Muon recipe (polar, vr_muon) | 24.5 [24.0, 30.8] | 10/10 | 25.0 [24.0, 31.0] (10/10) | 12.8 / 36.9 / 49.0 | 6.2e-27 (2.6e-07) | 6.2e-27 | lr=2.828, q=0.75 | - |
| B-SAGA | 51.0 [48.4, 57.9] | 10/10 | 51.0 [49.0, 58.0] (10/10) | 25.2 / 79.2 / 108.5 | 1.8e-29 (1.9e-29) | 1.8e-29 | gamma=64, theta=0.2 | - |
| SAGA | 228.5 [228.2, 228.9] | 10/10 | 229.0 [229.0, 229.0] (10/10) | 98.4 / — / — | 2.8e-08 (2.8e-08) | 2.8e-08 | gamma=13.45 | - |
| adam-vr b=(0,0.9) eps=0 | — [18.7, —] | 3/10 | — [19.0, —] (3/10) | 11.1 / — / — | 3.6e-06 (4.2e-04) | 3.6e-06 | lr=1.6, q=0.65 | - |


Reading (last-passage metric "stays below 1e-6", medians over 10 seeds; the first passage gives the same picture
except for AdamSAGA at a constant lr, whose passages below 1e-6 are transient: in all four cells with eps = 1e-8 and
bias corrections, at b = 1 "as written"):

- Entrywise table methods against the covariance-metric SAGA: soft-axis b = 1, raw-v (0,0.9) and (0.9,0.9) 18.0 [16, 21]
  against 21.5 [20, 23] (16 % fewer passes; ranges overlap); soft-axis b = 16, table metric, AdamSAGA as written and
  adam-vr (0.9,0.99) 19.0 against 20.0 (5 % fewer, a tie); ls-axis b = 1, table metric 19.0 and raw-v (0.9,0.99)
  19.5 against 17.0 (12-15 % more passes); ls-axis b = 16, table metric 19.0, raw-v (0,0.9) 20.5, adam-vr (0.9,0.99)
  21.0 against 16.0 (19-32 % more passes). So: level with the covariance metric, between 16 % fewer and 32 % more
  passes, never clearly ahead.
- Against the SAGA-Muon recipe: 1.2x to 1.8x fewer passes (soft-axis b = 16: 19.0 vs 23.0; ls-axis b = 16: 19.0-21.0
  vs 25.0; ls-axis b = 1: 19.0-19.5 vs 33.0 with 9/10 seeds; soft-axis b = 1: 18.0 vs a recipe that stays below 1e-6
  on 5/10 seeds only). Against plain SAGA: 4.3x to 12.1x fewer passes once SAGA is retuned with a 300-pass horizon
  (`python3 adam/checks/n2_review.py horizon`, the 4 control cells: SAGA stays below 1e-6 from 82, 83, 115, 229
  passes; with the 60-pass tuning of the table above: 107, 83, 2/10 seeds, 229; the 60-pass selections of SAGA on
  soft-axis rested on the miss penalty, Section 2). The same retune leaves the selections of the covariance metric and
  of the table metric unchanged in all 4 control cells; the Adam-type and recipe families of the control were not
  retuned.
- The fixed table metric (C, p = 1/2, refreshed once per pass) is within 9 % of the best adaptive step in every cell
  and is the best entrywise method on three of the four (stays below 1e-6 from 19.5, 19.0, 19.0, 19.0 passes). The
  gain over the recipe and over SAGA comes from preconditioning by the diagonal of the per-sample second moments
  when the conditioning is coordinate-aligned, not from Adam's moment dynamics.
- Robustness on fresh seeds: the cooled (A) selections fail on 1 to 7 of 10 seeds in 13 of the 20 (cell, pair)
  cases, all with a selected q between 0.65 and 0.75; raw-v at a constant lr reaches and stays below 1e-6 on 10/10
  seeds in all four cells (worst seed up to 112 passes on soft-axis b = 16); the table metric and the covariance metric
  are 10/10 everywhere.
- AdamSAGA at a constant lr on the control: eps = 1e-8 with bias corrections dips below 1e-6 in 20.5-25.1 passes but
  never stays (final rel 2e-4 to 5.5e-3, 0/10 seeds in every cell); "as written" stays below at b = 16 (19.0 and 21.0
  passes, final 9e-23 and 3e-24) but not at b = 1 (0/10). At b = 16 its second moment (memory 1000 iterations = 80 passes)
  is still stale at 300 passes, so the step is SAGA in a frozen diagonal metric; this is a horizon effect, not a
  stationary property (Section 5.1).
- H7 on the control: the lr^2 law holds as on the paper's instances (b = 1: max/min <= 1.07 from W_0 = 0, both
  instances, worst the sign step on soft-axis, 1.065; b = 16, beta2 <= 0.99: <= 1.09, worst 1.084 (coarse, ls-axis
  (0.9,0.99)); bounds rounded outwards in the contradiction phase, earlier 1.06 and 1.08; beta2 = 0.999 at b = 16: no lr^2 law within 300 passes); raw-v converges
  linearly at a constant lr in every cell, to 1e-27-1e-31 at lr1 and lr1/2 (`table --h7 --section axisfine`).

Status: **numerical**, one instance draw per loss, n = 200, K x d = 8 x 40, kappa = 1e4, alpha = 2.

## 7. Verdict

- **Dead on the paper's benchmark** (rotated features): every table-fed Adam-type step. The best variants are 1.08x to
  3.0x slower than the SAGA-Muon recipe and 1.6x to 5.0x slower than the covariance-metric SAGA in passes to 1e-6
  (Section 4); with a 300-pass tuning horizon on the two least squares cells the ratios are 1.79x and 3.13x (the two
  softmax cells were not retuned), and a tuning that respects q* cannot change the ranking (the points with q >= q* were already on the tuning grid; in the 2 cases measured near the threshold the passes to 1e-6 barely change, Section 5.2). The sign control of the paper (= adam-vr (0,0), eps = 0) is the only Adam-type step level with the
  recipe, at b = 1 only.
- **Dead everywhere**: AdamSAGA at a constant learning rate for high precision (its constant-lr level is the lr^2 floor
  of H7 (i); when it passes below 1e-6 it comes back up; one exception, the form as written on the axis-aligned
  control at b = 16, stays below 1e-6 from 19.0 and 21.0 passes on 10/10 seeds within the 300-pass horizon, through a
  transient of its stale second moment that is already ending: lowest rel 9e-31 and 2e-31, final 9e-23 and 3e-24);
  raw-v with beta2 = 0 (unbounded steps); plain minibatch Adam (level 8e-3 to 2e-2). The table metric with p = 1 is
  dominated: in the coarse pass on the paper's instances it is slower than plain SAGA wherever either reaches 1e-6
  (0/5 seeds against 69.6 passes on soft b = 1, 201.5 against 98.8 on ls b = 1, 168.0 against 70.7 on soft b = 16;
  neither reaches 1e-6 in 300 passes on ls b = 16), and on the control instances it is slower than p = 1/2 in every
  cell (20.0-30.9 against 19.0-23.9 passes); not run in the refined passes.
- **H7**: (i) floor ~ lr^2 confirmed where stationary, exact scale invariance on least squares checked to rounding;
  geometric cooldown: linear convergence down the schedule to rounding error for q >= q*, freezing below, with a
  threshold about 0.02 wide at fixed lr_0, between 0.7 and 0.95 on the 0.05 grid at the tuned lr_0 (above 0.95 in 6 of
  40 cases), weakly decreasing in lr_0, which the 60-pass tuning often misses (at the price of rounding-error reach,
  not of passes to 1e-6); (ii) confirmed for every beta2 > 0 pair tested (linear convergence at a constant lr when
  the lr is small enough, rate ~ lr); the earlier "unexplained stall" ((0,0.9) on ls b = 16) is a horizon and stability
  effect (Section 5.3).
- **Worth a full benchmark, with a narrow claim**: SAGA preconditioned by the diagonal of the table's per-sample second
  moments, either fixed per pass (C, p = 1/2) or adaptive with the raw second moment (B, beta2 in [0.9, 0.99],
  constant lr, no schedule; linear convergence by H7 (ii)). On coordinate-aligned conditioning it matches the
  covariance-metric SAGA (16 % fewer to 32 % more passes) with a diagonal metric (O(Kd) work per step to apply,
  against O(Kd^2) for the d x d covariance metric), and beats the SAGA-Muon recipe by 1.2-1.8x; on rotated
  conditioning it loses to both. The benchmark that would decide its value is real data with coordinate-wise
  heterogeneity (pixel or sparse text features), against the covariance metric, the recipe, B-SAGA and SAGA with the
  same tuning protocol. On the control nothing supports a claim that Adam's moment dynamics add anything over the
  fixed diagonal table metric; on the rotated instances the raw-v step does beat the fixed table metric (45.8 vs 60.5,
  91.1 vs 93.5, 57.6 vs 82.4, 84.9 vs 261.0 passes), but both lose there to B-SAGA, the recipe and the covariance
  metric.

## 8. Caveats on fairness and scope

1. Tuning effort is unequal and favours the Adam-type families: the cooled families have 2-D grids (45 points coarse,
   121 refined), SAGA and the table metric 1-D grids (9 / 17), B-SAGA 27 / 51, the covariance metric 18 / 34. The
   negative verdict on the paper's instances is robust to this (the winners had the smaller budgets). On the control
   the covariance metric's step axis is resolved at ratio 2^(1/4) in the refined pass, so its ties with the entrywise
   methods are not an artefact of a coarse grid, but it did receive fewer configurations.
2. Grid resolution: ratio 2 in the coarse passes (differences below about 30 % unresolved; refining moved SAGA by 28 %
   on soft b = 1); refined passes: lr_0 ratio 2^(1/2) and q step 0.05 for cooled families, ratio 2^(1/4) for constant
   steps (about 10-20 %). The 5-16 % gaps quoted on the control are at that resolution.
3. Selection rule (geometric mean over 3 or 5 tuning seeds of the passes to 1e-6 within 60 passes; a miss counts 60
   (1 + log10(lowest rel / 1e-6))) favours aggressive points; several selections fail on 1-4 of 10 fresh seeds and are
   reported as such, not re-tuned. A rule that required every tuning seed to reach the target would change some
   selections (not run). The 60-pass tuning horizon is shorter than many confirmed pass counts: 36 refined selections
   had no tuning seed at target (Section 2); a 300-pass horizon, measured on both least squares rotated cells and on
   SAGA, the covariance metric and the table metric of the control, leaves the ranking unchanged and changes some
   per-family entries (Sections 4 and 6).
4. First passage versus last passage: the paper's protocol counts the first passage below 1e-6. Runs with a floor
   (AdamSAGA) or close to their stability limit dip below and come back; the column "stays below 1e-6 from pass"
   (refined passes; computed from the per-pass record, resolution one pass) is the fair metric for them.
5. Costs are counted in passes over the data only. Per step, the covariance metric applies a d x d matrix (d = 40) and
   the recipe an SVD of a K x d matrix; the entrywise steps are O(Kd). Wall-clock time was not compared.
6. Scope: two losses, one instance draw each (instance seed 0), n = 200, K x d = 8 x 40, kappa = 1e4, alpha = 2, b in
   {1, 16}; the control also changes the planted model and the labels (other draws). The softmax runs of the entrywise
   methods centre every estimator and step over the K rows (gauge); another treatment could change their softmax
   numbers.
7. eps: eps = 1e-8 and eps = 0 give the same passes to 1e-6 (coarse pass); eps = 1e-8 stops the cooled runs near
   1e-13-1e-14. The sign control was not rerun through vr_muon (bitwise identical, Section 1).
8. AdamSAGA: source checked in the contradiction phase. B. Batardiere and J. Kwon, "Finite-sum optimization:
   Adaptivity to smoothness and loopless variance reduction", arXiv:2307.12615 (2023; title, authors and date from the
   arXiv API), Section IV, eq. (2), read on the rendered page 7 of the arXiv PDF: m^(t) = beta1 m^(t-1) + (1-beta1) g^(t),
   G_t = beta2 G_(t-1) + (1-beta2) diag(g^(t) g^(t)T), x^(t+1) = x^(t) - eta G_t^(-1/2) m^(t), with g^(t) replaced by a
   SAGA or L-SVRG estimator, beta = (0.9, 0.999) in their experiments; no eps, no bias correction, constant eta. This
   is the family "AdamSAGA as written" of N2; the eps = 1e-8 family with bias corrections is the usual Adam variant of
   it.
9. The cooldown sweep (Section 5.2) uses one lr_0 per case (the tuned one), 3 seeds, q steps of 0.05 and a tracking
   criterion (median ratio >= 0.8) fixed before the run; the dependence of q* on lr_0 was measured afterwards on 5
   cases only (weak: q* decreases by 0 to 0.04 when lr_0 grows by 4x).
10. Reviewed once (contradiction phase, one referee); the referee reran six stored configurations on their 10
   confirmation seeds (passes to 1e-6 identical in 60/60 runs) and the validation command (bitwise), with
   `adam/checks/n2_review.py rerun` and `validate`; these reruns were not repeated by the editor.
11. Recipe against the source paper. N2's recipe on the two non-square conditioning-limited instances at b = 1 (27.8 and
   32.8 with 9/10 seeds) agrees with `muon/findings.md` (table "Batch one: passes to the target on the six instances",
   exact polar factor: 28.0 at (q, lr_0) = (0.8, 0.1) on soft-cond; 36.1 at (0.8, 0.3) and 31.3 at the fixed point
   (0.8, 0.1) on ls-cond). The sentence (M5) of `paper/paper_saga_to_muon.tex` quotes 13.4-25.5 passes for "the
   recipe" at batch one on the four conditioning-limited instances, below N2's two values. Resolved at the final
   check: that range is the row "fixed length, Muon's recipe" of the same table (the polar factor approximated by five
   Newton-Schulz iterations, as Muon does) over soft-cond, ls-cond, ls-orth and soft-sq, whereas N2 runs the
   exact-polar variant and reproduces the exact-polar row. Consequence: N2 does not include the Newton-Schulz recipe,
   which is faster than the exact-polar one on the two instances at b = 1 (21.8 passes with 7/10 seeds on soft-cond,
   25.5 with 9/10 on ls-cond), so "the recipe" in N2's rankings means the exact-polar variant only, and the negative
   verdict on table-fed Adam steps can only get stronger against the Newton-Schulz recipe.

## 9. Reproduction and compute

From the repository root; each `run` is sent to the cluster as
`python3 adam/tools/cluster.py submit -c 28 -t 15 -n NAME -- python3 adam/experiments/n2_screen.py run ...`; a run is
deterministic given its seeds (same numbers on any node up to BLAS rounding); the merges must be done in this order
(`merge` rewrites the file).

    # coarse pass on the paper's instances (21 Dec)
    run --validate --cells soft-cond:1,ls-cond:16 --out adam/results/n2_part_a.json
    run --cells ls-cond:1,soft-cond:16 --out adam/results/n2_part_b.json
    python3 adam/experiments/n2_screen.py merge adam/results/n2_part_a.json adam/results/n2_part_b.json
    # refined pass (grids centred on the coarse selection read from n2_screen.json)
    run --fine --cells ls-cond:1,soft-cond:16 --out adam/results/n2_part_fb.json
    run --fine --cells soft-cond:1 --out adam/results/n2_part_fa1.json
    run --fine --cells ls-cond:16 --out adam/results/n2_part_fa2.json
    python3 adam/experiments/n2_screen.py merge-fine adam/results/n2_part_fb.json adam/results/n2_part_fa1.json adam/results/n2_part_fa2.json
    # axis-aligned control, coarse then refined
    run --cells soft-axis:1,ls-axis:16 --skip-redundant --out adam/results/n2_part_xa.json
    run --cells ls-axis:1,soft-axis:16 --skip-redundant --out adam/results/n2_part_xb.json
    python3 adam/experiments/n2_screen.py merge-axis adam/results/n2_part_xa.json adam/results/n2_part_xb.json
    run --fine --fine-from axis --cells CELL --out adam/results/n2_part_xf_NAME.json    # CELL in soft-axis:1, ls-axis:1, soft-axis:16, ls-axis:16
    python3 adam/experiments/n2_screen.py merge-axisfine adam/results/n2_part_xf_*.json
    # cooldown sweep (Section 5.2; reads the refined selections, keys fine and axisfine), one job sent with
    # python3 adam/tools/cluster.py run -c 28 -t 9 -n n2qs -- python3 adam/experiments/n2_screen.py qsweep ...
    python3 adam/experiments/n2_screen.py qsweep --out adam/results/n2_part_qs.json
    python3 adam/experiments/n2_screen.py merge-qsweep adam/results/n2_part_qs.json
    # tables
    python3 adam/experiments/n2_screen.py table --md [--section fine|axis|axisfine]
    python3 adam/experiments/n2_screen.py table --h7 [--section fine|axis|axisfine]
    python3 adam/experiments/n2_screen.py table --qsweep [--full]
    python3 adam/experiments/n2_screen.py validate

Notes: the coarse pass of 21 Dec was run before the family "AdamSAGA as written" existed (a rerun adds that family; the
other families are unchanged, each family being tuned separately with fixed seeds). The column "stays below 1e-6" of
the existing file was added afterwards from the per-pass traces of the part files (command `add-stay`); a rerun
computes it directly. The versioned file keeps, for each tuning point, the score and the number of tuning seeds that
reached 1e-6 or diverged (not the per-seed passes) to stay under 2 MB.

Compute: 21 Dec (predecessor) 3 jobs of 28 cores, 336 s of computation, about 3 core-hours with start-up; 22 Dec 9
jobs of 28 cores (at most 4 at a time), 849 s of computation, about 7.5 core-hours with start-up. Local work: checks
of at most two minutes, one process.

## 10. Review log (contradiction phase, 22 Dec 2026)

One referee report received (lens "review"); no other referee report reached the editor (if more were launched, they
died before answering). Each finding was checked by the editor against the stored data (`adam/results/n2_screen.json`,
read by script), the referee's check script `adam/checks/n2_review.py` (subcommands `headline` and `exponent` rerun by
the editor; the cluster outputs of `horizon`, `qstar` and `stall` read in full and cross-checked against the stored
values they reproduce), and the sources.

- R1 (the "unexplained stall" of raw-v (0,0.9) on ls b = 16 is not a stall): valid. The 1000-pass runs reproduce the
  stored 300-pass values and then converge linearly at lr1/2 and lr1/4 (rate/lr 0.40, 0.43, recomputed from the
  printed values); lr1 is above the stability limit. Change: exception removed from Summary (3), Section 5.3 and
  Section 7; H7 (ii) stated for every beta2 > 0 pair tested; trace of the earlier claim kept.
- R2 (60-pass tuning horizon not disclosed; some per-family entries are horizon artifacts): valid, with the count
  corrected (36 zero-reach refined selections, not 33: 32 on the paper's instances, of which 7 AdamSAGA, and 4 on the
  control; `headline`). Change: disclosure in Section 2 and caveat 3; 300-pass retune results added to Section 4
  (ranking unchanged, best Adam-type step 79.3 on ls b = 16, ratio 3.13; adam-vr (0,0.9) and raw-v (0,0.9) on
  ls b = 16 reach 1e-6) and Section 6 (SAGA ratio 4.4x-12.1x); Section 7 headline ratio qualified.
- R3 (bounds of the lr^2 law misstated): valid. Recomputed from the key `h7` of all four passes: b = 1 max/min 1.125
  (13 %), starts up to 1.104 (beta2 >= 0.9) and 1.23 (sign step); b = 16, beta2 <= 0.99, starts up to 1.196. Exponent
  fits rerun on the refined passes (`exponent`): 1.87-2.07, sign step on ls b = 16 1.81. Change: Section 5.1 verdict
  and Summary (3) rewritten with the corrected bounds and the exponents; trace of the earlier bounds kept. (The
  referee's all-pass exponent ranges, which include coarse rows, are not quoted: `exponent` prints the refined
  passes only.)
- R4 (q* depends on lr_0 and on the seed; cross-case comparisons confounded): valid. Checked on the `qstar` output.
  Change: Section 5.2 gains the finer-grid bullet; the beta2-order and rotated-vs-control patterns are demoted to
  unestablished observations (lr_0 up to 16x apart); status and caveat 9 updated.
- R5 (B-SAGA theta at the edge 0.1 of its grid in 4 cells): valid (selected points in the tables of Sections 3, 4
  and 6). Change: disclosed in Section 2, Section 4 (recipe vs B-SAGA on ls b = 1 not settled), Section 6 and the
  Summary. Not rerun with smaller theta.
- R6 (orchestrator's paraphrase of AdamSAGA; "new" for q*): valid. The note's own wording on AdamSAGA was already
  correct (stays below 1e-6 on 0/10 seeds; first passages exist). The threshold phenomenon is in
  `paper/paper_saga_to_muon.tex` (M5: "close to a sharp stability threshold in q"; M7: fastest followed cooldown
  rho*), read by the editor. Change: prior-art sentence added in the Summary and in the status of Section 5.2; no
  novelty is claimed for the phenomenon, only its measurement for table-fed Adam-type steps.
- R7 (range of levels for raw-v with beta2 = 0 too narrow): valid (stored tail levels 1.6e-4 to 1.4e4). Change:
  Section 5.3 corrected, trace kept.
- Editor's own check, H7 bounds on the control (Section 6): "<= 1.06" and "<= 1.08" exceeded by the stored data
  (1.065, 1.084). Change: rounded outwards to 1.07 and 1.09.
- Editor's own check, AdamSAGA source (task item g): arXiv:2307.12615 eq. (2) read on the rendered page; it matches
  the family "AdamSAGA as written". Change: caveat 8 rewritten (no longer unverified).
- Editor's own check, recipe against the source paper (task item b): agrees with `muon/findings.md`; a discrepancy
  with the range quoted in (M5) of the paper is recorded as open (caveat 11).

Final check (22 Dec 2026, after the repair): Summary (3) gave "level / lr^2 constant within 13 %" without its start
and batch; the stored `h7` data (all four passes) give max/min 1.125 at b = 1 from W_0 = 0, but 1.254 for the sign
step from W_* (soft-cond, refined) and 1.221 at b = 16, beta2 <= 0.99, from W_* (soft-cond (0.9,0.99), coarse).
Change: the hypotheses "at b = 1 from W_0 = 0" and the two other bounds added there. No status changed.

After the final check (22 Dec 2026, orchestrator, on the checker's remaining points; no rerun): ratios rounded
outwards (4.3x-12.1x against SAGA, 1.2x-1.8x against the recipe, 32 % against the covariance metric; exact values
83/19 = 4.37, 229/19 = 12.05, 33/19 = 1.74, 21.0/16.0 = 1.3125); "lr1 is above its stability limit" replaced by what
was measured (neither converges nor diverges within 1000 passes); the lagged-v value corrected (1.1e-5 at pass 300,
not run further); the statement that picking q < q* hardly changes the passes to 1e-6 scoped to its 2 cases; caveat 11
resolved (the range of (M5) is the Newton-Schulz recipe on four instances, checked in `muon/findings.md`).

Still unreviewed: 300-pass retunes of the two softmax rotated cells and of the Adam-type and recipe families of the
control; B-SAGA with theta < 0.1; q* at other lr_0 for the remaining 35 cases; the coarse-only claims (minibatch Adam,
table metric p = 1, the eps = 1e-8 copies); other instance draws, n, kappa; the effect of the redrawn planted model on
the control; wall-clock cost; whether the raw-v preconditioner converges to a fixed metric; the (M5) range of the
source paper; the referee's 60-run rerun and validation (not repeated by the editor).
