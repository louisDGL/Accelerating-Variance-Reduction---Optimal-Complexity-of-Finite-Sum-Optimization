# N3: table-fed coordinatewise steps against SAGA and SAGA-Muon on ridge softmax MNIST

Status: NUMERICAL, unreviewed (agent N3, 22 Dec 2026, 19:10-20:45 CET; replaces an agent interrupted on 21 Dec whose
unrun script was completed here). Every number below is printed by
`python3 adam/experiments/n3_mnist.py report` or read from `adam/results/n3_mnist.json`.

Files: script `adam/experiments/n3_mnist.py` (self-contained, numpy/scipy only), results `adam/results/n3_mnist.json`
(merged; per-run checkpoints of every confirmation run, per-configuration summaries of every tuning run, the job logs),
this record.

RESULTS: see Section 4 (filled in after the runs).

## 1. Benchmark, reference, validations

Benchmark of `paper/paper_saga_to_muon.tex`, Section 3.4 and finding M8, with the loop of
`muon/experiments/exp_SVRG_mnist.py` re-implemented (read only; not imported): ridge softmax regression on the 60,000
MNIST training images (`_scratch/neurips_review/repro/data/mnist.npz`, pixels / 255, no intercept, K = 10,
lambda = 1e-4, W in R^{10 x 784}, W_0 = 0); a SAGA table of the n x K residuals filled at W_0 (this full gradient is the
first pass); batches of b = 128 distinct indices from the paper's stream (`SeedSequence(seed).spawn(2)[0]`,
`Generator.choice(n, b, replace=False, shuffle=False)`); budget 65 passes of component gradients (30,000 updates);
gap F - F_ref recorded at the first update with at least 1.5, 2, ..., 8, 9, ..., 65 passes (every half pass up to 8,
every pass after), so "passes to a target" is quantized to half or whole passes, as in the paper.

Reference. L-BFGS-B (scipy 1.9, the paper's options ftol 1e-15, gtol 1e-9, maxcor 12), 693 iterations:
F_ref = 0.26721768066989693, certificate ||grad F(W_ref)||_F^2/(2 lambda) = 1.34e-11 (paper: 1.94e-11);
difference to the paper's F_ref (0.2672176806699085): -1.2e-14. Gaps below about 1.3e-11 are not resolved.

Validation 1 (same batches, same arithmetic). `smoke --compare` runs SAGA (step 1.25) and SAGA-Muon
(lr_0 = 0.04, q = 0.85) on seed 10 for 4 passes and compares every checkpoint with the paper's stored run
(`muon/results/SVRG_mnist.json`, seed 10): the step counts coincide and the gaps agree to a relative 2.5e-12 or better
at 1.5, 2, 2.5, 3, 3.5 passes for both methods. So the loop, the estimator, the polar map on the gauge subspace, the
cooldown lr_t = lr_0 q^(t b/n) and the batch stream are those of the paper (up to rounding).

Validation 2 (65 passes, 5 seeds): see Section 4, rows "[paper rule]".

## 2. Methods (all fed by the same SAGA estimator, same batches, same counting of passes)

omega_t = mean + lambda W + (R_new - R_old)^T X_B / b (the paper's estimator; the table and its mean are updated after
the step). Every method is W <- W - S with:

| label | step S | schedule |
|---|---|---|
| SAGA | lr omega | constant |
| SAGA-Muon | lr_t polar(omega) (exact polar factor on the gauge subspace 1^T W = 0, as `muon/lab/maps.sharp`) | cooldown |
| SAGA-sign | lr_t P sign(omega) | cooldown |
| Adam(b1,b2) | lr_t P [m_hat/sqrt(v_hat)], m, v EMAs of omega and omega^2, Kingma-Ba bias corrections, eps = 0 (0/0 -> 0); (b1,b2) in {(0,0.9),(0.9,0.9),(0.9,0.99),(0.9,0.999),(0.5,0.5)} | cooldown |
| AdamSAGA | as Adam(0.9,0.999) with eps = 1e-8 (the published heuristic, Batardiere-Kwon arXiv:2307.12615 as reported in `paper/adam/notes/lit_vr_adaptive.md`; not re-read here) | constant |
| Adam-rawv | m from omega, v from the raw minibatch gradient (1/b) R_new^T X_B + lambda W, (0.9,0.999), eps = 1e-8, bias corrections | cooldown / constant |
| Adam-rawv0 | the same, with m_0 = full gradient at W_0 and v_0 = E[g_B^2] at W_0 computed from the initial table (ghat^2 + (mean_i g_i^2 - ghat^2)/b), no bias corrections | cooldown / constant |
| diagH-SAGA-p | lr P [omega / (D_H + delta)^p], D_H = diagonal of the Hessian at the table, entry (k,j) = mean_i p_ik(1-p_ik) x_ij^2 + lambda, refreshed once per pass (n/b updates) from a running sum kept with the table; p in {1/2, 1} | constant |
| diagG-SAGA-p | the same with D_G = mean of the squared per-sample gradients at the table, (R o R)^T (X o X)/n | constant |
| cov-SAGA | lr omega (Sigma + delta I)^(-1), Sigma = X^T X/n (the paper's feature-covariance metric omega (c Sigma + lambda I)^(-1), c = 1/2, is delta = 2 lambda = 2e-4 up to the factor 2 absorbed in lr; the paper floors eigenvalues instead) | constant |
| diagH-sign | lr_t P [sign(omega) / sqrt(D_H + delta)] (sign step in the coordinates scaled by (D_H+delta)^(1/2), mapped back) | cooldown |
| diagH-Adam(0.9,0.99) | lr_t P [Adam ratio of omega / sqrt(D_H + delta)] (eps = 0) | cooldown |
| cov-sign | lr_t P[sign(omega M)] M, M = (Sigma + delta I)^(-1/2) (sign step in whitened coordinates, mapped back) | cooldown |
| cov-Adam(0.9,0.99) | lr_t P[Adam ratio of omega M] M (EMAs of the whitened estimator, eps = 0) | cooldown |

P = projection on the gauge subspace (centering over the K rows; softmax is invariant to W + 1 v^T, the polar factor
and the cov steps are in that subspace by construction, coordinatewise maps are not). Cooldown: lr_t = lr_0 q^(t b/n),
t = updates already made (the paper's recipe). The delta of diagH-sign / diagH-Adam is the one selected for
diagH-SAGA-p0.5, and the delta of cov-sign / cov-Adam the one selected for cov-SAGA (stage 2 of the job).

## 3. Protocol as run

- Selection (the paper's): median over the tuning seeds {0, 1} of the gap after 16 passes (after update 7,031, the last
  update of a 16-pass run); the selected configuration is run on the fresh seeds {10, ..., 14} for 65 passes.
  For the cooled methods ALSO "oracle-tuned at 65 passes": the configuration minimizing the median over the tuning seeds
  of the passes to 1e-6 (ties broken by the 16-pass score); this uses the long horizon and is less fair to the
  constant-step methods (which have no oracle row), as the brief says. Tuning runs of cooled methods are 65-pass runs
  stopped once they reach 1e-6 after the 16-pass mark, or when the best gap of the last 10 passes is not 1 % below
  the best gap before (frozen runs); tuning runs of constant-step methods are 16-pass runs.
- Grids, written before the runs. SAGA: {0.5, 0.6, 0.7, 0.85, 1, 1.25, 1.5, 1.75, 2, 2.4} (10 values). SAGA-Muon:
  lr_0 in {0.005, 0.01, ..., 0.16} (ratio 2) x q in {0.5, 0.65, 0.75, 0.85, 0.95} (30). Other methods: a coarse scan
  (9 values of ratio 4, 4 passes, seed 0, q = 0.85 if cooled; per delta) centres a ratio-2 grid: 6 lr_0 x the same 5 q
  (30) for cooled methods, 8 lr per delta for constant-step ones. For every method the lr axis is extended by two
  ratio-2 values (all q) while the 16-pass choice or the oracle choice sits at an lr edge (at most two rounds).
  delta grids: diag {1e-4, 1e-3, 1e-2}, cov {2e-4, 1e-3, 5e-3, 2.5e-2}; when a selection sat at a delta edge the delta
  axis was extended and the family rerun in full (groups D2, C2, C3, see Section 6); q is not extended (the brief's
  grid).
- Same budget per update: every method evaluates the b sampled gradients once per update (the table supplies the
  anchors); passes count component gradients, the initial table is pass 1. The extra cost of a step (polar factor,
  metric products) is reported as time per update, measured in one process with one BLAS thread on a cluster node
  (3 passes, seed 10), not in passes.

## 4. Results

Table (printed by `python3 adam/experiments/n3_mnist.py report`; confirmation on seeds 10-14, 65 passes): passes to
1e-3 / 1e-4 / 1e-6 = median over the seeds that reach the target (number of seeds reaching it out of 5); final gap =
median at 65 passes (negative values: below the certified error 1.3e-11 of F_ref, i.e. unresolved); us/upd = time per
update in one process with one BLAS thread, all methods timed on the same node in `merge` (3 passes, seed 10, loop only:
objective evaluations excluded); edge = selected value at an edge of its final grid. Rows "[oracle]": oracle-tuned at
65 passes (less fair, see Section 3). Rows "[paper rule]": the paper's selected rules (validation 2).

TABLE_PLACEHOLDER

Per-seed spread (passes to 1e-6 on the five seeds, from `adam/results/n3_mnist.json`): at most 2 passes for every
method; e.g. SAGA 58-59, SAGA-Muon (paper rule) 23 on all five, the passes are quantized to whole passes after pass 8.

Full-batch L-BFGS (scipy, same objective, from W_0 = 0; one function+gradient evaluation = one pass): see
`reference.lbfgs` in the JSON (LBFGS_PLACEHOLDER).
