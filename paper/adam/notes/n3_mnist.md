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

## 5. Findings (status: numerical; one dataset, one lambda, one batch size, 5 confirmation seeds)

N3-1 (validation). The re-implementation reproduces the paper's MNIST numbers: SAGA at step 1.25 reaches
1e-3 / 1e-4 / 1e-6 after 14 / 27 / 58 passes (per seed 58-59) and ends at 3.8e-7; SAGA-Muon with the paper's rule
(lr_0 = 0.04, q = 0.85) after 11 / 14 / 23 passes and ends at 8.2e-13 (paper: 14 / 27 / 58, 3.8e-7 and 11 / 14 / 23,
about 7.6e-13). With our finer grid (ratio 2, 40 configurations after one extension) SAGA-Muon selects lr_0 = 0.32,
q = 0.75 by both rules: 11 / 14 / 22 passes (per seed 21-22), certified-error level (1.3e-11) at 43-44 passes
(paper rule: 57-58). The baseline we compare against is therefore one pass stronger than the paper's.

N3-2 (coordinatewise steps in the raw pixel coordinates: no gain over SAGA-Muon). Every table-fed coordinatewise
design reaches 1e-6 later than SAGA-Muon (22): Adam(beta, beta) with eps = 0 and the cooldown is the best family,
23 passes for beta in {0.5, 0.7, 0.8} (per seed 23 everywhere), 24 for beta in {0.3, 0.9}, 24-25 for 0.95
(the values 0.3, 0.7, 0.8, 0.95 were added post hoc, after seeing 0.5 and 0.9 lead); Adam(0.9,0.99) 26 (oracle 25),
Adam(0,0.9) 30 (oracle 28), Adam(0.9,0.999) 32, sign 34 (oracle; the 16-pass selection never reaches 1e-6). They lead
early (median gap after 8 passes 2.3e-3 for Adam(0.5,0.5) against 1.0e-2 for SAGA-Muon; after 12 passes 2.0e-4 against
3.1e-4), tie at 16 passes (2.5e-5 against 2.2e-5), then fall behind (after 30 passes 5.6e-8 against 7.6e-9) and stall
near 1e-9 at 65 passes, where SAGA-Muon reaches the rounding level. They are cheaper per update than SAGA-Muon (about
300 against 390 us on one thread), so Adam(0.5,0.5) reaches 1e-6 in about the same or slightly less loop time; the
difference is within the timing noise of a 3-pass measurement and is not claimed.

N3-3 (published or natural Adam variants that fail here). AdamSAGA (constant lr, eps = 1e-8) has a floor: best
constant lr 0.002 reaches 1e-3 after 13 passes and ends at 5.0e-4 (never 1e-4), consistent with the lr^2 floor of
H7 (i). Adam with v from the raw minibatch gradient (as specified, bias corrections) diverges for every lr >= 2.5e-4
(4-pass coarse scan; v = 0 on pixels absent from the first batches while m != 0) and makes no useful progress at the
stable steps (final gap 0.13-0.34). With v initialised from the initial table (variant rawv0, added by N3) it is stable:
29 passes to 1e-6 when oracle-tuned (cooldown), 1/5 seeds reach 1e-6 with a constant step; H7 (ii)'s "SAGA in a fixed
diagonal metric" behaviour is therefore not competitive here.

N3-4 (diagonal metrics). Constant-step SAGA in the diagonal metric of the Hessian or of the squared per-sample gradients
(table-based, refreshed once per pass) reaches 1e-6 after 37-41 passes (best: squared gradients, p = 1/2,
delta -> 0: 37), against 58 for SAGA and 22 for SAGA-Muon. Fixed-length sign or Adam steps in the coordinates scaled
by (D_H + delta)^(1/2) are worse than the unscaled ones (oracle: 39 and 33 passes).

N3-5 (covariance metric and the whitened coordinatewise steps). See Section 4 and the update below.

## 6. Caveats, deviations from the brief, what was not run

- Added while the runs went on (each choice is in `GROUPS` / `REFINE` of the script, with its reason): delta axes
  extended and families rerun in full when a selection sat at a delta edge (D -> D2 for the diagonal metrics; C -> C2
  -> C3 -> C4 for cov-SAGA, whose best step grows like delta: C4 scales the coarse scan with delta); the initialised
  raw-v variant (rawv0); the post hoc scan beta1 = beta2 in {0.3, 0.7, 0.8, 0.95} (group G); the controls cov-Muon
  (polar step in the same whitened coordinates) and cov-Adam at delta = 0.4 and 6.4 (groups H, H2); a refinement round
  (group R) that adds lr x 2^(+-1/2) at every q around the selected and oracle values of the seven leading families and
  re-applies both selection rules, after C4 showed that a second ratio-2 offset moved cov-SAGA from 22 to 19 passes.
  Groups C and C3 were cancelled (C superseded by C2; C3 re-selected C2's configuration, so its stage 2 would have
  repeated C2's runs exactly); `merge` keeps the tuning record of the last group for each family and the
  confirmation runs of the last group that confirmed it, and prints a note for every replacement.
- Tuning budgets are not equal: SAGA 10 configurations; cooled families 30-50 (+ coarse scan of 9 short runs);
  diagonal metrics 32-40; cov-SAGA about 230 over C2, C3, C4, R (several delta axes). Unequal budgets favour the
  methods tuned more (cov-SAGA, the R families); with ratio-2 grids the 16-pass gap of a constant-step method near
  its stability edge changes by a factor of 3 between neighbouring values (cov-SAGA: 6.9e-6 at lr 8.19, 2.07e-5 at
  10.24, 2.7e-3 at 16.4), so differences of 1 pass at 1e-6 are at the resolution of the grids as well as of the
  checkpoints.
- The delta of the whitened and scaled coordinatewise steps is inherited from the constant-step selection (1.6 and
  1e-6), not tuned for them (H2 checks two other values for cov-Adam). q is not extended beyond the brief's grid.
- Passes count component gradients only. The cov methods use Sigma = X^T X / n and its eigendecomposition, computed
  once from the full data and not counted (time in `setup_cost` of the JSON); their dense steps cost two
  (cov-sign, cov-Adam, cov-Muon) or one (cov-SAGA) 10 x 784 by 784 x 784 products per update (time per update in the
  table). A low-rank-plus-identity form of (Sigma + delta I)^(-1/2) would be cheaper (eigenvalue counts in
  `setup_cost`) but was not implemented or timed.
- Selection on two tuning seeds, confirmation on five; the per-seed spread of the passes to 1e-6 is at most two passes
  for every confirmed row. Timings: one process, one thread, 3 passes, one node; not repeated.
- Not run: other datasets, lambda or batch sizes; sampling by permutation (finding M7 of the paper); momentum on
  SAGA-Muon; finer q grids; the brief's "(6)" with Adam(beta, beta) in whitened coordinates.
