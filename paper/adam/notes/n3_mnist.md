# N3: table-fed coordinatewise steps against SAGA and SAGA-Muon on ridge softmax MNIST

Status: NUMERICAL, reviewed once (agent N3, 22 Dec 2026, 19:10-20:45 CET; replaces an agent interrupted on 21 Dec
whose unrun script was completed here; contradiction phase the same evening: one referee report, eight findings, all
judged valid or partly valid and applied, see the last section). No statement is proved; every finding is numerical
(one dataset, one lambda, one batch size), and two explanations are labelled heuristic. Corrections of the review: the
"stall near 1e-9" of Adam(beta, beta) is a property of the selected cooldown, not of the method (refuted as a floor);
certified-level counts, tuning budgets, the time factor of the whitened steps and the scope of N3-3 / N3-4 corrected;
the ranking cov-Adam 18 < cov-SAGA 19 < SAGA-Muon 21 survives an equal-budget check (15 configurations per method).
Every number below is printed by `python3 adam/experiments/n3_mnist.py report`, read from `adam/results/n3_mnist.json`,
or (marked "equal-budget check" / "referee's check") printed by `python3 adam/checks/n3_review.py` (subcommands `json`,
`spectra`, `grid --part 1|2`; cluster logs `adam/results/logs/n3rev-grid1.log`, `adam/results/logs/n3rev-grid2.log`).

Files: script `adam/experiments/n3_mnist.py` (self-contained, numpy/scipy only), results `adam/results/n3_mnist.json`
(merged; per-run checkpoints of every confirmation run, per-configuration summaries of every tuning run, the job logs),
this record.

RESULTS in one line: no table-fed coordinatewise step beats SAGA-Muon (21 passes to 1e-6 after re-tuning; paper 23) in
pixel coordinates (best: Adam(beta, beta), 23); in covariance-whitened coordinates Adam reaches 1e-6 in 18 passes,
but constant-step SAGA in the same metric takes 19 and the polar step 19-20: whitening carries most of the gain (the
order 18 < 19 < 21 survives equal tuning budgets), and the dense whitened steps take 1.45 (cov-SAGA) to 2.8 (cov-Muon)
times SAGA-Muon's loop time to 1e-6, 2.4 for cov-Adam (one timing each; Section 5, N3-5).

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
- Grids (initial grids written before the runs; everything added later is listed in Section 6). SAGA: {0.5, 0.6, 0.7, 0.85, 1, 1.25, 1.5, 1.75, 2, 2.4} (10 values). SAGA-Muon:
  lr_0 in {0.005, 0.01, ..., 0.16} (ratio 2) x q in {0.5, 0.65, 0.75, 0.85, 0.95} (30). Other methods: a coarse scan
  (9 values of ratio 4, 4 passes, seed 0, q = 0.85 if cooled; per delta) centres a ratio-2 grid: 6 lr_0 x the same 5 q
  (30) for cooled methods, 8 lr per delta for constant-step ones. For every method the lr axis is extended by two
  ratio-2 values (all q) while the 16-pass choice or the oracle choice sits at an lr edge (at most two rounds).
  delta grids: diag {1e-4, 1e-3, 1e-2}, cov {2e-4, 1e-3, 5e-3, 2.5e-2}; when a selection sat at a delta edge the delta
  axis was extended and the family rerun in full (groups D2, C2, C3, C4, see Section 6); q is not extended (the
  brief's grid).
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

```
method                             configuration                                         1e-3        1e-4        1e-6     final  us/upd     edge
SAGA                               {"lr": 1.25}                                    14.0 (5/5)  27.0 (5/5)  58.0 (5/5)   3.8e-07     333        -
SAGA [paper rule]                  {"lr": 1.25}                                    14.0 (5/5)  27.0 (5/5)  58.0 (5/5)   3.8e-07     333        -
SAGA-Muon [paper rule]             {"lr": 0.04, "q": 0.85}                         11.0 (5/5)  14.0 (5/5)  23.0 (5/5)   8.2e-13     543        -
SAGA-Muon                          {"lr": 0.22627416997969524, "q": 0.75}          11.0 (5/5)  14.0 (5/5)  21.0 (5/5)   2.7e-14     551        -
cov-SAGA                           {"lr": 8.192, "delta": 1.6}                      9.0 (5/5)  13.0 (5/5)  19.0 (5/5)  -3.8e-14     891        -
cov-Muon                           {"lr": 0.05656854249492381, "q": 0.85, "delta": 1.6}  10.0 (5/5)  12.0 (5/5)  20.0 (5/5)   3.1e-13    1653        -
cov-Muon [oracle]                  {"lr": 0.04, "q": 0.85, "delta": 1.6}           10.0 (5/5)  13.0 (5/5)  19.0 (5/5)   1.4e-13    1654        -
cov-sign                           {"lr": 0.009050966799187809, "q": 0.75, "delta": 1.6}  10.0 (5/5)  12.0 (5/5)  19.0 (5/5)  -3.8e-14    1479        -
cov-Adam(0.9,0.99)                 {"lr": 0.0128, "q": 0.75, "delta": 1.6}          8.0 (5/5)  12.0 (5/5)  18.0 (5/5)  -3.8e-14    1533        -
cov-Adam(0.9,0.99) d=0.4           {"lr": 0.0256, "q": 0.65, "delta": 0.4}          8.0 (5/5)  11.0 (5/5)  17.0 (5/5)   1.7e-08    1535        -
cov-Adam(0.9,0.99) d=6.4           {"lr": 0.0256, "q": 0.75, "delta": 6.4}          9.0 (5/5)  12.0 (5/5)  20.0 (5/5)   1.2e-14    1535        -
Adam(0.5,0.5)                      {"lr": 0.011313708498984762, "q": 0.75}          9.0 (5/5)  14.0 (5/5)  24.0 (5/5)   7.4e-09     430        -
Adam(0.5,0.5) [oracle]             {"lr": 0.016, "q": 0.75}                        10.0 (5/5)  14.0 (5/5)  23.0 (5/5)   8.9e-10     422        -
Adam(0.7,0.7)                      {"lr": 0.016, "q": 0.75}                        10.0 (5/5)  14.0 (5/5)  23.0 (5/5)   8.9e-10     424        -
Adam(0.8,0.8)                      {"lr": 0.016, "q": 0.75}                        10.0 (5/5)  14.0 (5/5)  23.0 (5/5)   1.5e-09     426        -
Adam(0.9,0.9)                      {"lr": 0.016, "q": 0.75}                        10.0 (5/5)  14.0 (5/5)  24.0 (5/5)   3.8e-09     423        -
Adam(0.9,0.9) [oracle]             {"lr": 0.022627416997969524, "q": 0.75}         10.0 (5/5)  14.0 (5/5)  24.0 (5/5)   4.9e-10     422        -
Adam(0.3,0.3)                      {"lr": 0.016, "q": 0.75}                        10.0 (5/5)  14.0 (5/5)  24.0 (5/5)     3e-09     437        -
Adam(0.95,0.95)                    {"lr": 0.016, "q": 0.75}                        10.0 (5/5)  14.0 (5/5)  25.0 (5/5)   7.2e-09     422        -
Adam(0.95,0.95) [oracle]           {"lr": 0.032, "q": 0.75}                        11.0 (5/5)  15.0 (5/5)  24.0 (5/5)   2.3e-10     423        -
Adam(0.9,0.99)                     {"lr": 0.016, "q": 0.75}                        10.0 (5/5)  14.0 (5/5)  26.0 (5/5)   2.8e-08     423        -
Adam(0.9,0.99) [oracle]            {"lr": 0.032, "q": 0.75}                        11.0 (5/5)  15.0 (5/5)  25.0 (5/5)   6.7e-10     422        -
Adam(0.9,0.999)                    {"lr": 0.016, "q": 0.85}                        10.0 (5/5)  15.0 (5/5)  32.0 (5/5)   1.2e-11     422        -
Adam(0,0.9)                        {"lr": 0.016, "q": 0.75}                        10.0 (5/5)  15.0 (5/5)  30.0 (5/5)   1.8e-07     424        -
Adam(0,0.9) [oracle]               {"lr": 0.032, "q": 0.75}                        12.0 (5/5)  16.0 (5/5)  28.0 (5/5)   3.1e-08     422        -
SAGA-sign                          {"lr": 0.008, "q": 0.75}                        11.0 (5/5)  17.0 (5/5)     - (0/5)   3.1e-06     365        -
SAGA-sign [oracle]                 {"lr": 0.004, "q": 0.85}                        11.0 (5/5)  17.0 (5/5)  34.0 (5/5)   1.8e-09     365        -
AdamSAGA                           {"lr": 0.002}                                   13.0 (5/5)     - (0/5)     - (0/5)    0.0005     405        -
Adam-rawv0-cool                    {"lr": 0.064, "q": 0.85}                        12.0 (5/5)  15.0 (5/5)     - (0/5)   8.3e-06     506        -
Adam-rawv0-cool [oracle]           {"lr": 0.032, "q": 0.95}                        15.0 (5/5)  21.0 (5/5)  29.0 (5/5)   3.2e-09     506        q
Adam-rawv0-const                   {"lr": 0.016}                                   11.0 (5/5)  20.0 (5/5)  53.0 (1/5)     2e-06     505        -
Adam-rawv-cool                     {"lr": 3.125e-05, "q": 0.95}                       - (0/5)     - (0/5)     - (0/5)      0.34     515        q
Adam-rawv-const                    {"lr": 1.5625e-05}                                 - (0/5)     - (0/5)     - (0/5)      0.13     514        -
diagG-SAGA-p0.5                    {"lr": 0.08, "delta": 1e-06}                    10.0 (5/5)  17.0 (5/5)  37.0 (5/5)   4.1e-09     539    delta
diagG-SAGA-p1                      {"lr": 0.02, "delta": 0.01}                     11.0 (5/5)  20.0 (5/5)  40.0 (5/5)   5.3e-09     535        -
diagH-SAGA-p0.5                    {"lr": 0.08, "delta": 1e-06}                    10.0 (5/5)  18.0 (5/5)  41.0 (5/5)   1.7e-08     550    delta
diagH-SAGA-p1                      {"lr": 0.02, "delta": 0.01}                     11.0 (5/5)  20.0 (5/5)  41.0 (5/5)   8.2e-09     549        -
diagH-sign                         {"lr": 0.0008, "q": 0.75, "delta": 1e-06}       11.0 (5/5)  18.0 (5/5)     - (0/5)   6.3e-06     561        -
diagH-sign [oracle]                {"lr": 0.0004, "q": 0.85, "delta": 1e-06}       12.0 (5/5)  20.0 (5/5)  39.0 (5/5)     2e-08     560        -
diagH-Adam(0.9,0.99)               {"lr": 0.0032, "q": 0.65, "delta": 1e-06}       11.0 (5/5)  17.0 (5/5)     - (0/5)   3.4e-05     619        -
diagH-Adam(0.9,0.99) [oracle]      {"lr": 0.0032, "q": 0.75, "delta": 1e-06}       14.0 (5/5)  19.0 (5/5)  33.0 (5/5)   2.2e-07     617        -
```

Per-seed spread (passes to 1e-6 on the five seeds, from `adam/results/n3_mnist.json`): at most 2 passes for every
method; e.g. SAGA 58-59, SAGA-Muon (paper rule) 23 on all five; the passes are quantized to whole passes after pass 8.

Full-batch L-BFGS (scipy, same objective, from W_0 = 0; one function+gradient evaluation = one pass): see
`reference.lbfgs` in the JSON (best gap 6.6e-3 after 65 evaluations; Section 5).

## 5. Findings (status: numerical; one dataset, one lambda, one batch size, 5 confirmation seeds)

N3-1 (validation, and a stronger SAGA-Muon). The re-implementation reproduces the paper's MNIST numbers: SAGA at step
1.25 reaches 1e-3 / 1e-4 / 1e-6 after 14 / 27 / 58 passes (per seed 58-59) and ends at 3.8e-7; SAGA-Muon with the
paper's rule (lr_0 = 0.04, q = 0.85) after 11 / 14 / 23 passes (23 on all five seeds) and ends at 8.2e-13 (paper:
14 / 27 / 58, 3.8e-7 and 11 / 14 / 23, about 7.6e-13). With a finer grid (ratio 2, extended, then refined by
2^(1/2): 50 configurations) SAGA-Muon selects lr_0 = 0.226, q = 0.75 by both rules: 11 / 14 / 21 passes (per seed
21-22), certified-error level (1.34e-11) at 45 passes on all five seeds (paper rule: 57-58). Its passes to 1e-6 on
the tuning seeds are 21-22 for every lr_0 in [0.16, 0.45] at q = 0.75, so this baseline is flat in lr_0 over a factor
3. It is the baseline used below ("SAGA-Muon: 21"). Equal-budget check (15 configurations, lr ratio 2^(1/2) around
0.226 x q in {0.7, 0.75, 0.8}, 7 seeds): both selection rules pick the same configuration, per seed 22, 21, 21, 21, 21.

N3-2 (coordinatewise steps in the raw pixel coordinates: no gain over SAGA-Muon in passes). Every table-fed
coordinatewise design reaches 1e-6 later than SAGA-Muon (21): Adam(beta, beta) with eps = 0 and the cooldown is the
best family, 23 passes for beta in {0.7, 0.8} and for beta = 0.5 oracle-tuned (24 with its 16-pass selection after the
refinement), 24 for beta in {0.3, 0.9}, 24-25 for 0.95 (0.3, 0.7, 0.8, 0.95 were added post hoc, after 0.5 and 0.9
led); Adam(0.9,0.99) 26 (oracle 25), Adam(0,0.9) 30 (oracle 28), Adam(0.9,0.999) 32, sign 34 (oracle; its 16-pass
selection never reaches 1e-6). Per seed, Adam(0.7,0.7) takes 23 passes on all five seeds and SAGA-Muon 21-22.
They lead early (median gap after 8 passes 2.0e-3 for Adam(0.7,0.7) against 1.0e-2 for SAGA-Muon; after 12 passes
1.7e-4 against 3.4e-4), tie at 16 passes (2.5e-5 against 1.9e-5), then fall behind: with the configuration selected
for 1e-6 (lr_0 = 0.016, q = 0.75) Adam(0.7,0.7) ends at 0.4-1.0e-9 after 65 passes (median 3.2e-9 at 40 passes),
where SAGA-Muon reaches the rounding level. This is the cooldown freezing the iterate (lr_t = 2.1e-7 at pass 40), not a
floor of the method and not rounding: referee's check, seed 10, 65 passes, no early stop: (0.016, 0.75) reproduces
23 passes and a final 9.7e-10; (0.016, 0.85) reaches 1e-6 at 35 passes and ends at 3.5e-11; (0.004, 0.85) reaches 1e-6
at 26 passes and the certified level 1.34e-11 at 60 passes, final 1.5e-12 (one seed; SAGA-Muon: 45 passes to the
certified level). So a slower cooldown trades about 3 passes to 1e-6 for depth. (An earlier version claimed that
Adam(beta, beta) "stalls near 1e-9"; refuted by these runs.) Equal-budget check for Adam(0.7,0.7) (15 configurations,
lr ratio 2^(1/2) x q in {0.7, 0.75, 0.8}, 7 seeds): the passes-to-1e-6 rule picks (0.016, 0.75), 23 on all seeds;
the 16-pass rule picks (0.032, 0.7), 25; paired by seed Adam(0.7,0.7) minus SAGA-Muon = +1, +2, +2, +2, +2 in the
stored confirmation runs. In loop time they are cheaper: 424 against 551 us per
update on the same node, so Adam(0.7,0.7) reaches 1e-6 after 4.4 s of loop time against 5.2 s for SAGA-Muon (-15 %;
one 3-pass timing per method, objective evaluations excluded; not repeated; the referee's local re-measurement on a
loaded machine gives a per-update ratio 0.68 instead of 0.77; read it as "comparable or slightly faster in time to
1e-6, slower in passes").

N3-3 (published or natural Adam variants that fail here). AdamSAGA (constant lr, eps = 1e-8): the 16-pass choice
lr = 0.002 reaches 1e-3 after 13 passes and ends at 4.3e-4 to 6.2e-4 after 65 passes (median 5.0e-4; never 1e-4 on
the five seeds), above its own 16-pass median 2.3e-4, i.e. it fluctuates around a level. Scope: only lr = 0.002 was run
beyond 16 passes; smaller constant steps (lr = 0.001: 6.5e-4 at 16 passes, still descending) were not run to 65 passes,
and the dependence of that level on lr (the lr^2 floor of H7 (i)) was not measured, so this is no evidence for or
against the lr^2 law. Adam with v
from the raw minibatch gradient (as specified, bias corrections) diverges for every lr >= 2.5e-4 in the 4-pass coarse
scan (v = 0 on pixels absent from the first batches while m != 0: about a quarter of the 717 active pixels are absent
from the first batch and about 120 after five batches, counted by the referee and by the editor; a property of the
algorithm as specified, not a bug) and makes no useful progress at the stable steps
(final gap 0.13-0.34). With v initialised from the initial table (variant rawv0, added by N3) it is stable: 29 passes
to 1e-6 when oracle-tuned (cooldown; this configuration sits at the edge q = 0.95 of the q grid and every smaller q
fails to reach 1e-6, so 29 is only what this grid gives); with a constant step 1/5 seeds reach 1e-6 (53 passes). The "SAGA in a fixed
diagonal metric" regime of H7 (ii) is therefore not competitive here.

N3-4 (diagonal metrics). Constant-step SAGA in the diagonal metric of the Hessian or of the mean squared per-sample
gradients (from the table, refreshed once per pass) reaches 1e-6 after 37-41 passes (best: squared gradients,
p = 1/2, delta -> 0, 37 on all seeds), against 58 for SAGA and 21 for SAGA-Muon; for p = 1/2 the selected delta is the
smallest of the grid (1e-6; delta <= 1e-4 changes the 16-pass gap by less than 10 %), for p = 1 it is interior.
At the delta = 1e-6 inherited from diagH-SAGA-p0.5 (not tuned for them; it scales rarely active pixels about 100 times
against about 4.5 for central ones), fixed-length sign or Adam steps in the coordinates scaled by (D_H + delta)^(1/2)
are worse than the unscaled ones (oracle: 39 and 33 passes); other delta were not tried for these steps.
Why the diagonal metrics lag (status: the spectra are numerical, the explanation heuristic). The harness was checked
line by line by the referee and a stored diagG-SAGA-p0.5 run reruns identically (37 passes); the delta sweep
1e-6 to 1e-4 changes its 16-pass gap by 6 %. Pixels are strongly correlated: the top eigenvector of Sigma = X^T X/n
has cosine 0.9992 with the mean image, and after the diagonal scaling D^(-1/2) (Sigma + delta I) D^(-1/2) on the 717
active pixels (D its diagonal) the spectrum is still 134 (top) / 25 (second) / 0.011 (bottom) at delta = 1e-4,
condition number 1.2e4: diagonal scaling lowers the condition number of Sigma + 1e-4 I from 3.8e5 to 1.2e4 only, where
exact whitening gives 1 (at delta = 1.6 it leaves it at 26.5 against 24.8 unscaled; `n3_review.py spectra`). The theory note
T4 and the screening N2 (diagonal level with covariance on axis-aligned problems, as summarised by the orchestrator;
not read by the editor) are therefore not contradicted: MNIST is not axis-aligned. Not shown: that the softmax Hessian (not only Sigma) behaves the same way.

N3-5 (the covariance metric is the strong competitor, and whitening, not the coordinatewise map, carries the gain).
- cov-SAGA, constant step: the selected damping is delta = 1.6 (interior of {2e-4, ..., 102.4}; the paper's damping
  2e-4 and every delta <= 0.1 give 16-pass gaps >= 1.4e-4 at their best step), lr = 8.19: 9 / 13 / 19 passes
  (per seed 19-20), certified level at 39-40 passes. It beats SAGA-Muon by 2 passes at 1e-6 (-10 %; paired by seed
  -2, -2, -1, -2, -2) and by 5-6 passes at the certified level (39-40 against 45). With the first ratio-2 grid
  (lr 10.24 selected) it took 22 passes: this result depends on the grid offset (Section 6); on a 2^(1/4) lr grid at
  delta = 1.6 (equal-budget check) both rules pick 8.19 again (neighbours 6.89: 20, 9.74: 21). Sigma = X^T X/n
  (uncentred) has one dominant eigenvalue (38.1, the direction of the mean image: cosine 0.9992, `n3_review.py
  spectra`; next 4.4, trace 87.8, 7 eigenvalues above 1.6, 52 above 0.16): delta = 1.6 mostly damps a few top
  directions.
- In the same whitened coordinates (delta = 1.6, inherited from cov-SAGA): cov-sign 10 / 12 / 19 (per seed 19 on all
  five), cov-Adam(0.9,0.99) 8 / 12 / 18 (per seed 18-19), cov-Muon (polar step) 10 / 12 / 20 with its 16-pass
  selection and 10 / 13 / 19 oracle-tuned (per seed 19-20). Certified level: 37 on all seeds (cov-sign), 37-38
  (cov-Adam), 52-53 (cov-Muon oracle). Post hoc delta for cov-Adam: 17 passes at delta = 0.4 (per seed 17-19; with its q = 0.65 it ends at
  2e-9 to 4e-8) and 20 at delta = 6.4.
- So the only coordinatewise design that beats both SAGA-Muon (21) and cov-SAGA (19) in passes is Adam in the
  whitened coordinates: by 3 passes (-14 %) over SAGA-Muon and 1 pass (-5 %) over cov-SAGA at 1e-6 (2 passes at
  delta = 0.4, chosen post hoc), with no overlap of the per-seed values against SAGA-Muon (18-19 vs 21-22) and
  overlap against cov-SAGA (18-19 vs 19-20). The 1-pass margin over cov-SAGA is at the resolution of the checkpoints
  and of the grids; the 2-3 pass margin of all whitened steps over SAGA-Muon is the robust part, and cov-SAGA,
  cov-sign, cov-Muon and cov-Adam are within 2 passes of each other: the map matters little once the features are
  whitened, the whitening does. Paired by seed in the stored runs, cov-Adam minus cov-SAGA = -1, -1, -2, 0, -1 and
  cov-Adam minus SAGA-Muon = -3, -3, -3, -2, -3.
- Equal-budget check (referee, 22 Dec; `n3_review.py grid`, 420 + 325 runs on the cluster): 15 configurations
  per method on the same grid structure (lr ratio 2^(1/4) for constant steps; lr ratio 2^(1/2) x q in {0.7, 0.75, 0.8}
  for cooled steps; delta = 1.6 for every whitened step), each configuration on the 7 seeds 0, 1, 10-14, both
  selection rules. Passes to 1e-6, median (per seed 10-14): cov-Adam 18 (19, 18, 18, 18, 18; lr_0 0.0256, q 0.7),
  cov-SAGA 19 (20, 19, 20, 19, 19), cov-sign 19 (19 on all), cov-Muon 19 (19, 18, 20, 19, 18), SAGA-Muon 21 (22, 21,
  21, 21, 21), Adam(0.7,0.7) 23 (oracle rule; 25 with the 16-pass rule), SAGA 58. Paired, cov-Adam minus cov-SAGA =
  -1, -1, -2, -1, -1 and cov-Adam minus SAGA-Muon = -3 on all five seeds. The two selection rules pick the same
  configuration for six of the seven families (not for pixel Adam), so the 16-pass rule does not visibly favour or
  penalize the cooled methods here (on these local grids only; in the full grids the 16-pass rule picks, for
  SAGA-sign, diagH-sign, diagH-Adam and Adam-rawv0-cool, configurations that never reach 1e-6, see the table).
  Limits: every grid is centred on the configuration already selected by the unequal tuning (the lr / lr_0 of the
  table rows; delta = 1.6), so this is an equal local budget around the incumbents, not an equal search from scratch;
  delta = 1.6 was selected with cov-SAGA's larger budget and not re-tuned; cov-Adam's best configuration sits at the
  top of its lr axis and the lowest q (it could do slightly better), cov-Muon's (0.08, 0.8) at the lowest lr and the
  highest q of its grid; one dataset.
- Cost. The dense whitened steps cost 1.5-1.7 ms per update (cov-SAGA 0.89 ms) against 0.55 ms for SAGA-Muon on
  the same node (merge node, one thread; loop time = (passes - 1) n/b updates x time per update): loop time to 1e-6
  is 12.2 s for cov-Adam, 12.5 s for cov-sign, 14.0-14.7 s for cov-Muon, 7.5 s for cov-SAGA, 5.2 s for SAGA-Muon
  and 4.4 s for Adam(0.7,0.7). Sigma and its eigendecomposition took 0.61 s + 0.06 s once (about 4.3 passes of SAGA
  loop time), not counted in passes. Ratios of loop time to 1e-6 against SAGA-Muon: 2.35 (cov-Adam), 2.4 (cov-sign),
  2.7-2.8 (cov-Muon), 1.45 (cov-SAGA), 0.85 (Adam(0.7,0.7)); one timing each (the referee's local re-measurement on a
  loaded machine gives per-update ratios 1.61, 2.48, 2.60 for cov-SAGA, cov-Adam, cov-Muon against the note's 1.62,
  2.78, 3.00: the factors are uncertain by about 15 %, the ordering is not). In time, with this implementation, no
  whitened method beats SAGA-Muon; a
  low-rank-plus-identity whitening (about 50 directions) would cut the per-update cost but was not implemented.

Full-batch L-BFGS (scipy, same objective, W_0 = 0, one function-gradient evaluation = one pass): best gap 5.9e-2
after 20 evaluations, 1.9e-2 after 40, 6.6e-3 after 65 (7.1 s); every table method above is far ahead per pass.

Algorithmic consequence for the study. On this benchmark the gain available to a coordinatewise (Adam-type) step fed
by the SAGA table is small and comes from the geometry it is applied in: in pixel coordinates Adam is 2 passes behind
SAGA-Muon at 1e-6 (and, with the cooldown chosen for 1e-6, freezes near 1e-9; a slower cooldown reaches the
certified level later than SAGA-Muon), in whitened coordinates every map (Euclidean, polar, sign, Adam) reaches 1e-6
in 17-20 passes. A claim that "table-fed Adam beats SAGA-Muon" would rest mostly on the whitening, which SAGA itself
exploits almost as well with a constant step (1 pass, about 5 %, behind cov-Adam at 1e-6: 1-2 passes on every paired
seed under equal budgets, 0-2 in the stored runs).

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
  diagonal metrics 40-48 distinct configurations over D and D2 (32-40 in the final record; diagH-sign and diagH-Adam
  80); cov-SAGA 114 distinct configurations, about 170 evaluations (C3 re-ran the 56 of C2) over C2, C3, C4, R
  (several delta axes; its final record holds the 34 of C4 and R). Counts from `n3_review.py json`. The equal-budget
  check of Section 5 (N3-5) removes this caveat for the seven leading families at delta = 1.6, locally only (its grids
  are centred on the configurations found by the unequal tuning). Unequal budgets favour the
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
- Grid edges: the harness (`edge_extension`) extends the lr axis only when the family's selected or oracle
  configuration sits at an lr edge, not row by row in (q, delta). Rows whose best value sits at their own lr edge are
  not extended: cov-Muon at q = 0.75 (best at the top value 0.16; the referee's extension to 0.226 and 0.32 gives 19,
  no change); the referee also names SAGA-sign at q = 0.75, which the editor could not confirm (its 16-pass best at
  q = 0.75 is the interior value 0.008). The Adam-rawv0-cool oracle sits at the q edge 0.95 (flagged in the table).
  The literature note `paper/adam/notes/lit_matrix_family_sota.md` (Part B) asks for lr ratio 2^(1/4) for every method;
  N3 used ratio 2 refined to 2^(1/2), and only the seven families of the equal-budget check were run on such a grid.
- Selection on two tuning seeds, confirmation on five; the per-seed spread of the passes to 1e-6 is at most two passes
  for every confirmed row. Timings: one process, one thread, 3 passes, one node; not repeated.
- Not run: other datasets, lambda or batch sizes; sampling by permutation (finding M7 of the paper); momentum on
  SAGA-Muon; finer q grids (beyond the q in {0.7, 0.75, 0.8} of the equal-budget check); the brief's "(6)" with
  Adam(beta, beta) in whitened coordinates; delta re-tuned for the whitened and scaled coordinatewise steps.

## 7. Reproduction and compute

Commands (repository root; the jobs ran through `python3 adam/tools/cluster.py submit -c 28 ...`, one node each, one
BLAS thread per worker): `python3 adam/experiments/n3_mnist.py ref` (L-BFGS reference, 693 iterations, 2 min),
`... smoke --compare --passes 4` (validation 1), `... job --group G` for G = A, B, C, D, E, then C2, D2, C3, G, C4,
H, H2 (C and C3 cancelled after stage 1, see Section 6), `... refine` (group R), `... merge`, `... report`.
Every run is deterministic given its seed (the paper's batch stream); a confirmation row is rerun by
`run(family, cfg, seed, 65)` in the script. Group files and the reference cache were deleted after the merge (the
merged JSON keeps every tuning record, including the replaced ones under `earlier_records`, every confirmation
trajectory, and the job logs under `groups`).

Compute: 13 jobs of 28 cores (2.2 h of wall time in total, 61 core-hours allocated; the pools idled during the tails
of each tuning round) plus 5 short jobs of 2-8 cores (reference, pipeline test, three merges; 0.4 core-hours); local checks under 2 minutes each.

## 8. Review log (contradiction phase, 22 Dec 2026)

Referees: one report received (lens "review"; harness read line by line, validation 1 rerun, six stored confirmation
runs rerun on the cluster with |dF| <= 8.9e-14 at all 72 checkpoints, equal-budget grids, stall test, spectra,
timings). No other referee report reached the editor; if other lenses were launched, they died before answering. The
editor checked each finding against `adam/results/n3_mnist.json` (via `n3_review.py json`), the referee's cluster
logs, `n3_review.py spectra` (rerun locally), the code of `edge_extension`, and a one-off count of pixels absent from
the first batches (temporary script, not kept).

- R1 (Adam(beta, beta) "stalls near 1e-9"): valid. The four stall runs in `n3rev-grid2.log` show the level is set by
  the cooldown q = 0.75 (lr_t = 2.1e-7 at pass 40); q = 0.85 reaches 3.5e-11 and 1.5e-12. Claim removed from N3-2 and
  from the algorithmic consequence, one-line trace kept.
- R2 (certified-level counts): valid. JSON: SAGA-Muon 45 on all seeds, cov-sign 37 on all seeds, cov-SAGA 39-40, so
  margin 5-6. Corrected in N3-1 and N3-5.
- R3 (cov-SAGA "about 170 configurations"): valid. 114 distinct, about 170 evaluated; diagonal metrics 40-48 distinct.
  Corrected in Section 6.
- R4 (AdamSAGA floor, "consistent with the lr^2 floor"): valid. Only lr = 0.002 ran past 16 passes; final 4.3e-4 to
  6.2e-4. N3-3 scoped to lr = 0.002; the link to the lr^2 law dropped.
- R5 (scaled sign / Adam steps worse than unscaled): valid. delta = 1e-6 inherited, never tuned for these steps. Scope
  added in N3-4.
- R6 (grid-edge rule per family, not per row): partly valid. The rule in `edge_extension` is as described and
  cov-Muon's q = 0.75 row ends at its top lr (extension by the referee: no change); the rawv0 oracle at the q edge is
  now stated in N3-3. The SAGA-sign example was not confirmed (16-pass best at q = 0.75 is interior). Caveat added in
  Section 6; no number changes.
- R7 (factor 2.4 for all whitened steps): valid. 2.35 / 2.4 / 2.7-2.8 / 1.45 from the note's own loop times. RESULTS
  line and N3-5 cost corrected; the referee's re-measurement quoted as an uncertainty.
- R8 ("SAGA exploits the whitening equally well"): valid. cov-Adam is ahead of cov-SAGA on 4 of 5 paired seeds (stored
  runs) and on 5 of 5 under equal budgets. Replaced by "almost as well (1 pass, about 5 %)".
- Orchestrator's questions (a)-(f): (a) no harness bug found by the referee; the diagonal-metric lag is attributed
  (heuristic, with measured spectra) to pixel correlations, the raw-v divergence to v = 0 on absent pixels, both added
  to N3-3 / N3-4; (b) equal budgets: order 18 < 19 < 21 survives (N3-5); (c) the two selection rules agree for six of
  seven families (N3-5); (d) see R1; (e) see R7; (f) the per-seed values, certified-level counts, paired differences,
  budgets, L-BFGS trace and setup costs were recomputed from the JSON (R2, R3 are the only discrepancies found).

Final check (22 Dec 2026, after the repair; `n3_review.py json` and `spectra` rerun locally, the two referee logs
read; every table row, per-seed value, certified-level count, paired difference, budget, loop time and ratio of the
note matches them). Edits, hypotheses added only, no status changed:
- N3-5, equal-budget check: added that its grids are centred on the configurations selected by the unequal tuning
  (equal local budget around the incumbents, not an equal search), that cov-Muon's choice sits at a corner of its grid,
  and that the agreement of the two selection rules holds on these local grids only (in the full grids the 16-pass
  rule picks never-converging configurations for four cooled families). Same scope added to Section 6.
Points recorded here, not changed in the body: (i) R6, SAGA-sign: in the passes-to-1e-6 metric its q = 0.75 row does
sit at its top lr edge 0.016 (median 37.5 passes on the tuning seeds, `n3_review.py json`), so the referee's example
holds in that metric (the oracle, 34 passes at q = 0.85, is interior); (ii) N3-4, "condition number 1.2e4, against
24.8 for the whitened metric at delta = 1.6": 24.8 is the condition number of Sigma + 1.6 I itself and 1.2e4 that of
the diagonally scaled Sigma + 1e-4 I, so the two numbers differ in delta and in the scaling; like for like
(`n3_review.py spectra`): at delta = 1e-4 diagonal scaling lowers the condition number from 3.8e5 to 1.2e4, at
delta = 1.6 it leaves it at 26.5 against 24.8, and exact whitening gives 1. The heuristic label of the explanation
stands. (Body corrected afterwards by the orchestrator with these like-for-like numbers.)

Still unreviewed: the L-BFGS reference (read from the JSON, not recomputed); delta re-tuned for the whitened maps
under equal budgets; cov-Adam beyond the top of its equal-budget lr axis; Adam(beta, beta) in whitened coordinates;
other datasets, lambda, batch sizes, permutation sampling; timings on an unloaded node with repetitions; the
cancelled groups C and C3; the softmax-Hessian (rather than Sigma) version of the diagonal-metric explanation; the
claims of T4 and N2 used in N3-4 (not read by the editor); the citation of AdamSAGA (Batardiere-Kwon,
arXiv:2307.12615), taken from `paper/adam/notes/lit_vr_adaptive.md` and not re-opened.
