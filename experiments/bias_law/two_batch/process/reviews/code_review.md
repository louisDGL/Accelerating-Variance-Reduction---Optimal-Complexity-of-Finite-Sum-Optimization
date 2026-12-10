# Code review of the two-batch study (independent reviewer, 2026-12-10, about 09:15-09:45 CET)

Files read (working tree): tb_lib.py (Dec 9 07:51), phaseA_mean_field.py (Dec 9 07:54), phaseB_dynamics.py
(Dec 10 08:55), phaseC_cooldown.py (Dec 9 08:03), phaseD_momentum.py (Dec 10 08:55), tb_slurm.py (Dec 10 09:02),
tb_pool.py (Dec 10 09:02), process/pool.sbatch; partly tb_merge.py (Dec 10 09:07: merge_direct, merge_bruns,
merge_cool, pooled_bias, chain_stats); analyze.py (Dec 9 08:05) only grepped. Reference: muon/theory_checks/
make_paper_figures.py. All checks below ran on one core with tiny sizes; nothing was written outside this file.

Phases (tb_slurm.py names) that a finding invalidates are given in **bold**.

## Findings

### 1. MUST FIX (code fixed at 09:10:52 by the orchestrating session, pools restarted 09:11; see "Status" below) — Bruns runs on the wrong instance (5 or 6) in every worker that ran a Bzeros shard of instance 5/6 first

Status at 09:12:18: tb_slurm.py now calls `PB.set_instance(4)` in `run_brun` (diff of 09:10:52), the four pools were
resubmitted (jobs 102-105, "stale claims removed" at 09:11:25-29), the Bruns shards of the old code are gone, and the
11 Bruns shards on disk at 09:12:18 (0050, 0072, 0074-0078, 0099-0102) all sit at W_LS(4) by the test below. What is
still worth doing: the assertion in `tb_merge.merge_bruns` and `r["inst"] = 4` in the result (cheap insurance, no
rerun). Bzeros2 (new at 09:10) uses instance 4 and reps 16-63, seeds [SEED + 4000, 1, b, rep]: disjoint from Bzeros.
(The times "09:20" below should read "about 09:08": the first check was run before the fix.)

- Where: tb_slurm.py:262-266 (`run_brun` never calls `PB.set_instance`), tb_slurm.py:253-259 (`run_bzero` calls
  `PB.set_instance(inst)` and never restores it), phaseB_dynamics.py:43-48 (`set_instance` rebinds module globals
  X, Y, W_LS, SIG, N, D, K that `run_task` reads at every step), tb_pool.py:382-398 (a worker is ONE long-lived
  process that runs shard after shard, so `phaseB_dynamics` is imported once and its globals persist across shards;
  the queue order is Bzeros then Bruns, tb_pool.py:365, and the last Bzeros shards of the plan are instances 5 and 6,
  tb_slurm.py:186-187).
- Evidence (the shards already on disk, 09:20): mean over chains of the last iterate at T = 240000, distance to
  W_LS of instances 4 / 5 / 6:
  ```
  0025 tibia    muon_b      b=16  4: 0.028  5: 3.403  6: 3.805   ok
  0026 vosges   muon_b      b=16  4: 0.028  5: 3.403  6: 3.805   ok
  0049 apophyse saga_euclid b=16  4: 3.414  5: 0.000  6: 5.383   INSTANCE 5
  0050 vosges   muon_b      b=8   4: 0.046  ...                  ok
  0051 vosges   muon_b      b=8   4: 0.042  ...                  ok
  0074 apophyse saga_euclid b=8   4: 3.414  5: 0.000  6: 5.383   INSTANCE 5
  0075 bugatti  muon_b      b=4   4: 3.419  5: 0.069  6: 5.405   INSTANCE 5
  0076 tibia    muon_b      b=4   4: 0.076  ...                  ok
  ```
  3 of the first 8 finished Bruns shards are on instance 5. About 98 Bruns shards were claimed at 09:20; a sizeable
  fraction are running on the wrong instance right now, and every restart that runs a Bzeros inst-5/6 shard before
  Bruns will repeat it. `tb_merge.merge_bruns` (tb_merge.py:248-268) assumes instance 4 for every shard and would
  mix them silently (the bias of such a shard comes out about 3.4 in distance, so the pooled mean is garbage).
- Not affected: Bzeros (always sets its instance; `gnorm`, `zero_task` and the root's start W_LS read the module
  globals at call time, so they use the right instance), Dmom (phaseD_momentum.py has its own module globals, fixed
  to instance 4, and imports nothing from phaseB), Ccool, all A phases. A shard is never half-and-half: the globals
  change only between tasks of a single-threaded process.
- Fix: in tb_slurm.py `run_brun`, call `PB.set_instance(4)` before `PB.run_task(t)` (and, for robustness, make
  `run_bzero` restore it: `try: ... finally: PB.set_instance(4)`); store the instance in the result
  (`r["inst"] = 4`, `r["W_LS"] = PB.W_LS.copy()`). The running pools have the old code in memory (tb_slurm is imported
  before the fork, phaseB at first use): stop the four pool jobs, apply the fix, delete the Bruns shards whose mean
  iterate is not near W_LS(4) (test: `norm(r["last"][-1].mean(0) - W_LS(4)) < 1` and `> 2` from W_LS(5), W_LS(6);
  the gap is 3.4 or more, unambiguous), remove their `.claim` dirs, and resubmit. Add the same distance test as an
  assertion in `tb_merge.merge_bruns`. **Rerun: Bruns, only the flagged shards** (the others are bit-for-bit what a
  rerun would give: seeds do not depend on the host).

### 2. SHOULD FIX — Phase C does not charge the initial full gradient of the SAGA table, but its docstring says it does

- Where: phaseC_cooldown.py:8-9 ("table filled at W_0 = 0 and charged one pass") vs phaseC_cooldown.py:66-72
  (`steps = round(passes * n / g)` for every method, and `rtab = prob.loss_residuals(W)` costs n gradients that
  are not subtracted). The lab's convention (muon/experiments/exp_M9_schedule.py:206: "initial full gradient of the
  SAGA table included (1 pass)") charges it.
- Effect: saga_muon and saga_euclid get 301 passes against 300 for Muon/R1/R2 (0.3 % more gradients); the cooldown
  exponent q^(t g / n) is also not shifted by the table pass. The effect on the final distance is small but it is in
  favour of the table methods, and the sentence will be wrong if copied into the report.
- Fix (either): (a) state in the report "the initial full gradient of the table is not charged (one extra pass for
  the table methods)" and correct the docstring: changes no number; or (b) for table methods use
  `steps = round((passes - 1) * n / g)`: **rerun Ccool for saga_muon and saga_euclid only** (360 + 180 tasks of
  the 6660; cheap). (a) is enough for a 2-page report.

### 3. SHOULD FIX — Phase C "final" is not the last iterate, and "at_pass" is mislabelled when n/g is not an integer

- Where: phaseC_cooldown.py:67-68, 104-111. `per_pass = round(n/g)` with n = 200: g = 16 -> 12 (12.5 rounded
  to even), g = 32 -> 6, g = 64 -> 3. Check run:
  ```
  g=8:  steps=7500 per_pass=25 records=300  last record at pass 300.00, at_pass[300] = pass 300, at_pass[100] = pass 100
  g=16: steps=3750 per_pass=12 records=312  last record at pass 299.52, at_pass[300] = pass 288, at_pass[100] = pass 96
  g=32: steps=1875 per_pass=6  records=312  last record at pass 299.52, at_pass[300] = pass 288, at_pass[100] = pass 96
  g=64: steps=938  per_pass=3  records=312  last record at pass 299.52, at_pass[300] = pass 288, at_pass[100] = pass 96
  ```
  So for every method except those with g = 8 (muon_b and the table methods at b = 8), "final" is the iterate
  after 299.5 passes (the last 0.5 pass of steps is not recorded) and `at_pass["300"]` is pass 288.
- Effect: "final" (what merge_cool ranks and the report quotes): at most half a pass of the cooldown missing, where
  lr is already lr0 q^299.5: negligible for q <= 0.95 (the run is frozen), small but not zero for q = 0.98, 0.99.
  `at_pass` is wrong by 4 % in passes; merge_cool does not use it (it keeps final and min), so no reported number
  depends on it today.
- Fix: after the loop, `final = sum((W - Ws)**2) / D0` (the true last iterate) and record by pass with
  `if int((t + 1) * g // n) > int(t * g // n)` (a record each time a pass boundary is crossed). Changes no number
  materially; if you want the exact statement "after 300 passes", **rerun Ccool** (2.7 core-hours). Otherwise
  write "after 300 passes (to within half a pass)" — or nothing, since the difference is below the seed spread.

### 4. SHOULD FIX (process) — tb_pool: claims of a dead node are never cleared, and a failed shard is never retried in the same incarnation

- Where: tb_pool.py:373-379 (`clear_stale` removes only claims holding this HOST's name), tb_pool.py:399-402 (a
  failed shard keeps its claim, so no other worker takes it).
- Effect: no shard is lost *silently* (`tb_slurm.py status` lists it as missing and merge reports
  `missing_shards`), and two workers cannot both run a shard to completion with different results (claim by
  atomic mkdir; `run` rechecks the file; `os.replace` is atomic; seeds do not depend on host or pid). But a shard
  claimed by a node that dies (or by ardennes, if it ever claimed one) stays claimed until someone removes the
  claim dir by hand, even if the pool is resubmitted on another node. A claim dir created but killed before the HOST
  file is written (tb_pool.py:391-394) is never cleared by anyone.
- Fix: add `--clear-all` (remove every `.claim` dir whose shard has no `.pkl`) to use when no pool is running, and
  write the HOST file inside the claim atomically (`os.mkdir(claim)` then `open(...)` is fine; clear empty claim dirs
  older than, say, 2 h). Changes no number.

### 5. SHOULD FIX (reporting) — the pooled bias of R1/R2 is a nuclear norm of a noisy mean: an upward-biased estimate, to be reported as an upper limit when it is near its noise floor

- Where: tb_merge.py:223-229 (`pooled_bias`), same in phaseD_momentum.py:194-199.
- What: `nuc((mean over chains of tail) - W_LS) Sigma)` is >= 0 and, when the true bias is below the Monte-Carlo
  error of the mean, it measures sqrt(tr Cov / C) rather than the bias; the jackknife s.e. does not detect this
  (it is the spread of a norm, not a test of zero). The corrected methods are exactly where this happens (zero
  predicted at O(b^-2)).
- Fix: also store the noise floor `sqrt(tail_var_trace / C)` mapped through Sigma (or the nuclear norm of
  mean_dev @ Sigma for a resampled sign-flipped set of deviations), and print "< x" when bias < 2-3 noise floors.
  The planned figure has "upper limits": make sure they use this rule. No rerun.

### 6. OPTIONAL — tb_merge.merge_direct: s.e. of the Newton zero ignores the slope's error, and the slope fit uses only the points selected as significant

- Where: tb_merge.py:99 (`corr_zero_se = se(hc) / |sc|`), tb_merge.py:106-114 (fit restricted to |zero| > 2 s.e.).
- Effect: the slope error is small (thousands of chunks) so the first is harmless; the second biases the fitted
  log-log slope (keeping only the batch sizes where the noisy estimate is large in modulus flattens the slope at the
  large-b end). Report the fit together with the number of points dropped, or fit h_c(0) (all b, s.e. weighted,
  sign kept), which merge already does as `fit_hc0_b_ge_2` (also with selection at line 115: same remark).
- The one-step Newton estimate itself is legitimate: on 2x3, S = 2e5, same sample, the Newton zero
  -h_c(0)/(sqrt(2) s_2b - s_b) and the secant zero differ by 0.4 %, 0.1 %, 0.8 %, 0.2 %, 1.3 % (relative) at
  b = 1, 4, 16, 64, 256 — far below the Monte-Carlo error of the zero at the planned sizes.

### 7. OPTIONAL — Phase C "best median" is selected and reported on the same 10 seeds

- Where: tb_merge.py:289-294 (and phaseC_cooldown.py:141). With 42 cells per cooldown method and 6 for saga_euclid,
  the winner's median is optimistic, more so for the methods with more cells and a flat landscape. Same grid for
  Muon/R1/R2/SAGA-Muon, so the comparison among them is fair; for the report, either say "best of 42 cells on the
  same seeds" or re-evaluate the selected cell on 10 fresh seeds (cheap: 5 methods x 3 batches x 10 runs).
  Merge's `on_edge_q / on_edge_lr0` flags are good: quote them.

### 8. OPTIONAL — polar2 near rank one

- Where: tb_lib.py:45. Measured max error of the closed form vs SVD: 5e-9 at s2/s1 = 7e-3, 2e-7 at 7e-4, 7e-6 at
  7e-5, 3e-5 just above the switch (s2/s1 ~ 1e-6). Such matrices are rare (b = 1 with two nearly parallel samples)
  and the error is far below any reported precision: no number changes. A switch at 1e-4 (a + f) would cap the error
  at about 1e-8 for a negligible cost.

### 9. OPTIONAL — analyze.py (version of Dec 9 08:05, being rewritten): "last" uses a median with the s.e. of a mean

- analyze.py:161-163: `last_dist` = median over chains, `last_dist_se` = std/sqrt(C) (s.e. of a mean, about 0.8 times
  that of a median for normal data). tb_merge's chain_stats stores both mean and median: the rewrite should pair the
  median with a bootstrap s.e. and the caption should say "median over chains".

## Checked and found right

- Proj2 (phaseA_mean_field.py:160-177): algebra redone. sqrt(A) = (A + s I)/t with s = sqrt(det A),
  t = sqrt(tr A + 2 s); det(A + s I) = s t^2, so A^(-1/2) = [[f+s, -e], [-e, a+s]]/(s t); the sum of the entries of
  A^(-1/2) M is ((f+s-e) r1' + (a+s-e) r2')/(s t) with row sums r_i' = r_i + d c; a, e, f updated for M = N + c 11^T
  correctly. Numerically vs SVD on 2e5 Gamma noise matrices, b in {1, 4, 64}, c in {0, 0.01, -0.3, 1, 10}: max abs
  difference <= 1.1e-10, mean difference <= 6e-16. Proj1 vs SVD: <= 1.2e-13.
- polar2 (tb_lib.py:29-48), rank two vs the paper's polar_stack on 1e5 Gaussian 2x3 matrices: 9e-12. Rank-one flag
  (M / ||M||_F) vs SVD on r x^T: 7e-16. The flag is legitimate exactly where it is used: half-batches of one sample of
  the finite sum (gradient r x^T); not used for the additive-noise model (phase A, Aextra), nor for momentum buffers
  (phase D), nor for the mean of two samples (Pm at b = 1), all of which go through the general path with the SVD
  fallback.
- f_exact = 1 - 2 P(Gamma(b) <= b(1-g)) = E sign(g + Gamma(b)/b - 1): correct; brackets asserted. Predicted naive
  ratio (sqrt2-1)/(2 sqrt2-1) = 0.2265: algebra redone.
- Zero along c 11^T: the noise law is invariant under row and column permutations and polar(P M Q) = P polar(M) Q,
  so the field at c 11^T is invariant under all (P, Q), hence a multiple of 11^T; a zero of the scalar equation is a
  zero of the matrix field. Nuclear norm of c 11^T = |c| sqrt(K d): correct.
- Secant: converged with residuals <= 7e-16 at b = 1 ... 256 (S = 2e5); a scan of the corrected field along c 11^T,
  |c| from 1e-4/sqrt(b) to 10/sqrt(b), b = 1 and 16, shows a single sign change near 0: no spurious zero reachable
  from the start points (0, 0.02/b).
- summarize (ratio = mean of per-replication ratios; s.e. over replications) and fit_slope (bootstrap over
  replications, NaN on sign change): correct for their stated purpose.
- Phase B run_task vs the paper (same SeedSequence passed to the paper's functions): muon_b vs `run_minibatch`,
  b = 1 and 4: tail averages equal to 5e-14; saga_muon_fixed vs `run_saga`, b = 1: 3e-12; saga_muon_nuc vs
  `run_saga(nuclear_scaled, gamma = 1/(3 max|x|^2))`: last iterates identical. Tail bookkeeping (saved at t/2, tail
  over (t/2, t], checkpoints 8, 16, 32, 64) vs an explicit trajectory for R2, b = 2: 7e-16; last iterates identical.
  distinct_batches = uniform b-subsets (rejection of whole rows). Half-batch gradients and the R1/R2/naive directions
  match the brief. Equal cost: R1/R2 vs muon_2b take the same 2b samples per step.
- zero_task: fields Phi_b from both halves (2S), Phi_2b from the nested mean; cache holds one w (enough: each
  corrected/naive evaluation reads both entries for the same w); stores gnorm, distance, W, residual, success.
- Seeds: one_replication [SEED, K, d, b, rep], direct_task [SEED, 7, K, d, b, j], noise [SEED, 11, b],
  radial [SEED, 12] / [SEED, 13, b], Bzeros [SEED + 1000 inst, 1, b, rep], Bruns [SEED + j, 2, MID, b],
  Dmom [SEED + j, 4, idx, b], Ccool [seed in 10..19, MID, b]: no two tasks of the study share a stream (checked by
  enumeration; numpy 1.22 SeedSequence distinguishes [..., 0] from [...]); every stream depends only on the task, so a
  rerun is identical. In Ccool the (q, lr0) cells of one (method, b, seed) share a stream: common random numbers
  across the grid, fine.
- direct_task: block means of h_b(0), h_2b(0) with nested pairs inside each chunk, equal pairs per block, so
  sqrt(2) h_2b - h_b per block and its s.e. over all blocks of all shards (tb_merge.py:89-99) are valid; slopes by
  symmetric difference with common random numbers, eps = 0.02/sqrt(b) (curvature error O(eps^2) relative).
- extra_noise_task / extra_radial_task: definitions as documented; s.e. over 8 chunks (noise) and over i.i.d. pairs
  (radial) are valid; the random directions are the same for every b.
- Phase C: inlined gradient = prob.grad_batch (difference 0), inlined polar = lab orth 'svd' (2e-14); cooldown
  lr0 q^(t g / n) = q^(passes) with g gradients per step; same grid for every cooldown method.
- Phase D: two EMAs of the half-batch gradients, directions as documented, tail over (T/2, T], jackknife formula.
- tb_pool: atomic mkdir claim, idempotent `run`, atomic write: no duplicated or corrupted shard; a requeue on the same
  node clears its own claims and resumes.
