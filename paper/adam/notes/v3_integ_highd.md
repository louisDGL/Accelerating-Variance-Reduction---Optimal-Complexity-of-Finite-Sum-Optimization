# Integrator highd (24 Dec 2026): the second moment on dense data with many features

Development note; every figure is a development result. "Cost" is passes + matrix passes to a relative gap of 1e-6, batch 128, lam = 1/n
(mnist: 1e-4), read on checkpoints every 1/8 pass unless said. Sections 1 to 3: first agent (cut at 23:19), kept as written; the algorithm
of section 3 is the first agent's. Sections 0 and 4: second agent; the engine to take is the one of section 0.

## 0. Ready to take

**Rule.** Dense data with (K-1) d > 1024: the method of `run_dense` with the second moment kept as one d x d matrix per pair of classes, and the step found by three
conjugate-gradient steps on it, preconditioned by one d x d Cholesky factor per refresh. The switch uses sizes only (`is_wide`).
**File.** `adam/bench/methods/_ctadam_wide.py` of the private copy `integ_highd`, function `run_wide(prob, opts, seed, rec)`; it imports the table, the validity rule and the
plain setting from `_ctadam.py`. The docstring gives the algorithm, the charges and the memory.
**It works on five of the eight problem settings tried with the final options, is unreliable on one (hd_sens5), was stopped before the target on one (mnist at 1e-2/n), and fails on one (hd_seis).**

Final options (all at the default step) against the diagonal shape of `_ctadam.py`, same seeds 0 to 5. Cost to 1e-6 (passes + matrix passes), median / worst seed / seeds that reach. Budget: diagonal 60 passes,
wide 16 (mnist, hd_prot), 18 (hd_sens5) or 24 passes.

| problem | wide, long = | wide: median / worst / reach | diagonal: median / worst / reach | diagonal, where it stops |
|---|---|---|---|---|
| mnist, 1e-4 | 0.25 (default) | 6.6 / 6.7 / 6 of 6 | 8.9 / 8.9 / 6 of 6 | |
| mnist, 1e-4 | 0.5 | 6.7 / 6.8 / 6 of 6 | same | |
| px_highd, 1/n | 0.25 | 9.8 / 10.3 / 6 of 6 | 0 of 6 | 8e-2 at 60 |
| px_highd, 1e-2/n | 0.25 | 11.0 / 12.0 / 6 of 6 | 0 of 6 | 1.4e-1 at 60 |
| hd_prot, 1/n | 0.25 | 8.2 / 8.6 / 6 of 6 | 0 of 6 | 4e-6 to 5e-6 at 60 |
| hd_mnist5 (separable), 1/n | 0.5 | 7.8 / 9.0 / 6 of 6 | 0 of 6 | 5e-6 and 4e-4 at 60; four runs cut by the time limit at 35 to 46 passes, 2e-5 |
| hd_sens5 (long rows), 1/n | 0.5 | 11.9 / 13.3 / **5 of 6** (seed 4: 2e-3 at cost 21, 18 passes) | 0 of 6 | diverges on all six (gap 10) |
| hd_sens5, 1/n | 0.25 | laboratory version, seeds 0, 2, 3, 4, 5: 10.8 / 12.3 / **4 of 5** (seed 5: 4e-3 at cost 18, 16 passes) | same | |
| mnist pixels, 1e-2/n | 0.5 | **0 of 6 in the time given** (700 s, cost about 10.6): 4e-6 to 1e-4; 1e-3 at 6.6 | 0 of 6 | 8e-5 at 60 (five seeds); 1e-3 at 19.3 |
| hd_seis, 1/n | 0.25 | **0 of 1**: seed 0, 1.9e-2 at cost 17.8 (14 passes) | not run | |

`long` (share of the long rows): 0.5 was tried because of hd_sens5; it brings nothing that can be measured and the default stays at 0.25, as in run_dense. The rows of the table with
long = 0.5 are therefore NOT the default setting; they were not run again (hd_mnist5, mnist at 1e-2/n). At px_highd and hd_prot the two are the same runs (no long rows).
The mnist problem with lambda = 1e-2/n was built here (pixels / 255, exact Newton reference, certificate 1e-26).

**Plain Adam.** {"plain": True, "lr": 1e-3} against `adam.py`, 3 passes, hd_prot, mnist, px_highd: relative difference of the iterates at most 1e-15.

**Time and memory** (one thread, one process, shared machine, one run; the last two are Gaussian data, sizes only):

| problem | start (prior, eigendecomposition) | seconds per pass after the first | diagonal | memory beyond the data |
|---|---|---|---|---|
| mnist | 0.2 s | 17 to 22 | 0.3 | 0.38 GB |
| px_highd | 1.6 s | 16 to 18 | about 0.9 (eight processes on the node) | 0.61 GB |
| n 12,000, d 2,048, K 5 | 2.2 s | 15 to 17 | 0.1 | 0.64 GB |
| n 8,000, d 5,000, K 2 | 24 s | 33 to 39 | 0.2 | 1.0 GB |

One pass costs about 60 (mnist) to 190 times the time of a pass of the diagonal shape: on mnist the diagonal shape is much faster in seconds although it needs more passes. The d x d factor itself is
affordable at each refresh: 0.10 s at d = 2,048, 0.8 s at d = 5,000, twenty times per pass; the eigendecomposition is made once.

**Merged engine.** `WideTable` of `_ct_adam10.py` (read, not run): no own-row step in the first pass, first pass ended when every row is seen instead of after n gradients, radius
log(1 + 1/sqrt(2 k)), path measured with one tenth of the exact diagonal, largest changes paid in full, weights below 1e-12 set to zero, x centred. The figures above are those of `_ctadam_wide.py`, not of the merged one.

## 1. The question and the problems

Dense data with d > 4 b = 512 or (K-1) d > 1024 fall to a diagonal second moment in all our methods. Problems used here, all built from
development data (`mkhd.py`, exact Newton references, certificates below 1e-19):

| problem | rows | features | classes | origin | F* / F(0) | training accuracy at the minimizer |
|---|---|---|---|---|---|---|
| px_highd | 20,000 | 2,000 | 5 | synthetic (make_proxies.py) | 0.573 / 1.609 | - |
| hd_seis | 24,000 | 2,000 | 3 | rows of seismic, random cosine features | 0.541 / 1.099 | 0.76 |
| hd_prot | 17,766 | 2,000 | 3 | rows of protein, random cosine features | 0.588 / 1.099 | 0.76 |
| hd_sens5 | 24,000 | 1,224 | 5 | sensorless, classes 0 to 4, standardized features and their products | 0.0050 / 1.609 | 1.00 |
| hd_mnist5 | 24,000 | 2,000 | 5 | mnist digits 0 to 4, pixels and products of neighbouring pixels | 0.0020 / 1.609 | 1.00 |
| hd_mnist20k | 20,000 | 523 | 10 | mnist, 20,000 rows, pixels | 0.141 / 2.303 | 0.97 |
| hd_seis60k | 60,000 | 1,000 | 3 | rows of seismic, random cosine features | 0.614 / 1.099 | 0.73 |
| mnist | 60,000 | 784 (638 to 717 live) | 10 | counted dataset, lam = 1e-4 | | |

## 2. What was found, in the order of the runs (one seed unless said; budget 12 passes)

1. **The second-order table works without a D x D matrix.** The stored curvature is kept as one d x d matrix per pair of classes
   (`pairs`, at most one paid item per row and visit) or as one d x d matrix for all classes (`shared`); the step uses ONE d x d
   Cholesky factor (S (x) A, S of size K-1 read from the table). hd_prot 1e-6 at 8.9 (pairs) and 9.8 to 12 (shared); px_highd at
   10 (pairs) and 14 to 18 (shared). sd_lean's diagonal shape is at 6e-3 after 12 passes on hd_prot; its engine with a Kronecker shape
   at 2e-3 (hd_prot, cost 18) and 2e-2 (px_highd, cost 20).
2. **`pairs` beats `shared`** although it pays 3 to 4 times more curvature: the shared weight is a poor control variate for K = 5 or 10
   (theta 0.2 to 0.6, against 0.95 to 1).
3. **The first pass needs no paid curvature.** With a multiple of the data's second moment (4 d rows, one eigendecomposition) the gap after
   the first pass is the same or better, for 0.2 to 0.5 matrix pass instead of 1 to 1.5.
4. **Items of small curvature are not worth paying** (e0 = 1 instead of 0.1: a change below 0.3 x the mean item is ignored): px_highd 11.2 -> 10.0,
   matrix passes 8.8 -> 4.4. Halving the budget of paid items instead (frac = 0.5, unbiased thinning) destroys convergence.
5. **The re-reading rule of _ig4 (tau0) costs a factor 10 in gap at equal cost on rows of equal norm** (px_highd, hd_prot); it helps on
   hd_sens5, whose rows are very unequal. Radius divided by psi (dispersion of the squared norms): both kept.
6. beta1 = 0.9 is better than 0.5 after the first pass (hd_prot 10.8 -> 9.9; mnist 18.0 -> 14.9).
7. **The own-row step** (the new entry is the residual at the logits that hold after the row's own move, lineage sparse_dual) fits the second-order
   table: only the part of the row's curvature that the table does not hold is damped, and the row is stored at its moved logits, so that what is
   applied is what is stored. hd_sens5: gap at cost 14, 4.3e-4 -> 3.7e-5 (seed 0, beta1 = 0.5); neutral on hd_prot, px_highd, mnist.
8. **The direction must be solved for, not approximated, on the hard problems.** S (x) A alone gives 1.2e-3 to 4e-4 on hd_mnist20k at cost
   20; with 3 conjugate-gradient steps on the stored curvature 5e-6 (cost 22), with 8 steps 1e-6 at 17.0. hd_sens5: not reached without, 11.5 with 8.
   mnist: 11.7 without, 8.6 with 3, **7.2 with 8** (sd_lean's diagonal shape: 8.9, target 14). No data is read by these steps.
9. A ramp of beta1 (t/(t + 40), at most 0.9) keeps the good first pass of beta1 = 0.5 and the low noise of 0.9.

Published methods on hd_prot, registered tuning (ten seeds): sketchysaga_nys 53.0 tuned, not reached with its default; sag_ls 68.5 tuned (8/10),
default not reached. Nobody but the method above is below 50.

## 3. The algorithm

Notation: z_i = W x_i, p_i = softmax(z_i), u_il = p_ia p_ic for the pair of classes l = (a, c), e_l = e_a - e_c, so that the Hessian of row i is
sum_l u_il e_l e_l^T (x) x_i x_i^T. Table: residual R_i, log-probabilities l_i, stored items U_i (one per pair, 0 at the start). State: Gbar = mean of
R_i x_i^T; H = d x d matrices H_l = mean of U_il x_i x_i^T; c = mean of C_i l_i x_i^T with C_i = sum_l U_il e_l e_l^T. H[W] = sum_l e_l e_l^T W H_l.

    0  Sigma <- Gram matrix of about 4 d rows drawn half uniformly, half by |x|^2 (4 d / n matrix pass); one eigendecomposition.
    1  batch: the next rows of a fresh permutation of the pass, a share 0.25 psi drawn by |x_i|^2 (kappa_i + mean kappa) from the table, and at most 20 % of rows
       to re-read: those whose logits have moved by more than 0.7 (1 + log(1 / (2 kappa_i))) since their visit, the most overdue first.
    2  read r_i(W), l_i(W) on the batch.  Surprise of row i: v_i = r_i - R_i - theta C_i (l_i(W) - l_i)
    3  own-row step: rho_i = eta w_i |x_i|^2 pbar;  D_i = (I + rho_i (H_i - theta C_i)_+)^(-1) v_i;  the row is stored at the logits l_i(W) - rho_i D_i
       (new l_i, new R_i = softmax - label), and v_i is recomputed from what is stored.  w_i: visit weight (u_t/n)/b, or 1/n for the re-read rows
    4  g = Gbar + lam W + theta (H[W] - c) + sum over the batch of w_i v_i x_i^T;  then Gbar and c follow the table
    5  m = beta1_t m + (1 - beta1_t) g,  beta1_t = min(0.9, t/(t + 40)), bias corrected
    6  ten times per pass (not in the first pass): for the rows visited, pay the items whose change |u_il - U_il| |x_i|^2 exceeds 0.3 max(new item, mean item),
       at most one per visited row (unbiased thinning beyond): H, c, U follow.  A = (2/(K-1)) sum H_l, S = its (K-1) x (K-1) class factor; averages of the
       last two refreshes (beta2 = 0.5); Cholesky factor of A + lam I
    7  first pass: step along (S (x) a Sigma + lam_t I)^(-p_t) m, p_t between 1/2 and 0.55, lam_t = 1/rows read, eta_t = max(lr, 5/(t + 1 + 2 d/b)).
       After it: step along x, (H + lam I) x = m, by conjugate gradients preconditioned with S (x) A, relative residual 0.1, at most 10 steps
    8  W <- W - eta x, eta = lr, shortened so that the root mean square logit change of a pass is at most 5 (first pass: at least 3/t per step)

theta: regression of the observed on the predicted residual changes. pbar: mean of x^T P x / |x|^2 (four random probes, no data). psi: dispersion of |x_i|^2.


## 4. Second agent: the same idea on the parts of run_dense (from 23:33)

### 4.1 Design runs

Engines `_wide_lab*.py` (the clean engine with extra options). One seed (0) per cell unless said, checkpoints every 1/8 pass, cost to 1e-6. With one or two seeds these runs guided the
choice; they do not establish differences of a few per cent.

1. run_dense's parts as they are (new rows, expired rows, long rows, theta, path length, c = 5, beta1 = beta2 = 0.5): mnist 7.3, hd_prot 10.1, px_highd 12.8.
2. floor = 1 instead of 0.1 (changes of curvature below 0.3 x the mean item are not paid): hd_prot 10.3 -> 8.2, px_highd above 12.4 (cut by the time limit at 1e-5) -> 10.6, mnist 6.9 -> 6.3.
3. Conjugate gradients carried from one update to the next: x and V[x] are kept, so the new residual needs no product. 3 steps per update give the same cost as 8 on hd_prot (10.3 and 10.3);
   the 8-step runs on mnist and px_highd were cut by the time limit.
4. At most 1/5 of a batch re-read in the first pass, instead of 1/2. Gap after 0.98 pass, seeds 0 and 1: hd_prot 0.32, 0.24 -> 0.17, 0.17; px_highd 0.21, 0.23 -> 0.18, 0.21.
   ramp = 10 instead of 100: px_highd 0.21, 0.23 -> 0.15, 0.19; hd_prot 0.32, 0.24 -> 0.29, 0.23.
5. Path of at most 5 per pass. hd_sens5: without it the path is 660 in 14 passes and the gap ends at 4e-2, with it 1e-6 at 10.7. It is not sufficient alone: on hd_mnist20k, with 1/2 of the batch
   re-read and no own-row step, the gap still climbs from 6e-6 back to 1e-3; with 1/5, or with the own-row step, or with radius 0.7, that seed converges (13.6 to 14.6). A path of 2 per pass is too short
   (hd_sens5 not reached, hd_mnist20k 16.9).
6. Rows read again after the first pass, 1/5 against 1/2 (own-row step after the first pass only; seeds 0 and 1): hd_prot 7.1, 7.1 against 7.6, 7.6; mnist 6.7, 6.7 against 7.1, 7.0; hd_mnist20k 13.5, 13.8 against 14.4, 13.7; px_highd 9.4, 10.4 against 9.8, 10.5.
   **1/5 throughout is a few per cent cheaper on seven of these eight pairs.** hd_sens5: 1/5 reaches on 2 of 4 seeds, 1/2 on 1 of 2. The final 1/2 was chosen together with the own-row step in the first pass
   (hd_sens5 4 of 5); given the noise described in 4.3 this choice is weakly supported.
7. Own-row step also in the first pass: hd_prot 7.6 -> 8.0, 8.1 (worse), mnist 7.1, 7.0 -> 6.7, 6.7 (better), two seeds each.
8. Radius 0.7 against 0.5: px_highd 9.0, 10.1 against 9.4, 10.4; hd_mnist20k 12.8, 12.8 against 13.5, 13.8; equal on mnist and hd_prot; hd_sens5 0 of 2. Radius 0.35: hd_sens5 2 of 4. 0.5 kept.
9. c = 2 or 10 against 5: within about 10 % on hd_prot, mnist, hd_mnist20k and px_highd (c = 2: seeds 0 and 1; c = 10: hd_prot, mnist, hd_mnist20k only).

### 4.2 Ablation

Final options with long = 0.5, one change at a time, budget 16 passes and at most 450 s (mnist) or 520 s (hd_sens5) per run, seeds 0 to 3. The reference rows are the runs of section 0 on the same four seeds.
"Pairs against shared" uses the first agent's engine `_hd.py` (its options, no conjugate gradients in either arm, budget 14 passes).

| median / worst / reach on seeds 0 to 3 | mnist, 1e-4 | hd_sens5, 1/n |
|---|---|---|
| reference (3 steps, own-row step, beta1 = 0.5) | 6.7 / 6.8 / 4 of 4 | 10.6 / 12.8 / 4 of 4 (but seed 4 fails, section 0) |
| no conjugate-gradient step | 0 of 4 (2e-4 at cost 12, three seeds; 2e-5 at 21; cut by the time limit) | 0 of 4 (4e-6 to 6e-6 at cost 18 to 19) |
| no own-row step | 7.2 / 7.2 / 4 of 4 | 11.7 / 13.9 / 4 of 4 |
| beta1 = min(0.9, t / (t + 40)) instead of 0.5 | 6.8 / 6.9 / 4 of 4 | 11.6 / 12.3 / 3 of 4 (seed 0: 1e-3 at cost 13, cut by the time limit) |

| first agent's engine, seeds 0 to 3 | hd_prot | px_highd |
|---|---|---|
| one matrix per pair | 7.7 / 7.9 / 4 of 4 | 10.8 / 10.8 / 4 of 4 |
| one matrix shared by all classes | 13.5 / 14.0 / 4 of 4 | 0 of 4 (4e-2 at cost 17) |

Reading. Two parts are needed: the conjugate-gradient steps and one matrix per pair of classes. The own-row step gains 7 % on mnist; its gain on hd_sens5 is within the noise; it could be dropped to
simplify the engine. The ramp of beta1 brings nothing: beta1 = 0.5 as in run_dense.

### 4.3 What fails

- **hd_seis (24,000 rows, 2,000 random cosine features, 3 classes): never solved.** The final options (with long = 0.25) on one seed: 1.9e-2 at cost 17.8 after 14 passes. Around them, seed 0 only: eight arms with
  14 passes (w2a, 1.9e-2 to 2.5e-1), eight arms with 16 passes (w5s: 2.3e-3 at cost 23.9 with floor 0.1, 6.8e-3 with a first pass twice as long and ramp 100, 8e-3 to 5.6e-2 for five others, and a gap of 1.9 without any path limit).
  Every step is cut by the path limit. In the arms with a limit the gap is still falling when the budget ends; no run was made with a larger budget. Published methods under the registered protocol: sketchysaga_nys tuned 0 of 10 (best
  tuning gap 2e-2), bp_tron 0 of 10.
- **hd_sens5 (24,000 rows, 1,224 quadratic features, dispersion of the squared norms 0.99): unreliable in every version.** Final options: long 0.5, 5 of 6 (seed 4 fails, 2e-3 after 18 passes); long 0.25, 4 of 5 (seed 5 fails, 4e-3 after
  16 passes). The laboratory version with long 0.5 reached 1e-6 on seed 4 (13.9) where the clean engine, equal to it up to rounding, failed on another machine: the outcome of a seed depends on rounding, so that arms with 2 to 6 seeds cannot be
  ranked here. In the failing runs every step is cut by the path limit and the gap climbs back (from 2e-5 to 2e-3 on seed 4) or stays near 1e-3 (seed 5).
- **mnist with lambda = 1e-2/n: not reached** in 700 s per run (5.7 to 6.0 passes, cost about 10.6), six seeds with long 0.5; five of the gaps are 4e-6 to 2e-5, one had climbed from 5e-5 to 1.2e-4. Whether 1e-6 is reached with more time is open.

### 4.4 Checks and limits

- The clean engine gives the iterates of the laboratory version to 2e-15 over 1.3 passes (hd_prot, long 0.25, seed 5). Beyond, rounding is amplified and differs between machines.
- Not checked: the count of the charges by an independent reader; hd_mnist20k, hd_seis60k with the final options; hd_mnist5 and mnist at 1e-2/n with long = 0.25; c and kappa with the final options; any problem not derived from the development data.
