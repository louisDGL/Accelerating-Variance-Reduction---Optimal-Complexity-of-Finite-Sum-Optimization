# Integrator highd (24 Dec 2026): the second moment on dense data with many features

Development note; every figure is a development result. "Cost" is passes + matrix passes to a relative gap of 1e-6, batch 128, lam = 1/n
(mnist: 1e-4), read on checkpoints every 1/8 pass unless said. (WORK IN PROGRESS: written as the runs come in.)

## 0. Ready to take

(to be filled)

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
