# Referee check of two new claims of `math_review.md` (10 December 2026)

Claims: A = `math_review.md:131-140` (zeros of C_b), B = `math_review.md:177-184` (step offset). Local runs, scratch scripts.

## Claim A: every zero of C_b = sqrt2 Phi_2b - Phi_b is o(1/b); one exists if the noise has a density

Verdict: PROVED UNDER AN EXTRA ASSUMPTION: the norm is l1, Euclidean or nuclear (scope of Lemma lem:edge,
`p_cf.tex:24`), and Theorem 20.1 of Bhattacharya-Rao holds in the form quoted, uniformity in translations included,
which `verification.tex:13-16` records as not re-read. Same footing as Theorem thm:cf. No gap found in the argument.

1. Uniform in h? Yes as stated: `p_cf.tex:26` is a sup over h in E. Proof: the oscillation term carries sup_y
   (`p_cf.tex:32`), bounded by Lemma lem:osc uniformly in y (`p_cf.tex:6`), "uniformly in h" (`p_cf.tex:34`). Only
   for the three norms of lem:osc (`p_cf.tex:3`); Assumption N is `shared/statements.tex:42-45`.
2. Radial component. Pairing: Frobenius, as o(x) is in the subdifferential of nu and Phi_Sigma = grad psi_Sigma
   (`master.tex:51-63`); psi convex (`master.tex:61`). m(t) = <Phi_Sigma(te), e> = d/dt psi_Sigma(te) is nondecreasing
   for every Sigma > 0, every norm, every unit e (`p_gauss.tex:36`); m(0) = 0 by oddness (`p_gauss.tex:6`). Near 0,
   m(t) >= t lambda_min(J) - C t^3 with C = sup|D^3 Phi_Sigma|/6 (`p_gauss.tex:6-7,11-13,37`), uniform in e. Hence
   m(t) >= (lambda_min/2) min(t, t0) with t0 = (lambda_min/(2C))^(1/2), so m(t) >= c0 min(t,1) for general Sigma, general
   norm, uniformly in e. But item (6) is STATED for |Phi_Sigma(h)| (`p_gauss.tex:16`): the radial form, which is what
   Claim A uses, is in the proof only (`p_gauss.tex:36-37`). Restate (6) in radial form before citing it.
3. sqrt2 m(sqrt2 t) - m(t) >= (sqrt2 - 1) m(t) >= (sqrt2 - 1) c0 min(t,1): uses m nondecreasing and m >= 0 only.
   sqrt2 x has the direction of x, so the same e serves for both terms. Correct.
4. Expansion. Apply lem:edge at h = x and h = sqrt2 x with X_2b: C_b = Gamma(x) + eps[T_1(sqrt2 x) - T_1(x)] + o(eps)
   uniformly in x (the factor sqrt2 cancels (2b)^(-1/2)). T_1 = (1/6) D^3 Phi_Sigma[K_3] is even with bounded
   derivatives (`p_gauss.tex:6-7`), so DT_1(0) = 0 and |T_1(sqrt2 x) - T_1(x)| <= C1 min(|x|^2, 1). Correct.
   Closing, t = |x| = sqrt(b)|G|. For t >= 1: radial >= (sqrt2-1)c0 - C1 eps - o(eps) > 0. For delta eps <= t <= 1:
   radial >= t[(sqrt2-1)c0 - C1 eps] - o(eps) >= (sqrt2-1)c0 delta eps/2 - o(eps) > 0 once C1 eps <= (sqrt2-1)c0/2
   and o(eps)/eps < (sqrt2-1)c0 delta/2. The orders close. The binding term is the o(eps) of lem:edge against
   c0 delta eps, not the T_1 term (eps t^2 <= eps t). b_0(delta) depends on the unquantified rate of lem:edge.
5. Existence. If F is continuous on the closed ball B_r and <F(G),G> > 0 on its sphere, F vanishes in B_r (Brouwer
   applied to G -> -r F(G)/|F(G)|; Poincare-Bohl). This needs C_b continuous on the ball. A density p of zeta gives
   xi_b a density p_b, and Phi_b(G) = int o(y) p_b(y - sqrt(b) G) dy is continuous by L1-continuity of translations
   (o bounded, Borel). A density also implies Cramer's condition. Cramer alone does not give continuity (atoms on
   the singular set). Correct as stated, with the density.
   Gaussian limit: <Gamma(x), x> >= (sqrt2-1) c0 min(|x|,1)|x| > 0 for x != 0, every norm (lem:gauss only). Correct.

Numerical attempt to break it (Gaussian limit, 2x3, polar factor, closed form as `tb_lib.py:29-48`). Estimate of
<Gamma(x), x/|x|>, with common random numbers (one Z sample for every x and both terms) and antithetic pairs (Z, -Z),
2e5 pairs per point. 18 directions (10 random, 4 extreme eigenvectors of Sigma, 4 rank-one) x 10 radii 0.01..10.
| Sigma (eigenvalues) | min over points of mean/SE | points < 0 | < -3 SE | min of mean/min(r,1) |
|---|---|---|---|---|
| diagonal, 0.1..10 (factor 100) | 227 | 0/180 | 0/180 | 0.191 (r = 1) |
| random rotation, 0.1..10 | 190 | 0/180 | 0/180 | 0.210 (r = 0.01) |
| Kronecker, corr .95 x (.8-.9), 0.003..68 | 115 | 0/180 | 0/180 | 0.092 (r = 1) |
The ratio to min(r,1) is flat for r <= 1, as the bound c0 min(r,1) predicts. Toward r = 10 the mean tends to
(sqrt2-1)|x|_nuc/|x|_F, at least 0.414. The largest SE is 6.5e-4. No counterexample.

Sentence for the note (36 words): "Under Assumption N, for the l1, Euclidean and nuclear norms, every delta>0 admits b_0(delta)
such that <C_b(G),G> > 0 whenever |G| >= delta/b and b >= b_0; hence all zeros of C_b are o(1/b), and one exists if
zeta has a density."

## Claim B: offset of the stationary mean at constant step

Verdict: FORMAL ONLY. The formula and both numbers are right. Simulations confirm the size and the linearity in eta.
No theorem covers it: it needs an ergodic stationary law with moments, h of class C^3 near the zero, and a
constant-step expansion (Dieuleveut-Durmus-Bach type) whose global monotonicity fails here (C_b is not monotone,
`math_review.md:142-144`).

Derivation. With w* the zero of h and e = W - w*, stationarity gives E h(W) = 0, and
0 = A E e + (1/2) D^2h[E e e^T] + O(E|e|^3). Hence E e = -(1/2) A^-1 D^2h[Sigma_eta] + h.o.t. Sigma_eta solves
A Sigma + Sigma A^T = eta S + O(eta^2), with S = Cov D(w*, xi). In dimension one: Sigma_eta = eta S/(2A - eta A^2),
so the offset is about -eta S h''/(4A^2). Taylor in G needs |e| << b^(-1/2), the scale of h, so eta sqrt(b) << 1. The
remainder is o(eta) at fixed b, not controlled uniformly in b.

Recomputation (b = 8, Exp(1)-1, F = g^2/2), using `phaseA_mean_field.py:44-46` and analytic Gamma-density
derivatives. Zero -8.2997e-6; A = h' = 2.25667; h'' = 2.25710. E D^2 at the zero is exact by quadrature:
1.57326 (R1), 1.07769 (R2), against 3 - sqrt2 = 1.58579 and 5/2 - sqrt2 = 1.08579.
| step | Sigma_eta pred / sim | offset pred (exact S; Gaussian S) | mean pred | mean sim, eta = .005 (3 runs) |
|---|---|---|---|---|
| R1 | 1.7528e-3 / 1.764e-3 | -8.77e-4; -8.84e-4 | -8.85e-4 | -9.03e-4 +- 0.24e-4 |
| R2 | 1.2007e-3 / 1.203e-3 | -6.00e-4; -6.05e-4 | -6.09e-4 | -6.15e-4 +- 0.20e-4 |
Simulation: 150000 chains (3 seeds), burn-in at least 800 steps, relaxation 1/(eta A) = 89 steps; SE across chains.
At eta = 0.0025 (40000 chains): R1 -4.40e-4 +- 0.39e-4 (pred -4.47e-4), R2 -3.13e-4 +- 0.32e-4 (pred -3.08e-4).
The review's -8.8e-4 is the Gaussian-S value. Order: h' = sqrt(b) J (1 + o(1)) and h'' = sqrt(b) T_1''(0) (1 + o(1))
(skewness term; Gamma''(0) = 0 by oddness). Hence offset = -eta S T_1''(0)/(4 J^2 sqrt(b)): -0.4970 eta b^(-1/2), at
b = 8, 32, ..., 2048 (constant to 1e-4). O(eta b^(-1/2)) is right for skewed noise and smaller for symmetric noise.

Sentence for the note (38 words): "Formally (second-order expansion of E h(W) = 0; not proved), a constant step eta moves
the stationary mean by -(1/2) A^{-1} D^2h[Sigma_eta] = O(eta b^{-1/2}) from the zero; in dimension one (b=8,
eta=0.005) simulations confirm -8.8e-4 (R1), -6.1e-4 (R2)."
