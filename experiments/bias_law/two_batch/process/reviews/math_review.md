# Review of the derivation of the two-batch correction (10 December 2026)

Scope: Section 1 of `theory/bias_law/notes/two_batch_correction.tex` (lines 39-65), the section "The idea" of
`process/BRIEF.md`, the parity argument of `process/BRIEF2.md` (line 111), against the proofs of
`theory/bias_law/`. Notation: eps = b^(-1/2), x = sqrt(b) G, u = b G (so x = eps u), X_b = sqrt(b) xi_b,
Phi_Sigma the Gaussian field, J = D Phi_Sigma(0), T_j the j-th Edgeworth term of the field
(E o(x + X_b) = sum_j eps^j T_j(x), T_0 = Phi_Sigma, T_1 = (1/6) D^3 Phi_Sigma[K_3]).
Numerical checks made for this review (one core, under two minutes each) are in the last section. Nothing else was
run, no file other than this one was written.

## Summary of the verdicts

| # | point | verdict |
|---|-------|---------|
| 1 | Phi_b(G) = sqrt(b) J (G - g_*/b) + O(b^(-3/2)) | needs a qualifier: true for the comparison field only; proved for the true law: o(b^(-1/2)) |
| 2 | algebra of alpha Phi_2b - Phi_b, "iff sqrt(2)", 0.2265 | correct (add "when g_* != 0") |
| 3 | corrected zero of order b^(-2); coefficient -(x3 + J^-1 J2 x1)/2 | order correct (formal); coefficient WRONG; right one is J^-1 T_3(0)/(2 b^2), = -1/(1080 b^2) in the 1-D test |
| 4 | zero near 0, uniqueness, stability | needs qualifiers; more is provable than the draft says (all zeros are o(1/b)), uniqueness is not |
| 5 | R1 and R2 have the same mean field; nesting | correct; nesting matters only for the variance (and the cost) |
| 6 | 3 - sqrt(2), 5/2 - sqrt(2), factors 3.17 and 2.17, sandwich formula | correct in dimension one; qualifiers in matrices; a step-size offset is missing |
| 7a | momentum, two buffers | yes at leading order (frozen-gradient field); dynamics not covered |
| 7b | noise depending on the iterate | yes at leading order under hypothesis (iii) of thm:state, a known gap for finite sums |
| 7c | without replacement | no: sqrt(2) is off by the factor 1 + 3b/(2n); residual zero about -(3/2) g_*/n |
| 8 | exact 1 x 1 formula, "exponent -2" | correct; exponent -2 holds for b >= 64, not below (sign change between b = 2 and 4) |

## 1. The expansion of Phi_b: needs a qualifier

Change of variables. By 0-homogeneity Phi_b(G) = E o(sqrt(b) G + X_b). For a batch mean, eps_w = b^(-1/2),
eps_3 = rho_3 rho_2^(-3/2) = b^(-1/2) (Proposition prop:sums, `p_fourier.tex:123-128`), so the comparison density
has cubic tensor K = b^(-1/2) K_3 and xhat = b^(-1/2) g_*. Lemma lem:locate (`p_fourier.tex:45-49`:
"grad Psi(x) = J_Sigma (x - xhat) + e(x), |e(x)| <= C_A eps^3 for |x| <= A eps") at x = sqrt(b) G gives

    grad Psi(sqrt(b) G) = sqrt(b) J (G - g_*/b) + O(b^(-3/2)),   uniformly for |G| <= A/b.

So the display of the note is exact for the COMPARISON field grad Psi (Gaussian + (1/6)<K, He_3> + even terms of
size eps^2), not for Phi_b. What is proved for the true law:

- Assumption N (i.i.d., three moments, Cramer's condition; `statements.tex:42-45`): Lemma lem:edge
  (`p_cf.tex:23-27`), "sup_h |E o(X_b + h) - Phi_Sigma(h) - (1/(6 sqrt b)) D^3 Phi_Sigma(h)[K_3]| = o(b^(-1/2))".
  Hence Phi_b(G) = sqrt(b) J (G - g_*/b) + o(b^(-1/2)) on |G| <= A/b (this is the line `p_cf.tex:44`). It rests on
  Theorem 20.1 of Bhattacharya-Rao "quoted from memory" (`verification.tex:11-16`).
- Assumption B (bounded noise, lattice laws included; `statements.tex:22-30`) and a singular set of codimension
  c >= 2: Proposition prop:field (`p_codim.tex:30-36`), "sup_{|x|<=1} |E o(x+X) - int o(x+y) psi_eps(y) dy|
  <= C (eps^c + eps^3) L^(N/2)". Remainder O(b^(-min(c,3)/2) log^(N/2) b): that is O(b^(-1) log^3 b) for 2 x 3
  (c = 2), and O(b^(-3/2) log^(3/2) b) for 1 x 3 (c = 3). Only for c >= 3 is the O(b^(-3/2)) of the note proved
  (with a logarithm).
- Square matrices: Theorem thm:laplace (`statements.tex:69-71`), remainder d_eps = eps^q L^((N+1)/4), q = 8/7 for
  2 x 2. Dimension one: no rate; the law is false for lattice noise (Theorem thm:sign, `statements.tex:94-112`).

Two side remarks. (i) The noise of phase A, Exp(1) - 1, is unbounded: Assumption B does not cover the note's own
mean-field experiment, only Assumption N does. (ii) An O(b^(-3/2)) remainder for the true law is available from the
same quoted theorem with s = 5 (five moments and Cramer's condition): it is not in the repository.

Consequence for the corrected field C_b = sqrt(2) Phi_2b - Phi_b: with Phi_b = sqrt(b) J (G - g_*/b) + rho_b,
C_b(G) = sqrt(b) J G + sqrt(2) rho_2b(G) - rho_b(G) exactly, so every zero with |G| <= A/b satisfies
|G| <= |J^-1| (sqrt(2) |rho_2b| + |rho_b|) / sqrt(b): o(1/b) under Assumption N; O(b^(-3/2) log^3 b) for bounded
noise in 2 x 3; O(b^(-2) log^(N/2) b) for bounded noise when c >= 3 (normalized steps in dimension >= 3, polar steps
with |K - d| >= 2). The last one is a proved b^(-2) bound, lattice laws included.

## 2. Algebra: correct

alpha sqrt(2b) J (G - g_*/(2b)) - sqrt(b) J (G - g_*/b) = (alpha sqrt2 - 1) sqrt(b) J G - (alpha/sqrt2 - 1) J g_*/sqrt(b):
as in the note (line 54). The constant vanishes iff alpha = sqrt(2) PROVIDED g_* != 0 (for symmetric noise, or a
third cumulant in the kernel of K_3 -> g_*, every weight works). At alpha = sqrt(2) the slope is sqrt(b) J. For
general alpha the zero is (alpha/sqrt2 - 1)/(alpha sqrt2 - 1) g_*/b; alpha = 2: (sqrt2 - 1)/(2 sqrt2 - 1) = 0.22654,
and (2 sqrt2 - 1)/(sqrt2 - 1) = 4.414. Against Muon at batch 2b (equal cost) the weight 2 still leaves 0.453.
"Half-sample jackknife of b^(-1/2) Phi_b": correct, 2 (2b)^(-1/2) Phi_2b - b^(-1/2) Phi_b = b^(-1/2) C_b; R2 is the
half-sample jackknife proper (both halves), R1 uses one half.

## 3. Order of the corrected zero: order correct (formal), proposed coefficient wrong

Parity. P_j(-D) contains derivatives of orders j+2, j+4, ..., 3j, all of the parity of j, and D^k Phi_Sigma has the
parity of k+1 (Lemma lem:gauss (1), (3), `p_gauss.tex:6-11`). So T_j has parity (-1)^(j+1): T_1, T_3 even, T_2 odd.
Correct.

Stronger and cleaner consequence. At x = eps u the term eps^j D^k T_j(0)[u^k]/k! is nonzero only if j + k is odd:

    Phi_b(u/b) = b^(-1/2) A_1(u) + b^(-3/2) A_3(u) + b^(-5/2) A_5(u) + ... ,      A_1(u) = J (u - g_*),
    A_3(u) = T_3(0) + DT_2(0) u + (1/2) D^2 T_1(0)[u,u] + (1/6) D^3 Phi_Sigma(0)[u,u,u].

Only odd powers of b^(-1/2): sqrt(b) Phi_b(u/b) is a series in 1/b, which is why a Richardson step works and why no
b^(-3/2) term can appear in either zero (formally). With J2 = DT_2(0), q1(u) = (1/2) D^2 T_1(0)[u,u],
c3(u) = (1/6) D^3 Phi_Sigma(0)[u,u,u]:

- Muon: zero G*_b = x1/b + x3/b^2 + ..., x1 = g_*, x3 = -J^-1 A_3(g_*) = -J^-1 [T_3(0) + J2 g_* + q1(g_*) + c3(g_*)].
- Corrected: C_b(u/b) = b^(-1/2) J u + b^(-3/2) [ (1/2) A_3(2u) - A_3(u) ] + O(b^(-5/2))
  = b^(-1/2) J u + b^(-3/2) [ -T_3(0)/2 + q1(u) + 3 c3(u) ] + ... . The term J2 u cancels identically (the slope of
  the corrected field is sqrt(b) J up to a relative O(b^-2)); q1 and c3 are evaluated at u = O(1/b) and drop. Zero:

      G_c = J^-1 T_3(0) / (2 b^2) + (3/4) J^-1 T_5(0) / b^3 + O(b^-4),

  where Phi_b(0) = b^(-1/2) T_1(0) + b^(-3/2) T_3(0) + b^(-5/2) T_5(0) + ... . In terms of Muon's expansion:
  G_c = -(x3 + J^-1 [J2 x1 + q1(x1) + c3(x1)]) / (2 b^2).

The error of the proposed argument. "The eps^2 term changes the slope at 0 but not the location, hence the corrected
zero is -(x3 + J^-1 J2 x1)/(2 b^2)" forgets the quadratic and cubic Taylor terms in G: for Muon, u = g_* = O(1), so
q1(g_*) (curvature of the skewness term) and c3(g_*) (third derivative of the Gaussian field) enter x3 at the same
order as T_3(0) and J2 g_*. They do matter in x3; they do not matter in the corrected zero.

Independent check in dimension one, noise Exp(1) - 1, sigma = 1, kappa_3 = 2, kappa_4 = 6, kappa_5 = 24,
J = sqrt(2/pi):
- General formula T_3(0) = D^5 Phi(0) k5/120 + D^7 Phi(0) k3 k4/144 + D^9 Phi(0) k3^3/1296 with
  D^5, D^7, D^9 Phi(0) = J (3, -15, 105): T_3(0) = J (0.6 - 1.25 + 0.648148) = -J/540.
- From the Gamma law: Phi_b(g) = 1 - 2 F_b(b(1-g)); with m_b = b - 1/3 + 8/(405 b) + ..., d = b - m_b,
  f'/f(m_b) = -(2/3)/b, f''/f(m_b) = -1/b, f_b(m_b) = (2 pi b)^(-1/2) (1 + 7/(36 b)), one gets
  Phi_b(0) = -2 f_b(m_b) [d - d^2/(3b) - d^3/(6b)] = -sqrt(2/(pi b)) [1/3 + (7/108 - 8/405 - 1/27 - 1/162)/b]
  = -sqrt(2/(pi b)) [1/3 + 1/(540 b)]. Same value (it is also the coefficient c_1(0) = -1/540 of the classical
  expansion of Q(a,a)). Slope: Phi_b'(0) = 2 b f_b(b) = sqrt(2b/pi)(1 - 1/(12 b)), so J2 = -J/12 and the corrected
  slope is sqrt(2b/pi) [2 (1 - 1/(24 b)) - (1 - 1/(12 b))] = sqrt(2b/pi): the 1/b term cancels.
- Corrected zero: G_c = -1/(1080 b^2) = -9.259e-4 / b^2. JSON: b^2 x zero = -9.2517e-4 at b = 4096. With the next
  term (T_5(0) = 25 J/6048): b^2 G_c = -1/1080 + 25/(8064 b), which reproduces all 13 rows of `phaseA_1x1.json`
  within 6e-4/b^2, including the sign change between b = 2 and b = 4.
- The proposed coefficient gives -(x3 + J^-1 J2 x1)/2 = (8/405 + 1/36)/2 = +2.38e-2: wrong sign, 26 times too large.
  With q1(x1) = J/18 and c3(x1) = -J/162 added: -(-8/405 - 1/36 + 1/18 - 1/162)/2 = -1/1080. Mechanism confirmed.

What makes it a theorem. (a) E|zeta|^5 < infinity and Cramer's condition: Theorem 20.1 of Bhattacharya-Rao with
s = 5, used exactly as in Lemma lem:edge (the oscillation bound of Lemma lem:osc is unchanged), gives
sup_h |E o(X_b + h) - sum_{j<=3} b^(-j/2) T_j(h)| = o(b^(-3/2)); then every zero of C_b is
J^-1 T_3(0)/(2 b^2) + o(b^-2). With four moments only: o(b^(-3/2)). (b) No smoothness assumption on the polar map is
needed: the T_j are derivatives of Phi_Sigma, which is C-infinity with bounded derivatives for every norm (Lemma
lem:gauss (1)). (c) Without Cramer's condition the order b^-2 is NOT to be expected in general: the repository's own
Conjecture prop:lattice2 (`statements.tex:288-297`) puts a lattice term of exact order b^(-3/2) in Muon's zero, which
depends on b through the coset and does not cancel between b and 2b. For finite sums (discrete noise) only the bounds
of point 1 are available: O(b^(-3/2) log^3 b) for 2 x 3, at fixed W.

## 4. What can be said about the corrected field: needs qualifiers

- Needed on J: invertibility. Lemma lem:gauss (4) (`p_gauss.tex:12-13`): "J_Sigma is symmetric positive definite" on
  the whole space E, for every norm, as soon as the noise covariance Sigma is positive definite on E. Not merely
  semi-definite. It fails when Sigma is singular (interpolation, or fewer than Kd + 1 affinely independent gradients).
- More than the draft claims is provable (argument of this review, to be checked; three lines). Under Assumption N,
  Lemma lem:edge is uniform in the shift, so in the variable x,
  C_b = Gamma(x) + eps [T_1(sqrt2 x) - T_1(x)] + o(eps) uniformly on E, Gamma(x) = sqrt2 Phi_Sigma(sqrt2 x) - Phi_Sigma(x).
  The radial component m(t) = <Phi_Sigma(t e), e> is nondecreasing (convexity of psi_Sigma) and >= c_0 min(t, 1)
  (proof of Lemma lem:gauss (6), `p_gauss.tex:36-37`), so <Gamma(x), x/|x|> = sqrt2 m(sqrt2 t) - m(t)
  >= (sqrt2 - 1) c_0 min(|x|, 1); and T_1 is even with bounded derivatives, so |T_1(sqrt2 x) - T_1(x)| <= C min(|x|^2, 1).
  Hence for every delta > 0 and b >= b_0(delta): <C_b(G), G> > 0 for ALL |G| >= delta/b. Every zero of the corrected
  field, anywhere, is o(1/b); and when the field is continuous (noise with a density) a zero exists in that ball
  (Brouwer). In the Gaussian limit the field points outward everywhere, in every dimension and for every norm: the
  question left "to be looked at numerically in matrices" in BRIEF.md has this answer.
- Not proved: uniqueness of the zero inside the ball (it needs the expansion of the derivative D Phi_b, which a
  sup-norm Edgeworth bound does not give; true for a smooth noise density, not written). The field is not monotone:
  in the one-dimensional Gaussian limit its derivative is negative for |x| > sqrt(2 ln 2) = 1.18 (the field rises to
  0.518 then decreases to sqrt2 - 1).
- Convergence of the iteration: not proved, as the draft says. A route exists for additive noise with a density and F
  strongly convex: the corrected field is the gradient of P_b = sqrt2 psi_{xi_2b} - psi_{xi_b}, which is coercive
  (>= (sqrt2 - 1) nu(G) - const), and along the mean flow dW/dt = -C_b(grad F(W)),
  d/dt P_b(grad F(W)) = -<C_b, Hess F(W) C_b> <= -mu |C_b|^2. So the mean flow converges to the set of zeros, all
  within o(1/b). Turning it into almost sure convergence (Robbins-Siegmund) needs C_b Lipschitz; not written, not
  checked. It does not extend to noise depending on the iterate.
- Local stability on least squares. "A product of two symmetric positive definite operators has a real positive
  spectrum" is correct (J H is similar to H^(1/2) J H^(1/2)), with H: D -> D Sigma_x positive definite iff the input
  second-moment matrix is (the symbol Sigma of the brief is this matrix, not the noise covariance of J_Sigma).
  Qualifiers: the true linearization is DC_b(G_c) H, equal to sqrt(b) J H (1 + O(1/b)) only formally and only if the
  field is differentiable; for a finite sum the noise law depends on W, which adds non-symmetric terms of relative
  size O(1/b); at b < K the field is not smooth at all. So: locally asymptotically stable for b large, formally.

## 5. Same mean field for R1 and R2, role of nesting: correct

E polar(G_1) = E polar(G_2) = Phi_b as soon as the two halves have the same law, and expectation is linear: the mean
field is sqrt2 Phi_2b - Phi_b whatever the joint law of (Gbar, G_1). Nesting changes the covariance only: in the
one-dimensional Gaussian limit E|R1|^2 = 3 - sqrt2 nested, 3 with an independent b-batch (and 3b gradients).

## 6. Noise of the step: correct in dimension one, qualifiers elsewhere

- corr(Z_1 + Z_2, Z_1) = 1/sqrt2, E[sbar s_1] = (2/pi) arcsin(1/sqrt2) = 1/2, E[s_1 s_2] = 0:
  E(sqrt2 sbar - s_1)^2 = 2 + 1 - sqrt2 = 1.586; E(sqrt2 sbar - (s_1+s_2)/2)^2 = 2 + 1/2 - sqrt2 = 1.086. Correct.
- In general E|R1|^2 = r (3 - 2 sqrt2 rho), E|R2|^2 = r (5/2 - 2 sqrt2 rho), r = min(K,d),
  rho = E<polar(Z_1+Z_2), polar(Z_1)>/r in [1/2, 1/sqrt2]. Gaussian Monte Carlo (4e5 pairs): rho = 0.500 (1 x 1),
  0.637 (1 x 3), 0.589 (2 x 3), 0.701 (1 x 30). Variance relative to Muon(2b): R1 3.17, 2.40, 2.67, 2.04; R2 2.17,
  1.40, 1.67, 1.03. The factors 3.17 and 2.17 are the one-dimensional worst case.
- Sandwich formula: right, with A = D C_b(G_c) Hess F = sqrt(b) J Hess F as "slope" (in the iterate), T the number of
  averaged steps, step exponent in (1/2, 1) (3/4 here), a differentiable mean field (the step itself need not be),
  and convergence, which is not proved for the corrected step. In gradient coordinates the Hessian drops:
  Cov(grad F(Wbar)) = J^-1 S J^-1 / (b T). So relative to Muon(2b): 2 for Muon(b) at equal T, 2 S_c/S_M for R1, R2.
  Per sample Muon's variance does not depend on the batch: V/N, V = tr(J^-1 S_M J^-1) (pi/2 in dimension one).
- Missing in the formula: the offset of the mean. At step eta the stationary mean sits at
  -(1/2) A^-1 D^2 h [Sigma_eta], Sigma_eta = O(eta), away from the zero of the mean field h; it does not average out
  over chains. Checked in dimension one (b = 8, noise Exp(1) - 1, F = g^2/2, eta = 0.005, 40000 chains): R1
  -8.5e-4 +- 0.5e-4, R2 -6.0e-4 +- 0.4e-4 (predicted -8.8e-4, -6.0e-4), against a corrected zero of -8.3e-6; Muon(2b)
  -2.6e-4 against a zero of 2.1e-2. The offset is O(eta b^(-1/2)), the corrected zero O(b^-2). The tail average of
  eta_t in phase B is about 0.005 at T = 60000: the pooled "bias (runs)" of R1 and R2 is then expected to measure this
  offset, not the zero of the field, and "the stochastic runs go to these zeros" (note, line 111) holds only up to
  O(mean eta_t). The two horizons of BRIEF2 can separate them: the offset is proportional to the tail mean of eta_t.
- Break-even. One chain, N = 2bT samples: Muon(2b) has |g_*|^2/(4b^2) + V/N, the correction kappa V/N. The
  correction wins iff N > N* = 4 (kappa - 1) V b^2/|g_*|^2, that is T* = 2 (kappa - 1) V b/|g_*|^2 steps.
  Dimension one, Exp(1) - 1: N* = 123 b^2 (R1), 66 b^2 (R2). 2 x 3 with Exp(1) - 1 entries (V = 2/c_{2,3}^2 = 7.87,
  |g_*|_F = 0.464, Gaussian-limit kappa): N* = 244 b^2 (R1), 98 b^2 (R2), i.e. 122 b and 49 b steps. With a free batch
  size Muon reaches the same error at batch b' >= |g_*| sqrt(N/((kappa - 1) V)): the correction buys a small bias at
  a small batch, not a better rate.
- Last iterate (not averaged): variance ratio to Muon(2b) is sqrt2 S_c/S_M = 2.24 (R1), 1.54 (R2) in dimension one.

## 7. Does sqrt(2) survive

(a) Momentum, two buffers: yes at leading order, for the frozen-gradient field. Proof of Theorem thm:beff
(`p_cf.tex:54-61`): N_w = (1/b) sum_{i<=b} Y_i with Y_i = sum_k w_k zeta_{k,i} i.i.d., covariance rho_2 Sigma, third
cumulant rho_3 K_3. The half-batch buffer is the mean of b copies of Y, the full-batch buffer (M_1 + M_2)/2 the mean
of 2b copies: the static argument applies verbatim with zeta replaced by Y. Slope sqrt(b) rho_2^(-1/2) J, offset
(rho_3/rho_2) g_*/b = g_*/b_eff, b_eff = b (1 + beta + beta^2)/(1 - beta^2) (checked:
rho_3/rho_2 = (1 - beta^2)/(1 + beta + beta^2)); both scale with b as required. Not covered: the dynamics
(Theorem thm:conv is for the plain step), and other placements of the momentum (an average of the corrected
directions has the batch-b field, not the buffered one). With momentum R2 needs two buffers only.
(b) Noise depending on the iterate: yes at leading order, conditionally. In (eq:hb) (`p_state.tex:3-6`) the same
Sigma(W), K_3(W) enter both batch sizes at the same W, so the cancellation is pointwise and zeros satisfy
|W - W_*| = o(1/b). Condition: hypothesis (iii) of Theorem thm:state, proved for linear noise models only; for finite
sums it is a recorded gap (`verification.tex:99-101`). Order b^-2: not covered (discrete noise, point 3 (c)).
(c) Without replacement: no. Proposition prop:worclass (`p_wor.tex:2-5`): T = b xi_{n,b}/h, h^2 = b(n-b)/n, cubic
tensor (1 - 2p) K_3/h, p = b/n. Slope sqrt(b/(1-p)) J, zero (1 - 2p) g_*/b. Ratio of slopes
sqrt2 sqrt((1-p)/(1-2p)), not sqrt2; ratio of offsets 2 (1-2p)/(1-4p), not 2. The weight that cancels the first
order is sqrt2 (1-2p)^(3/2) / ((1-4p)(1-p)^(1/2)) = sqrt2 (1 + 3b/(2n) + ...). With sqrt2 the first-order zero is
-(3/2) g_*/n (1 + O(b/n)): small against Muon (ratio 3b/n to batch 2b) but independent of b, and above the formal
b^-2 term as soon as b^2 > n |J^-1 T_3(0)|/(3 |g_*|) (b >= 2 for n = 2000 in the scalar example). The no-table
methods of phases B-D sample with replacement (DECISIONS.md), so the experiments are not affected.

## 8. Exact 1 x 1 formula and exponent: correct

sign(g + Gamma/b - 1) = +1 iff Gamma > b(1 - g); the law is continuous: E sign = 1 - 2 P(Gamma(b,1) < b(1-g)), and
`gammainc` is the regularized lower function (`phaseA_mean_field.py:44-46`). Zeros recomputed with 50 digits (mpmath):
relative difference to the JSON 2e-11 (b = 4), 1e-7 (b = 1024), 1.3e-6 (b = 4096). Local exponents of |zero|:
1.92, 1.96, 1.98, 1.990, 1.995, 1.998, 1.999 from b = 32 -> 64 to 2048 -> 4096; b^2 x zero -> -1/1080. "Exponent -2"
is supported for b >= 64 (the fit of `analyze.py:72`). Below, there is no power law: the zero is positive at b = 1, 2
and negative from b = 4, and |zero| grows from b = 4 to b = 8. The value quoted at b = 4 (8.0e-6) is 7 times below
the asymptote 9.26e-4/b^2 because it sits next to the sign change, and it is compared with Muon at batch 4, not at
batch 8 (equal cost): b = 16 or 64 would be a fairer display. Muon's zero: b g = 1/3 - 8/(405 b) - ... reproduced.

## (A) Replacement for the "Status" paragraph of Section 1 (101 words)

    \emph{Status.} \emph{Proved} (Lemmas \texttt{lem:edge}, \texttt{lem:gauss}; i.i.d.\ noise independent of the
    iterate, three moments, Cram\'er's condition): the remainders above are $o(b^{-1/2})$, hence every zero of the
    corrected field is $o(1/b)$, and one exists if the noise has a density. For bounded noise, lattice or not, zeros
    within $O(1/b)$ are $O(b^{-3/2}\log^3b)$ for $2\times3$ matrices (Proposition \texttt{prop:field}); in dimension
    one lattice noise is excluded. \emph{Formal} (Edgeworth to third order; five moments): the zero is
    $J^{-1}T_3(0)/(2b^2)$, equal to $-1/(1080\,b^2)$ in the exact dimension-one case. \emph{Observed only}: the matrix
    cases. \emph{Not proved}: uniqueness, convergence of the iteration (a difference of two subgradients). Prior art:
    not found.

("every zero ... is o(1/b)" uses the radial argument of point 4, which is new in this review: if it is not
re-checked, write "every zero with $|G|\le A/b$" and drop "and one exists if the noise has a density".)

## (B) The formal order-b^-2 argument, for the note

    \emph{Why $b^{-2}$ (formal).} The Edgeworth terms alternate in parity and $\polar$ is odd:
    $\E\,\polar(x+\sqrt b\,\xi_b)=\sum_{j\ge0}b^{-j/2}T_j(x)$, $T_0=\Phi_\Sigma$, $T_j$ of parity $(-1)^{j+1}$; at
    $G=u/b$ only odd powers remain, $\Phi_b(u/b)=b^{-1/2}J(u-g_\ast)+b^{-3/2}A_3(u)+O(b^{-5/2})$ with $A_3(0)=T_3(0)$.
    Hence $\sqrt2\,\Phi_{2b}-\Phi_b=b^{-1/2}Ju+b^{-3/2}\big(\tfrac12A_3(2u)-A_3(u)\big)+O(b^{-5/2})$ vanishes at
    $G=J^{-1}T_3(0)/(2b^2)+O(b^{-3})$: no $b^{-3/2}$ term, and the $1/b$ correction of the slope cancels
    ($\mathrm{Exp}(1)-1$ in dimension one: $T_3(0)=-J/540$, zero $-1/(1080\,b^2)$).

## (C) Errors in Section 1 of the draft, with corrected sentences

C1 (lines 49-55, wrong lemma and wrong remainder). Lemma lem:locate is about the comparison field; for Phi_b the
proved remainder is o(b^(-1/2)). Corrected:

    The expansion behind the first-order law (master document, Lemmas \texttt{lem:edge} and \texttt{lem:gauss}) then
    gives, uniformly for $|G|\le A/b$,
    \[
    \Phi_b(G)=\sqrt b\,J\Big(G-\frac{g_\ast}{b}\Big)+\rho_b(G),\qquad
    \alpha\,\Phi_{2b}(G)-\Phi_b(G)=(\alpha\sqrt2-1)\sqrt b\,JG-\Big(\frac{\alpha}{\sqrt2}-1\Big)\frac{Jg_\ast}{\sqrt b}
    +\alpha\rho_{2b}(G)-\rho_b(G),
    \]
    where $\rho_b=o(b^{-1/2})$ is proved, and $\rho_b=O(b^{-3/2})$ holds for the Edgeworth comparison field
    (Lemma \texttt{lem:locate}) and, formally, for $\Phi_b$,

C2 (line 57, "if and only if"). Corrected: "When $g_\ast\ne0$ the constant term vanishes if and only if
$\alpha=\sqrt2$;".

C3 (lines 57-58, "the zero moves from $g_\ast/b$ to $O(b^{-2})$" stated as a consequence of the lemma). Corrected:
"the slope is then $\sqrt b\,J$, that of Muon at batch $b$, and the zero moves from $g_\ast/b$ to $o(1/b)$ (proved),
formally to $J^{-1}T_3(0)/(2b^2)$."

C4 (line 56, minor). "(Muon stops where $\nabla F=g_\ast/b$)" -> "(to first order Muon stops where
$\nabla F=g_\ast/b$)".

C5 (lines 60-61, Status). "The cancellation of the $1/b$ term follows from the first-order law under its hypotheses
(... Cram\'er's condition or a bounded lattice law)". Two errors: it follows from the expansion of the field, not from
the law (the zeros of $\Phi_b$ and $\Phi_{2b}$ do not determine the zeros of a combination); and "a bounded lattice
law" is neither the hypothesis of the repository (bounded noise, lattice or not, in every size except $1\times1$,
where lattice noise breaks the law: Theorem thm:sign) nor satisfied by the note's own noise ($\mathrm{Exp}(1)-1$ is
unbounded). Corrected: first two sentences of (A).

C6 (lines 61-63, Status). "The order $b^{-2}$ is what the lemma gives for the Edgeworth comparison density". The lemma
gives an upper bound; the comparison density stops at order $\varepsilon^2$ and does not contain $T_3$, the term that
sets the coefficient of the true zero. "it is not proved for a general law" is too weak on one side (it is proved up
to a logarithm for bounded noise when the singular set has codimension at least 3, e.g. $1\times3$) and too kind on
the other (for lattice noise in codimension 2 the repository's Conjecture prop:lattice2 predicts $b^{-3/2}$).
Corrected: the "Formal" sentence of (A), with (B).

C7 (line 43, notation). The direction is called $O$ and the remainders $O(b^{-3/2})$ three lines below: rename the
direction ($R$, as in "R1", "R2").

Not errors: "two estimators with the same mean" (line 46); the value 0.2265 and the factor
$(2\sqrt2-1)/(\sqrt2-1)$ (lines 58-59); "Convergence of the iteration to this zero is not proved: the step is a
difference of two subgradients, not a subgradient" (lines 63-64).

Outside Section 1, same family: the table of Section 2 says "where it stops: $\nabla F=o(1/b)$ (derived)" for R1/R2,
which presupposes convergence (write "zero of its mean field"); line 111 "The stochastic runs go to these zeros" needs
the step-size offset of point 6; line 99 quotes b = 4 (point 8).

## Checks run for this review

Scripts in the session scratchpad (not kept in the repository), system python3, one core:
1. `phaseA_1x1.json` against b^2 G_c = -1/1080 + 25/(8064 b): agreement on the 13 rows (residual about 5e-4/b^2);
   Phi_b(0) sqrt(pi b/2) = -1/3 - 1/(540 b) + 25/(6048 b^2) confirmed with mpmath (b = 100, 1000); slope
   1 - 1/(12 b) confirmed; roots recomputed with 50 digits.
2. Gaussian Monte Carlo of the step second moments (4e5 pairs; sizes 1x1, 1x3, 2x3, 1x30, 4x4): values of point 6.
3. One-dimensional sign iteration at constant step (40000 chains, 90 s): offsets of point 6.
4. E nuclear norm of a 2 x 3 Gaussian matrix = 3.024 (2e6 samples), c_{2,3} = 0.504, for the break-even.
Not checked: the text of Theorem 20.1 of Bhattacharya-Rao (quoted from memory in the repository as well); the
Robbins-Siegmund route of point 4; the 2 x 3 and finite-sum numbers of the note (not final).
