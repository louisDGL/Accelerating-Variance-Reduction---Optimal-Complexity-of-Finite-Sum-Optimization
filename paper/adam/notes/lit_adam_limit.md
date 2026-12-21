# Where do Adam-type methods converge under stochastic noise? Literature check (agent L1)

Status: SECOND VERSION (2026-12-21, 16:40 CET; first version by an interrupted predecessor at 15:48, re-verified
and completed here). Not reviewed. Tags: [rendered p. N] = read on a rendered page of the PDF; [text p. N] =
located with pdftotext only; [abstract] = arXiv API abstract only. Notation as in `paper/adam/process/BRIEF.md`
(beta1, beta2, eps, phi = stationary mean of m/(sqrt(v)+eps)); "c" = (1-beta1)(1-beta2)/(1-beta1 beta2).

## Q1 (H1): limit of Adam with fixed beta1, beta2, decreasing steps = zero of the stationary mean field?

Verdict: **PUBLISHED as a characterization (with eps > 0, beta1^2 < beta2); the reading of the zero as a location
statistic between median and mean, and the Student-statistic reading, NOT FOUND.**

- Dereich, Jentzen, Kassing, "ODE approximation for the Adam algorithm: general and overparametrized setting",
  arXiv:2511.04622 (2025). [rendered pp. 3-5, 7]
  - Def. 1.3, eq. (8): `f^(j)(theta) = (1-alpha) E[ [((1-beta) sum_{k=-inf}^0 beta^{-k} |X^(j)(U_k,theta)|^2)^{1/2}
    + eps]^{-1} sum_{k=-inf}^0 alpha^{-k} X^(j)(U_k,theta) ]` (alpha = beta1, beta = beta2, X = minus the
    stochastic gradient): exactly our phi, eps > 0. Standing assumption alpha < sqrt(beta) (p. 3).
  - Thm 1.5 is ONLY an ODE approximation: eps > 0, alpha in [0,1), beta in (alpha^2,1), non-summable decreasing steps
    with (10) `sup_eps liminf_n gamma_n^{-1} gamma_{n+ceil(eps/gamma_n)} > 0`, locally p-regular innovation:
    (i) `sup_{0<=t_n-t_N<=T} |theta_n - Psi_{t_n-t_N}(theta_N)| 1{|theta_N|<=R} -> 0` in probability; (ii) a.s. if
    `sum gamma_n^{1+p/3} < inf`. Cor. 1.9: on {limsup |theta_n| < inf} the interpolation is a.s. an asymptotic
    pseudo-trajectory of the flow of f.
  - Cor. 1.10 (p. 5): if theta_n -> theta_inf in probability on an event Omega_0, then
    `P({f(theta_inf) != 0} cap Omega_0) = 0`. Convergence is proved only under extra structure: Cor. 1.11 (the flow
    converges to theta* uniformly on a compact D visited infinitely often), Cor. 1.12-1.13 [text p. 6] (a Lyapunov
    function; e.g. `<f(theta), grad R(theta)> < 0` or `f = grad R = 0` on an invariant set), Thm 2.1 (p. 7,
    degenerate noise: `E|X^(i)|^3 <= C1 |grad R|^{p1}`, `P(|X^(i)|^2 < C2 |grad R^(i)|^{p2}) <= q < sqrt(beta)`,
    i.e. noise vanishing at the minima). p. 3: "the Adam vector field need not possess a gradient-like structure.
    Consequently, the Adam algorithm may fail to converge."
- Dereich, Do, Jentzen, von Wurstemberger, "Adam symmetry theorem: characterization of the convergence of the
  stochastic Adam optimizer", arXiv:2511.06675 (v2, 2026). [rendered pp. 6, 8-9, 16-17, 29-30, 48, 75-76]
  - Thm 3.2 (p. 48): with minibatch size M, beta1 in (0,1), beta2 in (beta1^2,1), eps > 0: a limit in probability is
    a zero of `f_i(theta) = lim_N E[(1-beta1) sum_{n<=N} beta1^n g_n / (eps + sqrt((1-beta2) sum_{n<=N} beta2^n g_n^2))]`.
  - Thm 1.1 (Adam symmetry theorem, p. 6): data X_{n,m} with values in {v, w} (two points of R^d),
    `L(theta,x) = ||theta - x||^2`, beta1 in (0,1), beta2 in (beta1^2,1), eps, p > 0, non-increasing steps with
    `limsup((gamma_n)^{-2}(gamma_n - gamma_{n+1}) + sum_{m>=n} gamma_m^p) = 0`: equivalent are (i) `(E||Theta_n^{0,M} -
    vartheta||^p)^{1/p} <= c sqrt(gamma_n)` for all M, n; (ii) `limsup_n E[min{1, ||Theta_n^{0,M} - vartheta||}] = 0`
    for all M; (iii) X_{1,1} is symmetrically distributed.
- Barakat, Bianchi, "Convergence and dynamical behavior of the ADAM algorithm for nonconvex stochastic
  optimization", arXiv:1810.02263 (SIAM J. Optim. 2021). [rendered p. 8] Algorithm 5.1 lets the momentum
  parameters vary: Assumption 5.1 iv) `gamma_n^{-1}(1-alpha_n) -> a`, `gamma_n^{-1}(1-beta_n) -> b`, `0 < b < 4a`;
  Thm 5.2: if the iterates are a.s. bounded, `d(x_n, S) -> 0` a.s. (S = critical points of F). **So the bias is a
  fixed-(beta1, beta2) phenomenon: when 1-beta1, 1-beta2 vanish at the rate of the step, the limit is critical.**
- Dereich, Jentzen, "Convergence rates for the Adam optimizer", arXiv:2407.21078 (2024) [text: abstract] (introduces
  the Adam vector field); Dereich, Jentzen, "Central limit theorem for the averaged Adam optimizer", arXiv:2606.21433
  (2026) [abstract]: CLT at rate n^{-1/2} around "an attracting zero of the Adam vector field".

Difference with H1: (i) eps > 0 everywhere; (ii) no identification of the zero as a location (median at beta2 = 0,
mean as beta2 -> 1), no Student reading; (iii) no explicit leading-order value (see Q2).

## Q2 (H2, H3): published formula for the gradient at Adam's limit under skewed noise?

Verdict: **NOT FOUND (no explicit leading-order constant, no kappa_3, no factor c). PARTIALLY PUBLISHED: the order
O((1-beta2)/M) as an UPPER bound with non-explicit constants, in a large-batch regime M >> eps^{-3}; numerical zeros
versus skewness; an explicit O(1-beta2) term for periodic rare arrivals (Kar, see Q4).**

- Dereich et al. 2511.06675, Thm 1.2 (Adam error bounds, p. 8): bounded i.i.d. data, L in C^2, eps > 0, strongly
  convex objective, iterates a.s. in the ball of radius p: there exist constants (c_beta) such that for all M, n and
  beta in (0,1) x [1/p, 1) with beta1^2 < beta2,
  `(E||Theta_n^{0,M,beta} - vartheta||^p)^{1/p} <= c_0 M^{-1} (1 - beta2 1_{[c_0,inf)}(M)) + c_beta sqrt(gamma_n)`
  (c_0 = the constant at beta = (0,0), so independent of beta1, beta2; depends on eps and the data). The factor
  (1-beta2) is claimed only for M >= c_0; p. 9: the first term "can in many cases not be omitted (cf. item (iii)
  in Theorem 1.1)".
- Same paper, Lemma 2.7 (p. 30; Setting 2.2 p. 16: alpha = beta1, beta = beta2 in (alpha^2,1), chi = strong
  convexity constant, f_M = Adam field of the minibatch mean, eq. (14)): with rho = radius of V, `varrho >=`
  bounds on first and second derivatives of L, B = BDG constant for the third moment, delta and bold-M such that
  `P(|sqrt(M) X_M^{1,i}(vartheta)| <= sqrt(delta)) <= beta^{3/2}/2` for M >= bold-M, and
  `calM = 18 rho^{-1} beta^{-5/2} (1-beta) eps^{-2} varrho^3 delta^{-3/2} (delta + 6(B+3) varrho^2) (eps+varrho)^2 (eps chi)^{-1}`,
  there are theta_M in V with (i) `f_M(theta_M) = 0` for M >= max{bold-M, calM, 64 d^2 varrho^2 (...)^2 (eps+varrho)^4
  (eps chi)^{-2}} and (ii) `||theta_M - vartheta|| <= rho calM / M` for all M. So: an explicit but crude UPPER bound,
  proportional to (1-beta2) eps^{-3} as eps -> 0, uniform over the data law (no third moment except through B and
  the anti-concentration constant delta), independent of beta1 beyond beta1^2 < beta2; (ii) is empty for
  M <= calM. Lemma 2.3 (p. 17) linearizes the field for small variance as `eps E[Y_0] / (eps + |E[X_0]|)^2`:
  their analysis lives where eps dominates the noise, the opposite of H2 (eps << sigma/sqrt(b)).
- Same paper, Sec. 5.3 (pp. 75-76): numerical zeros of the Adam field against the skew-normal shape parameter
  alpha in {-6,...,6} (M = 1, beta1 in {0.6, 0.9}, beta2 in {0.9, 0.95}, eps = 1e-8, Figs 9-14) and against beta2
  (Fig. 8); Fig. 5 (p. 75): zero versus P(X = -1) for two-point data. Numerical only, no formula. "skew" occurs
  nowhere else in the 94 pages [text].
- Zhang et al. 2022 (below): neighbourhood O(sqrt(D0)) in gradient norm, shrinking to 0 as beta2 -> 1 (no rate).
- Kim, "Second-moment memory in coordinatewise Adam", arXiv:2608.15824 (2026). [rendered p. 2; text pp. 3-4] Oracle
  (4): `xi = -Gamma` w.p. rho, `rho Gamma / beta2` w.p. beta2, with rho = 1-beta2, Gamma = sigma sqrt(beta2/rho)
  (mean 0, variance sigma^2, skewed). Thm 1 (any predictable offset eps_t >= 0) bounds E[(u_t)^+],
  u_t = m_t/(sqrt(v_t)+eps_t), at true gradient mu > 0; Cor. 1 (beta1 = 0): `<= 12 M2^{-1/2}` + transient,
  M2 = 1/(1-beta2). A progress bound under one skewed law, not a fixed point.
- Searches for an explicit expansion (queries 1-6 below) returned nothing else.

## Q3 (H10): a potential when beta1 = beta2? Why does beta1 = beta2 work?

Verdict: **NOT FOUND for the potential / convexity / weighted geometric median statement.** Published around
beta1 = beta2:
- Orvieto, Gower, "In search of Adam's secret sauce", arXiv:2505.21829 (2025). [rendered pp. 8-9; predecessor]
  Thm 4.1: with beta = 1/(1+lambda) the online Gaussian variational problem (4) is solved by
  `m_{k+1} = beta m_k + (1-beta) g_{k+1}`, `sigma^2_{k+1} = beta sigma_k^2 + beta(1-beta)(m_k - g_{k+1})^2`; eq. (9):
  `d_k = m_k / sqrt(m_k^2 + beta EMA_beta[(m_{k-1}-g_k)^2]) = sign(m_k)/sqrt(1 + sigma_k^2/m_k^2)` ("Adam may be
  interpreted as an adaptive mollified variant of Signum, where the mollification depends on the local
  noise-to-signal ratio"); eq. (12) and Sec. C.2: this form holds "if and only if beta1 = beta2". Empirical: beta1 =
  beta2 near optimal. No potential, no limit point.
- Fernandez-Hernandez et al., "Why beta1 = beta2 is dynamically special in Adam", arXiv:2601.21739 (v4, 2026).
  [abstract] Deterministic continuous time: a magnitude-lag term proportional to (tau2 - tau1) d log|g|/dt vanishes
  iff beta1 = beta2. Noise-free; no potential.
- Liu, "Adam converges in nonsmooth nonconvex optimization", arXiv:2606.22326 (2026) [text] uses beta1 = beta2;
  Nguyen, "How to set beta1, beta2 in Adam: an online learning perspective", arXiv:2510.03478 (ALT 2026) [abstract].
- Bound used by H10: Reddi et al. 2018, App. C, p. 15 [rendered]: by Cauchy-Schwarz
  `m_{t-1} <= (1-beta1) sqrt(beta2/((1-beta2)(beta2-beta1^2))) sqrt(v_{t-1})`, i.e. H10's constant; for
  beta1 = beta2 it equals 1 (|m| <= sqrt(v)), a special case nobody states separately as far as found.

## Q4 (H8): rare classes at Adam's / sign descent's fixed point

Verdict: **PARTIALLY PUBLISHED: sign-descent threshold and RMSProp with PERIODIC arrivals in closed form (Kar);
random arrivals and beta1 > 0 only numerically.**
- Kar, "Why adaptive optimizers underestimate rare tokens: biased fixed points in the softmax output layer",
  arXiv:2609.37535 (2026, preprint, 10 pp.). [rendered pp. 3-5, 7]
  - Unigram model (Sec. 4.1): output bias b in R^V, minibatch of B tokens i.i.d. from q, `g_t = p(b_t) - c_t/B`,
    `pi_i = 1-(1-q_i)^B`.
  - Thm 3 (sign descent, `sign(0) = 0`): `E[b_{t+1,i} - b_{t,i} | F_t] <= -eta(1 - 2 pi_i)` and a.s.
    `limsup (b_{t,i} - b_{0,i})/t <= -eta(1 - 2 pi_i)`; `b_{t,i} = b_{0,i} - eta t` if q_i = 0.
  - Thm 4 (RMSProp, eps = 0, beta1 = 0; (A1) arrival exactly once every N >= 2 steps, q_i = 1/(NB), q_i B < 1;
    (A2) log-partition constant over a period, small eta): (i) v converges to an N-periodic orbit, change of log p_i
    per period `Delta(x) = -eta(sum_{n=1}^{N-1} vbar_n^{-1/2} - (x-1) vbar_0^{-1/2})`,
    `vbar_0 = ((1-beta2)(x-1)^2 + beta2 - beta2^N)/(1-beta2^N)`, `vbar_n = beta2^n vbar_0 + 1 - beta2^n`, x = a/p,
    a = 1/B; (ii) `Delta(N) < 0` for N >= 3; (iii) unique stable zero x* > N, `p* < q_i`, `p*/q_i = N/x*` depends
    only on N, beta2 (not on eta); (iv) N -> inf, beta2 = 1 - kappa/N: `p*/q_i -> rho(kappa) = kappa/(2(e^{kappa/2}-1))`.
    Text: `rho = 1 - kappa/4 + O(kappa^2)`, `kappa = N(1-beta2) = (1-beta2)/(q_i B)`.
  - Prop. 5: (a) SGD: fixed point p = q_i, stable; (b) AMSGrad (beta1 = 0): fixed point p = q_i; (c) sign descent:
    change -eta(N-2) per period, no fixed point for N >= 3. "Theorem 4 does not address beta1 > 0, random arrivals".
  - Sec. 5.2 (p. 5), single token, random arrivals (prob. 1/N per step), beta2 = 0.99: "for kappa < 1 the results
    remain close to the periodic prediction (mean deviation -0.078), whereas for kappa >= 2 the logit [...] lies
    well below it (mean deviation -5.88)"; Adam with beta1 = 0.9 differs by at most 0.06 (periodic). Unigram model
    (V = 5000, Zipf, eps = 1e-12): "For 0.2 <~ kappa <~ 1 it [the bias] is slightly positive (below 0.2 it is
    smaller), while for large kappa it exceeds log rho(kappa)".
  - Sec. 7 (p. 7): theory assumes "a single bias coordinate, periodic arrivals, beta1 = 0, eps = 0, and (A2)"; "A
    positive eps also suppresses the effect once sqrt(v) falls below eps."
  - Difference with H8/H11: H8 predicts `(1-beta2)/(2 q B)` (beta1 = 0, random arrivals), twice Kar's periodic
    first-order term kappa/4; Kar's single-token random-arrival deviation (-0.078 for kappa < 1) is of the sign and
    size of this factor 2, and his kappa >= 2 collapse matches the faster-than-periodic collapse of H11. **But his
    unigram run shows a slightly POSITIVE bias for 0.2 <~ kappa <~ 1: a point for the verifiers of H8.**
- Stollenwerk, Stollenwerk, "Better embeddings with coupled Adam", arXiv:2502.08441 (ACL 2025). [rendered p. 4]
  Eq. (18) `E[v_i] proportional to p_i` (fit A ~ 1e-4, eq. (19)) explains the collective shift of embeddings (17);
  Coupled Adam replaces v_i by its vocabulary average (24). Second moments, not the fixed point of p_i.
- Kim 2026 (Q2): one rare large gradient (probability 1-beta2) suppresses progress, O(M2^{-1/2}).
- Kunstner et al. 2024 (arXiv:2402.19449): see the sub-search table (rare classes slow under GD).

## Q5: AdaShift and ADOPT (decorrelating v from g)

- Zhou et al., "AdaShift: decorrelation and convergence of adaptive learning rate methods", arXiv:1810.00143 (ICLR
  2019). [rendered pp. 5-6; predecessor] Sec. 3.3: "the net update factor for the gradient with large magnitude is
  smaller than these with small magnitude [...] a direct consequence of inappropriate correlation between v_t and
  g_t". Thm 5 ("Decorrelation leads to convergence"): beta1 = 0, v_t with a fixed law independent of g_t => "the
  expected net update factor for each gradient is identical". Algorithm 1:
  `m_t = sum_{i<n} beta1^i g_{t-i} / sum_{i<n} beta1^i`, `v_t[i] = beta2 v_{t-1}[i] + (1-beta2) phi(g_{t-n}^2[i])`,
  `theta_t[i] = theta_{t-1}[i] - alpha_t m_t[i]/sqrt(v_t[i])`.
- Taniguchi et al., "ADOPT: modified Adam can converge with any beta2 with the optimal rate", arXiv:2411.02853
  (NeurIPS 2024). [rendered pp. 6-7; predecessor] Algorithm 1: `v_t = beta2 v_{t-1} + (1-beta2) g_t^2`,
  `m_{t+1} = beta1 m_t + (1-beta1) g_{t+1}/max{sqrt(v_t), eps}`, `theta_t = theta_{t-1} - alpha_t m_t`. Intro: the
  non-convergence "stems from the correlation between the second moment estimate and the current gradient".
  Thm 4.1: `min_t E[||grad f||^{4/3}]^{3/2} <= O(1/sqrt T)` with constant step Theta(1/sqrt T).
- Consequence (our derivation, not stated by the authors): in ADOPT, `E[g_t / max(sqrt(v_{t-1}), eps) | F_{t-1}] =
  grad f / max(sqrt(v_{t-1}), eps)`, so the frozen-parameter mean field is a positive diagonal rescaling of grad f,
  zero only at grad f = 0. AdaShift states the analogue only for beta1 = 0 (Thm 5).

## Q6: role of eps and of the bias corrections

- Dereich et al. (2407.21078, 2511.04622, 2511.06675): eps in (0,inf) in every theorem; the field includes eps;
  Lemma 2.7's constants grow like eps^{-3}; the bias corrections [1-beta1^n]^{-1}, [1-beta2^n]^{-1} are in the
  iteration (eqs. (1), (6) of 2511.06675 [rendered pp. 6, 8]) and disappear from the field (they tend to 1).
- Kar: eps = 0 and no bias correction in Thm 4 and the single-token runs (App. B [text p. 10]); eps = 1e-12 in the
  unigram runs; eps > 0 "suppresses the effect once sqrt(v) falls below eps" (p. 7).
- Zhang et al. 2022: eps >= 0 arbitrary, "including 0"; bias correction replaced by a special initialization
  [text pp. 3-4]. Reddi et al.: no eps in the counterexample (p. 14). Kim: any predictable offset eps_t >= 0.
  Barakat-Bianchi: eps > 0, bias corrections r_n, rbar_n adapted to time-varying alpha_n, beta_n (p. 8). ADOPT:
  max{sqrt(v), eps}.
- Not found: any statement of how eps moves the zero of the field between the eps-dominated regime (SGD-like,
  unbiased, Dereich et al.) and the scale-invariant regime eps -> 0 (H2).

## Q7: are bounded rules with finite memory necessarily biased for some skewed law? (note O1)

(Sub-search in progress; see the end of this file when completed.)

## Reddi, Kale, Kumar 2018, "On the convergence of Adam and beyond" (arXiv:1904.09237, ICLR 2018)

- Thm 3 (p. 5) [rendered]: "For any constant beta1, beta2 in [0,1) such that beta1 < sqrt(beta2), there is a
  stochastic convex optimization problem for which ADAM does not converge to the optimal solution."
- Proof, App. C (pp. 14-15) [rendered]: on [-1,1], `f_t(x) = Cx` w.p. `p := (1+delta)/(C+1)`, `-x` w.p. 1-p;
  `F(x) = delta x`, x* = -1; step `Delta_t = -alpha_t (beta1 m_{t-1} + (1-beta1) g_t)/sqrt(beta2 v_{t-1} +
  (1-beta2) g_t^2)` (no eps); Lemma 1: for C large enough (function of beta1, beta2, delta), `E[Delta_t] >= 0`.
  Mechanism in the proof: the rare large gradient normalizes itself, `T1 >= -1/sqrt(1-beta2)` (12), while the
  frequent -1 pushes the wrong way with weight `(1-beta1)/sqrt(beta2 E v_{t-1} + 1-beta2)` (Jensen), with
  `E[v_{t-1}] <= (1+delta)C` (14): a push of order C^{-1/2} against p/sqrt(1-beta2) ~ 1/(C sqrt(1-beta2)).
- Experiment (p. 7) [rendered]: `f_t(x) = 1010x` w.p. 0.01, `-10x` otherwise; beta1 = 0.9, beta2 = 0.99 [text p. 6];
  Adam's iterate converges to x = 1 (the worst point), AMSGrad to x* = -1.
- This is a skewed two-point law, the law used in the proof of note O1 (Lemma 1). Order of magnitude with H3's
  formula (outside its regime, since the rare-atom probability 0.01 equals 1-beta2): xi in {1009.8, -10.2},
  E xi^2 ~ 1.03e4, E xi^3 ~ 1.03e7, c = 0.00917, `c E xi^3/(2 E xi^2) ~ 4.6` >> true gradient 0.2 (our computation).
- Published explanations: correlation of v_t with g_t (AdaShift Sec. 3.3; ADOPT intro); (beta1, beta2) chosen
  before the problem (Zhang et al. 2022, Sec. 4 [text p. 7]); rare tokens are "an instance of that construction",
  Thm 4 "gives the corresponding fixed point in closed form" (Kar p. 7); second-moment memory of a rare outlier
  (Kim 2026); non-symmetric data (Dereich et al., Thm 1.1, quadratic loss).

## Zhang, Chen, Shi, Sun, Luo 2022, "Adam can converge without any modification on update rules" (arXiv:2208.09632, NeurIPS 2022)

- Thm 3.1 (p. 6) [rendered]: finite sum of n terms, random reshuffling (Algorithm 1, epochs k, inner index i
  [text p. 4]), class F^{n,f*}_{L,D0,D1} (D0 = additive constant of the affine variance bound, Assumption 2.2);
  `beta1 < sqrt(beta2) < 1`, beta2 >= gamma_1(n), `eta_k = eta_1/sqrt(n k)`:
  `min_{k in [k_m,T]} E{min[sqrt(2 D1 d/D0) ||grad f(x_{k,0})||_2^2, ||grad f(x_{k,0})||_2]} = O(log T/sqrt T) +
  O(sqrt(D0))`. Remark 1: gamma_1(n) ~ 1 - O((1-beta1^n)/(n^2 rho)), empirically ~ 1 - O(n^{-3}). Remark 3: the
  O(sqrt(D0)) term "vanishes to 0 as beta2 goes to 1" (constant F4, Remark G.14 [text p. 65]). Cor. 3.2: D0 = 0
  (strong growth) gives convergence to critical points. Prop. 3.3 [text p. 7]: divergence for small beta2.
- Relation to us: an upper bound on a neighbourhood in gradient norm, no noise moment beyond D0, no skewness;
  beta1 < sqrt(beta2) is a proof condition (= boundedness of m/sqrt(v), as in Reddi's Cauchy-Schwarz bound).
