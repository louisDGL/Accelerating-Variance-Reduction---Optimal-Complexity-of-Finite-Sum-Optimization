# Where do Adam-type methods converge under stochastic noise? Literature check (agent L1)

Status: THIRD VERSION (2026-12-22, L1 resumed a third time; drafts of 2026-12-21 15:48 and 16:39 checked and
completed). Not reviewed. Tags: [r] read on a rendered page of the PDF by an L1 agent; [r+] re-read on the rendered
page on 2026-12-22 by the present agent; [r*] read on a rendered page on 2026-12-22 by one of the two helper
sub-agents of L1 (verbatim quotes in their temporary notes, not re-read by L1); [t] located with pdftotext only;
[abs] abstract or publisher metadata only. Notation as in `paper/adam/process/BRIEF.md` (beta1, beta2, eps,
phi = stationary mean of m/(sqrt(v)+eps)); c = (1-beta1)(1-beta2)/(1-beta1 beta2).

## Verdicts in one place

| Q | Verdict | Closest source |
|---|---|---|
| Q1 (H1) | zero of the Adam vector field: PUBLISHED (eps > 0, beta1^2 < beta2); median end (sign, beta2 = 0): PUBLISHED; median-to-mean interpolation in beta2: NOT FOUND | Dereich-Jentzen-Kassing 2511.04622; Dereich-Do-Jentzen-von Wurstemberger 2511.06675 |
| Q2 (H2, H3) | explicit leading-order constant (kappa_3, factor c): NOT FOUND; O((1-beta2)/M) as an upper bound with non-explicit constants: PUBLISHED | 2511.06675 Thm 1.2, Lemma 2.7 |
| Q3 (H10) | convex potential / weighted geometric median: NOT FOUND; "v >= m^2 for all sequences iff beta1 = beta2": PUBLISHED | Zhou et al. 2609.35392; Orvieto-Gower 2505.21829 |
| Q4 (H8) | PARTIALLY PUBLISHED: sign threshold; RMSProp, periodic arrivals, closed form; random arrivals and beta1 > 0 only numerically | Kar 2609.37535 |
| Q5 | decorrelation of v from g: published mechanism; the mean-field consequence for ADOPT is our derivation | AdaShift 1810.00143, ADOPT 2411.02853 |
| Q6 | eps > 0 in every limit theorem; how eps moves the zero between the two regimes: NOT FOUND | 2511.06675; Kar |
| Q7 (O1) | bounded case = classical theorem of unbiased estimation (abstract-level check only); ML side: rule-by-rule counterexamples with skewed two-point laws; general statement for update rules and the "blind" corollary: NOT FOUND | Hoeffding 1977 (II); Koloskova-Hendrikx-Stich 2305.01588 |

## Q1 (H1): limit of Adam with fixed beta1, beta2, decreasing steps = zero of the stationary mean field?

- Dereich, Jentzen, Kassing, "ODE approximation for the Adam algorithm: general and overparametrized setting",
  arXiv:2511.04622 (2025). [r pp. 3-5, 7; r+ p. 4]
  - Def. 1.3, eq. (8): `f^(j)(theta) = (1-alpha) E[ [((1-beta) sum_{k=-inf}^0 beta^{-k} |X^(j)(U_k,theta)|^2)^{1/2}
    + eps]^{-1} sum_{k=-inf}^0 alpha^{-k} X^(j)(U_k,theta) ]` (alpha = beta1, beta = beta2, X = minus the
    stochastic gradient): exactly our phi, with eps > 0. Standing assumption alpha < sqrt(beta) (p. 3).
  - Thm 1.5 is ONLY an ODE approximation: eps > 0, alpha in [0,1), beta in (alpha^2,1), non-summable decreasing steps
    with (10) `sup_eps liminf_n gamma_n^{-1} gamma_{n+ceil(eps/gamma_n)} > 0`, locally p-regular innovation:
    (i) `sup_{0<=t_n-t_N<=T} |theta_n - Psi_{t_n-t_N}(theta_N)| 1{|theta_N|<=R} -> 0` in probability; (ii) a.s. if
    `sum gamma_n^{1+p/3} < inf`. Cor. 1.9: on {limsup |theta_n| < inf} the interpolation is a.s. an asymptotic
    pseudo-trajectory of the flow of f.
  - Cor. 1.10 (p. 5): if theta_n -> theta_inf in probability on Omega_0, then `P({f(theta_inf) != 0} cap Omega_0) = 0`.
    Convergence is proved only under extra structure: Cor. 1.11 (flow converging to theta* uniformly on a compact set
    visited infinitely often), Cor. 1.12-1.13 [t p. 6] (a Lyapunov function), Thm 2.1 (p. 7, noise vanishing at the
    minima: `E|X^(i)|^3 <= C1 |grad R|^{p1}`, `P(|X^(i)|^2 < C2 |grad R^(i)|^{p2}) <= q < sqrt(beta)`). p. 3: "the Adam
    vector field need not possess a gradient-like structure. Consequently, the Adam algorithm may fail to converge."
- Dereich, Do, Jentzen, von Wurstemberger, "Adam symmetry theorem: characterization of the convergence of the
  stochastic Adam optimizer", arXiv:2511.06675 (v2, 2026). [r pp. 6, 8-9, 16-17, 29-30, 48, 75-76; r+ pp. 8, 30]
  - Thm 3.2 (p. 48): minibatch size M, beta1 in (0,1), beta2 in (beta1^2,1), eps > 0: a limit in probability is a
    zero of `f_i(theta) = lim_N E[(1-beta1) sum_{n<=N} beta1^n g_n / (eps + sqrt((1-beta2) sum_{n<=N} beta2^n g_n^2))]`.
  - Thm 1.1 (p. 6; also r*): data X_{n,m} in {v, w} (two points of R^d), `L(theta,x) = ||theta - x||^2`, beta1 in
    (0,1), beta2 in (beta1^2,1), eps, p > 0, non-increasing steps with `limsup((gamma_n)^{-2}(gamma_n - gamma_{n+1}) +
    sum_{m>=n} gamma_m^p) = 0`; equivalent: (i) `(E||Theta_n^{0,M} - vartheta||^p)^{1/p} <= c sqrt(gamma_n)` for all
    M, n; (ii) `limsup_n E[min{1, ||Theta_n^{0,M} - vartheta||}] = 0` for all M; (iii) X_{1,1} is symmetrically
    distributed.
- Barakat, Bianchi, SIAM J. Optim. 2021, arXiv:1810.02263. [r p. 8] Alg. 5.1 with varying parameters, Ass. 5.1 iv)
  `gamma_n^{-1}(1-alpha_n) -> a`, `gamma_n^{-1}(1-beta_n) -> b`, `0 < b < 4a`; Thm 5.2: if the iterates are a.s.
  bounded, `d(x_n, S) -> 0` a.s. (S = critical points). So the bias is a fixed-(beta1, beta2) phenomenon.
- Dereich, Jentzen, arXiv:2407.21078 (2024) [t] (introduces the Adam vector field); arXiv:2606.21433 (2026) [abs]
  (CLT around "an attracting zero of the Adam vector field").
- The MEDIAN END (beta2 = 0, sign methods) is published: Chen, Chen, Sun, Wu, Hong, "Distributed training with
  heterogeneous data: bridging median- and mean-based algorithms" (NeurIPS 2020), arXiv:1906.01736 [r+ p. 3; r* pp.
  6-7]: "From the fixed point perspective, median-based algorithms like signSGD, medianSGD [...] drive the median of
  gradients to 0—that is, when median of gradients reaches 0, the algorithms will not perform updates" (median over
  workers with heterogeneous data); Thm 1 (p. 6) residual 2 avg ||E[median] - grad f||_1; Thm 3 (p. 7) an instance
  with ||grad f(x*)||_1 >= 1. Bernstein et al. 2018, arXiv:1802.04434, Remark 3, p. 7 [r+]: "there exist very skewed
  or bimodal random variables X with mean mu such that P[sign(X) = sign(mu)] is arbitrarily small" (example
  P[X = 50] = 0.1, P[X = -1] = 0.9); their Signum theorem (Thm 3, same page) takes the mini-batch size n_k = k + 1,
  growing. Safaryan, Richtarik (ICML 2021), arXiv:1905.12938, p. 4 [r*]: assumption
  P(sign g^_i = sign g_i) > 1/2. Monzio Compagnoni et al. (ICLR 2025), arXiv:2411.15958, Thm 3.2, p. 4 [r+]
  ("informal statement of Theorem C.16", noise Z(x) with mean 0 and a bounded smooth density): order-1 weak SDE of
  SignSGD `dX_t = -(1 - 2 P(grad f_gamma(X_t) < 0)) dt + sqrt(eta) sqrt(Sigma-bar(X_t)) dW_t`, whose drift vanishes
  where 0 is a median of the stochastic gradient (our remark, not made there). Schaipp et al. (TMLR),
  arXiv:2402.12828 [r* pp. 1, 10]: clipping tracks the median, momentum the mean; "noise still needs to be symmetric".
- The STUDENT READING of the update is published only distributionally: Zhang, Ziyin, "On the distributional
  properties of adaptive gradients", arXiv:2105.07222 (2021) [r+ p. 3]: "it can be fruitful to find the distribution
  for RV T := X/sqrt(U). Assuming that U and X are independent, the well-known result is that t obeys the well-known
  student-t distribution"; "the update of Adam will not diverge when 0 <= beta < 1 because the numerator g_t and
  denominator sqrt(n_t/c_n) in the update are correlated"; Prop. 1: "When mu = 0, 0 <= beta < 1, eps = 0, and when g_t
  are i.i.d. gaussian variables, then Delta theta is a sub-gaussian variable"; eq. (12) m = 2/(1-beta). Kingma, Ba,
  arXiv:1412.6980, p. 3 [r*]: "we will call the ratio m^_t/sqrt(v^_t) the signal-to-noise ratio (SNR)". Balles,
  Hennig (ICML 2018), arXiv:1705.07774 [r* pp. 2, 4]: eqs. (8)-(9) m/sqrt(v) = sign(m)(1+eta^2)^{-1/2},
  eta^2 = (v-m^2)/m^2; Lemma 1 (Gaussian) 2 rho - 1 = erf[(sqrt(2) eta)^{-1}].

Difference with H1: (i) eps > 0 in all limit theorems; (ii) the median at beta2 = 0 is known for sign methods and the
mean as beta2 -> 1 is trivial, but the identification of Adam's zero as a location statistic interpolating between
them as a function of beta2 was not found; (iii) the Student reading exists only for zero-mean Gaussian noise and the
law of the update, never for the mean field or the limit point; (iv) no explicit leading-order value (Q2).

## Q2 (H2, H3): published formula for the gradient at Adam's limit under skewed noise?

- 2511.06675, Thm 1.2 (Adam error bounds, p. 8) [r+]: bounded i.i.d. data, L in C^2, eps > 0, bias-corrected Adam
  (eq. (6)), strongly convex objective, `inf_{N,m} P(||Theta_m^{0,N,beta}|| <= p) = 1`: there exist constants
  (c_beta), beta in R^2, such that for all M, n and beta in (0,1) x [1/p, 1) with beta1^2 < beta2,
  `(E||Theta_n^{0,M,beta} - vartheta||^p)^{1/p} <= c_0 M^{-1} (1 - beta2 1_{[c_0,inf)}(M)) + c_beta sqrt(gamma_n)`
  (c_0 is the constant of index 0, so independent of beta1, beta2). The factor (1-beta2) only for M >= c_0; p. 9: the
  first term "can in many cases not be omitted (cf. item (iii) in Theorem 1.1)".
- Same paper, Lemma 2.7 (p. 30) [r+]: Setting 2.2 (p. 16; alpha = beta1, beta = beta2 in (alpha^2,1), chi = strong
  convexity constant, f_M = Adam field of the minibatch mean); V open convex with V in the ball B(vartheta, rho),
  varrho >= bounds on first and second derivatives of L, B = BDG constant for the third moment, delta and bold-M with
  `P(|sqrt(M) X_M^{1,i}(vartheta)| <= sqrt(delta)) <= beta^{3/2}/2` for M >= bold-M (101), and (102)
  `calM = 18 rho^{-1} beta^{-5/2} (1-beta) eps^{-2} varrho^3 delta^{-3/2} (delta + 6(B+3) varrho^2) (eps+varrho)^2
  (eps chi)^{-1}`: there are theta_M in V with (i) f_M(theta_M) = 0 for M >= max{bold-M, calM, 64 d^2 varrho^2
  (2 varrho + eps^{-1}(2 varrho + 1) + eps^{-2}(8 varrho^3 + 5 varrho))^2 (eps+varrho)^4 (eps chi)^{-2}} and (ii)
  ||theta_M - vartheta|| <= rho calM / M for all M. So an explicit but crude UPPER bound, proportional to
  (1-beta2) eps^{-3} as eps -> 0, uniform over the data law (the third moment enters only through B and the
  anti-concentration constant delta), and independent of beta1 beyond beta1^2 < beta2. Lemma 2.3 (p. 17) linearizes
  the field for small variance as `eps E[Y_0] / (eps + |E[X_0]|)^2`: their analysis lives where eps dominates the
  noise, the opposite of H2 (eps << sigma/sqrt(b)).
- Same paper, Sec. 5.3 (pp. 75-76) [r]: numerical zeros of the Adam field against the skew-normal shape parameter
  (M = 1, beta1 in {0.6, 0.9}, beta2 in {0.9, 0.95}, eps = 1e-8, Figs 9-14), against beta2 (Fig. 8), and against
  P(X = -1) for two-point data (Fig. 5). Numerical only. "skew" occurs nowhere else in the 94 pages [t].
- Kim, "Second-moment memory in coordinatewise Adam", arXiv:2608.15824 (2026) [r p. 2; t pp. 3-4]: skewed oracle (4)
  `xi = -Gamma` w.p. rho, `rho Gamma / beta2` w.p. beta2 (rho = 1-beta2, Gamma = sigma sqrt(beta2/rho)); Thm 1, Cor. 1
  (beta1 = 0) bound E[(m/(sqrt(v)+eps_t))^+] at true gradient mu > 0 by `12 M2^{-1/2}` + transient, M2 = 1/(1-beta2):
  a progress bound under one skewed law, not a fixed point.
- Upper bounds or assumptions without a constant [r*]: Malladi, Lyu, Panigrahi, Arora (NeurIPS 2022),
  arXiv:2205.10287, Def. 2.6 p. 4 assumes |E[z^{(x)3}]| <= K3(theta)/sigma "so that the distribution is not very
  skewed"; SDE drift -P^{-1} grad f, P = sigma0 diag(u)^{1/2} + eps0 I (p. 6): no bias at the order of the SDE
  (helper's reading: the third moment only enters the approximation error).
  Armacki et al., arXiv:2410.13954, Thm 3 p. 12: nonlinear SGD under non-symmetric mixture noise keeps a residual
  eta1 lambda C/(eta2^2 (1-lambda)) that shrinks with the batch size (Remark 16). Callisti, Romito, Triggiano,
  arXiv:2509.21614, Remark 1.1 p. 5: in their toy SDE model skewness only correlates the theta- and v-noises.
- Zhang et al. 2022 (section below): neighbourhood O(sqrt(D0)) in gradient norm, vanishing as beta2 -> 1 (no rate).
- Closest by title: Yang, "Theoretical analysis of Adam optimizer in the presence of gradient skewness", Int. J.
  Applied Science 7(2), 2024, doi:10.30560/ijas.v7n2p27 [r* journal p. 31]: Thm 1 is qualitative ("may be affected,
  potentially leading to biased parameter updates"), no formula, and its argument ignores the m-v correlation: not
  prior art for H2/H3. Tangential: Li, Lei, Wu, arXiv:2611.28367 (2026) [abs]: quantile SGD with decreasing steps has a
  leading bias from "lag-specific interactions between the threshold and the current observation", removed by
  delaying the threshold (parallel to the v-g correlation and to ADOPT; UNVERIFIED beyond the abstract).
- Searches (L1 and helpers) found no kappa_3/(sigma^2 b) law and no Edgeworth treatment of the sign or Adam bias.

## Q3 (H10): a potential when beta1 = beta2? Why does beta1 = beta2 work?

- Orvieto, Gower, "In search of Adam's secret sauce", arXiv:2505.21829 (2025) [r pp. 8-9]: Thm 4.1, with
  beta = 1/(1+lambda) the online Gaussian variational problem (4) is solved by `m_{k+1} = beta m_k + (1-beta) g_{k+1}`,
  `sigma^2_{k+1} = beta sigma_k^2 + beta(1-beta)(m_k - g_{k+1})^2`; eq. (9) `d_k = sign(m_k)/sqrt(1 + sigma_k^2/m_k^2)`
  ("an adaptive mollified variant of Signum"); eq. (12) and Sec. C.2: this form holds "if and only if beta1 = beta2".
  No potential, no limit point.
- Zhou et al., "The hidden ratio in Adam: stable structure, compression, and sign dynamics" (NeurIPS 2026),
  arXiv:2609.35392, p. 3 [r+]: "Ignoring bias correction and eps for clarity [...] In fact, v_t >= m_t^2 for all
  gradient sequences and all t if and only if beta1 = beta2" (H10's side remark |m| <= sqrt(v), PUBLISHED); they then
  write m/sqrt(v) = sign(m)/sqrt(1 + r_t), r_t = (v - m^2)/m^2, under a local Gaussian window (Assumption 1).
  Peng et al. (2025), arXiv:2507.05966, eq. (32) p. 16 [r*]: max |m|/sqrt(v) >= 1 with equality iff beta1 = beta2.
  Reddi et al. 2018, App. C p. 15 [r]: by
  Cauchy-Schwarz `m_{t-1} <= (1-beta1) sqrt(beta2/((1-beta2)(beta2-beta1^2))) sqrt(v_{t-1})` (H10's constant).
- Cattaneo, Klusowski, Shigida, "On the implicit bias of Adam", arXiv:2309.00079, eqs. (4)-(5) p. 4 [r*]: deterministic
  correction proportional to (h/2){(1+beta)/(1-beta) - (1+rho)/(1-rho)}, zero iff beta1 = beta2 (helper's reading).
  Fernandez-Hernandez et al., arXiv:2601.21739 (2026) [abs]: noise-free continuous time, a magnitude-lag term
  proportional to (tau2 - tau1) vanishes iff beta1 = beta2. Balles-Hennig p. 16 [r*]: beta1 = beta2, no eps as design
  choices. Liu, arXiv:2606.22326 [t] uses beta1 = beta2; Nguyen, arXiv:2510.03478 (ALT 2026) [abs].
- Verdict: the potential E nu_u(G 1 + X), convexity of the mean field's primitive and the weighted geometric median
  reading: NOT FOUND.

## Q4 (H8): rare classes at Adam's / sign descent's fixed point

- Kar, "Why adaptive optimizers underestimate rare tokens: biased fixed points in the softmax output layer",
  arXiv:2609.37535 (2026, preprint) [r pp. 3-5, 7; r+ p. 4]. Unigram model: output bias b, minibatch of B tokens
  i.i.d. from q, `g_t = p(b_t) - c_t/B`, `pi_i = 1-(1-q_i)^B`.
  - Thm 3 (sign descent, sign(0) = 0): `E[b_{t+1,i} - b_{t,i} | F_t] <= -eta(1 - 2 pi_i)`, a.s.
    `limsup (b_{t,i} - b_{0,i})/t <= -eta(1 - 2 pi_i)`.
  - Thm 4 (RMSProp, eps = 0, beta1 = 0; (A1) one arrival every N >= 2 steps, q_i = 1/(NB), q_i B < 1; (A2) log-partition
    constant over a period, small eta): (i) v converges to an N-periodic orbit; change of log p_i per period
    `Delta(x) = -eta(sum_{n=1}^{N-1} vbar_n^{-1/2} - (x-1) vbar_0^{-1/2})`, `vbar_0 = ((1-beta2)(x-1)^2 + beta2 -
    beta2^N)/(1-beta2^N)`, `vbar_n = beta2^n vbar_0 + 1 - beta2^n`, x = a/p, a = 1/B; (ii) Delta(N) < 0 for N >= 3;
    (iii) unique stable zero x* in (N, inf), p* = a/x* < q_i, p*/q_i = N/x* depends only on N, beta2 (not on eta);
    (iv) N -> inf, beta2 = 1 - kappa/N: `p*/q_i -> rho(kappa) = kappa/(2(e^{kappa/2}-1))`; text: rho = 1 - kappa/4 +
    O(kappa^2), kappa = N(1-beta2) = (1-beta2)/(q_i B); "only (1-beta2)/B matters".
  - Prop. 5: (a) SGD fixed point p = q_i, stable; (b) AMSGrad (beta1 = 0) fixed point p = q_i; (c) sign descent changes
    the logit by -eta(N-2) per period, no fixed point for N >= 3. "Theorem 4 does not address beta1 > 0, random
    arrivals, or the rows of W".
  - Sec. 5.2 (p. 5), random arrivals (prob. 1/N per step), beta2 = 0.99: "for kappa < 1 the results remain close to
    the periodic prediction (mean deviation -0.078), whereas for kappa >= 2 the logit [...] lies well below it (mean
    deviation -5.88)"; Adam with beta1 = 0.9 within 0.06 (periodic). Unigram run (V = 5000, Zipf, eps = 1e-12): "For
    0.2 <~ kappa <~ 1 it [the bias] is slightly positive (below 0.2 it is smaller), while for large kappa it exceeds
    log rho(kappa)". Sec. 7: theory for "a single bias coordinate, periodic arrivals, beta1 = 0, eps = 0, and (A2)";
    "A positive eps also suppresses the effect once sqrt(v) falls below eps."
  - Difference with H8/H11: H8 predicts (1-beta2)/(2 q B) (random arrivals), twice Kar's periodic first-order term
    kappa/4; his random-arrival deviation for kappa < 1 has that sign, and his kappa >= 2 collapse matches H11
    qualitatively. **His unigram run shows a slightly POSITIVE bias for 0.2 <~ kappa <~ 1: a point for the verifiers.**
- Stollenwerk, Stollenwerk, "Better embeddings with coupled Adam", arXiv:2502.08441 (ACL 2025) [r p. 4]: eq. (18)
  `E[v_i] proportional to p_i` (fit eq. (19)) explains the collective shift of embeddings (17); Coupled Adam replaces
  v_i by its vocabulary average (24). Second moments, not the fixed point of p_i.
- Kunstner et al. 2024, arXiv:2402.19449, Thm 3 p. 8 [r*]: on a linear model the loss of class k decreases as
  Theta(1/(pi_k t)) under gradient flow and as Theta(e^{-ct}) under sign descent; with a bias term the rare-class loss
  can "first increase". Speed, not a fixed point.

## Q5: AdaShift and ADOPT (decorrelating v from g)

- Zhou et al., "AdaShift: decorrelation and convergence of adaptive learning rate methods", arXiv:1810.00143 (ICLR
  2019) [r pp. 5-6; r* p. 5]: Sec. 3.3, "the net update factor for the gradient with large magnitude is smaller than
  these with small magnitude [...] a direct consequence of inappropriate correlation between v_t and g_t". Thm 5:
  beta1 = 0, v_t with a fixed law independent of g_t => "the expected net update factor for each gradient is
  identical". Alg. 1: `m_t = sum_{i<n} beta1^i g_{t-i} / sum_{i<n} beta1^i`, `v_t[i] = beta2 v_{t-1}[i] + (1-beta2)
  phi(g_{t-n}^2[i])`, `theta_t[i] = theta_{t-1}[i] - alpha_t m_t[i]/sqrt(v_t[i])`.
- Taniguchi et al., "ADOPT: modified Adam can converge with any beta2 with the optimal rate", arXiv:2411.02853
  (NeurIPS 2024) [r pp. 5-7; r* p. 5]: Alg. 1 `v_t = beta2 v_{t-1} + (1-beta2) g_t^2`, `m_{t+1} = beta1 m_t + (1-beta1)
  g_{t+1}/max{sqrt(v_t), eps}`, `theta_t = theta_{t-1} - alpha_t m_t`; the non-convergence "stems from the correlation
  between the second moment estimate and the current gradient"; Thm 4.1: `min_t E[||grad f||^{4/3}]^{3/2} <=
  O(1/sqrt T)` with constant step Theta(1/sqrt T).
- Our derivation (not stated by the authors): in ADOPT `E[g_t / max(sqrt(v_{t-1}), eps) | F_{t-1}] = grad f /
  max(sqrt(v_{t-1}), eps)`, so the frozen-parameter mean field is a positive diagonal rescaling of grad f, zero only
  at grad f = 0. ADOPT's normalized gradient is linear in g_t: by Q7 this is the price of unbiasedness.

## Q6: role of eps and of the bias corrections

- Dereich et al. (2407.21078, 2511.04622, 2511.06675): eps in (0, inf) in every theorem, inside the field; Lemma 2.7's
  constants grow like eps^{-3}; the bias corrections are in the iteration (eq. (6) of 2511.06675 [r+ p. 8]) and
  disappear from the field. Kar: eps = 0 and no bias correction in Thm 4; eps = 1e-12 in the unigram runs; eps > 0
  "suppresses the effect once sqrt(v) falls below eps" (p. 7). Zhang et al. 2022: eps >= 0 arbitrary, "including 0",
  bias correction replaced by an initialization [t pp. 3-4]. Reddi et al.: no eps in the counterexample (p. 14).
  Heilman, Mohanty (below): any eps >= 0, bias correction irrelevant [r*]. Kim: any predictable offset eps_t >= 0.
  Barakat-Bianchi: eps > 0 (p. 8). ADOPT: max{sqrt(v), eps}.
- Residual bounds in which eps appears [r*]: Defossez, Bottou, Bach, Usunier (TMLR), arXiv:2003.02395, Thm 2 p. 5
  (eps inside a logarithm, -E ln beta2 terms); Xie, Mohamadi, Li, arXiv:2410.08198, Thm 3.5 p. 5 (residual
  sqrt(1-beta2) sum_i sigma_i + d sqrt(eps)); Zou et al. (CVPR 2019), arXiv:1811.09358, Thm 4 p. 4. Baek, Song, Yun
  (ICLR 2026), arXiv:2510.26303, p. 3: eps "significantly affects the converging direction" (cyclic per-sample field,
  Prop. 2.5 p. 4).
- NOT FOUND: how eps moves the zero of the field between the eps-dominated regime (SGD-like, unbiased) and the
  scale-invariant regime eps -> 0 (H2).

## Q7 (note O1): must a bounded rule with finite memory be biased for some centred law?

Statement checked: `paper/adam/notes/o1_bounded_rules.tex`, Theorem "bounded rules are biased or blind" (Psi
sublinear in each of k arguments, phi_mu(0) = 0 for every finitely supported centred mu => Psi_sym = 0 => phi = 0),
and its remark on unbiased rules (sum_j A_j(y_{-j}) y_j; "whether every unbiased rule has this form is not examined").

Statistics (the decisive prior art):
- Hoeffding, "Some incomplete and boundedly complete families of distributions", Ann. Statist. 5(2):278-291 (1977),
  DOI 10.1214/aos/1176343795. [abs: publisher abstract through OpenAlex and Semantic Scholar metadata; the Project
  Euclid PDF refused automated download on 2026-12-21 and 2026-12-22, so the THEOREMS WERE NOT READ: UNVERIFIED beyond
  the abstract.] Abstract: P is a family with `(dagger) int u_i dP = c_i, i = 1..k`, "sufficiently rich; for example,
  P consists of all distributions dominated by a sigma-finite measure and satisfying (dagger)"; "(I) if g(x_1, ...,
  x_n) is a s.u.e.z. [symmetric unbiased estimator of zero] then there exist symmetric functions h_i(x_1, ...,
  x_{n-1}) such that g(x_1, ..., x_n) = sum_{i=1}^k sum_{j=1}^n {u_i(x_j) - c_i} h_i(x_1, ..., x_{j-1}, x_{j+1}, ...,
  x_n); and (II) if every nontrivial linear combination of u_1, ..., u_k is unbounded then no bounded nontrivial
  s.u.e.z. exists." With u = the N coordinates of x, c = 0 (centred laws) and n = k (memory), (II) applied to Psi_sym
  is O1's theorem for BOUNDED rules, and (I) answers O1's open remark: the symmetrization of any rule that is unbiased
  at G = 0 for all centred laws is `sum_j <y_j, h(y_{-j})>` with h symmetric, a sum of terms each linear in one
  gradient with a coefficient computed from the others (O1's form sum_j A_j(y_{-j}) y_j; SGD, ADOPT). To check in the
  paper: whether the family of all FINITELY SUPPORTED centred laws (O1's M_0) is "sufficiently rich" in Hoeffding's
  sense, what "nontrivial" means (a.s. under every P^n), and vector-valued u.
- Halmos, "The theory of unbiased estimation", Ann. Math. Statist. 17(1):34-43 (1946) [abs; r+ p. 38 of the scan]:
  Lemma 2, "If D is a set of distributions finitely closed over a Borel set E of the real line and if the symmetric
  function f(x_1, ..., x_n) is such that for every distribution P in D the Lebesgue-Stieltjes integral [of f against
  P^n] exists and has the value zero, then f(x_1, ..., x_n) = 0 whenever x_i in E"; proof: the integral is a
  homogeneous polynomial in the masses p_i and the coefficient of p_1...p_n is n! f(x^0) (O1's argument without the
  mean constraint; Hoeffding's starting point; uniqueness of the symmetric unbiased estimate, Thm 3, by the abstract).
- Mandelbaum, Ruschendorf, "Complete and symmetrically complete families of distributions", Ann. Statist. 15(3) (1987)
  [abs]: "Polarization is used to unify and extend classical results concerning the completeness of generalized
  order statistics" (the device of O1's proof).
- Located (title metadata), NOT opened: Bahadur, Savage 1956 "The nonexistence of certain statistical procedures in
  nonparametric problems" (same device: a small far mass moves the mean, not bounded functionals); Huber 1964;
  Collins 1976 "Robust estimation of a location parameter in the presence of asymmetry"; Fraser 1954, Bell, Blackwell,
  Breiman 1960 (completeness of order statistics).

Optimization and machine learning (helper search; all [r*] unless marked):
- Koloskova, Hendrikx, Stich (ICML 2023), arXiv:2305.01588 [r+ p. 6]: Sec. 3.1 "Unavoidable bias introduced by
  clipping"; Thm 3.1 (small clipping radius): variance at most sigma^2, L0 = 1, L1 = 0, "for any clipping threshold
  c <= 2 sigma, we can find a function f within this fixed class such that the fixed points of clipped-SGD exist [...]
  and that for all such fixed-points x* of clipped-SGD it holds that ||grad f(x*)|| >= sigma/12"; proof:
  `f_xi(x) = (x+a)^2/2` w.p. p, `x^2/2` w.p. 1-p (skewed two-point noise), a = 4 sigma, p = (2 - sqrt 3)/4. Thm 3.2
  ("Large clipping radius"): ||grad f(x*)|| >= sigma^2/(6c), printed with "c <= 2 sigma" (apparently a typo for
  c >= 2 sigma). p. 8: "In the limit case of entirely symmetric distribution, the clipping operator does not change
  the direction of expected gradient at any point."
- Chen, Wu, Hong (NeurIPS 2020), arXiv:2006.15429 [r+ p. 2]: Example 1, f(x) = (1/3) sum_i (x - a_i)^2/2 with
  a_1 = a_2 = -3, a_3 = 9, x* = 1, clipping threshold c = 1: "At the optimum, the gradients for all three examples are
  clipped and the expected clipped gradient is 1/3" (per-example gradients 4, 4, -8: a centred skewed law); Example 2
  (a = -3, 3, symmetric): expected clipped gradients "are all 0 for any x in [-2, 2]". Thm 2 p. 5 [r*]: symmetric
  noise is sufficient. Suvorikova, Gladin, Dvinskikh, Agafonov, arXiv:2609.32962 (2026), Prop. D.5 p. 30 [r+]:
  F(x) = mu x^2/2, g = mu x + xi, xi = a w.p. q, -b w.p. 1-q, b = qa/(1-q), a > 0, 0 < q < 1/2 ("Thus E xi = 0 and
  x* = 0"); for a fixed threshold b < lambda < a the clipped mean field "has the unique root x_lambda = q(a-lambda)/
  ((1-q) mu) > 0", and with sum eta_k = inf, sum eta_k^2 < inf the iterates converge to x_lambda a.s., with
  F(x_lambda) - F(x*) = q^2 (a-lambda)^2/(2 mu (1-q)^2) (exactly O1's two-point law, for clipping only; they credit
  "the general stochastic clipping-bias phenomenon" to their ref. [15]). Nekrasova et al. (Gorbunov), arXiv:2610.28107
  (2026), Thm 5.5 p. 12: for every fixed clipping level an oracle with E zeta = 0 and E f(x^) - f* >= eps_lambda
  ("the clipping bias of a two-point noise", p. 13). Zhang et al. (NeurIPS 2020), arXiv:1912.03194, Lemma 9 p. 12:
  clipping bias bounded by G^{2 alpha} tau^{-2(alpha-1)} (vanishes only as tau -> inf).
- Sign: Karimireddy et al. (ICML 2019), arXiv:1901.09847, Counterexample 1 p. 4 (g = 4 w.p. 1/4, -1 w.p. 3/4);
  Bernstein et al. 2018 Remark 3 (Q1); Bernstein, Zhao, Azizzadenesheli, Anandkumar (ICLR 2019), arXiv:1810.05291,
  Assumption 4 p. 4 "unimodal distribution that is also symmetric about the mean", p. 6: Reddi's examples "violate
  Assumption 4"; Chzhen, Schechtman, arXiv:2305.13187, p. 2: finite-sum noise "is neither symmetric nor has zero
  median"; Tang, Wang, Chang, arXiv:2302.02589, p. 3: dithered sign is exactly linear only on a bounded range.
- Nonlinear SGD: Polyak, Tsypkin, Avtomatika i Telemekhanika 1980 no. 8, p. 75 (Russian, helper's translation): noise
  "symmetric (about 0)", phi "odd", "by oddness M phi(xi) = 0"; Jakovetic et al., arXiv:2204.02593; Armacki et al.,
  arXiv:2410.13954, 2507.09093: symmetry as a sufficient condition; none states a bias without it. Puchkin et al.
  (AISTATS 2024), arXiv:2311.04161, p. 4: symmetry "played the central role"; Sun et al., arXiv:2604.26588, p. 4: "the
  MoM estimator has a systematic bias [...] because in this case the median does not equal to the mean"; He,
  arXiv:2512.14686, p. 6: clipping "inevitably introduces bias" (informal). Analogue in private statistics: Kamath et
  al., arXiv:2301.13334, Thm 1.5 p. 7: no unbiased pure-DP mean estimator even for Gaussian data; Thm 1.4: one exists
  for symmetric laws.
- Not found (helper: 9 web and 5 arXiv-API queries; L1: 2 queries): a statement for an arbitrary bounded or sublinear
  rule of k gradients; the "blind" corollary Psi(y, ..., y) = 0; a theorem that unbiasedness forces symmetric noise
  or the form sum_j A_j(y_{-j}) y_j (Hoeffding's (I) gives that form in the language of estimation).

Verdict: the bounded case of O1 and the form of unbiased rules are, by the abstract, Hoeffding's theorems (II) and
(I) of 1977; O1's proof (elementary, polarization) is a self-contained proof in the finitely supported setting. New,
as far as found: the transfer to update rules ("biased or blind"), sublinear rather than bounded rules, the
noiseless corollary, and the rare-event proposition. Recommendation: read Hoeffding 1977 before any claim, present
O1's theorem as a consequence of (II) and its unbiased-rule remark as (I), and claim only the optimization reading.

## Reddi, Kale, Kumar 2018, "On the convergence of Adam and beyond" (arXiv:1904.09237, ICLR 2018)

- Thm 3 (p. 5) [r]: "For any constant beta1, beta2 in [0,1) such that beta1 < sqrt(beta2), there is a stochastic
  convex optimization problem for which ADAM does not converge to the optimal solution."
- Proof, App. C (pp. 14-15) [r]: on [-1,1], `f_t(x) = Cx` w.p. `p := (1+delta)/(C+1)`, `-x` w.p. 1-p; F(x) = delta x,
  x* = -1; step `Delta_t = -alpha_t (beta1 m_{t-1} + (1-beta1) g_t)/sqrt(beta2 v_{t-1} + (1-beta2) g_t^2)` (no eps);
  Lemma 1: for C large enough (function of beta1, beta2, delta), E[Delta_t] >= 0. Mechanism: the rare large gradient
  normalizes itself, `T1 >= -1/sqrt(1-beta2)` (12), while the frequent -1 pushes the wrong way with weight
  `(1-beta1)/sqrt(beta2 E v_{t-1} + 1-beta2)` (Jensen), `E[v_{t-1}] <= (1+delta)C` (14).
- Experiment (p. 7) [r]: `f_t(x) = 1010x` w.p. 0.01, `-10x` otherwise; beta1 = 0.9, beta2 = 0.99 [t p. 6]; Adam goes
  to x = 1 (the worst point), AMSGrad to x* = -1. A skewed two-point law, the law of O1's Lemma. With H3's formula
  (outside its regime, rare-atom probability = 1-beta2): c E xi^3/(2 E xi^2) ~ 4.6 >> true gradient 0.2 (ours).
- Extension: Heilman, Mohanty, "On the convergence of Adam, revisited", arXiv:2607.03519 (2026). Thm 1.5 (p. 3) [r+]:
  alpha_t > 0, alpha_t -> 0, alpha_{t+1}/alpha_t -> 1, sum alpha_t = inf; "for all beta1, beta2 in [0,1), eps >= 0,
  there exist f_1, f_2, ...: [-1,1] -> R with 1 <= |f_t'(x)| <= 3 [...] such that Adam has regret satisfying: R_T/T
  does not converge to zero"; example f_t(x) = -x except t mod 3 = 1, f_t(x) = (2+delta)x, delta small (depending on
  beta1, beta2, eps); "every three iterations of Adam leads to a net positive movement [...] towards the point x = 1,
  whereas the regret minimizer is x = -1". Thm 1.7 (p. 4) [r*]: the same a.s. for i.i.d. f_t = ax w.p. 1/3, -x w.p.
  2/3, alpha_t = alpha/sqrt(t); the proof shows that a mean drift `S(a) = sum_{i=1}^3 M_i(a)/(sqrt(V_i(a)) + eps)` of
  the periodic orbit is negative (a two-point instance of a wrong-signed mean field; no general formula). Covers
  beta1 >= sqrt(beta2), which Reddi et al. left open.
- Published explanations: correlation of v_t with g_t (AdaShift Sec. 3.3; ADOPT intro); (beta1, beta2) chosen before
  the problem (Zhang et al. 2022, Sec. 4 [t p. 7]); rare tokens "an instance of that construction" (Kar p. 7);
  violation of unimodal symmetric noise (Bernstein et al. 2019 p. 6); non-symmetric data (Dereich et al. Thm 1.1).

## Zhang, Chen, Shi, Sun, Luo 2022, "Adam can converge without any modification on update rules" (arXiv:2208.09632, NeurIPS 2022)

- Thm 3.1 (p. 6) [r]: finite sum, random reshuffling, class F^{n,f*}_{L,D0,D1} (D0 = additive constant of the affine
  variance bound); beta1 < sqrt(beta2) < 1, beta2 >= gamma_1(n), eta_k = eta_1/sqrt(n k):
  `min_{k in [k_m,T]} E{min[sqrt(2 D1 d/D0) ||grad f(x_{k,0})||_2^2, ||grad f(x_{k,0})||_2]} = O(log T/sqrt T) +
  O(sqrt(D0))`; Remark 3: the O(sqrt(D0)) term "vanishes to 0 as beta2 goes to 1" (Remark G.14 [t p. 65]); Cor. 3.2:
  D0 = 0 gives convergence to critical points; Prop. 3.3 [t p. 7]: divergence for small beta2. Journal version
  arXiv:2603.02092 (Zhang, Li, Chen, Luo, Sun) [r* p. 4]: "neighborhood of critical points"; eps > 0 "strictly simpler"
  [t]. Relation: an upper bound on a neighbourhood, no skewness; beta1 < sqrt(beta2) = boundedness of m/sqrt(v).

## Consequences for the study

- Novelty cannot rest on H1 as a characterization (published, eps > 0) nor on O1's bounded case (Hoeffding 1977, to be
  read). It can rest on: explicit constants (H2, H3), the median-to-mean interpolation in beta2, the eps -> 0 regime,
  lattice noise (H4), the beta1 = beta2 potential (H10), rare events with random arrivals (H8, H11).
- Algorithmic: by Hoeffding (I) (abstract) a rule unbiased for every centred law has a symmetrization made of terms
  each linear in one gradient with a coefficient computed from the others (SGD; ADOPT divides the newest gradient by
  a scale from older ones), hence unbounded; a bounded rule (Adam, sign, clipping, Muon) can only shrink its bias
  through memory or batch size (the c and O((1-beta2)/M) factors) or through noise that vanishes at the optimum
  (finite-sum estimators, note T4).

## Sources opened (L1 passes of 2026-12-21 and 2026-12-22, with the two helpers)

Titles, authors and first-posting years of all arXiv ids below checked with one arXiv-API query on 2026-12-22.

| arXiv id / venue | Authors | Title | What was verified | Tag |
|---|---|---|---|---|
| 2511.04622 | Dereich, Jentzen, Kassing 2025 | ODE approximation for the Adam algorithm: general and overparametrized setting | Def. 1.3, Thm 1.5, Cor. 1.9-1.11, Thm 2.1 | r pp. 3-5, 7; r+ p. 4 |
| 2511.06675 | Dereich, Do, Jentzen, von Wurstemberger 2025 | Adam symmetry theorem: characterization of the convergence of the stochastic Adam optimizer | Thms 1.1, 1.2, 3.2; Lemmas 2.3, 2.7; Sec. 5.3 | r; r+ pp. 8, 30; r* p. 6 |
| 2407.21078; 2606.21433 | Dereich, Jentzen 2024; 2026 | Convergence rates for the Adam optimizer; Central limit theorem for the averaged Adam optimizer | Adam vector field; CLT | t; abs |
| 1810.02263, SIAM J. Optim. 2021 | Barakat, Bianchi | Convergence and dynamical behavior of the ADAM algorithm for non-convex stochastic optimization | Ass. 5.1, Thm 5.2 | r p. 8 |
| 2407.08100; 2504.19426 | Dereich, Graeber, Jentzen 2024; Dereich, Jentzen, Riekert 2025 | Non-convergence of Adam [...] for non-vanishing learning rates; Sharp higher order convergence rates for the Adam optimizer | nothing on limit points under decreasing steps | r* |
| 1904.09237, ICLR 2018 | Reddi, Kale, Kumar | On the convergence of Adam and beyond | Thm 3, App. C, experiment | r pp. 5, 7, 14-15 |
| 2208.09632, NeurIPS 2022; 2603.02092 | Zhang, Chen, Shi, Sun, Luo; Zhang, Li, Chen, Luo, Sun 2026 | Adam can converge without any modification on update rules (both) | Thm 3.1, remarks; journal version | r p. 6; r* p. 4 |
| 2607.03519 | Heilman, Mohanty 2026 | On the convergence of Adam, revisited | Thms 1.5, 1.7 | r+ p. 3; r* p. 4 |
| IJAS 7(2) 2024; 2611.28367 | Yang; Li, Lei, Wu 2026 | Theoretical analysis of Adam optimizer in the presence of gradient skewness; Directional bias in quantile SGD and score-inversion inference under dependence | Thm 1 (qualitative); abstract | r* p. 31; abs |
| 2608.15824 | Kim 2026 | Second-moment memory in coordinatewise Adam | oracle (4), Thm 1, Cor. 1 | r p. 2; t |
| 2205.10287, NeurIPS 2022 | Malladi, Lyu, Panigrahi, Arora | On the SDEs and scaling rules for adaptive gradient algorithms | Def. 2.6, SDE drift | r* pp. 4, 6 |
| 2411.15958, ICLR 2025 | Monzio Compagnoni, Liu, Islamov, Proske, Orvieto, Lucchi | Adaptive methods through the lens of SDEs: theoretical insights on the role of noise | Thm 3.2, Lemma 3.14 | r+ p. 4; r* p. 11 |
| 2509.21614 | Callisti, Romito, Triggiano 2025 | Effective continuous equations for adaptive SGD: a stochastic analysis view | Remark 1.1 | r* p. 5 |
| 2505.21829 | Orvieto, Gower 2025 | In search of Adam's secret sauce | Thm 4.1, eqs. (9), (12) | r pp. 8-9 |
| 2609.35392, NeurIPS 2026 | Zhou, Zhu, Huo, Dash, et al. | The hidden ratio in Adam: stable structure, compression, and sign dynamics | v >= m^2 iff beta1 = beta2 | r+ p. 3 |
| 2507.05966 | Peng, Qin, Yu, Jiang, et al. 2025 | Simple convergence proof of Adam from a sign-like descent perspective | eq. (32); beta1 = beta2 = 0 region | r* pp. 7, 16 |
| 2309.00079 | Cattaneo, Klusowski, Shigida 2023 | On the implicit bias of Adam | eqs. (4)-(5) | r* p. 4 |
| 2601.21739; 2510.03478 | Fernandez-Hernandez et al. 2026; Nguyen 2025 | Why beta1 = beta2 is dynamically special in Adam; How to set beta1, beta2 in Adam: an online learning perspective | abstracts | abs |
| 2606.22326 | Liu 2026 | Adam converges in nonsmooth nonconvex optimization | uses beta1 = beta2 | t |
| 2105.07222 | Zhang (Zhiyi), Ziyin 2021 | On the distributional properties of adaptive gradients | Student-t reading, Prop. 1 | r+ p. 3 |
| 1412.6980 | Kingma, Ba | Adam: a method for stochastic optimization | "signal-to-noise ratio" | r* p. 3 |
| 1705.07774, ICML 2018 | Balles, Hennig | Dissecting Adam: the sign, magnitude and variance of stochastic gradients | eqs. (8)-(9), Lemma 1, design choices | r* pp. 2, 4, 16 |
| 2609.37535 | Kar 2026 | Why adaptive optimizers underestimate rare tokens (PDF subtitle: biased fixed points in the softmax output layer) | Thms 3, 4, Prop. 5, Secs. 5.2, 7 | r pp. 3-5, 7; r+ p. 4 |
| 2502.08441, ACL 2025 | Stollenwerk, Stollenwerk | Better embeddings with coupled Adam | eqs. (17)-(19), (24) | r p. 4 |
| 2402.19449; 2304.13960 | Kunstner et al. 2024; 2023 | Heavy-tailed class imbalance and why Adam outperforms gradient descent on language models; Noise is not the main factor behind the gap between SGD and Adam on transformers, but sign descent might be | Thm 3; nothing on limit points | r* p. 8; r* |
| 1810.00143, ICLR 2019 | Zhou, Zhang, Lu, Wang, et al. | AdaShift: decorrelation and convergence of adaptive learning rate methods | Sec. 3.3, Thm 5, Alg. 1 | r pp. 5-6; r* |
| 2411.02853, NeurIPS 2024 | Taniguchi et al. | ADOPT: modified Adam can converge with any beta2 with the optimal rate | Alg. 1, Thm 4.1 | r pp. 5-7; r* |
| 1811.09358; 2003.02395; 2410.08198 | Zou et al.; Defossez, Bottou, Bach, Usunier; Xie, Mohamadi, Li | A sufficient condition for convergences of Adam and RMSProp; A simple convergence proof of Adam and Adagrad; Adam exploits l_inf-geometry of loss landscape via coordinate-wise adaptivity | residual bounds | r* pp. 4; 5; 5 |
| 2510.26303, ICLR 2026 | Baek, Song, Yun | Implicit bias of per-sample Adam on separable data: departure from the full-batch regime | Prop. 2.5, eps remark | r* pp. 3-4 |
| 2611.16560, NeurIPS 2026 | Wang, Li, Wang, Wang, et al. | When and how SignSGD outperforms SGD: a functional scaling law perspective | sign field m_B (sqrt(B) slope), eq. (40), App. G (Adam heuristic, symmetric noise) | r* pp. 4, 27, 42 |
| 1911.00289; 2602.01642 | Bae, Ryu, Shin 2019; Cattaneo, Shigida 2026 | Does Adam optimizer keep close to the optimal point?; The effect of mini-batch noise on the implicit bias of Adam | nothing relevant | r* |
| 1802.04434; 1810.05291 | Bernstein et al. 2018; Bernstein, Zhao, Azizzadenesheli, Anandkumar (ICLR 2019) | signSGD: compressed optimisation for non-convex problems; signSGD with majority vote is communication efficient and fault tolerant | Remark 3, Thm 3, Lemma D.1; Assumption 4 | r+ p. 7, r* p. 18; r* pp. 4, 6 |
| 1906.01736 | Chen, Chen, Sun, Wu, Hong | Distributed training with heterogeneous data: bridging median- and mean-based algorithms | fixed-point sentence; Thms 1, 3 | r+ p. 3; r* pp. 6, 7 |
| 1905.12938; 1901.09847; 2305.13187 | Safaryan, Richtarik; Karimireddy, Rebjock, Stich, Jaggi; Chzhen, Schechtman | Stochastic sign descent methods: new algorithms and better theory; Error feedback fixes SignSGD and other gradient compression schemes; SignSVRG: fixing SignSGD via variance reduction | SPB; Counterexample 1; p. 2 | r* |
| 2402.12828, TMLR | Schaipp, Garrigos, Simsekli, Gower | Tracking the median of gradients with a stochastic proximal point method | clipping tracks the median | r* pp. 1, 10 |
| 2305.01588, ICML 2023 | Koloskova, Hendrikx, Stich | Revisiting gradient clipping: stochastic bias and tight convergence guarantees | Thms 3.1, 3.2, p. 8 | r+ p. 6; r* p. 8 |
| 2006.15429; 2609.32962; 2610.28107 | Chen, Wu, Hong; Suvorikova et al.; Nekrasova et al. | Understanding gradient clipping in private SGD: a geometric perspective; Clipped or unclipped? Finite-sample trade-offs for averaged SGD under heavy-tailed noise; Weak-L^alpha noise, strong guarantees: gradient clipping under affine heavy tails | Exs. 1-2, Thm 2; Prop. D.5; Thm 5.5 | r+ p. 2, r* p. 5; r+ p. 30; r* pp. 12-13 |
| 1912.03194; 2512.14686; 2302.02589 | Zhang et al. 2020; He 2025; Tang, Wang, Chang | Why are adaptive methods good for attention models?; Bias-variance trade-off for clipped stochastic first-order methods [...]; z-SignFedAvg: a unified stochastic sign-based compression for federated learning | Lemma 9; p. 6; p. 3 | r* |
| 2204.02593; 2410.13954; 2507.09093 | Jakovetic et al.; Armacki et al.; Armacki et al. | Nonlinear gradient mappings and stochastic optimization [...]; Nonlinear stochastic gradient descent and heavy-tailed noise [...]; Sharp high-probability rates for nonlinear SGD under heavy-tailed noise via symmetrization | symmetric-noise assumptions; Thm 3 | r* |
| 2311.04161; 2604.26588; 2301.13334 | Puchkin, Gorbunov, Kutuzov, Gasnikov; Sun et al.; Kamath et al. | Breaking the heavy-tailed noise barrier in stochastic optimization problems; Median-of-means for Nash equilibrium seeking in heavy-tailed games; A bias-accuracy-privacy trilemma for statistical estimation | p. 4; p. 4; Thms 1.4-1.5 | r* |
| Avtomat. i Telemekh. 1980 no. 8 | Polyak, Tsypkin | Optimal pseudogradient adaptation algorithms | symmetric noise, odd phi | r* (Russian) |
| Ann. Statist. 5 (1977); Ann. Math. Statist. 17 (1946); Ann. Statist. 15 (1987) | Hoeffding; Halmos; Mandelbaum, Ruschendorf | Some incomplete and boundedly complete families of distributions; The theory of unbiased estimation; Complete and symmetrically complete families of distributions | abstracts; Halmos Lemma 2 | abs (Hoeffding, M-R: PDF blocked); Halmos r+ p. 38 |

Not opened (UNVERIFIED): Bahadur-Savage 1956, Huber 1964, Collins 1976, Fraser 1954, Bell-Blackwell-Breiman 1960,
Fabian 1960, Aved'yan 1967; the helper discarded 2512.23178, 2502.07923, 2605.07634 (nothing on necessity).

## Search queries

- L1 passes of 2026-12-21: arXiv-API id checks for every id above and title searches for the statistics papers
  (Hoeffding 1977, Halmos 1946, Bahadur-Savage 1956, Huber 1964, Collins 1976, completeness of order statistics);
  their web queries were not saved (lost with the interrupted transcripts).
- L1, 2026-12-22: web: `Hoeffding 1977 "boundedly complete" "symmetric unbiased estimator of zero" pdf`; fetch of the
  Project Euclid PDF (refused).
- Helper (ML side of Q7): clipped SGD bias asymmetric noise fixed point; "symmetric noise" necessary unbiased sign
  SGD; bounded estimator cannot be unbiased for the mean; signSGD fixed point median skewed noise; SDE signSGD drift
  asymmetric noise; normalized SGD / Lion biased under asymmetric noise; coordinate-wise median bounded skewness;
  Polyak-Tsypkin pseudogradient symmetric noise; necessity of symmetric noise for nonlinear SGD; arXiv API:
  abs:"clipping bias" AND abs:asymmetric, abs:"asymmetric noise" AND abs:clipped, abs:"symmetric noise" AND abs:sign
  AND abs:biased, abs:"nonlinear SGD" AND abs:symmetric, abs:unbiased AND abs:"bounded estimator" (no hit).
- Helper (leads): skewed-noise limit points of Adam/RMSProp; majority-vote assumption; Adam update as Student t,
  t-test, self-normalized sum, signal-to-noise (4 queries); sign descent and the median; Adam symmetry theorem;
  rare-token fixed points; coupled Adam; beta1 = beta2 potential; heavy-tailed sign bias; stationary distribution of
  Adam under skewed noise; Edgeworth expansion of the sign bias; biased limit point and skewness (17 in all).

## Addendum of the contradiction phase (22 Dec 2026, orchestrator)

Found by the prior-art referee of note T2 and read on the rendered page 4 by its editor, not by the author of this
note: Dereich and Jentzen, "Convergence rates for the RMSprop optimizer with full control of the hyperparameters",
arXiv:2608.30382 v1 (August 2026), Theorem 1.1: RMSprop (beta1 = 0) with eps in [0, 1] (eps = 0 included), beta in
[1/2, 1), bounded regular innovations (atoms allowed) and a Polyak-Lojasiewicz objective, with a remainder of order
(1 - beta)^2. So the sentence of this note that eps > 0 appears in every published limit theorem holds for Adam with
momentum only. The explicit leading term of the displacement (note T2) was not found in this source either.

