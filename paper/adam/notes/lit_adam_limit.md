# Where do Adam-type methods converge under stochastic noise? Literature check (agent L1)

Status: FIRST VERSION (written 15:48 CET, 2026-12-21), being completed. Every statement below marked
[rendered p. N] was read on a rendered page of the PDF; [text] = located with pdftotext only.

## Q1 (H1): limit of Adam with fixed beta1, beta2 and decreasing steps = zero of the stationary mean field?

Verdict: **PUBLISHED (the zero-of-the-mean-field characterization); the median/mean "Student location"
reading is NOT found.**

- Dereich, Jentzen, Kassing, "ODE approximation for the Adam algorithm: General and overparametrized setting",
  arXiv:2511.04622 (Nov 2025). [rendered pp. 2-4]
  - Definition 1.3 (Adam vector field), eq. (8): for innovation X (minus the stochastic gradient),
    `f^(j)(theta) = (1-alpha) E[ [ ((1-beta) sum_{k=-inf}^0 beta^{-k} |X^(j)(U_k,theta)|^2)^{1/2} + eps ]^{-1}
    sum_{k=-inf}^0 alpha^{-k} X^(j)(U_k,theta) ]` (alpha = beta1, beta = beta2): exactly our `phi(G)`
    (stationary mean of `m/(sqrt(v)+eps)` at a frozen parameter, coordinatewise), with eps > 0.
  - Theorem 1.5: eps in (0,inf), alpha in [0,1), beta in (alpha^2,1), non-summable decreasing step sizes with a
    regularity condition (10): Adam is an asymptotic pseudo-trajectory of the flow of f (in probability; a.s. if
    sum gamma_n^{1+p/3} < inf).
  - Abstract: "if the Adam algorithm converges, then the limit must be a zero of the Adam vector field, rather than
    a local minimizer or critical point of the objective function." Text p. 3: "the Adam vector field need not
    possess a gradient-like structure. Consequently, the Adam algorithm may fail to converge."
- Dereich, Do, Jentzen, von Wurstemberger, "Adam symmetry theorem: characterization of the convergence of the
  stochastic Adam optimizer", arXiv:2511.06675 (v2, 22 Jun 2026). [rendered pp. 2-9, 44, 48]
  - Theorem 3.2 (Adam limit theorem), p. 48: beta1 in (0,1), beta2 in (beta1^2,1), eps > 0, non-increasing steps,
    all moments finite, minibatch size M: if Theta_n -> vartheta in probability then f(vartheta) = 0 a.s., where
    `f_i(theta) = lim_N E[ (1-beta1) sum_{n<=N} beta1^n g_n / (eps + sqrt((1-beta2) sum_{n<=N} beta2^n g_n^2)) ]`
    (g_n = minibatch mean of M sample gradients) (eq. 240).
  - Theorem 1.1 (Adam symmetry theorem), p. 6: data X in {v,w} (two-point law in R^d), loss ||theta-x||^2,
    beta1 in (0,1), beta2 in (beta1^2,1), eps > 0: Adam converges to the minimizer (in L^p at rate sqrt(gamma_n),
    or at all) **iff X is symmetrically distributed**.
  - Theorem 1.2 (Adam error bounds), p. 8: bounded data, strongly convex objective, beta1^2 < beta2, beta2 >= 1/p:
    `(E||Theta_n - vartheta||^p)^{1/p} <= c_0 M^{-1} (1 - beta2 1_{[c_0,inf)}(M)) + c_beta sqrt(gamma_n)`:
    the bias is O((1-beta2)/M) for M >= c_0 (constant c_0 not explicit, independent of beta). Lemma 2.7 (p. 29,
    [text]): a zero theta_M of the vector field with ||theta_M - vartheta|| <= rho * calM / M, with
    calM proportional to (1-beta) eps^{-2} (blows up as eps -> 0).
  - No skewness formula: "skew" occurs only in the numerical Section 5.3 (skew-normal data) [text].
- Dereich, Jentzen, "Convergence rates for the Adam optimizer", arXiv:2407.21078 (2024). [text: abstract]
  Introduces the Adam vector field; "the Adam optimizer does typically not converge to critical points of the
  objective function [...] but converges with rates to zeros of this Adam vector field."

Difference with H1: (i) they need eps > 0 and beta1^2 < beta2; (ii) no identification of the zero as a location
statistic of the noise (median at beta2 = 0, mean as beta2 -> 1), no Student-statistic reading; (iii) no
leading-order constant. H1 as a *characterization* is therefore published; what may remain new is the
quantitative content (H2, H3, H9) and the structure (H10).

## Q5: AdaShift and ADOPT (decorrelating v from g)

- Zhou et al., "AdaShift: Decorrelation and Convergence of Adaptive Learning Rate Methods", arXiv:1810.00143,
  ICLR 2019. [rendered pp. 5-6] Sec. 3.3: "the net update factor for the gradient with large magnitude is smaller
  than these with small magnitude [...] a direct consequence of inappropriate correlation between v_t and g_t".
  Theorem 5 ("Decorrelation leads to convergence"): beta1 = 0, fixed alpha, v_t with a fixed distribution
  independent of g_t => "the expected net update factor for each gradient is identical". Algorithm 1:
  `m_t = sum_{i<n} beta1^i g_{t-i} / sum_{i<n} beta1^i`, `v_t[i] = beta2 v_{t-1}[i] + (1-beta2) phi(g_{t-n}^2[i])`,
  `theta_t[i] = theta_{t-1}[i] - alpha_t/sqrt(v_t[i]) m_t[i]` (bias correction and eps omitted by the authors).
- Taniguchi et al., "ADOPT: Modified Adam Can Converge with Any beta2 with the Optimal Rate", arXiv:2411.02853
  (NeurIPS 2024). [rendered pp. 6-7] Algorithm 1: `theta_t = theta_{t-1} - alpha_t m_t`,
  `v_t = beta2 v_{t-1} + (1-beta2) g_t^2`, `m_{t+1} = beta1 m_t + (1-beta1) g_{t+1}/max{sqrt(v_t), eps}`
  (eq. 13: normalization by sqrt(v_{t-1}+eps^2), i.e. normalize first, then average). Intro [text]: the
  non-convergence "stems from the correlation between the second moment estimate and the current gradient";
  Adam-style momentum also contributes (m_t contains past g that are in v_t). Theorem 4.1: rate
  min_t E[||grad f||^{4/3}]^{3/2} <= O(1/sqrt T) with constant step Theta(1/sqrt T).

## Q3 (H10): a potential when beta1 = beta2? Why does beta1 = beta2 work?

Verdict (provisional): **NOT FOUND** for the potential / convexity / weighted-geometric-median statement.
What is published about beta1 = beta2:
- Orvieto, Gower, "In Search of Adam's Secret Sauce", arXiv:2505.21829 (2025). [rendered pp. 8-9]
  Theorem 4.1: with beta = 1/(1+lambda), the online Gaussian variational problem (4) is solved by
  `m_{k+1} = beta m_k + (1-beta) g_{k+1}`, `sigma^2_{k+1} = beta sigma_k^2 + beta(1-beta)(m_k - g_{k+1})^2`.
  Eq. (9): `d_k = m_k / sqrt(m_k^2 + beta EMA_beta[(m_{k-1}-g_k)^2]) = sign(m_k)/sqrt(1 + sigma_k^2/m_k^2)`:
  "Adam may be interpreted as an adaptive mollified variant of Signum, where the mollification depends on the
  local noise-to-signal ratio"; eq. (11): steepest descent with trust region `1/sqrt(1+sigma_k^2/m_k^2)`;
  eq. (12) and Sec. C.2: Adam can be written `m_k/sqrt(m_k^2 + gamma EMA_tau[(a m_{k-1} - b g_k)^2])`
  "if and only if beta1 = beta2". Empirical finding: beta1 = beta2 is near optimal. No potential, no limit point.
- Fernandez-Hernandez et al., "Why beta1 = beta2 Is Dynamically Special in Adam", arXiv:2601.21739 (v4, Dec 2026).
  [text: abstract] Deterministic continuous-time decomposition: a "magnitude-lag term proportional to
  (tau2 - tau1) d log|g|/dt" vanishes exactly when beta1 = beta2 (v1 abstract: first-order gradient scale
  invariance iff beta1 = beta2). Noise-free; no potential.
- Liu, "Adam Converges in Nonsmooth Nonconvex Optimization", arXiv:2606.22326 (2026). [text] Uses
  beta1 = beta2 = beta (inspired by Orvieto-Gower, "not the only one that ensures convergence"); asymptotic
  convergence as beta -> 1.
- Nguyen, "How to Set beta1, beta2 in Adam: An Online Learning Perspective", arXiv:2510.03478 (ALT 2026).
  [text: abstract] FTRL view; prior analyses required beta1 = sqrt(beta2).
Elementary remark not found stated anywhere: for beta1 = beta2, |m| <= sqrt(v) (Jensen), so m/sqrt(v) in [-1,1].

## Q4 (H8): rare classes at Adam's / sign descent's fixed point

Verdict: **PARTIALLY PUBLISHED (sign-descent part published; RMSProp periodic-arrival closed form published;
random (Bernoulli/minibatch) arrivals and beta1 > 0 not covered).**
- Kar, "Why Adaptive Optimizers Underestimate Rare Tokens: Biased Fixed Points in the Softmax Output Layer",
  arXiv:2609.37535 (Sep 2026, preprint, 10 pp.). [rendered pp. 3-5]
  - Unigram model: output bias b in R^V, minibatch of B tokens i.i.d. from q, `g_t = p(b_t) - c_t/B`;
    `pi_i = 1-(1-q_i)^B` = probability that token i appears in a minibatch.
  - Theorem 3 (sign descent): `E[b_{t+1,i} - b_{t,i} | F_t] <= -eta (1 - 2 pi_i)` and a.s.
    `limsup (b_{t,i}-b_{0,i})/t <= -eta(1-2 pi_i)`: every token appearing in fewer than half of the minibatches
    has its logit driven down at a constant rate (this is H8's "ln 2" threshold: pi_i < 1/2 <=> q_i B < ~ln 2).
  - Theorem 4 (RMSProp, eps = 0, beta1 = 0, periodic arrivals: once every N >= 2 steps, q_i = 1/(NB), small eta):
    unique stable fixed point p* < q_i, p*/q_i depends only on N and beta2, not on eta; if N -> inf with
    beta2 = 1 - kappa/N, `p*/q_i -> rho(kappa) = kappa / (2(e^{kappa/2} - 1)) = 1 - kappa/4 + O(kappa^2)`, with
    `kappa = N(1-beta2) = (1-beta2)/(q_i B)`.
  - Proposition 5: SGD and AMSGrad (beta1 = 0) keep the unbiased fixed point p = q_i.
  - Sec. 5.2: random arrivals give a larger bias than the periodic formula; Adam with beta1 = 0.9 differs from
    RMSProp by at most 0.06 in log p (periodic arrivals); "Theorem 4 does not address beta1 > 0, random arrivals".
  - Difference with H8: H8 predicts a relative underestimation `c/(2 b pi)` with random arrivals, i.e.
    `(1-beta2)/(2 q B)` at beta1 = 0, twice Kar's periodic first-order term `kappa/4 = (1-beta2)/(4 q B)`.
    The factor 2 is what random (geometric) gaps should add; Kar's numerics are qualitatively consistent. The
    small-kappa random-arrival formula and the beta1-dependence through c remain unpublished as far as found.
  - Kar cites Stollenwerk & Stollenwerk (2025) for the same mechanism (second moments of frequent vs rare tokens
    shift the mean output embedding) [not opened, unverified].
- Kunstner et al. 2024 (arXiv:2402.19449): rare classes are *slow* under GD, not mis-estimated (to be checked).

## Q5: AdaShift and ADOPT -- consequence for the mean field

Both remove the current gradient from its own normalizer. In ADOPT, conditionally on the past,
`E[g_t / max(sqrt(v_{t-1}), eps) | F_{t-1}] = grad f / max(sqrt(v_{t-1}), eps)` coordinatewise (v_{t-1} is
F_{t-1}-measurable), so the frozen-parameter mean field is `grad f * E[1/max(sqrt(v),eps)]`: a positive diagonal
rescaling of the gradient, whose only zero is grad f = 0. This consequence (no skewness bias at the fixed point) is
our derivation from their update rule; neither paper states a fixed-point bias formula. AdaShift Theorem 5 states
it only for beta1 = 0 and an online finite family ("expected net update factor for each gradient is identical").

(To be completed: Q2, Q6, Reddi counterexample, Zhang 2022, source table, queries.)
