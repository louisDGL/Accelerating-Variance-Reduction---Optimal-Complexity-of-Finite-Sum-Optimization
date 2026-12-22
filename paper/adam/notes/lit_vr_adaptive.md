# Literature: variance reduction inside adaptive, sign-type and normalized steps (agent L2)

Status: THIRD VERSION (agent L2, 22 Dec 2026). Every formula, box, theorem, figure reading and quote of the second
version (21 Dec) was re-checked on rendered pages by two verification sub-agents; corrections folded in (Batardiere-Kwon
Fig. 3, hypotheses of Wang-Klabjan Thm 5.3, Sadiev pages, OSGM-SVRG epoch length, SUPER-ADAM Assumption 3, Bai et al.
hyperparameters, PROMISE logistic curves and venue, one Bock-Weiss quote); then completed (SVRAMD, AdaSpider, VRAdam,
Adam+, sign-type VR, Q5, sources, queries). Scope: novelty of H7 (`paper/adam/process/BRIEF.md`) and of a "SAGA table
inside Adam"; adaptive baselines. "Rendered" = read on a page image (110 dpi, figure crops up to 600 dpi); "text" =
located with `pdftotext` only; "abstract" = arXiv API abstract only. No independent review beyond this citation check.

## Verdicts in brief

- **Q1 (table inside Adam): published as a heuristic.** A SAGA or L-SVRG estimator feeding both m and v of Adam or
  RMSProp, constant learning rate, no eps, no theory (Batardiere-Kwon 2023, "AdamSAGA"); an SVRG estimator feeding m
  and v with a theory (VRADAM, eps > 0, lr alpha/t). v from RAW stochastic gradients: published with STORM-type
  estimators (SUPER-ADAM 2021, VRAdam of Li-Rakhlin-Jadbabaie 2023) and, without m, with L-SVRG/SARAH (Sadiev et al.
  v2, 2024). **Not found: a SAGA table with v from raw per-sample gradients (with or without m); any analysis of an
  Adam/RMSProp step fed by a SAGA table.**
- **Q2 (linear rate): partially published.** Linear rates under (generalized) PL with a constant step, for SVRG-type
  estimators in diagonal metrics BOUNDED BELOW: AdaGrad/RMSProp metrics of the VR estimator plus m I (SVRAMD, 2020/22),
  Adam's raw-gradient metric truncated at alpha (Sadiev et al. v2), a learned bounded step (OSGM-SVRG, 2026); none
  beats the unscaled method in its bounds. **Not found: a linear rate for an eps-free VR-fed Adam/RMSProp step
  (H7(i)), constant or geometric lr; for any coordinatewise adaptive step fed by a SAGA table; for sign/normalized
  steps with VR.** For SCALAR adaptive steps with a table: AdaGrad-type steps on SAGA have a sublinear guarantee only
  (Shestakov et al. 2025); MSAG (SAG table, Polyak-type step with known f*) claims convergence in the strongly convex
  setting, rate not checked (its PDF could not be opened).
- **Q3 (scale invariance, floor, geometric lr): partially published, exact gradients only.** With eps = 0 and constant
  lr, full-batch Adam/RMSProp on quadratics has 2-cycles of amplitude proportional to lr (Bock-Weiss 2022, Ma-Wu-E
  2021) or loss spikes (Bai et al. 2026); eps > 0 gives local linear convergence with a GD step lr/eps (Bock-Weiss
  2021). A geometric lr decay per outer loop is in VRADAM's experimental grid (eps > 0, winner not reported). **Not
  found: the floor (of order lr^2 in the objective) or scale-invariance analysis for VR-fed Adam, a linear rate with a
  geometric cooldown, the rescaled Markov chain of H7(i).** No VR-Adam paper discusses v near the optimum; all keep
  eps, lambda, m or alpha > 0.
- **Q4 (VR in an empirical-Fisher diagonal metric): published for L-SVRG and SARAH without momentum** (Sadiev et al.
  v2: `max(alpha, sqrt(EMA of minibatch mean of squared raw per-sample gradients))`, power 1/2 of the second moment,
  linear under PL). **Not found: SAGA in that metric, the diagonal computed from the table entries, the version with
  m, the reading as the eps-free limit metric of H7(ii).**
- **Q5:** ranked adaptive baselines at the end of Q5.

## Q1. Per-sample table (SAGA/SAG) or snapshot (SVRG) inside Adam / RMSProp / AdaGrad / sign

- **Batardiere, Kwon**, arXiv:2307.12615 v2 (8 Apr 2024; no journal reference on arXiv); rendered pp. 1-7. Algorithm 1
  (AdaLVR, p. 5): SAGA estimator `g = grad f_i(x) - grad f_i(xtilde_i) + (1/n) sum_j grad f_j(xtilde_j)` (or L-SVRG),
  `G_0 = 0`, `G_t = G_{t-1} + ||g||^2` (AdaGrad-Norm) or `+ diag(g g^T)` (Diagonal), `x <- Proj_{X,A_t}(x - eta G_t^{-1/2} g)`,
  output the average; no eps ("Our definition does not include a positive initial term eps in the definition of A_t",
  p. 3; pseudo-inverse). Theorem 1 (p. 4, p = 1/n): X compact convex, each `f_i` convex L-smooth, `x*` in X minimizes
  over R^d: `E f(xbar_T) - f(x*) <= C/T`, C explicit in eta, diam X, L, n, Delta_1 and a = 1 (Norm) or sqrt(d)
  (Diagonal); convex, sublinear. The experiments "skip the projection step" (text, p. 4). **Section IV** (p. 7): "We
  suggest replacing g^(t) by SAGA or L-SVRG-type gradient estimator in (1) and (2)". RMSprop (1)
  `G_t = gamma diag(g g^T) + (1-gamma) G_{t-1}`, "gamma = 0.9 for RMSprop" (weight 0.9 on the NEWEST square as printed,
  the reverse of the usual convention); Adam (2)
  `m = beta1 m + (1-beta1) g`, `G = beta2 G + (1-beta2) diag(g g^T)`, `x <- x - eta G^{-1/2} m`, beta1 = 0.9,
  beta2 = 0.999; no eps and no bias correction anywhere for these methods. Fig. 3 legend: RMSpropSAGA, AdamSAGA,
  AdamL-SVRG, RMSpropL-SVRG, RMSprop, Adam. **Experiments** (p. 4, Fig. 3 p. 6): "multivariate logistic regression with
  no regularization" (convex, not strongly convex) on Covtype (n = 581012, d = 378, minibatch 10) and scMARK
  (n = 19998, 300 features, d = 8400, minibatch 1); CONSTANT learning rate, one panel per L~ in {0.001, ..., 100}
  ("each value corresponding to a guess of the value of the smoothness parameter L"; map L~ -> eta not printed); no
  schedule, no restart; 20 passes; metric `log(f_train/f*_train - 1)` (base not stated). Fig. 3 at 600 dpi: on Covtype
  the best value, about -6.1 at 20 passes, is reached at L~ = 1 by AdamSAGA and RMSpropSAGA (overlapping), after about
  -3.3, -4.8, -5.6 at 5, 10, 15 passes (slowing, no floor, no straight segment); same L~: plain Adam about -5.3,
  AdamL-SVRG about -4.4; at L~ = 0.001 all curves sit near +3. scMARK: from about +2.6, lowest about -0.15 (AdamSAGA,
  L~ = 0.1). Nothing on floors, eps, v near the optimum or schedules. Conclusion (p. 7): "We empirically show that Adam
  and RMSprop benefit from variance reduction even more"; "the study of the nonconvex and strongly convex cases are of
  interest"; "convergence guarantees for Adam and RMSprop combined with variance reduction is an interesting line of
  research". Papers citing it (Semantic Scholar, 21 Dec): FedAdaVR (Howlader, Chen, Xie, Liu, arXiv:2601.22204;
  abstract: a SAG-type table over CLIENTS, nonconvex, AdaGrad), MSAG (Gower, Kunstner, Schmidt, below; abstract page),
  one unrelated applied paper: none analyses AdamSAGA.
- **Wang, Klabjan**, arXiv:2210.05607 v2 (29 Jan 2026); rendered pp. 1, 4-8, 26, 30. VRADAM (Algorithm 2, p. 5):
  minibatch SVRG estimator `g = grad F^B(w) - grad F^B(wtilde) + grad F(wtilde)` feeds `m` and `v = beta2 v + (1-beta2) g ⊙ g`;
  bias corrections; `V = diag(vtilde + eps)` (eps inside the root), `w <- w - alpha_t V^{-1/2} mtilde`, alpha_t indexed
  by the OUTER loop t; option (A) resets m, v at each snapshot, (B) carries them; snapshot projected on a ball of radius
  `M' = min{M, U ||w||}`, U < 1; experiments "do not apply projections" (p. 7). **What diverges** (Sec. 3, p. 4): plain
  Adam (eps > 0) on OP(delta), one-dimensional, strongly convex, two-point skewed noise (`P(xi=1) = (1+delta)/(1+delta^4)`,
  `G(w;1) = w/delta + delta^4`, `G(w;2) = w/delta - 1`, `w* = -delta^2`): Thm 3.1, for delta large, every start and every
  `alpha_t <= alpha` with `sum alpha_t = inf`, "Adam does not converge in expectation" (no condition on beta1, beta2,
  eps); Thms 3.2-3.3: minibatch versions (any fixed b; b = N - 1). In our terms: the skewed-noise bias of H1/H8, not a
  blow-up. Fig. 1 (delta = 10): from w0 = w*, Adam's error rises to about 100, VRADAM's stays 0. **v near the
  optimum:** not discussed (text search: vanish, near, small, scale, eps, denominator; hits rendered); Lemma B.7 (p. 26):
  `||m|| <= 3G`, `||v|| <= 9G^2`; the proofs floor the denominator by eps (`1/sqrt(eps)`, `1/eps`, eqs. 16-19, p. 30).
  **Experiments** (pp. 7-8): logistic regression (CovType, MNIST, NSL-KDD, embedded CIFAR-10; no regularization
  mentioned), FFN/CNN, Llama-7B; batch 64, beta = (0.9, 0.999), 3 seeds; schedules tuned among `alpha_0`, `alpha_0/t`
  and the GEOMETRIC `alpha_0 gamma^t`, `alpha_0 in {5e-4, ..., 5e-2}`, `gamma in {0.6, 0.8, 0.95}`, winner not reported;
  inner loop `m ~ N/b`; 15 epochs for VRADAM, 50 for the others; Fig. 2: linear-scale "Training Loss" vs "Number of
  Gradient" (caption "Test losses"): floors and linear phases cannot be read.
- **Dubois-Taine, Vaswani, Babanezhad, Schmidt, Lacoste-Julien** (AdaSVRG), arXiv:2102.09645 v2; rendered pp. 3, 5, 9,
  15: AdaGrad restarted in each SVRG inner loop (`G_0 = 0`, `G_t = G_{t-1} + ||g_t||^2`, `A_t = G_t^{1/2}`, projection),
  snapshot = inner average; diagonal and full-matrix variants (Algorithm 5, p. 15, `G_0 = delta I`). v from the VR
  estimator.
- **Yin, Xu, Li, Darrell, Liu**, "A coefficient makes SVRG effective", arXiv:2311.05589 v2 (ICLR 2025 printed);
  rendered pp. 6, 22, 24. Algorithm 2 "alpha-SVRG with AdamW": `g = grad f_i(theta) - alpha_t (grad f_i(theta_past) -
  grad f(theta_past))`, `m`, `v = beta2 v + (1-beta2) g^2`, `theta <- theta - eta m/(sqrt(v)+eps) - lambda theta` (no bias
  correction); `alpha_t = alpha_0 (1 - s(t)/T)`, constant within an epoch (eq. (13)), `alpha_0 = 0.5`: ends near AdamW.
- **Huang, Li, Huang**, SUPER-ADAM, arXiv:2106.08208 v10 (NeurIPS 2021 printed); rendered pp. 4-8. Case 1:
  `v_t = beta v_{t-1} + (1-beta) grad f(x_t; xi_t)^2` (RAW), `H_t = diag(sqrt(v_t) + lambda)`,
  `xtilde_{t+1} = argmin_{x in X} <g_t, x> + (1/(2 gamma)) (x-x_t)^T H_t (x-x_t)`, `x_{t+1} = (1-mu_t) x_t + mu_t xtilde_{t+1}`,
  `g_{t+1} = alpha_{t+1} grad f(x_{t+1}; xi_{t+1}) + (1-alpha_{t+1})[g_t + tau(grad f(x_{t+1}; xi_{t+1}) - grad f(x_t; xi_{t+1}))]`,
  tau in {0,1} (tau = 1: STORM). Assumption 3: `H_t >= rho I_d > 0` (`rho >= lambda`: remark, p. 6). Nonconvex:
  `O~(T^{-1/3})` (Thm 1), `O~(T^{-1/4})` (Thm 2).
- **Li, Rakhlin, Jadbabaie**, "Convergence of Adam under relaxed assumptions", arXiv:2304.13972 v3; rendered p. 11,
  Algorithm 2 "Variance-Reduced Adam (VRAdam)": `m_t = (1-beta) m_{t-1} + beta grad f(x_t, xi_t) + (1-beta)(grad f(x_t, xi_t)
  - grad f(x_{t-1}, xi_t))` (STORM-type), `v_t = (1-beta_sq) v_{t-1} + beta_sq (grad f(x_t, xi_t))^2` (RAW),
  `vhat_t = v_t/(1-(1-beta_sq)^t)`, `x_{t+1} = x_t - eta/(sqrt(vhat_t) + lambda) ⊙ m_t`, constant eta and beta, mega-batch
  start; nonconvex, O(eps^-3) (abstract). Second raw-v instance (name clash with VRADAM).
- **Li, Wang, Zhang, Cheng**, SVRAMD, arXiv:2012.13760 v3 (arXiv journal ref "Machine Learning (2022)"); rendered
  pp. 5, 9, 11, 12. Algorithm 2 (p. 9): `v = grad f_{I~}(y_k) - grad f_{I~}(y_1) + g_t` (ProxSVRG+, `g_t` a batch-B_t gradient at
  the snapshot), `y_{k+1} = argmin_y {alpha_t <v, y> + alpha_t h(y) + B_{psi_tk}(y, y_k)}`, psi_tk m-strongly convex
  (Assumption 1, p. 5; Example 3: `psi = (1/2)<x, Hx>`, `H >= cI`). Algorithm 3 (p. 12), VR-AdaGrad:
  `H_tk = diag(sqrt(sum of all squared VR estimates so far) + m)`; "Variance Reduced RMSProp (VR-RMSProp) is similar"
  (text, p. 13). v from the VR estimator plus a floor m; deep-network experiments.
- **Yu, Chen, Feng**, arXiv:2611.11277 v1 (8 Nov 2026); rendered pp. 4-14: "VR-Adam-SHANG" (scalar, diagonal), STORM
  estimator `g_{k+1} = grad f(x_{k+1}, xi) + rho_k (g_k - grad f(x_k, xi))`, `rho_k = 1 - a_k`, `a_k = 2/(k+4)`, no refresh;
  `p_{k+1} = (1/2)[(1-a_k) p_k + sqrt((1-a_k)^2 p_k^2 + 4 a_k gamma ||g_{k+1}||^2)]` (diagonal: `g_{k+1}^2`, eq. (43)),
  step `P^{-1} g`, no eps, `p_0 = 2L`; convex, projection; `O(E_0/K^2 + (R sigma + L_delta R^2)/sqrt K)` (eq. (3)).
- **MARS** (Yuan, Liu, Wu, Zhou, Gu, arXiv:2411.10438 v4, ICML 2025 printed; rendered p. 6), Alg. 2 MARS-AdamW:
  `c_t = grad f(x_t, xi_t) + gamma_t beta1/(1-beta1) (grad f(x_t, xi_t) - grad f(x_{t-1}, xi_t))`, clipped to unit norm, m and
  `v = beta2 v + (1-beta2) ctilde^2` from it, bias corrected, eps outside the root; Remark 3.2: v is "the exponential
  moving average of the square norm of c_t rather than the square norm of the stochastic gradient"; Remark 3.3
  recommends MARS-approx (`grad f(x_{t-1}, xi_{t-1})`). STORM-type, no finite-sum anchor; LLM training.
- Sign-type and LMO steps with VR (sublinear, nonconvex unless stated): SignSVRG (Q2); SSVR (Jiang, Yang, Yang, Zhang,
  arXiv:2406.00489 v3, abstract: signs of VR estimators, finite-sum rate `O(m^{1/4} d^{1/2} T^{-1/2})`); SignRVR (Qin,
  Liu, Xu, arXiv:2310.15976 v4, abstract: "signs an SVRG estimator anchored at the beginning of every epoch",
  `O(sqrt(d/T))`; without VR, on "a one-dimensional two-component strongly convex quadratic, the expected gradient norm
  at every SignRR inner iterate equals 1/2"); momentum VR in LMO/Muon steps (Qian, Rammal, Kovalev, Richtarik
  arXiv:2512.16598; Kovalev, Borodich arXiv:2511.11466; abstracts); Li, Tang, Zou arXiv:2602.11557 (abstract: VR
  recovers the full-batch implicit bias of steepest descent "albeit at a slower convergence rate"). Other VR estimators
  in Adam-like steps (abstracts): Adam-MICE (Carlon, Espath, Lopez, Tempone, arXiv:2011.01718 v6); an "Adam-like
  extension" of SVRG by posterior correction (Daheim, Mollenhoff, Ang, Khan, arXiv:2512.01930 v2, ICML 2026 per arXiv).
  Adam+ (Liu, Zhang, Orabona, Yang, arXiv:2011.11985 v1; rendered p. 3, Alg. 1): `eta_t = alpha beta^a/max(||z_t||^{1/2}, eps_0)`,
  `w_{t+1} = w_t - eta_t z_t`, `z_{t+1} = (1-beta) z_t + beta g_{t+1}(what_{t+1})` at the extrapolated point
  `what_{t+1} = (1-1/beta) w_t + (1/beta) w_{t+1}`: a scalar step, no coordinatewise v ("Adam+ does not employ
  coordinate-wise learning rates"); nonconvex, not a finite-sum method.
- Scalar adaptive steps fed by a table: Shestakov, Parfenov, Beznosikov, "Unified theory of adaptive variance
  reduction", arXiv:2511.04569 v1 (rendered pp. 5-6): estimators satisfying a recursive variance assumption (L-SVRG
  Lemma 1; SAGA and others in Sec. 5), Theorem 3: `gamma_t = 1/((max{sqrt((B rho2 + AC)/(rho1 rho2)); 1})^{1-alpha}
  (sum_{i<t} ||g^i||^2)^alpha)`, alpha in (0, 1/3), L-smooth: `(1/T) sum E||grad f(x^t)|| <= O(T^{-1/2})` (sublinear,
  parameter-free); the linear rate (Theorem 2, PL) is for a CONSTANT step. MSAG, a SAG table with a truncated model and
  an adaptive step from a known lower bound on the loss (Gower, Kunstner, Schmidt, "Variance reduced model based
  methods: new rates and adaptive step sizes", NeurIPS 2023 OPT workshop poster; abstract page only; convergence
  claimed in the strongly convex setting, rate not stated there).
- So: v from the VR estimator (VRADAM, AdaSVRG, AdaLVR/AdamSAGA, alpha-SVRG-AdamW, MARS, SVRAMD, VR-Adam-SHANG) and v
  from raw stochastic gradients (SUPER-ADAM, VRAdam-LRJ: STORM; Sadiev: L-SVRG/SARAH, no m) are both published.

## Q2. Linear rate to the exact minimizer for Adam/sign-type steps with VR, strongly convex finite sums

- **SVRAMD** Theorem 4 (rendered p. 11): psi_tk m-strongly convex, Lipschitz gradients, bounded variance, "generalized
  P-L condition" (Definition 2, text p. 6: `||g_{X,t}||^2 >= 2 mu (F(x) - F*)` with the generalized gradient of the current
  proximal function); `alpha_t = m/L`, `B_t = n ∧ (10 sigma^2/(eps m^2 mu))`, `b_t = b`, `K = floor(sqrt(b/32)) ∨ 1`:
  SFO complexity `O((n ∧ sigma^2/(mu eps)) (1/(mu sqrt b)) log(1/eps) + (b/mu) log(1/eps))` ("linear convergence rate").
  Covers VR-AdaGrad/VR-RMSProp with the floor m; the Euclidean step is at most `alpha_t/m = 1/L`; the authors
  conjecture that VR-AdaGrad and VR-RMSProp "cannot" converge faster than ProxSVRG+, "at least not in the nonconvex
  case" (text, p. 13).
- **Sadiev et al.**, arXiv:2206.00285 v2 (rendered pp. 4-8, 10-11): Scaled SARAH (Alg. 1, p. 6) / Scaled L-SVRG (p. 8),
  `w <- w - eta Dhat^{-1} v`, `D_t = beta D_{t-1} + (1-beta) diag(z ⊙ Hess_J z)` (Hutchinson, eq. (4)), `Dhat = max(alpha, |D|)`;
  Theorem 2 (pp. 7-8, SARAH): smoothness + PL, `eta <= alpha/(L(1+sqrt((1-p)/p)))`,
  `T = O(max{1/p, (L Gamma/(mu alpha))(1+sqrt((1-p)/p))} log(Delta_0/eps))`; p. 4: "first preconditioned methods that
  achieve a linear rate of convergence under the PL assumption". Adam-type metric: Q4.
- **Shestakov, Parfenov, Beznosikov** (arXiv:2511.04569 v1, rendered p. 5): Theorem 2, PL, CONSTANT step
  `gamma <= min{(1/L)(1 + sqrt((B rho2 + 4AC)/(rho1 rho2)))^{-1}, min{rho1, rho2}/(2 mu)}`: `V^T <= (1 - gamma mu)^T V^0`
  for every estimator of their class (SAGA included: lemma on p. 7, text); their adaptive step (Theorem 3) has only a
  sublinear guarantee.
- **OSGM-SVRG** (Zhang, Gao, Ye, Udell, arXiv:2609.11751 v3; rendered pp. 5, 9-11): Theorem 4.8 (p. 11), each f_i
  convex, L-smooth, mu-strongly convex, `diam(P) = O(1/L)`: linear with a learned bounded step if `c <= 1/(kappa(kappa+1))`
  (scalar), `c <= alpha_low mu` (matrix), `c <= 1/(4 kappa(kappa+1))` (momentum); epoch length `9 kappa^3`,
  `9/(alpha_low^2 mu^2)`, `72 kappa^3` (Remark 4.9). Not a second-moment metric.
- **Wang-Klabjan** Theorem 5.3 (rendered p. 6), as printed: "Let (1) and (3) in Assumption 5.1 be satisfied. Let
  alpha_t = alpha/t and we require C_2 = 2c(1-beta1)/sqrt(9G^2+eps) < 1/alpha m, where G is given in Lemma 5.2. Then ...
  VRADAM with Option (A) satisfies F(wtilde_T) - F* <= O(T^{-C_2 m alpha}) almost surely" (c-strong convexity; G from
  the projection; item (3): `M > (sqrt(L^2+c^2)/c)||w*||`). Exponent < 1, eps > 0, option (A): not linear.
- **AdaSVRG** Theorem 3 (rendered p. 5): inner length `4 rho^2/eps` (b1) or `4 rho^2/(f(w_k) - f*)` (b2),
  `E[f(w_K) - f*] <= (3/4)^K [f(w_0) - f*]`, `O((n + 1/eps) log(1/eps))` gradients; f convex, f_i L_max-smooth, bounded
  domain, rho known: linear in outer loops only; p. 9: "extend our theory to the strongly-convex setting" (future work).
- **SignSVRG** (Chzhen, Schechtman, arXiv:2305.13187 v1; rendered pp. 5, 6, 9): `x+ = x_t - gamma sign(grad f_i(x_t) -
  grad f_i(xtilde) + g + G_t ⊗ U_t)`, `U_t ~ Unif([-1,1]^d)`, `G_t = L_q ||x_t - xtilde||_q + ||g||_p` (V1), refresh when
  `||x+ - xtilde||_q > D`; Corollary 2: `gamma = alpha/sqrt(dT)`, bound on `E sqrt(f(xbar_T) - f*)`. Sec. 4.2 "On the
  absence of linear rates for strongly convex functions": sign GD on x^2/2 "does not converge linearly for any fixed
  step-size"; "While this is not a proof of the absence of linear rates for SignSVRG, this argument is still
  plausible"; p. 6: "Var(sign(...)) ≈ d is not expected to go to zero".

## Q3. Scale invariance when the VR estimator feeds m and v; floor at constant lr; geometric lr

Deterministic (full-batch) Adam, the limit of a perfect VR estimator:
- **Bock, Weiss**, "Non-convergence and limit cycles in the Adam optimizer", arXiv:2210.02070 v1; rendered pp. 3-7.
  For `f(w) = c w^2/2`, map without bias correction, eps fixed to 0 (their eps enters as `sqrt(v + eps)`), eq. (4),
  p. 5: `m~ = (1/2) c (beta1-1)^2 alpha/(beta1+1)^2`, `v~ = (1/4) alpha^2 (beta1^2 - 2 beta1 + 1) c^2/(beta1+1)^2`,
  `w~ = (1/2) alpha (beta1-1)/(beta1+1)`, "with (-m~, v~, -w~) the other point", all beta1 != ±1 (checked by hand by a
  verification sub-agent, and numerically here for three (beta1, beta2, alpha, c)): amplitude
  `alpha (1-beta1)/(2(1+beta1))`, proportional to lr, independent of c and beta2 (objective `c w~^2/2 ~ alpha^2`).
  "a very lengthy expression for the eigenvalues which does not depend on alpha or c"; "So the stability of the limit
  cycle depends on beta1 and beta2 only"; "For typical beta1, beta2 the limit cycle will not
  turn up in numerical simulations as it is unstable" (p. 5), yet "often attractive, see Figure 1" (p. 5) and "we cannot
  show exponential stability" (p. 6). Persists for small eps > 0 except at one value c^ (eq. (5)); abstract: with bias
  correction 2-limit-cycles exist "for all choices of the hyperparameters"; Theorem 2: "the algorithm does not converge
  globally" (p. 7).
- **Ma, Wu, E**, arXiv:2009.06125 v2 (PMLR vol. 145, 2021, printed); rendered pp. 3, 10: "For low dimensional strongly
  convex objective functions, RMSprop can converge to a 2-periodic solution. For example, if the objective function is
  f(x) = x^2/2, then the 2-periodic solution is an oscillation between x = eta/2 and x = -eta/2, where eta is the
  learning rate" (Fig. 6, eta = 0.01; eps outside the root); Adam behaves like signGD "when a and b are sufficiently
  large compared to eta", `beta2 = 1 - a eta`, `beta1 = 1 - b eta`.
- **Bai, Zhao, Zhou, Xu, Zhang**, arXiv:2603.09581 v2 (ICML 2026 printed); rendered pp. 1, 3, 4: SignGD "cannot converge
  with constant stepsize and stagnates at O(L(eta))"; "We take eps = 0 since non-zero eps eventually dominates sqrt(v_t)
  as gradients vanish, reducing Adam to momentum-GD"; for `L = x^k/k`, "for k = 2 ... Adam fails with loss spikes ...,
  while for k > 2, it achieves stable exponential convergence" (Fig. 2: beta1 = 0.9, beta2 = 0.93; eta not printed).
- **Bock, Weiss**, "Local convergence of adaptive gradient descent optimizers", arXiv:2102.09804 v1; rendered pp. 1, 2, 4.
  Denominator `sqrt(v + eps^2)` (Alg. 1); Corollary III.4, positive definite Hessian at the minimum: if
  "(alpha/eps) max_i (mu_i)(1-beta1) < 2 beta1 + 2 ... then Algorithm 1 converges locally with exponential rate"; the
  Jacobian at `(0, 0, w*)` contains `I - (alpha(1-beta1)/eps) Hess`; "purely qualitative" (small learning rates, p. 1).
  So eps > 0 removes the floor inside the eps-dominated region at the price of a GD step `alpha/eps` (a VR-fed Adam with
  eps > 0 then ends as SAGA/SVRG with heavy ball and step `alpha/eps`: my reading, stated nowhere with VR).
- Sign GD: SignSVRG (Q2); scaled signGD converges linearly on strongly convex and PL objectives (Li, Lin, Li, Hong, Chen,
  arXiv:2109.01806, abstract).

Geometric schedules. Exact gradients or sharp problems: Goffin 1977 and Davis et al. 2018 (checked in
`paper/paper_saga_to_muon.tex`, not reopened); Davis, Drusvyatskiy, Charisopoulos arXiv:1907.09547 (abstract); Kim
arXiv:2508.13569 (abstract: subgradient descent with geometric steps, linear under a positive inverse condition
number); Muon with exact gradients: Ma, Huang, Chi, Chen arXiv:2601.13474 (cited in the project paper, not reopened).
With VR: the project's Proposition "fixed lengths fed by a table" (`paper/paper_saga_to_muon.tex`, prop:schedule: SAGA
table, polar step, `eta_t = eta_0 rho^{t/2}`, linear for tables of bounded age; (c): least squares, scale-invariant map,
`u_t/eta_t` a time-homogeneous Markov chain; its Sec. "Relation to prior work" records the SAGA-table version as not
found). Practice: VRADAM's grid contains `alpha_0 gamma^t` per outer loop (eps > 0; no analysis; winner not reported).
SignSVRG uses `alpha/sqrt(dT)`. Not found: step decay or restarts with VR inside sign, normalized or Adam steps with a
linear rate (queries below).

How the VR-Adam family treats v and eps near the optimum (rendered unless stated): VRADAM: eps > 0, the proofs floor
the denominator by eps. AdamSAGA/RMSpropSAGA: no eps, constant lr, 20 passes on unregularized logistic regression,
stopped at about -6.1 in `log(f/f* - 1)` (base not stated: 2e-3 if natural, 8e-7 if decimal), where no floor is
visible. MARS-AdamW: v from the corrected estimator, eps, never near an optimum (LLMs). alpha-SVRG-AdamW: eps, VR
damped to `alpha_0/T`.
SUPER-ADAM and VRAdam-LRJ: raw v plus lambda > 0. Sadiev: raw v truncated at alpha. SVRAMD: VR v plus m. VR-Adam-SHANG:
no eps, `p_0 = 2L`, weight `1 - a_k -> 1`. AdaSVRG: AdaGrad-Norm restarted at `G_0 = 0`, so each inner loop starts with
the scale-invariant step `eta g/||g||`, then the step decreases. AdaLVR: accumulated squares of VR estimates tend to a
finite limit if square summable (my remark), so the step tends to a positive constant.

## Q4. SAGA/SVRG in a diagonal metric from per-sample second moments (empirical Fisher diagonal)

- **Sadiev, Beznosikov, Almansoori, Kamzolov, Tappenden, Takac**, arXiv:2206.00285 **v2** (14 Jan 2024); rendered p. 29,
  Appendix C "Lemma 1 for Adam": "`D_t^2 = beta_t D_{t-1}^2 + (1-beta_t) H_{J_t}^2`, `D_0^2 = (1/|J_0|) sum_{j in J_0}
  diag(grad f_j(w_0) ⊙ grad f_j(w_0))`, `beta_t = (beta - beta^{t+1})/(1 - beta^{t+1})`, `H_{J_t}^2 = (1/|J_t|) sum_{j in J_t}
  diag(grad f_j(w_t) ⊙ grad f_j(w_t))`, `(Dhat_t)_ii = max{alpha, |D_t|_ii}`"; Lemma 2: "0 < alpha <= Gamma = M" from
  `||grad f_j(w_t)||_2 <= M` (p. 10, used p. 30). Step `w <- w - eta Dhat^{-1} v_t`, `v_t` SARAH/PAGE-type (p. 6) or
  L-SVRG (p. 8), no m. So the metric is `max(alpha, sqrt(EMA of a minibatch empirical Fisher diagonal))` at the CURRENT
  iterate: power 1/2 of the second moment (Adam's), raw gradients that do not vanish at the minimizer. Table 3 (p. 11),
  PL column: "Scaled L-SVRG with Adam preconditioner (ours)" `O([n + (M/alpha) n^{2/3} L/mu] log(1/eps))`, "Scaled
  SARAH with Adam preconditioner (ours)" `O([n + (M/alpha) sqrt(n) L/mu] log(1/eps))` (Hutchinson: `sqrt(d) L/alpha`).
  Caveat (Sec. 5, p. 10): "our estimates are inferior to the bounds of the unscaled methods". v1 (1 Jun 2022) has no
  such analysis (text search, rendered pp. 1, 8, 29). This is H7(ii) for L-SVRG/SARAH, without m, truncated at alpha.
- SVRAMD VR-RMSProp (Q1): metric from the squared VR ESTIMATOR plus m (H7(i) with a floor), not per-sample moments.
- SUPER-ADAM and VRAdam-LRJ (Q1): power 1/2 of an EMA of squared raw stochastic gradients, lambda > 0, STORM.
- AdaLVR-Diagonal (rendered p. 5): accumulates squares of the VR estimator (power 1/2).
- OSGM-SVRG (rendered pp. 9-10): diagonal step of power 1 learned online ("memory and computation cost comparable to
  Adam", abstract); fixed metrics: iPreSVRG/iPreKatX (Liu, Feng, Yin, arXiv:1905.09734, text), PROMISE (Q5), Bregman
  SAGA (Dragomir, Even, Hendrikx 2021; cited in the project paper, not reopened).
- Table-based empirical Fisher: for a GLM `f_i(w) = l_i(<x_i, w>)` a SAGA table stores scalars `s_i = l_i'(<x_i, phi_i>)`,
  so `(1/n) sum_i s_i^2 (x_i ⊙ x_i)` (a stale empirical Fisher diagonal) is maintained in O(nnz(x_i)) per replaced
  entry. Not found in any source above (queries below).

## Q5. Baselines: adaptive or diagonally preconditioned VR methods

Non-adaptive competitors (PROMISE, Katyusha, L-Katyusha, Point-SAGA, SLBFGS, block BFGS, SVRN, Catalyst, Benchopt)
are in `paper/adam/notes/lit_matrix_family_sota.md` (agent L4). PROMISE re-verified here (arXiv:2309.02014 v3,
rendered pp. 33-35; JMLR template, no journal reference on arXiv: venue unverified): 17 ridge + 34 l2-logistic
problems, `nu = 1e-2/n_tr`, target 1e-4 of F(w*) (scikit-learn), 200 passes, competitors with "tuned hyperparameters";
share solved at 200 passes: ridge PROMISE 0.65-0.88 vs SLBFGS 0.47, L-Katyusha 0.35, SAGA 0.24, SVRG 0.18; logistic
SketchySAGA/SketchyKatyusha about 0.88-1.0, SketchySVRG about 0.65-0.74, SLBFGS about 0.88, SAGA about 0.53, SVRG about
0.47, L-Katyusha about 0.50. Not in L4's table: SAPPHIRE (Sun, Frangella, Udell, arXiv:2501.15941, abstract:
sketch-preconditioned VR, "condition-number-free linear convergence", "often converges 20 times faster than ...
Catalyst, SAGA, and SVRG" on lasso and logistic regression).

Fair numpy implementation on a GLM (ridge logistic/softmax, least squares): a per-sample gradient is `s_i x_i` (plus
ridge), so every diagonal second-moment metric costs O(b d) per step; count passes as gradient evaluations / n (SAGA 1
per sample; SVRG-type 2 per sample plus n per refresh; STORM-type 2 per sample); tune every method on the same number
of learning rates with the same grid ratio, keep published defaults plus one alternative for the other parameters,
several seeds, passes to a fixed accuracy (as in the project's M8). Ranked by threat to a table-fed Adam (H7):
1. **AdamSAGA / RMSpropSAGA** (Batardiere-Kwon): the published form of H7(i) at constant lr. Implement as printed (SAGA
   table of scalars, m and v from the SAGA estimator, no eps, beta = (0.9, 0.999)) plus RMSprop with the usual weight
   convention. Mandatory: a new variant must beat it at equal tuning.
2. **VRADAM** (Wang-Klabjan) with its per-outer-loop geometric schedule (`gamma in {0.6, 0.8, 0.95}`), option (A),
   eps = 1e-8, `m ~ n/b`: the published practice closest to the geometric cooldown of H7(i). One day.
3. **Scaled L-SVRG / SARAH with Adam preconditioner** (Sadiev v2) and "SAGA in that metric" (= H7(ii) without m):
   beta in {0.9, 0.99, 0.999}, alpha over 2-3 decades; the only linear-rate theory in the raw-gradient metric;
   the Hutchinson version is cheap on GLMs (`Hess_J z = X_J^T diag(l'') X_J z/|J|`). One day.
4. **VR-RMSProp / VR-AdaGrad** (SVRAMD): SVRG-type with floor m; theory `K = sqrt(b/32)`, in practice `K ~ n/b`.
   Half a day.
5. **OSGM-SVRG**, diagonal (2026): learned bounded diagonal step, linear in theory with tiny c and `m = O(kappa^3)`;
   use the paper's practical variant (a hypergradient at the snapshot each epoch). One day; threat on badly scaled
   features (heuristic).
6. **AdaSVRG** (diagonal), **AdaLVR**-Diagonal, **AdaSpider** (Kavis, Skoulakis, Antonakopoulos, Dadi, Cevher,
   arXiv:2211.01851 v1, NeurIPS 2022 per arXiv; rendered pp. 5, 6, 10: SPIDER estimator `nabla_t = grad f_i(x_t) -
   grad f_i(x_{t-1}) + nabla_{t-1}`, full gradient every n steps, `gamma_t = 1/(n^{1/4} beta_0 sqrt(n^{1/2} G_0^2 +
   sum_{s<=t} ||nabla_s||^2))`, nonconvex `O~(n + sqrt(n)/eps^2)`; footnote 2 on p. 6 describes a sqrt(n) schedule,
   apparently SpiderBoost's): tuning-free steps with sublinear theory; easy; low threat after tuning (heuristic).
7. **STORM-type adaptive methods** (SUPER-ADAM, MARS-AdamW, VRAdam-LRJ, VR-Adam-SHANG; alpha-SVRG-AdamW): no
   finite-sum anchor except alpha-SVRG, sublinear theory; one representative suffices; low threat at 1e-6 (heuristic).

## Algorithmic consequences

1. **Unpublished variant** (after the queries below): SAGA table plus v from RAW per-sample gradients stored at the table
   points (table-based empirical Fisher diagonal, O(nnz(x_i)) per replaced entry on a GLM), eps = 0, with or without m.
   If H7(ii) holds it tends to SAGA in the fixed metric `diag(F*)^{1/2}` (F* the empirical Fisher diagonal at w*), so a
   constant lr should converge linearly (heuristic); a proof could combine Sadiev's bounds `alpha I <= D <= M I`
   (Lemmas 1-2 for Adam) with a SAGA Lyapunov function (not found anywhere). Closest published: Sadiev's Scaled L-SVRG
   with Adam preconditioner (current-iterate minibatch squares, EMA, truncation alpha, no m).
2. **For H7(i) the novelty is the analysis, not the practice**: the algorithm (AdamSAGA, constant lr) and a geometric lr
   decay of a VR-fed Adam (VRADAM grid) are published empirically; the lr^2 floor, the eps-free scale invariance, the
   linear rate of the geometric cooldown and the rescaled Markov chain are not. Consistency check for a demonstration:
   AdamSAGA's floor must lie below the accuracy Batardiere-Kwon reached (about -6.1 in `log(f/f* - 1)` at 20 passes on
   Covtype, base not stated) or their curves would already show it.
3. Every published linear rate of an adaptive VR method needs a metric bounded below (alpha, m, lambda, eps, bounded P)
   and none beats the unscaled method in its bound: a gain of a table-fed Adam over SAGA must come from conditioning, and
   the natural ablation is SAGA in a FIXED diagonal metric (Jacobi or empirical Fisher at the start).
4. The exact-gradient limit warns that the H7(i) "floor" need not be a stationary floor: the 2-cycle of amplitude
   proportional to lr exists but is reported unstable for typical (beta1, beta2) (Bock-Weiss), and Bai et al. see loss
   spikes on x^2/2 at constant lr. Measure the regime (cycle, spikes or slow convergence) before stating a law.

## Sources opened

| Authors | Short title | Id, version | Verified | How |
|---|---|---|---|---|
| Batardiere, Kwon | Finite-sum optimization: adaptivity to smoothness and loopless VR | 2307.12615 v2 | Alg. 1, Thm 1, Sec. IV, Fig. 3, setup, conclusion | rendered pp. 1-7 |
| Wang, Klabjan | Divergence results and convergence of a VR version of ADAM | 2210.05607 v2 | Alg. 2, Sec. 3, Thms 3.1-3.3, 5.3, Lemma B.7, Sec. 6 | rendered pp. 1, 4-8, 26, 30 |
| Dubois-Taine, Vaswani, Babanezhad, Schmidt, Lacoste-Julien | SVRG meets AdaGrad | 2102.09645 v2 | Alg. 1, Alg. 5, Thm 3, conclusion | rendered pp. 1, 3-5, 9, 15 |
| Sadiev, Beznosikov, Almansoori, Kamzolov, Tappenden, Takac | Stochastic gradient methods with preconditioned updates | 2206.00285 v2 (+v1) | eqs. (4)-(6), Alg. 1, Thm 2, Table 3, App. C, Lemma 2; v1 absence | rendered pp. 1, 4-8, 10-11, 29-30; v1 pp. 1, 8, 29 |
| Li, Wang, Zhang, Cheng | VR on general adaptive stochastic mirror descent (SVRAMD) | 2012.13760 v3 | Assumption 1, Alg. 2-3, Thm 4; Def. 2 and p. 13 in text | rendered pp. 5, 9, 11, 12 |
| Li, Rakhlin, Jadbabaie | Convergence of Adam under relaxed assumptions | 2304.13972 v3 | Alg. 2 (VRAdam) | rendered p. 11 |
| Kavis, Skoulakis, Antonakopoulos, Dadi, Cevher | AdaSpider | 2211.01851 v1 | Alg. 1, setup, experiments | rendered pp. 5, 6, 10 |
| Liu, Zhang, Orabona, Yang | Adam+: a stochastic method with adaptive variance reduction | 2011.11985 v1 | Alg. 1 | rendered pp. 3, 4 |
| Zhang, Gao, Ye, Udell | Stochastic gradient methods with online scaling | 2609.11751 v3 | Alg. 3, Thm 4.8, Remarks 4.5, 4.9 | rendered pp. 1, 2, 5, 8-11 |
| Yin, Xu, Li, Darrell, Liu | A coefficient makes SVRG effective | 2311.05589 v2 | Alg. 2 (App. G), eq. (13) | rendered pp. 1, 6, 22, 24 |
| Huang, Li, Huang | SUPER-ADAM | 2106.08208 v10 | Alg. 1, Assumption 3, Thms 1-2 | rendered pp. 1, 4-8 |
| Yuan, Liu, Wu, Zhou, Gu | MARS | 2411.10438 v4 | Alg. 2, Remarks 3.2-3.3 | rendered pp. 1, 6 |
| Yu, Chen, Feng | VR stochastic Hessian-driven Nesterov acceleration with Adam-style preconditioning | 2611.11277 v1 | algorithm, eq. (3), (43), Cor. 1 | rendered pp. 1, 4-6, 10-11, 14 |
| Chzhen, Schechtman | SignSVRG | 2305.13187 v1 | algorithm, Cor. 2, Sec. 4.2 | rendered pp. 1, 5, 6, 9 |
| Bock, Weiss | Non-convergence and limit cycles in the Adam optimizer | 2210.02070 v1 | eq. (4), Steps 1-3, Thm 2, abstract | rendered pp. 1, 3-7 |
| Bock, Weiss | Local convergence of adaptive gradient descent optimizers | 2102.09804 v1 | Alg. 1, Cor. III.4, Jacobian | rendered pp. 1, 2, 4 |
| Ma, Wu, E | Qualitative study of adaptive gradient algorithms | 2009.06125 v2 | eq. (1), p. 10 quotes, Fig. 6 | rendered pp. 1, 3, 10 |
| Bai, Zhao, Zhou, Xu, Zhang | Adam convergence on highly degenerate polynomials | 2603.09581 v2 | p. 3 quotes, Figs. 1-2 | rendered pp. 1, 3, 4 |
| Frangella, Rathore, Zhao, Udell | PROMISE | 2309.02014 v3 | Sec. 6.1 setup, Figs. 2-3 | rendered pp. 1, 33-35 |
| Shestakov, Parfenov, Beznosikov | Unified theory of adaptive variance reduction | 2511.04569 v1 | Thms 1-3, Lemma 1 | rendered pp. 5, 6 |
| Gower, Kunstner, Schmidt | Variance reduced model based methods (MSAG) | NeurIPS 2023 OPT workshop | abstract page | abstract |
| Liu, Feng, Yin | Acceleration of SVRG and Katyusha X by inexact preconditioning | 1905.09734 | method (predecessor) | text |
| Jiang, Yang, Yang, Zhang; Qin, Liu, Xu; Li, Lin, Li, Hong, Chen | SSVR; SignRR/SignRVR; scaled signGD | 2406.00489 v3; 2310.15976 v4; 2109.01806 | abstracts | abstract |
| Qian, Rammal, Kovalev, Richtarik; Kovalev, Borodich; Li, Tang, Zou | Muon with MVR; non-Euclidean SGD; implicit bias of steepest descent | 2512.16598; 2511.11466; 2602.11557 v2 | abstracts | abstract |
| Carlon et al.; Daheim et al.; Sun, Frangella, Udell; Howlader et al. | MICE; SVRG via posterior correction; SAPPHIRE; FedAdaVR | 2011.01718 v6; 2512.01930 v2; 2501.15941; 2601.22204 | abstracts | abstract |
| Davis, Drusvyatskiy, Charisopoulos; Kim | geometric step decay (sharp); geometrically decaying step size | 1907.09547; 2508.13569 | abstracts (predecessor) | abstract |

## Queries

arXiv API (https, this pass, 22 Dec; strings as sent): `abs:"variance reduced" AND abs:Adam` (11 hits);
`abs:SAGA AND (abs:Adam OR abs:RMSProp OR abs:AdaGrad)` (3); `abs:"variance reduction" AND abs:signSGD` (4);
`abs:"variance reduced" AND abs:sign AND abs:"strongly convex"` (2); `abs:"variance reduction" AND abs:"normalized gradient"`
(2); `abs:"variance reduction" AND abs:"linear minimization oracle"` (4); `ti:"adaptive stochastic variance reduction"`
(2); `abs:RMSProp AND abs:"variance reduction"` (4); `abs:SAGA AND abs:preconditioned` (3); `abs:Adam AND abs:"strongly
convex" AND abs:linear` (2); `abs:Adam AND abs:SVRG` (5); `abs:SAG AND (abs:diagonal OR abs:scaling) AND abs:"finite
sum"` (1); `abs:restart AND abs:"variance reduction" AND abs:adaptive` (2); `abs:"stochastic average gradient" AND
(abs:adaptive OR abs:Adam OR abs:preconditioner)` (4). Zero hits (possibly the API's handling of phrases; backed by
the queries above): `abs:"variance reduction" AND abs:Adam AND abs:"strongly convex"`; `... AND abs:normalized AND
abs:"linear convergence"`; `... AND abs:normalized AND abs:"strongly convex"`; `abs:"geometrically decaying" AND
abs:"variance reduction"`; `abs:"step decay" AND abs:"variance reduction"`; `abs:"empirical Fisher" AND (abs:SVRG OR
abs:SAGA OR abs:"variance reduction")`; `abs:Adam AND abs:"linear convergence" AND abs:"strongly convex"`; `abs:"adaptive SAGA" OR
ti:AdaSAGA OR abs:AdaSAGA`; `abs:SAGA AND abs:"step size" AND abs:adaptive AND abs:diagonal`; one irrelevant hit for
`abs:"incremental aggregated gradient" AND (abs:adaptive OR abs:Adam OR abs:RMSProp)`; to locate the citing paper:
`ti:"variance reduced model based methods"` (0), `abs:"model-based" AND abs:"stochastic average gradient"` (2,
unrelated), `au:Kunstner AND au:Gower` (0); `abs:"variance reduction" AND abs:diagonal AND abs:preconditioning` (1:
OSGM); `abs:"variance reduced" AND abs:"Jacobi"` (2, unrelated). Web search: "SAGA Adam variance reduction linear
convergence strongly convex epsilon second moment"; "normalized gradient variance reduction geometric step size linear
convergence SVRG sign"; "SAGA AdaGrad OR RMSProp diagonal preconditioner per-sample squared gradients table finite-sum
linear convergence" (nothing new); the exact title of the citing paper (found MSAG and arXiv:2511.04569). Previous
pass (21 Dec, recovered from its files): title queries for the named leads; `abs:SAGA AND abs:Adam`;
`abs:SAGA AND (abs:RMSProp OR abs:AdaGrad)`; `all:normalized AND all:variance AND all:reduction AND all:linear`; three
truncated `abs:normalized ...`/`abs:sign ...` strings; Semantic Scholar citations of 2210.05607 and 2307.12615.

## Not opened or unverified

- Abstract only: MSAG (no arXiv version found; the OpenReview PDF link returned an HTML page; its strongly convex rate
  is unverified), SSVR, SignRR/SignRVR, scaled
  signGD, Muon-MVR, Kovalev-Borodich, Li-Tang-Zou, MICE, posterior correction, SAPPHIRE, FedAdaVR,
  Davis-Drusvyatskiy-Charisopoulos, Kim. Text only: Liu-Feng-Yin.
- Cited from `paper/paper_saga_to_muon.tex`, not reopened: Goffin 1977, Davis et al. 2018, Ma-Huang-Chi-Chen
  (2601.13474), Dragomir-Even-Hendrikx 2021.
- Downloaded, not read for this note: Defazio-Bottou (1812.04529).
- Venues taken from arXiv metadata or page headers only (PROMISE's JMLR venue unverified).
