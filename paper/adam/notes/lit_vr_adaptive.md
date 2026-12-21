# Literature: variance reduction inside adaptive, sign-type and normalized steps (agent L2)

Status: SECOND VERSION (agent L2, resumed 16:28 CET, 21 Dec 2026, after the interruption of the first pass at 15:43;
the first pass wrote Q1, Q2 and the start of Q3 and Q5, all re-read and kept or corrected below). Scope: novelty of H7
of `paper/adam/process/BRIEF.md` and of a "SAGA table inside Adam" algorithm; baselines. "Rendered" = formula, box or
curve read on a page image (`pdftoppm -r 110`, crops at 250 dpi for figures); "text" = located with `pdftotext` only;
"abstract" = arXiv abstract page only. Nothing here is reviewed by a second agent yet.

## Q1. Per-sample table (SAGA/SAG) or snapshot (SVRG) inside Adam / RMSProp / AdaGrad / sign

**Verdict: published, as a heuristic without theory, for the variant "SAGA (or L-SVRG) estimator feeds both m and v"
(Batardiere-Kwon 2023, "AdamSAGA"); SVRG feeding both m and v with a theory (VRADAM 2022). Not found: v from raw
per-sample gradients with a SAGA table; any analysis of a table-fed Adam step.**

- Batardiere, Kwon, arXiv:2307.12615 v2 (8 Apr 2024; no journal reference on arXiv). Re-verified on rendered pp. 4, 6, 7
  (16:30). Algorithm 1 (AdaLVR, p. 5): SAGA estimator
  `g = grad f_i(x) - grad f_i(xtilde_i) + (1/n) sum_j grad f_j(xtilde_j)` (or L-SVRG), `G_t = G_{t-1} + ||g||^2`
  (AdaGrad-Norm) or `+ diag(g g^T)` (AdaGrad-Diagonal), `x <- Proj_{X,A_t}(x - eta G_t^{-1/2} g)`; theory (Theorem 1,
  p. 4, p = 1/n): convex smooth `f_i`, bounded domain, a bound in 1/T on `E f(xbar_T) - f(x*)` for the averaged
  iterate, "a gradient complexity of O(n + (L + sqrt(nL))/T)" (as printed), adaptive to L. Sublinear, convex only.
  Section IV ("RMSprop and Adam with variance-reduced gradient estimator", p. 7): "We suggest replacing g^(t) by SAGA or
  L-SVRG-type gradient estimator in (1) and (2)". As printed: RMSprop (1) `G_t = gamma diag(g g^T) + (1-gamma) G_{t-1}`
  with gamma = 0.9 (so weight 0.9 on the NEWEST square as printed; possibly a typo for the usual convention); Adam (2)
  `m = beta1 m + (1-beta1) g`, `G = beta2 G + (1-beta2) diag(g g^T)`, `x <- x - eta G^{-1/2} m`, beta1 = 0.9,
  beta2 = 0.999; no eps and no bias correction written. Named RMSpropSAGA, AdamSAGA, AdamL-SVRG (and RMSpropL-SVRG).
  **Experiments (p. 4, Fig. 3 p. 6):** "multivariate logistic regression with no regularization" (so convex, not
  strongly convex) on Covtype (n = 581012, d = 378, minibatch 10) and scMARK (n = 19998, 300 features kept,
  d = 8400, minibatch 1). Learning rate CONSTANT, one value per plot from the grid L~ in {0.001, 0.01, 0.1, 1, 10, 100}
  ("each value corresponding to a guess of the value of the smoothness parameter L"; adaptive methods' hyperparameter
  "chosen on the same grid ... for ease of comparison"; "the learning rate is high (i.e. L~ close to 0)", p. 7). No
  schedule, no restart. Horizon: 20 passes (x-axis "Number of gradients computed/n", 0 to 20). Metric
  `log(f_train/f*_train - 1)` (log base not stated). Read on a 250-dpi crop of Fig. 3: on Covtype the best curves
  (AdamSAGA, AdamL-SVRG at L~ = 1) reach about -6 at 20 passes and are still decreasing, at a slowing, sublinear-looking
  pace; at L~ = 0.001 every method blows up (about +3), at L~ = 0.01 all hover near 0. On scMARK all curves stay between
  about +2.6 and -0.2 after 20 passes (far from the optimum). So: no floor is visible (none could be at this accuracy),
  no linear phase, and the text says nothing about floors, eps, the size of v near the optimum or schedules. Conclusion
  (p. 7): "We empirically show that Adam and RMSprop benefit from variance reduction even more"; "the study of the
  nonconvex and strongly convex cases are of interest"; "convergence guarantees for Adam and RMSprop combined with
  variance reduction is an interesting line of research".
  **Later papers citing it** (Semantic Scholar citation API, queried 16:30): FedAdaVR (Howlader, Chen, Xie, Liu,
  arXiv:2601.22204, 2026; abstract only: a federated adaptive optimizer that reuses each client's most recent stored
  update, a SAG-type table over CLIENTS; nonconvex analysis with AdaGrad; no strongly convex rate), "Variance reduced
  model based methods: new rates and adaptive step sizes" (no arXiv id in the API, not opened), and one unrelated
  applied paper. None of them analyses AdamSAGA or RMSpropSAGA.
- Wang, Klabjan, arXiv:2210.05607 v2 (29 Jan 2026; the PDF read is v2). Re-verified on rendered pp. 4-8 (16:35).
  VRADAM (Algorithm 2, p. 5): minibatch SVRG estimator `g = grad F^B(w) - grad F^B(wtilde) + grad F(wtilde)` feeds
  both `m` and `v = beta2 v + (1-beta2) g ⊙ g`; `V = diag(vhat + eps)` (eps added to v BEFORE the square root),
  `w <- w - alpha_t V^{-1/2} mhat`; option (A) resets m, v to 0 at each snapshot, option (B) carries them over; the new
  snapshot is projected onto a ball of radius M' when its norm exceeds M. **What diverges (Section 3, p. 4):** plain
  Adam (Algorithm 1, eps > 0) on OP(delta), a one-dimensional strongly convex population problem with two-point noise:
  `xi in {1, 2}`, `P(xi = 1) = (1+delta)/(1+delta^4)`, `G(w;1) = w/delta + delta^4`, `G(w;2) = w/delta - 1`,
  minimizer `w* = -delta^2`. Theorem 3.1: there is `delta* > 2` such that for every `delta > delta*`, every initial
  point and every `alpha_t` with `sum alpha_t = inf`, `alpha_t <= alpha`, "Adam does not converge in expectation",
  `E F(w_t) -/-> F*`. Mechanism stated: "assuming the convergence ... implies that the expectation of the Adam update
  between two consequential iterates is always positive. As a consequence, the iterates keep drifting from the optimal
  solution"; "the decreasing learning rate of Adam also leads to non-convergence"; "strong convexity and the relaxation
  of constraints cannot help". Theorems 3.2-3.3: minibatch versions for any fixed b, and for b = N - 1. In our terms this
  is the skewed-noise bias of H1/H8 (a rare large gradient), not a blow-up. Fig. 1 (p. 7): delta = 10, Adam's error
  grows (to about 100 from w0 = -100) while VRADAM stays at or converges to w*. **v near the optimum:** not discussed in
  the main text (text search for "vanish", "near", "scale", "small", eps); the proofs only use `v <= 9G^2`
  (Lemma B.7, from bounded per-sample gradients on the projected iterates) and eps > 0, which bounds the step from
  above. **Experiments (p. 7):** logistic regression on CovType, MNIST, NSL-KDD, embedded CIFAR-10 (no
  regularization mentioned), FFN/CNN, Llama-7B fine-tuning; batch 64, beta1 = 0.9, beta2 = 0.999; learning-rate
  schedules tuned among `alpha_0`, `alpha_0/t` and the GEOMETRIC `alpha_0 gamma^t`, `gamma in {0.6, 0.8, 0.95}`
  (which schedule won is not reported, text search); training loss on a LINEAR scale over 15 epochs (Fig. 2, p. 8), so
  floors and linear phases cannot be read.
- Dubois-Taine et al., arXiv:2102.09645 (rendered p. 3). AdaSVRG: inside each SVRG inner loop, AdaGrad restarted
  (`G_0 = 0`, `G_t = G_{t-1} + ||g_t||^2`, `A_t = G_t^{1/2}`) on the SVRG estimator; diagonal and full-matrix variants
  in its Appendix C. v from the VR estimator.

- Yin, Xu, Li, Darrell, Liu, "A coefficient makes SVRG effective", ICLR 2025, arXiv:2311.05589 (rendered p. 24,
  Appendix G, Algorithm 2 "alpha-SVRG with AdamW"): `g = grad f_i(theta) - alpha_t (grad f_i(theta_past) -
  grad f(theta_past))`, `m = beta1 m + (1-beta1) g`, `v = beta2 v + (1-beta2) g^2`,
  `theta <- theta - eta m/(sqrt(v)+eps) - lambda theta`: SVRG estimator (damped by a coefficient decreasing linearly
  to 0) in both m and v; empirical, deep networks.
- Huang, Li, Huang, SUPER-ADAM, NeurIPS 2021, arXiv:2106.08208 (rendered p. 4, Algorithm 1): the OTHER variant.
  Case 1: `v_t = beta v_{t-1} + (1-beta) grad f(x_t; xi_t)^2` (RAW stochastic gradient), `H_t = diag(sqrt(v_t) + lambda)`,
  `xtilde = argmin <g_t, x> + (1/(2 gamma)) (x-x_t)^T H_t (x-x_t)`, `x_{t+1} = (1-mu_t) x_t + mu_t xtilde`, with
  `g_{t+1} = alpha grad f(x_{t+1}; xi_{t+1}) + (1-alpha)[g_t + tau(grad f(x_{t+1}; xi_{t+1}) - grad f(x_t; xi_{t+1}))]`
  (STORM, tau = 1). Assumption 3: `H_t >= rho I_d`, `rho >= lambda > 0` (text p. 5). Nonconvex, stationarity rate.
- So both placements of v are published: v from the VR estimator (VRADAM 2022, AdaSVRG 2021, AdaLVR/AdamSAGA 2023,
  alpha-SVRG-AdamW 2025, MARS 2024, VR-Adam-SHANG 2026) and v from raw stochastic gradients (SUPER-ADAM 2021, with a
  STORM estimator, lambda > 0). Not found: v from raw per-sample gradients combined with a SAGA table, and any analysis
  of either SAGA variant at eps = 0.

(more entries below as they are checked)

## Q2. Linear rate to the exact minimizer for Adam/sign-type steps with VR, strongly convex finite sums

**Verdict: partially published. A linear rate (under PL, constant step) is published for L-SVRG and SARAH in Adam's
diagonal metric built from RAW per-sample squared gradients, truncated below by alpha, without momentum (Sadiev et al.,
arXiv:2206.00285 v2, Appendix C and Table 3; see Q4), and for SVRG with an online-learned bounded diagonal step
(OSGM-SVRG, 2026). Not found: any linear rate, or any rate at all in the strongly convex case beyond Wang-Klabjan's
`T^{-C}` with eps > 0, for an Adam/RMSProp step whose v is built from the VR estimator (the scale-invariant variant
H7(i)), with a constant or a geometric learning rate; not found for SAGA tables in any adaptive diagonal step.**

- Wang-Klabjan Theorem 5.3 (rendered p. 6): c-strongly convex F, bounded per-sample gradients on the projected
  iterates, `alpha_t = alpha/t`, `C_2 = 2c(1-beta1)/sqrt(9G^2+eps) < 1/(alpha m)`: `F(wtilde_T) - F* <= O(T^{-C_2 m alpha})`
  a.s. Polynomial with exponent < 1, needs eps > 0 (C_2 depends on eps). Not linear.
- AdaSVRG Theorem 3 (text p. 5): with inner-loop length `m_k = 4 rho^2/(f(w_k) - f*)`, `E[f(w_K) - f*] <= (3/4)^K (...)`:
  linear in outer loops only; total O((n + 1/eps) log(1/eps)) gradients; convex, bounded domain; the paper (rendered
  p. 9) lists "extend our theory to the strongly-convex setting" as future work.
- Sadiev et al., arXiv:2206.00285 (rendered pp. 4, 5, 7): Scaled SARAH / Scaled L-SVRG, step `w <- w - eta Dhat^{-1} v`
  with `D_t = beta D_{t-1} + (1-beta) diag(z ⊙ Hess_J z)` (Hutchinson) and `Dhat = max(alpha, |D|)`; Theorem 2: under
  smoothness + PL, `eta <= alpha/(L(1+sqrt((1-p)/p)))`, `T = O(max{1/p, (L Gamma/(mu alpha))(1+sqrt((1-p)/p))} log(Delta_0/eps))`
  ("first preconditioned methods that achieve a linear rate of convergence under the PL assumption"). Power 1 of a
  Hessian-diagonal estimate, constant step, not built from squared gradients.
- SignSVRG (Chzhen-Schechtman, arXiv:2305.13187, rendered p. 9), Section 4.2 "On the absence of linear rates for
  strongly convex functions": Example 2, sign GD on x^2/2 "does not converge linearly for any fixed step-size", and
  "While this is not a proof of the absence of linear rates for SignSVRG, this argument is still plausible".

## Q3. Scale invariance when the VR estimator feeds m and v; floor at constant lr; geometric lr

**Verdict: partially published, for EXACT gradients only. The floor of a constant learning rate for Adam/RMSProp with
eps = 0 is published in the deterministic case (2-cycles of amplitude proportional to the learning rate on
quadratics; spikes; sign-GD stagnation), and so is the eps mechanism (eps > 0 turns Adam into momentum GD with step
lr/eps near a minimizer, locally linear under a condition on lr/eps). Not found: any statement for a VR estimator
(table or snapshot) feeding m and v, the lr^2 floor in that setting, a geometric learning rate for Adam-type steps
fed by a VR estimator, the rescaled Markov chain of H7(i). How published VR-Adam variants handle v near the optimum:
none discusses it; all keep eps > 0 or a floor lambda/alpha, or use 1/t or tuned schedules.**

Deterministic (full-batch) Adam, the limit of a perfect VR estimator:
- Bock, Weiss, "Non-convergence and limit cycles in the Adam optimizer", arXiv:2210.02070 (2022), rendered p. 5:
  for `f(w) = c w^2/2`, eps = 0, Adam without bias correction has the 2-cycle (eq. (4))
  `m~ = (1/2) c (beta1-1)^2 alpha/(beta1+1)^2`, `v~ = (1/4) alpha^2 (beta1^2 - 2 beta1 + 1) c^2/(beta1+1)^2`,
  `w~ = (1/2) alpha (beta1-1)/(beta1+1)`, and `(-m~, v~, -w~)`: amplitude `alpha (1-beta1)/(2(1+beta1))`,
  proportional to the learning rate and independent of `c` and `beta2` (objective floor `c w~^2/2`, of order
  `alpha^2`). The eigenvalues of the Jacobian of the squared map "do not depend on alpha or c ... So the stability of
  the limit cycle depends on beta1 and beta2 only"; "For typical beta1, beta2 the limit cycle will not turn up in
  numerical simulations as it is unstable"; it is often attractive for small beta1, beta2 (their Fig. 1); "If the limit
  cycle is unstable there are still chances that the Adam algorithm converges". Step 3: the cycle persists for small
  eps > 0 (implicit function theorem). Abstract: 2-limit-cycles exist "for all choices of the hyperparameters" with
  bias correction.
- Ma, Wu, E, "A qualitative study of the dynamic behavior for adaptive gradient algorithms", MSML 2021 (PMLR 145),
  arXiv:2009.06125, rendered p. 10: "For low dimensional strongly convex objective functions, RMSprop can converge to a
  2-periodic solution. For example, if the objective function is f(x) = x^2/2, then the 2-periodic solution is an
  oscillation between x = eta/2 and x = -eta/2" (Fig. 6, eta = 0.01); Adam: spike, oscillation and divergence regimes;
  "when a and b are sufficiently large compared to eta, Adam behaves like signGD" (Section 4, same page).
- Bai, Zhao, Zhou, Xu, Zhang, "Towards understanding Adam convergence on highly degenerate polynomials",
  arXiv:2603.09581 v2 (25 May 2026), rendered p. 3: "When beta1 = beta2 = 0 and eps -> 0, Adam reduces to SignGD ...
  which cannot converge with constant stepsize and stagnates at O(L(eta))"; "We take eps = 0 since non-zero eps
  eventually dominates sqrt(v_t) as gradients vanish, reducing Adam to momentum-GD"; "Fig. 2(a) shows that for k = 2
  [L = x^2/2], Adam fails with loss spikes ..., while for k > 2, it achieves stable exponential convergence" (constant
  step, eps = 0, beta1 = 0.9, beta2 = 0.99 in their Fig. 1).
- Bock, Weiss, "Local convergence of adaptive gradient descent optimizers", arXiv:2102.09804 (2021; IJCNN 2019 version
  "A proof of local convergence for the Adam optimizer"), Corollary III.4 (text p. 4; the Jacobian at `(0, 0, w*)` on
  the same page shows the step `alpha (1-beta1)/eps` times the Hessian): with denominator `sqrt(v + eps^2)`, if
  `(alpha/eps) max_i mu_i (1-beta1) < 2 beta1 + 2` (`mu_i` Hessian eigenvalues at a strict minimizer), "Algorithm 1
  converges locally with exponential rate of convergence". So with eps > 0 the floor disappears inside the
  eps-dominated region, at the price of a GD step `alpha/eps` (a VR-fed Adam with eps > 0 ends as SAGA/SVRG with heavy
  ball and step `alpha/eps`, if that step is stable; my reading, not stated with VR anywhere).
- Sign GD: Chzhen-Schechtman Example 2 (Q2); Li, Lin, Li, Hong, Chen, "On faster convergence of scaled sign gradient
  descent", arXiv:2109.01806 (2021; abstract only): scaled signGD (magnitude restored) converges linearly on strongly
  convex and PL objectives.

Geometric schedules for fixed-length steps (exact gradients, or stochastic on sharp functions): Goffin 1977, Davis et
al. 2018 (both cited and checked in `paper/paper_saga_to_muon.tex`); Davis, Drusvyatskiy, Charisopoulos,
arXiv:1907.09547 (stochastic subgradient, proximal point and prox-linear methods with geometric step decay converge
linearly on sharp problems; abstract only); Kim, "Revisiting the geometrically decaying step size: linear convergence
for smooth or non-smooth functions", arXiv:2508.13569 (NeurIPS 2025; abstract only: linear convergence of subgradient
descent with geometric steps under a positive inverse condition number); for Muon with exact gradients Ma, Huang, Chi,
Chen arXiv:2601.13474 (cited in the project paper). With variance reduction and a fixed-length step: the project's own
Proposition "fixed lengths fed by a table" (`paper/paper_saga_to_muon.tex`, Prop. schedule: SAGA table, polar step,
`eta_t = eta_0 rho^{t/2}`, linear rate for tables of bounded age; part (c): on least squares, for a scale-invariant
map `o(sM) = o(M)`, `u_t/eta_t` is a time-homogeneous Markov chain), whose Section 4.2 records as not found elsewhere.
SignSVRG uses `gamma = alpha/sqrt(dT)` (Corollary 2, rendered p. 9), no geometric schedule. Not found: step decay or
restarts combined with VR inside sign, normalized or Adam steps with a linear rate (queries below).

How the VR-Adam family treats v and eps near the optimum (all re-read on rendered pages unless stated):
- VRADAM (Wang-Klabjan): v from the SVRG estimator, `V = diag(vhat + eps)`, eps > 0 required, theory with
  `alpha_t = alpha/t`; proofs only use `v <= 9G^2`; experiments tune constant, `1/t` and geometric `gamma^t` schedules.
- AdamSAGA / RMSpropSAGA (Batardiere-Kwon): v from the SAGA estimator, no eps printed, constant lr, 20 passes,
  unregularized logistic regression: the regime where v vanishes is never reached.
- MARS (Yuan et al., arXiv:2411.10438, rendered p. 6), Algorithm 2 MARS-AdamW: `c_t = grad f(x_t, xi_t) +
  gamma_t beta1/(1-beta1) (grad f(x_t, xi_t) - grad f(x_{t-1}, xi_t))`, clipped to unit l2 norm if larger, `m` and
  `v = beta2 v + (1-beta2) ctilde^2` both from the corrected estimator, `x <- x - eta_t(mhat/(sqrt(vhat)+eps) + lambda x)`.
  Remark 3.2: "our algorithm defines the second-order momentum v_t as the exponential moving average of the square
  norm of c_t rather than the square norm of the stochastic gradient" (contrast with SUPER-ADAM). STORM-type
  (one-sample) correction, not a finite-sum table; eps > 0; LLM training, never near an optimum.
- alpha-SVRG with AdamW (Yin et al., ICLR 2025, rendered p. 24): v from the damped SVRG estimator, eps > 0, and the
  coefficient alpha_t decreases linearly to 0, so the method ends as AdamW.
- SUPER-ADAM: v from RAW stochastic gradients and `H_t = diag(sqrt(v_t) + lambda)`, `lambda > 0`, `H_t >= rho I`: the
  metric cannot vanish.
- Sadiev et al. "Adam preconditioning": v from RAW per-sample gradients, truncated at alpha.
- AdaSVRG (Dubois-Taine et al., rendered p. 3): AdaGrad-Norm restarted with `G_0 = 0` in every inner loop on the
  SVRG estimator, so the first inner step is the normalized step `eta g/||g||` (scale invariant) and the effective
  step then decreases; inner loops lengthen as `4 rho^2/(f(w_k) - f*)` in the theory (text p. 5).
- AdaLVR (Batardiere-Kwon): AdaGrad accumulation of VR estimates, so the effective step tends to a positive constant
  if the estimates are square summable (not scale invariant).

## Q4. SAGA/SVRG in a diagonal metric from per-sample second moments (empirical Fisher diagonal)

**Verdict: published for L-SVRG and SARAH (Sadiev et al., v2 of January 2024, "Adam preconditioning", power 1 of the
root of an EMA of minibatch-averaged squared RAW per-sample gradients, truncated below by alpha; linear rate under
PL). Not found: the same metric fed by a SAGA table, a metric computed from the table entries themselves, the version
with a first moment m, and any statement that this is the eps-free fixed point of H7(ii).**

- Sadiev, Beznosikov, Almansoori, Kamzolov, Tappenden, Takac, "Stochastic gradient methods with preconditioned
  updates", arXiv:2206.00285 **v2** (14 Jan 2024; v1 of 1 Jun 2022 only compares with Adam experimentally). Rendered
  p. 29, Appendix C "Lemma 1 for Adam": "The rules for calculating the D^-matrix for Adam method are as follows:
  `D_t^2 = beta_t D_{t-1}^2 + (1-beta_t) H_{J_t}^2`, `D_0^2 = (1/|J_0|) sum_{j in J_0} diag(grad f_j(w_0) ⊙ grad f_j(w_0))`,
  `beta_t = (beta - beta^{t+1})/(1 - beta^{t+1})`, `H_{J_t}^2 = (1/|J_t|) sum_{j in J_t} diag(grad f_j(w_t) ⊙ grad f_j(w_t))`,
  `(D^_t)_{ii} = max{alpha, |D_t|_{ii}}`"; Lemma 2: `alpha I <= D^_t <= Gamma I`, `Gamma = M` (bounded per-sample
  gradients `||grad f_j(w)|| <= M`). The step is `w <- w - eta D^_t^{-1} v_t` with `v_t` the L-SVRG or SARAH estimator
  (rendered p. 5; no first moment). So the metric is `max(alpha, sqrt(EMA of a minibatch estimate of the empirical
  Fisher diagonal))`, power 1 on the root = power 1/2 on the second moment, exactly Adam's power; built from RAW
  per-sample gradients at the current iterate, which do not vanish at the minimizer. Table 3 (rendered p. 11), finite
  sum, Polyak-Lojasiewicz column: "Scaled L-SVRG with Adam preconditioner (ours)" `O([n + (M/alpha) n^{2/3} L/mu] log(1/eps))`,
  "Scaled SARAH with Adam preconditioner (ours)" `O([n + (M/alpha) sqrt(n) L/mu] log(1/eps))` (Hutchinson versions:
  `sqrt(d) L/alpha` in place of `M/alpha`). The authors' own caveat (text, Section 5): "our estimates are inferior to the
  bounds of the unscaled methods". This is H7(ii) for L-SVRG/SARAH, without momentum and with the truncation alpha.
  The main text (Section 2, rendered pp. 4-5) uses the Hutchinson Hessian diagonal
  `D_t = beta D_{t-1} + (1-beta) diag(z_t ⊙ Hess P_{J_t}(w_t) z_t)` (power 1, curvature not gradients) and Theorem 2
  (rendered p. 7) gives the linear rate under PL with `eta <= alpha/(L(1+sqrt((1-p)/p)))`.
- Huang, Li, Huang, SUPER-ADAM (arXiv:2106.08208, rendered p. 4): `H_t = diag(sqrt(v_t) + lambda)`,
  `v_t = beta v_{t-1} + (1-beta) grad f(x_t; xi_t)^2` from the RAW stochastic gradient, STORM estimator, `lambda > 0`;
  nonconvex stationarity only. Same power 1/2, a STORM estimator instead of a table.
- Batardiere-Kwon AdaLVR-Diagonal (rendered p. 5): `G_t = G_{t-1} + diag(g g^T)` accumulates the squares of the VR
  ESTIMATOR, power 1/2. If the estimator is square summable, `G_t` converges to a finite positive diagonal, so the
  method ends as SAGA in a fixed data-dependent metric (my remark, not in the paper; the strongly convex case is
  listed as open by the authors).
- Zhang, Gao, Ye, Udell, "Stochastic gradient methods with online scaling" (SOSGM), arXiv:2609.11751 v3 (8 Dec 2026),
  rendered pp. 8-9: OSGM-SVRG (Algorithm 3) learns a scalar, diagonal or matrix step `P_k` by online gradient descent
  on a hypergradient or ratio feedback evaluated at the snapshot, `x <- x - c P_k g_t + beta_k (x - x_prev)` with the
  SVRG estimator `g_t`; text p. 9: "OSGM-SVRG converges linearly as long as the stepsize P is bounded" (decay factor
  `c < 1` or projection), epoch length `m = O(kappa^2)` (Remark 4.5, text). Diagonal metric of power 1, learned, not
  from second moments; "memory and per-iteration cost comparable to Adam" (abstract, text).
- Fixed metrics, power 1: Liu, Feng, Yin, arXiv:1905.09734 (iPreSVRG / iPreKatX, a fixed preconditioner `M`, e.g. a
  Hessian approximation, applied inexactly; text); PROMISE (Q5; subsampled-Hessian or Nystrom preconditioner updated
  lazily); Dragomir, Even, Hendrikx 2021 (Bregman SAGA in a fixed metric; cited in `paper/paper_saga_to_muon.tex`, not
  reopened here).
- The table-based empirical Fisher: for a GLM, `f_i(w) = l_i(<x_i, w>)`, a SAGA table stores the scalars
  `s_i = l_i'(<x_i, phi_i>)`, so `(1/n) sum_i s_i^2 x_i ⊙ x_i` (a stale empirical Fisher diagonal at the table points)
  can be maintained at O(d) per replaced entry. Not found in any source above (queries in the list at the end).

## Q5. Strongest baselines on strongly convex finite sums

- PROMISE (Frangella, Rathore, Zhao, Udell, arXiv:2309.02014 v3, JMLR 25 (2024); rendered pp. 1 and 35, Section 6.1
  read in text): SketchySVRG, SketchySAGA, SketchyKatyusha with SSN / NySSN / SASSN preconditioners (subsampled
  Hessian, Nystrom low rank, sketch-and-solve), updated lazily (about once per epoch). Benchmark: 17 ridge (OpenML,
  LIBSVM, random features) + 34 l2-logistic (LIBSVM) problems, nu = 1e-2/n_tr ("typically results in an
  ill-conditioned problem"); metric = wall-clock time and full data passes to reach F - F* <= 1e-4 (F* from
  scikit-learn), budget 200 passes; PROMISE with default hyperparameters vs SVRG, SAGA, L-Katyusha, SLBFGS with tuned
  learning rates. Read on Figures 2-3 (p. 35), proportion solved at 200 passes: ridge, PROMISE 0.65-0.88 vs SAGA
  about 0.24, SVRG about 0.18, L-Katyusha about 0.35, SLBFGS about 0.47; logistic, PROMISE about 0.9-1.0 vs SAGA about
  0.53, SVRG about 0.47, L-Katyusha about 0.5, SLBFGS about 0.88 (my reading of step curves, +-0.03). Code:
  github.com/udellgroup/PROMISE. numpy on a GLM: yes (SSN preconditioner = subsampled Hessian A_B^T D A_B / b + rho I,
  Cholesky or Woodbury; one day).

## Sources opened

| Authors | Title | Year | Id | Verified | Rendered |
|---|---|---|---|---|---|
| Batardiere, Kwon | Finite-sum optimization: adaptivity to smoothness and loopless variance reduction | 2023 | arXiv:2307.12615 | Alg. 1, Sec. IV eqs. (1)-(2), conclusion, refs | pp. 5, 7 |
| Wang, Klabjan | Divergence results and convergence of a variance reduced version of ADAM | 2022 | arXiv:2210.05607 | Alg. 2, Thm 5.3-5.6 | pp. 5, 6 |
| Dubois-Taine, Vaswani, Babanezhad, Schmidt, Lacoste-Julien | SVRG meets AdaGrad: painless variance reduction | 2021 | arXiv:2102.09645 | Alg. 1, Thm 3, conclusion | pp. 3, 9 |
| Sadiev, Beznosikov, Almansoori, Kamzolov, Tappenden, Takac | Stochastic gradient methods with preconditioned updates | 2022 | arXiv:2206.00285 | eqs. (4)-(6), Tables 1-2, (8), Thms 1-2 | pp. 4, 5, 7 |
| Chzhen, Schechtman | SignSVRG: fixing SignSGD via variance reduction | 2023 | arXiv:2305.13187 | Sec. 4.2, Example 2 | p. 9 |
| Yuan, Liu, Wu, Zhou, Gu | MARS: unleashing the power of variance reduction for training large models | 2024 | arXiv:2411.10438 | Alg. 2, Remark 3.2 | p. 6 |
| Frangella, Rathore, Zhao, Udell | PROMISE | 2023-24 | arXiv:2309.02014 | abstract | p. 1 |
| Yu, Chen, Feng | Variance-reduced stochastic Hessian-driven Nesterov acceleration with Adam-style preconditioning | 2026 | arXiv:2611.11277 | abstract (STORM-type, convex, O(1/K^2)+O(1/sqrt K)) | text |
