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

- Batardiere, Kwon, arXiv:2307.12615 v2 (8 Apr 2024; no journal reference on arXiv). Re-verified on rendered pp. 3-7
  (verifier pass of 22 Dec, crops up to 600 dpi). Algorithm 1 (AdaLVR, p. 5): SAGA estimator
  `g = grad f_i(x) - grad f_i(xtilde_i) + (1/n) sum_j grad f_j(xtilde_j)` (or L-SVRG), `G_0 = 0`, `G_t = G_{t-1} + ||g||^2`
  (AdaGrad-Norm) or `+ diag(g g^T)` (AdaGrad-Diagonal), `x <- Proj_{X,A_t}(x - eta G_t^{-1/2} g)`, output the average
  `xbar_T`; no eps ("Our definition does not include a positive initial term eps in the definition of A_t", p. 3; A_t^{-1}
  is a pseudo-inverse). Theorem 1 (p. 4, p = 1/n): X compact convex of diameter D, each `f_i` convex L-smooth, `x*` in X
  minimizes over R^d; `E f(xbar_T) - f(x*) <= [a(eta + D^2/(2 eta)) sqrt(4 L n Delta_1) + 8 L a^2 (eta + D^2/(2 eta))^2]/T`
  with a = 1 (Norm) or sqrt(d) (Diagonal). p. 4 prints "O(n + (L + sqrt(nL))/T)", the abstract and p. 3 "/eps"
  (a typo on p. 4). Sublinear, convex only. The experiments "skip the projection step" ("following customary
  practice", text, p. 4).
  Section IV ("RMSprop and Adam with variance-reduced gradient estimator", p. 7): "We suggest replacing g^(t) by SAGA or
  L-SVRG-type gradient estimator in (1) and (2)". As printed: RMSprop (1) `G_t = gamma diag(g g^T) + (1-gamma) G_{t-1}`
  with "gamma = 0.9 for RMSprop" (weight 0.9 on the NEWEST square as printed, the reverse of the usual convention; the
  code is not described); Adam (2) `m = beta1 m + (1-beta1) g`, `G = beta2 G + (1-beta2) diag(g g^T)`,
  `x <- x - eta G^{-1/2} m`, beta1 = 0.9, beta2 = 0.999; no eps and no bias correction anywhere for these methods.
  Fig. 3 legend: RMSpropSAGA, AdamSAGA, AdamL-SVRG, RMSpropL-SVRG, RMSprop, Adam.
  **Experiments (p. 4, Fig. 3 p. 6):** "multivariate logistic regression with no regularization" (so convex, not
  strongly convex) on Covtype (n = 581012, d = 378 = 54 x 7, minibatch 10) and scMARK (n = 19998, 300 features kept,
  d = 8400, minibatch 1). Learning rate CONSTANT: one panel per value of L~ in {0.001, 0.01, 0.1, 1, 10, 100} ("each
  value corresponding to a guess of the value of the smoothness parameter L"; the map from L~ to eta is not printed).
  No schedule, no restart. Horizon 20 passes (x-axis "Number of gradients computed/n"); metric
  `log(f_train/f*_train - 1)` (base not stated). Fig. 3 read at 600 dpi: on Covtype the best value, about -6.1 at 20
  passes, is reached at L~ = 1 by AdamSAGA and RMSpropSAGA (overlapping), after about -3.3, -4.8, -5.6 at 5, 10, 15
  passes (decreasing but slowing: no floor, no straight segment); at the same L~ plain Adam ends near -5.3 and
  AdamL-SVRG near -4.4; best -5.2 at L~ = 0.1, -5.1 at L~ = 10; at L~ = 0.001 all curves sit near +3. On scMARK the
  curves start near +2.6 and the lowest ends near -0.15 (AdamSAGA, L~ = 0.1); some leave the top of the axis (3.0).
  So: far from the optimum, no floor visible (none could be at this accuracy), no linear phase, and the text says
  nothing about floors, eps, the size of v near the optimum or schedules. Conclusion (p. 7): "We empirically show that
  Adam and RMSprop benefit from variance reduction even more"; "the study of the nonconvex and strongly convex cases
  are of interest"; "convergence guarantees for Adam and RMSprop combined with variance reduction is an interesting
  line of research".
  **Later papers citing it** (Semantic Scholar citation API, queried 16:30): FedAdaVR (Howlader, Chen, Xie, Liu,
  arXiv:2601.22204, 2026; abstract only: a federated adaptive optimizer that reuses each client's most recent stored
  update, a SAG-type table over CLIENTS; nonconvex analysis with AdaGrad; no strongly convex rate), "Variance reduced
  model based methods: new rates and adaptive step sizes" (no arXiv id in the API, not opened), and one unrelated
  applied paper. None of them analyses AdamSAGA or RMSpropSAGA.
- Wang, Klabjan, arXiv:2210.05607 v2 (29 Jan 2026, "Preprint. January 30, 2026"). Re-verified on rendered pp. 4-8,
  26, 30 (22 Dec). VRADAM (Algorithm 2, p. 5): minibatch SVRG estimator `g = grad F^B(w) - grad F^B(wtilde) + grad F(wtilde)`
  feeds both `m` and `v = beta2 v + (1-beta2) g ⊙ g`; bias-corrected `mhat`, `vtilde`; `V = diag(vtilde + eps)` (eps
  added BEFORE the square root), `w <- w - alpha_t V^{-1/2} mhat`; option (A) resets m, v to 0 at each snapshot,
  option (B) carries them over; the snapshot is projected onto a ball of radius `M' = min{M, U ||w_{m+1}||}`, U < 1
  (and initially onto B_M); the experiments "do not apply projections" (p. 7). **What diverges (Section 3, p. 4):**
  plain Adam (Algorithm 1, eps > 0) on OP(delta), a one-dimensional strongly convex population problem with two-point
  noise: `xi in {1, 2}`, `P(xi = 1) = (1+delta)/(1+delta^4)` (delta > 1), `G(w;1) = w/delta + delta^4`,
  `G(w;2) = w/delta - 1`, minimizer `w* = -delta^2`. Theorem 3.1: there is `delta* > 2` such that for every
  `delta > delta*`, every initial point and every `alpha_t` with `sum alpha_t = inf`, `alpha_t <= alpha`, "Adam does not
  converge in expectation" (no condition on beta1, beta2, eps). Mechanism stated: "assuming the convergence ... implies
  that the expectation of the Adam update between two consequential iterates is always positive. As a consequence, the
  iterates keep drifting from the optimal solution"; "the decreasing learning rate of Adam also leads to
  non-convergence"; "strong convexity and the relaxation of constraints cannot help". Theorem 3.2: any fixed minibatch
  size b, for N > N_b*; Theorem 3.3: b = N - 1, N > N*. In our terms this is the skewed-noise bias of H1/H8 (a rare
  large gradient), not a blow-up. Fig. 1 (p. 7, delta = 10): started at w* (w0 = -100), Adam's plotted error rises to
  about 100 while VRADAM's stays at 0; from w0 = -80, Adam's grows (about 440 to 905) while VRADAM's decreases (about
  360 to 40-80, not yet 0). **v near the optimum:** not discussed anywhere (text search for vanish, near, "-> 0",
  small, scale, eps, denominator, then rendered hits); Lemma B.7 (p. 26, option A, per-sample gradients bounded by G):
  `||m|| <= 3G`, `||v|| <= 9G^2`; the proofs use eps as the floor of the denominator (factors `1/sqrt(eps)`, `1/eps`
  in eqs. 16, 17, 19, p. 30). **Experiments (pp. 7-8):** logistic regression on CovType, MNIST, NSL-KDD, embedded
  CIFAR-10 (no regularization mentioned), FFN/CNN, Llama-7B fine-tuning; batch 64, beta1 = 0.9, beta2 = 0.999, 3 seeds;
  learning-rate schedules tuned among `alpha_0`, `alpha_0/t` and the GEOMETRIC `alpha_0 gamma^t`,
  `alpha_0 in {5e-4, 1e-3, 5e-3, 1e-2, 5e-2}`, `gamma in {0.6, 0.8, 0.95}`; the winning schedule is not reported;
  15 epochs for VRADAM, 50 for the others; Fig. 2 plots "Training Loss" on a LINEAR scale against "Number of Gradient"
  (caption: "Test losses"), so floors and linear phases cannot be read.
- Dubois-Taine et al., arXiv:2102.09645 v2 (3 Nov 2021; rendered pp. 3, 15). AdaSVRG: inside each SVRG inner loop,
  AdaGrad restarted (`G_0 = 0`, `G_t = G_{t-1} + ||g_t||^2`, `A_t = G_t^{1/2}`, projection `Proj_{X,A_t}`) on the SVRG
  estimator, snapshot = inner-loop average; diagonal and full-matrix variants in Appendix C (Algorithm 5, p. 15, with
  `G_0 = delta I`). v from the VR estimator.

- Yin, Xu, Li, Darrell, Liu, "A coefficient makes SVRG effective", arXiv:2311.05589 v2 ("Published as a conference
  paper at ICLR 2025", p. 1; rendered pp. 6, 22, 24). Appendix G, Algorithm 2 "alpha-SVRG with AdamW":
  `g = grad f_i(theta) - alpha_t (grad f_i(theta_past) - grad f(theta_past))`, `m = beta1 m + (1-beta1) g`,
  `v = beta2 v + (1-beta2) g^2`, `theta <- theta - eta m/(sqrt(v)+eps) - lambda theta` (no bias correction; m, v set to
  0 once): SVRG estimator in both m and v, damped by `alpha_t = alpha_0 (1 - s(t)/T)`, constant within an epoch (eq. (13),
  p. 22; `alpha_0 = 0.5` in Sec. 4), so the method ends near AdamW; empirical, deep networks.
- Huang, Li, Huang, SUPER-ADAM, arXiv:2106.08208 v10 (NeurIPS 2021 printed; rendered pp. 4-8, Algorithm 1): the OTHER
  variant. Case 1: `v_t = beta v_{t-1} + (1-beta) grad f(x_t; xi_t)^2` (RAW stochastic gradient),
  `H_t = diag(sqrt(v_t) + lambda)`, `xtilde_{t+1} = argmin_{x in X} <g_t, x> + (1/(2 gamma)) (x-x_t)^T H_t (x-x_t)`,
  `x_{t+1} = (1-mu_t) x_t + mu_t xtilde_{t+1}`, with `g_{t+1} = alpha_{t+1} grad f(x_{t+1}; xi_{t+1}) + (1-alpha_{t+1})
  [g_t + tau(grad f(x_{t+1}; xi_{t+1}) - grad f(x_t; xi_{t+1}))]`, tau in {0, 1} (tau = 1: "a momentum-based variance
  reduced gradient estimator used in STORM", p. 5). Assumption 3 (p. 5): `H_t >= rho I_d > 0`; `rho >= lambda` is a
  remark (p. 6). Nonconvex stationarity only: `O~(T^{-1/3})` (Theorem 1, tau = 1, p. 7), `O~(T^{-1/4})` (Theorem 2, p. 8).
- Yu, Chen, Feng, "Variance-reduced stochastic Hessian-driven Nesterov acceleration with Adam-style preconditioning",
  arXiv:2611.11277 v1 (8 Nov 2026; rendered pp. 4-14): "VR-Adam-SHANG" (scalar and diagonal versions; "SHANG" alone is a
  baseline). STORM-type estimator `g_{k+1} = grad f(x_{k+1}, xi) + rho_k (g_k - grad f(x_k, xi))`, `rho_k = 1 - a_k`,
  `a_k = 2/(k+4)`, no full-gradient refresh; preconditioner from the VR estimate,
  `p_{k+1} = (1/2)[(1-a_k) p_k + sqrt((1-a_k)^2 p_k^2 + 4 a_k gamma ||g_{k+1}||^2)]` (diagonal: `diag(g_{k+1}^2)`, eq. (43)),
  applied as `P^{-1} g`, no eps, `p_0 = 2L`. Convex, L-smooth, projection on a ball or box; `E[f(x_K^+) - f*] =
  O(E_0/K^2 + (R sigma + L_delta R^2)/sqrt K)` (eq. (3), p. 4). Not a finite-sum table, no linear rate.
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

- Wang-Klabjan Theorem 5.3 (rendered p. 6), as printed: "Let (1) and (3) in Assumption 5.1 be satisfied. Let
  alpha_t = alpha/t and we require C_2 = 2c(1-beta1)/sqrt(9G^2+eps) < 1/alpha m, where G is given in Lemma 5.2. Then
  ... VRADAM with Option (A) satisfies F(wtilde_T) - F* <= O(T^{-C_2 m alpha}) almost surely" (c-strong convexity; G
  comes from the projection, Lemma 5.2; item (3) asks `M > (sqrt(L^2+c^2)/c)||w*||`, `U = c^2/(L^2+c^2)`). Exponent
  `C_2 m alpha < 1`: slower than 1/T; needs eps > 0; option (A) only. Not linear.
- AdaSVRG Theorem 3 (rendered p. 5): inner-loop length `m_k = 4 rho^2/eps` (b1) or `4 rho^2/(f(w_k) - f*)` (b2),
  `E[f(w_K) - f*] <= (3/4)^K [f(w_0) - f*]`; total `O((n + 1/eps) log(1/eps))` gradients; f convex, each f_i
  L_max-smooth (not necessarily convex), domain of diameter D, rho known: linear in outer loops only, overall
  sublinear; p. 9 lists "extend our theory to the strongly-convex setting" as future work.
- Sadiev et al., arXiv:2206.00285 v2 (rendered pp. 4-8, 10-11): Scaled SARAH (Algorithm 1, p. 6) / Scaled L-SVRG
  (p. 8), step `w <- w - eta Dhat^{-1} v` with `D_t = beta D_{t-1} + (1-beta) diag(z ⊙ Hess_J z)` (Hutchinson, eq. (4),
  p. 5) and `Dhat = max(alpha, |D|)`; Theorem 2 (pp. 7-8, Scaled SARAH): under smoothness + PL,
  `eta <= alpha/(L(1+sqrt((1-p)/p)))`, `T = O(max{1/p, (L Gamma/(mu alpha))(1+sqrt((1-p)/p))} log(Delta_0/eps))`;
  p. 4: "first preconditioned methods that achieve a linear rate of convergence under the PL assumption". Power 1 of a
  Hessian-diagonal estimate, constant step. The Adam-type (squared-gradient) metric is in Q4.
- OSGM-SVRG (Zhang, Gao, Ye, Udell, arXiv:2609.11751 v3, rendered pp. 5, 9-11): Theorem 4.8 (p. 11), each f_i convex,
  L-smooth and mu-strongly convex, `diam(P) = O(1/L)`: linear convergence with a learned bounded scalar/diagonal/matrix
  step, decay factor `c <= 1/(kappa(kappa+1))` (scalar), `c <= alpha_low mu` (matrix), `c <= 1/(4 kappa(kappa+1))`
  (momentum), epoch length `m = 9 kappa^3`, `9/(alpha_low^2 mu^2)`, `72 kappa^3` (Remark 4.9). Not a second-moment metric.
- SignSVRG (Chzhen-Schechtman, arXiv:2305.13187 v1, rendered pp. 5, 6, 9). Update (p. 5):
  `x+ = x_t - gamma sign(grad f_i(x_t) - grad f_i(xtilde) + g + G_t ⊗ U_t)`, `U_t ~ Unif([-1,1]^d)`, dither scale
  `G_t = L_q ||x_t - xtilde||_q + ||g||_p` (V1; V2 coordinatewise), full-gradient refresh when `||x+ - xtilde||_q > D`;
  Corollary 2 (p. 9): `gamma = alpha/sqrt(dT)`, bound on `E sqrt(f(xbar_T) - f*)` for a random iterate. Section 4.2
  "On the absence of linear rates for strongly convex functions": sign GD on x^2/2 "does not converge linearly for any
  fixed step-size"; "While this is not a proof of the absence of linear rates for SignSVRG, this argument is still
  plausible"; p. 6: "Var(sign(...)) ≈ d is not expected to go to zero ... not expecting ... a linear convergence for
  strongly convex functions".

## Q3. Scale invariance when the VR estimator feeds m and v; floor at constant lr; geometric lr

**Verdict: partially published, for EXACT gradients only. The floor of a constant learning rate for Adam/RMSProp with
eps = 0 is published in the deterministic case (2-cycles of amplitude proportional to the learning rate on
quadratics; spikes; sign-GD stagnation), and so is the eps mechanism (eps > 0 turns Adam into momentum GD with step
lr/eps near a minimizer, locally linear under a condition on lr/eps). Not found: any statement for a VR estimator
(table or snapshot) feeding m and v, the lr^2 floor in that setting, a geometric learning rate for Adam-type steps
fed by a VR estimator, the rescaled Markov chain of H7(i). How published VR-Adam variants handle v near the optimum:
none discusses it; all keep eps > 0 or a floor lambda/alpha, or use 1/t or tuned schedules.**

Deterministic (full-batch) Adam, the limit of a perfect VR estimator:
- Bock, Weiss, "Non-convergence and limit cycles in the Adam optimizer", arXiv:2210.02070 v1 (Oct 2022), rendered
  pp. 3-7: for `f(w) = c w^2/2` and the map without bias correction with eps fixed to 0 (their eps enters as
  `sqrt(v + eps)`, p. 3), the 2-cycle (eq. (4), p. 5) `m~ = (1/2) c (beta1-1)^2 alpha/(beta1+1)^2`,
  `v~ = (1/4) alpha^2 (beta1^2 - 2 beta1 + 1) c^2/(beta1+1)^2`, `w~ = (1/2) alpha (beta1-1)/(beta1+1)`, "with
  (-m~, v~, -w~) the other point", for all beta1 != ±1 (the verifier also checked by hand that it is a 2-cycle):
  amplitude `alpha (1-beta1)/(2(1+beta1))`, proportional to the learning rate and independent of `c` and `beta2`
  (objective floor `c w~^2/2`, of order `alpha^2`). Eigenvalues: "a very lengthy expression for the eigenvalues which
  does not depend on alpha or c" (p. 5; p. 4: "these do not depend on the learning rate alpha and the factor c"); "So the
  stability of the limit cycle depends on beta1 and beta2 only"; "This is good news: For typical beta1, beta2 the limit
  cycle will not turn up in numerical simulations as it is unstable"; "If the limit cycle is unstable there are still
  chances that the Adam algorithm converges" (all p. 5); but also "often attractive, see Figure 1" (p. 5) and "we cannot
  show exponential stability of the 2-limit-cycle" (p. 6). Step 3 (pp. 5-6): the cycle persists for small eps > 0
  "with the exception of c^(alpha, beta1, beta2)" (eq. (5)). Abstract: with bias correction, 2-limit-cycles exist "for
  all choices of the hyperparameters"; Theorem 2 (p. 7): if `c != c^`, some solutions converge to the 2-limit-cycles of
  the algorithm without bias correction, "so the algorithm does not converge globally".
- Ma, Wu, E, "A qualitative study of the dynamic behavior for adaptive gradient algorithms", arXiv:2009.06125 v2
  (PMLR vol. 145, 2021, printed), rendered pp. 3, 10: "For low dimensional strongly convex objective functions, RMSprop
  can converge to a 2-periodic solution. For example, if the objective function is f(x) = x^2/2, then the 2-periodic
  solution is an oscillation between x = eta/2 and x = -eta/2, where eta is the learning rate" (Fig. 6: eta = 0.01,
  second-moment factor 0.5, 0.7, 0.9; update with eps outside the root, no bias correction, p. 3); Adam: spike,
  oscillation and divergence regimes; "when a and b are sufficiently large compared to eta, Adam behaves like signGD",
  with `beta2 = 1 - a eta`, `beta1 = 1 - b eta` (p. 10).
- Bai, Zhao, Zhou, Xu, Zhang, "Towards understanding Adam convergence on highly degenerate polynomials",
  arXiv:2603.09581 v2 (25 May 2026; ICML 2026, PMLR 306 printed), rendered pp. 1, 3, 4: "When beta1 = beta2 = 0 and
  eps -> 0, Adam reduces to SignGD: x_{t+1} = x_t - eta sgn(g_t), which cannot converge with constant stepsize and
  stagnates at O(L(eta))"; "We take eps = 0 since non-zero eps eventually dominates sqrt(v_t) as gradients vanish,
  reducing Adam to momentum-GD"; "Fig. 2(a) shows that for k = 2 (red shaded region), Adam fails with loss spikes ...,
  while for k > 2, it achieves stable exponential convergence" (loss `x^k/k`, constant step; Fig. 1 beta1 = 0.9,
  beta2 = 0.99; Fig. 2 beta1 = 0.9, beta2 = 0.93; eta and eps not printed in the captions).
- Bock, Weiss, "Local convergence of adaptive gradient descent optimizers", arXiv:2102.09804 v1 (Feb 2021), rendered
  pp. 1, 2, 4. Algorithm 1 (p. 2): `w_{t+1} = w_t - alpha [sqrt(1-beta2^{t+1})/(1-beta1^{t+1})] m_{t+1}/sqrt(v_{t+1} + eps^2)`.
  Corollary III.4 (p. 4), at a minimum with positive definite Hessian, f in C^2, batch mode: if
  "(alpha/eps) max_i (mu_i)(1-beta1) < 2 beta1 + 2 ... then Algorithm 1 converges locally with exponential rate of
  convergence"; the Jacobian at `(0, 0, w*)` (map without bias correction) has the block `I - (alpha(1-beta1)/eps) Hess`;
  "purely qualitative because they hold for learning rates sufficiently small" (p. 1). So with eps > 0 the floor
  disappears inside the eps-dominated region, at the price of a GD step `alpha/eps` (a VR-fed Adam with eps > 0 ends as
  SAGA/SVRG with heavy ball and step `alpha/eps`, if that step is stable; my reading, not stated with VR anywhere).
- Sign GD: Chzhen-Schechtman (Q2); Li, Lin, Li, Hong, Chen, "On faster convergence of scaled sign gradient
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
- VRADAM (Wang-Klabjan): v from the SVRG estimator, `V = diag(vtilde + eps)`, eps > 0 required (the proofs floor the
  denominator by eps), theory with `alpha_t = alpha/t`; experiments tune constant, `1/t` and geometric `gamma^t`
  schedules without reporting the winner.
- AdamSAGA / RMSpropSAGA (Batardiere-Kwon): v from the SAGA estimator, no eps printed, constant lr, 20 passes,
  unregularized logistic regression: the regime where v vanishes is never reached.
- MARS (Yuan, Liu, Wu, Zhou, Gu, arXiv:2411.10438 v4, ICML 2025 / PMLR 267 printed; rendered p. 6), Algorithm 2
  MARS-AdamW: `c_t = grad f(x_t, xi_t) + gamma_t beta1/(1-beta1) (grad f(x_t, xi_t) - grad f(x_{t-1}, xi_t))`, clipped
  to unit l2 norm if larger, `m` and `v = beta2 v + (1-beta2) ctilde^2` both from the corrected estimator, bias
  corrected, `x <- x - eta_t(mhat/(sqrt(vhat)+eps) + lambda x)`. Remark 3.2: "our algorithm defines the second-order
  momentum v_t as the exponential moving average of the square norm of c_t rather than the square norm of the
  stochastic gradient" (contrast with SUPER-ADAM); Remark 3.3 recommends MARS-approx (`grad f(x_{t-1}, xi_{t-1})` in
  place of `grad f(x_{t-1}, xi_t)`). STORM-type (one-sample) correction, not a finite-sum table; eps > 0; LLM training,
  never near an optimum.
- alpha-SVRG with AdamW (Yin et al., rendered pp. 22, 24): v from the damped SVRG estimator, eps outside the root, and
  the coefficient alpha_t decreases linearly (to alpha_0/T in the last epoch), so the method ends near AdamW.
- SUPER-ADAM: v from RAW stochastic gradients and `H_t = diag(sqrt(v_t) + lambda)`, `lambda > 0`, `H_t >= rho I`: the
  metric cannot vanish.
- VR-Adam-SHANG: preconditioner from the STORM estimate without eps but started at `p_0 = 2L` and averaged with weight
  `1 - a_k -> 1`; convex analysis only.
- Sadiev et al. "Adam preconditioning": v from RAW per-sample gradients, truncated at alpha.
- AdaSVRG (Dubois-Taine et al., rendered pp. 3, 5): AdaGrad-Norm restarted with `G_0 = 0` in every inner loop on the
  SVRG estimator, so the first inner step is the normalized step `eta g/||g||` (scale invariant) and the effective
  step then decreases; inner loops lengthen as `4 rho^2/(f(w_k) - f*)` in the theory (Theorem 3, option (b2)).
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
  `(D^_t)_{ii} = max{alpha, |D_t|_{ii}}`" (beta in (0;1)); Lemma 2: "0 < alpha <= Gamma = M", from bounded per-sample
  gradients `||grad f_j(w_t)||_2 <= M` (assumption p. 10, used p. 30). The step is `w <- w - eta D^_t^{-1} v_t` with
  `v_t` the SARAH/PAGE-type (Algorithm 1, p. 6) or L-SVRG (p. 8) estimator; no first moment. So the metric is `max(alpha, sqrt(EMA of a minibatch estimate of the empirical
  Fisher diagonal))`, power 1 on the root = power 1/2 on the second moment, exactly Adam's power; built from RAW
  per-sample gradients at the current iterate, which do not vanish at the minimizer. Table 3 (rendered p. 11), finite
  sum, Polyak-Lojasiewicz column: "Scaled L-SVRG with Adam preconditioner (ours)" `O([n + (M/alpha) n^{2/3} L/mu] log(1/eps))`,
  "Scaled SARAH with Adam preconditioner (ours)" `O([n + (M/alpha) sqrt(n) L/mu] log(1/eps))` (Hutchinson versions:
  `sqrt(d) L/alpha` in place of `M/alpha`; nonconvex column without the "n +"). The authors' caveat (Section 5,
  rendered p. 10): "our estimates are inferior to the bounds of the unscaled methods". This is H7(ii) for L-SVRG/SARAH,
  without momentum and with the truncation alpha. v1 (1 Jun 2022) has no such analysis (its Table 3 is a grid of
  hyperparameters; Adam appears only in experiments; text search plus rendered pp. 1, 8, 29). The main text (Section 2,
  rendered pp. 4-5) uses the Hutchinson Hessian diagonal `D_t = beta D_{t-1} + (1-beta) diag(z_t ⊙ Hess P_{J_t}(w_t) z_t)`
  (power 1, curvature not gradients), Theorem 2 (pp. 7-8) the linear rate under PL (Q2).
- Huang, Li, Huang, SUPER-ADAM (Q1): `H_t = diag(sqrt(v_t) + lambda)`, `v_t` from the RAW stochastic gradient, STORM
  estimator, `lambda > 0`; nonconvex stationarity only. Same power 1/2, a STORM estimator instead of a table.
- Batardiere-Kwon AdaLVR-Diagonal (rendered p. 5): `G_t = G_{t-1} + diag(g g^T)` accumulates the squares of the VR
  ESTIMATOR, power 1/2. If the estimator is square summable, `G_t` converges to a finite positive diagonal, so the
  method ends as SAGA in a fixed data-dependent metric (my remark, not in the paper; the strongly convex case is
  listed as open by the authors).
- Zhang, Gao, Ye, Udell, "Stochastic gradient methods with online scaling", arXiv:2609.11751 v3 (8 Dec 2026),
  rendered pp. 1, 2, 5, 9-11: OSGM-SVRG (Algorithm 3, p. 9) learns a scalar, diagonal or matrix step once per epoch,
  `P_{k+1} = Proj_P[P_k - eta grad l^rho(P_k)]` (ratio or hypergradient feedback at the snapshot plus `(rho/2)||P||_F^2`;
  eq. (8) prints a "+", inconsistent with the box), `x <- x - c P_k g_t + beta_k (x - x_prev)` with the SVRG estimator
  `g_t`, snapshot drawn uniformly among the inner iterates. p. 10: "OSGM-SVRG converges linearly as long as the
  stepsize P is bounded, which we can ensure using stepsize decay (c < 1 in Algorithm 3) or projection (bounded P) as
  a safeguard"; the conditions of Theorem 4.8 are in Q2 (`m = 9 kappa^3` for the scalar version; `m = O(kappa^2)`,
  Remark 4.5, is for plain SVRG). Diagonal metric of power 1, learned, not from second moments; abstract: "memory and
  computation cost comparable to Adam" (p. 2: for diagonal stepsizes); the main-text experiments use "practical
  variants" outside the theory (p. 11).
- Fixed metrics, power 1: Liu, Feng, Yin, arXiv:1905.09734 (iPreSVRG / iPreKatX, a fixed preconditioner `M`, e.g. a
  Hessian approximation, applied inexactly; text); PROMISE (Q5; subsampled-Hessian or Nystrom preconditioner updated
  lazily); Dragomir, Even, Hendrikx 2021 (Bregman SAGA in a fixed metric; cited in `paper/paper_saga_to_muon.tex`, not
  reopened here).
- The table-based empirical Fisher: for a GLM, `f_i(w) = l_i(<x_i, w>)`, a SAGA table stores the scalars
  `s_i = l_i'(<x_i, phi_i>)`, so `(1/n) sum_i s_i^2 x_i ⊙ x_i` (a stale empirical Fisher diagonal at the table points)
  can be maintained at O(d) per replaced entry. Not found in any source above (queries in the list at the end).

## Q5. Strongest baselines on strongly convex finite sums

- PROMISE (Frangella, Rathore, Zhao, Udell, arXiv:2309.02014 v3, Mar 2024; JMLR template with an empty editor field and
  no journal reference on arXiv, so the venue is unverified; rendered pp. 1, 33-35): SketchySVRG, SketchySAGA,
  SketchyKatyusha with SSN / NySSN / SASSN preconditioners (subsampled Hessian, Nystrom low rank, sketch-and-solve),
  updated lazily (about once per epoch). Benchmark (pp. 33-34): 17 ridge ("from OpenML ... and LIBSVM") + 34
  l2-logistic (LIBSVM) problems, `nu = 1e-2/n_tr` ("typically results in an ill-conditioned problem"); target "within
  1e-4 of the minimum, F(w*)", F(w*) "via scikit-learn"; budget 200 full data passes; PROMISE with default
  hyperparameters vs SVRG, SAGA, L-Katyusha, SLBFGS with "tuned hyperparameters". Figures 2-3 (p. 35, 250-dpi crops),
  share of problems solved at 200 passes: ridge, PROMISE 0.65-0.88, SLBFGS 0.47, L-Katyusha 0.35, SAGA 0.24, SVRG 0.18
  (8, 6, 4, 3 of 17); logistic, SketchySAGA and SketchyKatyusha about 0.88-1.0, SketchySVRG only about 0.65-0.74,
  SLBFGS about 0.88, SAGA about 0.53, SVRG about 0.47, L-Katyusha about 0.50 (step curves read to about +-0.03).
  numpy on a GLM: yes (SSN preconditioner = subsampled Hessian `A_B^T D A_B / b + rho I`, Cholesky or Woodbury; a
  day). Full row and the other non-adaptive competitors: `paper/adam/notes/lit_matrix_family_sota.md` (agent L4).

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
