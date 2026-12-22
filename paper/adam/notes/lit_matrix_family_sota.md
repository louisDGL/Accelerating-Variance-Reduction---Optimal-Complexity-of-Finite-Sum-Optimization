# Literature: Adam / Shampoo / Muon as one family, and the finite-sum state of the art (agent L4)

Status: version 3 (22 Dec 2026, about 19:35 CET). Version 2 (21 Dec, interrupted, unreviewed) was checked against the
sources and corrected; every correction is marked "(corr.)". Still unreviewed by an independent agent. Labels:
**[r pN]** statement, formula or figure value read by this agent on page N rendered at 100-110 dpi (PDF page numbers);
**[rV pN]** same, read by a verifier sub-agent of L4 on 22 Dec (notes `/tmp/adam-study/L4/verifyA_repo.md`, `verifyB.md`,
outside the repository); **[text]** `pdftotext` output only; **[abs]** title, authors, date and abstract on the arXiv API
entry only. Every arXiv identifier below was resolved on the API on 22 Dec (title and authors match).

## Part A. The matrix family (hypothesis H6)

### A.1 What is published about the family itself

- **Bernstein, Newhouse, "Old Optimizer, New Norm: An Anthology", arXiv:2409.20325 (v1 30 Sep 2024)** [r p1, r p5].
  Story II, Eqs. (12)-(14): Shampoo `L_t = L_{t-1} + G_t G_t^T`, `R_t = R_{t-1} + G_t^T G_t`,
  `W_{t+1} = W_t - eta L_t^{-1/4} G_t R_t^{-1/4}`; "Practitioners usually replace the simple sums in Equations (12) and
  (13) with EMAs"; "If we disable the accumulation, setting `L_t = G_t G_t^T` and `R_t = G_t^T G_t`, Shampoo reduces
  to" `W_t - eta U_t V_t^T` (Eqs. 15-16), the parallel of Adam -> sign descent (their Eqs. 6-7). P. 1: "EMA can then be
  thought of as 'smoothing out' the algorithm, or making it more robust to mini-batch noise, although nailing down the
  precise role of EMA is perhaps still an open problem."
- **Eschenhagen, Cai, Lee, Shi, "Clarifying Shampoo: Adapting Spectral Descent to Stochasticity and the Parameter
  Trajectory", arXiv:2602.09314 (v1 10 Feb 2026)** [r pp3, 7, 8]. Section 2 is titled "Shampoo : Muon :: Adam : Signum";
  Eq. (10): `L_t^{-p} M_t R_t^{-p} = L_t^{-p} (M_t M_t^T)^{1/4} U_t V_t^T (M_t^T M_t)^{1/4} R_t^{-p}` ("Left Adaptation",
  "Muon", "Right Adaptation"; `M_t` the EMA of the gradient); Eq. (9): Shampoo with `beta1 = beta2 = eps = 0`,
  `p = 1/4` recovers spectral descent. Sec. 4.2: Prop. 4.1 (= Balles-Hennig Lemma 1, element-wise variance adaptation),
  one-sided matrix analogue Prop. 4.3, whitening Def. 4.4 / Cor. 4.5; Sec. 4.3: Def. 4.6 "time-averaged orthogonality
  in expectation", Prop. 4.8 (KL-Shampoo iterated at a FIXED, noiseless `G` from `L_0 = R_0 = cI`: the limits
  `L_inf`, `R_inf` give `U V^T` in Eq. 24). Every statement concerns what the preconditioner estimates or its limit at a
  fixed gradient; none concerns the mean step at a minimizer, a third moment or a limit point of the iterates.
  **Published form of the H6 analogy, without any bias analysis.**
- **Jiang, Xiao, "Second-Moment Stochastic Approximation Methods", arXiv:2609.36600 (v1 29 Sep 2026)**
  [r pp3, 4, 18, 19, 23, 25]. Practical method `X_{t+1} = X_t - alpha_t phi(M^_t, W^_t)` (Eq. 6) covering Adam, RMSProp,
  **ASGO** (Eq. 8: `W^_t = beta2 W^_{t-1} + (1-beta2) G_t G_t^T`, `X_{t+1} = X_t - alpha_t (W^_t + eps I)^{-1/2} M^_t`:
  the one-sided whitened step with memory `beta2`, i.e. one-sided H6) and Muon (`phi = Orth(M)`); `X*` "is a solution to
  `M(X) = 0`" (p. 4). (corr.) The convergence theorem is stated for the weight-decay form
  `X_{t+1} = (1 - alpha_t lambda) X_t - alpha_t phi(M^_t, W^_t)` (Eq. 49). Thm 3.4: under the "aiming" Assumption A,
  bounded variance and Robbins-Monro steps, `limsup ||X_t - X*||_F <= eps_bar/mu` a.s. (Eq. 54), where
  `eps_bar >= limsup eps_t`, `eps_t = ||E_t phi(M^_t, W^_t) - phi(M_t, W_t)||_F` (Eq. 52); p. 18: "a persistent bias in the
  estimators can prevent almost-sure convergence to X* itself" (example in their App. B, not read). **Thm 4.1 (Muon)**:
  `eps_t <= (3/s^_t) sqrt(Var_t[M^_t]) + 4/(s^_t + s_t) ||E_t[M^_t] - M_t||_F`, `s^_t, s_t` the smallest positive singular
  values of `E_t[M^_t]` and `M_t`, under Assumption C (`rank M^_t = m` a.s., `rank E_t[M^_t] = rank M_t = m`, `m <= n`).
  **Thm 5.1 (ASGO)**: same type, with `Var_t[W^_t]`, the bias of `W^_t` and eigenvalue floors (Assumption D). These are
  **upper bounds on a radius**, first order in the noise standard deviation, and they blow up at `X*` (`M(X*) = 0` gives
  `s_t -> 0`; Assumption C needs `M_t` of full rank). No location, no third moment.
- **Nayak et al. (10 authors), "Correcting Stochastic Update Bias in Preconditioned Language Model Optimizers",
  arXiv:2605.20756 (v1 20 May 2026)** [r pp9, 10]. Thm 1: for gradient `g^_A` and inverse-preconditioner `H^_A` from the
  same minibatch group, `E[H^_A g^_A | F_t] - H_t grad f = Cov(H^_A, g^_A | F_t)` ("coupling bias")
  `+ (E[H^_A | F_t] - H_t) grad f` ("inverse bias"); with `H^_B` from an independent group the coupling term vanishes; a
  delta-method correction gives `E[H~_B | F_t] = H_t + O(m^{-3/2})` (`m` microbatches; for diagonal preconditioners or
  matrix ones whose perturbations are diagonal in a fixed eigenbasis) and `||E[H~_B g^_A | F_t] - H_t grad f|| =
  O(m^{-3/2}) ||grad f||`. Instantiated for AdamW, Sophia, Shampoo. Assumption 1 (p. 10), used by Thms 2-3, *assumes*
  `||E[u^_t | F_t] - H_t grad f|| <= rho_bias mu_H ||grad f||`, `rho_bias < 1`, which excludes a bias at a stationary
  point, although the coupling term `Cov(H^_A, g^_A)` does not vanish there. No formula of that term in noise moments, no
  limit point. **Closest published statement to QA1.**

### A.2 Does the preconditioner see the current gradient? (staleness, AdaShift/ADOPT analogues)

- Shampoo (Gupta, Koren, Singer, arXiv:1802.09568 [abs]; Bernstein-Newhouse Eqs. 12-14 [r p5]) accumulates `G_t G_t^T`
  before forming the step. Distributed Shampoo (Shi et al., arXiv:2309.06497, v1 12 Sep 2023) [r p21]: root inverses
  recomputed only every `precondition_frequency` steps; "This speedup comes at the cost of using stale root inverse
  matrices, which can slow convergence and impact the final model quality"; frequency 50 in their runs and grafting to an
  AdaGrad/Adam direction whose accumulator includes `G_t` [text].
- SOAP (Vyas et al., arXiv:2409.11321) [r p1]: "continually updating the running average of the second moment, just as
  Adam does, but in the current (slowly changing) coordinate basis" (includes `G_t`); eigenbasis refreshed every
  "preconditioning frequency" steps.
- [abs] SPlus (Frans, Levine, Abbeel, arXiv:2506.07254): "naive Shampoo is prone to divergence when matrix-inverses are
  cached for long periods"; fix "a historical eigenbasis with instantaneous normalization". FOAM (arXiv:2606.02365) and
  "Purifying Shampoo" (Eschenhagen et al., arXiv:2506.03595: grafting "mitigates the staleness and mis-scaling of the
  preconditioner's eigenvalues"), Lu-Wang-Liu (arXiv:2509.22938, preconditioners as whitening approximations): staleness
  or approximation quality only, no noise-induced bias.
- Scalar decorrelation [abs]: AdaShift (arXiv:1810.00143) "decorrelates v_t and g_t by temporal shifting, i.e., using
  temporally shifted gradient g_{t-n} to calculate v_t"; ADOPT (arXiv:2411.02853) "removing the current gradient from the
  second moment estimate and changing the order of the momentum update and the normalization".
- Matrix analogue: only Nayak et al.'s cross-fitted preconditioner. A stale Shampoo root is independent of `G_t` except at
  refresh steps; no paper found links staleness to the coupling bias or to the limit point.

### A.3 Limit points and bias laws: what the sources state (checked 22 Dec; v2 relied on project records)

- **Dereich, Jentzen, Kassing, "ODE approximation for the Adam algorithm: General and overparametrized setting",
  arXiv:2511.04622 (v1 6 Nov 2025)** [rV pp3-5]: Adam vector field Def. 1.3, Eq. (8); Thm 1.5 (`eps > 0`, `beta1^2 < beta2`)
  ODE approximation; Cor. 1.10: a limit in probability is a zero of the field. (corr.) No bias bound in this paper.
- **Dereich, Do, Jentzen, von Wurstemberger, "Adam symmetry theorem: characterization of the convergence of the
  stochastic Adam optimizer", arXiv:2511.06675 (v1 10 Nov 2025)** [rV p6; r p8]. Thm 1.1: data in `{v, w}`, quadratic
  loss, `beta1^2 < beta2`, `eps > 0`: Adam converges to the minimizer for every minibatch size iff the data law is
  symmetric. **Thm 1.2** (bounded i.i.d. data, strongly convex objective, `eps > 0`, `beta1^2 < beta2`, bounded iterates):
  `(E||Theta_n - theta*||^p)^{1/p} <= c_0 M^{-1} (1 - beta2 1_{[c_0, inf)}(M)) + c_beta sqrt(gamma_n)` (Eq. 7, read here
  on p. 8): the `(1-beta2)/M` bias bound of v2 belongs to THIS paper (corr.); constants not explicit.
- **Kar, "Why Adaptive Optimizers Underestimate Rare Tokens", arXiv:2609.37535 (v1 29 Sep 2026)** [rV pp3, 4]. Thm 3:
  sign descent `E[b_{t+1,i} - b_{t,i} | F_t] <= -eta (1 - 2 pi_i)`, `pi_i = 1 - (1-q_i)^B`. Thm 4: RMSProp, `eps = 0`, one
  arrival every `N` steps, frozen normaliser: `p*/q_i = N/x*`, independent of `eta`, tends to
  `kappa/(2(e^{kappa/2} - 1))`, `kappa = (1-beta2)/(q_i B)`. Prop. 5: SGD and AMSGrad (`beta1 = 0`) have fixed point `q_i`.
  `beta1 > 0` and random arrivals not covered (stated in the paper).
- **Do, Dereich, Jentzen, "On MUON optimization: From non-convergence to an error analysis with Polar Express and the
  Newton-Schulz polynomial from implementations", arXiv:2608.04607 (v1 5 Aug 2026)** [rV pp3-5, 52, 68, 75]. The map is a
  finite Newton-Schulz polynomial after a REGULARISED normalisation `(b_{0,0} ||A|| + b_{0,1})^{-1} A`, `b_{0,1} > 0`
  (Def. 1.1), not the exact polar factor. Thm 1.3: non-convergence for almost every minibatch size `M` if
  `E[(X - EX)^3] != 0`. Prop. 6.2 (dimension one, quadratic loss): an L1 limit is a zero of
  `f(theta) = E[Phi((1-alpha) sum_k alpha^k (1/M) sum grad L(theta, X))]`. Eq. (6.212): expansion of `E[NS(Z_M)]` in
  `E[Z], E[Z|Z|], E[Z^3]`, remainder `E[Z^4]`; Prop. 6.11: `M^{3/2} E[Z_M |Z_M|] -> C != 0` (C not given); Prop. 6.13 /
  Cor. 6.14: the mean field at the minimizer has exact order `M^{-3/2}` when the third moment is nonzero. Thm 1.2
  (matrices): `E||Theta_n - theta*||^2 <= C (M^{-1} + gamma_n)`, an upper bound with non-explicit `C`.
- **Chen, Li, Wang, Lu, "When and How Does Muon Precondition? The Role of Structured Gradient Noise", arXiv:2610.31728
  (v1 22 Oct 2026)** [rV pp4, 8, 23, 27]. Exact partial polar factor. (corr.) The `O(1/B_eff)` displacement is a
  delta-method derivation ("a late-time, small-step approximation", App. C), not a theorem: Eq. (14)
  `gamma*_B = (p1 - p2)/(2 B p1 p2) + o(1/B)`; Eq. (26) the same with `B_eff = B (1+beta)/(1-beta)` (Prop. 5.1, the
  "variance-equivalent" batch). `gamma` is a late-time log-margin gap in a two-task softmax model; only the variance
  `p1 p2/B` enters.
- **Xie, "Muon Under Gradient Noise and the Limits of Orthogonalization Near Optima", arXiv:2609.32861 (v1 26 Sep 2026)**
  [rV pp4, 9]. Gaussian noise (Eq. 4); Prop. 3.1: `Psi_sigma(Y) = E P(Y + sigma Z)` is odd, `D Psi_sigma(0) = (c/sigma) I`,
  remainder `sqrt(r/6) ||Y||_F^3/sigma^3`. (corr.) The words "no bias" are not in the paper: a zero mean step at zero signal
  follows from oddness; p. 9: "At nonzero y the common stationary mean may differ from the minimizer". Non-Gaussian noise
  is mentioned, not analysed.

### A.4 Verdicts

- **QA1 (two matrix moments with `beta2`-dependent coefficients, vanishing as `beta2 -> 1`): NOT FOUND** after the
  queries of Section D. Closest: Nayak et al. Thm 1 (the coupling term `Cov(H^_A, g^_A)` is exactly the mechanism, but no
  moment formula, and Assumption 1 assumes it away at stationary points) and Jiang-Xiao Thm 5.1 (radius bound for ASGO,
  degenerate at `X*`). The `beta2 = 0` end is the project's own two-moment theorem (Muon's polar factor is the memoryless
  Shampoo step, Bernstein-Newhouse Eqs. 15-16). Remark (ours, heuristic, not derived): for `L` an EMA of `G G^T`, the
  coupling term is `(1-beta2)` times the derivative of `L^{-1/4}` contracted with third-moment tensors of the noise,
  which is the scaling H6 predicts as `beta2 -> 1`; nobody has written it down.
- **QA2 (a bias law, i.e. a location of the limit, for a member other than sign descent): PARTIALLY PUBLISHED.**
  Adam: limits are zeros of the Adam vector field (2511.04622 Cor. 1.10); error bound `c_0 M^{-1}(1 - beta2 ...)` with
  non-explicit constants (2511.06675 Thm 1.2); symmetric two-point data iff convergence (2511.06675 Thm 1.1). RMSProp
  with periodic arrivals: explicit fixed point (Kar Thm 4), no noise moments. Muon-type, dimension one, regularised
  Newton-Schulz map: skewness implies non-convergence (2608.04607 Thm 1.3) and a mean field of exact order `M^{-3/2}` at
  the minimizer with a non-explicit constant (Prop. 6.13). Chen et al.: heuristic `O(1/B_eff)` displacement driven by the
  variance, in a margin variable. **Not found: an explicit location law, or one in terms of the third cumulant or of
  `E[z ||z||_F^2]`, `E[z z^T z]`, for any member (Adam, RMSProp, Muon, Shampoo, SOAP, ASGO).**
- **QA3 (Muon's bias law or its two-moment structure in a newer paper): NOT FOUND.** Closest: 2608.04607 (skewness ->
  bias, one dimension). Its order `M^{-3/2}` comes from the term `E[Z|Z|]` of their Eq. (6.212): at a fixed
  regularisation `b_{0,1} > 0` and noise scale `M^{-1/2} -> 0` the map is linear near zero up to an `A|A|` correction, so
  this does not conflict with the order `1/b` of the exact polar/sign map in paper I (displacement of the zero: about
  `M^{-2}` for a smooth odd map, `M^{-3/2}` with the `A|A|` term, `1/M` for a jump; heuristic, ours), not checked in their
  proofs. Xie: Gaussian, so zero bias at zero signal by oddness;
  Chen et al.: variance only. Fresh queries of 22 Dec (Section D, 12 queries, 153 ML/OC entries, newest 20 Dec 2026)
  found nothing closer; read at abstract level: 2610.34158 (Li, Tan: bounded unbiased noise prevents convergence at fixed
  steps), 2610.27747 (constant steps on deterministic quadratics), 2610.08975 (bias-variance trade-off of preconditioning
  across batch sizes, noisy quadratic model), 2606.08388 (spectral implicit bias of the polar map), 2606.08783 (OptMuon,
  adaptive step sizes), 2612.06810 (SGD symmetry defect), 2611.10730, 2604.23980, 2610.01515, 2611.24644, 2612.28684,
  2612.32809. **Effect on the project's two papers:** none on novelty. Their bibliographies (`paper/paper_saga_to_muon.bib`,
  `theory/bias_law/shared/refs.bib`) already have 2608.04607, 2610.31728, 2609.32861, 2409.20325, but not Jiang-Xiao
  2609.36600, Nayak et al. 2605.20756, 2511.06675, 2511.04622, Kar 2609.37535 or Eschenhagen et al. 2602.09314 (grep by
  identifier and title words). Paper I cites 2608.04607 for non-convergence and error bounds (`twomoment.tex` l. 81,
  321); one sentence noting that its exact order `M^{-3/2}` concerns a regularised map would pre-empt an apparent conflict
  with the `1/b` law.

### A.5 Algorithmic consequences

1. A lagged or cross-fitted preconditioner (AdaShift, ADOPT, Nayak et al., a stale Shampoo root) makes the mean step
   linear in the gradient, so the fixed point is the minimizer when the numerator is unbiased; the price is variance
   (Nayak et al. say so). Muon (`beta2 = 0`) cannot be lagged: its normalization *is* the current `M`. A cross-fitted
   one-sided whitening `(M_B M_B^T)^{-1/2} M_A` would remove the coupling term; not searched for specifically.
2. On the finite-sum benchmark a table already removes the bias (paper saga_to_muon, Prop. comp (c)), so bias
   corrections matter for the streaming regime, not for Part B.

## Part B. What a new finite-sum method must beat

### B.1 Published competitors (all rows checked on rendered pages, [rV], unless marked)

| method | source | benchmark, metric | reported gain vs SAGA/SVRG | tuning | extra cost | numpy, 1 day |
|---|---|---|---|---|---|---|
| SketchySVRG/SAGA/Katyusha (PROMISE) | Frangella, Rathore, Zhao, Udell, arXiv:2309.02014 (2023) | 17 ridge + 34 l2-logistic (LIBSVM/OpenML), `nu = 1e-2/n_tr`; share of problems within 1e-4 of F* (scikit-learn) in 200 passes (p. 33) | ridge (Fig. 2, p. 35): PROMISE 0.65-0.88; tuned SAGA 0.24, SVRG 0.18, L-Katyusha 0.35, SLBFGS 0.47. Logistic (Fig. 3) (corr.): SketchySAGA ~0.91-1.0, SketchyKatyusha ~0.97-1.0, SketchySVRG ~0.65-0.74; SAGA 0.53, SVRG 0.47, L-Katyusha ~0.53, SLBFGS 0.88 | PROMISE at defaults: `b_g = 256` (4096 large), `b_H = floor(sqrt n)`, `rho = 1e-3`, rank 10, step `max{1/(2(nu n + lambda_P)), 1/(3 lambda_P)}`, `lambda_P` by power iteration (pp. 8, 11, 17-18); competitors' steps tuned | SSN build `O(b_H^2 p + b_H^3)`, apply `O(b_H p)`; Nystrom `O(b_H r p)` / `O(r p)` (Lemma 1 p. 8, Table 4 p. 11); refresh once (ridge) or every `ceil(n/b_g)` steps (logistic) | yes; no softmax run in the paper |
| Hessian-averaged subsampled Newton | Na, Derezinski, Mahoney, arXiv:2204.09266 (2022) | synthetic logistic `n = 1000`, `d = 100`, `nu = 1e-3`; iterations to `||x-x*||_H <= 1e-6`, median of 50 (Table 3, p. 22) | no SAGA/SVRG baseline; BFGS 177-295 iterations; averaged subsampled Newton 16-122 at `s = d` (corr.: 9-371 over all `s`); full gradient + Armijo each iteration | sample size, weights, line search | `s d^2` + `d x d` solve | yes (small d) |
| SVRN | Derezinski, arXiv:2206.02702 (2022) | logistic, EMNIST `n = 5e5`, random features `d = 1000`, `gamma = 1e-8`; `||x-x*||_H^2/||x0-x*||_H^2` vs iterations (Fig. 2, p. 10) (corr.: CIFAR-10 only in App. Fig. 5, p. 24, no SVRG) | ~1e-7 at ~6.3 iterations (~2 passes per stage, so ~13 passes: derived); SVRG tuned for wall clock ~2.5e-3 at ~23 iterations, still decreasing (corr.) | Hessian sample `4d`, gradient batch `floor(n/log2(n/d))`, unit inner steps, Armijo outer step (Alg. 1, p. 9) | full gradient per stage + `d x d` factorization | yes for small d |
| SLBFGS | Moritz, Nishihara, Jordan, arXiv:1508.02087 (2015) | ridge Millionsong, SVM RCV1; log error vs passes counting gradients and HVPs (Figs. 1-3, pp. 5-6) | Millionsong: same floor (~-27 by ~45 passes) as SVRG at the best step; (corr.) best rate over 1 decade of steps, all 5 steps (2 decades) converge in 100 passes vs 2 SVRG steps; RCV1 ~-7.5 vs -6 at 30 passes | step grid, `b in {20, 100}`, `b_H = 10b-20b`, `L = 10`, `M = 10` (p. 6) | `b_H` HVPs every `L` steps; two-loop `O(M p)` | yes |
| Stochastic block BFGS | Gower, Goldfarb, Richtarik, arXiv:1603.09649 (2016) | 7 LIBSVM logistic, objective = SUM of losses + `(1/n)||w||^2` (Eq. 17; i.e. `1/n^2` on the mean loss) (corr.); `f - f*` vs passes (Fig. 3, p. 15) | HIGGS, SUSY ~1e-15 in ~9-15 passes vs SVRG ~6e-4 at ~13 (HIGGS, corr.), ~3e-6 at ~19 (SUSY); covtype ~1e-3 vs ~2e-1; epsilon ~1e-5 vs ~2e-1; SLBFGS ("MNJ") ties block BFGS on HIGGS, SUSY, epsilon | 17-value step grid for all methods (p. 10, corr.); `|S| = sqrt(n)` (p. 11) | `q` sketched HVPs per iteration | yes (more code) |
| Katyusha | Allen-Zhu, arXiv:1603.05953 (2016) | ridge/lasso, 6 LIBSVM sets scaled to mean norm 1, 3 `lambda` each; gap vs passes (Fig. 1, p. 23) | vs SVRG only (corr.): mnist ridge `lambda = 1e-6` ~1e-12 at ~92 passes vs ~1e-7 at 100; rcv1 ~2e-8 vs ~3e-4 | theory `tau1 = min{sqrt(2 n sigma/(3L)), 1/2}`, `m = 2n` (Alg. 1, p. 8); runs: `tau2 = 1/2`, `alpha = 1/(3 tau1 L)`, `tau1` times a tuned factor in `{1,2,5} x 10^-k` (p. 27, corr.); "All of the parameters were equally, fairly, and automatically tuned by our code base." (p. 23) | one extra full gradient per epoch, 3 vectors | yes |
| L-Katyusha | Kovalev, Horvath, Richtarik, arXiv:1901.08689 (2019) | w8a (`mu` 1e-2..1e-5), a9a, mushrooms (1e-3..1e-6), phishing (1e-5..1e-7), cod-rna (1e1..1e-1) (corr.); distance to `x*` vs passes (Fig. 4, p. 8) | "at least as good as that of Katyusha"; no SAGA baseline; L-SVRG faster only on w8a `mu = 1e-2` and a9a `mu = 1e-3` (corr.); accelerated pair far ahead at small `mu` | theory: `theta1 = min{sqrt(2 sigma n/3), 1/2}`, `theta2 = 1/2`, `p = 1/n` (Thm 4.6, p. 6) | as Katyusha, refresh w.p. `p` | yes |
| Point-SAGA | Defazio, arXiv:1602.02442 (2016) | logistic covtype (`mu = 2e-6`), australian, mushrooms (`1e-4`), hinge rcv1; suboptimality vs epochs (Fig. 1, p. 8) | australian ~3e-7 vs SAGA ~4e-4 at 30 epochs (corr.); mushrooms ~1e-13 vs ~1e-9; covtype ~ SAGA | theory step `gamma = sqrt((n-1)^2 + 4nL/mu)/(2Ln) - (1-1/n)/(2L)` (p. 2); runs: power-of-2 grid (p. 7, corr.) | a prox of one `f_j` per step (closed form for least squares, 1-D Newton for logistic; softmax not treated) | yes |
| Catalyst (SAGA/MISO inside) | Lin, Mairal, Harchaoui, arXiv:1506.02186 (2015) | l2-logistic real-sim, rcv1, ocr, `mu/L in {0, 1e-3/n, 1e-1/n}` (Fig. 1, p. 8) | "huge speed-up for MISO"; SAGA gain "less significant"; "SAGA without acceleration proves to be the best method on ocr" | `kappa = (1/2)(L-mu)/(n+1/2) - mu` for SAGA (p. 6); inner steps at defaults (`1/(3L)` SAGA) | inner solves | yes |
| Benchopt (benchmark) | Moreau et al., arXiv:2206.13424 (2022) | l2-logistic `lambda = 1`, 13 solvers, ijcnn1/madelon/news20/criteo x {raw, scaled, intercept}; gap vs time (Fig. 3, p. 5) | Newton-CG wins madelon by orders of magnitude; SAGA wins criteo raw; news20 raw panel: GPU solvers fastest, SAG/SAGA first among CPU solvers (corr.). Text p. 6 [r], citing the appendix Fig. D.1: "On CPU, quasi-Newton solvers are often the most efficient ones"; on news20.binary "SAG, SAGA or SVRG [...] have worst performances for the presented datasets"; criteo "demonstrates a regime where variance-reduced stochastic gradient methods outperform quasi-Newton methods" | package defaults (not checked) | - | - |

### B.2 Measurements (MNIST ridge softmax; full-batch references; status: numerical, one run each)

Script `/tmp/adam-study/L4/scripts2/mnist_fullbatch2.py` (predecessor's, read and checked here; outside the repository),
data `_scratch/neurips_review/repro/data/mnist.npz`: pixels/255, no intercept, `lambda = 1e-4`, `W0 = 0`, mean softmax
cross-entropy + `(lambda/2)||W||_F^2`, as `muon/experiments/exp_SVRG_mnist.py`; gap `F - F_ref`, `F_ref = 0.2672176806699085`
(the project's reference, certified to 1.9e-11). The objective is the project's up to that certificate: L-BFGS ends at
`F - F_ref = -4.6e-14`. **A pass = one full gradient (line-search evaluations included) or one full Hessian-vector product
(a subsampled HVP on `s` rows counts `s/n`).** One BLAS thread, runs of 21 Dec, 150-430 s each.

| method | passes to 1e-3 | 1e-4 | **1e-6** | 1e-8 | notes |
|---|---|---|---|---|---|
| L-BFGS (scipy L-BFGS-B, memory 10) | 121 | 182 | **304** | 427 | 800 iterations, 842 evaluations to the stop |
| Newton-CG, exact HVPs, forcing `min(0.5, sqrt(|g|)) |g|`, Armijo | 161 | 161 | **239** | 356 | 9 outer steps, 346 HVPs |
| Newton-CG, Hessian subsample `s = 1000` per outer step (untuned) | 75 | 97 | **177** | 277 | 61 outer steps, 5798 CG steps |
| paper saga_to_muon (M8, `b = 128`, median of 5 seeds): SAGA / SAGA-Muon | 14 / - | 27 / 14 | **58 / 23** | - | `paper/paper_saga_to_muon.tex` l. 754-760 |

The full-batch references need 4-13 times the passes of SAGA-Muon to 1e-6: references, not threats, in passes (wall
clock not compared). A tuned subsampled Newton (larger `s`, CG budget) was not run.

### B.3 Minimal fair baseline set for the project's benchmark (ranked by threat)

Benchmark: the six synthetic instances of `paper/paper_saga_to_muon.tex` Sec. 2.3 (two memory-limited, `R^2/mu ~ n`;
four conditioning-limited, `R^2/mu` from `9n` to `50n`; relative squared distance 1e-6, 1e-9 where memory limits; tuned on
5 seeds, run on 10) and MNIST softmax (`b = 128`, gap 1e-6). Fairness rule: the same step-grid ratio (`2^{1/4}`) and seeds
for every method, passes counting every component gradient and every HVP row, factorizations reported separately.
Costs below are per update at `b = 128`, `d = 784`, `K = 10`, `p = K d = 7840`, in units of one minibatch gradient
(`2 b d K = 2.0e6` multiply-adds); derived, not measured.

1. **Preconditioned SAGA with a fixed data or Hessian preconditioner** (highest threat). (a) SAGA in the covariance
   metric, `W <- W - eta (g_B(W) - alpha_B + alpha_bar) (Sigma_hat + rho I)^{-1}` (in the project on the synthetic set; not
   yet on MNIST); extra cost `K d^2 = 6.1e6`, about 3 gradients (corr.: v2 said 1.5), plus `O(n d^2)` once. (b)
   SketchySAGA (PROMISE Alg. 4, p. 17): `aux = sum_{i in B} (grad f_i(w) - psi_i)`, `g = x + aux/|B|`, `x += aux/n`,
   `psi_i <- grad f_i(w)`, `w -= eta P^{-1} g`, `P = (1/b_H) A_S^T Phi''(A_S w) A_S + rho I` refreshed once per pass; for
   softmax each row contributes rank `K-1`, so `r = b_H (K-1) = 2196` for `b_H = floor(sqrt n) = 244`, Woodbury apply
   `2 r p = 3.4e7`, about 17 gradients (corr.: v2 said 9), i.e. about 18 times the flops of a SAGA update; the Nystrom
   variant at PROMISE's default rank `r = 10` costs `2 r p = 1.6e5` per apply, negligible. Grid: `eta` on the paper's
   ratio around PROMISE's default step, `rho in {1e-4, 1e-3, 1e-2}` times the mean eigenvalue. Expectation from the
   paper: 2.7-3.7 times more ridge problems solved than tuned SAGA at 200 passes, 1.7-1.9 times more logistic problems
   (corr.: v2 said 2-4); MNIST pixels are ill conditioned, so this is the method most likely to beat SAGA-Muon's 23
   passes. No softmax evidence in the paper.
2. **SVRN-HA** (Derezinski Alg. 1, [r p9]): stage `s`: `H^_s = (1/k) sum_{i<=k} hess psi_i(x~_s)`,
   `H~_s = (s/(s+1)) H~_{s-1} + H^_s/(s+1)`, `g~_s = grad f(x~_s)`; if the last Armijo step was `< 1`, solve
   `H~_s v~ = -g~_s` (Hessian-averaged subsampled Newton phase); else `t_max` unit steps `x_{t+1} = x_t + v_t`,
   `H~_s v_t = -(g^_t(x_t) - g^_t(x~_s) + g~_s)` on `m`-sample gradients, `v~ = x_{t_max} - x~_s`; then Armijo on `v~`.
   Defaults `k = 4d`, `m = floor(n/log2(n/d))`, `t_max m = n`. Here the parameter dimension is `p = 7840`, so `4p` is half
   of MNIST and the default `m = floor(n/log2(n/p))` is about 20,400 `~ n/3` (`t_max ~ 3`): SVRN's gain factor
   `log2(n/p) ~ 3` is small on this instance (derived). Grid: `k in {p, 4p}`, `m in {n/8, n/3}`; solve by Cholesky (`p^3/3 = 1.6e11` flops
   per stage, derived) or CG. Expectation: ~13 passes to 1e-7 at `d = 1000`, `n/d = 500` in SVRN's run (derived from ~6.3
   stages of ~2 passes); the untuned subsampled Newton-CG of B.2 needs 177 passes: medium threat unless well tuned.
3. **SLBFGS** (Moritz et al. Alg. 1, [r p3]): `mu_k = grad f(w_k)`; inner `v_t = grad f_S(x_t) - grad f_S(w_k) + mu_k`,
   `x_{t+1} = x_t - eta H_r v_t`; every `L` steps `u_r` = mean of the last `L` iterates, `s_r = u_r - u_{r-1}`,
   `y_r = hess f_T(u_r) s_r` (`|T| = b_H`), `H_r` by the L-BFGS two-loop on the last `M` pairs; `w_{k+1}` = a random inner
   iterate. Grid: `eta` over 2 decades, `b_H in {10b, 20b}`, `L = 10`, `M = 10`; extra `b_H/L` HVP rows and `4 M p` flops
   per step. PROMISE: 0.88 of logistic problems, below SketchySAGA/SketchyKatyusha, which "outperform" it; divergence on
   SUSY and the ijcnn1 win are from PROMISE p. 34 [text only]. Medium threat.
4. **L-Katyusha** (Kovalev et al. Alg. 2, p. 5): `x = theta1 z + theta2 w + (1-theta1-theta2) y`,
   `g = grad f_i(x) - grad f_i(w) + grad f(w)`, `z+ = (eta sigma x + z - (eta/L) g)/(1 + eta sigma)`, `y+ = x + theta1 (z+ - z)`,
   `w+ = y` w.p. `p`, with `eta = theta2/((1+theta2) theta1)`, `sigma = mu/L`. Grid: theory values times `{1/4, 1/2, 1, 2, 4}`
   on `L`; `p = b/n` (minibatch version: our choice). Expectation: gains only when `R^2/mu >> n` (MNIST and the four
   conditioning-limited instances qualify), but tuned SAGA often matches it (PROMISE: 0.35 vs 0.24 ridge, ~0.53 vs 0.53
   logistic); closest evidence on MNIST: Katyusha on binary mnist ridge (`lambda = 1e-6`) ~1e-12 at ~92 passes vs SVRG
   ~1e-7 at 100, no SAGA run. Low-medium threat. Point-SAGA for least squares (closed-form prox; step from a power-of-2 grid); Catalyst-SAGA
   as the generic accelerator (expected weaker, per its own paper).
5. **Full-batch L-BFGS and Newton-CG**: references only (B.2: 304 and 239 passes to 1e-6 on MNIST).

Already in the project and to keep: SAGA, B-SAGA, MISO, SVRG/L-SVRG, importance sampling, the covariance metric.

### B.4 Datasets used by these papers that need no large download

LIBSVM sets above: a9a, w8a, mushrooms, phishing, cod-rna (L-Katyusha), australian, covtype (Point-SAGA), ijcnn1, madelon
(Benchopt), gisette (`d = 5001`, `n = 6000`, Gower et al.), rcv1, real-sim (Catalyst, Moritz et al.), mnist (Katyusha,
"class 1" binary). Too large here: HIGGS (`n = 1.1e7`), SUSY (`3.5e6`), epsilon (`4e5 x 2001`), criteo, EMNIST random
features. Note: Gower et al.'s "`lambda = 1/n`" is on a SUM of losses. Multiclass candidate for softmax beyond MNIST:
covtype (7 classes); not checked further.

## C. Sources opened

| source | what was verified | how |
|---|---|---|
| arXiv:2409.20325 Bernstein-Newhouse | Eqs. 12-16, EMA quotes | r pp1, 5 |
| arXiv:2602.09314 Eschenhagen et al. | Sec. 2, Eqs. 9-10, Props. 4.1, 4.3, 4.8, Def. 4.4, 4.6 | r pp3, 7, 8 |
| arXiv:2609.36600 Jiang-Xiao | Eqs. 6, 8, 49, 52, 54; Thms 3.4, 4.1, 5.1; Assumption C; `X*` | r pp3, 4, 18, 19, 23, 25 |
| arXiv:2605.20756 Nayak et al. | Thm 1, Assumption 1 | r pp9, 10 |
| arXiv:2309.06497 Shi et al. | staleness quote (r p21); pseudocode, frequency 50, grafting (text) | r p21, text |
| arXiv:2409.11321 SOAP | "continually", preconditioning frequency | r p1 |
| arXiv:1810.00143 AdaShift; 2411.02853 ADOPT; 2506.07254 SPlus; 2606.02365 FOAM; 2506.03595; 2509.22938; 1802.09568 Shampoo | quotes in abstracts | abs |
| arXiv:2511.04622, 2511.06675, 2609.37535, 2608.04607, 2610.31728, 2609.32861 | statements of A.3 | rV (pages in A.3); r p8 of 2511.06675 |
| arXiv:2309.02014, 2204.09266, 2206.02702, 1508.02087, 1603.09649, 1603.05953, 1901.08689, 1602.02442, 1506.02186, 2206.13424 | rows of B.1, update rules of B.3 | rV (pages in B.1) |
| abstracts only | 2612.17944, 2612.21726, 2612.26282, 2612.12284, 2610.35209, 2602.11557, 2601.14603, 2601.21750, 2608.05088, 2609.37787, 2503.20762 (ASGO), and the QA3 list of A.4 | abs |

## D. Queries (arXiv API, abstract field, newest first; plus web search)

21 Dec (predecessor): Muon AND bias AND noise; Muon AND stationary; orthogonalized AND momentum AND bias; "polar factor"
AND stochastic; "spectral descent" AND noise; Muon AND minibatch; Muon AND "fixed point"; Muon AND "limit point"; Shampoo
AND bias AND noise; "sign descent" AND median; Muon AND skew; Muon AND cumulant; "nuclear norm" AND median;
orthogonalization AND "noise floor"; Muon AND "third moment"; Shampoo AND stationary; Shampoo AND convergence AND
stochastic; ASGO; "stale" AND preconditioner; Adam AND "fixed point" AND noise; "self-normalized" AND Adam; whitening AND
optimizer AND bias; Muon AND bias AND "batch size"; "spectral descent" AND bias; "sign descent" AND bias AND noise;
"orthogonalized momentum" (40 newest); "polar decomposition" AND optimizer AND noise; "matrix sign" AND bias; Muon AND
"effective batch". Web: "Muon optimizer stationary bias skewed gradient noise third cumulant limit point minibatch 2026";
"Shampoo SOAP preconditioner bias stochastic gradient noise fixed point does not converge to minimizer".
22 Dec (this agent, 25 newest each, filtered to cs/math.OC/stat): Muon AND noise; Muon AND bias; orthogonalized AND
stochastic; Muon AND stationary; Muon AND "heavy-tailed"; Shampoo AND noise; SOAP AND Shampoo AND convergence; "polar
factor" AND gradient; Muon AND skewness; "spectral descent" AND stochastic; Muon AND "batch size"; Muon AND convex.
Web (22 Dec): "Muon optimizer limit point bias skewed gradient noise third moment minibatch stationary point 2026";
"Shampoo SOAP preconditioner stationary bias gradient noise does not converge to minimizer third cumulant" (new hits:
2506.03595, 2509.22938, both [abs], not relevant).
Earlier project searches: `theory/bias_law/notes/novelty_ledger.md` (23 queries, 25 Nov 2026).

## E. Not opened or not verified

Gupta-Koren-Singer 2018 and Morwani et al. arXiv:2406.17748 (abstract only / downloaded, not read); Jiang-Xiao App. B
example; Nayak et al. App. D-E; the skew-normal runs of 2511.06675 Sec. 5.3 (located in text only); PROMISE p. 34 (SUSY,
ijcnn1: text only); Benchopt "package defaults"; QNing (arXiv:1610.00960), LiSSA (arXiv:1602.03943), SketchySGD
(arXiv:2211.08597), data preconditioning (Yang et al.): not read. The abstract-level QA3 candidates of A.4 were not opened
beyond the abstract.
