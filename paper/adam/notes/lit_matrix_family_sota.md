# Literature: Adam / Shampoo / Muon as one family, and the finite-sum state of the art (agent L4)

Status: version 2 (21 Dec 2026, about 16:45 CET; replaces the interrupted first pass, whose Part A.1 and Part B draft
are kept after checking). Unreviewed. Labels: **[rendered]** statement or formula read on a page rendered at 110 dpi;
**[text]** read in `pdftotext` output only; **[abs]** title/authors/date (and abstract) checked on the arXiv API entry
only; **[repo]** taken from the project's records (`theory/bias_law/notes/novelty_ledger.md`, `muon/literature_check.md`,
`paper/adam/notes/lit_adam_limit.md`), not re-opened here.

## Part A. The matrix family (hypothesis H6)

### A.1 What is published about the family itself

- **Bernstein, Newhouse, "Old Optimizer, New Norm: An Anthology", arXiv:2409.20325 (v1 30 Sep 2024)** [rendered p. 5;
  text p. 1]. Story II, Eqs. (12)-(16): Shampoo `L_t = L_{t-1} + G_t G_t^T`, `R_t = R_{t-1} + G_t^T G_t`,
  `W_{t+1} = W_t - eta L_t^{-1/4} G_t R_t^{-1/4}`; "If we disable the accumulation, setting `L_t = G_t G_t^T` and
  `R_t = G_t^T G_t`, Shampoo reduces to" `W_t - eta U_t V_t^T` (Eqs. 15-16); Adam with `beta1 = beta2 = 0` is sign
  descent (Story I). P. 1: "EMA can then be thought of as 'smoothing out' the algorithm, or making it more robust to
  mini-batch noise, although nailing down the precise role of EMA is perhaps still an open problem."
- **Eschenhagen, Cai, Lee, Shi, "Clarifying Shampoo: Adapting Spectral Descent to Stochasticity and the Parameter
  Trajectory", arXiv:2602.09314 (v1 10 Feb 2026)** [rendered pp. 3, 7, 8]. Section 2 is titled "Shampoo : Muon ::
  Adam : Signum"; Eq. (10): `L_t^{-p} M_t R_t^{-p} = L_t^{-p} (M_t M_t^T)^{1/4} U_t V_t^T (M_t^T M_t)^{1/4} R_t^{-p}`
  ("Left Adaptation x Muon x Right Adaptation", `M_t` the EMA of the gradient); Eq. (9): Shampoo with
  `beta1 = beta2 = eps = 0`, `p = 1/4` is spectral descent. Sec. 4.2: Adam = Signum times an element-wise "variance
  adaptation" (Prop. 4.1 = Balles-Hennig Lemma 1), one-sided matrix analogue Prop. 4.3, whitening Def. 4.4/Cor. 4.5;
  Sec. 4.3: Def. 4.6 "time-averaged orthogonality in expectation", Prop. 4.8. All statements concern what the
  preconditioner estimates (first/second moments of the stochastic gradient); none concerns the mean of the step at a
  minimizer, a third moment or a limit point. **Published form of the H6 analogy, without any bias analysis.**
- **Jiang, Xiao, "Second-Moment Stochastic Approximation Methods", arXiv:2609.36600 (v1 29 Sep 2026)** [text pp. 2-3,
  18-19, 25; rendered p. 23]. Unified step `X_{t+1} = X_t - alpha_t phi(M^_t, W^_t)` covering Adam (Hadamard second
  moment), **ASGO** (`W^_t = beta2 W^_{t-1} + (1-beta2) G_t G_t^T`, `X_{t+1} = X_t - alpha_t (W^_t + eps I)^{-1/2} M^_t`:
  the one-sided whitened step with memory `beta2`, i.e. one-sided H6) and Muon (`phi = Orth(M)`). Thm 3.4 [text]:
  `limsup ||X_t - X*||_F <= eps_bar/mu` a.s., `eps_bar = limsup ||E_t phi(M^_t, W^_t) - phi(M_t, W_t)||_F`; "a
  persistent bias in the estimators can prevent almost-sure convergence to X* itself" (example in their App. B, not
  read). **Thm 4.1 (Muon)** [rendered p. 23]: `eps_t <= (3/s^_t) sqrt(Var_t[M^_t]) + 4/(s^_t + s_t) ||E_t[M^_t] - M_t||_F`,
  `s^_t, s_t` the smallest positive singular values of `E_t[M^_t]` and `M_t`, under Assumption C (`rank M^_t = m` a.s.,
  `rank E_t[M^_t] = rank M_t = m`). Thm 5.1 (ASGO) [text]: same type, with `Var_t W^_t`, the bias of `W^_t` and eigenvalue
  floors. These are **upper bounds on a radius**, of first order in the noise standard deviation, and they blow up at
  a minimizer (`M_t -> 0` gives `s_t -> 0`, and Assumption C requires `M_t` of full rank). No location, no third moment.
- **Nayak et al. (10 authors), "Correcting Stochastic Update Bias in Preconditioned Language Model Optimizers",
  arXiv:2605.20756 (v1 20 May 2026)** [rendered p. 9; text pp. 1, 4-5, 25]. Thm 1: for gradient `g^_A` and inverse
  preconditioner `H^_A` from the same minibatch, `E[H^_A g^_A | F_t] - H_t grad f = Cov(H^_A, g^_A | F_t)` ("coupling
  bias") `+ (E[H^_A | F_t] - H_t) grad f` ("inverse bias"); with `H^_B` from an independent group the coupling term
  vanishes; with a delta-method correction `||E[H~_B g^_A | F_t] - H_t grad f|| = O(m^{-3/2}) ||grad f||`. Instantiated
  for AdamW (`m` from group A, `v` from group B, App. E.2), Sophia, Shampoo. Their Thms 2-3 [text] *assume*
  `||E[u^_t|F_t] - H_t grad f|| <= rho mu_H ||grad f||`, which excludes a bias at a stationary point. No formula of the
  coupling term in noise moments, no limit point. **This is the closest published statement to QA1.**

### A.2 Does the preconditioner see the current gradient? (staleness, AdaShift/ADOPT analogues)

- Shampoo as published (Gupta et al. 2018, restated in Bernstein-Newhouse Eqs. 12-14 [rendered]) and the Distributed
  Shampoo pseudocode (Shi et al., arXiv:2309.06497, v1 12 Sep 2023 [text]) accumulate `G_t G_t^T` *before* forming the
  step, but recompute the root inverses only "if t >= start_preconditioning_step and t % precondition_frequency = 0";
  "This speedup comes at the cost of using stale root inverse matrices"; frequency 50 in their experiments [text]. The
  Shampoo direction is grafted to the norm of an AdaGrad/Adam direction whose accumulator includes `G_t` [text].
- SOAP (Vyas et al., arXiv:2409.11321 [text]): eigenbasis recomputed every `f` steps ("preconditioning frequency"),
  Adam's second moment "continually" updated in the rotated basis, hence including `G_t`.
- Scalar decorrelation: AdaShift (Zhou et al., arXiv:1810.00143 [text, abstract]: "decorrelates v_t and g_t by
  temporal shifting, i.e., using temporally shifted gradient g_{t-n} to calculate v_t"); ADOPT (Taniguchi et al.,
  arXiv:2411.02853 [text, abstract]: "removing the current gradient from the second moment estimate and changing the
  order of the momentum update and the normalization").
- Matrix analogue: Nayak et al.'s cross-fitted Shampoo (independent group) is the only one found. A stale Shampoo root
  inverse is independent of `G_t` except at refresh steps, but no paper found links staleness to the coupling bias or to
  the limit point (FOAM, arXiv:2606.02365 [abs], studies staleness for convergence and stability only).

### A.3 Verdicts

- **QA1 (two matrix moments with `beta2`-dependent coefficients, vanishing as `beta2 -> 1`): NOT FOUND** after the
  queries of Section D. Closest: Nayak et al. Thm 1 (generic coupling/inverse decomposition, no moments, no limit) and
  Jiang-Xiao Thm 5.1 (radius bound for ASGO). The `beta2 = 0` end is the project's own two-moment theorem (Muon's polar
  factor is the memoryless Shampoo step, Bernstein-Newhouse Eqs. 15-16). Remark (ours, heuristic): for `L` an EMA of
  `G G^T`, the coupling term is `(1-beta2)` times a derivative of `L^{-1/4}` contracted with `E[xi xi^T xi]`-type moments,
  which is consistent with H6's claim that `E[z z^T z]` dominates as `beta2 -> 1`; nobody has written it down.
- **QA2 (a bias law, i.e. a location of the limit, for a member other than sign descent): PARTIALLY PUBLISHED.**
  Adam/RMSProp: limits are zeros of the "Adam vector field", bias `O((1-beta2)/M)` with non-explicit constants
  (Dereich-Jentzen-Kassing, arXiv:2511.04622 [repo: lit_adam_limit.md]); RMSProp with periodic arrivals, explicit fixed
  point (Kar, arXiv:2609.37535 [repo]). Muon-type: dimension one, every L1 limit is a zero of the mean field of the
  filtered noise, asymptotics from second and third moments of the filter (Do-Dereich-Jentzen, arXiv:2608.04607
  [repo: ledger]); `O(1/B_eff)` displacement with a variance-based effective batch in a two-task model (Chen-Li-Wang-Lu,
  arXiv:2610.31728 [repo; abs checked here]). Shampoo/SOAP/ASGO: only the radius bounds of Jiang-Xiao and the coupling
  decomposition of Nayak et al. Not found: an explicit location law for any matrix member with memory `beta2 > 0`.
- **QA3 (Muon's bias law or its two-moment structure in a newer paper): NOT FOUND.** The closest remain those of the
  ledger (Xie, arXiv:2609.32861: linear response under Gaussian noise, "no bias" [repo]; Chen et al.; Do et al.), plus
  Jiang-Xiao Thm 4.1 (radius bound, degenerate at the optimum). Papers after the ledger date (25 Nov 2026) checked at
  abstract level, none relevant: arXiv:2612.17944 (row normalization, implicit bias), 2612.21726 (learning-rate
  intervals via IQC), 2612.26282 (curvature separation), 2612.12284 (output-space descent), 2610.35209 (Shulgin thesis:
  Gluon, approximate orthogonalization), 2602.11557 (implicit max-margin bias of minibatch steepest descent).
  **Effect on the project's two papers:** none on novelty; neither paper cites Jiang-Xiao 2609.36600 or Nayak et al.
  2605.20756 (grep of both `.bib` files), and both are natural related work (radius bound; coupling bias and
  cross-fitting).

### A.4 Algorithmic consequences

1. A lagged or cross-fitted preconditioner (AdaShift, ADOPT, Nayak et al., or a stale Shampoo root) makes the mean step
   linear in the gradient, so the fixed point is the minimizer whenever the numerator is unbiased; the price is variance
   (Nayak et al. report it explicitly). Muon (`beta2 = 0`) cannot be lagged: its normalization *is* the current `M`. A
   cross-fitted one-sided whitening `(M_B M_B^T)^{-1/2} M_A` would be unbiased; not searched for specifically.
2. On the project's finite-sum benchmark the table already removes the bias (paper saga_to_muon, Prop. comp (c)), so
   bias corrections matter for the stochastic (infinite-data or one-pass) regime, not for Part B.

## Part B. What a new finite-sum method must beat

### B.1 Published competitors

All rows: pages read on rendered images by this agent or its predecessor's sub-agent (spot-checked here: PROMISE p. 35,
Gower p. 15); "passes" as in each paper.

| method | source | benchmark, metric | reported gain vs SAGA/SVRG | tuning | extra cost | numpy, 1 day |
|---|---|---|---|---|---|---|
| SketchySVRG/SAGA/Katyusha (PROMISE) | Frangella, Rathore, Zhao, Udell, arXiv:2309.02014 (2023) | 17 ridge + 34 l2-logistic (LIBSVM/OpenML), `nu = 1e-2/n`; share of problems at suboptimality 1e-4 vs passes (budget 200) | Fig. 2 (ridge, rendered p. 35): PROMISE 0.65-0.88, tuned SAGA ~0.24, SVRG ~0.18, L-Katyusha ~0.35, SLBFGS ~0.47 at 200 passes. Fig. 3 (logistic): PROMISE ~0.9-1.0, SAGA ~0.53, SVRG ~0.47, SLBFGS ~0.88 | defaults: `b_g = 256`, `b_H = sqrt(n)`, `rho = 1e-3`, rank 10; step from an estimated preconditioned smoothness | SSN: `O(b_H^2 p + b_H^3)` per refresh, `O(b_H p)` per apply; Nystrom `O(b_H r p)`/`O(r p)` | yes |
| Hessian-averaged subsampled Newton | Na, Derezinski, Mahoney, arXiv:2204.09266 (2022) | synthetic logistic n = 1000, d = 100, iterations to `||x-x*||_H <= 1e-6` (Table 3, rendered p. 22) | no SAGA baseline; full gradient per iteration; 16-122 iterations vs BFGS 177-295 | sample size, weights, line search | `s d^2` + `d x d` solve | yes (small d) |
| SVRN | Derezinski, arXiv:2206.02702 (2022) | logistic, EMNIST/CIFAR-10 random features d = 500/1000 (Fig. 2, rendered p. 10) | 1e-7 in ~6-7 iterations (~13 passes); tuned SVRG stalls ~3e-3 | Hessian sample `4d`, unit step | full gradient per outer step + `d x d` factorization | yes for small d |
| SLBFGS | Moritz, Nishihara, Jordan, arXiv:1508.02087 (2015) | ridge Millionsong, SVM RCV1 (Figs. 1-3, rendered pp. 5-6) | same best rate as SVRG on Millionsong, but over 1.5 decades of steps; RCV1 log-error -7.5 vs -6 at 30 passes | step grid, `b`, `b_H = 10b-20b`, `L = 10`, `M = 10` | `b_H` HVPs every `L` steps; two-loop `O(M p)` | yes |
| Stochastic block BFGS | Gower, Goldfarb, Richtarik, arXiv:1603.09649 (2016) | 7 LIBSVM logistic, `lambda = 1/n` (Fig. 3, rendered p. 15) | HIGGS/SUSY 1e-15 in 10-15 passes vs SVRG ~1e-6 at 20; covtype 1e-3 vs ~2e-1; epsilon ~1e-5 vs 2e-1 | 20-value step grid for all methods; `|S| = sqrt(n)` | `q` sketched HVPs/iteration | yes (more code) |
| Katyusha | Allen-Zhu, arXiv:1603.05953 (2016) | ridge/lasso, 6 LIBSVM sets, 3 `lambda` each; objective gap vs passes (Fig. 1, rendered p. 22) | mnist ridge `lambda = 1e-6`: ~1e-12 at ~70 passes vs SVRG ~1e-8 at 100; rcv1 ~1e-8 vs ~1e-4.5 at 100 | `tau2 = 1/2` fixed, `tau1 = min{sqrt(n sigma/L), 1/2}`, step `1/(3 tau1 L)`; "equally, fairly, and automatically tuned" | one extra full gradient per epoch, 3 vectors | yes |
| L-Katyusha | Kovalev, Horvath, Richtarik, arXiv:1901.08689 (2019) | w8a, a9a, mushrooms, phishing, cod-rna, `mu` in 1e-3..1e-6 (Fig. 4, rendered p. 8) | ">= Katyusha"; at `mu = 1e-3` (well conditioned) L-SVRG is faster; at `mu <= 1e-5` the accelerated pair is orders of magnitude ahead | theory parameters, none tuned | as Katyusha, refresh w.p. `p` | yes |
| Point-SAGA | Defazio, arXiv:1602.02442 (2016) | covtype, australian, mushrooms, rcv1 (5/10/100 % subsets); suboptimality vs epochs (Fig. 1, rendered p. 8) | australian `mu = 1e-4`: ~4e-7 vs SAGA ~3e-3 at 30 epochs; mushrooms ~1e-13 vs ~1e-9; covtype full ~ SAGA | one step `gamma` (closed form from L, mu) | a prox of one `f_j` per step (closed form for LS; 1-D/K-D Newton for logistic/softmax) | yes |
| Catalyst (SAGA/MISO inside) | Lin, Mairal, Harchaoui, arXiv:1506.02186 (2015) | l2-logistic real-sim, rcv1, ocr, `mu/L in {0, 1e-3/n, 1e-1/n}` (Fig. 1, rendered p. 8) | "huge speed-up for MISO"; SAGA accelerated "less significant"; "SAGA without acceleration proves to be the best method on ocr" | `kappa = (1/2)(L-mu)/(n+1/2) - mu` for SAGA, inner accuracies `eps_k`, restarts | inner solves; no per-step extra | yes |
| Benchopt (benchmark paper) | Moreau et al., arXiv:2206.13424 (2022) | l2-logistic, 13 solvers, ijcnn1/madelon/news20/criteo, gap vs wall clock (Fig. 3, rendered p. 5) | no universal winner: Newton-CG (scikit-learn) wins madelon by orders of magnitude; SAG/SAGA win news20 raw and criteo; scaling changes the ranking | per package defaults | - | - |

### B.2 Measurements here (MNIST ridge softmax; full-batch references)

Script `/tmp/adam-study/L4/scripts2/mnist_fullbatch2.py` (outside the repository), data
`_scratch/neurips_review/repro/data/mnist.npz`, objective as `muon/experiments/exp_SVRG_mnist.py` (pixels/255, no
intercept, `lambda = 1e-4`, `W0 = 0`), gap `F - F_ref` with the project's `F_ref = 0.2672176806699085` (certified to
1.9e-11). **A pass = one full gradient (line-search evaluations included) or one full Hessian-vector product (a
subsampled HVP on `s` rows counts `s/n`).** One run each (deterministic except the subsamples), one BLAS thread, nice 19.

| method | passes to 1e-3 | 1e-4 | **1e-6** | 1e-8 | notes |
|---|---|---|---|---|---|
| L-BFGS (scipy L-BFGS-B, memory 10) | 121 | 182 | **304** | 427 | 800 iterations, 842 evaluations to the stop |
| Newton-CG, exact HVPs, forcing `min(0.5, sqrt(|g|)) |g|`, Armijo | 161 | 161 | **239** | 356 | 9 outer steps, 346 HVPs (1-116 CG steps per outer step) |
| Newton-CG, Hessian subsample `s = 1000` per outer step (untuned) | 75 | 97 | **177** | 277 | 61 outer steps; steps backtrack to 1/8 |
| Newton-CG, `s = 6000` | (pending) | | | | |
| for comparison (paper saga_to_muon, M8): SAGA / SAGA-Muon, `b = 128` | 14 / - | 27 / 14 | **58 / 23** | - | median of 5 seeds |

So the full-batch references need 4-13 times the passes of SAGA-Muon to 1e-6 on this instance: they are references,
not threats, in passes (wall clock not compared).

### B.3 Minimal fair baseline set for the project's benchmark (ranked by threat)

Benchmark: the six synthetic instances of `paper/paper_saga_to_muon.tex` Sec. 2.3 (relative squared distance 1e-6,
1e-9 where memory limits; tuned on 5 seeds, run on 10) and MNIST softmax (`b = 128`, gap 1e-6). Rule for fairness: the
same step grid ratio (`2^{1/4}` on the synthetic set; the MNIST grid of the paper) for every method, tuned on the same
seeds and budget, and passes counting every component gradient and HVP; factorizations reported separately.

1. **Preconditioned SAGA with a fixed data/Hessian preconditioner** (highest threat). (a) SAGA in the feature-covariance
   metric, `W <- W - eta (g_j(W) - alpha_j + alpha_bar) (Sigma_hat + rho I)^{-1}` (already in the project on the synthetic
   set; not yet on MNIST); (b) SketchySAGA (PROMISE): same update with `P = H_S + rho I`, `H_S` the Hessian of `b_H =
   sqrt(n)` (~245) rows refreshed once per pass (SSN/Woodbury; for softmax each row has rank `K-1`, so a 2205 x 7840
   factor). Grid: `eta` over the paper's ratio, `rho in {1e-4, 1e-3, 1e-2} x mean eigenvalue`. Extra cost: covariance
   `O(n d^2)` once plus `O(K d^2)` per step (about 1.5 minibatch gradients at `b = 128`); SSN `O(b_H (K-1) K d)` per apply
   (about 9 minibatch gradients). Expectation: PROMISE solves 2-4 times more problems than tuned SAGA at 200 passes;
   MNIST pixels are ill conditioned, so this is the method most likely to beat SAGA-Muon's 23 passes.
2. **SVRN / Hessian-averaged subsampled Newton** (full gradient each outer step, subsampled Hessian, CG). Grid: `s in
   {n/60, n/10}`, CG budget `{10, 30}`, unit step with Armijo. Extra: `s/n` pass per HVP. Expectation: superlinear in
   theory and ~13 passes to 1e-7 in SVRN's own runs at `d <= 1000`; here `p = 7840` and our untuned subsampled
   Newton-CG needs 177 passes, so medium threat unless well tuned.
3. **SLBFGS** (SVRG + stochastic L-BFGS, Moritz et al.): grid `eta` 2 decades, `b_H in {10b, 20b}`, `L = 10`, `M = 10`;
   extra `b_H/L` HVP rows per step. PROMISE finds it as good as PROMISE on logistic (0.88 solved) but erratic (diverges
   on SUSY). Medium threat.
4. **L-Katyusha** (or Katyusha; Point-SAGA for least squares, where the prox is closed form): `x = theta1 z + theta2 w
   + (1-theta1-theta2) y`, `g = grad f_i(x) - grad f_i(w) + grad f(w)`, `z+ = (eta sigma x + z - (eta/L) g)/(1 + eta sigma)`,
   `y+ = x + theta1 (z+ - z)`, `w+ = y` w.p. `p` (Kovalev et al. Alg. 2 [text]). Grid: theory values times
   `{1/4, 1/2, 1, 2, 4}` on `L`; `p = b/n`. Expectation: gains only when `R^2/mu >> n` (MNIST and the four
   conditioning-limited instances qualify, by `9n`-`50n` on the latter), but tuned SAGA often matches it (PROMISE: 0.35 vs
   0.24 ridge, 0.53 vs 0.53 logistic). Low-medium threat; also Catalyst-SAGA as the generic accelerator (expected weaker).
5. **Full-batch L-BFGS and Newton-CG**: references only (B.2: 304 and 239 passes to 1e-6 on MNIST).

Already in the project and to keep: SAGA, B-SAGA, MISO, SVRG/L-SVRG, importance sampling.

### B.4 Datasets used by these papers that need no large download

LIBSVM sets used above: a9a, w8a, mushrooms, phishing, cod-rna, ijcnn1, australian (Kovalev, Defazio, Benchopt);
covtype (d = 55, n = 581,012 per Gower et al.), gisette (5,001; 6,000), rcv1, real-sim (Catalyst, Moritz). Too large
here: HIGGS (n = 11e6), SUSY (3.5e6), epsilon (400,000 x 2,001), EMNIST/CIFAR random features. Multiclass candidates
for softmax beyond MNIST: covtype (7 classes); not checked further.

## C. Sources opened

| source | what was verified | how |
|---|---|---|
| arXiv:2409.20325 Bernstein-Newhouse | Eqs. 12-16, p. 1 quote | rendered p. 5, text |
| arXiv:2602.09314 Eschenhagen et al. | Sec. 2, Eqs. 9-10, Sec. 4.2-4.3 | rendered pp. 3, 7, 8 |
| arXiv:2609.36600 Jiang-Xiao | framework, Thm 3.4, Thm 4.1, Thm 5.1, App. B mention | rendered p. 23; text |
| arXiv:2605.20756 Nayak et al. | Thm 1, Thms 2-3 assumption, App. E.2 | rendered p. 9; text |
| arXiv:2309.06497 Shi et al. (Distributed Shampoo) | precondition_frequency, staleness, grafting | text |
| arXiv:2409.11321 SOAP; 1810.00143 AdaShift; 2411.02853 ADOPT | preconditioning frequency; decorrelation quotes | text |
| arXiv:2309.02014, 2204.09266, 2206.02702, 1508.02087, 1603.09649 | rows of B.1 | rendered (predecessor; p. 35 and p. 15 re-read here) |
| arXiv:1603.05953, 1901.08689, 1602.02442, 1506.02186, 2206.13424 | rows of B.1, update rules | rendered pp. 22, 8, 8, 8, 4-5; text for boxes |
| abstracts only | 2612.17944, 2612.21726, 2612.26282, 2612.12284, 2610.35209, 2602.11557, 2606.02365, 2601.14603, 2601.21750, 2608.05088, 2609.37787, 2610.31728, 2608.04607, 2503.20762 | API |

## D. Queries (arXiv API, abstract field, newest first; plus web search)

Muon AND bias AND noise; Muon AND stationary; orthogonalized AND momentum AND bias; "polar factor" AND stochastic;
"spectral descent" AND noise; Muon AND minibatch; Muon AND "fixed point"; Muon AND "limit point"; Shampoo AND bias AND
noise; "sign descent" AND median; Muon AND skew; Muon AND cumulant; "nuclear norm" AND median; orthogonalization AND
"noise floor"; Muon AND "third moment"; Shampoo AND stationary; Shampoo AND convergence AND stochastic; ASGO; "stale"
AND preconditioner; Adam AND "fixed point" AND noise; "self-normalized" AND Adam; whitening AND optimizer AND bias; Muon
AND bias AND "batch size"; "spectral descent" AND bias; "sign descent" AND bias AND noise; "orthogonalized momentum"
(40 newest); "polar decomposition" AND optimizer AND noise; "matrix sign" AND bias; Muon AND "effective batch". Web:
"Muon optimizer stationary bias skewed gradient noise third cumulant limit point minibatch 2026"; "Shampoo SOAP
preconditioner bias stochastic gradient noise fixed point does not converge to minimizer". Earlier project searches:
ledger (23 queries, 25 Nov 2026).

## E. Not opened or not verified

Gupta-Koren-Singer 2018 (Shampoo) and Morwani et al. arXiv:2406.17748 (downloaded, not read for this note); Jiang-Xiao
App. B example; Nayak et al. App. D; QNing (arXiv:1610.00960) and LiSSA (arXiv:1602.03943) rows (downloaded by the
predecessor, not read); SketchySGD (arXiv:2211.08597); data preconditioning (Yang et al.); the Dereich et al., Kar, Do
et al., Chen et al. statements are taken from the project's records.
