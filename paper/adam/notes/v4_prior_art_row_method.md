# Round seven: prior art of the row method "psa" (agent prior, 25 Dec 2026)

The method studied here visits one row at a time, in random permutations, and takes an implicit step on it (Point-SAGA).
Three rules replace tuning: (rule 1) the step is `c_T / Lbar`, where `Lbar` is the mean of the curvatures measured at the
rows; (rule 2) `c_T = T/4` grows with the pass number `T`; (rule 3) the visits per row follow a square-root law. This note
says what of it is already in print. No experiment was run and no result table of a paper was used.

Reading labels: **[r pN]** read on page N of the PDF, rendered as an image; **[t pN]** extracted text only; **[abs]** title
and abstract only; **[v3]** taken from `v3_prior_art_parts.md`. *Derived here* = a short hand computation of this note,
checked by nobody and not checked numerically. "Not found" always means: not found by the searches of Section 9. BibTeX
keys are those of `paper/adam/report/refs_v12.bib`, except [ax2002_05545], which is in
`adam/dev2/prior_art/refs_v3_parts.bib`.

## 0. Overview

**The mathematics of the method is published; its assembly without tuning was not found.** The main finding concerns
rule 2. Point-SAGA is a special case of the stochastic primal-dual hybrid gradient method (SPDHG), and SPDHG has had, since
2017, a variant whose primal step grows along the run, with a proof that the error of the table decreases like `1/T^2` for
smooth losses without strong convexity. This is the count written in the brief of the round, up to constants.

| point | verdict | the closest statement in print |
|---|---|---|
| (a) implicit table method with a growing step, no strong convexity needed | **already published in essence** (i.i.d. rows, known smoothness constant, error of the table only) | DA-SPDHG, Alg. 3 and Thm 5.1 [ax1706_04957], with "Point-SAGA is a special case of SPDHG", Cor. 4 of [ax1905_11535] |
| (b) step set by the measured mean curvature of the rows | **principle published for explicit methods**; with an implicit step: not found | AI-SARAH, Alg. 2 [ax2102_09700]; SAG with line search, Sec. 5 [ax1504_04406] |
| (c) square-root visits, fractional visits in permutations | **each piece published** (law and scheduler); their combination in a table method: not found | SPDHG, Example 5; Point-SAGA with `p_i ~ max(1, sqrt(L_i/(n mu)))`, Cor. C.4 of [ax2505_12409]; ACF, Alg. 3 [ax1401_3737] |
| (d) joint implicit step of a block; softmax step in O(K) | **already published** (both) | SNSPP, Alg. 3.1 [ax2204_00406]; SDNA [ax1502_02268]; softmax: [ax1612_03663] Prop. 15, [ax1803_08577] App. E.3 |
| (e) untuned table method against tuned Adam on softmax regression, reads and seconds | **not found for more than two classes**; close claims exist for two classes without a table | AI-SARAH [ax2102_09700]; SM-EM [ax2602_14280] |
| (f) implicit step inside an Adam-type method | per-row equation in Adam's metric with a table: **not found**; without a table: published [v3]. Not needed: psa is not an Adam-type method | [v3] Sec. 3; [ax2403_13704] |

Three consequences.

1. The count of the brief must be presented as a short direct proof, in our notation, of a known type of result, and must
   cite DA-SPDHG. It cannot be called a new rate.
2. What a theorem of this round could add, because it was not found: a bound on the objective (or on the averaged point) at
   the rate `1/T^2`; random permutations; probabilities that change along the run; the measured curvature in place of a
   known constant; a stop of the growth without knowing the strong convexity.
3. What seems to be ours is practical: an assembly that needs no tuning, and its measured comparison with Adam tuned for
   each problem. The report should put its weight there.

## 1. Closest papers

| paper | what it contains, exactly | what is different in psa |
|---|---|---|
| **Point-SAGA**, Defazio 2016 [ax1602_02442] | Alg. 1; step `sqrt((n-1)^2+4nL/mu)/(2Ln) - (1-1/n)/(2L)` [r p2]; non-smooth case with a constant step and the average, Thm 7 [r p6]; scalar Newton for the logistic step, App. A [r p10] | same iteration; our step grows, uses a measured curvature and needs no `mu` |
| **SPDHG**, Chambolle, Ehrhardt, Richtarik, Schonlieb [ax1706_04957] | Alg. 3 "DA-SPDHG": `tau_{k+1} = tau_k/theta_k`, `theta_k = (1+2 sig_k)^(-1/2)`, `sig_{k+1} = theta_k sig_k`; Thm 5.1 [r p10], proof [r p12]; optimal serial sampling, Example 5 [r p15] | known constants, i.i.d. draws; own step a little larger than the common step (Section 2) |
| **SDM**, Mishchenko, Richtarik [ax1905_11535] | Cor. 4 [r p21]: "Point-SAGA [18] is a special case of Stochastic Primal-Dual Hybrid Gradient [12]"; Thm 2 [r p7]: `1/t^2` with **decreasing** steps `2/(mu omega (a+t))`, strong convexity needed | our step increases |
| Condat, Richtarik 2024 [ax2405_19951] | Thm 1 [r p3]: Point-SAGA converges linearly for **every** constant step, if strongly convex and smooth; weight of the table `(1+2/(gamma(L+mu))) gamma^2` | the brief's weight `gamma^2 + 2 gamma/L` is this one at `mu = 0`; the step is constant there |
| **SMPM**, Condat, Gasanov, Richtarik 2025 [ax2505_12409] | Thm 4.1 [r p8]: `1/t^2`, decreasing steps, strong convexity; Cor. C.1 [r p26]: weights with probabilities; **Cor. C.4 [r p27]: Point-SAGA with own step `gamma/(n p_i)` and `p_i ~ max(1, sqrt(L_i/(n mu)))`** | constants known, step constant, i.i.d. |
| **Varag**, Lan, Li, Zhou [ax1905_12412] | Thm 1 [r p5]: **explicit** method, step `1/(3 L alpha_s)` with `alpha_s = 2/(s-s_0+4)`, thus proportional to the epoch number; Thm 2 [r p6]: the growth stops at the accelerated step, `mu` and `L` known | implicit step, table instead of a snapshot |
| Xie, Luo, Zhang [ax1908_08394] | Table 2 [r p4]: lower bounds for incremental proximal oracles, `n + sqrt(n L/eps)` in the smooth convex case | no method of this kind can beat the rate `1/T^2` in the worst case |
| **SAG with line search**, Schmidt et al. 2015 [ax1504_04406] | Sec. 5 [r p6]: a constant `L_i` per row estimated during the run and allowed to decrease; step `(1/L + 1/Lbar)/2`, `L` their maximum and `Lbar` their mean; half of the draws uniform, half `~ L_i`, among the rows already seen | explicit step; curvature found by line search, not read from the logits |
| **AI-SARAH**, Shi et al. 2021 [ax2102_09700] | Alg. 2 [r p4]: step = the smaller of a local one-step estimate and the inverse of a running mean of the curvatures measured on the drawn mini-batches; "requires no efforts of tuning"; compared with tuned Adam, two classes, passes and seconds [t p1] | explicit, recursive gradient, no table, step does not grow by design |
| **SAGA-BB**, Xie et al. 2022 [ax2205_02273] | Alg. 1, Sec. 2.2 [r p3]: SAGA whose step is refreshed every pass from the changes of each row's point and gradient; "almost tune-free" | explicit; a constant and a first step remain to be set |
| **ACF**, Glasmachers, Dogan [ax1401_3737] | Alg. 3 [r p14]: accumulate `a_i + n p_i/p_sum`, visit `floor(a_i)` times, keep the remainder, shuffle the list | the same scheduler; the preferences `p_i` there come from the observed progress |
| **SNSPP**, Milzarek, Schaipp, Ulbrich [ax2204_00406] | Alg. 3.1, eqs. (4.1)-(4.3) [r p7]: joint implicit step of a mini-batch with an SVRG correction, by a Newton method on a system of the size of the batch | table instead of a snapshot |

## 2. Point (a): the growing step

### 2.1 What is printed

DA-SPDHG solves `min_x sum_i phi_i(A_i x) + g(x)`. Hypotheses of Theorem 5.1 [r p10]: every conjugate `phi_i*` is strongly
convex with constant `mu_i > 0` (that is, `phi_i` is smooth); `sig_0 < min_i p_i/(2(1-p_i))`; a step condition that reads,
for one row at a time (Remark 6), `sig_0 <= min_i mu_i p_i^2/(tau_0 |A_i|^2 + 2 mu_i p_i (1-p_i))`; independent draws. No
strong convexity of `g` is assumed. Conclusion: the squared distance of the dual variables to their optimum is `O(1/K^2)`
after `K` steps. The dual variables are, up to the factor `1/n`, the gradients held in our table.

### 2.2 Why this is Point-SAGA with a growing step (derived here)

Take `A_i = I`, `phi_i = f_i/n`, `g = 0`, `p_i = 1/n`, `g_i = n y_i`, `gbar = mean g_i` and `rho_k = 1/(n sigma_k)`. One
step of Algorithm 3 is then

    x_{k+1} = v_k - tau_k gbar_k
    g_j+    = grad f_j(w),   w = prox of rho_k f_j at x_{k+1} + rho_k g_j
    v_{k+1} = x_{k+1} - tau_k (g_j+ - g_j)

When `rho_k = tau_k = gamma_k` this is one visit of psa with `v_i = 1` and `lam = 0`. In Algorithm 3 itself, with
`f_i` L-smooth (`mu_i = n/L`):

- `tau_k sig_k = c` is constant and `tau_{k+1}^2 = tau_k^2 + 2 c tau_k`: the step grows by about `c` per visit;
- `rho_k = tau_k/(n L c) - 2(1-1/n)/L`, and the step condition is `rho_0 >= tau_0`, that is
  `c <= (1/(nL)) / (1 + 2(1-1/n)/(L tau_0))`;
- so the growth is at most `1/L` per pass and approaches it when `L tau_0` is large. The brief finds the same slope;
- the proof's last display gives, in our variables,

      E mean_i |g_i^K - g_i*|^2 <= tau_K^(-2) ( |x_0 - x*|^2/n + tau_0^2 mean_i |g_i^0 - g_i*|^2 ).

  With `tau_K ~ T/L` this is the bound `L^2 Phi_0/(n T^2)` of the brief.

What differs: in DA-SPDHG the own step `rho_k` is larger than the common step `tau_k` once the growth has started; the
brief uses one step for both, and lets its increment itself rise from small values to `1/(nL)`. This is a refinement of the
first passes, not another rate.

### 2.3 Caution on the printed constant (derived here)

The statement of Theorem 5.1 prints the factor `2/K^2`. Its proof [r p12] ends with `(sig_K/sig_0)^2`, and
`1/sig_{k+1}^2 = 1/sig_k^2 + 2/sig_k`, so this factor behaves like `1/(1 + sig_0 K)^2`. The factor `1/sig_0^2`, which is
larger than `4(n-1)^2` for uniform draws, seems to be missing in the statement. We read version 2 of the preprint, not the
journal version. Cite the rate, and the last display of the proof for a constant; do not copy `2/K^2`.

### 2.4 Around it

- Without tuning to `mu`, but with a **constant** step: SPDHG converges linearly under metric subregularity [ax1911_00799,
  Thm 4.5, r p8]; the steps satisfy a strict inequality that leaves out the exact Point-SAGA coupling.
- Adaptive steps for SPDHG that may increase, with a convergence proof: A-SPDHG [ax2301_02511, v3].
- Proximal variance-reduced methods with constant steps, `O(1/k)` in the convex case: [ax2308_09310, t].
- Methods that remove the strong convexity by adding a small quadratic term: SPDC [ax1409_3257, t], RPDG [ax1507_02000, t].

**Verdict.** Growing step and `1/T^2` on the table: already published, for independent draws and a known `L`. "Step
proportional to the number of passes" is also in print for an explicit method (Varag). Not found: a bound on the objective or
the averaged point at the rate `1/T^2` for Point-SAGA with a growing step; the same with permutations; the measured
curvature in place of `L`; an automatic stop that does not use `mu`.

## 3. Point (b): the measured mean curvature

Setting a step from curvatures measured at the rows is published at least three times, each time (in the papers we found)
for explicit steps: SAG with line search (per-row constants, mean and maximum), AI-SARAH (running mean of measured curvatures, no tuning) and SAGA-BB
(measured from the table, once per pass). See Section 1 for what each one does. In SAG with line search the mean enters the
step because the draws are not uniform [r p6]. An implicit step has no such limit: Point-SAGA converges for every constant
step [ax2405_19951, Thm 1, strongly convex case]; this is our reading of why the mean alone can serve.
Related: BB-SVRG [ax1605_04131], almost tune-free variance reduction [ax1908_09345, t],
AdaVRAE and AdaVRAG [ax2201_12302, t], a general theory of adaptive variance reduction [ax2511_04569, t].

**Verdict.** The principle is published. Not found: its use in Point-SAGA, with the exact curvature of the row read from its
probabilities at the visit, as the unit of a growing step. No proof covers it, in print or here.

## 4. Point (c): the visits

**Square-root law.** Probabilities proportional to the square root of the smoothness constants are known since accelerated
coordinate descent [ax1512_09103, r p2 of the text, page 3 of the file]. They exist for SPDC mixed with the uniform law
[ax1409_3257, eq. (22), r p10], for SAGA [ax2002_05545, Cor. 6.1, v3] and for Point-SAGA itself, with a floor
[ax2505_12409, Cor. C.4, r p27].

**The exact form of rule 3 (derived here).** Example 5 of SPDHG [r p15] is `p_i = (1 + sqrt(1+k_i)) / (n + sum_j
sqrt(1+k_j))`. Rule 3 without its floor is `v_i = (1/(2T)) (1 + sqrt(1 + 4 T^2 L_i/Lbar))`: the same function with
`k_i = 4 T^2 L_i/Lbar`. Also, the step condition of Theorem 5.1, solved for `p_i` with a growth of `1/Lbar` per pass, gives
`n p_i = 1/(Lbar tau) + sqrt(1/(Lbar tau)^2 + L_i/Lbar)`: the form of rule 3, with a first term twice as large as ours.

**The older rule** `v_i = ceil(gamma L_i/2)`: replacing a function by `ceil(L_i/Lbar)` copies of itself inside each
permutation is in [ax2102_06704, eq. (12) and Thm 6, r p6], for a method without a table.

**Fractional visits**: the accumulated rounding followed by a shuffle is Algorithm 3 of ACF [ax1401_3737, r p14].

**Verdict.** Every piece is published. Not found: probabilities that follow a growing step, from the measured curvature, in
a table method with reshuffling. Adaptive sampling for L-SVRG and L-Katyusha exists [ax2201_13387, abs].

## 5. Point (d): blocks, and the softmax step

**Blocks.** SNSPP takes the joint implicit step of a mini-batch; its Newton matrix is a diagonal (block) part plus the small
Gram matrix of the batch [r p7]. SDNA maximises the dual exactly on a random block, with the principal submatrix of that
block [ax1502_02268, r p2 of the ICML version]. The dual of a mini-batch step with the batch Gram matrix is also in
[ax2101_02696, eq. (10), r p4]. SySCD groups consecutive rows in buckets for the cache, but treats them one by one
[ax1911_07722, t].

**Softmax step.** Lapin, Hein and Schiele reduce the exact update of one row, which is our implicit step seen in the dual,
to one scalar equation solved at a cost linear in the number of classes per iteration [ax1612_03663, Prop. 15 and eq. (14),
r p11]. Fagan and Iyengar do implicit SGD on a softmax problem with one scalar equation and Newton's method, `O(m)` per
iteration for `m` classes [ax1803_08577, App. E.3, r p21]. Our variant (Newton in `K` dimensions, matrix diagonal plus rank
one, inverted by the Sherman-Morrison formula) has the same cost. We found no page that writes it; it is elementary.

**Verdict.** Already published in all its parts. The vector code over blocks of rows is engineering.

## 6. Point (e): experiments against tuned Adam

| paper | what it claims | difference |
|---|---|---|
| AI-SARAH [ax2102_09700, t p1] | without tuning, competitive with SARAH, SVRG, Adam and SGD with momentum, all fine-tuned; passes and seconds | two classes, no table |
| SM-EM [ax2602_14280, abs] | no learning rate; "up to 13x lower final loss than Adam tuned by learning-rate grid search", synthetic logistic regression | two classes, full-batch method with a matrix |
| PROMISE [ax2309_02014, abs] | default values "outperform or match popular tuned stochastic gradient optimizers" | matrix preconditioner |
| Adaptive variance reduction [ax2511_04569, t] | parameter-free variants, one of SAGA; Adam with a tuned rate among the baselines | two classes, no seconds |
| Empirical study of SAG [ax2310_12771, abs] | SAG against usual optimizers on small problems | not a comparison without tuning |

The result tables of these papers were not used. **Verdict.** Not found: an untuned table method against Adam tuned per
problem, on softmax regression with more than two classes, in reads and in seconds. The first two rows forbid any sentence
of the kind "first untuned method that beats tuned Adam".

## 7. Point (f), and the averaged point

Implicit SGD with the diagonal of RMSProp, an implicit direction given to Adam, and SPDHG in a fixed matrix metric are in
print [v3, Sec. 3]. A paper reads Adam itself as an implicit-explicit Euler scheme of a differential equation
[ax2403_13704, abs]; this is not an implicit equation per row. psa has no second moment and no metric: **it is not an
Adam-type method** and must not be called one.

The returned average is the polynomial-decay average of Shamir and Zhang [ax1212_1824, eq. (10) and Thm 4, r p8] with their
`eta = 2`, up to a shift of one in the index; the cap `1/(0.3 n)` turns it into an exponential average.

## 8. Sentences for the report

### May be used

1. "The method is Point-SAGA (Defazio, 2016), which is itself a special case of the stochastic primal-dual hybrid gradient
   method, SPDHG (Mishchenko and Richtarik, 2019, Corollary 4)."
2. "Letting the step grow in proportion to the passes is the dual acceleration of SPDHG (Chambolle et al., 2017,
   Algorithm 3). Their Theorem 5.1 shows that the squared error of the table decreases like `1/T^2` for smooth losses, a
   known smoothness constant and independent draws, without strong convexity. We give a short direct proof in our notation."
3. "The theorem does not cover the method as we run it: permutations, a measured curvature and an averaged point."
4. "The number of visits has the form of the optimal sampling of Chambolle et al. (Example 5), a square-root law also known
   for Point-SAGA (Condat et al., 2025, Corollary C.4). We use the measured curvature in place of a constant, and the
   scheduler of Glasmachers and Dogan (2014, Algorithm 3)."
5. "Setting the step from curvatures measured at the rows follows SAG with line search (Schmidt et al., 2015) and AI-SARAH
   (Shi et al., 2021), which take explicit steps."
6. "The implicit step on the softmax loss costs O(K) per iteration, as in Lapin et al. (2016) and Fagan and Iyengar (2018);
   joint steps on blocks of rows are in SDNA (Qu et al., 2015) and SNSPP (Milzarek et al., 2022)."
7. "In our searches of 25 December 2026 we did not find a published comparison of an untuned table method with Adam tuned
   for each problem on softmax regression with more than two classes, in reads and in seconds."

### May not be used

- "a new accelerated rate", "the first Point-SAGA with a growing step", "the first acceleration of a table method without
  strong convexity";
- "a new sampling rule", "new optimal visits", "a new implicit softmax step", "the first block implicit step";
- "the first method without tuning that beats a tuned Adam";
- "proved" for the method as it is run; "without any bound" about the theorem, which uses `L`;
- "Theorem 5.1 gives `2/K^2`" without the caution of Section 2.3;
- "an Adam-type method", or "Adam with implicit steps", about psa.

## 9. Searches and limits

All searches were made on 25 Dec 2026, between about 16:20 and 16:45.

- **arXiv API** (titles and abstracts), with the number of papers returned: "Point-SAGA" (5); "stochastic proximal point" +
  "variance reduction" (6); "stochastic primal-dual hybrid gradient" (9); "finite-sum" + "without knowledge" + "strong
  convexity" (0); "variance reduction" + "unknown strong convexity" (0); "incremental proximal" + "increasing" + "step" (0);
  "finite-sum" + "proximal" + "increasing step" (0); "SAGA" + "adaptive step" (0); "variance reduction" + "parameter-free" +
  "convex" (2); "primal-dual" + "coordinate" + "linesearch" (1); "SAGA" + "Adam" (2); "implicit" + "Adam" + "proximal
  point" (0); "variance reduction" + "adaptive" + "strong convexity" + "finite-sum" (1); "softmax" + "proximal operator"
  (1); two searches of exact titles.
- **SciSpace**: 7 searches (growing steps in Point-SAGA; multi-proximal method; steps from measured smoothness; softmax
  proximal step; tune-free variance reduction against tuned Adam; block dual updates; implicit steps in Adam).
- **Web**: 13 searches on the same subjects, with the names of the methods above.
- About 40 papers downloaded; about 20 read on rendered pages for the statement cited, about 12 searched in the extracted
  text, about 8 known by their abstract only. Ten were downloaded and not opened.

Limits. (1) The derivations of Sections 2.2, 2.3 and 4 were made by hand and reviewed by nobody; a numerical check of the
identity of Section 2.2 on a small problem is easy and should be done before the report uses it. (2) We read preprints, not
journal versions. (3) The searches cover titles and abstracts; a growing step hidden in the experiments of a paper would be
missed. (4) Statements labelled [t] or [abs] may support a mention, not a formula. (5) The theses on SPDHG and the software
documentation of table methods were not searched.
