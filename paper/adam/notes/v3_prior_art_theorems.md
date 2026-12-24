# Third round: prior art of the two theorems, T7 and T8 (24 Dec 2026)

No computation was made. Reading labels: **[r pN]** statement read on page N of the PDF, rendered as an image; **[t pN]** or
**[t]** extracted text only; **[abs]** abstract only; **[note X]** read by an earlier agent, recorded in note X, not reopened.
"Not found" means: not found by the searches of Section 7. "Derived here" marks a step of this note that no source states.
No proof of a cited paper was checked line by line. Keys in brackets: `adam/dev2/prior_art/refs_v3_theorems.bib`; keys
marked (v3) are in `refs_v3.bib`, keys marked (parts) in `refs_v3_parts.bib`.

## 0. Overview
**Question.** Four statements of the notes T7 and T8 are candidates for the report. Which are already in print?

**Answer.**

| statement | verdict | closest source |
|---|---|---|
| T7, exact factor `q(ch) = 1 - 2xF(x)` per pass | **not found** | SDE with delay for SVRG [ax1810_02565]; constant factor per pass for SAG [ax1202_6258], Finito [ax1407_2710] |
| T7, a fresh order is stable at every fixed step per pass, for many blocks | **not found for permutations**; the analogue for independent draws follows from known theorems | [ax1202_6258] Prop. 2; SAGA's step `1/(3L)` |
| T7, a repeated order needs a step of order `1/(nL)` | **known as an observation** since 2013-2014; our thresholds were not found | [ax1309_2388] (v3) p. 8; [ax1407_2710] Sec. 3 |
| T7, linear rate for every order, `O(kappa)` passes | **known** for IAG, and in substance for SAGA | [ax2602_05304] Thm 4.1 |
| T8, floor (a): limsup at least `(1-beta1)/(2(1+beta1)) (mu/L) lr` | **known in special cases** (one-dimensional or diagonal quadratics) | [ax2608_20638] Thms 3.2, 3.4 |
| T8, floor (b): convergence only from a null set | **known** (Nov 2026 preprint), with nearly the same proof | [paiva2026period] Thms 13, 15 |
| T8, floor with a SAGA table | **not found** | [ax2407_08100] needs a noise that does not vanish |
| T8, global linear convergence with the curvature moment | **variant** of known arguments; the version with a fixed first moment was not found | [ax2206_00285] Thm 2; [jia2024inexact]; [ax1506_02081] |

**Three corrections are needed before the report is written.**

1. **T8 (b) cannot be presented as ours.** Paiva (Zenodo, 15 Nov 2026) proves it for every C2 loss near every non-degenerate
   critical point. T8's sentence "the null set [was] not found" is out of date.
2. **T7's sentence "I did not find an O(kappa) statement for cyclic SAGA" is out of date.** Zhu, Heath and Mitra (Feb 2026) prove
   `O(kappa)` passes for IAG in any order, by a proof that treats SAG and SAGA as well.
3. **The need for a fresh order must be credited** to Defazio, Caetano and Domke (2014) and to Schmidt, Le Roux and Bach.

**What stays a candidate:** the closed form with Dawson's integral, and the lower bound of the floor in its general form
(all `beta1, beta2`, all strongly convex smooth functions, all starts), with its version for a table.

## 1. T7: the exact factor per pass
**Ours** (Theorem "limit of many blocks"). Quadratic rows, visit weight, fresh uniform permutation per pass, step `c/N` per
update, N blocks. As N grows the path follows an integro-differential equation, and a direction of curvature h is
multiplied per pass by `q(ch) = 1 - 2xF(x)`, `x = sqrt(ch/2)`, F Dawson's integral; `|q| < 1` for every `c > 0`.

### 1.1 Continuous-time models of variance reduction exist, with a different content
**Orvieto and Lucchi, NeurIPS 2019** [ax1810_02565] [r p6; p3 in text]. SVRG is modelled by a stochastic equation *with delay*:

    dX(t) = -psi(t) grad f(X(t)) dt + psi(t) sqrt(h/b(t)) sigma_VR(X(t), X(t - xi(t))) dB(t).      (VR-PGF)

Theorem 4 (sawtooth delay xi, period T, restricted secant inequality with constant mu, `psi = b = 1`, end point of each
period drawn uniformly in the period):

    E|X(jT) - x*|^2 = ( (2 h L^2 T + 1) / (T (mu - 2 h L^2)) )^j |x0 - x*|^2.

It is printed with "=", but it comes from a Lyapunov bound with worst-case constants. Exact differences with ours:
- the delay is in the *noise* only; the drift is the true gradient. In ours the noise vanishes in the limit and the
  delay is in the *drift*, where it is the bias of the permutation;
- snapshot and independent draws, not a table and a permutation;
- a bound on a class of functions, not the multiplier of each direction of curvature.

**Zhang, Tian, Ding, June 2026** [ax2606_22044] [r p4]: "degenerate stochastic delay modified equation" for SVRG,
`dY = -grad F(Y) dt + (eta sigma(Y_t, Y_snapshot))^(1/2) dW` (2.9), weak approximation of order 1. Again true gradient in the drift. No rate per pass.

**Perko, Dec 2025** [ax2512_04703] [abs]: continuous-time model of SGD *without replacement*, a Young equation driven by an "epoched
Brownian motion"; almost sure rates for decreasing steps. No table, no variance reduction.

**Yu, Chen, Poor** [ax2406_11159] [r p9]: SGD with a constant staleness tau on `v x^2/2` as a delay equation, with characteristic equation
`lambda exp(lambda tau) = -v`; convergence if `tau < pi/(2 eta v)`, divergence above. It is the closest use of a characteristic
equation, for a constant delay and no finite-sum structure.

### 1.2 A constant factor per pass when the data are many is an old result
- **SAG** [ax1202_6258] [r p6], Proposition 2: if `n >= 8L/mu`, with the step `1/(2 n mu)`, for `k >= n`,
  `E[g(x^k) - g(x*)] <= C (1 - 1/(8n))^k`. "Each pass through the data reduces the excess cost by a constant multiplicative
  factor that is independent of the problem": `exp(-1/8)`. The step is a *fixed step per pass*, `c = 1/(2 mu)`, as in our limit.
- **Finito** [ax1407_2710] [r p2], Theorem 1: under the "big data condition" `n >= 2L/s`, factor `1 - 1/(2n)` per update, "on a per epoch
  basis ... exp(-1/2) = 0.606".
- Both are upper bounds, in expectation, for *independent* draws; neither is an exact factor as a function of the step.
- **RR-SVRG** (Malinovsky et al.) [ax2104_09342 (v3)] [note T7]: under reshuffling, `kappa log(1/eps)` passes when `n` exceeds the order of kappa, with
  steps `O(1/(Ln))`. The rate still contains kappa: the step per pass stays below `1/L`.
- **SVRN** (Derezinski) [ax2206_02702 (v3)] [abs; note T7]: with a Newton metric and large batches the factor per pass is of order `kappa/n` up to logarithms: it tends to 0.

**Wording.** "A rate per pass that does not depend on the condition number when N is large" is **not** new. The exact
curve for a permuted table is what was not found. Also, our own limit for independent draws is `exp(-ch)`, smaller than `|q(ch)|` for large ch (at
`ch = 4`: 4 nats against 1.27). So the limit theorem does not say that the visit weight beats independent draws at every step.

### 1.3 Exact dynamics in high dimension, and Dawson's integral
The exact analyses of Paquette and co-authors ("homogenized SGD", Volterra equation) came up only for SGD, with or without momentum (search
results; no paper opened); no version for SVRG, SAGA or a permutation. No use of Dawson's integral or of the error function in a finite-sum
rate was found, by one web search, one index search and one arXiv query on abstracts. A formula inside a paper would escape these.

**Verdict (1): not found.** The closest objects are a delay model with the delay elsewhere, and constant upper bounds. None implies the formula.

## 2. T7: a fresh order against a repeated order
### 2.1 The repeated order: known in words and in experiments

- **Schmidt, Le Roux, Bach** [ax1309_2388 (v3)] [r p8]: "We have observed in practice that the IAG method with a step size of
  alpha_k = 1/(16L) may diverge. While the step-size needed for convergence of the IAG iterations is not precisely characterized, we have
  observed that it requires a step-size of approximately 1/nL in order to converge." (IAG is SAG with a cyclic order.)
- **Defazio, Caetano, Domke** [ax1407_2710] [r p3], Section 3 "Randomness is key": "Neither method works in practice when the same ordering is
  used each pass ... The technique of pre-permuting the data, then doing in order passes after that, also does not work. ...
  Reducing the step size alpha by a much larger amount, namely by a factor of n, does allow for non-randomized orderings to be used."

This is the message of our Proposition "same order". A threshold was not found. Ours are 19.3 (visit weight, numerical, N = 512)
and 17.70 (weight one, characteristic equation, derived).

*Derived here, not in a source:* for IAG on identical rows the same formal limit is `w'(t) = -theta * integral of w over [t-1, t]`. With
`w = exp(i omega t)` this gives `omega^2 = theta (1 - exp(-i omega))`, so `omega = pi` and `theta = pi^2/2 = 4.93`. That agrees in order with "approximately
1/nL". It has not been checked by anyone else.

**Constant delay.** Arjevani, Shamir, Srebro [ax1806_10188] [r pp7-8]: exact analysis of gradient descent with a constant delay tau on quadratics,
steps up to `1/(20 mu (tau+1))` (their mu is the smoothness), and a lower bound for delayed methods (Thm 3). Not a cyclic table.

### 2.2 The fresh order
- Finito, same page [r p3]: re-permuting after each pass "does not give any speedup with SAG, however it works spectacularly well with Finito.
  We see speedups of up to a factor of two ... we have no theory to support this case". Our limit theorem is a theory of that kind, for
  another estimator and for quadratics.
- **For independent draws the corollary is immediate from known theorems** (derived here): SAGA converges linearly for a step `1/(3L)` per
  update [note T7], so a fixed step per pass c is covered as soon as `N >= 3cL`. SAG's Proposition 2 says the same for `c = 1/(2 mu)`.
- For permutations the published steps are `O(1/(Ln))` per update or smaller [note T7: Ying et al., Park-Ryu, Malinovsky et al., Huang et al.]. No
  statement for every fixed step per pass was found.

**Verdict (2):** the instability of the repeated order is a **variant of a known result** (observation known, thresholds not found). The stability of fresh
permutations at every fixed step per pass is **not found**. It must be stated with its limits: quadratics, `N >= N0(c)`, N0 not explicit.

### 2.3 By-product: Theorem "worst case over the orders" has a close published relative
**Zhu, Heath, Mitra, Feb 2026** [ax2602_05304] [r pp5, 7-9]. Theorem 4.1: each `f_i` L-smooth, f mu-strongly convex, IAG in *any* deterministic order such
that every component is sampled at least once in every tau iterations; with `alpha = 1/(16 L tau)`,

    f(x_K) - f(x*) <= 6 L B^2 (1 - 1/(64 tau kappa))^K   for all K > tau.

Theorem 3.9 is the same bound for SAG and SAGA with independent draws, with high probability. Lemma 3.3 bounds the gradient error for both on the event
"all delays are at most tau". So the bound should hold for SAGA in any order with bounded delays (derived here; the paper states the deterministic
case for IAG only). With `tau` about `2N`: `O(kappa)` passes, the order of our theorem.

What T7 adds: the visit weight, blocks with a block constant, a metric that may change at every update, Adam's first moment, the empty table
(error inside the logarithm), better constants (step `1/(2 L_B S)` with a constant metric). What it does not add: the order `O(kappa)` for every order of the rows.

## 3. T8: the floor of Adam with exact gradients
**Ours.** `eps = 0`, constant lr, F mu-strongly convex with L-Lipschitz gradient, any `beta1, beta2` in [0,1). (a) Either `w_t -> w*` or
`limsup |w_t - w*| >= a = (1-beta1)/(2(1+beta1)) (mu/L) lr`. (b) The first case has Lebesgue measure zero.

### 3.1 Part (b) is published
**Paiva, "The Period-Two Orbit of Adam: From Exact Stability to Chaos"**, Zenodo, version 2, 15 Nov 2026, preprint, no sign of peer review
[paiva2026period] [r pp9-10, 15; proof p11 in text]. Theorem 15, quoted:

> Let f : R^n -> R be C^2 with a locally Lipschitz Hessian, and run coordinate-wise Adam (2) with eps = 0, beta1 in [0,1), beta2 in (0,1) and any
> deterministic step-size sequence satisfying 0 < eta_min <= eta_t <= eta_max < infinity, from states (w_0, m_{-1}, v_{-1}) with v_{-1} in (0,infinity)^n [...].
> Let w* be a non-degenerate critical point of f [...]; minimizers with positive-definite Hessian are included. Then the set of initial states from which
> w_t -> w* has Lebesgue measure zero in R^{3n} (or R^{2n} when beta1 = 0).

- The proof is ours in outline: two orbits that share all but one block of the state separate by a factor 2 per step, so each fibre holds at most one
  convergent start; then Fubini, then preimages by a local diffeomorphism.
- Bias correction at `eps = 0` is a bounded deterministic step sequence, so it is covered (derived here).
- Ours is wider in one respect: no second derivative is needed, only strong convexity and a Lipschitz gradient. We also state the superlinear decrease on
  the exceptional orbits. Theirs is wider in the others: any non-degenerate critical point (saddles included), no convexity.
- Remark 14 there also reports the apparent convergence: `|w_t|` "falls to 10^-120 and returns" at (0.3, 0.999). Our overview's correction ("the floor
  is a limsup") is therefore also in print. The same remark says: "The theorem says nothing about how close to the minimizer a typical trajectory
  comes". Proposition 21 gives *upper* bounds: `limsup |w_t - w*| <= C_max lr/(1 - theta_0)` in dimension one, `beta1 < sqrt(beta2)`. **No lower bound was found there.**

### 3.2 Part (a): known in special cases
**The cycle.** Bock and Weiss [ax2210_02070] [r p7; eq. (4) in note T8]: 2-cycle of amplitude `lr (1-beta1)/(2(1+beta1))` on `c w^2/2`. Theorem 2: "there exist solutions that
converge to the 2-limit-cycles ...; so the algorithm does not converge globally". It speaks of *some* starts.

**Fong and Yang, "Adam at the Edge of Stability"**, version 2, 1 Oct 2026 [ax2608_20638] [r pp5-7]. This is the nearest miss. With `c = (1-beta1)/(1+beta1)` and
`w_t = c lr lambda/(sqrt(v_t) + eps)` in dimension one:
- Theorem 3.2 (`beta1 = 0`, rank-one quadratic, `x_t != 0` for all t, `c lr lambda/eps > 2`): "for RMSProp, we always have liminf w_t <= 2 <= limsup w_t".
- Theorem 3.4 (diagonal quadratic, `eps > 0`, `beta1^2 < beta2`, existence of a "potential", which they prove at (0.9, 0.999)): "every trajectory with limsup |x_t| > 0 has
  liminf W_act,t <= 2", W_act being a weighted mean of the `w_{i,t}`.

*Derived here.* `w_t <= 2 + delta` infinitely often means `sqrt(v_t) >= c lr lambda/(2+delta) - eps` infinitely often, and v is an average of past squared gradients. Hence

    limsup |x_t| >= (c/2) lr - eps/lambda .

For `eps -> 0` this is our constant with `mu = L`. So for one-dimensional quadratics with `beta1 = 0`, and for diagonal quadratics at the default parameters, the floor is a two-line corollary of
their theorems. They state it for the curvature, not for the distance. On diagonal quadratics it has no factor `mu/L`. Ours can lose it too: apply the
theorem coordinate by coordinate.

**What was not found:** the bound for functions that are not quadratic, for every pair (`beta1 >= sqrt(beta2)` included), for `eps = 0` and every start, by an argument of a few lines.

### 3.3 Other neighbours
- **Dereich, Graeber, Jentzen** [ax2407_08100] (v2, 29 Nov 2026) [r p4], Theorem 1.2: on `E|theta - X|^2`, i.i.d. data, `eps > 0`, `limsup gamma_n^2/J_n > 0` (J the batch size) and
  `Trace Cov(X) > 0`: `inf over random points of limsup E|Theta_n - point|^2 > 0`. The cause is the noise of the minibatch, and the constant is not explicit. With exact gradients the covariance
  is zero and the theorem is empty. It does not apply to a table either, whose noise vanishes at the solution. It is the reference for *noisy* Adam at a constant step.
- **Loh, Mireles-James, Tao, Xu** [ax2610_30078] [r pp8, 12]: RMSProp, `eps > 0`, positive-definite quadratic: globally stable up to `h* = 2 eps/L`, "Lyapunov unstable" above (Thm 4.5), trapping region with
  `limsup |x_j| <= const h` (Thm 4.10). Upper bounds of order lr; instability, but no lower bound on the limsup.
- **Dimitrieski et al.** [ax2603_15823] [r p2], Theorem 1: RMSProp with `eps > 0` and `lr < 2 eps/L` is *globally* asymptotically stable on strongly convex smooth functions. No conflict with ours (`eps = 0`), but **the report must say "eps = 0" each
  time it states the floor**, because with `eps > 0` the opposite is a theorem.
- **Toint** [ax2308_00720] [t pp1-3]: deterministic Adam diverges on a one-dimensional *non-convex* function, for every `beta1, beta2`.
- **Sign descent**: Li et al. [ax2109_01806] [t], Example 1: a 2-cycle of amplitude `lr/2` on `x1^2 + x2^2`, one start. No general lower bound was found for sign or normalized descent.
- **Bai et al.** [ax2506_04805] [t]: five stages of Adam on a one-dimensional quadratic, with the spike after apparent convergence. To cite next to our numerical remark.

**Verdict (3):** (a) known in a special case; (b) known; the version with a table (almost sure dichotomy, Theorem "the same with a table") not found.

## 4. T8: global linear convergence with the curvature second moment
**Ours.** First moment with any fixed `beta1 < 1`, any metrics with `p_- I <= P_t <= p_+ I`, table estimator with delays at most A, constant step below an explicit bound: linear convergence for *every realization*.

| source | variance reduction | metric | first moment | conclusion |
|---|---|---|---|---|
| Sadiev et al., Scaled SARAH [ax2206_00285] Thm 2 [r pp6-8] | SARAH/PAGE, also L-SVRG | **exponential average of Hutchinson estimates of diag(Hessian)**, floored: `alpha I <= D <= Gamma I` | none | linear under smoothness + PL, iteration count in expectation |
| Moritz et al. [ax1508_02087] Thm 7 [r pp3-4] | SVRG | stochastic L-BFGS, `gamma I <= H <= Gamma I` | none | linear in expectation |
| Gurbuzbalaban et al. [ax1506_02081] Thm 3.3 [r p8], Sec. 4 [r pp10-11, 15] | IAG, delays at most K | identity | heavy ball, `beta <= b gamma^p`, `p >= 1/2`, proof sketched | linear, **deterministic, every order** |
| Zhu et al. [ax2602_05304] Thm 4.1 [r p8] | IAG (SAG, SAGA) | identity | none | same, step `1/(16 L tau)` |
| Wai et al., CIAG, A-CIAG [ax1710_08936 (parts)] Thm 1, [ax1806_00125 (parts)] Thm 2 [t] | table of gradients and Hessians | identity | Nesterov (A-CIAG) | linear, every order, step bound depends on the start |
| Jia, Hou, Shi, Yue [jia2024inexact] [abs] | proximal IAG (delays) | **moving scaling matrices, uniformly positive definite and bounded** | none in the abstract | global convergence, rate under the Kurdyka-Lojasiewicz property |
| PROMISE Thm 18 [ax2309_02014 (v3)] [r p28]; SAPPHIRE Thm 4.1 [ax2501_15941 (v3)] [r p12] | SVRG | subsampled Newton, exponent 1 | none | linear in expectation, rate by quadratic regularity |
| Zhang et al., OSGM-SVRG [ax2609_11751] Thm 4.8 [r p11] | SVRG | learned matrix step `>= alpha I` | only with a *scalar* step, `beta <= 1/kappa^2` | linear in expectation |

- The key property ("the metric stays between two positive constants") is that of Sadiev, Moritz and Jia et al.; credit it. The treatment
  of delays is that of Gurbuzbalaban et al., as T8 already says; their momentum must shrink with the step, ours is any fixed `beta1 < 1`.
- **Jia et al. already combine delayed gradients with a moving bounded metric, without randomness.** Strong convexity is usually the case of the KL property that gives a linear rate, so
  their theorem may contain ours at `beta1 = 0`. Only the abstract was read: treat that case as known until the paper is opened.
- Not found: the same with a fixed first moment `beta1 < 1` and an explicit step. **It is a combination of known arguments.** T7's theorem "worst case over the orders" also covers a
  moving metric and a first moment; the report should not present the two as separate discoveries.
- **IVON-PoCoMo and VON**: a text search of the IVON-PoCoMo paper [ax2512_01930 (v3)] [t] finds theorems on the *equivalence* with SVRG, none on convergence. Searches for a rate of VON found nothing.
- **SOAP**: two analyses exist, Li and Lin [ax2604_21616] [abs] and Sun, Li, Lin [ax2609_24522] [abs]. Their abstracts announce a convergence rate for stochastic gradients; neither mentions variance reduction or
  a linear rate. **Sophia**: its analysis was not opened, so nothing is claimed about it.

**Verdict (4): variant of a known result.**

## 5. Sentences for the report
**Allowed.**
1. "On quadratics, with the visit weight and a fresh permutation per pass, as the number of blocks grows, the error along a direction of curvature h is multiplied per pass by `1 - 2xF(x)`, with F Dawson's integral. We did not find this formula, nor another exact factor per pass for a
   permuted variance-reduced method, in the literature. Continuous-time models of SVRG exist (Orvieto and Lucchi), and constant factors per pass for large n are known as upper bounds (Le Roux et al.; Defazio et al.)."
2. "That a table method needs a new order at each pass, or a step n times smaller, was observed by Schmidt et al. and by Defazio et al.; we add a threshold in a simple case, and a proof that on quadratics fresh permutations
   converge at any fixed step per pass once the number of blocks is large enough."
3. "Linear convergence in `O(kappa)` passes for every order is known for the aggregated gradient (Zhu et al. 2026); we extend it to the visit weight, to a moving metric and to a first moment."
4. "With `eps = 0`, Adam converges to a non-degenerate minimizer only from a null set of starts (Paiva 2026; we give an independent proof). We add a quantitative floor: otherwise the limsup of the distance is at least
   `(1-beta1)/(2(1+beta1)) (mu/L) lr`. For one-dimensional quadratics without momentum, in the limit `eps -> 0`, this can be derived from a theorem of Fong and Yang (2026)."
5. "With a second moment made of curvature the metric stays between two positive constants, and the known arguments for scaled variance reduction and for delayed gradients give linear convergence at a constant step; we write them with a fixed first moment, for every realization."

**Not allowed.** "First proof that Adam does not converge at a constant learning rate"; "new: convergence only from a null set"; "first rate independent of the condition number"; "we discover that the order must be
fresh"; "Adam has a floor" without `eps = 0`; "first linear convergence of a variance-reduced method with a curvature average"; "first O(kappa) rate for every order".

"Independent proof" (sentence 4) is for the orchestrator to confirm: this note knows only the dates (Paiva 15 November, T8 24 December).

## 6. What a referee may still find
- Not opened: Ma, Wu, E (2022) on oscillations of RMSProp and Adam; Bock's dissertation (2024); Sayed's chapter on variance reduction under reshuffling.
- Blatt, Hero, Gauchman, the IAG paper [blatt2007convergent] [abs]: its abstract announces "a global linear rate of convergence" in the quadratic case, with a constant step. A stability limit may be there. **Full text not reached.** It is the first thing to check for question (2).
- The full text of Jia et al. (publisher access): its rate and its step condition decide what is left of question (4).
- The delay-equation literature in control theory, where thresholds such as `pi/2` and `pi^2/2` are classical.

## 7. Searches
arXiv API, abstract fields, 24 Dec, 20:16 to 21:10 (requests refused at first were repeated until answered).
- **No result at all:** SAGA + "stochastic differential equation"; SAGA + "without replacement"; "variance reduction" + "delay differential"; "variance-reduced" + "continuous-time" + "stochastic gradient"; homogenized + SGD + SVRG;
  "stochastic average gradient" + ODE; cyclic + "stochastic average gradient"; "random reshuffling" + quadratic + exact; Dawson + "gradient descent"; "variance-reduced" + "without-replacement" + "condition number"; RMSProp + "limit cycle"; Adam + deterministic + counterexample;
  Adam + stationary + "constant step size"; Adam + "linear convergence" + "variance reduction"; "normalized gradient descent" + "constant step size" + oscillat(e); "adaptive gradient" + "dynamical system" + bifurcation; "scale-invariant" + "constant learning rate" + "cannot converge";
  "variable metric" + "incremental aggregated gradient"; delayed + preconditioned + aggregated + "linear convergence"; momentum + SAGA + "linear convergence"; "incremental quasi-Newton" + global; Hutchinson + "variance reduction" (two forms).
- **Results, but none that answers a question:** SAGA + "random reshuffling" and SAGA + cyclic (Ying et al., Park-Ryu, both already in T7); preconditioned + SVRG or SAGA (PROMISE, SAPPHIRE); Adam + "lower bound" + "strongly convex"; shuffling + "continuous-time" (Perko's thesis); SOAP + convergence.
- OpenAlex, about 25 queries: found Paiva, Zhang-Tian-Ding, Loh et al.; nothing on Dawson's integral, on a Volterra equation for variance reduction, or on cyclic instability.
- About 20 web searches on the same points. Semantic Scholar and OpenReview were not queried. No other agent has reviewed this note.
