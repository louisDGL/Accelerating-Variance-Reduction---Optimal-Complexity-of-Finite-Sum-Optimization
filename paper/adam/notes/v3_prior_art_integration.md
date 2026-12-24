# Prior art of the parts of the merged method, and corrections of T7 and T8 (24 Dec 2026, late evening)

No computation was made. This note continues `v3_prior_art.md` (estimator, second moment, gate), `v3_prior_art_parts.md`
(second-order table, visit period, implicit residual) and `v3_prior_art_theorems.md` (T7, T8); it repeats them only where a
sentence of the report depends on it. The code read is `adam/dev2/integration/_ig4.py` (engine F) and `sd_lean.py` (engine L), as they
were at 22:00; the integrators may have changed them since.

Reading labels: **[r pN]** page N of the PDF, rendered as an image and read tonight; **[t pN]** extracted text only; **[abs]** abstract only;
**[parts]**, **[v3]**, **[thm]** = read by an earlier agent, recorded in the three notes above, not reopened. *Derived here* = a short
computation of this note, reviewed by nobody. "Not found" = not found by the searches of Section 8, never "does not exist".
Keys in brackets: `adam/dev2/prior_art/refs_v3_integration.bib`; keys marked with a note's name are in the earlier files.

## 0. Overview

**Question.** For each new part of the merged method: the closest published method, what remains new, one sentence the report may
write and one it may not.

| part | closest published method | what was not found | verdict |
|---|---|---|---|
| (a) both moments fed by a table of residuals, log-probabilities and pair curvatures | **NIM** (2016); as estimator **SUCAG / CIAG** (2017-2018) | the visit weight, the fitted coefficient on a table, a first moment on a second-order *table* | **variant of NIM**; in the setting of tonight it is a damped incremental Newton method with momentum |
| (b) re-reading a row when the distance travelled exceeds a radius set by its margin | **StingyCD** (2017): one threshold per coordinate against a distance travelled; **Hazy** (2011): margins against model drift; **LAG** | the same as a refresh rule of a variance-reduction table; the logarithmic radius | **known principle, new place**; the logarithm follows from a published bound (Bach) |
| (c) V shrunk towards the scaled second moment of the data; ridge 1/rows seen; decreasing first steps; growing exponent | **stochastic Newton algorithm** (Bercu et al., Boyer and Godichon-Baggioni); **Ada Newton** (2016); Ledoit-Wolf; K-FAC's factored damping | the exponent that grows with the number of rows seen | **known, piece by piece**, except the exponent schedule (heuristic) |
| (d) lr = c b / tr(V P) | mini-batch step of **Jain et al.** and of **Ma, Bassily, Belkin**; **Mb-SVRN** (step proportional to b/n); SketchySGD (automatic step) | the trace form in a changing metric, read off the second moment | **the small-batch branch of a known formula**, in another metric |
| (e) implicit own-row residual in an adaptive metric | **SPDHG** (table, fixed metric); implicit SGD with a conditioning matrix (Toulis, Airoldi; Tran et al.) | table + changing metric + first moment | **known**, new combination only |

**Four messages for the orchestrator.**

1. **NIM is not only a competitor: engine F contains it.** With coefficient theta = 1, weight b/n on the batch, no moments, exponent 1 and every
   curvature paid, one step of F is one minibatch step of NIM, NIM's own step length included (Section 1.1). A report that lists NIM only
   as a baseline would be misleading.
2. **The name "Adam" needs care for engine F.** In the setting recorded in the brief the exponent is 1 after the first pass. Then the step is
   Newton's, with a first moment; Adam's square root acts only during a part of the first pass. The report must say so in the first paragraph
   that describes the method.
3. **Variance reduction + subsampled-Hessian metric + momentum exists since 2017** (MB-SVRP of Wang and Zhang, Algorithm 1), with a snapshot.
   No earlier note of the study cites it. It removes "the first with a first moment" for the family, next to IVON-PoCoMo.
4. **The rate law of `v3_rate_sketch.md` has a published relative of the same order**: Mb-SVRN, Theorem 1 (Section 4.3). Section 7, item 4 of
   that note asked for this check.

**What failed or is missing.** The record of Paiva's preprint could not be reopened at its repository tonight (access refused); the
copy saved by the earlier agent and the public DOI record were used instead. Citation indexes were not queried again. No proof of any paper was checked.

## 1. Part (a): both moments fed by one second-order table

**Ours** (engine F). Row i stores its residual `R_i`, its log-probabilities `l_i` and one curvature weight per pair of classes `U_i`. The first moment averages

    g = Gbar + lam W + theta (H[W] - c) + (u_t/n) mean over B of [ r_i(W) - R_i - theta C_i (l_i(W) - l_i) ] x_i^T,

the second moment averages H, the mean curvature *of the same table*.

### 1.1 NIM is a special case *(derived here)*

NIM, Algorithm 1 [rodomanov2016superlinearly, r p4]: `H = (1/n) sum Hess f_i(v_i)`, `u = (1/n) sum Hess f_i(v_i) v_i`, `g = (1/n) sum grad f_i(v_i)`; then
`x^ = prox_h^H [H^{-1}(u - g)]`, `x <- alpha x^ + (1 - alpha) x`, and the entry of the next row (cyclic order) is replaced. With the ridge
`h = (lam/2)|x|^2` the model's minimizer solves `(H + lam) x^ = u - g`, that is

    x^ = x - (H + lam)^{-1} [ g + lam x + H x - u ],     so   x <- x - alpha (H + lam)^{-1} [ g + lam x + H x - u ].

In our notation g = Gbar and u = c. The bracket is our `g` with theta = 1 once the rows of the batch have been written in the table; writing them first amounts to the
weight b/n (SAG's) in place of `u_t/n`. So **engine F with theta = 1, weight b/n, beta1 = beta2 = 0, exponent 1, complete payment of the curvature and
lr = alpha is NIM with a minibatch** (up to reading the batch before or after the step, and to the order: cyclic there, permuted here).

What F adds to NIM: the visit weight, theta fitted, partial payment, first moment, the rules of the first pass, the refresh rule (b), softmax in pair form.

### 1.2 The other relatives

| method | table or snapshot | metric | momentum | read |
|---|---|---|---|---|
| SUCAG, CIAG | second-order table; the estimator is ours at weight 1 or 1/n | none (gradient step) | A-CIAG: Nesterov | [parts] |
| IQN; SLIQN [ax2305_17283] | table with a quasi-Newton matrix per row | the mean of the table's matrices | no | [parts]; [abs] |
| NEWTON-LEARN | table of curvatures, few entries changed per step | mean of the table | no | [parts] |
| **MB-SVRP** [ax1706_07001] | snapshot, first order | Hessian of **one** batch drawn at the start + ridge (Option II, Eq. (5)) | **yes**: `y_t = w_t + nu (w_t - w_{t-1})` | r p5 |
| SVRN [ax2206_02702 (v3)], Mb-SVRN [ax2404_14758 (v3)] | snapshot, first order | Hessian approximation, exponent 1 | no | t p3; r p6 |
| IVON-PoCoMo | snapshot, second order | averaged diagonal curvature, exponent 1 | yes | [v3], [parts] |

The one-line position: *NIM's table (gradient and curvature of each row at its last visit), used as SUCAG uses it (as a control variate for a batch), with the
step of an Adam-like method.* The assembly was not found; each of its halves has a name and must carry it.

**Allowed.** "Both moments are read off one table, which stores for each row its residual, its log-probabilities and its curvature at the last visit. This is the
table of the incremental Newton method NIM (Rodomanov and Kropotov, 2016), used as a control variate as in SUCAG (Wai et al., 2018); without momentum, with constant weights and with all
curvatures refreshed, the update is a minibatch version of NIM. We did not find a second-order table combined with a first moment and with the weight of the rows not yet visited."

**Forbidden.** "A new second-order table"; "first Adam-type method with variance-reduced curvature" (IVON-PoCoMo); "first variance-reduced method with a Hessian metric and momentum" (MB-SVRP); "Adam" without the exponent used.

## 2. Part (b): re-reading a row when it has moved too far

**Ours.** `travel` is the sum over the steps of the root-mean-square change of the logits. Row i is read again as soon as

    travel - (travel at its last visit) > tau0 (1 + log(1/(2 kappa_i))) / ell_i,     kappa_i = 1 - sum_k p_ik^2,   ell_i = sensitivity (at least its relative length),

and a step may not travel more than b / sum(1/radius). A confident row (small kappa_i) has a large radius; a long row has a small one.

### 2.1 The closest methods

- **StingyCD** (Johnson, Guestrin, ICML 2017) [johnson2017stingycd, r p3], Algorithm 2. It keeps `q = |r - r_ref|^2`, the squared distance travelled by the residual vector
  since a reference point, and one threshold per coordinate, `tau_i = sign(g_i) g_i^2 / |A_i|^2`. The update of coordinate i is skipped while `q <= tau_i` (and `x_i = 0`).
  **This is our test in form**: distance travelled against a radius per item, margin over length. Theorem 2.1: every skipped update would have been zero. A looser rule, StingyCD+,
  skips by an estimated probability (Section 3). *Differences:* there the reference is common to all coordinates, the skipped update is exactly
  zero, and the rule saves work; here each row has its own reference, nothing is exactly zero, and the rule *adds* early visits to protect an estimator.
- **Hazy** (Koc, Re, PVLDB 2011) [koc2011incrementally, r p5], Lemma 3.1: the label of a row can have changed only if its stored margin lies within `M |w_j - w_s|_p` (and the change of the
  intercept) of zero, M the largest row norm; only the rows between "low water" and "high water" are read again. Margin against model drift, in 2011.
- **LAG-PS**, Eq. (15b) [parts]: the stored gradient of worker m is kept while `L_m^2 |th_old - th|^2` is below a multiple of the recent squared steps. This is a distance test with a radius
  proportional to `1/L_m`, for gradients, on *workers*. LASG [ax2002_11360, abs] has versions for stochastic gradients.
- **Value-bounded asynchrony** (Dai et al. 2014) [ax1410_8043, r p3]: the updates not yet seen by all workers must satisfy `|u|_inf <= v_thr`: staleness bounded by size and not by age. The authors call it ideal but too costly
  for a parameter server. The more common bound is on the age (SSP, same page).
- **Shrinking in LIBLINEAR** (Hsieh et al. 2008) [hsieh2008dual, r p4, Eq. (16)]: a dual variable at a bound is set aside when its gradient lies outside the range of the last pass. A test on the margin, without distance; the opposite action (drop, not re-read).
- **ACF**, HSAG, skipping rows of zero gradient (Babanezhad et al.): [parts], Section 2.1. Schedules or counts, no distance.
- *SVRG with adaptive snapshots:* no rule triggered by the distance to the snapshot was found (one web search, one arXiv query). This is weak evidence.

### 2.2 The logarithm follows from a known bound *(derived here; two classes)*

Bach 2010, Proposition 1, Eq. (6) [ax0910_4627, r p4]: if `|g'''| <= R |v| g''` along every line, then `F''(w + v) <= exp(R |v|) F''(w)`. For the logistic loss of one row this says that a change s of
the logit multiplies its curvature h by at most `e^s`. Integrating, its residual changes by at most `h (e^s - 1)`. The change can reach the order 1/2 only when

    s >= log(1 + 1/(2h)),

which grows like `log(1/(2h))`: our radius `1 + log(1/(2 kappa))`, up to constants (for two classes kappa = 2h). So the shape of the radius is what this bound gives when one asks "from what distance on may a confident row flip?".
The constant tau0, the sum of root-mean-square changes in place of the row's own change, and the sensitivity ell_i are heuristic. The bound is a worst case: with ell_i estimated, nothing guarantees that a row is read before it flips.

**Allowed.** "A stored row is trusted only while the iterate has travelled less than a radius that grows with the margin of the row and decreases with its length. Tests of this kind are known for skipping useless updates in coordinate
descent (StingyCD), for maintaining classifications (Hazy) and for reusing gradients of workers (LAG); we use one to decide when to refresh the table of a variance-reduced method, which we did not find. The logarithmic form of the radius is
suggested by the self-concordance bound of Bach (2010)."

**Forbidden.** "A new principle: staleness measured by distance and not by age" (LAG, value-bounded asynchrony); "safe rule" or "guarantee" (StingyCD's word has a theorem, ours has none); "optimal radius".

**Suggested control (not run).** The same engine with the radius of LAG, `tau0 / ell_i` without the logarithm: it says whether the logarithm earns its place in the text.

## 3. Part (c): the first pass

**Ours.** During the first pass: V = curvature of the rows seen, scaled to n rows; `V <- (1 - w) V + w (tr V / tr V0) V0` with `V0 = (1/K) I (x) Sigma` the second moment of the data (the curvature at W = 0)
and `w = D/(D + rows seen)`; ridge `max(lam, 1/rows seen)`; step `min(1, 5/(t + 1 + 2D/b))`; exponent `p = 1 - 1/2 / (1 + rows seen/(100 D))`, from 1/2 to 1.

### 3.1 The skeleton is the stochastic Newton algorithm

Boyer and Godichon-Baggioni [ax2011_09706, r p5, Eq. (1); t p6, Eq. (2)], after Bercu, Godichon-Baggioni and Portier for logistic regression [ax1904_07908, t]:

    th_{n+1} = th_n - (1/(n + 1 + c_th)) Hbar_n^{-1} grad g(X_{n+1}, th_n),     Hbar_n = (1/(n+1)) (H_0 + sum_k u_k Phi_k Phi_k^T),

one pass over a stream, curvature of the rows seen at the points where they were seen, linear, logistic and softmax regression (their Appendix A.3, t). The constant `c_th` "balances the impact of the first (and probably bad) estimates". *Derived here:* our step is
`5 b/(b (t + 1) + 2 D)`, of the form 1/(n + c_th) in rows, with c_th = 2D, times 5; `H_0/(n+1)` is a shrinkage towards H_0 whose weight decays like 1/n, as ours does like D/n. Differences: the table (our g is not the gradient
of the new rows alone), the cap at 1, the factor 5, the target rescaled to the trace of V, the exponent.

The ridge 1/(rows seen) is that of **Ada Newton** (Mokhtari, Ribeiro 2016) [ax1605_07659, r p4, Algorithm 1]: Newton steps on a growing sample of n rows with the regularization `c V_n`, `V_n` of order 1/n or 1/sqrt(n), the sample growing by a factor (their abstract: two) at each step.

### 3.2 The shrinkage

- *Linear shrinkage of a covariance* is Ledoit and Wolf's (2004) [ledoit2004well; record only, the paper was not opened]: a convex combination of the sample matrix and a multiple of the identity. Ours has the same form with the second moment of the data in place of the identity, and a weight that is a
  count, not an estimate from the sample. A weight nu/(nu + n) is also that of a prior worth nu observations (textbook fact, no source opened).
- *In second-order optimization:* Zhang and Pilanci [ax2402_01956, r p3, Theorem 2.2] correct the bias of the inverse of a sampled Hessian by a scalar `1/(1 - d_lam/n)`, d_lam the effective dimension. Same cause (few rows per unknown), other cure: a rescaling, no target matrix. Their page 2 [t] cites the statistical literature on shrinkage.
- *K-FAC's factored damping* [ax1503_05671, r p23, Eq. (7)] replaces `A (x) G` by `(A + pi c I) (x) (G + (c/pi) I)`. Expanded, it contains the term `(c/pi) A (x) I`, a multiple of the second moment of the inputs: **the direction of our target**. It is there a by-product of a cheap inverse, not a shrinkage of an unreliable estimate.

### 3.3 The exponent

Published exponents are fixed along the run: Padam, p in (0, 1/2] between SGD and Adam [ax1806_06763, abs]; "exponent override" and "multiplier" of Distributed Shampoo [ax2309_06497, t p14, Eq. (39)]; Martens' xi and the GN powers [v3]; a study of 21 fixed
exponents, coupled to the learning rate [ax2609_30271, abs]. Amari et al. [ax2006_10732, t p10] interpolate between gradient descent and natural gradient, additively or by a power `F^(-alpha)`, and find that at certain noise levels an interpolation reaches a
lower *test* risk: the same intuition (a power below 1 when the noise dominates), for generalization, with a fixed alpha. **An exponent that grows with the number of rows behind the estimate was not found.** It is a heuristic law of this study; its constant 100 is fitted.
Note T8, Proposition on the exponent, gives the only argument available: with an exact V an exponent below 1 brings nothing to the certificates, so it can only pay for errors of V.

**Allowed.** "The first pass is a stochastic Newton method in the sense of Bercu et al. and Boyer and Godichon-Baggioni: curvature of the rows already seen, decreasing steps, and a ridge of the order of the inverse of their number as in Ada Newton. The young estimate is
shrunk linearly towards the second moment of the data, in the spirit of Ledoit and Wolf, and applied with an exponent that rises from Adam's 1/2 to Newton's 1 as rows accumulate; we did not find such a schedule of the exponent, and we have no theory for it."

**Forbidden.** "Optimal shrinkage"; "Ledoit-Wolf estimator" (the weight is not theirs); "a new warm start"; "we show that the exponent must grow"; any unexplained mention of the constants 5, 2D, 100 D.

## 4. Part (d): the step law lr = c b / tr(V P)

### 4.1 It is the small-batch branch of a known formula *(derived here)*

Jain, Kakade, Kidambi, Netrapalli, Sidford [ax1610_03774, r p8, Eq. (3)], for least squares by averaged SGD with batches of b:

    gamma_{b,max} = 2b / ( R^2 rho_m + (b - 1) |H|_2 ),     R^2 the smallest number with E |x|^2 x x^T <= R^2 H  (t p3).

Ma, Bassily, Belkin [ax1712_06559, r p7, table]: step `m/(beta + lambda (m - 1))`, beta a bound of |x_i|^2, lambda the smoothness of the mean; Gower et al. [ax1901_09401, r p6, Eq. (24)] give the same interpolation for the expected
smoothness of tau-nice sampling, `(n(tau-1)/(tau(n-1))) L + ((n-tau)/(tau(n-1))) max_i L_i`.

Now measure in the metric P. If all rows have the same curvature-weighted length there, R^2 = tr(H P), which is tr(V P) when V is accurate; with exponent 1 it is the effective dimension tr(V (V + lam)^{-1}), and |H|_2 becomes at most about 1. As long as
b is small against tr(V P), the formula reads

    gamma = (2/rho_m) b / tr(V P):     our law with c of order 1.

Three consequences. (i) The law is a *stability limit of plain SGD* expressed in the metric; our default c = 0.06 is about 33 times below 2. (ii) For b larger than tr(V P) the second branch, a constant, takes over; our law
must therefore be capped (codrna: D = 8, b = 128). (iii) The known statements have the *largest* row (beta, max L_i, or the fourth moment R^2) where we have the *mean* row. On data with heavy rows the mean is too
optimistic, and this is where the slow seeds are (shuttle, w8a, sensorless); a link that is plausible, not tested.

### 4.2 Automatic steps in preconditioned methods

SketchySGD [ax2211_08597, r p6, Eq. (2.1)] sets the step at each refresh of the metric to `alpha / lambda_1((H^ + rho)^{-1/2} H_{S'} (H^ + rho)^{-1/2})`, alpha = 1/2, S' a fresh batch; PROMISE does the same for its variance-reduced methods [v3]. So "a step recomputed from the metric at
each factorization, with one dimensionless constant" is published; they use the largest eigenvalue, we use the trace. Granziol et al. [ax2006_09092, abs] derive a maximal learning rate proportional to the batch size for small batches in SGD, and a square-root law for Adam.
The normalized LMS rule of adaptive filtering (step divided by the squared length of the input) is the case b = 1 with one row in place of the mean (textbook fact, no source opened).

### 4.3 Engine F's law: a constant step per pass

The brief notes that `lr = min(1/2, c b/n)`, c about 10, suits engine F. **Mb-SVRN**, Remark 3 [ax2404_14758, r p17]: the step that comes out of their analysis "as the optimal choice" is `eta = b sqrt(alpha) beta / n`, `beta = O(log(n/(alpha^2 kappa)))`, alpha the
approximation factor of the Hessian, capped by `1/(4 sqrt(alpha))`. This is the same law: proportional to b/n, a logarithmic constant, a cap that depends on the quality of the metric. Cite it if the law is kept.

Its Theorem 1 [r p6] bounds the factor per outer iteration (about two passes) by a multiple of `alpha^2 kappa / n`. `v3_rate_sketch.md` finds a factor of the gap of about `sqrt(D/n)/5` per pass, hence of order D/n in two passes: **the same order, with D in the place of alpha^2 kappa** *(comparison made here; in a
whitened metric with homogeneous rows the condition number of one row against the mean is of order D)*. SVRN [t p3]: `log(1/eps)/log(n)` passes for large batches, the same logarithmic gain. So "the rate improves when n/D grows" is known; the
table with one gradient per row, the permutation and the constant are what the sketch adds, and it is not proved.

**Allowed.** "The learning rate is set from the second moment itself: lr = c b / tr(V P), so that a batch carries the fraction c of the effective dimension. This is the small-batch form of the classical step of minibatch SGD (Jain et al.; Ma et al.; Gower et al.), written in the metric of the method, with the mean row
in place of the largest one; SketchySGD and PROMISE already recompute an automatic step at each update of the preconditioner, from its largest eigenvalue."

**Forbidden.** "A new scaling law"; "parameter-free"; "stable by construction"; "optimal"; "effective dimension" when the exponent is not 1 without a definition.

## 5. Part (e): the implicit own-row residual

Nothing found tonight changes Section 3 of `v3_prior_art_parts.md`: with a table and a fixed metric it is the dual step of SPDHG (Chambolle et al., Algorithm 1), with `S_i^{-1} = rho_i I`; in a changing metric without a table it is implicit SGD with a conditioning matrix (Toulis and Airoldi, Eq. (18)), run with RMSProp's diagonal
by Tran et al. (Fig. 2), who found little gain over the explicit version there. Added tonight:

- Two searches for a proximal-point method with variance reduction in a variable metric returned only the known ones: SAPA and the unified analysis of Traore et al. [ax2308_09310 (v3)], the Bregman version BSAPA [ax2510_16655 (parts)], and proximal *gradient* methods, which are something else.
- SVRP (Khaled, Jin) [ax2209_02257, abs] combines approximate proximal point steps, client sampling and variance reduction under similarity of the Hessians: per client, Euclidean, snapshot.
- MB-SVRP (Section 1.2) is "proximal" in the sense of a regularized model of *one batch of curvature rows*; the residuals of the drawn batch are explicit. It is no precedent for (e).

SDCA's step is the case of the metric I/lam (derived in `v3_sparse_dual.md`, Section 1). Point-SAGA is the case of the identity metric with weight 1.

**Allowed.** "The table entry of a drawn row is its residual after the row's own correction, obtained in closed form by one Newton step. This is the dual proximal step of SPDHG and of SDCA, and implicit SGD with a conditioning matrix (Toulis and Airoldi); we did not find it with a table in a metric that changes along the run, nor with a first moment."

**Forbidden.** "First implicit step in an adaptive metric"; "exact proximal step" (one Newton step, and `x_i^T P x_i` replaced by a mean); "an Adam version of SDCA" without the differences.

## 6. The paragraph on novelty (proposed; replaces Section 3 of `v3_prior_art.md` if engine F is in the method)

> Every ingredient of the method has a published relative. The table that stores a gradient and a curvature per row is that of the incremental Newton method NIM (Rodomanov and Kropotov) and, as a control variate, of SUCAG (Wai et al.); momentum on a variance-reduced
> gradient in a curvature metric appears, with a snapshot, in MB-SVRP and in IVON-PoCoMo; the first pass follows the stochastic Newton algorithm; the learning rate is the classical minibatch step written in the metric of the method; the implicit residual is that of dual methods. We did
> not find in the literature (i) the weight of the table correction, equal to the share of the rows not yet visited in the pass, (ii) the refresh of a row triggered by the distance travelled since its last visit, compared with a radius that depends on its margin, in a variance-reduced method, and (iii) an
> exponent of the second moment that grows with the number of rows behind it. (i) is supported by an exact analysis on quadratics, (ii) and (iii) by experiments only. The contribution is the assembly and its measured behaviour.

Delete from it whatever the ablation removes from the method. "Exact analysis on quadratics" refers to the limit of many blocks in T7, for the first-order table; it does not cover engine F.

## 7. Corrections made in the theory notes (prose and citations only; no statement or proof changed; both build)

**T7** (`t7_visit_table.tex`).
- The sentence "I did not find it for cyclic SAGA" is gone. New item: O(kappa) passes for a table method are known in every order for the proximal aggregated gradient (Vanli, Gurbuzbalaban, Ozdaglar 2016, Corollary 3.5, r p5) and the aggregated gradient (Zhu, Heath, Mitra 2026, Theorem 4.1, r p8), and in a cyclic order for DIAG
  (Mokhtari et al., Theorem 7, r p12; Corollary 3, t p10). Zhu et al. treat SAGA with independent draws, and their Lemma 3.3 (r p5) uses only bounded delays, so their argument should cover cyclic SAGA too: marked *derived*. T7's remark on weight one is now presented as a variant with explicit constants.
- **The credit must go to Vanli et al. first (2016).** Sentence 3 of Section 5 of `v3_prior_art_theorems.md` names Zhu et al. only; Zhu et al. themselves call the 2017 bound of Gurbuzbalaban et al. (exponent quadratic in kappa and in the delay) the best known one (t p9), and miss Vanli et al. Use: "known for the aggregated gradient (Vanli et al. 2016; Zhu et al. 2026)".
- Repeated order: credits to Schmidt, Le Roux, Bach (r p8) and Defazio, Caetano, Domke (r p3). Constant factor per pass for large n: Le Roux et al., Proposition 2 (r p6). SVRG as a delay equation: Orvieto, Lucchi, Theorem 4 (r p6).

**T8** (`t8_curvature_moment.tex`).
- "eps = 0" is now in the title of the section of the floor, in its first line, in both overview items and in the paragraph after the global theorem. The first line also cites the opposite result for eps > 0: Dimitrieski et al., Theorem 1 (r p2), RMSProp globally asymptotically stable when `lr < 2 eps/L`.
- The null set is credited to Paiva 2026, Theorem 15 (r p10 of the saved copy; title, author, date and version checked in the DOI record). Our version (b) is called a variant: no second derivative needed, but strong convexity.
- The floor is said to be known in special cases: Bock and Weiss, Eq. (4) and Theorem 2 (r p5, p7); Fong and Yang, Theorem 3.2 (r p5) and Theorem 3.4 (r p7), with the short derivation `limsup |w - w*| >= (c/2) lr - eps/lambda`, c = (1-beta1)/(1+beta1), marked *derived*.
- The global linear theorem now credits Moritz et al. (Lemma 4, Theorem 7, r p3-4), Sadiev et al. (Theorem 2, r p7), Jia et al. (abstract only) and Vanli et al., and is called a combination of known arguments.

- *Added at the same time by the reviewer of T8* (agent vf_curvature, who also checked the derivation above): Theorem 3.5 of Fong and Yang (p. 7, statement r tonight), with beta1 = 0 and functions that are not quadratic, gives the floor with the factor mu/L as eps -> 0 (derived there; the short chain was
  followed again here and agrees). **What is left as not found for part (a): momentum (beta1 > 0) beyond quadratics, every (beta1, beta2), every start, eps = 0; and the version with a table.** Sentence 4 of Section 5 of `v3_prior_art_theorems.md` is therefore too generous to us. Use:

> "With eps = 0, Adam converges to a non-degenerate minimizer only from a null set of starts (Paiva 2026). Otherwise the limsup of the distance is at least (1-beta1)/(2(1+beta1)) (mu/L) lr, for every beta1, beta2 and every strongly convex smooth function; without momentum, and for diagonal quadratics at the default
> parameters, such a floor can be derived from theorems of Fong and Yang (2026) as eps -> 0."

The null set is in the space of states with v_0 > 0: the usual start m_0 = v_0 = 0 is not covered by our proof (stated in T8), and Paiva's Theorem 15 also asks for v > 0. The report must not write "from almost every starting point of the usual algorithm".

## 8. Searches and limits

- arXiv API (abstract fields), about 45 queries. **Empty:** SVRP + minibatch; variance reduction + Newton + "generalized linear" + incremental; "event-triggered" + "variance reduction" + "finite-sum"; preconditioner + exponent + schedule + Adam; "natural gradient" + shrinkage + Fisher + covariance; "effective dimension" + "step size" + preconditioned + stochastic;
  "learning rate" + trace + "critical batch size" + preconditioned; radius + stale + "gradient table"; "adaptive snapshot" + SVRG; SAGA + Hessian + table + Newton; "second-order" + "control variate" + SAGA; margin + skip + examples + SAGA; "variance reduction" + Nesterov + preconditioned + "finite-sum" + Hessian; staleness + distance + "incremental gradient"; Fisher + shrinkage + "K-FAC".
  An empty answer of this API means little. **Without a relevant title:** "Ledoit-Wolf" + optimizer; "stochastic proximal point" + preconditioned; "normalized" + "least mean squares" + preconditioned.
- Twelve web searches: StingyCD; shrinkage of a Hessian or Fisher towards the input covariance; exponent schedules (two); minibatch SVRP; second-order table with momentum (two); refresh by distance; step from a trace; preconditioned Point-SAGA; sample screening; the title of Jia et al. No query mentioned the study.
- Not opened: Ledoit and Wolf (record only); the normalized LMS literature; screening of samples ("Gap Safe" and its extensions, a neighbour of part (b) by its use of a radius); SSP; the full text of LASG, Granziol et al., Padam, SVRP, SLIQN, Jia et al.; Sayed's chapter on reshuffling. OpenReview and Semantic Scholar were not queried.
- The derivations of Sections 1.1, 2.2, 3.1, 4.1 and 4.3 are reviewed by nobody. No other agent has reviewed this note.
