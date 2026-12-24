# Third round: prior art of three algorithmic parts (agent prior_art_parts, 24 Dec 2026)

Continues `v3_prior_art.md`; nothing of that note is repeated except where a reading is corrected or completed. No
experiment was run. Reading labels: **[r pN]** formula read on page N of the PDF, rendered as an image; **[t pN]**
extracted text only; **[x]** formula read in the TeX source attached to the HTML version (the PDF did not download);
**[c]** source code of a released program; **[abs]** title and abstract only; **[v3]** read in `v3_prior_art.md`.
*Derived here* = a short computation of this note, reviewed by nobody. "Not found" always means: not found by the
searches of Section 5. BibTeX keys are those of `adam/dev2/prior_art/refs_v3_parts.bib`.

## 0. Overview

| part | verdict | the closest statement in print |
|---|---|---|
| (1) second-order table | **every piece is published; the assembly was not found** | SUCAG, Eqs. (4)-(8): SAGA whose table holds the first-order expansion of each row |
| (1a) fitted coefficient theta | **known** for a Taylor control variate of logistic regression; not found on a table | Wang, Chen, Smola, Xing 2013, Eq. (9) and Sec. 3.1 |
| (1b) thresholded curvature update | **known in two halves**; the exact mixture was not found | NEWTON-LEARN, Alg. 1 (unbiased sampling of the changes of per-row curvatures); Newton-CLAG, Eq. (6) (trigger) |
| (1c) an Adam step on top | **known with a snapshot**, coefficient set by hand | IVON-PoCoMo, Alg. 4, lines 10-15 |
| (2) logarithmic visit period | **formula not found**; the scheduler is published, and the law follows from a published rule | ACF, Alg. 3 (scheduler); LAG-PS, Eq. (15b) (rule) |
| (3) implicit residual in a metric | **known**, with a table for a fixed metric, without a table for a changing one, RMSProp's included | SPDHG, Alg. 1; Toulis and Airoldi, Eq. (18) and Alg. 1; Tran et al., Fig. 2 |

Three consequences for the report.

1. The second-order table must be introduced as **CIAG / SUCAG** (Wai and co-authors, 2017-2018). These papers are closer
   than NIM, IQN or SVRG2, and no note or code file of the study named them before tonight (checked by a text search).
2. The logarithmic law must not be presented as a new principle. If the error decreases geometrically, the published
   "lazy" rule LAG-PS produces a logarithmic period by itself (Section 2.2). LAG-PS is the natural control experiment.
3. The implicit residual must be presented as the dual step of SPDHG, or as implicit SGD with a conditioning matrix.
   Implicit SGD with RMSProp's diagonal (Adam's second moment, no first moment) has been run in print. What was not
   found is only its combination with a table, or with a first moment.

## 1. The second-order table inside Adam

What the code does (`_sn_tay.py`, read on 24 Dec at 20:15; another agent was still changing it). With residual `R_i`,
logits `l_i` and stored curvature `C_i` of row i at its last visit, `Gbar = mean R_i x_i^T`, `H = mean C_i (x) x_i x_i^T`
and `c = mean (C_i l_i) x_i^T`:

    g_t = Gbar + lam W + theta (H[W] - c) + (u_t/n) mean_{i in B} [ r_i(W) - R_i - theta C_i (l_i(W) - l_i) ] x_i^T.

### 1.1 Which published method has which piece

| method | expansion of each row | table or snapshot | weight of the batch | coefficient | curvature refreshed only where needed | first moment / Adam-like step |
|---|---|---|---|---|---|---|
| **SUCAG** [ax1803_08198] r p4, p5 | exact Hessian | table | 1 (unbiased, i.i.d. draws) | 1 | no | no (gradient step) |
| **CIAG** [ax1710_08936] r p4; [ax1806_00125] r p6 | exact Hessian | table | 1/n (as SAG) | 1 | no | no; an accelerated variant, A-CIAG |
| NIM [rodomanov2016superlinearly] r p4 | exact Hessian | table | 1/n | 1 | no | no (Newton step) |
| IQN [ax1702_00709] r p9 | BFGS matrix per row | table | 1/n | 1 | no | no (quasi-Newton step) |
| Stochastic (Cubic) Newton [ax1912_01597] r p4 | exact Hessian | table of points | 1/n | 1 | no | no |
| SVRG2 [ax1710_07462] r p4, p5 | exact, diagonal or low rank | snapshot | 1 | 1 | no | no |
| **IVON-PoCoMo** [ax2512_01930] r p5, p6 | diagonal estimate | snapshot (mega-batch) | 1 | alpha, **set or scheduled** | no | **yes**: first moment, averaged curvature, exponent 1 |
| alpha-SVRG [ax2311_05589] r p4, p6 | none (order 0) | snapshot | 1 | optimal formula; in practice a **linear decrease** | - | yes (AdamW) |
| **Wang et al. 2013** [wang2013variance] r p3, p4 | Taylor expansion of the sigmoid at the class mean | data moments, no table | 1 | **fitted along the run** | - | no |
| AdaMEKA [ax2011_04803] r p3, p4 | Hessian-vector product of the batch | none (filtered gradient) | gain of a Kalman filter | the gain, **computed from variances** | - | yes, Adam-style direction |
| IGT [ax1906_03532] r p5, p6 | none: assumes equal Hessians | none | `1/(t+1)` | 1 | - | yes (Adam-ITA, t) |
| NEWTON-LEARN [ax2102_07158] r pp10-13 | not used for the gradient | table of curvatures | full gradient | 1 | **yes, unbiased sampling** | no (Newton step) |

SAN [ax2106_10520, abs], Lazy Hessians [ax2212_00781, abs], Hessian averaging [v3] and SVRC [ax1802_04796, abs] add none of the pieces.

### 1.2 The table: SUCAG and CIAG

SUCAG, Eqs. (4)-(5) [r p4], quoted:

    g_SUCAG = [ grad f_{i_k}(th^k) - g_{i_k}^k(th^k) ] + (1/N) sum_i g_i^k(th^k),
    g_i^k(th) = grad f_i(th^{tau_i}) + Hess f_i(th^{tau_i}) (th - th^{tau_i}).

- "Note that SUCAG is a natural extension of SAGA to incorporate curvature information" (p. 5). The index is i.i.d. uniform.
  Eqs. (7)-(8) keep `b` and `H` by recursion: `b` is our `Gbar - c`, `H` is ours. The table starts at zero gradient
  and zero Hessian (Alg. 1, line 3), as our residual table does.
- With `theta = 1`, `u_t/n` replaced by 1 and i.i.d. batches, our `g_t` **is** SUCAG in minibatch form. With `1/n` in
  place of `u_t/n` and one row per step it is CIAG (footnote 1 of SUCAG states this SAG/SAGA relation). With `theta = 0`
  it is the first-order estimator of `v3_prior_art.md`, Section 2.1.
- The journal version of CIAG writes the linear-model case, Eqs. (24)-(27) [r p6]: only scalars per row are stored, and
  `H^k = H^{k-1} + (g''_i(new) - g''_i(old)) x_i x_i^T`. It also allows "a random shuffling step at the beginning of every
  epoch" (p. 6). So **a second-order table on a linear model under reshuffling is published**.
- Hypotheses there: strong convexity, Lipschitz gradient and Hessians, bounded delays; linear rate (not checked here).

**Difference that remains:** the visit weight `u_t/n` (already the subject of `v3_prior_art.md`), the coefficient, the
partial refresh of `C_i`, the softmax form (pairs of classes) and the matrix step with a power p and a first moment.
**Warning.** The defaults read in the file are `beta1 = beta2 = 0`, `expo = 1`, `theta = False`. In that setting the method
is a Newton step on a second-order table (NIM's family with a minibatch), not Adam. The report must give the setting used.

### 1.3 The fitted coefficient

Wang et al., Eq. (9) [r p3], for the estimator `g - a (h - E h)`:

    a* = Tr(Cov(g_d(w), h_d(w))) / Tr(Var(h_d(w))),

"approximated by the sample covariance and variance from mini-batch samples while running the stochastic gradient algorithm. If
we can not always obtain mini-batch samples, we may use strategies like moving average across iterations." Their `h_d`
for logistic regression is the **first-order Taylor expansion** of the sigmoid (Sec. 3.1 [r p4]).

*Derived here:* our gradients are `r x^T`, so `<Dr x^T, (C Dl) x^T> = |x|^2 <Dr, C Dl>`. The ratio in the code (moving
averages with factor 0.8, weights `|x_i|^2`) is therefore Eq. (9) for g = observed change and h = predicted change, with
**uncentred** second moments, then clipped to [0, 1]. So a fitted scalar coefficient on a Taylor control variate, tracked by a moving
average, for logistic regression, is in print since 2013. What was not found: the same coefficient on a table or a snapshot of
expansions. alpha-SVRG gives the optimal coefficient per coordinate (Eq. (6)) but replaces it by a preset linear
decrease because it is costly. In DC-ASGD (Zheng et al. [ax1609_08326] r p4, Alg. 2) a parameter `lambda_t` multiplies
the curvature term that corrects a delayed gradient: set by the user, not fitted.

### 1.4 The thresholded curvature update

- **NEWTON-LEARN** (Islamov, Qian, Richtarik), Alg. 1 [r p13], for generalized linear models with one curvature `h_ij` per row:
  `h_i^{k+1} = [h_i^k + eta C(h_i(x^k) - h_i^k)]_+`, `H^{k+1} = H^k + (1/nm) sum (h_ij^{k+1} - h_ij^k) a_ij a_ij^T`, with an
  **unbiased** random compressor, `E C(x) = x` (Eq. (23), r p11). The stated aim is to change few rows per step (Eq. (22), r p10).
  This is our update of `U` and `H`. Its sampling is uniform (random-r, t p19) and non-negativity comes from a
  projection; ours samples in proportion to size and raises the probability so that no entry becomes negative.
- **The probabilities** `min(1, v/threshold)`: Wangni et al., Prop. 1 [ax1710_09854, r p5]: among unbiased sparsifications with a
  bounded variance, the sparsest has `p_i = min(lambda |g_i|, 1)`. Published for gradients; ours has `v = |dU| |x_i|^2`.
- **The tolerance**: Newton-CLAG (Islamov et al. [ax2206_03588] x, Eq. (6)) keeps the stored Hessian unless
  `||X - H||^2 > zeta ||X - Y||^2` (X new Hessian, H stored, Y previous). Same paper, Eq. (5): entrywise threshold relative to the largest entry.
- **Wording to correct.** In the code, changes below `tol` are set to zero and not compensated. With `tol > 0` the refresh is
  a deterministic truncation followed by an unbiased sampling: it is **not unbiased as a whole**. It is harmless for the
  fixed point (right for any `U`, as the docstring says), but "unbiased thresholded sampling" may be written only for `tol = 0`.

### 1.5 Adam on top: IVON-PoCoMo is closer than `v3_prior_art.md` says

That note copied line 14 of Alg. 4 without naming it. The term `alpha (h_out - h_out,B)(m_in - m_out)` [r p6] is exactly the
second-order control variate of SVRG2; the paper says so on the same page ("Gower et al. (2018) use it to propose the
SVRG2 algorithm"), and Theorem 3, Eq. (19) [r p5], is the full-matrix form. Hence **a second-order variance-reduced
gradient, multiplied by a coefficient, with a first moment and an averaged curvature as preconditioner, is
published**, on a snapshot. Its alpha is a constant or a schedule (they advocate an increase from 0.2 to 0.8, t).

For `v3_meancurv.md` (one mean curvature for all rows): its Section 1 cites NIM and Finito/MISO. Add CIAG, and for the version with
a first moment IGT (exact transport when all Hessians are equal, tested with Adam) and AdaMEKA (prediction
`m + B delta`, then a correction by the batch with a data-driven gain, then an Adam-style direction). Neither uses a table.

## 2. The logarithmic visit period

Ours: the row i is visited once every `T_i = 1 + log(mean a / a_i)/L` passes when `a_i` is below the mean, else at every pass;
`a_i` = curvature times `|x_i|^2`; the visits are placed by a running "credit".

### 2.1 Published pieces

- **The scheduler is published: ACF** (Glasmachers, Dogan 2014 [ax1401_3737]), Alg. 3 [r p14]: "`a_i <- a_i + n p_i/p_sum`; floor(a_i) times:
  append index i to list J; `a_i <- a_i - floor(a_i)`"; then "shuffle list J". Waiting time at most `ceil(1/(n p_i))` sweeps (p. 13). Our credit
  order is this algorithm with rates at most 1. For dual SVM solvers the coordinates **are** the rows. The rate differs: `p_i` is multiplied by
  `exp(c (progress/average - 1))` and kept in [1/20, 20] (Alg. 2 and Table 1, r p13). No formula in the curvature.
- **Rows with small curvature need fewer visits**: [vainsencher2015local], r p4: when the gradient is near constant (small local `L_{i,r}`),
  "`p_i^t` can be similarly small"; Section 2.2 [r p6] samples a loss less often after several unchanged gradients. Probabilities, not periods.
- **Skipping with a period that grows**: Babanezhad et al., Alg. 3 [ax1511_01942, r p5]: after consecutive zero gradients the row is skipped
  `2^max(0, ps_i - 2)` times. A period per row, but only for rows of zero gradient, and exponential in the count.
- **A period per row in a variance-reduced table**: HSAG (Reddi et al. [ax1506_06840] Fig. 2, r p4): entry i is refreshed when `s_i` divides
  t, with a free "schedule frequency" `s_i`. The analysis takes all `s_i = m`; no rule for `s_i` was seen.
- **Optimized update frequencies**: Morin, Giselsson [ax2002_05545, r p3, p8]: "expected update frequency" `eta_i` of each table entry;
  for SAGA `p_i ~ 4 L_i + n mu + sqrt((4 L_i)^2 + (n mu)^2)` (Cor. 6.1). For small `L_i` the rate tends to a **positive floor**,
  not to a logarithm. This is the closest published optimization of our question, in a worst-case, i.i.d. setting.
- GradSkip [ax2210_16402, r p5, p6]: clients stop their local gradients at random with a probability per client. AdaSDCA
  [ax1502_08053, r p3]: probabilities from the current dual residual. Neither has a period.

### 2.2 The lazy rule LAG contains the logarithmic law *(derived here, first order)*

LAG-PS (Chen, Giannakis, Sun, Yin 2018 [ax1805_09965]), Eq. (15b) [r p5] and Alg. 2 [r p6]: the worker m computes nothing and its old gradient is
reused as long as

    L_m^2 ||th_old - th^k||^2 <= (1/(alpha^2 M^2)) sum_{d=1..D} xi_d ||th^{k+1-d} - th^{k-d}||^2.

Suppose the error decreases by a factor rho < 1 per step along a fixed direction, and put `L = log(1/rho)`. A copy of age T is at distance
`e_k (rho^{-T} - 1)`; the right side is `K^2 e_k^2` with K independent of m. The worker stays silent while

    T <= log(1 + K/L_m)/L.

For small `L_m` this is `log(K/L_m)/L`: **our law**, with K in place of the mean curvature. The reason given in `v3_thinned.md` ("the age enters
exponentially") is the same computation. The paper does **not** print the logarithm: its Lemma 4 [r p8] is a worst-case bound, "until iteration k, worker m
communicates with the server at most k/(d + 1) rounds" if `(L_m/L)^2 <= xi_d/(d alpha^2 L^2 M^2)` (there L is the smoothness of the
sum), hence a period of order `1/L_m^2` for constant `xi_d`. So: formula not found in print; consequence of a printed rule.
CADA [ax2012_15469, r p4, p6] puts such stale gradients and an adaptive rule **inside Adam**
(`h = beta1 h + (1 - beta1) g_stale`, `v` from `g_stale^2`), for workers with fresh samples, not for the rows of a table.

**What remains ours:** the explicit period, the application to rows inside a pass with a curvature read off the table at no cost,
and the measurement that rates proportional to `a_i` are slower (`v3_thinned.md`, Section 2). Status: heuristic; the constant L = 2 is set by hand.
**Suggested control (not run):** the rule (15b) with `a_i` for `L_m`. It needs no L, because it measures the movement of the iterate.
**Caution.** Bertsekas [ax1509_09257, t p2, p11] recalls that incremental methods without a table need equal long-term visit
frequencies, and quotes the linear rate of aggregated methods under the same condition. A table removes the
bias at the fixed point, not the need of a proof.

## 3. The implicit residual in a metric that changes

Ours (`v3_sparse_dual.md`, Section 1): `R_i + D_i = softmax(z_i - rho_i D_i) - e_y`, `rho_i = lr w_t x_i^T P x_i`, solved by one Newton step,
`D_i = (I + rho_i H_i)^{-1} (r_i(W) - R_i)`.

### 3.1 With a table and a fixed matrix metric: known

SPDHG (Chambolle, Ehrhardt, Richtarik, Schonlieb [ax1706_04957]), Alg. 1 [r p5]: `y_i` is kept for every i, and for i in the batch
`y_i <- prox_{f_i*}^{S_i}(y_i + S_i A_i x)`, while `x <- prox_g^T(x - T A^* ybar)`. "`S_1, ..., S_n` and `T` are symmetric and positive definite" (p. 4).

*Derived here.* Write `D = y_new - y_i`. The optimality condition of the proximal step (norm weighted by `S_i^{-1}`) is `y_new = grad f_i(A_i x - S_i^{-1} D)`.
With `f_i` the softmax loss, `y_i = R_i` and `S_i^{-1} = rho_i I`, this is **our equation, exactly**. T plays the role of `lr P`. What differs:
SPDHG extrapolates the table (`ybar`) and treats the ridge by a proximal step; we use the visit weight and a gradient step on the ridge; our `rho_i` is read off
P, whereas SPDHG bounds `S_i` by a step-size condition.

A second route: BSAPA (Traore, Ochs 2025 [ax2510_16655]), Alg. 5.7 [r p7, p8], is the SAGA-type proximal point method with a Bregman distance
`D_h` in place of the squared norm. With `h(x) = (1/2) x^T M x` this is an implicit row step in the metric M with a table (*derived here*; the
paper mentions quadratic kernels, t). The kernel h is fixed; the table stores the old point, not the implicit residual.

### 3.2 With a metric that changes: known without a table

- **Toulis, Airoldi** [ax1408_2923], Eq. (4) [r p6]: `th_n = th_{n-1} + gamma_n C_n grad log f(Y_n; X_n, th_n)`; Theorem 3.1, Eq. (18) and Alg. 1 [r p19, p20]: the
  implicit residual solves a scalar equation in which the metric enters by `X_n^T C_n X_n`, our `x^T P x`. `C_n` may be a running estimate
  (Sec. 2.2.1, r p15), and one experiment uses the diagonal of AdaGrad (t p32). **So an implicit residual in an adaptive diagonal metric is in print.**
- Tran, Toulis, Airoldi [ax1509_06459], Eq. (4) [r p3]: `D_im = (I + gamma_n C_n I(th_0; x_n, y_n))^{-1} D_sgd + O(gamma_n^2)`, with `I(th_0; .)` the observed
  Fisher information of the row: our closed form, written in parameter space. It is also the published source of the word "shrinkage".
  **Fig. 2 [r p14] runs averaged implicit SGD with RMSProp ("ai-sgd+rmsprop")**, with `C_n = eta (I_n + eps I)^{-1/2}` and `I_n` the moving average of
  the squared gradients (Sec. 4.3, r p17). They find that with RMSProp the implicit and explicit versions differ much less, the explicit one being
  "slightly faster", and they advocate implicit SGD "with a one-dimensional learning rate": a negative result that the report should cite.
- McMahan 2010 [ax1009_3240, r p3, p5]: implicit updates `argmin g_{1:t-1} x + f_t(x) + R_{1:t}(x)` with adaptive matrices `Q_t` in R.
- Vowpal Wabbit 8.8.1 [c, `gd.cc`, `loss_functions.cc`]: the logistic update has a closed form in `pred_per_update = sum_j x_j^2 rate_j`, with rates per
  feature of AdaGrad type; the closed form comes from the importance-aware updates of Karampatziakis and Langford [ax1011_1576, t], which are close to, but
  not equal to, implicit updates for the logistic loss.
- A-SPDHG [ax2301_02511, r p4, p5]: the table method of 3.1 with step sizes that change along the run, convergence proved when they are "quasi-increasing"; scalars only.

### 3.3 Inside Adam itself (with a first moment)

- ProxProp (Frerix et al. [ax1706_04638], Prop. 2, r p5; experiments with Adam, t): the **direction** of an implicit step, computed in the Euclidean metric, is given to Adam
  in place of the gradient. The implicit equation does not see Adam's metric; ours does.
- MoMo-Adam (Schaipp et al. [ax2305_07583], Lemma 3.1 and Alg. 2, r p5): a proximal step in Adam's metric `D_k`, on a truncated linear model of the loss,
  which shortens the global step size by a scalar. It is not a residual per row, and there is no table.
- Not found: an implicit residual per row in an adaptive metric **with a table**; the same **with a first moment**; the replacement of `x^T P x` by `|x|^2` times a
  curvature-weighted mean (a device to save a product, not a contribution).

The inverse of `I + rho (diag(p) - p p^T)` by the Sherman-Morrison formula is elementary and should be called so.

## 4. Sentences the report may write

1. *Table.* "The estimator is the stochastic curvature-aided gradient of Wai et al. (SUCAG), used under random reshuffling with the visit weight."
   *Coefficient.* "The coefficient is the classical regression coefficient of control variates, estimated along the run as proposed by Wang et al. (2013);
   we did not find it applied to a table of expansions." *Refresh.* "Curvatures are refreshed by sampling their changes, as in NEWTON-LEARN, with the
   probabilities of Wangni et al." *Whole.* "A second-order control variate inside an Adam-like method exists with a snapshot (IVON-PoCoMo); we did not find
   one with a table."
2. "Visits are scheduled as in the ACF method of Glasmachers and Dogan, with a period that grows like the logarithm of the inverse curvature. We did not find this
   formula in print; it is what the lazy rule of LAG gives when the error decreases geometrically."
3. "The implicit residual is the dual proximal step of SPDHG, and implicit SGD with a conditioning matrix (Toulis and Airoldi), already run
   with RMSProp's diagonal (Tran et al.); we did not find it combined with a table in an adaptive matrix metric."

**Do not write:** "first second-order table", "new control-variate coefficient", "unbiased refresh" when `tol > 0`, "new visiting order", "optimal period",
"first implicit step in an adaptive metric", "first implicit step inside an Adam-type method" (RMSProp is one).

## 5. Searches and limits

- arXiv API (title and abstract fields; error 429 at first, slower runs answered). **Empty answers:** "variance reduction" + "adaptive coefficient"; SVRG + coefficient +
  "control variate"; "stochastic proximal point" + "variable metric"; "proximal point" + "adaptive gradient" + "variance reduction"; implicit + Adam + "proximal point";
  proximal + Adam + implicit + "per-example"; "dual coordinate" + preconditioned; "stale gradients" + Hessian + correction; "finite sum" + "update frequency", or + "visit frequency";
  lazy + incremental + "finite-sum"; "stochastic average gradient" + sampling + stale; skip + samples + SVRG; "different frequencies" + "incremental gradient"; "importance sampling" + SAGA + adaptive.
  **Answers without a relevant title:** "stochastic proximal point" + preconditioned; incremental + Newton + thresholding; Hessian + "event-triggered" + Newton; "implicit update" + adaptive +
  online; "incremental aggregated gradient"; logarithmic + "update frequency" (two papers on Q-learning targets).
- OpenAlex, 29 queries, and SciSpace, 4 queries. Those on a logarithmic period, on multirate incremental gradients and on refresh intervals of a table gave nothing relevant.
- Web search, 15 queries; those that found nothing: logarithmic period or refresh interval (5 wordings); preconditioned or variable-metric Point-SAGA (2); fitted
  coefficient on a Hessian control variate (2). No query mentioned the study.
- Not opened: SAN, SVRC, Lazy Hessians, SCSG, Zhao and Zhang 2015, the shrinking of LIBLINEAR, screening rules, the theorems of the cited papers (only algorithms and
  statements were compared), Chayti et al. (arXiv:2302.11962), which IVON-PoCoMo quotes for the same second-order term in a cubic Newton method.
  OpenReview and Semantic Scholar were not queried. The derivations of Sections 1.3, 2.2 and 3.1 are unreviewed; that of 2.2 assumes a geometric decrease along one direction.
