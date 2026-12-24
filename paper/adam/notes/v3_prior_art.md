# Third round: prior art of the leading family (agent prior_art, 24 Dec 2026)

No computation was made. Labels of reading: **[r pN]** formula read by this agent on page N of the arXiv PDF, rendered
as an image; **[t pN]** same page read in extracted text only; **[abs]** title, authors and abstract only; **[note X]**
read by an earlier agent of the study, recorded in the note X, not reopened. "Not found" means: not found by the
searches of Section 5, never "does not exist". The keys in brackets are those of `adam/dev2/prior_art/refs_v3.bib`.

## 0. Overview

**Question.** For each ingredient of the common core of the leading methods, and for the whole: what is the closest
published method, and what exactly is new?

**Answer.**

1. **No single published method with the whole combination was found, but every ingredient has a close published
   relative, and two published methods hold most of the combination.**
   - *Variance reduction + first moment + exponential average of curvature, in an Adam-like loop:* **IVON-PoCoMo**
     (Daheim, Mollenhoff, Ang, Khan, "SVRG and Beyond via Posterior Correction", arXiv Dec 2025, ICML 2026 oral).
     It uses a snapshot, not a table; a diagonal; the exponent 1. A full-matrix version, VON-PoCo, is in its appendix.
   - *SAGA table + a fresh permutation per pass + a preconditioner built from curvature:* **Ehrhardt, Kereta, Schramm**
     (tomography, 2025): preconditioned SAGA with subsets drawn without replacement, diagonal, no moments.
   A sentence such as "the first method that combines variance reduction with a curvature second moment" is therefore
   **false** and must not be written.
2. **The estimator is the best candidate for novelty, and it is a small step.** SAGA under random reshuffling, started
   from a zero table without an initial pass, is published (Ying, Yuan, Sayed), and so is the formula of its bias
   (their Eq. (16)). What was not found is the correction of that bias by the weight `u_t/n`. The weight itself is
   the classical one of sampling without replacement (Des Raj 1956; "sum-and-sample" estimators in machine learning),
   and constant weights between SAG and SAGA are published twice (SVAG, B-SAGA). Verdict: **new use of a known
   identity**, as far as found.
3. **The curvature second moment is known.** Label drawn from the model: Sophia's Gauss-Newton-Bartlett estimator.
   Curvature with the exponent 1/2: "GN^(-1/2)" of Liu et al. 2025, AdaHessian's power k. The step
   `(B + lam I)^(-xi) g` with `1/2 <= xi <= 1`: Martens. Exponential average of the full Hessian: VON.
4. **The gate is known, on a variance-reduced estimator too.** Nitanda (2015) restarts an accelerated SVRG when
   `(v_{k+1}, y_{k+1} - y_k) > 0`, v being the SVRG estimator. This is our test. Only its use inside Adam with a table
   and a matrix metric was not found.
5. **Not found, and small:** the exponent `1 - psi/2` read off the dispersion of the row norms; the share `psi/2` of
   importance refreshes; the sampling of the softmax curvature by pairs of classes. They are laws or implementation
   devices without theory. They should be presented as such, not as contributions.

**What failed or is missing.** The citation index refused most requests (rate limit), so forward citations were read for
seven papers only. One source that may discuss the bias of reshuffled SAGA was not opened: the chapter "Variance-Reduced Methods II:
Random Reshuffling" of Sayed's book. Until it is read, "not found" is the strongest wording allowed for the weight.
(The thesis of B. Ying, Chapter 4, repeats the paper: a search of its extracted text shows the same bias and no weight.)

## 1. Table

| ingredient | closest source | reading | what it has | what it lacks | verdict |
|---|---|---|---|---|---|
| 1a. Table under a fresh permutation per pass | Ying, Yuan, Sayed [ying2017variance], Eqs. (4)-(7) | r p2 | the algorithm, with a linear rate | weight, minibatch, metric | **known** |
| 1b. Table started at zero, no initial pass | same, initialization line; SketchySAGA, Alg. 4 [ax2309_02014]; SAG, Sec. 4.2 [ax1309_2388] | r p2; r p17; r p11 | `grad Q(phi_{0,n}) = 0`; `psi_0 = 0`; `y_i = 0` with division by the number m of rows seen | | **known** |
| 1c. Weight `u_t/n` on the correction | bias formula: Ying et al., Eq. (16); identity: Kool et al., Eqs. (13)-(14), (42) [ax2002_06043], after Raj 1956; constant weights: SVAG [ax1903_09009], B-SAGA [ax1906_01133] | r p3; r p4, t p19; r p2; r p4 | the bias; the weight `1 - sum_{visited} p`; the family from SAG to SAGA | the weight in a table method, varying along the pass | **not found in a table method; new use of a known identity** |
| 2a. Second moment with labels from the model | Sophia, Alg. 2-3 [ax2305_14342] | r p3 | sampled labels, exponential average, first moment | exact expectation, matrix shape, exponent 1/2, variance reduction | **known** (ours is its exact expectation) |
| 2b. Exponent 1/2 on a curvature matrix, or between 1/2 and 1 | Liu, Bansal et al., Alg. 1 [ax2510_13680]; Martens, Eq. (10) and Sec. 11.3 [ax1412_1193]; AdaHessian, Eq. (12) | r p5; r p25, p27; note v2_zoo_precond | `GN^p`, p = -1/2 or -1, in the eigenbasis; `(B + lam I)^(-xi)`; power k of the averaged curvature | | **known** |
| 2c. Exponent `1 - psi/2` from the dispersion of the row norms | none | | | | **not found**; a heuristic law |
| 2d. Exponential average of a full subsampled Hessian | VON [ax1806_04854], Eqs. (7)-(8); VON-PoCo, Alg. 5 [ax2512_01930]; Hessian averaging, Alg. 1 [na2023hessian] | r p4; r p19; r p6 | the averages: diagonal, full, weighted | | **known** |
| 3. Variance reduction in a subsampled-curvature metric | PROMISE [ax2309_02014], SAPPHIRE [ax2501_15941], Mb-SVRN [ax2404_14758], SVRN-HA [ax2206_02702] | r p17; r p6; r p6; r p8 | table or snapshot + subsampled Newton metric | moments, exponent other than 1, reshuffling | **known**; the closest family in performance |
| 3'. Same, with a table and reshuffling | Ehrhardt, Kereta, Schramm [ax2506_04976], Eqs. (7)-(9) | r pp4-7 | SAGA, permutation per epoch, diagonal curvature-type metric | moments, matrix, weight, zero start | **known, diagonal** |
| 4. Variance reduction inside Adam | AdamSAGA [ax2307_12615]; VRADAM [ax2210_05607] | note lit_vr_adaptive | table or snapshot feeding m and v | curvature in v | **known** |
| 4'. Same, with curvature in v | IVON-PoCoMo, Alg. 4 [ax2512_01930] | r p6 | m, average of the Hessian, variance reduction of both | table, permutation, exponent 1/2 | **known with a snapshot** |
| 5a. Softmax curvature sampled by pairs of classes | none | | | | **not found**; the identity is elementary |
| 5b. Batch part uniform, part importance | Schmidt et al. 2015, Sec. 5 [ax1504_04406] | r p6 | SAG: probability 1/2 uniform, 1/2 proportional to `L_i` | permutation part, share set by psi | **variant** |
| 6. Gate on the first moment | O'Donoghue, Candes, Sec. 3.2 [ax1204_3982]; Nitanda, Sec. 5 [ax1506_03016]; FIRE, step F4 [bitzek2006structural] | r p6; r p7; r p2 | the test; the test on an SVRG estimator; velocity set to zero | table, Adam, metric | **known test, new place** |
| 7. Implicit own-row residuals with a table | Point-SAGA, Alg. 1 [ax1602_02442]; SAPA, Alg. 4.15 [ax2308_09310]; dual-free SDCA, Alg. 1 [ax1602_01582] | r p2; r p14; r p2 | proximal step on the drawn row with a table | matrix metric, moments | **known** outside Adam |

## 2. Ingredient by ingredient

### 2.1 The estimator: table, permutation, zero start, visit weight

**Known part.** "SAGA with Random Reshuffling" is a boxed algorithm of Ying, Yuan and Sayed [r p2]: a permutation per
epoch, `w <- w - mu [grad Q(w; x_n) - grad Q(phi_n; x_n) + (1/N) sum grad Q(phi_n; x_n)]`, then the entry n is replaced.
Its initialization is `w_0 = 0, grad Q(phi_{0,n}; x_n) = 0`: a zero table and no initial pass. Theorem: linear
convergence (stated in the abstract; hypotheses not studied here). It is exactly the row `saga_rr0` of the table of
estimators of `v2_zoo_vr.md` (zero table, permutation, weight 1), so the study has already measured it.

**Their bias formula is the starting point of our weight.** Eq. (16) [r p3]: given the past, after i rows of the epoch,

    E[g] = (1/(N - i)) sum_{n not visited} (grad_n(w) - table_n) + (1/N) sum_n table_n,

because the next index is uniform on the N - i rows left (their Eq. (17)). They note that this differs from the
gradient, and answer that the bias vanishes at convergence and does not harm the rate. They do not correct it.
Multiplying the correction by `(N - i)/N` turns the first sum into `(1/N) sum_{not visited}`: this is the visit weight.
The remaining bias comes only from the rows visited in this pass (derived in `v2_design_adam_matrix.md`, Section 4.1).

**The weight is a known identity of sampling without replacement.** Kool, van Hoof and Welling, Eq. (13) [r p4]:

    E f = E_{x ~ p restricted to D \ C} [ sum_{c in C} p(c) f(c) + (1 - sum_{c in C} p(c)) f(x) ],

and Eq. (14) for C = the elements already drawn; Eq. (42) [t p19] for several samples at the end. With `p = 1/n` and C
= the visited rows, the factor is `u/n`. They call it the stochastic sum-and-sample estimator and attribute the
form to Raj (1956) through Murthy (1957) [t, "Relation to Murthy's estimator"]; **neither paper of survey sampling was
opened here**. *Derived here (one line):* in the first pass, with a zero table, our estimator of the data term is their
Eq. (14) with a batch as last draw, except that the visited terms are the values stored when the rows were visited.
In later passes it is the same estimator applied to the differences "current minus table", the visited ones counted as 0.

**Constant weights.** SVAG [r p2]: `x <- x - lambda ((theta/n)(R_i x - y_i) + (1/n) sum_j y_j)`, theta = 1 is SAG and
theta = n is SAGA. B-SAGA [r p4]: weight `1/theta`, theta = n being SAG. In both the weight is a constant and the index
is drawn independently. Ours is SVAG's family with `theta_t = u_t`, moving from SAGA to SAG along each pass.

**Weights that go the other way.** Adjusted Shuffling SARAH (Nguyen, Tran, Nguyen) [r p7, Alg. 1] multiplies the
recursive difference by `(m + 1)/(m + 1 - t)`, which *grows* along the epoch: SARAH accumulates its differences and
the aim there is to give each row the same total weight (their Lemma 2.1). It is the only epoch-position weight found
in a shuffled variance-reduced method. It must be cited, with the difference stated.

**No full gradient under shuffling.** AVRG [r p5, Eqs. (32)-(35)]: SVRG whose full gradient is replaced by the running
mean of the gradients of the previous epoch. Shuffled-SARAH (Beznosikov, Takac) [r p5] and No Full Grad SVRG and SARAH
(Medyakov et al.) [r p5] do the same. All use weight 1 on the correction. "No full gradient computation" is not new.

**First pass.** SAG, Section 4.2 [r p11]: with `y_i = 0`, divide by the number m of rows seen (after Blatt et al. 2007).
SAGA, Section 4 [r p6]: introduce the rows one by one with averages over those seen. Practical SVRG, Alg. 2 [t p4]: a
plain SG step for a row outside the snapshot batch, an SVRG step otherwise. Three answers to the same problem as ours.

**Framework that does not cover it.** SAGA with arbitrary sampling (Qian, Qu, Richtarik) [r p4]: "bias-correcting"
vectors theta with `E[theta_S^i 1(i in S)] = 1` for a *proper* sampling (`p_i > 0` for all i), drawn afresh at each
step. Conditionally on the past, a permutation gives probability zero to the visited rows: it is not proper.

**Analyses under permutations or cyclic orders** (for the related-work paragraph): DIAG [r p8, Eqs. (17)-(20)],
Prox-DFinito [r p4, Alg. 1], cyclic SAGA (Park, Ryu) [abs], RR-SVRG (Malinovsky et al.) [r p5, Table 1, which lists the
known rates], SVRG without replacement for least squares (Shamir) [t]. None has a varying weight.

### 2.2 The second moment

- **Model labels.** Sophia, Algorithms 2 and 3 [r p3]: labels sampled from the softmax of the logits, `B ghat o ghat`,
  `h = beta2 h + (1 - beta2) hhat`, `m` as Adam, step `clip(m / max(gamma h, eps), 1)`. Our S is the exact expectation
  over the label. The step differs by the exponent (1 in Sophia), the clipping and the shape.
- **Why not the observed labels.** Kunstner, Hennig, Balles [t pp2-4]: the empirical Fisher "is not guaranteed to
  capture any useful second-order information"; the statement that Adam uses it is quoted from Adam's paper there.
- **Exponent.** Martens, Eq. (10) [r p25]: `theta <- theta - alpha (B + lam I)^(-xi) g`, `0 < xi <= 1`, with B a diagonal
  estimate of the (empirical) Fisher; Section 11.3 [r p27] discusses xi = 3/4, 1/2 and 1. Our step is this formula, lam
  included, with a full matrix. Liu, Bansal, Morwani, Vyas, Alvarez-Melis, Kakade, Alg. 1 [r p5]: Gauss-Newton
  diagonal in the identity basis or in its eigenbasis, powers -1/2 and -1; in the eigenbasis this is the full-matrix
  power, and they name the model-output matrix "Fisher" and the observed one "empirical Fisher". So "Adam's exponent on a
  curvature matrix" is published, without averaging, momentum or variance reduction in that algorithm box.
- **Averages of curvature.** VON [r p4, Eqs. (7)-(8)]: `mu <- mu - beta (g + lam mu)/(s + lam)`,
  `s <- (1 - beta) s + beta diag(Hessian)`; VOGN, Eqs. (9)-(10), is the per-sample squared-gradient version. IVON [r p3]
  adds the first moment, and says that "there is no square-root over h". Hessian averaging [r p6, Alg. 1, Eq. (9)]
  allows general weights, with full gradients and a line search.
- **Law `p = 1 - psi/2`.** No source was found that sets the exponent from the data. Status: heuristic.

### 2.3 Variance reduction in a curvature metric

SketchySAGA [r p17, Alg. 4] is the closest *benchmarked* relative: zero table, minibatch, subsampled Newton or Nystrom
metric refreshed about once per pass, step from the metric's smoothness. It has weight 1, i.i.d. batches, no moments and
exponent 1. SAPPHIRE [r p6] is its SVRG and proximal version. Mb-SVRN [r p6] states that the rate is robust to the
minibatch size once a Hessian approximation is used: it is
the reference to cite if the report comments on the batch size (theorem not checked here). SVRN-HA [r p8] averages past Hessians and has a globally convergent first phase. Older:
sketched preconditioned SVRG for ridge regression (Gonen et al.) [abs], inexactly preconditioned SVRG (Liu, Feng, Yin)
[r p6, experiments page only]; stochastic L-BFGS with SVRG [note v2_freecurv]. Tables that store points and use the
Hessians: Stochastic Newton (Kovalev et al.) [note v2_base_published; r p4 for the cubic version], SAN [abs], IQN [abs].

**Ehrhardt, Kereta, Schramm** [r pp4-7]: SAGA and SVRG estimators (Eqs. (7), (8); weight n on a sum, that is weight 1),
the diagonal metric of Eq. (9) (harmonic mean of the MLEM scaling and of the inverse diagonal Hessian of the
regularizer), "in each epoch subsets were drawn uniformly at random without replacement" (p. 6), metric updated in the
first three epochs. It starts from one epoch of another algorithm (OSEM), uses 27 subsets, and its submitted algorithms
use SVRG. It is the published proof that table + reshuffling + curvature metric is not a new combination.

### 2.4 Table or snapshot estimators inside Adam

`lit_vr_adaptive.md` holds the detail (AdamSAGA, VRADAM, SVRAMD, alpha-SVRG, SUPER-ADAM, MARS, Sadiev et al.). That note
had read only the abstract of the decisive paper, now opened:

**Daheim, Mollenhoff, Ang, Khan** [ax2512_01930]. IVON-PoCoMo, Alg. 4 [r p6]: at each inner step, for a mini-batch B,
`g~ = g_in - alpha (g_out,B - g_out)`, `h~ = h_in - alpha (h_out,B - h_out)`, `g = beta1 g + (1 - beta1) g~`,
`h = beta2 h + (1 - beta2) h~ + (1/2)(1 - beta2)^2 (h - h~)^2/(h + delta)`, and the step
`m <- m - eta clip((gbar + delta m + alpha (h_out - h_out,B)(m - m_out))/(h + delta))`. The outer quantities come
from a mega-batch. VON-PoCo, Alg. 5 [r p19]: the full-matrix version, `S <- (1 - beta) S + beta N H`, step `S^(-1)`.

| | IVON-PoCoMo | common core |
|---|---|---|
| variance reduction | snapshot (mega-batch), 2 gradients per row | table of residuals, 1 gradient per row |
| sampling | random mini-batches | permutation per pass, weight `u/n` |
| curvature | reparameterization estimate at a perturbed point, itself variance reduced | exact label expectation; not variance reduced on dense data |
| shape, exponent | diagonal (full in VON-PoCo), exponent 1, clipping | full or diagonal, exponent 1/2 or `1 - psi/2` |
| goal | variational posterior, deep networks; logistic regression in accuracy curves | the regularized minimizer to 1e-6 |

They state (p. 6) that to their knowledge no other Newton variant of SVRG corrects the Hessian as theirs does. Our
diagonal second moment on sparse data, read off the table and kept up to date, is a table-based form of a variance-reduced
curvature estimate: they must be cited there.

Yu, Chen, Feng (arXiv:2611.11277, Nov 2026) [note lit_vr_adaptive]: STORM estimator with an Adam-style metric.
"Hessian-driven" there qualifies the acceleration; the metric is built from squared gradients, not curvature.

### 2.5 Sampling

- **Pairs of classes.** `diag(p) - p p^T = sum_{a<c} p_a p_c (e_a - e_c)(e_a - e_c)^T` is the Laplacian of the complete
  graph with weights `p_a p_c`. The identity is elementary (proved in the engine cheapcurv); sampling the edges of a
  Laplacian with positive weights is the principle of spectral sparsification (Spielman, Srivastava [abs]). No paper that
  samples pairs of classes for a multinomial Hessian was found (two web searches). Call it an implementation device.
- **Rows of the curvature drawn by curvature times squared norm:** "block norm squares" sampling of Xu et al.
  [note v2_base_published]. Known.
- **Uniform part plus importance part:** Schmidt et al. 2015, Section 5 [r p6], for SAG: with probability 1/2 uniform,
  with probability 1/2 proportional to `L_i`, "restricted to the examples we have previously seen", credited to Needell
  et al. 2014 for SGD. For a generalized linear model `L_i` is a curvature bound times `|x_i|^2`, close to our law. New
  details only: the uniform part is a permutation, the importance rows only refresh the table, the share is `psi/2`.

### 2.6 The gate

O'Donoghue and Candes [r p6]: restart whenever `grad f(y^{k-1})^T (x^k - x^{k-1}) > 0`. Ours: `<g_t, S_{t-1}> < 0` with
`W_t = W_{t-1} - S_{t-1}`, the same sign. Nitanda, Section 5 [r p7], method R2 for the accelerated mini-batch SVRG
(AMSVRG): "if `(v_{k+1}, y_{k+1} - y_k) > 0`, then we return `y_k` and start the next stage", with
`v_{k+1} = grad f_I(x_{k+1}) - grad f_I(y_0) + v~` [r p3]; experiments on multiclass logistic regression (mnist, covtype)
and rcv1. **So the restart test on a variance-reduced estimator is published since 2015.** Differences: there a restart
also recomputes the full gradient; here only the first moment is set to zero, about every 5 updates (screens of
`v2_accel.md`), inside a matrix metric with a table. FIRE [r p2, step F4] sets the velocity to zero when force times velocity is not positive, in molecular
simulation, also reducing the time step. Cautious optimizers (Liang et al.) [t pp1-2] mask, coordinate by coordinate, the
update of Adam where it opposes the gradient: the closest relative inside Adam. Rest-Katyusha [abs]: scheduled restarts.

### 2.7 Implicit own-row residuals

Point-SAGA, Alg. 1 [r p2]: proximal step of the drawn function from `x + gamma (g_j - mean of the table)`; the new table
entry is the gradient at the *new* point. SAPA, Alg. 4.15 [r p14] writes the gradient at the old point instead (their
Remark 4.16 makes the comparison). Dual-free SDCA, Alg. 1 [r p2]: `alpha_i <- (1 - beta) alpha_i + beta (-grad phi_i(w))`, a
damped table entry. Mini-batch SDCA is in the study as `bp_mbsdca` [note v2_base_published]. If an implicit residual enters
the final method, it must be presented as Point-SAGA's device in another metric. A version inside Adam or inside a
matrix metric was not found, but it was searched by a few queries only.

## 3. The novelty paragraph (proposed text for the report)

> The method assembles known parts. SAGA under random reshuffling from an empty table, without an initial pass, is due to
> Ying, Yuan and Sayed; second moments made of curvature with model labels, their exponential averages and the exponents
> between 1/2 and 1 are found in Sophia, in the variational Newton methods and in the discussion of Martens;
> variance-reduced steps in a subsampled-curvature metric are the subject of PROMISE and of stochastic
> variance-reduced Newton methods; and an Adam-like method that combines a variance-reduced gradient with an exponential
> average of the Hessian exists (IVON-PoCoMo), with a snapshot in place of our table. What we did not find in the
> literature is the weight of the table correction: we multiply it by the share of the rows not yet visited in the
> pass, which removes the part of the reshuffling bias that Ying, Yuan and Sayed identify and leaves only the staleness of
> the rows already visited. The weight itself is the classical one of sampling without replacement; its use in a
> variance-reduced method is, to our knowledge, new, and its effect is established here by experiments, not by a
> convergence proof. The second contribution is empirical: the combination, in the form of Adam's three recurrences, and
> its measured cost on the benchmark.

If the gate is in the final method, add: "The first moment is reset by the gradient test of O'Donoghue and Candes, which
Nitanda already applied to a variance-reduced estimator."

**Do not write:** "first to combine variance reduction and curvature in Adam"; "first variance-reduced method without a
full gradient"; "unbiased estimator" (it is biased by the staleness of the visited rows); "new restart rule"; "optimal
exponent".

## 4. Methods to cite next to the algorithm

- *Estimator:* SAGA [ax1407_0202], SAG [ax1309_2388], Ying-Yuan-Sayed [ying2017variance], SVAG [ax1903_09009], B-SAGA
  [ax1906_01133], Kool et al. [ax2002_06043] (and Raj 1956 once opened), Adjusted Shuffling SARAH [ax2506_12444], No Full
  Grad SVRG [ax2502_14648], Shuffled-SARAH [ax2111_13322].
- *Second moment:* Adam, Sophia [ax2305_14342], AdaHessian, VON/Vadam [ax1806_04854], IVON [ax2402_17641], Martens
  [ax1412_1193], Kunstner et al. [ax1905_12558], Liu et al. [ax2510_13680].
- *Whole:* **IVON-PoCoMo [ax2512_01930]**, **PROMISE [ax2309_02014]**, **Ehrhardt et al. [ax2506_04976]**, AdamSAGA
  [ax2307_12615], VRADAM [ax2210_05607], SVRN [ax2206_02702], Mb-SVRN [ax2404_14758], SAPPHIRE [ax2501_15941].
- *Sampling:* Schmidt et al. 2015 [ax1504_04406], Xu et al. 2016.
- *Gate, if used:* O'Donoghue-Candes [ax1204_3982], Nitanda [ax1506_03016], Cautious optimizers [ax2411_16085].
- *Implicit residual, if used:* Point-SAGA [ax1602_02442], SAPA [ax2308_09310], mini-batch SDCA [ax1507_08322].

**Consequences for the experiments (suggestions).** (a) The ablation "weight 1" (`saga_rr0`) should be labelled in the
report as *the published algorithm of Ying, Yuan and Sayed in our metric*: it is the control that isolates the only new
piece. (b) IVON-PoCoMo is a published Adam-like relative that the benchmark does not contain, as far as this note's reading
of the lineages goes; a referee will ask for it. It targets generalization and pays two gradients per row, so it is
unlikely to threaten a target (guess, not measured).

## 5. Searches and limits

- arXiv API, about 100 queries on 24 Dec between 19:13 and 19:31 (title and abstract fields): shuffling or reshuffling or
  "without replacement" with variance reduction, SAGA, SVRG, SARAH, Newton, preconditioned; Adam with SAGA, SVRG,
  variance reduction, Hessian; natural gradient with variance reduction; K-FAC with SVRG; restart with SVRG, SAGA, Adam;
  importance sampling with reshuffling; stochastic proximal point with variance reduction; most repeated for 2024-2026.
  An empty answer of this API means little: long conjunctions often return nothing.
- Nine web searches (weight by unvisited rows, twice more in other words; variance-reduced Adam with curvature, twice;
  softmax Laplacian, twice; restart; FIRE). No request mentioned the study.
- Citation index: forward citations read (titles only, filtered by keywords) for arXiv 1708.01383, 2512.01930 (none
  listed), 2309.02014, 2501.15941, 2307.12615, 2104.12112, 1903.09009; refused for the others.
- **"Song et al., SVRG with K-FAC"**, named in the task, was not found; no claim is made about it.
- Not opened: Raj 1956, Murthy 1957, Needell et al. 2014, Blatt et al. 2007; Sayed's chapter; k-SVRG beyond
  a text search; SAN, IQN and Rest-Katyusha beyond the abstract. FISMO (arXiv:2601.21750) was met in the searches and not
  read.
- Theorems of the cited papers were not checked: this note compares algorithms, not rates.
- No other agent has reviewed this note. Venues and page numbers of the bibliography come from the arXiv record, from
  Crossref or from the paper's own header, as said in each entry.
