# Prior art of the final form of the method (engine `_ct_adam12.py`, 25 Dec 2026)

Continues `v3_prior_art.md` [v3], `v3_prior_art_parts.md` [parts] and `v3_prior_art_integration.md` [integ]; what they say is not repeated. It treats what is new
since then, gives the verdict on the whole, and lists the sentences of the report that no longer hold. No numerical experiment; one toy check of algebra (Section 2).

Reading labels: **[r pN]** page N of the PDF rendered as an image and read for this note; **[t pN]** extracted text only; **[abs]** abstract or record only; **[v3]**, **[parts]**, **[integ]** read
by an earlier agent, not reopened. *Derived here* = a short computation of this note, reviewed by nobody. "Not found" = not found by the searches of Section 7, never "does not exist".
Entries: `adam/dev2/prior_art/refs_v12.bib`. Text for the report: `adam/dev2/prior_art/related_v12.tex` (one page, builds).

## 0. Overview

**Verdict in one sentence.** For a reader who knows NIM and Adam: *after its first pass the method is the incremental Newton method NIM run with batches in a new random order, with a light momentum, a shorter step, only a part of the
curvatures refreshed and some rows read again early; its first pass is an online Newton method with a prior; from Adam it keeps the loop, the first moment and its bias correction, not the second moment.*

**Scope.** The dense engine only. The docstring names a shape for sparse data, `_ct_adam12_sparse.py`, which was not in the repository on 25 Dec at 15:40; if it keeps a diagonal under Adam's square root, the verdict does not cover it and [parts], Section 3, still applies to its implicit residual.

**Four findings that change the text of the report.**

1. **The batch form of NIM is itself published, twice.** Stochastic Newton (Kovalev, Mishchenko, Richtarik 2019), Algorithm 1 [r p3], is NIM with a random subset of any size at each step and unit step; NIM's own experiments use batches [t p6] and its Section 4.3 [r p5]
   stores a few scalars per row for linear models. So "NIM with batches (derived here)" in `sec_algo.tex` must become a citation of both.
2. **With beta2 gone, nothing of Adam's second moment is left.** The sentences "both averages of Adam are fed by one table" and "running average of the curvature" are out of date. A preprint of 10 Dec 2026, NOAH (Lim, Liu, Tang), presents "Adam with a full matrix": cite it, and do not call ours "the matrix version of Adam".
3. **"The rows read stand for all the rows" in the first pass is known in every form** (SAG, DynaSAGA, Ada Newton, incremental Newton), and *NIM started empty already does it*, with the ridge multiplied by n / (rows read) *(derived and checked, Section 2)*.
4. **"Largest changes first" has a precise relative that no note had named**: the lazy update of `A V A^T` in linear programming (Cohen, Lee, Song), with a tolerance and the largest relative changes first.

**What remains not found:** the visit weight in a table method; rows read again by path travelled against a radius; the payment rule as a whole (budget, unbiased draws, then largest first with a limit on the total). The exponent that grows, the third item of [integ], has left the method: **delete it everywhere**.

## 1. Table: ingredients that are new since the notes

| ingredient | closest published method, and reading | the same | different | verdict |
|---|---|---|---|---|
| No beta2: H is the mean of the curvatures of the table | NIM, Alg. 1 [integ]; Stochastic Newton, Alg. 1 [r p3] | mean over the data, matrix, no square root, no average over time | here a part of the curvatures is stale on purpose | **known** |
| Table entry = residual + one weight per pair of classes + log-probabilities | NIM, Sec. 4.3 [r p5]: one scalar per row, two classes; CIAG, Eqs. (24)-(27) [parts] | compact storage for linear models | softmax by pairs of classes, nonnegative weights kept apart from the log-probabilities | **known principle**; the pair form is a device |
| Tracked prediction `G <- G - eta m + innovations` | SGDHess, Alg. 1 [r p5]: `g <- (1-a)(g + Hess (x_t - x_{t-1})) + a grad`; SUCAG, Eqs. (7)-(8) [parts]; residual update of conjugate gradients (textbook) | the estimate is moved by the Hessian along the step | Hessian of the table, not of the batch; no product is needed because the step solves `(H + lam) N = m` | **elementary identity**; do not present as a contribution |
| Payment, first pass: unbiased random thinning | NEWTON-LEARN, Alg. 1; Wangni et al., Prop. 1 [parts] | unbiased changes of per-row curvatures; probability min(1, size / threshold) | size = change x length squared; the probability is raised to keep the weights nonnegative | **known in two halves** |
| Payment, later: tolerance, then largest first | **Cohen, Lee, Song, Alg. 3 [r, page printed 25]**; FedNL with Top-K [r p10, t p26] | weights of `A V A^T` updated from the largest relative change down, those below a tolerance left | theirs maintains an inverse and is exact at the query; ours works under a budget per row read and leaves the error in H | **known principle, new place** |
| The floor `mass` on the total curvature | Bercu, Godichon-Baggioni, Portier, Eq. (3.7) [r p5]: weight max(a_n, c / n^beta) for each row; FedNL, option 2: `H + l I`, l = size of the missing part [r p10] | protection against a curvature that is too small | on the total (a trace), by choosing which entries to pay; no guarantee | **variant**; the rule itself not found |
| Prior worth D rows, shaped like the second moment | online natural gradient = extended Kalman filter, `J_0` = inverse covariance of a prior (Ollivier, Thm 2 [r p13]); g-prior: covariance `g phi (X^T X)^{-1}`, g "acts as an inverse prior sample size" (Sabanes Bove and Held, Eq. (4) [r p3]) | a prior counted in rows, with the shape X^T X | weight D/(D + N), rescaled to the trace of H | **known** |
| First pass = Newton with the curvature of the rows seen | **incremental Newton, Eqs. (2.2)-(2.6) [r p4, p5]**; stochastic Newton algorithm [integ]; FOLKLORE for multiclass online regression [r p6]; hybrid stochastic Newton (2025), Eqs. (6)-(9) [r p4] | step with the inverse of the accumulated curvature, one pass | table, momentum, step longer than 1/t, ridge `guard` / N | **known** |
| Rows not read represented by all the rows read (possible change) | SAG, Sec. 4.2 [v3]; DynaSAGA, Alg. 2: `A = sum alpha_j / M(t)` [r p4]; Ada Newton [integ]; batch expansion [r p4]; NIM's empty start [r p5] | means divided by the number of rows seen | nothing of substance | **known** |
| Batch rule max(128, min(n/40, D/4)) | Mb-SVRN, Thm 1 [r p6]: same local rate up to b of order n / (alpha log n); optimal batch of SAGA, Eq. (22) [r p7], which grows like n; NIM: best size 100 for its problem (12) [t p6] | a batch may grow with n and with the quality of the metric | our constants come from the development sets | **rule of thumb** |
| Lower bound on the rows read | Section 3 | | | **known**; nothing to claim |
| Step at most 1/2, proportional to b/n | Mb-SVRN, Remark 3 [integ] | the law | constant 5 | **known** |
| Conjugate gradients, one block per class | block Jacobi preconditioning (textbook, no source opened) | | started from the previous solution | **known** |

## 2. Three identities *(derived here; checked to 1e-15 on a random problem, K = 3, d = 4, n = 60: `adam/dev2/prior_art/check_identities_v12.py`)*

Write q_i for the second-order model of row i at its last visit. Take beta1 = 0, step 1, every curvature paid at each update, no prior, no `guard`, no row read twice in a pass.

- **(A) Later passes**, weight 1/n for each row read (instead of u/(n b1)): `W_new = argmin (1/n) sum_i q_i + (lam/2)|W|^2`. This is Stochastic Newton and NIM with batches, up to the order of the rows.
- **(B) First pass**, table divided by the number N of rows read: `W_new = argmin (1/N) sum_{read} q_i + (lam/2)|W|^2`. This is Eq. (2.6) of the incremental Newton method, first cycle, plus the ridge.
- **(B') NIM started from an empty table** (its Section 4.1, third strategy) divides by n: it is (B) with the ridge `lam n / N`. For lam = 1/n this ridge is 1/N, the same law in N as our `guard` rule. So the possible change of the first pass brings the
  engine *closer* to NIM. What stays ours there: the prior, `guard`, the step rule, the thinning.

With the present first pass (weight u/(n b1)) the rows not read are represented by the last batch only: this is the sum-and-sample estimator of [v3], Section 2.1. **If the change is made, the visit weight acts only from the second pass on**; every sentence about it, and the use of note T7 for it, must say so.

## 3. How many rows must any method read?

- **Half of the rows, for a small gap.** Arjevani and Shamir, Section A.3.1 [r p20], `f_i(w) = -delta_i w_1 + (lam/2)|w|^2`, delta_i random signs: a method that has read at most floor(n/2) rows cannot reach a relative gap below a universal constant, in mean. The argument only uses that the
  signs not read are unknown, so it holds for any oracle, ours included. It is a worst case over a family, not a statement about a given data set.
- **The second term of their Theorem 2 [r p6] does not apply to us.** `Omega(n + sqrt(n mu / lam) log(...))` with a second-order oracle needs Assumption 1 [t p5]: matrices built from the last floor(n/2) Hessians at most. NIM and our engine use all n. (It also needs row indices chosen blindly; ours are not.)
- **Agarwal and Bottou**, Theorem 1 [r p4]: no progress before n calls. Their arXiv record carries an erratum and announces work on randomized methods [abs]: cite it only as history.
- **Coarse gaps need fewer rows.** Woodworth and Srebro [r p7]: once the gap is of order `L^2 / (lam m)` or larger (m rows), the known lower bound is `1/(lam eps)`, without m. So "no method can do it in less than one pass" is **false as a general sentence**; a gap must be given.
- **One pass is enough for the statistical error.** Streaming SVRG [r p8; t p6] reaches the leading error of the exact minimizer in one pass. DynaSAGA: in 2n steps [r p5].
- **The formula to use for the first pass.** DynaSAGA, Eq. (8) [r p4]: going from m to n rows costs at most `((n - m)/n) H(m)`. With `H(m) = c/m` this is `c (1/m - 1/n)` *(derived here)*: the gap left by the exact minimizer over m of the n rows, an upper bound, not a limit for every method.
  A lower bound for every method on a given softmax problem was not found; that is the theory agent's question.

## 4. Published after 2024 and close to "faster than Adam" on convex problems

| paper | what it is | reading | consequence |
|---|---|---|---|
| **NOAH**, Lim, Liu, Tang, Dec 2026 | Adam with the full matrix `Sigma` of averaged `g g^T`; step `(R + lam I)^{-T} m`, R the Cholesky factor; exact gradients, synthetic logistic regression | r p1, t pp2-5 | cite; it keeps the exponent 1/2 and squared gradients, has no table |
| SM-EM, Polson and Sokolov, Feb 2026 | full-batch weighted least squares from a mixture representation, compared with tuned Adam on ill-conditioned logistic regression | r p11, t | the claim "beats tuned Adam on logistic regression" is not new in itself |
| IVON-PoCoMo, Dec 2025; SAPPHIRE, Jan 2025 | [v3] | [v3] | as before |
| Hybrid stochastic Newton, Dec 2025; masked stochastic Newton, Feb 2026 | one pass, curvature of the rows seen; the second reduces the cost per row | r pp4-5; t pp1-4 | relatives of the first pass |
| Incremental Gauss-Newton, 2024; LISR-1, 2024; SLIQN, 2023 | incremental, superlinear, a matrix or its factor per component | abs, t | same family as NIM, memory of order n D^2 for the last two |
| Trainable Optimizer, 2025; CAO, 2025 | general optimizers compared with Adam | abs | not needed |

No paper of 2024 to 2026 with a table of per-row curvatures inside an Adam-like loop was found.

## 5. What may be written

**The paragraph.** "The method is an incremental Newton method written in the loop of Adam. Its table, its matrix and its step are those of NIM and of Stochastic Newton; its first pass is an online Newton method. It adds a weight for the rows not yet read, a rule that decides which stored rows are too old, and a rule that
pays only a part of the curvature. We did not find these three rules in the literature in this place; each has a known relative. The contribution is the assembly, and the measurement of what it costs against a well-tuned Adam."

| may be written | may not be written |
|---|---|
| "we did not find ..." for the three rules above | "a new Adam", "Adam with a better second moment", without the sentence that the step is Newton's |
| "keeps the loop, the first moment and the bias correction of Adam" | "both moments of Adam are averages over the data" (the second is no longer a moment in Adam's sense) |
| "more efficient than a well-tuned Adam **on this class of problems, at this gap, in this count**", if the test says so | "faster than Adam" alone; the development figures in seconds go against it at a gap of 1e-3 (`v3_r3_compiled.md`, for the previous engine) |
| "the first pass follows the incremental Newton method and the stochastic Newton algorithm" | "a new first pass", "new growing sample", "a new prior", "optimal in one pass" |
| "a few rules reduce the curvature work" | "first lazy or partial Hessian for this model"; "unbiased" without "in the first pass, and for the changes above the tolerance" |

**Sentences to correct in the report** (read today, not edited): `sec_intro.tex`, line 13 ("Its second average receives the mean curvature") and the related work of line 34 ("feeds both averages of Adam from one table"); `sec_algo.tex`, lines 85-90: "derived here" (finding 1), theta,
and "an exponent of V that grows" (no longer in the method). The novelty paragraphs of [v3], Section 3, and [integ], Section 6, are replaced by the one above.

## 6. Baselines that a hostile reviewer would ask for (at most five, outside the closed list)

| | method | why | public code | cost for us; my opinion |
|---|---|---|---|---|
| 1 | **Stochastic Newton algorithm, one pass** (Bercu et al.; averaged and softmax version of Boyer and Godichon-Baggioni) | the published form of our first pass; it aims at the statistical error in one pass, where Adam is strongest | yes for the 2026 masked version, `github.com/guillaume-salle/SNA` (named in the paper; page answers; code not opened) | a few lines from our engine; **the most useful one** |
| 2 | **Full-matrix Adam (NOAH)** | separates "a matrix" from "a table": is Adam plus a matrix enough? | none seen in the paper's text | a few lines when D <= 1024; full-batch in the paper, so a batch version is ours and must be labelled so |
| 3 | **IVON** (or IVON-PoCoMo) | the Adam-like method whose second moment is a curvature | IVON: package `ivon-opt`; PoCoMo: the paper says "on GitHub", link not found | made for deep networks, noise in the weights; expected far from 1e-6 (guess) |
| 4 | **Cyanure, solver qning-miso** (Mairal) | compiled solver for ridge logistic and multinomial regression: the natural question on *seconds* | yes, package `cyanure` (C++; documentation seen in search results only) | needs a build and its own timing; most relevant to the claim in seconds |
| 5 | **SAN** (Chen, Yuan, Garrigos, Gower) | incremental Newton with memory and step cost of a first-order method on linear models | yes, `github.com/nathansiae/Stochastic-Average-Newton` (named in the paper; not opened) | two classes in the paper; one row per step |

Not proposed: **Stochastic Newton of Kovalev et al.**, because `bp_nim` with batches is the same update in a cyclic order (say so in the roster: "NIM / Stochastic Newton"); its random-subset form is dismissed in `v2_base_published.md` from the paper's figure, without a run. **SLIQN and IQN** (public code for SLIQN): one D x D matrix per row,
about 36 GB for w8a. **SVRN-HA, Ada Newton**: already tried by the study, no target lowered. **SAPPHIRE**: for smooth problems the family of SketchySVRG. **DynaSAGA**: a growing sample for SAGA; expected to have SAGA's rate once all rows are in (not measured).

The design closes soon: items 1 and 2 cost little and answer the two sharpest questions; the others can be named as not compared.

## 7. Searches and limits

- About 20 web searches and 12 queries of the arXiv interface (2024-2026): incremental and stochastic Newton, stochastic average Newton, growing samples, one-pass and online multiclass regression, partial or lazy Hessian for generalized linear models, inverse maintenance, lower bounds for finite sums, Hessian-corrected momentum, Kalman filter and
  natural gradient, matrix versions of Adam, solvers for the last layer, solvers "faster than Adam", public codes. Queries used general terms only. Queries without a relevant title: incremental + Newton 2024-2026 beyond the two papers of Section 4; variance reduction + second-order + Adam; last layer + convex + second-order; growing sample.
- **Not opened:** Zellner 1986; Bertsekas 1996 on the extended Kalman filter (its two public copies did not download; known here through Ollivier and the incremental Newton paper); Karmarkar's and Vaidya's partial updates, which Cohen, Lee and Song build on; the code of any package; Jezequel et al. 2021 beyond extracted text. Citation indexes were not queried.
- **Not checked:** the theorems and proofs of the cited papers; the derivations of Sections 2 and 3 have no second reader (Section 2 has the numerical check).
- The first pass and the batch rule may still change: the sentence concerned is marked CONDITIONAL in `related_v12.tex`; in this note, see Section 2.
- No result of a published method on a fresh dataset of the study was looked for or used.
