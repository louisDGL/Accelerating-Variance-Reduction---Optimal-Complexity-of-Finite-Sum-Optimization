# Literature: Adam / Shampoo / Muon as one family, and the finite-sum state of the art (agent L4)

Status of this file: FIRST VERSION (written 15:40 CET, being completed). Part A verdicts are provisional until the
"final" marker below; Part B is filled in by a second pass.

Labels: **[rendered]** formula or statement read on a rendered page (pdftoppm -r 110); **[text]** read in pdftotext
output only; **[abs]** title/authors/date checked on the arXiv API entry only; **[repo]** taken from the project's
records (`muon/literature_check.md`, `bibliography/bias_law_literature_*.md`), not re-opened.

## Part A. The matrix family (hypothesis H6)

### A.1 What is published about the family itself

- **Bernstein, Newhouse, "Old Optimizer, New Norm: An Anthology", arXiv:2409.20325 (v1 30 Sep 2024)** [rendered p. 5;
  text p. 1]. Story II, Eqs. (12)-(16): Shampoo `L_t = L_{t-1} + G_t G_t^T`, `R_t = R_{t-1} + G_t^T G_t`,
  `W_{t+1} = W_t - eta L_t^{-1/4} G_t R_t^{-1/4}`; "If we disable the accumulation, setting `L_t = G_t G_t^T` and
  `R_t = G_t^T G_t`, Shampoo reduces to" `W_t - eta (G_t G_t^T)^{-1/4} G_t (G_t^T G_t)^{-1/4} = W_t - eta U_t V_t^T`
  (Eqs. 15-16), and Adam with `beta1 = beta2 = 0` is sign descent (Story I). Abstract/intro (p. 1): "EMA can then be
  thought of as 'smoothing out' the algorithm, or making it more robust to mini-batch noise, although nailing down the
  precise role of EMA is perhaps still an open problem." Note: in the published Shampoo box the accumulators contain
  the current gradient `G_t`.
- **Eschenhagen, Cai, Lee, Shi, "Clarifying Shampoo: Adapting Spectral Descent to Stochasticity and the Parameter
  Trajectory", arXiv:2602.09314 (v1 10 Feb 2026)** [rendered pp. 3, 7, 8]. Section 2 is titled "Shampoo : Muon ::
  Adam : Signum"; Eq. (10): `L_t^{-p} M_t R_t^{-p} = L_t^{-p} (M_t M_t^T)^{1/4} U_t V_t^T (M_t^T M_t)^{1/4} R_t^{-p}`,
  "Left Adaptation x Muon x Right Adaptation", `M_t` the EMA of the gradient; Eq. (9): Shampoo with
  `beta1 = beta2 = eps = 0`, `p = 1/4` recovers spectral descent (one-sided, `p = 1/2`, similarly). Section 4.2
  (p. 7): Adam as Signum times an element-wise "variance adaptation" (Prop. 4.1 = Balles-Hennig Lemma 1,
  `gamma_i = E[g_i]^2/E[g_i^2]`), its one-sided matrix analogue Prop. 4.3 (`A = (grad L grad L^T)^{1/2} E[G G^T]^{-1}`),
  matrix whitening Def. 4.4 / Cor. 4.5; Section 4.3 (p. 8): Def. 4.6 "time-averaged orthogonality in expectation"
  `EMA_t(E[G_t G_t^T]) = I_m`, `EMA_t(E[G_t^T G_t]) = I_n`; Prop. 4.8: "instantaneous" KL-Shampoo converges to spectral
  descent for a fixed `G`. All statements concern what the preconditioner estimates (first/second moments of the
  stochastic gradient); none concerns the mean of the step at a minimizer, a third moment or a limit point.
  **This is the published form of the H6 analogy** (with memory), without any bias analysis.

(continued below)

## Part B. Finite-sum competitors

(in progress)
