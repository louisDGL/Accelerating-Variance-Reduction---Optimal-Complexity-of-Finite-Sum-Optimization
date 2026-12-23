# Second round, lineage zoo_precond: published variants of Adam that change the second moment (round 1)

Written on 23 Dec 2026 from 22:40, as the work went. Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic, open, refuted. Kinds of
figures: "one run", "tuning seed 0" (design runs, never a reporting seed), "ten-seed median of the registered
procedure" (the evaluator's, or mine through the driver of the private copy: said each time).

## 0. Overview (updated as the work goes)

**Task.** (a) Write from their papers, as method files of role `published` (methods to beat, A6.2), four published
variants of Adam that change the second moment: AdaHessian, Sophia, Shampoo, SOAP; submit them to the evaluator.
(b) Feed the most promising one with the SAGA table with visit weights of `adam_visit` and submit it as a candidate
with its true label.

**State at the time of writing.** Section 7 (log) is the running record; this section is rewritten at the end.

## 1. Sources read (rendered pages, PDFs downloaded from arXiv on 23 Dec 2026)

- **AdaHessian**: Yao, Gholami, Shen, Mustafa, Keutzer, Mahoney, arXiv:2006.00719v3 (AAAI 2021). Page 6: Hutchinson
  `D = diag(H) = E[z o (Hz)]`, Eq. (9), z Rademacher. Page 7: Algorithm 1; spatial averaging Eq. (10) with a block
  size b; Hessian momentum Eq. (11); Eq. (12): `m_t = (1 - b1) sum b1^(t-i) g_i / (1 - b1^t)`,
  `v_t = (sqrt((1 - b2) sum b2^(t-i) D_i^(s) o D_i^(s) / (1 - b2^t)))^k`, `theta_t = theta_{t-1} - eta m_t / v_t`;
  "one Hutchinson step per iteration", cost "one Hessian matvec ... equivalent to one gradient backpropagation".
  Page 16: settings per task: block size 9 / 32 / 4 / 1, k = 1 (images, translation, GLUE) or 0.5 (language model,
  recommendation system), betas those of Adam for the task (0.9, 0.999 or 0.98), lr 0.15 (ResNet). Algorithm 1
  prints no epsilon.
- **Sophia**: Liu, Li, Hall, Liang, Ma, arXiv:2305.14342v4 (ICLR 2024). Page 3: Algorithm 1 (Hutchinson), Algorithm
  2 (Gauss-Newton-Bartlett: labels sampled from the softmax of the logits of a minibatch, `ghat` = gradient of the
  mean loss with the sampled labels, return `B ghat o ghat`), Algorithm 3 (Sophia: `m_t = b1 m + (1 - b1) g`; if
  `t mod k = 1`: `h_t = b2 h_{t-k} + (1 - b2) hhat`; weight decay; `theta -= eta_t clip(m_t / max(gamma h_t, eps),
  1)`). Page 6: Eqs. (5), (6). Page 10: `b1 = 0.96, b2 = 0.99, eps = 1e-12`, Hessian every 10 steps, Sophia-G with
  the GNB estimator on 240 of the 480 examples of the minibatch, `gamma = 0.05` for Sophia-G (0.01 for Sophia-H);
  "two key hyperparameters, gamma and the peak learning rate"; cosine schedule with warm-up.
- **Shampoo**: Gupta, Koren, Singer, arXiv:1802.09568v2 (ICML 2018). Page 3: Algorithm 1 (matrix case: `L_0 = eps
  I_m, R_0 = eps I_n`, `L_t = L_{t-1} + G_t G_t^T`, `R_t = R_{t-1} + G_t^T G_t`, `W_{t+1} = W_t - eta L_t^(-1/4) G_t
  R_t^(-1/4)`). Page 12 (Section 5): a diagonal variant for a dimension above "around 1200". Page 13: two
  adjustments in their experiments: the roots recomputed "once in every 20-100 steps", momentum `alpha = 0.9` on the
  gradient in the step; learning rates explored between 0.01 and 10. Page 14: default learning rate 1.0 (LM1B).
  No value of eps is printed.
- **SOAP**: Vyas, Morwani, Zhao, Kwun, Shapira, Brandfonbrener, Janson, Kakade, arXiv:2409.11321v2 (ICLR 2025). Page
  6: Algorithm 3 (SOAP for an m x n layer: `G' = Q_L^T G Q_R`, `M = b1 M + (1 - b1) G`, `M' = Q_L^T M Q_R`,
  `V = b2 V + (1 - b2) G' o G'`, `N' = M'/(sqrt(V) + eps)`, `W -= eta Q_L N' Q_R^T`, `L = b2 L + (1 - b2) G G^T`,
  `R = b2 R + (1 - b2) G^T G`, every f steps `Q <- Eigenvectors(P, Q)`), Algorithm 4 (one power step and a QR
  decomposition); first eigenvectors by an eigendecomposition (item 2). Page 7: identity rotation for huge
  dimensions; with both rotations the identity "we would recover Adam" (item 3); bias corrections as AdamW (item
  4). Page 18: `b1 = 0.95`, `eps = 1e-8`, warm-up then cosine. Pages 19-20: lr swept over {0.1, ..., 3.16e-4}; at
  the smaller batch `b2 = 0.99` (swept over {0.95, 0.99}); preconditioning frequency 10.

## 2. Implementations (private copy of zoo_precond; copies under adam/dev2/zoo_precond/)

One engine `_zp_pub.py`, one thin method file per method. Every method gets the minibatch gradient of F on the
common batch stream of the harness (`core.batches`, "iid", b = 128) and differs only by its preconditioner.

| file | role | what is charged | fixed constants (source) | tuned (box centre) | default rule |
|---|---|---|---|---|---|
| `zp_adahessian` | published | 2b gradients per update (gradient + one Hessian-vector product, `prob.hess_vec_residuals`) | b1 0.9, b2 0.999, block size 1 (p. 16), no eps (guard 1e-30) | lr (0.15, p. 16), k (0.5, ratio 2: 0.25, 0.5, 1) | (0.15, 1) |
| `zp_sophia` | published | b per update + b/2 every 10 updates (the GNB backward pass: residuals of the subset requested again) | b1 0.96, b2 0.99, eps 1e-12, k 10, GNB on half the batch (p. 10) | lr (1e-3), gamma (0.05, p. 10) | (1e-3, 0.05) |
| `zp_shampoo` | published | b per update; factors built from G (no data access) | roots every 50 steps, momentum 0.9 (p. 13), diagonal R above d = 1200 (p. 12), constant eta | eta (1, p. 14), eps (1e-4: not printed) | (1, 1e-4) |
| `zp_soap` | published | b per update; factors from G | b1 0.95, eps 1e-8 (p. 18), f 10 (p. 7), identity rotation above 1200, bias corrections | lr (1e-3), b2 (0.98 log1m: 0.96, 0.98, 0.99; pp. 19-20) | (1e-3, 0.99) |

Adaptations, each said: the step law of AdaHessian, Sophia and SOAP is the schedule that the protocol fixes for
minibatch Adam (`lr/(1 + t b/n)`, Section 6 item 12, as `adam.py`) instead of each paper's warm-up and cosine (which
needs a horizon); Shampoo keeps its constant eta (Algorithm 1). Sophia: the regularizer is inside F, so its exact
Hessian `lam` is added to `hhat` and there is no decoupled weight decay. The boundary of SOAP (first step) is fed
then eigendecomposed. No gauge projection for the published methods.

**Check of the switch setting that is Adam** (`_zp_pub.PLAIN`: SOAP with the rotation off, minibatch, iid,
(0.9, 0.999, 1e-8), schedule `inv`): see Section 7.

## 7. Log (times of Paris)

- 22:38 start; 22:40-22:45 papers downloaded and read on the rendered pages (Section 1).
- 22:47 engine and four method files written; pilot job (tuning seed 0, four datasets, lr scans of the published
  methods and of their table-fed versions, check of PLAIN against `adam.py`) submitted.
