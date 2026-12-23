# Second round, lineage zoo_precond: published variants of Adam that change the second moment (round 1)

Written on 23 Dec 2026 from 22:40, as the work went. Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic, open, refuted. Kinds of
figures: "one run", "tuning seed 0" (design runs, never a reporting seed), "ten-seed median of the registered
procedure" (the evaluator's, or mine through the driver of the private copy: said each time).

## 0. Overview (state at 23:25; rewritten at the end)

**What the lineage found.**
1. *The four published variants of Adam that change the second moment, run as published (minibatch gradient, no
   variance reduction), do not reach 1e-6 within 100 passes on any dataset but one* (evaluator, ten-seed medians of the
   registered procedure): AdaHessian 0 of 11 datasets run reach, Sophia 0 of 10, Shampoo 0 of 11, SOAP 1 of 11
   (mushrooms, 96.5 passes, 8/10 seeds). **None lowers a target** (Section 4.1). They are measured methods to beat
   (A6.2) and they raise no bar, as the protocol expects of minibatch Adam (Section 6, item 12).
2. *Fed with the visit-weighted SAGA table of `adam_visit`, the SOAP rotation is the published idea that works*: Adam
   run in the eigenbasis of two exponential averages of `g g^T` and `g^T g` (Shampoo's factors of the estimator
   itself, no data access, **no matrix pass**). In a pilot (tuning seed 0) it was the only one of the four that reached
   1e-6 on mushrooms, phishing, ijcnn1 and w8a; table-fed Shampoo, Sophia and AdaHessian reached ijcnn1 only.
3. **Best method: `zp_soap_visit` (label strict), evaluator's count 8 of 13 at lam = 1/n** (12 datasets run at 23:25,
   MNIST pending): below the target on codrna 3.5, shuttle 57.5 (9/10), ijcnn1 4.5, protein 27, seismic 5.5, connect4
   5.5, rcv1 6.5, realsim 6.0 (ten-seed medians of passes, zero matrix pass); not on mushrooms 25 (13.18), phishing
   18.5 (12.54), w8a 30.5 (20.68), sensorless (fails). Its version 2 `zp_soapf_visit` (full-matrix rotation when
   K d <= 600, beta2 = 1 - 4b/n) is at 8 of 9 run (phishing 12, shuttle 35, protein 20 (9/10), realsim 5.5 better than
   version 1; mushrooms fails 5/10: the geometric cooldown freezes 5 seeds between 1.5e-6 and 2e-5).
4. *Ingredients for the integrators* (Section 5): the SOAP rotation of the table estimator (a full-matrix metric for
   free on K = 2 data, protein from failing to 27 and w8a from failing to 30.5 passes against the same estimator
   without rotation, seed 0 pilot); the full-matrix version for small K d (shuttle 57.5 -> 35); the rule
   beta2 = 1 - 4b/n (phishing 18.5 -> 12); the fast cooldowns (q = 0.37 selected on six datasets: the box of q should
   reach lower).
5. *What failed*: every published form without a table (item 1); table-fed AdaHessian and Sophia (diagonal
   curvature: ijcnn1 only); the full-matrix rotation on protein (K d = 1068: 45 passes against 25 with the Kronecker
   pair, seed 0) and on sensorless (gap 0.1); sensorless with every variant (best final gap 2e-4).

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

## 3. Pilot on tuning seed 0 (design runs; one run per configuration; stall rule of the harness on)

Command (one cluster job, private copy): `python3 work/pilot.py p1 mushrooms,phishing,ijcnn1,w8a both` (lr scans,
ratio 4, seven values, the second hyperparameter at its centre; the table-fed versions with est "visit", gauge, and
either a constant step or the cooldown q = 0.85). Summary: `python3 work/summ.py work/pilot_p1.jsonl`. Kind: one run
per configuration, seed 0, development data.

**Check of `_zp_pub.PLAIN` against `adam.py`** (same job; seed 10, lr 1e-3, 3 passes): largest absolute difference
of the final iterates **0.0** on mushrooms (190 updates) and on rcv1 (474 updates), same gradients charged
(24,320 and 60,672). Numerical, exact. (Also 0.0 for the setting `algo "adam"`.)

**Published forms (minibatch gradient, no variance reduction): none reaches 1e-6** on the four datasets with any
of the seven learning rates (as expected, and as the protocol says of minibatch Adam, Section 6 item 12). Smallest
final gap over the scan (passes at the end of the run): AdaHessian (k = 1) 6.6e-4 mushrooms, 4.7e-4 phishing, 1.2e-4
ijcnn1, 9.5e-3 w8a; Sophia 1.6e-5, 7.5e-4, 2.9e-4, 2.3e-3; Shampoo 2.2e-4, 6.1e-4, 9.0e-5, 1.7e-3; SOAP **2.7e-6**
(mushrooms, lr 0.064, 43 passes), 1.2e-4, 5.1e-5, 9.9e-4. The best learning rates lay at or beyond the upper end of
the boxes first declared for Sophia, Shampoo and SOAP; the centres were moved (Section 2 and the docstrings), in the
baselines' favour, before submission.

**Table-fed versions (visit table, gauge), same seed**: the SOAP rotation was the only published idea that reached
1e-6 on all four datasets with the cooldown q = 0.85 (ijcnn1 7.5, mushrooms 21.0, phishing 25.0, w8a 39.0 passes, one
run each at the best lr of the scan); table-fed Shampoo reached ijcnn1 in 3.5 passes but not mushrooms, phishing or
w8a; table-fed Sophia reached ijcnn1 (6.5) and came to 1.0e-5 on w8a; table-fed AdaHessian reached ijcnn1 (7.5) only.
Hence part (b) was done with SOAP.

**Second pilot: table-fed SOAP over the 13 datasets** (`python3 work/pilot2.py <tag> <datasets> A|B|C`, seed 0, lr
from 0.004 to 0.256 and q from 0.5 to 0.92, five lr x three q per grid; summary `python3 work/summ2.py
'work/pilot_p[23]*.jsonl'`). Best configuration per dataset (passes to 1e-6, one run, seed 0; this is a per-dataset
best of up to 30 configurations, i.e. an optimistic analogue of the registered tuning, not a reporting figure):

| variant (beta1, beta2) | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 18.5 | 17.01 | 4.501 | 75 | 5.502 | 33 | 25 | 10 | 10 | none | 9.003 | 8 | 14 |
| SOAP-visit (0.9, 0.99) | 24.0 | 17.0 | 3.5 | 81.0 | 5.5 | 25.0 | 30.0 | 6.5 | 7.5 | fail (3e-4) | 10.0 | 8.0 | 11.0 |
| SOAP-visit (0.9, 0.95) | 12.0 | 9.0 | 4.5 | fail | 5.5 | 23.0 | fail | 6.5 | 11.0 | fail | (running) | | |
| SOAP-visit (0.95, 0.98) | 19.0 | 18.0 | 5.5 | fail | 7.5 | 28.0 | 39.0 | 11.0 | 18.0 | fail | 13.0 | 8.0 | 12.0 |
| same without rotation (0.9, 0.99) | 27.0 | 57.0 | 5.5 | 72.0 | 5.5 | fail | fail | 17.0 | 15.0 | fail | 12.0 | 8.0 | |

The rotation is what reaches protein and w8a (without it: 1e-5 and 1e-6 final gaps at best); it costs nothing in
passes (the factors are built from g, no data access). Numerical, seed 0 only.

## 7. Log (times of Paris)

- 22:38 start; 22:40-22:45 papers downloaded and read on the rendered pages (Section 1).
- 22:47 engine and four method files written; pilot job (tuning seed 0, four datasets, lr scans of the published
  methods and of their table-fed versions, check of PLAIN against `adam.py`) submitted.
