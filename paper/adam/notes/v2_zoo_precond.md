# Second round, lineage zoo_precond: published variants of Adam that change the second moment (round 1)

Written on 23 Dec 2026 from 22:40, as the work went. Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic, open, refuted. Kinds of
figures: "one run", "tuning seed 0" (design runs, never a reporting seed), "ten-seed median of the registered
procedure" (the evaluator's, or mine through the driver of the private copy: said each time).

## 0. Overview (final state, 24 Dec 2026 about 00:40)

**What the lineage found.**
1. *The four published variants of Adam that change the second moment, run as published (minibatch gradient, no
   variance reduction), do not reach 1e-6 within 100 passes on any dataset but one* (evaluator, ten-seed medians of the
   registered procedure): AdaHessian reaches on 0 of the 13 datasets run, Sophia 0 of 13, Shampoo 0 of 12, SOAP 1 of 12
   (mushrooms, 96.5 passes, 8/10 seeds). **None lowers a target** (Section 4.1). They are measured methods to beat
   (A6.2), and they raise no bar, as the protocol expects of minibatch Adam (Section 6, item 12).
2. *Fed with the visit-weighted SAGA table of `adam_visit`, the SOAP rotation is the published idea that works.* SOAP
   runs Adam in the eigenbasis of two exponential averages of `g g^T` and `g^T g`: Shampoo's factors, built from the
   estimator itself, with no data access and **no matrix pass**. In a pilot (tuning seed 0) it was the only one of
   the four that reached 1e-6 on mushrooms, phishing, ijcnn1 and w8a. Table-fed Shampoo, Sophia and AdaHessian
   reached ijcnn1 only. The rotation is worth a lot on the ten-seed figures:
   - *On v1 (evaluator):* the same method without it (`zp_visit_norot`) needs 51.5 passes on phishing against 18.5
     with it, and it fails on protein and w8a, where the rotated version takes 27 and 30.5 passes.
   - *On v4 (my driver, `zp_soapi_norot`):* without it, phishing takes 27 passes against 8, codrna 11 against 3.5,
     seismic 16 against 6, and protein fails where v4 takes 20. The count falls from 10 to 6 of the 10 datasets run.
     Mushrooms is the one dataset where the rotation costs: 7.0 passes with it against 6.0 without.
3. **Best method: `zp_soapi_visit` (v4, label strict).** It is table-fed SOAP with a full-matrix rotation when
   K d <= 600, beta2 = 1 - 4b/n, the cooldown tuned as d = -ln q, and a batch made of two halves: one half follows a
   permutation with visit weights, the other half is drawn by stored gradient norms.
   - *My count:* it is better than the best published method on **N4 of the R4 datasets run** by the driver of my
     private copy. Figures are ten-seed medians of the registered procedure, from `dev_score.py` in my copy; the
     datasets are listed in Section 4.3.
   - *Evaluator:* the evaluator had not started it when I returned.
   - *Earlier versions, evaluator's counts:* v1 `zp_soap_visit` 8 of 12 run; v2 `zp_soapf_visit` **10 of 12 run**
     (9 counting the study baselines; MNIST 8 passes against 14; sensorless pending); v3 `zp_soapd_visit` 8 of 8
     run. By the evaluator's own figures, v2 is the lineage's best so far.
   - *Against the leaders:* every version is far behind the leaders of the scoreboard. They count 13 of 13, with a
     geometric mean of figure/target of 0.53. v4 is below the first of the ranking (`ms_adam_one_v2`) on mushrooms
     only: 7.0 passes against 9.5. Even there, `tad_floor` has 4.0 (Section 4.3).
4. *Ingredients for the integrators* (Section 5):
   - the SOAP rotation of a table estimator (item 2);
   - the importance half-batch, drawn by stored gradient norms: shuttle 44.5 -> 14 and mushrooms 11.5 -> 7, from v3
     to v4 (v3 from the evaluator, v4 from my driver);
   - the full-matrix rotation for small K d: shuttle 57.5 -> 35, from v1 to v2, together with the beta2 rule;
   - the rule beta2 = 1 - 4b/n: phishing 18.5 -> 12, from v1 to v2;
   - tuning the cooldown rate on a log box of d = -ln q, which removes the freeze of v2 on mushrooms (v2 fails 5/10,
     v3 reaches with 11.5).
5. *What failed*:
   - every published form without a table (item 1);
   - table-fed AdaHessian, Sophia and Shampoo (ijcnn1 only, in the pilot);
   - the full-matrix rotation on protein (K d = 1068: 45 passes against 25 with the Kronecker pair, seed 0);
   - closed-loop cooldowns copied from `tad_floor` (no gain);
   - sensorless, where every version before v4 fails.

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
| `zp_sophia` | published | b per update + b/2 every 10 updates (the GNB backward pass: residuals of the subset requested again) | b1 0.96, b2 0.99, eps 1e-12, k 10, GNB on half the batch (p. 10) | lr (4e-3, moved from 1e-3 after the pilot), gamma (0.05, p. 10) | (4e-3, 0.05) |
| `zp_shampoo` | published | b per update; factors built from G (no data access) | roots every 50 steps, momentum 0.9 (p. 13), diagonal R above d = 1200 (p. 12), constant eta | eta (0.25, moved from 1 after the pilot), eps (1e-4: not printed) | (1, 1e-4): the paper's eta |
| `zp_soap` | published | b per update; factors from G | b1 0.95, eps 1e-8 (p. 18), f 10 (p. 7), identity rotation above 1200, bias corrections | lr (0.016, moved from 1e-3 after the pilot), b2 (0.98 log1m: 0.96, 0.98, 0.99; pp. 19-20) | (0.016, 0.99) |

Adaptations, each said: the step law of AdaHessian, Sophia and SOAP is the schedule that the protocol fixes for
minibatch Adam (`lr/(1 + t b/n)`, Section 6 item 12, as `adam.py`) instead of each paper's warm-up and cosine (which
needs a horizon); Shampoo keeps its constant eta (Algorithm 1). Sophia: the regularizer is inside F, so its exact
Hessian `lam` is added to `hhat` and there is no decoupled weight decay. The boundary of SOAP (first step) is fed
then eigendecomposed. No gauge projection for the published methods.

**Check of the switch setting that is Adam** (`PLAIN` of each engine: SOAP with the rotation off, minibatch, iid,
(0.9, 0.999, 1e-8), schedule `inv`, no gauge): `python3 work/check_plain.py` (one cluster job, 23:40; seed 10, lr
1e-3, 3 passes): largest absolute difference of the final iterates against `adam.py` **0.0** for each of
`_zp_pub.py`, `_zp_pub2.py`, `_zp_pub3.py`, `_zp_pub4.py` on mushrooms (190 updates), rcv1 (474) and protein (416), same
gradients charged. Numerical, exact. This is requirement (a) of A5.1 for every candidate of the lineage.

Candidates (all label strict, engine switches in the method files; tuned lr and a cooldown parameter; no matrix pass):

| file | engine | g_t | rotation | beta2 | cooldown box |
|---|---|---|---|---|---|
| `zp_soap_visit` (v1) | `_zp_pub.py` | visit table (adam_visit) | Kronecker (Q_L, Q_R); class side only if d > 1200 | 0.99 | q, log1m, centre 0.75 |
| `zp_soapf_visit` (v2) | `_zp_pub2.py` | same | full K d x K d if K d <= 600, else as v1 | 1 - 4b/n in [0.9, 0.999] | q, log1m, centre 0.75 |
| `zp_soapd_visit` (v3) | `_zp_pub2.py` | same | as v2 | as v2 | d = -ln q, log, centre 0.35 |
| `zp_soapi_visit` (v4) | `_zp_pub4.py` | half permutation with visit weights, half drawn by stored gradient norms | as v2 | as v2 | as v3 |
| `zp_visit_norot` (ablation) | `_zp_pub.py` | as v1 | none | 0.99 | as v1 |
| `zp_soapi_norot` (ablation of v4, not submitted) | `_zp_pub4.py` | as v4 | none | as v2 | as v3 |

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
passes (the factors are built from g, no data access). Numerical, seed 0 only. (Targets in this table are those of
22:30; several were lowered at about 23:00 by `bp_ssn_bns*`, see Section 4.)

**Later pilots** (same scripts; `work/pilot_<tag>.jsonl` in the private copy; summary `python3 work/summ2.py
'work/pilot_<tag>*.jsonl'`, targets of 23:25):
- F (seed 0; full-matrix rotation, K >= 3 datasets): shuttle 33 (Kronecker 81), connect4 5.5 (7.5), seismic 6.5
  (6.5), protein 45 (25), sensorless final gap 0.1 (3e-4).
- R (seed 0; full rotation + beta2 = 1 - b/(f n), f = 0.25 or 0.5): f = 0.25: mushrooms 9, phishing 9, codrna 3.5,
  shuttle 43, ijcnn1 5.5, seismic 6, connect4 6.5, w8a 46 (grid without q = 0.85); f = 0.5: 15, 11, 3.5, 29, 4.5, 6,
  6.5, w8a 26. v2 on protein (Kronecker, f = 0.25): 21.
- G (seeds 0 and 1, both must reach; closed-loop cooldowns): no gain over the geometric law (mushrooms 10 to 10.5,
  phishing 9 to 9.5, shuttle 35 to 39.5, protein 21.5 to 22, connect4 7.5 to 8.3); robustness on mushrooms seeds 2 to 9
  (`work/robust.py`): geometric law at v2's selection 8/8 (worst gap 9.5e-7), gate 0.3 8/8 (9.8e-7), ctrl 0.3 6/8.
- I (seeds 0 and 1; the importance half of v4 against the same method without it, 12 configurations each): better
  with it on mushrooms 8.5 vs 12.5, phishing 9 vs 10.5, shuttle 20.5 vs 34.5, protein 23 vs 25, w8a 24 vs 32.5,
  connect4 7.8 vs 9.5, sensorless final gap 2e-3 vs 0.2; worse on codrna 4.5 vs 3.5, seismic 7.8 vs 6.5, realsim 8
  vs 7; equal on rcv1 9 (this grid has no q below 0.6).

## 4. The evaluator's measurements (ten-seed medians of the registered procedure, development results)

Read with `(cd <shared folder>/evaluator && python3 adam/tools/dev_score.py --methods <m>)` (read only) and on
`SCOREBOARD_main.md` of the shared evaluation folder. Figure = median over seeds 10 to 19 of passes + matrix passes to
the relative gap 1e-6 (matrix passes are 0 for every method of this lineage); a failure counts as infinite; a
method reaches with at least 6 seeds of 10. Targets as on the scoreboard at 23:25 (some lowered by `bp_ssn_bns`
and `bp_ssn_bns_c20`, published methods added by another lineage).

### 4.1 The four published methods (role published; submissions 1223-225012 to 1223-225013; read at 00:12)

| method | datasets run | reach 1e-6 | best figure | lowers a target |
|---|---|---|---|---|
| `zp_adahessian` | 13 | 0 | - | no |
| `zp_sophia` | 13 | 0 | - | no |
| `zp_shampoo` | 12 | 0 | - | no |
| `zp_soap` | 12 | 1 (mushrooms 96.5 [76, 99], 8/10) | 96.5 | no |

Numerical (evaluator). As published they use the minibatch gradient; with the protocol's schedule `lr/(1 + t b/n)`
(constant eta for Shampoo) the noise floor stays above 1e-6 within 100 passes. Several selections sit at an edge of
their box after the extension (SOAP beta2 0.996 on shuttle, protein, w8a, sensorless, rcv1; Sophia gamma 1.27 on
w8a; Shampoo eps on mushrooms and sensorless): a larger box would not change "not reached" by the size of the gaps
seen in the pilot (1e-4 to 1e-3 at the end), but this is not checked.

### 4.2 The table-fed SOAP candidates (label strict)

State read at 00:00 on 24 Dec 2026 (v2's w8a and MNIST at 00:23). Since about 23:30, news20 is listed by `dev_score.py` ("at least 8 of 14"),
but its target is incomplete: 17 published cells lack. The scoreboard counts 13 datasets.

| dataset | target | `zp_soap_visit` (v1) | `zp_soapf_visit` (v2) | `zp_soapd_visit` (v3) | v1 selected (lr, q) |
|---|---|---|---|---|---|
| mushrooms | 13.18 | 25 [22, 26] | fails (5/10: the cooldown freezes) | **11.5** [9, 14] (8/10) | 0.054, 0.875 |
| phishing | 12.54 | 18.5 [16, 22] | **12** [11, 12] | **10** [9, 11] (9/10) | 0.054, 0.75 |
| codrna | 4.501 | **3.501** | **3.501** | **3.501** | 0.076, 0.370 |
| shuttle | 74.61 | **57.5** [49, 80] (9/10) | **35** [31, 38] | **44.5** [42, 49] | 0.128, 0.875 |
| ijcnn1 | 5.502 | **4.502** | **4.502** | **4.502** | 0.019, 0.370 |
| protein | 32.75 | **27** [26, 27] | **20** (9/10) | **21** (9/10) | 0.076, 0.75 |
| w8a | 20.68 | 30.5 [29, 32] | 30 [29, 31] | (pending) | 0.0095, 0.843 |
| seismic | 10 | **5.5** | **5.5** | (pending) | 0.038, 0.370 |
| connect4 | 7.085 | **5.5** [4.5, 5.5] | **5.25** [4.5, 5.5] | (pending) | 0.0048, 0.370 |
| sensorless | none | fails (0/10) | (pending) | (pending) | 0.008, 0.9375 |
| rcv1 | 9.003 | **6.506** | **6.506** | **7** [7, 10] | 0.215, 0.370 |
| realsim | 8 | **6** | **5.501** | **5.501** | 0.054, 0.370 |
| mnist | 14 | (pending) | **8** [8, 9] (loop s 123) | (pending) | |
| count (evaluator) | | **8 of 12 run** | **10 of 12 run** | **8 of 8 run** | |

**Counting the study baselines as well**, shuttle has the lower bar 28.5 (`cov32_nus_m2`), so the counts become v1 7,
v2 9 and v3 7.

At 1e-9 (evaluator), against the published best at 1e-9: v1 better on 4 datasets, v2 on 7, v3 on 4 (of those
run). Default rule against the tuned published best: v1 0, v2 1, v3 2.

v3's selections:
- the decay sits at the edge of its refinement (1.4, that is q = 0.247) on codrna, ijcnn1, rcv1 and realsim;
- it is 0.35 on mushrooms and protein, 0.56 on phishing and 0.14 on shuttle.

Loop seconds (evaluator's pool, indicative; the method beaten in brackets, pool seconds of its stored cell):
codrna v1 0.19 / v2 0.14 (sketchysaga_nys 0.065), ijcnn1 0.22 / 0.45 (sketchysaga_ssn 0.070), seismic 0.45 / 1.23
(sketchysaga_ssn 0.37), rcv1 6.8 / 5.0 (sketchysaga_nys 6.5), realsim 5.7 / 5.7 (sketchysaga_nys 12.0), protein
11.9 / 7.9 (cov_saga 3.0), connect4 0.93 / 8.3 (cov_saga 0.63), shuttle 1.9 / 1.4 (nus_saga 1.6); the seconds of the
added targets (`bp_ssn_bns*`) were not read. The rotation costs time: one QR of a d x d (or K d x K d) matrix every
10 updates; on connect4 the full K d = 378 rotation of v2 costs 9 times the seconds of v1.

### 4.3 Version 4 (`zp_soapi_visit`) and its ablation rung, through the driver of my private copy

The evaluator had not started v4 when I returned (its jobs were busy with MNIST, w8a and sensorless for many
lineages). So I ran the same registered procedure in my private copy, from 23:56 on 24 Dec 2026, one cluster job per
dataset of 8 cores:

    python3 adam/bench/drive.py submit --stage A --methods zp_soapi_visit --only <datasets> --minutes 40 --cores 8

It tunes on seeds 0 and 1 (coarse 4 x 3 grid, refinement, one edge extension), then runs the ten reporting seeds 10
to 19. Scores were read with `python3 adam/tools/dev_score.py --methods zp_soapi_visit` (private copy). The targets
are the same as the evaluator's: the script reads the stored results of the repository plus the added published
methods. Kind: ten-seed median of the registered procedure, my run; development result. Status: numerical. It is
not the evaluator's measurement, which remains to be done.

| dataset | target | v3 (evaluator) | **v4 (my driver)** | v4 selected (lr, decay) | v4 loop s | v4 at 1e-9 | v4 default |
|---|---|---|---|---|---|---|---|
| mushrooms | 13.18 | 11.5 (8/10) | **7.002** [5.01, 9.01] (9/10) | 0.076, 0.556 | 0.56 | 12.01 (9/10) | 7.004 |
| phishing | 12.54 | 10 (9/10) | **8.008** [7.50, 9.01] | 0.038, 0.556 | 0.52 | 14.01 | 11.01 |
| codrna | 4.501 | 3.501 | **3.501** [2.50, 4.00] | 0.431, 2.22 | 0.77 | fails (1/10) | 5.501 |
| shuttle | 74.61 | 44.5 | **14** [10, 16] (9/10) | 0.152, 0.35 | 1.93 | 21.5 (9/10) | fails |
| ijcnn1 | 5.502 | 4.502 | **4.002** [4.00, 4.00] | 0.064, 1.4 | 0.98 | 6 | 8.002 |
| protein | 32.75 | 21 (9/10) | **20** [20, 20.01] | 0.038, 0.35 | 8.1 | 30 | 19 |
| w8a | 20.68 | (pending) | W8A | | | | |
| seismic | 10 | (pending) | **6** [5.50, 6.00] | 0.256, 1.4 | 2.8 | 10 (6/10) | 12 |
| connect4 | 7.085 | (pending) | **4.501** [4.50, 5.50] | 0.0095, 1.4 | 8.6 | fails (0/10) | 15 |
| sensorless | none | (pending) | SENSL | | | | |
| rcv1 | 9.003 | 7 | **8.004** [8.00, 8.01] | 0.038, 0.556 | 7.1 | 14 (target 14; the script says better, unrounded values not read) | 12 |
| realsim | 8 | 5.501 | **7** [7.00, 7.00] | 0.019, 0.556 | 10.2 | 12 | 12 |
| mnist | 14 | (pending) | MNIST | | | | |
| count | | 8 of 8 run | **N4 of R4 run** | | | | |

v4 is better than v3 on mushrooms (7.0 against 11.5), phishing (8.0 against 10), shuttle (14 against 44.5, now also
below the study baseline 28.5), ijcnn1 (4.0 against 4.5) and protein (20 against 21). It is equal on codrna.
It is worse on the two sparse datasets: rcv1 8.0 against 7, realsim 7 against 5.5. The pilot predicted this
(realsim 8 against 7, seed 0 and 1); both stay below their targets. Its loop seconds are higher on the small
datasets, because the importance law is refreshed every n/(20 b) updates and the residuals of two half-batches are
computed.

**Against the frontier** (scoreboard of 23:17, first of the ranking `ms_adam_one_v2`): mushrooms 7.0 against 9.5
(below), phishing 8.0 against 7.4, codrna 3.5 against 2.7, shuttle 14 against 6.0, ijcnn1 4.0 against 3.3, protein
20 against 13.2, seismic 6 against 5.3. The lineage's methods are far from the frontier, except on mushrooms. There,
`tad_floor` has 4.0. It is the source of the importance batch law, and it has no rotation and its own cooldown.

**Ablation rung `zp_soapi_norot`** (v4 with the rotation off; same driver, same command with `--methods
zp_soapi_norot`, same seeds; private copy, not submitted; ten-seed medians of the registered procedure):

| dataset | v4 (rotation on) | rung (rotation off) | rung selected (lr, decay) |
|---|---|---|---|
| mushrooms | 7.002 (9/10) | **6.013** [5.51, 6.51] | 0.019, 0.35 |
| phishing | **8.008** | 27.01 [26, 29] | 0.0067, 0.139 |
| codrna | **3.501** | 11 [7, 20] | 0.064, 0.0875 |
| shuttle | **14** (9/10) | 17 [16, 19] | 0.43, 0.35 |
| ijcnn1 | 4.002 | 4.001 [4.0, 4.5] | 0.108, 1.4 |
| protein | **20** | fails (0/10) | 0.064, 0.0875 |
| seismic | **6** | 16 [15, 18] | 0.038, 0.35 |
| connect4 | **4.501** | 6 [6, 6.00] | 0.0012, 0.556 |
| rcv1 | 8.004 | 8.005 | 0.027, 0.556 |
| realsim | 7 | 7.251 [7, 7.50] | 0.019, 0.556 |
| count | 10 of 10 run | 6 of 10 run | |

On top of v4, the rotation decides phishing, codrna, seismic and protein, and it helps on connect4 and shuttle. It is neutral
on the sparse datasets: there d > 1200, so only the K x K class side is rotated. It costs one pass on mushrooms.
The selections of the rung sit at the low end of the decay box (0.0875) on codrna and protein: without the
rotation the method wants an almost constant step, and still fails on protein.

## 5. For the integrators: which published idea is worth what here

**Overview.** Of the four published variants of Adam that change the second moment, only SOAP's rotation is
worth taking, and only when it is fed a variance-reduced estimator. As published (minibatch gradient), none of the
four reaches 1e-6 within 100 passes except SOAP on mushrooms (96.5 passes). Fed with the visit-weighted SAGA table,
the rotation is a full-matrix metric that costs no pass and no matrix pass. It decides protein, codrna and phishing.
It is not enough to approach the frontier of the round: the leaders, which use counted curvature, sit at about half
the targets. Figures (passes to 1e-6, ten-seed medians of the registered procedure unless said):

- **SOAP's rotation of a table estimator** (`_zp_pub.py` to `_zp_pub4.py`, branch `algo == "soap"`, about 40
  lines). Adam is run in the eigenbasis of exponential averages of `g g^T` and `g^T g`, where `g` is the table
  estimator; there is no data access and one QR every 10 updates. What it is worth, with the rotation against
  without it:
  - on top of the best method (v4 against `zp_soapi_norot`, my driver, Section 4.3), better with it on phishing
    8.0 against 27, codrna 3.5 against 11, seismic 6 against 16, protein 20 against failing (0/10), connect4 4.5
    against 6, shuttle 14 against 17;
  - equal on ijcnn1 (4.0), rcv1 (8.0) and realsim (7.0 against 7.25);
  - worse on mushrooms only, 7.0 (9/10) against 6.0 (10/10);
  - the counts are 10 of 10 run with it and 6 of 10 run without it.
  - on top of v1 (evaluator, `zp_soap_visit` against `zp_visit_norot`): phishing 18.5 against 51.5, codrna 3.5
    against 5.0, protein 27 against failing, w8a 30.5 against failing. Equal on ijcnn1 (4.5), rcv1 (6.5) and
    realsim (6). Worse on shuttle (57.5 against 47.5) and mushrooms (25 against 24).

  Heuristic reason (not proved): near the solution, the covariance of the table estimator is a curvature-weighted
  Gram matrix, because `r_i(W) - T_i` is about the Jacobian of row i times the drift of W since its last visit. So
  whitening by it acts like a Newton-type metric. The step stays normalized, hence the need for a cooldown. To
  adopt it, apply the rotation to the `g_t` of any table method; the switch setting that is Adam stays exact
  (Section 2).
- **Importance half-batch drawn by stored gradient norms** (`_zp_pub4.py`, est `visit_imp`; the batch law of
  `tad_floor`, combined here with the visit weights). Measured from v3 (evaluator) to v4 (my driver):
  - better on shuttle 44.5 -> 14, mushrooms 11.5 -> 7.0, phishing 10 -> 8.0, ijcnn1 4.5 -> 4.0, protein 21 -> 20;
  - worse on rcv1 7 -> 8.0 and realsim 5.5 -> 7.

  For the sparse datasets, use the permutation alone.
- **Full-matrix rotation for small K d** (`_zp_pub2.py`, switch `full_threshold = 600`): shuttle 57.5 -> 35, from
  v1 to v2 with the beta2 rule as well (evaluator). It hurts when K d is large against the averaging horizon:
  protein (K d = 1068) 45 against 25 (seed 0 pilot). On connect4 it costs 9 times the loop seconds.
- **beta2 = 1 - 4 b/n** (an average over a quarter of a pass; `_zp_pub2.py`, `beta2_frac`): phishing 18.5 -> 12,
  from v1 to v2 together with the full rotation (evaluator). In the seed 0 pilot, mushrooms 24 -> 9. It was
  adjusted on these datasets.
- **Cooldown tuned as d = -ln q on a log box** (v3): it removes the freeze of v2 on mushrooms (v2 fails, 5/10; v3
  takes 11.5, 8/10). The selected decay still sits at the top of its refinement (1.4) on four datasets.
- **Curvature diagonals (AdaHessian's Hutchinson, Sophia's Gauss-Newton-Bartlett), table-fed**: they reach ijcnn1
  only, of four datasets in the pilot. Not worth adopting on this benchmark.
- **Shampoo's accumulated factors, table-fed**: ijcnn1 in 3.5 passes (seed 0), but the sums freeze the
  preconditioner early, and mushrooms, phishing and w8a fail.
- **Published forms without a table**: none lowers a target (Section 4.1). They are baselines to beat, and they
  raise no bar.

## 6. What failed, what was not checked

Failed (numerical): the four published forms at 1e-6 (Section 4.1); table-fed AdaHessian, Sophia, Shampoo (Section
3); the full-matrix rotation on protein and sensorless; sensorless with every variant (best final gap 2e-4, seed 0);
closed-loop cooldowns copied from `tad_floor` (engine `_zp_pub3.py`, "gate"/"ctrl" with theta 0.2, 0.3): no gain on
seeds 0 and 1 of eight datasets, and on mushrooms seeds 2 to 9 the geometric law at v2's selection reached 8/8 (worst
gap 9.5e-7) like the gate, so the freeze of v2 on seeds 10 to 19 is a fragility of the selected configuration
(selected on two seeds at the edge of freezing), not fixed by these gates. The rotation off on top of v4
(`zp_soapi_norot`, Section 4.3): worse than v4 on phishing, codrna, protein and shuttle.

Not checked:
- K-FAC and full-matrix AdaGrad / GGT as published baselines (not written).
- The published forms with the papers' own schedules. Warm-up and cosine need a horizon, so the protocol's
  schedule was used.
- A second agent's reading of the four published files against the papers. A6.2 requires it before installation.
- The evaluator's measurement of v4 (`zp_soapi_visit`). All v4 figures are from my driver (Section 4.3).
- v4 on w8a, sensorless and MNIST, where my driver had not finished, or had not been run, when I returned (Section
  4.3 says which).
- The memory accounting of v4. `_zp_pub4.py` does not add to `note_memory` the 2n floats of the importance law and
  the row norms. This is a known omission; it does not change the figure, which counts passes.
- The rotation rung of v4 on w8a, sensorless and MNIST.
- Every other rung of the ladder at ten seeds. The beta2 rule and the full rotation are measured together, from v1
  to v2.
- lam = 1e-2/n; the target 1e-9 beyond what the scripts print; the default track beyond their column.
- Whether the heuristic of Section 5 holds. There is no measurement of the alignment of the factor eigenbasis with
  the Hessian.
- Seconds on a quiet node. Only pool seconds were read.

## 7. Log (times of Paris)

- 22:38 start; 22:40-22:45 papers downloaded and read on the rendered pages (Section 1).
- 22:47 engine and four method files written; pilot job (tuning seed 0, four datasets, lr scans of the published
  methods and of their table-fed versions, check of PLAIN against `adam.py`) submitted.
- 22:50 four published methods submitted (1223-225012_zoo_precond_zp_adahessian, ..._zp_sophia,
  1223-225013_zoo_precond_zp_shampoo, ..._zp_soap), lr centres moved after the pilot (in their favour).
- 22:50-22:58 pilot 2 (table-fed SOAP over the 13 datasets, seed 0); 22:58 `zp_soap_visit` submitted
  (1223-225844_zoo_precond_zp_soap_visit).
- 23:00-23:10 engine `_zp_pub2.py` (full-matrix rotation switch, beta2 rule); pilots F and R (seed 0); 23:10
  `zp_soapf_visit` submitted (1223-231050_zoo_precond_zp_soapf_visit).
- 23:18-23:27 engine `_zp_pub3.py` (closed-loop cooldowns "gate"/"ctrl" of tad_floor in the rotated basis), pilot G
  (seeds 0 and 1, eight datasets) and robustness on mushrooms seeds 2 to 9: no gain, not submitted.
- 23:28 `zp_soapd_visit` submitted (1223-232814_zoo_precond_zp_soapd_visit: v2 with the cooldown tuned as
  d = -ln q on a log box); 23:28 ablation rung `zp_visit_norot` submitted (1223-232839_zoo_precond_zp_visit_norot).
- 23:30-23:36 engine `_zp_pub4.py` (est "visit_imp": half permutation with visit weights, half drawn by stored
  gradient norms, the batch law of tad_floor); pilot I (seeds 0 and 1; w8a, mushrooms, phishing, shuttle, protein,
  sensorless) submitted.
- 23:37 evaluator: v3 `zp_soapd_visit` better on 6 of 6 run (mushrooms 11.5 (8/10), phishing 10 (9/10), codrna 3.5,
  shuttle 44.5, ijcnn1 4.5, protein 21 (9/10)); rung without rotation better on 3 of 7 run (mushrooms 24, phishing
  51.5, codrna 5.0, shuttle 47.5, ijcnn1 4.5, protein fails, realsim 6).
- 23:56-00:10 (24 Dec) the evaluator had not started v4, so I ran the registered procedure for v4 in my private
  copy (`drive.py submit`, one 8-core job per dataset, at most 8 jobs at once). Then I wrote the ablation rung
  `zp_soapi_norot` (v4 with the rotation off; private copy and `adam/dev2/zoo_precond/methods/`, not submitted) and
  ran it the same way. Results are in Section 4.3.
- 00:00 evaluator (read only): v2 9 of 10 run (shuttle 35, seismic 5.5, connect4 5.25 added); v3 8 of 8 run; v1 8 of
  12 run; rung without rotation 4 of 9 run.
