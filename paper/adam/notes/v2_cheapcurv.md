# Second round, lineage `cheapcurv`: the cost of a curvature second moment

Started 23 Dec 2026, 22:38 (round 1 of the lineage). Every number of this note is a **development result**
(protocol, Amendment 4, A4.2): the datasets were used to design the method. Status of each statement: numerical
unless labelled otherwise. Count that decides everywhere: passes + matrix passes to a relative gap of 1e-6.
The note is written as the work goes.

## 0. Overview

**Question.** `adam_curv_psi` (lineage design_adam_curv; engine `_curv.py`) feeds Adam's second moment with a
curvature matrix. For K > 2 classes it pays for it: 91.6 matrix passes on sensorless (K = 11) against 13 passes of
gradients, 8.0 against 6.8 on shuttle (K = 7). What is the cheapest way to feed that matrix?

**Main finding: the edge form (proved identity, numerical gain).** For one row with probabilities `p`,

    diag(p) - p p^T = sum over the pairs of classes a < c of  p_a p_c (e_a - e_c)(e_a - e_c)^T

(a weighted graph Laplacian on the classes; proof in Section 2). The curvature of a row is therefore a sum of
K (K-1)/2 positive rank-one class terms of total weight (1 - |p|^2)/2, and a row that hesitates between two classes
has one term that matters, not 55. Keep, for every curvature row, at most m = 2 pairs in expectation by thresholded
sampling (unbiased, positive weights: the sampled matrix stays positive semi-definite), and compute the Gram matrix
of a pair on the rows that kept it only. The charge of one feed of V falls from K (K-1)/2 * s/n to at most 2 s/n
matrix passes, through `prob.weighted_gram` itself (nothing is charged by hand). For K = 2 nothing changes.

**Best method of the lineage so far: `cc_curv_edge`** (label strict; `adam/dev2/cheapcurv/cc_curv_edge.py`, engine
`_cc_curv.py`): `adam_curv_psi` with that single change (same curvature rows, same constants, same tuned `lr` box and
default rule; same iterates as `adam_curv_psi` when K = 2 or when the matrix is the Kronecker pair).
Evaluator's count: see Section 6 (filled when the feedback arrives). Own figures, one run per seed at the `lr`
that the registered procedure selected for `adam_curv_psi` (Section 4): sensorless 12.1 to 18.9 against 89.4 to
199.9, shuttle 4.9 to 14.9 against 9.8 to 51.4, connect4 3.3 to 4.2 against 4.0 to 4.6, seismic 4.8 to 5.3 against
5.6.

**Ingredients others can take** (Section 7 gives the functions):

1. `curvature_term(prob, idx, P, w, shape, pairs, rng)` of `_cc_curv.py`: one sampled curvature term, as the full
   gauge-reduced matrix, as K class blocks or as the Kronecker pair, exact or in the edge form. Any engine that calls
   `prob.weighted_gram` K or K (K-1)/2 times per feed can call it instead.
2. The number of curvature ROWS matters more than the number of (row, pair) items: on sensorless 3840 rows with 2
   pairs each is robust, 1920 rows with 2 or 4 pairs has slow seeds, 1024 rows fails (Section 4).

**What failed (Section 5).**

* Lazy refresh (skip a feed of V when the stored probabilities have not moved, so that V freezes): refuted as a
  saving. w8a no longer reaches 1e-6 in 40 passes, protein needs 24 passes instead of 10, sensorless loses a seed.
  The claim "a Hessian taken once where the gap is about 1e-3 is as good as the Hessian at the solution" was
  measured with an exact Hessian; it does not transfer to a sampled matrix averaged with memory 0.5.
* Feeding V less often (once per pass instead of twice): worse on 8 of 10 datasets.
* Probabilities of the curvature rows read from the table (free) instead of recomputed: mixed, worse on five.
* One pair per row: slow seeds on sensorless and shuttle. Four pairs: no better than two.
* The shape "blocks" (K class blocks) without damping on mnist and protein: does not converge (gap of order 1 on
  mnist after 25 passes at four values of `lr`).

Sections: 1 files, 2 the identity and the sampling, 3 checks, 4 experiments on the cost, 5 failures, 6 results of
the registered procedure, 7 the module, 8 not checked, 9 log.

## 1. Files

Private copy of the harness (not in the repository; `bash adam/tools/dev_copy.sh cheapcurv`). Kept in the
repository under `adam/dev2/cheapcurv/`: the engine `_cc_curv.py` (and `_cc_curv_v2.py`), the method file
`cc_curv_edge.py`, the development method files `cc_curv_dev.py`, `cc_curv_dev2.py`, and the scripts `make_engine.py`
(builds the engine from `_curv.py` by exact textual replacements: the diff to the engine of design_adam_curv is that
script), `check.py`, `exp.py` and the experiment lists `e1.json` to `e6.json`. Every command below is run from the
root of the private copy, on the cluster, through `adam/tools/cluster.py`.

## 2. The edge form (proved) and its sampling

**Identity.** Let `p` be a point of the simplex of R^K. Then
`diag(p) - p p^T = sum_{a<c} p_a p_c (e_a - e_c)(e_a - e_c)^T`.
Proof: the entry (a, c), a != c, of the right side is `-p_a p_c` (only the pair {a, c} contributes), which is the
entry of the left side; the entry (a, a) is `sum_{c != a} p_a p_c = p_a (1 - p_a)`, which is the entry of the left
side because the `p_c` sum to one. End of proof. The trace of the right side is `2 sum_{a<c} p_a p_c = 1 - |p|^2`.

**Consequence for the Hessian of the data term** (softmax regression; it equals the model-label second moment of the
per-sample gradient): `H = (1/n) sum_i sum_{a<c} p_ia p_ic (e_a - e_c)(e_a - e_c)^T (x) x_i x_i^T`, a sum of n K
(K-1)/2 positive semi-definite terms, each a rank-one class factor times a rank-one feature factor. Grouping the
items by pair, `H = sum_{a<c} (e_a - e_c)(e_a - e_c)^T (x) G_ac`, `G_ac = (1/n) sum_i p_ia p_ic x_i x_i^T`: one
weighted Gram matrix per pair, on the rows whose weight is not zero.

**Sampling (unbiased, proved).** For row i with weights `u_l = w_i p_ia p_ic` (l the pair) and a budget m, let
`theta_i = (sum_l u_l)/m`; keep the item l with probability `pi_l = min(1, u_l/theta_i)`, independently, with the
weight `u_l/pi_l = max(u_l, theta_i)`. Then `E[weight * kept] = u_l` (unbiased), every weight is positive (the
sampled matrix is positive semi-definite and keeps the gauge null space, because each term does), the expected
number of items kept for the row is `sum_l min(1, u_l/theta_i) <= m`, and an item that carries more than 1/m of the
row is always kept with its exact weight. The charge is the number of kept items divided by n, in matrix passes,
made by `prob.weighted_gram` on the rows of each pair.

**In the gauge basis** `Q` (K x (K-1), orthonormal, orthogonal to the vector of ones) the class factor of the pair is
`q q^T` with `q = Q[a] - Q[c]`, since `e_a - e_c` is orthogonal to the ones. For the class-block shape the Gram matrix
of the pair (a, c) is added to the blocks a and c: block k receives `sum_i w_i p_ik (1 - p_ik) x_i x_i^T`.

## 3. Checks (command: `python3 adam/tools/cluster.py run -c 4 -t 9 -n cheapcurv-q -- python3 work/check.py`)

Printed at 22:45 (one run each):

1. Rule 1a, plain Adam. The engine with the switches `_cc_curv.ADAM` against `adam/bench/methods/adam.py`, phishing,
   `lr_0 = 0.02`, 4 passes: 345 and 345 updates on seeds 0 and 10; largest entrywise difference of the final iterates
   2.8e-16 and 2.2e-16 (largest entry 0.74); largest difference of the recorded gaps 0 and 5.0e-17.
2. The engine with the new switches at their defaults against the submitted `_curv.py` under the configuration of
   `adam_curv_psi`: shuttle (`lr` 1.2, 3 passes, 952 updates), phishing (0.09, 3 passes, 206 updates), connect4
   (0.023, 2 passes, 932 updates), seed 0: largest entrywise difference of the final iterates 0 on the three, same
   matrix passes (4.8169, 0.9289, 0.8137).
3. The edge form with every pair kept against the K (K-1)/2 Gram matrices of `_curv.py`, shuttle, 300 rows, a random
   W: largest difference 1.1e-16 (largest entry 0.214), same items (6300) and same charge (0.14483 matrix passes).
   One draw with m = 2: 595 items (bound 600), smallest eigenvalue 1.2e-6 (positive), relative Frobenius distance to
   the exact term 0.118; mean of 400 draws: 7.5e-3 (unbiasedness, numerical; 0.118/sqrt(400) = 5.9e-3). Class
   blocks: the edge form with every pair against K Gram matrices, largest difference 8.3e-17.

Not rerun on `_cc_curv_v2.py` (Section 8).

## 4. Experiments on the cost

Kind of every figure of this section: **one run per seed, seeds below 10**, at the `lr` that the registered procedure
of design_adam_curv selected for `adam_curv_psi` on the dataset (read in its private copy; `work/tuned_psi.json`),
budget 40 passes, stopped at 1e-6. "-" = 1e-6 not reached in 40 passes. Commands: `python3 adam/tools/cluster.py
submit -c 16 -t 30 -n cheapcurv-eN -- python3 work/exp.py work/eN.json 40`. The method file is `cc_curv_dev.py`
(`adam_curv_psi` on the engine `_cc_curv.py`) with the overrides named in each line.

### 4a. sensorless (n = 58509, d = 48, K = 11: full matrix of side 480) and shuttle (n = 43500, d = 9, K = 7)

Passes + matrix passes = sum (lists e1 and e4).

| configuration | curvature rows | sensorless, seeds 0, 1 | sensorless, seeds 2 to 5 | shuttle, seeds 0, 1 | shuttle, seeds 2 to 5 |
|---|---|---|---|---|---|
| A `adam_curv_psi` (55 or 21 Gram matrices per feed) | 3840 / 1024 | 11 + 78.6 = 89.6; 11 + 78.6 = 89.6 | 89.4; 199.9; 89.6; 89.6 | 5 + 6.6 = 11.6; 4.5 + 6.2 = 10.7 | 9.8; 51.4; 10.7; 15.1 |
| K edge form, 2 pairs (**`cc_curv_edge`**) | 3840 / 1024 | 18.9; 13.2 (list e5) | 11 + 2.2 = 13.2; 12.1; 12.1; 13.2 | 5 + 0.47 = 5.5; 4.9 | 14.9; 4.9; 4.9; 4.4 |
| B edge form, 2 pairs, half the rows on sensorless | 1920 / 1024 | 10 + 1.1 = 11.1; 12.2 | 19.7; 13.2; -; 13.2 | as K | as K |
| C edge form, 2 pairs | 1024 / 1024 | -; - | | as K | |
| F edge form, 1 pair | 3840 / 1024 | 12.6; 25.9 | | 4.9; 35.6 | |
| H edge form, 3 pairs | 1280 / 1024 | 26.7; 26.7 | | 5.5; 7.6 | |
| M edge form, 4 pairs | 3840 / 1024 | | 13.8; 19.6; 13.9; 13.9 | | 7.1; 35.3; 4.5; 37.4 |
| R edge form, 4 pairs | 1920 / 1024 | | 12.5; 29.9; 11.4; 11.4 | | as M |
| I all pairs, fewer rows | 1024 / 1024 | 22 + 43.3 = 65.3; 10 + 21.7 = 31.7 | | as A | |
| P as B with `beta2 = 0.75` | 1920 / 1024 | | 18.6; 16.5; 26.1; 19.7 | | 7.0; 7.0; 7.0; 7.0 |
| N as B with a feed every quarter pass | 1920 / 1024 | | 28.8; 26.5; 24.3; 11.8 | | 7.9; 6.2; 12.3; 8.4 |

Reading. (i) With the same rows the edge form with 2 pairs reaches 1e-6 in as many passes as the 55 Gram matrices
(11, 10, 10, 11 passes on seeds 2 to 5 against 11 on seeds 0 and 1 for A) with 2.1 matrix passes instead of 78.6.
(ii) The rows cannot be halved on sensorless: 1920 rows give slow seeds and one failure, 1024 rows fail, whatever
the number of pairs; the same 1024 rows with all pairs (I) reach, slowly. (iii) Two pairs is the choice: one pair
has slow seeds, four pairs is not better. This is a choice made on seeds 0 to 5 of these two datasets. (iv) shuttle
has slow seeds under every configuration, `adam_curv_psi` included (51.4 on seed 3).

### 4b. All dense datasets except mnist, seeds 0 to 3 (list e5)

Sum = passes + matrix passes, one run per seed, in the order of the seeds 0, 1, 2, 3.

| dataset | V1 = `cc_curv_edge` | T: probabilities read from the table | S: half the curvature rows (min 512, 4 per dimension) | C1: a feed per pass at most | T and C1 |
|---|---|---|---|---|---|
| codrna | 2.72 x4 | 2.72 x4 | 2.61 x4 | 2.70 x4 | 2.70 x4 |
| connect4 | 3.62 4.17 4.18 4.18 | 3.71 3.71 3.72 3.72 | 3.85 3.84 3.84 3.32 | 3.52 4.07 4.07 4.08 | 3.61 x3, 3.62 |
| ijcnn1 | 2.76 2.76 2.76 3.28 | 3.80 3.80 3.28 3.80 | 2.63 x4 | 3.24 2.74 3.24 3.24 | 4.26 x4 |
| mushrooms | 9.96 8.84 12.40 9.56 | 9.20 9.20 9.19 8.59 | 7.49 12.45 7.49 7.50 | 11.62 13.82 11.62 11.63 | 12.97 x4 |
| phishing | 7.37 7.37 7.37 7.96 | 8.13 8.13 9.30 8.72 | 7.31 7.31 7.31 7.85 | 8.11 9.20 7.61 8.11 | 10.37 10.37 11.46 10.37 |
| protein | 13.24 13.23 13.23 13.23 | 13.88 12.57 12.58 12.57 | 10.67 10.66 11.81 11.82 | 14.54 14.54 15.70 14.54 | 14.84 x4 |
| seismic | 5.32 5.32 5.32 4.83 | 6.93 x4 | 5.17 x4 | 5.26 5.26 5.27 5.26 | 9.37 x4 |
| sensorless | 18.87 13.20 13.20 12.06 | 14.80 14.79 14.80 13.65 | 11.09 12.16 19.70 13.24 | 20.06 29.70 13.68 13.68 | 21.44 23.57 21.45 17.14 |
| shuttle | 5.47 4.93 14.92 4.93 | 7.15 7.14 7.15 7.15 | 4.72 14.48 21.68 4.21 | 5.36 25.90 14.60 13.57 | 9.57 9.56 9.56 9.56 |
| w8a | 20.79 20.78 32.63 20.78 | 23.12 23.11 23.11 23.11 | 18.94 30.39 25.19 18.94 | 23.25 22.21 22.21 23.24 | 28.54 27.50 28.54 27.50 |

On the K = 2 datasets and on protein (Kronecker pair) V1 is `adam_curv_psi` itself (same iterates). connect4 seed 0
gave 3.32 in list e2 with the row rule "rank" (1024 rows instead of 2016).

Reading. Where the feeds are a large share of the sum (the small datasets: on mushrooms 15 feeds of 1024 rows are
1.9 matrix passes and 1.9 passes of gradients out of 10; on protein 19 feeds of 2848 rows are 3.1 and 3.0 out of
13.2), halving the rows (S) gains: protein 13.2 to about 11, mushrooms about 10 to 7.5 on three seeds of four,
0.1 to 0.15 on codrna, ijcnn1, seismic. It costs robustness on the three datasets whose row norms are the most
dispersed (w8a, shuttle, sensorless: psi of 0.94 to 0.995). Feeding less often (C1) and stale probabilities (T) do
not pay.
