# Second round, lineage `cheapcurv`: the cost of a curvature second moment

Started 23 Dec 2026, 22:38 (round 1 of the lineage). Every number of this note is a **development result**
(protocol, Amendment 4, A4.2): the datasets were used to design the method. Status of each statement: numerical
unless labelled otherwise. Count that decides everywhere: passes + matrix passes to a relative gap of 1e-6.
The note is written as the work goes.

## 0. Overview

**Question.** `adam_curv_psi` (lineage design_adam_curv; engine `_curv.py`) feeds Adam's second moment with a
curvature matrix. For K > 2 classes it pays for it: 91.6 matrix passes on sensorless (K = 11) against 13 passes of
gradients, 8.0 against 6.8 on shuttle (K = 7). What is the cheapest way to feed that matrix?

**Main finding: the edge form (identity proved, gain numerical).** For one row with probabilities `p`,

    diag(p) - p p^T = sum over the pairs of classes a < c of  p_a p_c (e_a - e_c)(e_a - e_c)^T

(a weighted graph Laplacian on the classes; proof in Section 2). The curvature of a row is a sum of K (K-1)/2
positive rank-one class terms of total weight (1 - |p|^2)/2, and a row that hesitates between two classes has one
term that matters, not 55. Keep, for every curvature row, at most m = 2 pairs in expectation by thresholded sampling
(unbiased, positive weights: the sampled matrix stays positive semi-definite), and compute the Gram matrix of a pair
on the rows that kept it only. The charge of one feed of V falls from K (K-1)/2 * s/n to at most 2 s/n matrix
passes, made by `prob.weighted_gram` itself (nothing is charged by hand). For K = 2 the term is unchanged.

**Two methods submitted, both strict, both `adam_curv_psi` with one change each (Section 6; evaluator's figures at
23:20, ten-seed medians of the registered procedure, development results):**

* `cc_curv_edge` (submission 1223-224730; auditor: pass): the edge form. **Better than the best published method
  on 10 of the 10 datasets the evaluator had run** (of 13 counted; mnist not measured yet, rcv1 and realsim cannot be
  run: dense data only). sensorless 16.12 where `adam_curv_psi` has 104.6 and no published method reaches; shuttle
  5.994 against 14.76 (target 74.61); connect4 4.176 against 4.576; seismic 5.32 against 5.591; mushrooms,
  phishing, codrna, ijcnn1 and protein as `adam_curv_psi` to the last digit; w8a 15.42 against 20.78, which is a
  tuning accident and not a gain of the edge form (Section 6, item 1).
* `cc_curv_rows2` (submission 1223-230742; best of the lineage by the geometric mean, 0.4516 against 0.4721): the
  edge form and `s = max(1024, 2 * 4^psi * D)` curvature rows per feed instead of `max(1024, 8 D)`, a rule fitted
  on these datasets. **Better on 10 of the 10 datasets run**; protein 9.161 against 13.22, connect4 3.358 against
  4.176, w8a 18.56, sensorless 17.76, the six others as `cc_curv_edge`.

The integrators took the edge form at 22:59 and 23:08 (`mf_merge3` of merge_free, `ms_adam_one_v2` of
merge_strict: 13 of 13 on the scoreboard of 23:20, with sensorless 16.12 and shuttle 5.994).

**Ingredients others can take** (Section 7 gives the functions):

1. `curvature_term(prob, idx, P, w, shape, pairs, rng)` of `_cc_curv.py`: one sampled curvature term, as the full
   gauge-reduced matrix, as K class blocks or as the Kronecker pair, exact or in the edge form. Any engine that
   calls `prob.weighted_gram` K or K (K-1)/2 times per feed can call it instead, with `pairs = 2`.
2. The rule of rows `max(1024, 2 * 4^psi * D)` (switch `mult_psi` of `_cc_curv_v3.py`): fewer curvature rows where
   the row norms are not dispersed. Fitted; gains on protein and connect4 only.
3. Three facts to keep: the number of curvature ROWS cannot be cut on sensorless, shuttle, mushrooms (it is the
   pairs that can); V must keep being fed (freezing it after 3 or 5 passes loses w8a, protein, sensorless,
   mushrooms, and rewriting the table rows without feeding V does not repair it); a feed per half pass is better
   than a feed per pass.

**What failed (Section 5, with figures).** Lazy refresh and a frozen V; a feed per pass; probabilities read from
the table; one pair per row (slow seeds), three or four (no better); memory 0.75 of V; the full matrix for protein
(14.5 against 10.3 for the Kronecker pair); a decreasing step during the first pass; a smaller first feed; **mnist
with a curvature V**: the class blocks with the edge form do converge there (13.5 to 15.7 on two seeds, one run
each, where the Kronecker pair needs 92 passes) but not reliably below the target 14, and the diagonal method of the
merged candidates has 12: open, not submitted.

**Targets of the task.** sensorless far below 100: yes (16.12, evaluator). shuttle below 75: yes (5.994). protein
below 33: yes (9.161). w8a below 25: yes (18.56; the target has moved to 20.68). mnist below 14 with a curvature V:
no. No dataset that the two matrix designs won is lost among those run.

Sections: 1 files, 2 the identity and the sampling, 3 checks, 4 experiments on the cost, 5 failures, 6 results of
the registered procedure, 7 the module, 8 not checked, 9 log.

## 1. Files

Private copy of the harness (not in the repository; `bash adam/tools/dev_copy.sh cheapcurv`). Kept in the
repository under `adam/dev2/cheapcurv/`:

* submitted: `cc_curv_edge.py` with the engine `_cc_curv.py`; `cc_curv_rows2.py` with the engine `_cc_curv_v3.py`
  (`_cc_curv.py` plus the switches `damp_kind` "trace", `rows_psi`, `mult_psi`, `rm_t0`);
* not submitted: `cc_curv_rows.py` (first rule of rows, without the floor of 1024; engine `_cc_curv_v2.py`), the
  development method files `cc_curv_dev.py`, `cc_curv_dev2.py`, `cc_curv_dev3.py`, `cc_curv_dev4.py`,
  `cc_curv_dev5.py` (they take the overrides of the experiment lists), the diagnosis engines `_cc_curv_v4.py`
  (`freeze_after`, `lazy_rows`) and `_cc_curv_v5.py` (`snr`);
* scripts: `make_engine.py` (builds `_cc_curv.py`, `_cc_curv_v2.py`, `_cc_curv_v3.py` from the submitted `_curv.py`
  of design_adam_curv, to be placed next to it as `_curv_orig.py`, by exact textual replacements: the script IS the
  diff to that engine), `make_engine_v4.py`, `make_engine_v5.py`, `check.py`, `exp.py`; the experiment lists
  `lists/e1.json` to `lists/e15.json`; `tuned_psi.json` (the `lr` selected for `adam_curv_psi` in its designer's
  copy, used by the lists).

Every command below is run from the root of the private copy, on the cluster, through `adam/tools/cluster.py`.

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

Rerun at 23:07 on `_cc_curv_v3.py` (`python3 work/check.py _cc_curv_v3`): the same figures in the three items.
Not run on the other versions (Section 8).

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

### 4c. How few curvature rows? (list e7; seeds 0 to 3 on the seven datasets with psi below 0.75, seeds 4 to 7 on the three others)

Sum = passes + matrix passes, one run per seed. Row rules: `max(rows, mult * D)`, D the side of the matrix.

| dataset (psi) | V1: 1024, 8 per dim | S: 512, 4 | S2: 256, 2 | S1: 128, 1 | S2q: 256, 2, a feed per quarter pass | Spsi: 512 (1+psi), 4 (1+psi) |
|---|---|---|---|---|---|---|
| codrna (0.02) | 2.72 x4 | 2.61 x4 | 2.56 1.55 2.56 2.56 | 2.53 x4 | 2.57 x4 | 2.61 2.11 2.61 2.61 |
| phishing (0.10) | 7.37 7.37 7.37 7.96 | 7.31 7.31 7.31 7.85 | 6.42 7.96 6.97 6.96 | 8.26 10.31 10.31 9.28 | 9.87 7.18 9.87 7.18 | 7.93 9.04 7.38 7.93 |
| protein (0.12) | 13.24 13.23 13.23 13.23 | 10.67 10.66 11.81 11.82 | 9.90 9.90 9.90 10.98 | 11.56 10.51 10.52 10.51 | 10.47 x4 | 10.84 10.85 13.11 10.84 |
| ijcnn1 (0.26) | 2.76 2.76 2.76 3.28 | 2.63 x4 | 2.57 x4 | 2.53 x4 | 2.59 x4 | 2.67 x4 |
| connect4 (0.59) | 3.62 4.17 4.18 4.18 | 3.85 3.84 3.84 3.32 | 3.16 3.67 3.67 3.16 | 4.09 4.09 4.60 4.09 | 3.22 3.75 3.75 3.75 | 3.50 4.04 4.04 3.50 |
| seismic (0.65) | 5.32 5.32 5.32 4.83 | 5.17 x4 | 5.59 5.08 5.09 5.59 | 6.55 6.55 5.04 6.55 | 5.12 x4 | 5.28 5.28 5.28 4.76 |
| mushrooms (0.71) | 9.96 8.84 12.40 9.56 | 7.49 12.45 7.49 7.50 | 6.52 6.52 17.07 7.58 | 6.78 7.29 40.22 6.27 | 6.24 7.94 - 5.68 | 8.62 43.30 9.21 9.22 |
| shuttle (0.94), seeds 4 to 7 | 4.94 4.41 17.03 4.93 | 5.24 25.79 28.87 5.75 | | | | |
| w8a (0.95), seeds 4 to 7 | 20.78 x4 | 18.93 18.94 18.94 18.93 | | | | |
| sensorless (0.995), seeds 4 to 7 | 12.06 13.21 26.83 14.35 | - 13.24 20.77 12.17 | | | | |

Reading (numerical, one run per seed): two rows per dimension are enough where psi is at most 0.65 (protein 9.9
instead of 13.2; phishing, connect4, codrna, ijcnn1 a little lower); one row per dimension is too few on phishing,
seismic, connect4; on mushrooms (psi 0.71) every reduced rule has one slow or failed seed of four; on the three
datasets with psi of at least 0.94 four rows per dimension already cost seeds on shuttle and sensorless (w8a gains).
Rule drawn from this table, FITTED on it: `s = max(256, 2 D) * 4^psi` (method file `cc_curv_rows`, Section 6).

### 4d. Curvature rows taken from the gradient batches (list e16; engine `_cc_curv_v6.py`, switch `curv_rows` "batch")

In `adam_curv_psi` and in the two methods above a feed of V draws its s rows from its own law and computes their
residuals at the current iterate: s gradients per feed, charged as passes (on mushrooms 15 feeds of 1024 rows are
1.9 passes out of 7.6; on protein 3.0 out of 10.1 before the rule of rows). The rows of the last gradient batches
have fresh probabilities already. With the weights `1/|B|` for a permutation batch and `cnt_j / (|B| n Q'_j)`,
`Q'_j = (b_perm/|B|)/n + (b_imp/|B|) p_j`, for a batch with an importance part (the density of the mixture when
the permutation part is read as a uniform sample of all the rows: true marginally over the permutation, derived),
a feed charges its Gram matrices only. The weights of the gradient estimator itself were not used: they condition
on the rows already visited in the pass and put almost all the weight on the few importance draws at the end of a
pass (derived from the formula of `_curv.py`; not measured).

Sum = passes + matrix passes, one run per seed, seeds 0 to 3, `lr` of `adam_curv_psi`, on the configuration of
`cc_curv_rows2`.

| dataset | fresh rows (`cc_curv_rows2`) | batch rows | batch rows, a feed per quarter pass | batch rows, twice the rows |
|---|---|---|---|---|
| codrna | 2.72 x4 | 2.72 x4 | 2.80 2.79 2.79 3.32 | 2.92 x4 |
| connect4 | 3.36 3.89 3.89 3.36 | 3.39 3.39 3.39 3.92 | 3.54 3.54 3.54 4.10 | 3.75 3.74 3.74 3.74 |
| ijcnn1 | 2.76 2.76 2.76 3.28 | 2.77 x4 | 2.85 2.86 2.85 2.86 | 3.01 3.00 3.00 3.01 |
| mushrooms | 9.96 8.84 12.40 9.56 | 9.60 14.74 8.98 8.33 | 6.74 16.11 14.56 6.74 | 10.92 13.22 10.93 10.16 |
| phishing | 7.37 7.37 7.37 7.96 | 8.28 10.08 7.68 8.86 | 10.10 10.85 7.33 8.73 | 10.49 9.12 7.75 9.11 |
| protein | 10.27 10.27 11.33 10.28 | 10.47 9.35 9.36 8.77 | 9.05 8.98 9.00 9.64 | 10.58 9.94 9.92 9.94 |
| seismic | 5.32 5.32 5.32 4.83 | 5.37 5.37 5.36 4.84 | 5.00 5.54 5.54 5.00 | 5.69 5.69 5.15 5.15 |
| sensorless | 39.26 24.50 12.04 25.64 | 13.57 12.40 11.24 14.73 | 14.02 15.34 14.02 16.76 | 14.52 14.51 18.48 13.18 |
| shuttle | 5.47 4.93 14.92 4.93 | 4.47 17.28 11.92 5.00 | 6.96 8.08 8.68 5.25 | 6.56 8.23 5.43 4.86 |
| w8a | 20.71 20.72 20.71 20.71 | 20.00 20.00 18.90 20.00 | 22.78 19.23 19.23 18.05 | 21.88 21.89 21.88 21.88 |

Reading: equal on five datasets, lower on sensorless (at this `lr`, where the fresh rows are irregular: Section 5,
item 13), protein and w8a, higher on phishing by about one, irregular on mushrooms and shuttle as every variant. The
ten-seed figures are in Section 6 (`cc_curv_batch`).

## 5. What failed, with figures

Kind: one run per seed, seeds 0 and 1 unless said, at the `lr` of `adam_curv_psi`, budget 40 passes.

1. **Lazy refresh** (switch `lazy_tol`: a scheduled feed of V is skipped when `sum_i |x_i|^2 |kappa_i - kappa_i^ref|
   / sum_i |x_i|^2 kappa_i^ref < tol`, kappa from the table, free). Status: refuted as a saving. Lists e1 and e2.
   Tolerance 0.1 (0.03; 0.3), sums against the method with every feed:
   w8a not reached, gap 1.1e-5 at 40 passes (not reached, 2.0e-6; not reached, 5.9e-5) against 20.8;
   protein not reached, 2.3e-6 (25.8 and 24.8; not reached) against 13.2;
   phishing 7.43 and 8.43 (7.60, 7.61; 9.85, 8.85) against 7.37;
   mushrooms 9.96 and 8.84, unchanged (same; 15.29, 10.85);
   sensorless with the edge form 14.7 and not reached (11.8, 12.8) against 11.1 and 12.2;
   shuttle with the edge form 5.36, 4.85 (5.94, 4.91) against 5.47, 4.93; connect4 3.22 against 3.32; seismic 5.71,
   5.21 against 5.32; codrna 2.69 against 2.72; ijcnn1 2.72 against 2.76.
   The saving is at most 0.4 matrix passes once the edge form is in place, and the risk is a failure. What the
   diagnosis note measured (a Hessian taken once at a gap of 1e-3 is as good as the Hessian at the solution) was an
   exact Hessian with a normalized step; here V is a sampled matrix averaged over about two feeds, and freezing it
   freezes its sampling error. Item 7 separates the two things a feed does (it feeds V; it rewrites table rows).
2. **A feed per pass at most** (`refresh_cap` 1.0 instead of 0.5; list e5, seeds 0 to 3): worse on mushrooms (11.6
   to 13.8 against 8.8 to 12.4), phishing, protein (14.5 against 13.2), w8a (22.2 to 23.3 against 20.8),
   sensorless, shuttle, ijcnn1; equal within 0.1 on codrna, seismic, connect4.
3. **Probabilities of the curvature rows read from the table** (`curv_rows` "table": no gradient charged for a feed;
   list e5): better on protein (12.6 against 13.2) and mushrooms (9.2), worse on seismic (6.93 against 5.32), ijcnn1
   (3.80 against 2.76), w8a (23.1 against 20.8), phishing (8.1 against 7.4), shuttle (7.15 against 4.9, but the same
   7.15 on the four seeds where the fresh rows give 14.9 once).
4. **One pair per row** (edge form, m = 1): sensorless 12.6 and 25.9, shuttle 4.9 and 35.6. **Three or four pairs**
   with the same rows: not better than two (Section 4a).
5. **Memory 0.75 of V** on sensorless and shuttle: slower (16.5 to 26.1 against 12.1 to 13.2 on sensorless with the
   same rows of rule B; shuttle 7.0 on four seeds of four against 4.4 to 14.9).
6. **Class blocks for the large matrices** (shape "blocks", K matrices d x d, with the factor 2 of the lineage
   design_adam_matrix, edge form with 2 pairs; lists e3 and e6, seed 0, 20 to 25 passes): protein 11.0 passes + 5.2
   matrix passes = 16.2 at `lr` 0.016 without damping against 13.2 for the Kronecker pair, not reached at `lr` 0.05,
   diverged at 0.15; mnist: gap between 0.5 and 1.1 at the end for every pair tried, `lr` in {0.02, 0.06, 0.2,
   0.6} without damping (25 passes, with `lazy_tol` 0.1) and `lr` in {0.1, 0.3, 1} with a trace damping in {0.03,
   0.1, 0.3, 1} (20 passes). Trace of one mnist run (`lr` 0.3, damping 0.3; `CURV_DEBUG=40`, 3 passes): from 0.8
   passes on every step is shortened by the clipping to a root-mean-square logit change of 1, the largest entry
   of W is about 10, the mean of kappa falls to 0.03: the iterate runs to a region where the model is
   over-confident and the curvature vanishes. These steps were all too long for mnist: item 11 gives the same
   shape at steps of 0.006 to 0.018, where it converges.
7. **What a feed brings: V or the table?** (list e10; engine `_cc_curv_v4.py`, switches `freeze_after` and
   `lazy_rows`; seeds 0 and 1, sums, "-" with the gap at 40 passes.) "Frozen from P passes": no feed after P passes.
   "Rows still rewritten": the skipped feeds still recompute their curvature rows and write them in the table, with
   no Gram matrix.

   | dataset | every feed | V frozen from 3 passes | same, rows still rewritten | V frozen from 5 passes | same, rows still rewritten |
   |---|---|---|---|---|---|
   | w8a | 20.79; 20.78 | - (3.9e-5); - (4.3e-5) | - (4.6e-5); - (5.0e-5) | - (3.9e-6); - (4.1e-6) | - (4.9e-6); - (5.1e-6) |
   | protein | 13.24; 13.23 | - (1.4e-6); - (1.6e-6) | - (2.4e-6); - (2.8e-6) | 19.95; 21.96 | 23.95; 25.95 |
   | sensorless | 18.87; 13.20 | - (2.1e-5); 31.09 | - (1.4e-5); 35.09 | - (8.6e-5); 14.39 | - (8.1e-5); 15.43 |
   | mushrooms | 9.96; 8.84 | 25.07; 22.05 | 30.09; 26.05 | 11.40; 10.39 | 12.41; 11.43 |
   | phishing | 7.37; 7.37 | 7.43; 6.93 | 7.93; 7.43 | 7.19; 7.19 | 7.20; 7.19 |
   | shuttle | 5.47; 4.93 | 5.36; 4.85 | - (1.0e-4); 4.35 | 5.47; 4.93 | 5.47; 4.93 |

   Rewriting the rows without feeding V does not help (it is never better than the plain freeze): the loss comes
   from the frozen V. Status of "the sampled second moment must keep being fed": numerical, six datasets, two seeds.
   Not separated: sampling error of the frozen matrix against the change of the curvature between 3 to 5 passes
   and the solution (one feed on many rows at the time of the freeze would tell; not run).
8. **The full matrix for protein** (`full_max` 1024, so that (K-1) d = 712 is factorized whole; list e11, seeds 0 and
   1, four values of `lr`): best 14.5 (11 + 3.5, rule of rows of `cc_curv_rows2`) and 22.4 to 23.7 (8 rows per
   dimension) against 10.27 for the Kronecker pair on the same seeds and `lr` = 0.016. In the three shapes `lr` =
   0.03 is twice as slow as 0.016 and 0.06 diverges: on protein the step is bounded near 0.016 whatever the matrix.
9. **A decreasing step during the first pass** (`rm_t0` 8: step at most `1/(1 + t/8)` until the first permutation
   is complete, the first-pass law of the lineage design_adam_matrix; list e9, seeds 0 and 1): mnist still at a gap
   of 0.55 to 1.1 after 20 passes; elsewhere equal or slower (ijcnn1 3.28 against 2.76, shuttle 5.97 and 6.49
   against 5.47 and 4.93, mushrooms 8.25 against 9.96 and 8.84).
10. **A smaller clipping radius on mnist** (list e8, seed 0, 20 passes): the gap reached is set by the radius and
    not by `lr` (radius 0.03: 2.2e-3; 0.1: 2.0e-2; 0.3: 0.12 to 0.16, class blocks; Kronecker pair 3.2e-2 and
    0.15): every step is clipped, the method is then a normalized step of constant length and stalls at that length.

11. **Class blocks on mnist with small steps** (lists e13, e14a, e14b; engine `_cc_curv_v5.py`; one run per
    seed, 20 passes; trace damping `damp` = the diagonal of each block raised by `damp` times its mean). With the
    blocks the method does converge on mnist where the Kronecker pair needs 92 passes, at steps of 0.006 to 0.018:
    with 6272 curvature rows, seed 0: 13.1 passes + 4.8 matrix passes = 17.9 (`lr` 0.012, `damp` 0.1), 19.1 + 6.4,
    20 + 6.7; with the rule of rows of `cc_curv_rows2` (1843 rows), seed 0: 13 + 1.65 = 14.65 (`lr` 0.008, `damp`
    0.03), 15.73 (0.012, 0.3), 15.75 (0.008, 0.1), 17.86 (0.018, 0.3), not reached or diverged at `lr` 0.018 and
    0.027 with `damp` at most 0.1; seed 1: 14.61 (0.018, 0.3), 15.72 (0.012, 0.3), 20.05 (0.012, 0.1). With Adam's
    ratio as a trust factor (`snr` 0.9, the ingredient of the lineage design_adam_matrix: the direction is
    multiplied by min(1, |P m_hat|^2 / average of |P g|^2)) larger steps become usable and nothing is gained: seed 0,
    13.50 (`lr` 0.2, `damp` 0.3), 16.8 (0.3 and 0.45, `damp` 1), 21.1 (0.3, 0.3). The edge form holds there too:
    all pairs 14 passes + 9.5 matrix passes = 23.5, two pairs 14 + 1.7, one pair not reached. **Status: open.
    Between 13.5 and 15.7 on two seeds, one run each, against a target of 14 and 12 for the diagonal method of the
    merged candidates: not submitted.** The landscape in `lr` is not monotone (seed 0, `damp` 0.3: 22.3, 15.7,
    17.9, not reached for 0.008, 0.012, 0.018, 0.027), which a tuning on two seeds would not handle well.
12. **A smaller first feed** (`rows0_mult` 2 or 1 instead of 4; list e15, ten datasets, seeds 0 to 3, on the
    configuration of `cc_curv_rows2`): the sums move by the cost of the Gram matrix saved (0.03 to 0.4) on codrna,
    phishing, protein, seismic, connect4; with the factor 1 mushrooms has one seed at 25.0 and w8a one at 32.4.
    Not adopted.
13. **Caveat on every single-run comparison on sensorless** (found with list e15): at `lr` 0.259, 3813 curvature
    rows instead of 3840 give 39.3, 24.5, 12.0, 25.6 on seeds 0 to 3 where 3840 rows gave 18.9, 13.2, 13.2, 12.1.
    A single run on sensorless carries that much noise; the choices of Section 4a (two pairs, the rows) rest on 2
    to 6 such runs per configuration and on the ten-seed figures of Section 6 for the configuration kept.

## 6. Results of the registered procedure

Tuning on seeds 0 and 1, ten reporting seeds 10 to 19, median of passes + matrix passes to 1e-6, [smallest,
largest] over the seeds. **Evaluator's figures** (its own tree; printed by `python3 adam/tools/dev_score.py --methods
<method>` from the root of the evaluator's copy, read-only, and by the scoreboard at 23:20). The cells that this
lineage also ran in its own copy (driver, `--only`) gave the same figures to the last digit for `cc_curv_edge`
(shuttle, seismic, connect4, sensorless) and for `cc_curv_rows2` (protein, w8a, connect4, sensorless).

| dataset | target at 23:20 (method) | `adam_curv_psi` | `cc_curv_edge` (submission 1223-224730) | `cc_curv_rows2` (submission 1223-230742) |
|---|---|---|---|---|
| mushrooms | 13.18 (bp_ssn_bns_c20, added) | 9.546 | 9.546 [8.837, 9.958] | 9.546 |
| phishing | 12.54 (bp_ssn_bns_c20, added) | 7.374 | 7.374 [7.36, 8.549] | 7.374 |
| codrna | 4.501 (sketchysaga_nys) | 2.72 | 2.72 [2.72, 2.722] | 2.72 |
| shuttle | 74.61 (bp_ssn_bns, added) | 14.76 | **5.994** [4.404, 29.68] | 5.994 |
| ijcnn1 | 5.502 (sketchysaga_ssn) | 3.283 | 3.283 [2.761, 3.283] | 3.283 |
| protein | 32.75 (bp_ssn_bns, added) | 13.22 | 13.22 [11.83, 13.24] | **9.161** [9.158, 10.27] |
| w8a | 20.68 (bp_ssn_bns, added) | 20.78 (not better) | 15.42 [14.33, 40.17] (see below) | 18.56 [17.48, 19.63] |
| seismic | 10 (sketchysaga_ssn) | 5.591 | 5.32 [5.317, 5.322] | 5.32 |
| connect4 | 7.085 (bp_ssn_bns_c20, added) | 4.576 | 4.176 [3.626, 4.18] | **3.358** [3.355, 3.885] |
| sensorless | none reaches | 104.6 (13 + 91.6) | **16.12** [14.36, 22.32] (14.05 + 3.32) | 17.76 [17.75, 18.9] |
| mnist | 14 (sketchysaga_ssn) | fails (107.9, 9/10, its author's figure) | not measured at 23:20 | not measured at 23:20 |
| rcv1, realsim | 9.003, 8 | cannot run (dense data only) | cannot run | cannot run |

**Evaluator's count at 23:20: `cc_curv_edge` better on 10 of the 10 datasets run (13 counted; mnist not measured
yet, the two sparse datasets cannot be run), auditor's reading of the rules: pass; `cc_curv_rows2` better on 10 of
10 run**, geometric mean of figure/target 0.4721 and 0.4516 over the nine datasets with a target (`adam_curv_psi`:
9 of 10 run, 0.548). At 1e-9: 8 and 8. Default rule: 9 and 8. These are two of about 30 submissions on the
scoreboard at that time (A6.4), and development results (A4.2).

Four things a reader must know.

1. **For K = 2 and for the Kronecker pair the edge form changes nothing mathematically, and the docstring of the
   submitted `cc_curv_edge.py` says "same iterates" for K = 2: that is wrong in floating point.** The sampled term is
   the same up to rounding (the weight of the single pair is computed by another formula). On mushrooms, phishing,
   codrna, ijcnn1 and protein the evaluator's ten figures and the selected `lr` are identical for `adam_curv_psi` and
   `cc_curv_edge`. On w8a the rounding changed the outcome of the tuning (`lr` 0.0771 instead of 0.0459) and the
   ten figures: 15.42 [14.33, 40.17] with two slow seeds (40.17, 27.27) instead of 20.78 [19.74, 20.79]. **The w8a
   figure of `cc_curv_edge` is a tuning accident, not an effect of the edge form**; what it shows is that w8a has a
   faster and less regular regime at a larger step, which the tuning on two seeds takes or not.
2. The gain of the edge form is on the datasets with K > 2 and a full matrix: sensorless 104.6 to 16.12, shuttle
   14.76 to 5.994, connect4 4.576 to 4.176, seismic 5.591 to 5.32. On sensorless the matrix passes at the
   checkpoint that reaches 1e-6 go from 91.6 to 2.59 (medians over the ten seeds, computed from the evaluator's
   cells by a script of this lineage; `dev_score.py` prints 3.318 next to the figure, a statistic this note did not
   trace), and the passes stay at 13 to 14.
3. The rule of rows of `cc_curv_rows2` was fitted on these datasets (Section 4c). It changes protein (13.22 to
   9.161), connect4 (4.176 to 3.358) and, through the tuning, w8a and sensorless whose rows change by less than 7 %:
   sensorless 17.76 against 16.12 is within what a different selected `lr` gives, not a loss of the rule
   (numerical, not separated).
4. Loop seconds (indicative: the jobs run on shared nodes; evaluator's medians): sensorless 4.1 s (`adam_curv_psi`
   5.0 s; no published method reaches), shuttle 0.37 s (0.47; `nus_saga` 1.57 s, `bp_ssn_bns` 0.59 s), connect4
   1.02 s (0.66; `cov_saga` 0.63 s, `bp_ssn_bns_c20` 0.54 s), seismic 0.91 s (0.70; `sketchysaga_ssn` 0.37 s),
   protein 3.2 s (2.3; `cov_saga` 2.0 s, `bp_ssn_bns` 9.5 s), w8a 4.4 s (3.1; `table_adam` 12.4 s, `bp_ssn_bns`
   3.7 s). The method is slower in seconds than the published method it beats in passes on connect4 and seismic.

**At lam = 1e-2/n** (own copy only, registered procedure, `python3 adam/bench/drive.py submit --stage B --methods
cc_curv_edge --only sensorless,shuttle,connect4,seismic`, then `python3 adam/tools/dev_score.py --lam ill --methods
cc_curv_edge`): sensorless 93.97 [92.89, 93.98], 7/10 (82 passes + 11.0 matrix passes; no published method
reaches), shuttle 87.89, 6/10 (no published method reaches), seismic 5.317 10/10 (target 11), connect4 3.899 10/10
(published cells incomplete). The sums on sensorless and shuttle are close to the budget of 100: at this lam the
method reaches, slowly, and not on every seed.

**Other lineages.** The integrators took the edge form at 22:59 (`mf_merge3`, lineage merge_free) and 23:08
(`ms_adam_one_v2`, lineage merge_strict); both are at 13 of 13 on the scoreboard of 23:20 with sensorless 16.12 and
shuttle 5.994, the figures of `cc_curv_edge`.

## 7. The module: what to import and how

File `adam/dev2/cheapcurv/_cc_curv.py` (the submitted engine; `_cc_curv_v3.py` holds the same two functions).

* `edge_terms(P, w, pairs, rng) -> (ia, ic, keep, Wt)`: the pairs of classes, which (row, pair) items are kept and
  their weights. `P` is the `(s, K)` array of probabilities (`prob.probabilities(residuals, rows)`), `w` the weights
  of the rows, `pairs` the budget m per row (0 or at least K (K-1)/2: every pair, exact), `rng` a numpy Generator.
* `curvature_term(prob, idx, P, w, shape="full" | "blocks" | "kron", pairs=0, rng=None, Q=None) -> (S, items)`: one
  sampled term `S = sum_i w_i (diag(p_i) - p_i p_i^T) (x) x_i x_i^T`. "full": `((K-1) d)^2` in the gauge basis
  `core.gauge_basis(K)`; "blocks": `(K, d, d)`, block k = `sum_i w_i p_ik (1 - p_ik) x_i x_i^T`; "kron": the pair
  `(A, B)` of `_curv.py`. `items` is the number of (row, Gram) items charged: the matrix passes of the call are
  `items/n`, charged by `prob.weighted_gram` inside.
* To adopt in an engine that feeds a matrix second moment: replace the loop of `prob.weighted_gram` calls of one feed
  by `S, _ = curvature_term(prob, rows, P, w, shape, 2, rng)` and average `S` as before. Draw `rng` from the seed
  (here `np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])`, the stream that also draws the rows).
  Keep the number of ROWS of the feed: the saving comes from the pairs, not from the rows (Section 4a).
* In `_curv.py`-type engines: the switches `pairs` (2), and in `_cc_curv_v3.py` `mult_psi` (4, with `rows` 1024 and
  `rows_mult` 2) for the rule of rows of `cc_curv_rows2`.

## 8. Not checked

* The checks of Section 3 were run on `_cc_curv.py` and `_cc_curv_v3.py`; `_cc_curv_v2.py`, `_cc_curv_v4.py` and
  `_cc_curv_v5.py` (development engines, no submission) were not checked against `adam.py`.
* No ablation ladder from plain Adam was measured by this lineage: the ladder of `adam_curv_psi` (note of
  design_adam_curv, Section 7) is the ladder of these methods up to the last rung, and the last rung (the edge
  form; the rule of rows) is measured here on the datasets where it changes something.
* The number of pairs (2) and the rule of rows were chosen on seeds 0 to 7 of the stage A datasets: no dataset
  outside them was used. Nothing was measured at K between 12 and 100, where a row may hesitate between more than
  two classes at the solution and two pairs per row may be too few.
* The variance of the thresholded sampling was measured on one configuration (Section 3, item 3); no bound on the
  spectral error of the sampled matrix is proved.
* 1e-9 and lam = 1e-2/n: only what Section 6 gives (the evaluator's 1e-9 column; four datasets at the second lam,
  own copy). No timing on an unloaded node.
* The class-block shape with the edge form was tried inside this engine only (Section 5, items 6 and 11); it was
  not tried inside `_amat.py`, where the blocks are fed by small batches at many updates.

## 9. Log (clock of the machine)

* 22:38 start; reading (Amendments 4 to 6, README, `_curv.py`, `_amat.py`, the six notes' overviews).
* 22:44 engine `_cc_curv.py` (edge form, class blocks, rules of rows, lazy refresh) built from `_curv.py`; checks
  of Section 3 at 22:45.
* 22:45 to 22:47 lists e1, e2, e4: the edge form with 2 pairs holds on sensorless and shuttle; lazy refresh fails.
* 22:47 submission of `cc_curv_edge`. 22:48 list e3 (class blocks on mnist and protein: fail). 22:50 list e5.
* 22:51 own registered runs of `cc_curv_edge` (four datasets at lam main; at 22:57 the same four at lam ill).
* 22:55 scoreboard: `cc_curv_edge` at 9 of 9 run; the w8a difference traced to the tuning (23:09).
* 22:57 list e7 (how few rows). 22:59 `cc_curv_rows` in the own copy: mushrooms loses four seeds; 23:02
  `cc_curv_rows2` with the floor; 23:07 its check and its submission.
* 22:54 to 23:06 mnist: lists e6 (trace damping), e8 (clipping radius), e9 (decreasing first-pass step): no.
* 23:09 list e10 (frozen V, rows rewritten or not). 23:10 list e11 (full matrix on protein).
* 23:12 to 23:28 mnist: lists e12 to e14 (Adam's ratio as trust factor; small steps; rule of rows): 13.5 to 15.7.
* 23:24 list e15 (first feed). 23:20 scoreboard read: both submissions at 10 of 10 run, the two integrators at 13.
