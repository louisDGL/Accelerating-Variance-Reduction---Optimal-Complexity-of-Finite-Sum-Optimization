# Audit of the added published baselines (auditor audit_pub, 24 December 2026)

Every figure on the benchmark's datasets is a development result (protocol, A4.2). A figure is passes + matrix passes
to a relative gap of 1e-6. Status words: proved, derived, numerical, heuristic, open, refuted.

## 0. Overview

**Asked.** Are the published baselines that set or could set a target (`bp_dcd_lr`, `bp_mbsdca`, `bp_dcd_me`,
`bp_tron`, `bp_dss_ncg`, and the sources of `bp_ssn_bns`) faithful to their papers, strong enough, and charged
correctly? Is a published method missing that would lower a target?

**Found.**
1. **No accounting fault.** My recount agrees with the harness on every method (Section 3). The three targets of the dual
   methods (mushrooms 5.5, rcv1 5.5, realsim 5.501) stand.
2. **`bp_dcd_lr` is as strong as the method can be.** My own implementation (other parametrization of the row problem,
   exact solve, C code) gives on seeds 10 to 14 the same passes as the evaluator's cell on mushrooms (4.5, 5.5, 6, 5,
   5.5) and rcv1 (5.5 five times), and LIBLINEAR's compiled solver called through scikit-learn follows the same curve.
3. **For K > 2 the dual method lowers no target, and this is not an implementation weakness**: with an exact row solve it
   needs 100 passes on seismic, 36 on mnist, and does not reach in 100 on shuttle, protein, connect4, sensorless.
4. **A published method was missing, and it lowers targets: NIM** (Rodomanov and Kropotov, ICML 2016), which was tested
   by its authors on this very problem (binary ridge logistic regression, `lam = 1/n`, start 0). It is a table method
   with a running mean of the per-row Hessians: the closest published relative of our leaders' common core. Ten-seed
   medians of the registered procedure, my copy: phishing **9.018** (target 12.54), codrna **4.0** (4.501), ijcnn1
   **4.0** (5.502), protein **18.01** (32.75). See Section 5 for w8a and connect4 with a tuned step length.
5. **Effect on the counts** (Section 5.4): the leaders at 10 keep 10 except `ac_half` (protein) and `hyb_switch`
   (phishing), now 9; `msi_half_v2`, the small strict algorithm, falls from 9 to 6.

**Failed / left.** NIM needs evaluator's cells and a reading by someone other than me: I wrote it. It cannot run on sparse
data or mnist, and does not reach on shuttle and sensorless at any step length tried.

## 1. Sources opened (rendered pages)

| method | source | pages |
|---|---|---|
| `bp_dcd_lr`, `bp_dcd_me` | Yu, Huang, Lin, Machine Learning 85 (2011), authors' PDF | 7, 11, 13 to 19, 21, 23, 24 |
| `bp_dcd_lr` | LIBLINEAR `linear.cpp`, `solve_l2r_lr_dual` (read as text) | whole function |
| `bp_mbsdca` | Takac, Richtarik, Srebro, arXiv:1507.08322v1 | 3, 4, 5 |
| `bp_ssn_bns` | Xu et al., arXiv:1607.00559v2 | 7, 8, 15 to 18 |
| `bp_ssn_bns` | Roosta-Khorasani, Mahoney, arXiv:1601.04737v3 | 8, 10, 11 |
| `bp_tron` | Lin, Weng, Keerthi, JMLR 9 (2008) | 631, 632, 635 |
| `bp_dss_ncg` | Byrd, Chin, Nocedal, Wu, authors' PDF | 5, 6, 15 to 19 |
| NIM | Rodomanov, Kropotov, PMLR 48 (2016) | 3 to 8 (page 2 as text) |

## 2. Code against paper

* **`bp_dcd_lr`: faithful.** Row problem (18) p. 7, Algorithm 4 p. 13, start (35), Algorithm 5 and (36) p. 14, random
  permutations and constants p. 21, tolerance schedule of `linear.cpp`: all as in the code. `C = 2/(lam n)`, no bias:
  the mapping is right (derived again; and numerically, scikit-learn's solution at that `C` has relative gap 5.6e-17 on
  codrna and below 1e-16 in absolute value on realsim against the harness's reference). There is no shrinking in
  LIBLINEAR's logistic solver, so none is missing. The one deviation (rows enter at their first visit) saves the pass
  that builds `w` from the initial dual point; it favours the baseline. Its size: the dual point at the start is 1e-8
  per row, and the SDCA papers start at 0, for which the pass is not needed. Legitimate.
* **`bp_dcd_me`: faithful** to Algorithms 6 and 7 with (47) to (51). Two choices not in the paper (stop at
  `max G - min G <= eps'`, the binary solver's schedule) are declared; Section 4 shows they do not matter.
* **`bp_mbsdca`: faithful to Algorithm 1, p. 4.** Equation (2), p. 3, is printed with a plus sign before the quadratic
  term, a misprint (Algorithm 1, line 7 has the minus); the docstring quotes the minus form as "(2)". Two declared
  departures, both in favour of the baseline: reshuffled batches, and a tuned factor `beta` in place of the safe one.
  The target at realsim (5.501) and the figure at rcv1 (5.506) are the tuned track; the paper's safe factor gives 6.501
  and 9.005.
* **`bp_ssn_bns`: faithful** to Algorithm 1 p. 7 and (9) p. 8, inside the line search (11a) to (11c), p. 10 of the second
  paper. The papers use conjugate gradients to 1e-6, the code an exact solve: not weaker. Xu et al. take unit steps from
  `w = 0` with no line search (footnote 10, p. 16); an accepted unit trial costs nothing more, since its residuals give
  the next gradient. **Not implemented: the paper's second law, partial leverage scores** ((10), p. 8; refreshed every 10
  iterations, p. 16). In its Figure 3 it needs the same sample size as the block-norm law and is not faster. Open for w8a.
* **`bp_tron`: faithful**, with (8) to (10) p. 631, Algorithm 2 p. 632, constants p. 635. `tron.cpp` not opened by me.
* **`bp_dss_ncg`: faithful** to Algorithms 5.1 and 5.2. Small difference: the code applies the test (3.9) to the first
  sample too, before the first step; the paper starts it after the first step.

## 3. Charges

Command (root of the private copy, through `cluster.py`): `recount.py --method M --dataset D --cfg C --passes 100
--stop-gap 1e-6 --seed 10 [--twice]`. All runs stop at the evaluator's figure of seed 10.

| method | dataset, configuration | harness | my tally | remark |
|---|---|---|---|---|
| `bp_dcd_lr` | mushrooms | 4.5 | 4.5 | twice: identical; 0 fallback projections |
| `bp_dcd_lr` | rcv1 | 5.500593 | 5.500593 | |
| `bp_mbsdca` | mushrooms, beta 1.693 | 7.504185 | 7.504185 | twice: identical |
| `bp_mbsdca` | rcv1, beta 1.515 | 5.0 | 5.0 | |
| `bp_dcd_me` | protein, 6 passes | 5.999972 | 5.999972 | 491 projections charged; twice: identical |
| `bp_dcd_me` | shuttle, 3 passes | 2.999977 | 2.999977 | 82 projections charged |
| `bp_tron` | mushrooms | 63 | 52 products + 11 values | twice: identical |
| `bp_tron` | rcv1 | 31 | 25 products + 6 values | |
| `bp_dss_ncg` | mushrooms, tuned | 32.996 | 15.464 + 17.532 for 42 sampled values | twice: identical |
| `bp_dss_ncg` | ijcnn1, default | 10.118 | 2.316 + 7.801 for 40 sampled values | |
| `bp_ssn_bns_c20` | phishing | 12 + 1.109 | 12 values + 1.109 | twice: identical |
| `bp_ssn_bns_c20` | connect4 | 6 + 1.090 | 6 values + 1.090 | |
| `bp_ssn_bns` | protein, shuttle | 9 + 23.752; 52 + 15.012 | the same | |

"Values" are function values computed by a helper that reads the data directly and charges one component gradient per row
(`newton_cg.py`, lines 49 and 50; for `bp_dss_ncg` its own sampled copy, `_bp_dss.py`, lines 55 to 58). I read both: the
charge equals the rows read. For `bp_dss_ncg` the 17.532 and 7.801 are the harness minus my tally, not an independent sum.

**Is one row visited = one component gradient fair?** Yes. The row problem uses one inner product and one row update,
the work of a component gradient; its scalar Newton steps touch no data. In seconds the picture differs, and the
protocol counts it apart.

## 4. Independent recomputation of the dual methods

Scripts `adam/dev2/auditor/pub/dcd_check.py` with `dcd.c`: each row block is maximized exactly (scalar equation `sum_k
p_k(tau) = 1`, `log p_k + c p_k = u_k - tau`); start at the dual point of `W = 0`; any K. The exact duality gap
is computed too, so the check does not rest on the harness's reference value.

`dcd_check.py mushrooms,rcv1 10,11,12,13,14 30 engine,own` ("engine" = the permutations of `bp_dcd_lr`, "own" = mine):

| dataset, permutations | passes to 1e-6, seeds 10 to 14 | with the duality gap in place of the primal gap |
|---|---|---|
| mushrooms, engine | 4.5, 5.5, 6, 5, 5.5 (evaluator's cell: the same) | 6.5, 7, 10, 6.5, 6.5 |
| mushrooms, own | 4.5, 5.5, 5.5, 4.5, 5.5 | 7, 7.5, 6, 6.5, 7 |
| rcv1, engine and own | 5.5 ten times | 6 ten times |

LIBLINEAR itself (`skl.py`, scikit-learn 1.6.1, seeds 10 to 12, relative gap after k epochs): rcv1 k = 5: 2.1e-6, 1.8e-6,
1.9e-6; k = 6: 2.9e-7, 2.8e-7, 2.9e-7. mushrooms k = 5: 2.2e-6, 1.3e-6, 1.4e-6; k = 6: 9.6e-7, 1.1e-6, 4.9e-7. It builds
its initial `w` with one more pass, not counted here. Consistent with 5.5.

Exact solve at 1e-9 on rcv1: 8, 9, 8, 8, 7.5 (LIBLINEAR's tolerance schedule: median 11). The present target there is already
8.0 (`bp_mbsdca`), so nothing changes.

**All K, exact row solve, seed 0, 100 passes** (`dcd_check.py phishing,...,mnist 0 100 engine`): codrna 19, ijcnn1 83,
seismic 100, mnist 36; not reached: phishing (gap 3.1e-5), w8a (1.1e-2), shuttle (7.8e-5), protein (0.13), connect4 (1.2e-2),
sensorless (3.1e-4). The targets are 10 on seismic and 14 on mnist. So the coarse inner tolerance is not what stops
`bp_dcd_lr` on phishing and w8a, nor `bp_dcd_me` on K > 2: it is the dual coordinate method itself (numerical, one seed).

## 5. A missing published method: NIM

### 5.1 The method
Rodomanov, Kropotov, "A Superlinearly-Convergent Proximal Newton-Type Method for the Optimization of Finite Sums", ICML
2016. Each row keeps the second-order Taylor model of its loss at the point of its last visit; the next iterate minimizes
the mean of these models plus the ridge term; then the visited rows are moved to the new point (Algorithm 1, p. 4). The
model starts empty, with no initial pass (Section 4.1, p. 5); the order is cyclic (Section 4.2); mini-batches are used
(p. 7). Their problem (12), p. 6, with `lam = 1/n` and start 0, is ours for K = 2, and their Figure 1 (p. 6) shows
convergence in a few epochs on a9a and covtype.

**Relation to our methods (derived).** The step can be written `W <- W - alpha (Hbar + lam I)^(-1) G`, with `Hbar` the
mean of the stored row Hessians and `G` the gradient of the stored model at `W`. Common with our leaders: a table that
starts empty, a running mean of the model Hessian, a full matrix. Different: no first moment, exponent 1, a second-order
table, no sampled curvature. The final report must cite it. The base_published note had dismissed its random-order
cousin (Kovalev, Mishchenko, Richtarik, arXiv:1912.01597) from that paper's figure, without a run.

### 5.2 Files and charges
`adam/dev2/auditor/pub/_bp_nim.py`, `bp_nim.py` (unit step, no tuned number: the paper's experiments), `bp_nim_step.py`
(the step length `alpha` in (0, 1], an input of Algorithm 1, tuned on the registered box). Choices of mine: softmax form,
one random permutation kept for the whole run as the cycle, exact solve, b = 128, refusal when `K d > 4096`. Charge: one
pass and `K(K-1)/2` matrix passes per pass over the rows; the linear solves cost seconds only, as for every Newton method
of the roster.
