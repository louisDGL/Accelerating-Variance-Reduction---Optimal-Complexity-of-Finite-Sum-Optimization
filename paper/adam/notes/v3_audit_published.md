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
   **4.0** (5.502), protein **18.01** (32.75) with the paper's unit step; with its step length tuned, protein **16.0** and
   w8a **13.004** (20.68).
5. **Effect on the counts** (Section 5.4). With the unit step the leaders at 10 keep 10, except `ac_half` and
   `hyb_switch` (9). With the tuned step w8a is lost by every leader but `pol_mf3_fl` (11.13): the strict leaders go from
   10 to 9, `msi_half_v2` from 9 to 5. The goal of 8 is still met by several strict methods.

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
  the next gradient (corrected on 25 Dec: except at the last iterate, where the trial costs one full pass; `bp_ssn_unit` without line search reaches
  1e-6 at 6.08 instead of 7.08 on connect4, see `v3_check_baselines_a.md`). **Not implemented: the paper's second law, partial leverage scores** ((10), p. 8; refreshed every 10
  iterations, p. 16). In its Figure 3 it needs the same sample size as the block-norm law and is not faster. Open for w8a.
* **`bp_tron`: faithful**, with (8) to (10) p. 631, Algorithm 2 p. 632, constants p. 635. `tron.cpp` not opened by me.
* **`bp_dss_ncg`: faithful** to Algorithms 5.1 and 5.2. Small difference: the code applies the test (3.9) to the first
  sample too, before the first step; the paper starts it after the first step.

## 3. Charges

Command (root of the private copy, through `cluster.py`): `recount.py --method M --dataset D --cfg C --passes 100
--stop-gap 1e-6 --seed 10 [--twice]`. The runs to the target give the evaluator's figure of seed 10.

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

Checks (numerical): recount exact on phishing (8.0, seed 10, twice identical), protein (18.017), w8a (36.0, seed 10, twice
identical) and connect4 (12.0); every run that reaches goes on to 1e-9 against the harness's reference value.

### 5.3 Figures
Registered procedure by the driver of my copy (`drive.py submit --stage A --methods bp_nim` or `bp_nim_step`, then
`dev_score.py`), ten seeds, median [min, max], all 10 of 10. The evaluator has not run them.

| dataset | target | unit step | tuned step (selected `alpha`) | at 1e-9 (best of the two; target) |
|---|---|---|---|---|
| mushrooms | 5.5 | 10 [10, 12] | the same (1.0) | 13.5 (14.37) |
| phishing | 12.54 | **9.018** [8, 9.018] | not run | 10 (15.84) |
| codrna | 4.501 | **4.0** [4, 4] | the same (1.0) | 5.002 (7.502) |
| ijcnn1 | 5.502 | **4.0** [4, 5.004] | the same (1.0) | 6 (10) |
| protein | 32.75 | **18.01** [14.01, 22.01] | **16.0** [14.01, 18.01] (0.545) | 21.01 (37) |
| w8a | 20.68 | not reached | **13.004** [13.004, 42.0] (0.136) | 18 (22.07) |
| seismic | 10 | 14 (default track) | 14 [14, 16] (1.0) | 16 (16) |
| connect4 | 7.085 | not reached | 8 [8, 12] (0.115) | 12 (8.915) |
| shuttle, sensorless | 74.61, none | not reached (seeds 0, 1; seed 0) | not reached at 0.5, 0.2, 0.1, 0.05, 0.02 (seed 0, 30 passes) | |

The unit step on sensorless was not run. **Fragility on w8a**: seven seeds at 13.004, three with an excursion (26, 36, 42); the selected 0.136 is the last
stable value of the grid (0.162 already costs 13.25 passes in the mean of the two tuning seeds, 0.229 fails). The target does not depend on it: on
the tuning seeds every `alpha` from 0.020 to 0.136 needs 8 passes or fewer, so 16 or fewer in all.
A fresh permutation per pass is slower than the cycle on all six datasets where the unit step reaches (seeds 0 and 1).

At `lam = 1e-2/n`, seeds 0 and 1, one run each (development): codrna 4, 4; ijcnn1 4, 4; phishing 12, 12; mushrooms 14, 14;
seismic 14, 14; w8a 18, 18 and connect4 8, 8 with `alpha` = 0.1; protein diverges with the unit step; shuttle fails.

### 5.4 Counts with NIM among the targets
Scoreboard of 24 Dec 19:08, figures unchanged, targets replaced (`adam/dev2/auditor/pub/counts.txt`, all methods at 8 or more):

| method | label | today | with NIM, unit step | with NIM, tuned step | lost with the tuned step |
|---|---|---|---|---|---|
| `pol_mf3_fl` | broad | 10 | 10 | 10 | none |
| `acc_ms_gate`, `ms_adam_one_v2`, `ms_adam_one_v3`, `mf_merge3`, `mf_merge4`, `zm_m3_xg`, `zm_mf_xg` | strict | 10 | 10 | 9 | w8a |
| `mf_merge5`, `zm_mf_adan`, `pol_mf3_psig` | broad | 10 | 10 | 9 | w8a |
| `ac_half` | strict | 10 | 9 | 8 | protein, w8a |
| `hyb_switch` | other | 10 | 9 | 8 | phishing, w8a |
| `am_fisher2`, `mf_merge1`, `mf_merge2`, `ms_adam_one` | strict | 9 | 9 | 9 | none |
| `msi_half_v2` | strict | 9 | 6 | 5 | phishing, ijcnn1 (4.057), protein, w8a |
| `msi_half` | strict | 8 | 5 | 4 | phishing, ijcnn1, protein, w8a |

w8a is therefore the dataset to work on: a strict method needs a figure below 13.004 there.

## 6. The two questions of fairness

**A dual or primal-dual method for multinomial regression that would lower a K > 2 target?** None found.
* Yu, Huang, Lin's method is the exact block-coordinate ascent on the multinomial dual. Section 4 gives its cost with the
  best possible inner solver: far above every K > 2 target. Prox-SDCA for multiclass losses (Shalev-Shwartz and Zhang,
  arXiv:1309.2375, text searched, not read in full) uses the same or a more conservative row step (heuristic).
* Exponentiated gradient on the same dual: generally slower than the exact method in Yu, Huang, Lin's Figure 3, p. 24 (time).
* Adaptive sampling of dual blocks (Le Priol, Piche, Lacoste-Julien, arXiv:1712.08577, text searched only): would have to
  gain a factor above 2.5 on mnist and 10 on seismic. Not estimated further. Open.
* Accelerated Prox-SDCA (same source): not run. Open.

**Another published family?** NIM, above. Considered and not implemented:
* SDNA (Qu, Richtarik, Takac, Fercoq, arXiv:1502.02268, extracted text consulted): exact block solves on the dual need the `b x b` Gram matrix of
  each batch, that is `b/d` matrix passes per pass (derived): 1.1 on mushrooms, 1.9 on phishing at b = 128. To beat 5.5 on
  mushrooms it would have to finish in 2.5 passes. Unlikely (heuristic).
* Partial leverage scores of Xu et al. (Section 2): not estimated. Open.
* SFO (Sohl-Dickstein et al., curves in the NIM paper's Figure 1): over 10 epochs on a9a and covtype there. No target.
* SAN (arXiv:2106.10520): downloaded, not read. Open.

## 7. Verdicts

| method | verdict | targets | reason and flags |
|---|---|---|---|
| `bp_dcd_lr` | pass | mushrooms, rcv1 | faithful, reproduced independently; mushrooms: seeds 4.5 to 6.5, three of ten rise above 1e-6 again before converging; at 1e-9 mushrooms costs 22; batch one |
| `bp_mbsdca` | pass | realsim | the target is the tuned, unsafe factor (default 6.501); on mushrooms two seeds of ten diverge (no target there) |
| `bp_dcd_me` | pass | none | faithful; the weakness is the method's |
| `bp_tron` | pass | none | charges exact |
| `bp_dss_ncg` | pass | none | charges read; the function values are not an independent sum |
| `bp_ssn_bns`, `_c20` | pass (kept) | phishing, shuttle, protein, w8a, connect4 | papers now opened: faithful |

R1 (label, plain-Adam switch) does not apply to published methods. R3: no tuned number in `bp_dcd_lr`, `bp_dcd_me`,
`bp_tron`; one in `bp_mbsdca`, `bp_ssn_bns`; two in `bp_dss_ncg`. R4: identical when run twice. R5: the evaluator's
`bp_dcd_lr` cells equal its author's medians on mushrooms, rcv1 (5.5).

## 8. Not checked
`bp_nim` by another reader; evaluator's cells of `bp_nim`; NIM on stage C and with the registered procedure at `lam =
1e-2/n`; `bp_nim_step` on phishing, shuttle, sensorless; the cells of `bp_dcd_me`, `bp_tron`, `bp_dss_ncg` still missing on
shuttle, seismic, connect4, sensorless; `tron.cpp`; seconds.
