# Check of the published baselines, part A (reader base_a, night of 24 to 25 December 2026)

Development results. A figure is passes + matrix passes to a relative gap of 1e-6, lam = 1/n, batch 128, registered checkpoints, median over seeds 10 to 19, unless said
otherwise. "Stored" = the evaluator's cells; "probe" = my own runs, not to be used for a count. Pages were read rendered.

## 0. Overview

| file | verdict | what moves |
|---|---|---|
| `bp_nim` | faithful with a disclosed adaptation (batch 128, softmax form); the exact inner solve is a departure that is **not** always in its favour | with the authors' inexact solver: connect4 fails 0/10 -> 8.0; w8a 1/10 -> 12.0 (8/10). No target moves |
| `bp_nim_b1` | faithful: Algorithm 1 as printed, exact solve | sets phishing (7.0) |
| `bp_nim_sgd` | faithful to the second start of Section 4.1; SGD step rule and batch are this study's, disclosed | sets w8a (12.0) and protein (16.0) |
| `bp_nim_step` | faithful (step length alpha is an input of Algorithm 1) | - |
| `bp_ssn_uniform` | faithful to its own source, line search included | without the search (the other source it cites): exactly one pass less where it converges; no target set at lam = 1/n |
| `bp_ssn_bns`, `bp_ssn_bns_c20` (outside my list, same engine) | faithful with an adaptation that costs one full pass: Algorithm 1 of Xu et al. has **no line search** | **connect4 target 7.085 -> 6.08 (-14 %)**, probe |
| `fc_slbfgs` | faithful with disclosed adaptations | reference residuals recomputed; keeping them saves 20 to 27 %; no target moves |
| `lkatyusha_sr1` | faithful with disclosed adaptations (batch, stored residuals) | sets no target |
| `bp_dcd_lr`, `bp_mbsdca` (cost only) | charged as the protocol says | - |

New files submitted to the evaluator: `bp_ssn_unit` (c tuned), `bp_ssn_unit_c20` (default, own file by A7.3), `bp_nim_pub`. **Only the evaluator's figures count.**

## 1. NIM
Source: Rodomanov and Kropotov, ICML 2016, PMLR 48, pages 3 to 7; and the authors' public code (`arodomanov/nim_icml16_code`: `optim.cc`, `main.cc`, `run_experiments.py`), read as
text and not run. The earlier readers of this study do not mention that code.

**Line by line.** (6), (7) p. 3 and Algorithm 1 p. 4: H, u, g and their differences, solve, step alpha, cyclic index: as in the engines. Empty start without subtraction (Section 4.1, third strategy):
yes. The engines update the model and then solve, the paper solves and then updates: the same sequence of iterates, and the order of the authors' code. Ridge kept outside the table, as h: yes. The
authors' cycle follows the stored order of the file; ours is one fixed permutation (disclosed). Paper's batch for this problem: 100 (p. 7); ours 128.
One wording to correct in `_bp_nim.py`: problem (12) has (lam/2)|x|^2 for two classes, our two-row form is (lam/4)|x|^2 in the same variable. The ridge is half of the paper's, for every method alike.

**The inner solver.** The paper stops conjugate gradients by criterion (9). The code starts them at the previous model minimizer, makes at least one iteration, and uses tolerance 1 during the
whole first pass ("don't care too much about accuracy during first pass"), then min(1, sqrt(s)) s with s the sup norm of g + lam x. The rule of the first pass is not in the paper. The exact solve of our files is
described in `v3_audit_integration.md` as in the baseline's favour. That is refuted on two datasets (probes, unit step, nothing tuned):

| | phishing | mushrooms | codrna | ijcnn1 | seismic | connect4 | w8a | protein |
|---|---|---|---|---|---|---|---|---|
| `bp_nim`, exact (stored) | 9.02 | 10.0 | 4.0 | 4.0 | 14.0 | 0/10 | 1/10 | 18.0 |
| authors' solver, b = 128 | 9.51 | 10.0 | 6.5 | 5.0 | 16.0 | **8.0** | **12.0** (8/10) | 18.0 |
| authors' solver, b = 16 | 8.0 | 10.0 | 4.5 | 4.0 | 14.0 | 9.0 (9/10) | 3/10 | 16.0 |
| rule (9) from the first pass, b = 128 | 9.02 | 10.0 | 4.0 | 5.0 | 14.0 | 4/10 | 0/10 | 19.0 |
| authors' solver, b = 1 (last four: 8 seeds, runs cut at 4.5, 4.5, 9 and 6 passes) | 7.0 | 9.0 | 4.0 | 4.0 | 14.0 | 1/8 | 0/8 | 20.0 (7/8) |
| lowest published figure stored | 7.0 | 5.5 | 4.0 | 4.0 | 10.0 | 7.085 | 12.0 | 16.0 |

The loose first pass is what helps on connect4 and w8a (rows 2 and 4 differ by it alone).
**Against the paper's own figure** (a9a, features as distributed, seeds 10 to 14; a baseline replication, nothing designed on it): 1e-6 at 2.5 passes and 1e-9 at 3 passes in the paper's unit (which does not count the Hessian
work) with `bp_nim`, 3 and 3.5 with the authors' solver. Figure 1, p. 6 shows the curve reach the bottom of its axis after about 3 epochs. Consistent; read by eye.

**Tuning.** No selected value at an edge. `bp_nim_sgd` selects gam = 49 on phishing. Beyond the box (probes, gam 100 and 200): phishing 10.5 (6/10) and 9.5 (8/10), mushrooms 1/10 and 0/10: a wider box does not
help. SGD start with b = 16: phishing 7.0 (gam 4), mushrooms 9.5 (gam 1): no target moves.
**Cost.** One gradient and K(K-1)/2 Gram items per row and visit, first pass included: what our methods pay. The empty start is already the cheapest of the three. Nothing to deduct.

## 2. Sub-sampled Newton
Sources: Roosta-Khorasani and Mahoney, arXiv:1601.04737v3, (8) p. 8, (11a) to (11c) and Algorithm 1 p. 10, Theorem 2 p. 11; Xu et al., arXiv:1607.00559v2, Algorithm 1 p. 7, (9) p. 8, p. 16, Figure 3 p. 18.
`bp_ssn_uniform`: sampling without replacement (allowed, p. 8), exact update, Armijo with beta = 1e-4, unit first trial: as printed. Ridge exact in the Hessian. The search is part of this algorithm, so its price is due.
Xu et al. print a unit step and no search (start 0, footnote 10 p. 16), and only suggest a globally convergent method as an initial phase (footnote 3, p. 8). Our engine adds the search to both laws. The accepted trial
costs a pass whose residuals serve the next gradient, so the search is free at every iterate **but the last**: the figure is one pass too high when all unit steps are accepted. This corrects the sentence "an accepted unit
trial costs nothing more" of `v3_audit_published.md`.

| probe | connect4 | seismic | phishing | mushrooms | codrna | ijcnn1 | shuttle |
|---|---|---|---|---|---|---|---|
| block norms, c = 20, with search | 7.08 | 12.83 | 12.54 | 13.18 | 7.52 | 8.06 | 78.3 (7/10) |
| block norms, c = 20, unit step | **6.08** | 11.83 | 11.78 | 12.18 | 6.52 | 7.06 | diverges 0/10 |
| c = 10 / 40 / 80, unit step | 5.55 / 5.70 / 7.26 | 45.7 (7/10) / 10.37 / 10.44 | 18.6 / 11.1 / 11.1 | 11.2 / 13.8 / 16.3 | 8.0 / 6.0 / 6.1 | 8.0 (9/10) / 7.1 / 6.2 | 0/10 each |
| uniform, c = 200, with search | 13.95 | 15.09 | 19.0 | 21.0 | 7.16 | 7.53 | 0/10 |
| uniform, c = 200, unit step | 12.95 | 14.09 | 18.0 | 20.0 | 6.16 | 6.53 | 0/10 |

w8a, unit step: uniform c = 200 24.0 (10/10; stored with search 25.0), block norms c = 40 diverges, c = 200 0/10. protein, unit step: block norms c = 200 27.8, uniform 32.0. The connect4 figures at c = 10 and 40 were seen
on the reporting seeds: only c = 20, fixed beforehand from Figure 3 of the paper, is a fair default. The search must stay for shuttle, so the two forms are both needed.
**Tuning.** The selection by passes alone drifts to large c (codrna 6640, ijcnn1 5120), where the default is cheaper (12.35 against 7.16; 13.0 against 7.53). `bp_ssn_uniform` has no file for its default, as A7.3 asks; it would
set no target at lam = 1/n.

## 3. Stochastic L-BFGS (`fc_slbfgs`)
Source: Moritz, Nishihara, Jordan, arXiv:1508.02087v2, Algorithm 1 and (4) p. 3, Section 6 p. 6. Estimator, order of lines 10 to 17 (the step uses the metric of before the correction), averages, pairs, two-loop start: as printed.
Disclosed adaptations: last inner iterate in place of a random one (line 18), a counter that runs across epochs, b = 128 (paper: 20 or 100). Constants L = M = 10, b_H = 10 b, m = n/b: the paper's.
**Cost**: 4 passes per epoch, as the paper counts. The study keeps the reference residuals for Katyusha (`lkatyusha_sr1`) and loopless SVRG but not here; doing so gives 3 per epoch: ijcnn1 11.0 -> 8.0, phishing 31.0 -> 24.7 (seeds 10 to 12).
An inequality of treatment, but no target moves: the nearest stored figures, connect4 18.0 (6/10) and rcv1 19.0, stay far above 7.1 and 5.5 after a cut of a quarter.
**Tuning**: box 1.6e-4 to 2.6, no selected value at an edge. On codrna the default is better than the tuned value (11.0 against 13.5): noise of a selection on two seeds.

## 4. Loopless Katyusha (`lkatyusha_sr1`)
Source: Kovalev, Horvath, Richtarik, arXiv:1901.08689v2, Algorithm 2 p. 5, Theorem 4.6 p. 6. x, g, z, y, w (w takes y of before the step), eta, sigma, theta_1, theta_2: as printed; the ridge enters g as lam x, which is
right because the terms at the reference point cancel. Batch form p = b/n, theta_1 with n replaced by 1/p: natural and disclosed. Stored residuals: b per update plus n per refresh, about 2 passes per n rows in place of 3. mu = lam.
**Tuning**: L alone, no selected value at an edge; the box was extended once on mnist, w8a, rcv1, realsim, covtype and usps. It sets no target. The docstring says that the experiments use the values of the theorem; page 7 does not say so.

## 5. Cost of the dual methods
`bp_dcd_lr`: one component gradient per row visited, 1/(2K) more when the margin is read again; LIBLINEAR's initial pass is avoided, in its favour. `bp_mbsdca`: the same; the estimate of its safe factor is charged on the default track
(0.63 pass on mushrooms, 0.46 on phishing, 0.25 on rcv1, 0.07 on realsim) and free on the tuned one, where it only centres the box, again in its favour.

## 6. Failed, or not checked
- **Open, could move the w8a target (12.0)**: SGD start with b = 16, gam = 1 gives 11.0, 10.0 and a failure on seeds 10, 11, 12 (runs cut at 8, 6.1 and 6.1 passes). Three seeds decide nothing; ten are needed.
  The same on protein was stopped by the two-minute limit, no figure.
- The authors' NIM code was read, not run. The partial leverage scores of Xu et al. are still not implemented.
- lam = 1e-2/n: one probe only (connect4: 7.08 with search, 6.08 without). The evaluator's cells there are incomplete.
- `hostlabel.py check` exits 1 on the submitted `_bp_nim_pub.py`: numpy's keyword for the summation direction is also a machine name. `core.py` and `_bp_nim.py` give the same warning. No leak.

## 7. Files
`adam/dev2/auditor/baselines_a/`: `stored.py` (stored cells), `many.py` (probes), `nim_code.py`, `nim2_any.py`, `ssn_unit.py`, `slbfgs_sr.py`, and `methods/` (the submitted sub-sampled Newton files and the front files of
`bp_nim_pub`; its engine is in the submission).
