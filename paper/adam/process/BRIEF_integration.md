# Brief of the integrators (second round of the Adam study, night of 24 to 25 December 2026)

Written at 22:00 on 24 December. Every figure is a development result. Figures are passes + matrix passes to a relative gap of
1e-6, batch 128, lambda = 1/n, unless said otherwise.

## 1. What is asked

**One method**, frozen on 25 December and then run once on eight datasets that nobody in the study has opened. It must
be an Adam-type method (label `strict`: first moment, second moment, step along their quotient), with **one** tuned
hyperparameter and a default rule good enough to be used without tuning. It must beat the best published method on as many
of the 13 stage A datasets as possible, *tuned and with its default*, and keep doing so on small problems.

A method that wins 13 of 13 with nine special cases is worth less than one that wins 12 with four parts that a reader
can understand. Three qualities, in this order: it never fails; its default is close to its tuned figure; it is fast.

## 2. The targets (best published method)

| | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scoreboard | 5.5 | 12.54 | 4.501 | 74.61 | 5.502 | 32.75 | 20.68 | 10 | 7.085 | none | 5.5 | 5.501 | 14 |
| with NIM (provisional) | 5.5 | **9.018** | **4.0** | 74.61 | **4.0** | **16.0** | **13.004** | 10 | 7.085 | none | 5.5 | 5.501 | 14 |

NIM (Rodomanov, Kropotov, ICML 2016) is a published incremental Newton method that an auditor added tonight. **Work against the
second line.** Small problems (stage P, 2,000 to 3,000 rows; best published, NIM included): px_codrna3k 5.02, px_shuttle2k 28.1,
px_sensorless2k 535, px_connect2k 19.0, px_protein2k 24, px_w8a2k 16.25, px_highd none.

## 3. The fresh datasets: what is known is their size, nothing else

| dataset | rows | features | classes | blocks of 128 per pass | rows per unknown, n/((K-1)d) |
|---|---|---|---|---|---|
| skin_nonskin | 245,057 | 3 | 2 | 1,915 | 81,686 |
| svmguide1 | 3,089 | 4 | 2 | 24 | 772 |
| madelon | 2,000 | 500 | 2 | 16 | 4 |
| poker | 25,010 | 10 | 10 | 195 | 278 |
| dna | 2,000 | 180 | 3 | 16 | 6 |
| segment | 2,310 | 19 | 7 | 18 | 20 |
| webspam (unigram) | 350,000 | 254 | 2 | 2,734 | 1,378 |
| smallnorb | 24,300 | 2,048 | 5 | 190 | 3 |

(Sizes of the collection's index; the loader may use the training part only.) Four of the eight have fewer than 25 updates per
pass; smallnorb is dense with many features. Nobody may open, download or simulate these datasets before the freeze.

## 4. Where we stand: two engines that complete each other

All files are in `adam/dev2/integration/` (copy them into the `adam/bench/methods/` of your private copy).

**(L) Many updates per pass: `sd_lean`** (`sd_lean.py`, `_sd_gate3.py`; note `v3_sparse_dual.md`). Table estimator with visit
weights, curvature second moment sampled at a schedule, exponent 1 - psi/2, gate on the first moment, implicit own-row
residual, step law lr_t = c b / tr(V_t P_t). One hyperparameter c, default 0.06 (matrix shape) or 1.5 (diagonal shape). Its
designer's ten-seed medians, tuned / default:

| mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5.75 / 7.29 | 5.40 / 5.40 | 2.55 / 3.30 | 4.66 / 5.17 | 2.56 / 3.06 | 8.37 / 12.97 | 13.15 / 13.15 | 5.20 / 5.20 | 4.27 / 5.06 | 11.95 / 15.49 | 5.0 / 5.0 | 4.50 / 4.50 | 9 / 9 |

Weak points: mushrooms and w8a are lost against the second line of targets; w8a default reaches on 7 seeds of 10; slow seeds on
shuttle (56) and sensorless (76, 9/10); at 1e-9 w8a and connect4 are lost; dense data with d > 4b fall to the diagonal shape and fail.

**(F) Few updates per pass: the second-order table `_ig4.py`** (orchestrator, 21:55, from `_sn_gate.run_matrix` of the lineage
smalln). Each row stores its residual, its log-probabilities and one curvature weight per pair of classes at its last visit;
the mean prediction of the table, Gbar + theta (H[W] - c), needs no data; V is the running mean of H. Quick runs (two to four
seeds, checkpoints every 1/8 pass; setting `{"fresh": true, "ridge": 1, "imp": 0.25, "tau0": 0.7, "shr": 1}`; lr default 0.25):

| mush | phish | p_connect2k | p_shuttle2k | p_w8a2k | p_codrna3k | p_protein2k | p_sensorless2k |
|---|---|---|---|---|---|---|---|
| 3.7 | 3.6 | 11.1 | 10.1 | 9.9 | 3.4 | 13 | 46 to 61 |

The figure is flat in lr between 0.1 and 0.5 there. On the large datasets (two seeds):

| setting | w8a | connect4 | codrna | ijcnn1 | seismic | protein | shuttle | sensorless |
|---|---|---|---|---|---|---|---|---|
| lr 0.25, beta1 0.5, tau0 0.5 | 8.73 | 7.08 | 2.87 | 3.08 | 8.30 | 11.1 | 18.0 | not within 18 passes |
| lr 0.05 | 7.44 | 6.50 | - | - | - | - | - | not within 18 |
| lr 0.02 | 6.91 | 6.05 | - | - | - | - | - | not within 18 |
| lr 0.25, beta1 0.9 | **6.06** | 7.27 | - | - | - | - | - | not within 18 |

Reading: with **two classes** one weight per row is enough, a pass costs at most 2, and (F) is at least level with (L) at every n, far better on
w8a. With more classes the payments (one pair per row at most, `frac`) cost as much as the gradients and (L) stays better when a pass has many
updates. The step that suits (F) looks like a constant step PER PASS, lr = min(1/2, c b/n) with c about 10 (c = lr n/b: mushrooms 16, w8a 8
to 19, connect4 11, the 2,000-row problems 4 to 8), and beta1 should average over a small part of a pass (0.9 for hundreds of
updates per pass, 0.5 for 16). To be settled by the integrators.

**First guess of the merged method:** (F) when the data are dense, D <= 1024 and (K = 2 or n <= 150 b); otherwise (L). From the figures above it would
win 13 of 13 against the second line of targets.

### The parts of (F) that made the difference, and why (one run per seed; to be confirmed by your ablation)

1. **The first pass uses only what it has seen, and trusts it accordingly.** `fresh`: V is the curvature of the rows already
   visited, scaled to n rows, and not the curvature at W = 0, which is 10 to 100 times too large after half a pass
   (mushrooms: gap after one pass 6e-2 -> 4e-4). `pm`: exponent p_t = 1 - 1/2 / (1 + rows seen / (100 D)); without it p_w8a2k and
   p_connect2k start at 5e-1. `shr`: V is shrunk towards the second moment of the data, scaled to the same trace, with weight D/(D + rows seen).
   `ridge`: max(lam, 1/rows seen). `a0`: steps 5 / (t + 1 + 2D/b), at most 1. Constants are on a plateau.
2. **A stored row is valid only while its logits have moved little** (`tau0`). Diagnosis on px_shuttle2k: one long row, confidently
   classified, flips between two saturated states; its curvature is zero at both visits, so nothing predicts the change, and this
   single row makes almost all the error of the gradient estimate. Rule: a row's radius of validity, in units of travel (sum of
   the root-mean-square logit changes of the steps), is tau0 (1 + log(1/(2 kappa_i))) / ell_i, ell_i its measured sensitivity (at
   least its relative length); rows past their radius are read again at once, and one step may not travel more than
   b / sum(1/radius). Without this rule px_shuttle2k and px_w8a2k fail on some seeds.
3. **The coefficient theta** of the stored curvature (regression of the actual on the predicted change of the residual).

### What did not work (do not redo)

Limiting the step by the smallest radius of all rows (safe, but fatal on sensorless and slow on codrna, w8a); limiting it by a budget of predicted
error (`_hr.py`, not kept: blows up on w8a); steps that vary inside a pass; a rank-one secant correction of V; a trust radius from the unexplained share
of the change; pricing the payments by their lifetime. The older prototype `_hx.py`/`_hq.py` pays only the rows that make the noise
(rule `choose_tau`): codrna 1.83, ijcnn1 1.9, seismic 4.3, shuttle 3.9 to 4.3, connect4 4.2 (one seed fails) and w8a, sensorless
fail: the best figures on easy large problems, not robust.

### Other parts available

- `th_log2.py` (lineage thinned): rows of small curvature are visited every T_i = 1 + log(mean a / a_i)/2 passes; helps codrna, ijcnn1, w8a, rcv1,
  realsim (4.0); neutral elsewhere. Two safeguards (lr <= 1; halving of lr when the table's gradient grows).
- `_ig3.py`: `sd_lean`'s engine with the first pass of (F) (`pm`, `a0`, `trav0`, `ridge0`, `forget`): mushrooms 6.7-8.1 -> 5.3-6.6 at c = 0.06, codrna
  2.95 -> 2.1-2.3, phishing about -0.5; two seeds each, w8a, sensorless and the others not run.
- Heavy rows (theory note T8): only 0 to 1.6 % of the rows limit the step.

### Facts from the theory

- Note T7: with a fresh permutation per pass and the visit weight u/n, a direction of curvature h (in the metric of the step) is
  multiplied per pass by q(ch) = 1 - 2xF(x), x = sqrt(ch/2), F Dawson's integral, c = lr n/b; |q| < 1 for every c, at most 0.285 as soon as ch >= 0.98.
- Rate law (`v3_rate_sketch.md`, simulated, not proved): with noise r = (1/n^2) sum M_i^2 = D/n_eff the gap is divided by about
  5 sqrt(1/r) per pass at the best step; the factor is flat in c between 1.7 and about 0.2/r: a step too short is expensive, a step too long costs
  little. Hence lr = kappa b / D_eff, D_eff = n r = tr(V P), kappa about 0.2.
- Note T8: with squared gradients Adam cannot converge at a constant step; with the curvature second moment it converges linearly.
- An exponent below 1 only pays for errors of V. Paid (exact) curvature allows exponent 1.

## 5. How to measure

- `many.py` (put it in `work/` of your copy): `ENGINE=_ig4 python3 work/many.py ARMS.json BUDGET SEEDS dataset...`, all arms on all
  datasets, one line each; `tab.py LOG...` condenses the logs. Checkpoints every 1/8 pass: a registered figure is up to half a pass higher.
- Quick loop: seeds 0 to 7. **Never decide on two seeds** when the difference is below 10 %; count failing seeds first.
- Registered procedure (tuning seeds 0, 1; reporting seeds 10 to 19) through `drive.py submit --stage A|P --methods m --cores 8`, then
  `dev_score.py` (stage A) or `count.py --stage P`.
- **Always look at the default next to the tuned value**, and at the worst seed.
- One submission to the evaluator (`adam/tools/eval_queue.py submit`) when a version is better than the last one; at most four per integrator.
- An ablation is part of the deliverable: remove each part of the final method, one at a time, on stages A and P (four seeds). **A
  part whose removal costs less than 3 % in geometric mean and no failure is removed.**

## 6. Rules (protocol, A4.4, A6.1, A7, A8)

One method file and its engine under a new name; at most two tuned hyperparameters (one is wanted), in a box of the registered shape
around a centre computed from the data; one default rule; no branch on a dataset's name; every data access through the counted
primitives of `core.py`; deterministic given the seed; b = 128 for the count. No dataset of stage C, no fresh dataset. Submissions close on
25 December at 14:00. Numerical work goes through `adam/tools/cluster.py` or, for tests of about a minute with at most two processes,
`adam/tools/calc.sh`. The pool holds few machines and is shared by everybody: jobs of 8 cores and at most 20 minutes, at most four at a time per agent.

## 7. What to return

The method (files, hash), the text of the algorithm in at most twenty lines that a reader can implement, the table of its
figures on stages A and P (tuned and default, worst seed), the ablation table, what was tried and rejected, and what you are not sure of.
