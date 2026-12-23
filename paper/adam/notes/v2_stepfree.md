# Second round, lineage stepfree: the step law without tuning (round 1 of the lineage)

Written on 23 Dec 2026 from 22:40, as the work went. Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic, open, refuted. Kinds
of figures: "one run", "tuning seeds" (seeds 0 and 1, or 0 to 5 where said: design runs, never a reporting seed;
the cell is the mean of the per-seed passes when every seed reaches 1e-6 within the budget of the grid, `(k/2)`
otherwise), "ten-seed median of the registered procedure" (mine or the evaluator's: said each time). Files:
`adam/dev2/stepfree/` (engines, method files, scripts; printed outputs under `outputs/`). All runs were made in the
private copy of the lineage, on the cluster. Commands are given from the root of that copy, with the method and
engine files in `adam/bench/methods/` and the scripts in `work/`.

## 0. Overview

**Task.** The step of the round's designs is a tuned learning rate; their default tracks are weak (evaluator,
22:45: `adam_visit` is better than the target on 7 of 12 datasets run with its tuned step and on 3 with its
default rule). Find a step law with zero or one tuned hyperparameter; add the published step laws without a tuned
step to the methods to beat.

**What the lineage found (all numerical; tuning seeds unless said).**

1. **The curvature alone does not set the step of a table-fed Adam (refuted as a universal law).** With
   `eta_t = c / lam_t`, `lam_t` the largest eigenvalue of the preconditioned batch Hessian tracked by a charged
   power iteration, the best `c` on `adam_visit` goes from 0.1 or less (rcv1, realsim) and 0.2 (mushrooms; 0.4
   diverges) to 3.2 (MNIST) and 6.4 or more (codrna): a factor above 60 (Section 3.1). The result does not depend
   on the second moment: the Fisher diagonal, the Hessian diagonal, the exponents 1/2 and 1 and `eps_rel` from
   0.25 to 64 give the same best `c` per dataset within one grid step (Section 3.2): on the scaled dense datasets
   a normalized diagonal step is a scalar step, and what limits it is the estimator.
2. **What limits it is the weight of one row in its own batch.** The second term that makes the law work is
   `Lrow / b`, with `Lrow = max_i h(p_i) |x_i|^2` the largest per-sample smoothness, **read off the table and the
   row norms at no charge** (`_sf_law.RowLaw`). The law
   `eta_t = boost_t / (lam_t / 8 + Lrow_t / (0.8 b))` is the stochastic analogue of `1 / (L + Lmax / b)`.
3. **The table gives the variance of the estimator at no charge** (`_sf_law.batch_variance`: one squared
   back-projection of the batch), hence the signal-to-noise ratio of the momentum,
   `snr = 19 |mhat|^2_P / sigma2 - 1` (19 = (1 + beta1)/(1 - beta1): the ratio for a momentum made of noise). At
   the tuned steps of `adam_visit` the momentum is mostly noise (snr between 0.2 and 1.1 on five of nine datasets,
   Section 3.3). Used alone as a controller of the step it is erratic and fails on the sparse datasets (Section
   3.4, failed); used as a bounded multiplier `boost_t in [1, 4]` of the law of item 2 it recovers the late
   acceleration that a constant learning rate gets for free when the second moment shrinks (phishing, mushrooms).
4. **The method `sf_visit_auto`** = `adam_visit` + the law of items 2 and 3, eps_rel fixed at 1: one tuned
   hyperparameter (a multiplier `c`, default 1). **With `c = 1`, no tuning**, on the tuning seeds 0 and 1 it needs
   17.5 passes on mushrooms (target 18.5), 16.0 on phishing (17.0), 5.2 on codrna (4.5: lost), 4.5 on ijcnn1
   (5.5), 9.0 on seismic (10), 6.0 on connect4 (10), 6.8 on rcv1 (9.0), 5.5 on realsim (8.0) (Section 3.6; these
   figures include the 1/16 of passes charged for the Hessian-vector products). The default rule of `adam_visit`
   (evaluator's ten-seed medians) fails on mushrooms and connect4 and needs 23 on phishing, 26 on codrna, 23 on
   seismic. MNIST is the weak point of the law (Section 3.7). It fails on shuttle, protein, w8a and sensorless
   like every diagonal method of the round (0/2 within 60 passes). **These are two-seed design figures, not
   counts: the evaluator's cells decide** (submission ids in Section 5).

**What others can take, most useful first:** (i) `RowLaw` + `CurvatureLaw` as the default rule of any table-fed
design (Section 4 gives the calls); (ii) `batch_variance` and the momentum snr as a free monitor of the
variance-reduced regime; (iii) the bound `h(p) = min(max_k p_k, 1 - sum_k p_k^2)` for the per-sample curvature of
softmax (the trace alone is K - 1 times too large at the uniform p: it cost a factor 2 on seismic and connect4).

**What failed, with figures:** the pure curvature law (item 1); the pure snr controller (Section 3.4: fails on
mushrooms, phishing, rcv1, realsim; 12 to 20 passes on seismic against 5 tuned); a quantile 0.999 instead of the
maximum in `Lrow` (connect4 and mushrooms diverge at the constants that suit the others); the plain mean of the
preconditioner in `Lrow` on unscaled data (MNIST: 18 to 20 passes or no convergence in 30).

**Published baselines (label published, submitted at 22:53):** `sf_prodigy`, `sf_dog`, `sf_sfadam` (Section 1).

## 1. Published step laws without a tuned step (methods to beat)

One engine, `_sf_pub.py`; three method files of role `published`. Each formula was read on the rendered page of the
PDF (pages rendered with `pdftoppm` from the arXiv PDFs and read as images); where a value was read in the
extracted text only, it is said.

| method | source, page read | what is run | tuned (box centre) | default rule |
|---|---|---|---|---|
| `sf_prodigy` | Mishchenko and Defazio, arXiv:2306.06101, Algorithm 3 "Prodigy (Adam version)", page 6 | the algorithm as printed (no bias correction; `d_0 = 1e-6`, `beta1 = 0.9`, `beta2 = 0.999`, `eps = 1e-8`), `gamma_k = gamma (1 + cos(pi k/T))/2` | `gamma` (1), horizon `T` of the cosine in passes (25) | the paper's: `gamma = 1`, cosine over the budget (100 passes) |
| `sf_dog` | Ivgi, Hinder and Carmon, arXiv:2302.12022, Section 3.1, page 5 (step size, equation (2)); `r_eps`, page 10 | `eta_t = rbar_t / sqrt(G_t)`, reported iterate: the weighted average of equation (2) | `alpha` of `r_eps = alpha (1 + |x_0|)` (1e-4) | the paper's `alpha = 1e-4` |
| `sf_sfadam` | Defazio, Yang, Mehta, Mishchenko, Khaled and Cutkosky, arXiv:2405.15682, Algorithm 1 "Schedule-Free AdamW", page 13 | the algorithm as printed, decay 0 (the regularizer is in the loss), `beta1 = 0.9`, `beta2 = 0.95` (Appendix G.1, page 30: extracted text only), `eps = 1e-8` (Adam's; not given by the paper) | `gamma` (0.01), warmup in passes (0.5) | (1e-3, 0.5): **not values of the paper** (it sweeps the learning rate on its convex problems and gives no warmup for them) |

What is not from the papers, said plainly: the cosine formula of Prodigy (the paper says "cosine annealing" and
does not print it; the usual formula is used) and its horizon as a tuned hyperparameter (the benchmark counts
passes to a target, so the length of the run cannot be the budget for a method that anneals to zero); the choice
of the averaged iterate for DoG (the paper's experiments use a polynomial-decay average and pick the better of
the averaged and the last iterate; I report the weighted average that its theorem bounds); the warmup box and the
default of Schedule-Free AdamW. All three run on the minibatch gradient of the regularized objective, batches of
the common stream of the harness; none uses a table. D-Adaptation, DoWG and a Polyak step were not implemented
(time): open.

Smoke test (one run, seed 0, budget 6 passes; `python3 adam/tools/cluster.py run -c 10 -t 9 -n stepfree-q --
python3 work/diag2.py`, output `outputs/diag2.txt`): final gaps on mushrooms 6.7e-3 (Prodigy, gamma 1, horizon 6),
1.7e-2 (DoG), 4.1e-4 (Schedule-Free, lr 0.01); on rcv1 9.2e-3, 1.0e-2, 2.1e-2. The evaluator's cells will say
whether any reaches 1e-6; I expect none to (no variance reduction), which is what `adam` and the minibatch
variants of the other lineages show. Not checked: the three files against a reference implementation.

## 2. The engine and the check against plain Adam (rule 1a) — numerical

`_sf_eng.py` is the loop of `_tas.py` (engine of `adam_visit`, agent design_adam_sparse), same switches and same
arithmetic, plus the switch `law` ("const": Adam's and `adam_visit`'s step; "curv", "snr", "row": Section 3) and
the diagnostics `probe`, `vstat`. Command: `python3 adam/tools/cluster.py run -c 2 -t 9 -n stepfree-q -- python3
work/check_sf.py mushrooms,rcv1 <the queue copy of _tas.py>` (seed 3, 600 updates), output `outputs/check_sf.txt`:

| dataset | setting | reference | largest difference of the iterates | of the recorded gaps | gradients charged |
|---|---|---|---|---|---|
| mushrooms | `_sf_eng.PLAIN` | `adam.py`, lr 0.02 | 0 (largest entry 0.652) | 0 (17 checkpoints) | 76800 both |
| mushrooms | `_sf_eng.VISIT`, law const | `_tas.py` as `adam_visit`, (0.4, 1) | 0 (largest entry 1.095) | 0 (17 checkpoints) | 76700 both |
| rcv1 | `_sf_eng.PLAIN` | `adam.py`, lr 0.02 | 0 (largest entry 2.863) | 0 (7 checkpoints) | 76800 both |
| rcv1 | `_sf_eng.VISIT`, law const | `_tas.py` as `adam_visit`, (0.4, 1) | 0 (largest entry 4.934) | 0 (7 checkpoints) | 76726 both |

The check was run before the switches `row_trace` and `row_energy` were added; these touch the law "row" only.
Not re-run after them: to do before a claim.

## 3. The step law: what was tried, in order

All grids: `python3 adam/tools/cluster.py submit -c 12 -t 30 -n stepfree-gN -- python3 work/grid.py <datasets>
work/gridN.txt '<variants>'` (seeds 0 and 1, budget 30 passes, stop at 1e-6 or by the stall rule; the variant
lists are in the first column of the output files); tables printed by `work/pivot.py` and `work/pivot2.py`. Base
of every variant: the fixed switches of `adam_visit` (`beta1 = 0.9`, `beta2 = 0.99`, exponent 1/2, table from
zero, visit weights, Fisher diagonal read off the table, relative epsilon, gauge).

### 3.0 Two diagnostics at the tuned steps of `adam_visit` (one run per cell, seed 0)

`work/diag1.py`: the tracker of Section 3.1 run next to the tuned constant step (selected configurations of
design_adam_sparse). The product `lr * lam_t` in the second half of the runs: 0.014 (realsim), 0.14 (rcv1), 0.25
(ijcnn1), 0.3 (shuttle, fails), 0.4 (sensorless, fails), 0.55 (connect4), 3.4 (seismic), 4.5 (MNIST), 8 (protein,
fails). The tuned step is not a fixed multiple of the inverse curvature. (The output of this run was read on the
terminal and not kept: mushrooms, phishing and codrna were cut by the display; the figures above are those I read.)

`work/stats.py` (output `outputs/stats.txt`): squared row norms (free statistic). max/mean: codrna 2.6, protein
2.8, phishing 3.1, MNIST 3.4, ijcnn1 5.5, seismic 13.6, connect4 32.6, mushrooms 44, w8a 200, shuttle 367,
sensorless 1706; rcv1 and realsim 1 (unit rows).

### 3.1 Law "curv": `eta_t = c / lam_t` — refuted as a universal constant

`_sf_law.CurvatureLaw`: a power iteration on `P_t H_B(W_t)` (`P_t = 1/(sqrt(V_t) + eps_t)`, `H_B` the Hessian of
the batch of the step): one Hessian-vector product on the batch every 8 updates, charged `|B|` gradients (6
products at the first update); `lam_t` = geometric running mean (0.8) of the Rayleigh quotients
`<z, H z>/<z, P^-1 z>` ("rq") or of the norm growths `|P H z|/|z|` ("nr"). Passes to 1e-6, mean of seeds 0 and 1
(files `outputs/grid1a.txt`, `grid1b.txt`), `eps_rel = 1`, "rq":

| dataset | c=0.1 | 0.2 | 0.4 | 0.8 | 1.6 | 3.2 | 6.4 | tuned `adam_visit` (evaluator) | target |
|---|---|---|---|---|---|---|---|---|---|
| mushrooms | (0/2) | 17.5 | (0/2) div. | (0/2) | (0/2) | (0/2) | (0/2) | 17.5 (8/10) | 18.5 |
| phishing | (0/2) | (0/2) | (0/2) | (0/2) | (0/2), gap 1e-6 at 30 | (0/2) | (0/2) | 12 | 17.0 |
| codrna | (0/2) | (0/2) | (0/2) | (0/2) | 15.0 | 6.0 | 5.0 | 4.5 | 4.5 |
| ijcnn1 | 6.0 | 5.0 | 5.0 | 5.5 | 9.0 | (0/2) | (0/2) | 4.0 | 5.5 |
| seismic | (0/2) | (0/2) | (0/2) | (0/2) | 20.0 | 6.8 | 7.2 | 5.0 | 10 |
| connect4 | 29.0 | 14.0 | 6.5 | 7.5 | (0/2) | (0/2) | (0/2) | 5.5 | 10 |
| rcv1 | 7.8 | 9.5 | 13.0 | (0/2) | (0/2) | (0/2) | (0/2) | 6.5 | 9.0 |
| realsim | (0/2); "nr": 7.5 | "nr": 9.0 | (0/2) | (0/2) | (0/2) | (0/2) | (0/2) | 5.5 | 8.0 |
| MNIST | (0/2) | (0/2) | (0/2) | (0/2) | 28.0 | 14.0 | (0/2) | not run yet (author: 12.5) | 14 |

No value of `c` reaches on more than five of the nine datasets. The figures include the charge of the products
(one eighth more passes).

### 3.2 The second moment does not matter once the step is normalized (dense scaled data)

`outputs/grid2a.txt`: the same law with the Hessian diagonal read off the table as second moment and the exponent
1/2 or 1, and with the Fisher diagonal at `eps_rel` 16 and 64. Best `c` and passes there, per dataset, for the six
variants: mushrooms 0.2 (15.5 to 19.0); codrna 6.4 (5.0 in all six); ijcnn1 0.2 (5.0 in all six); seismic 3.2 or
6.4 (5.8 to 11.0); connect4 0.4 (5.0 to 8.0); phishing: one variant reaches (Hessian diagonal, exponent 1,
eps_rel 4, c = 1.6: 15.0). Reading (heuristic): on the scaled track every column has unit mean square, the
table diagonals are close to a multiple of the identity, and the normalized step is a scalar step. The variation
of the best `c` between datasets is therefore a property of the estimator and of the data, not of the metric.

### 3.3 The variance of the estimator, free (`_sf_law.batch_variance`)

For the batch `B` of an update, `sigma2 = [ (1/|B|) sum_i |c_i|^2_P - |cbar|^2_P ] / (|B| - 1)` with
`c_i = (r_i(W) - T_i) x_i^T` the per-sample corrections: the first term is `<backproject((r - T)^2, squared), P> /
|B|` (one squared back-projection: no charge in the harness, its time is counted), the second is the correction the
estimator already computes. `work/diag2.py`, tuned steps of `adam_visit` and half and twice these steps (one run,
seed 0, output `outputs/diag2.txt`); `rho_m = sigma2 / |mhat|^2_P`, median per pass:

| dataset | at the tuned step (passes 2 and later) | at half the tuned step | at twice |
|---|---|---|---|
| mushrooms | 0.05 to 0.4 | 0.06 to 0.2 (does not reach in 20) | 0.01 to 1.7 (gap 2.5e-3 at 20) |
| phishing | 3.4 to 8 | 3 falling to 0.006 (does not reach) | 11 falling to 0.002 (does not reach) |
| codrna | 17 to 37 | 13 to 20 | 17 to 21 |
| ijcnn1 | 10 to 11 | 5 to 6 | 12 to 13 |
| seismic | 11 to 14 | 10 falling to 0.9 (14 passes) | 12 to 14 (6.5 passes) |
| connect4 | 8 falling to 1.7 | 10 falling to 0.3 (9 passes) | 7 falling to 0.09 (12 passes) |
| rcv1 | 9 to 11 | 10 falling to 0.6 (10 passes) | 12 (7 passes) |
| realsim | 14 to 16 | 15 falling to 2.9 (9 passes) | 14 to 16 (6.5 passes) |
| MNIST | 13 to 15 | 14 falling to 2 (does not reach in 20) | 14 to 17 (gap 3.8e-3 at 20) |

A momentum made of noise alone has `rho_m = (1 + beta1)/(1 - beta1) = 19` (derived: variance of an exponential
average of independent terms). At the tuned steps the ratio is 9 to 16 on five datasets (ijcnn1, seismic, rcv1,
realsim, MNIST) and above on codrna: the momentum is between one half and four fifths noise. Too small a step lets the ratio fall over the passes (the run turns deterministic
and slow); too large a step pins it at the noise value. The statistic separates the two regimes at no cost;
mushrooms is outside the picture (its instability is not a noise effect).

### 3.4 Law "snr": the ratio as the only controller — failed

`_sf_law.SnrLaw`: `log eta += gain (b/n) clip(log(snr_t / target), -1, 1)`, `snr_t = 19 M_t / S_t - 1` (running
means 0.95), start `eta_0 = c0 / lam_0` from six products on the first batch. Grids `outputs/grid3a.txt`,
`grid3b.txt` (36 settings: start at update 20 or after the first pass, with or without the cap `6 / lam_t`,
`c0` 0.2 or 0.8, gain 1 or 3, target 0.5, 1, 2). Best settings: ijcnn1 3.5 (better than the tuned `adam_visit`,
4.0), connect4 4.8 to 5.0, codrna 6.0 to 7.5, seismic 7.0 in one setting and 12 to 22 in the others that reach; mushrooms and phishing: no
setting reaches on both seeds; rcv1: two settings reach (9.0, 9.2); realsim: 11 to 13.5 in five settings; MNIST 15
to 27. Many cells reach on one seed
of two. A controller with a delay of one pass (the staleness of the table answers a change of step over the next
pass) cannot settle on runs of five passes.

### 3.5 Law "row": `eta_t = boost_t / (lam_t / c1 + Lrow_t / (c2 b))`

`_sf_law.RowLaw`: `Lrow_t = pbar_t * max_i h(p_i) |x_i|^2` over all rows, from the table (probabilities at the last
visit; uniform for a row not yet visited) and the row norms of `prob.feature_stats()`; recomputed every eighth of a
pass (`O(nK)` flops, no charge: it reads the table, not the data). Derived motivation: when row `i` is in the
batch, the step changes its own logits by about `eta (rho_t/b) h(p_i) x_i^T P x_i` times its correction; above a
constant of order one the correction of the row overshoots, whatever the curvature of the mean objective. This is
the role of `Lmax/b` in the expected smoothness of minibatch SGD/SAGA (the formula
`L(b) = n(b-1)/(b(n-1)) L + (n-b)/(b(n-1)) Lmax` is quoted from memory of Gower et al. 2019; **not opened
tonight**: citation to check).

First version (`h` = the trace `1 - sum p^2`, `pbar` = the plain mean of `P`; files `outputs/grid4a.txt`,
`grid4b.txt`), without boost, `c1 = 8`:

| c2 | mushrooms | phishing | codrna | ijcnn1 | seismic | connect4 | rcv1 | realsim | MNIST |
|---|---|---|---|---|---|---|---|---|---|
| 0.4 | (0/2) | (0/2) | 5.0 | 4.0 | (0/2) | 16.0 | 19.5 | 9.0 | (0/2) |
| 0.8 | (0/2) | (1/2) | 4.8 | 4.5 | 21.0 | 7.8 | 10.0 | 5.8 | (0/2) |
| 1.6 | 23.0 | 23.0 | 4.0 | 5.2 | 13.0 | 5.2 | 6.5 | 6.5 | (0/2) |
| 3.2 | 21.5 | 24.5 | 5.0 | 7.2 | 9.0 | 14.5 | 7.5 | 9.0 | (0/2) |

With `c2 = 1.6` every dataset but MNIST reaches on both seeds, where no constant of the pure curvature law did.
The quantile 0.999 in place of the maximum: connect4 and mushrooms diverge from `c2 = 1.6` (the rows above the
quantile are the ones that matter). `c1 = 4` instead of 8: same figures except codrna (5.2 against 4.0 at
`c2 = 1.6`) and seismic (17 against 13).

Boost (`outputs/grid5a.txt`, `grid5b.txt`): `boost_t in [1, bmax]` driven by the snr of Section 3.4 (gain 1 per
pass, target 1), on top of the law. It takes phishing from (0/2) or 23 to 13.5 to 16, mushrooms to 17.5, seismic
to 9.5 to 11, and leaves ijcnn1, codrna, rcv1 and realsim where they were. `bmax = 16` loses mushrooms (one or no seed
of two reaches); gain 2 is slower on phishing (22 against 14 to 16); target 3 is slower on seismic (13 against 10 to
11). Kept: `bmax = 4`, gain 1, target 1.

### 3.6 Second version: the bound `h(p) = min(max_k p_k, trace)` (`outputs/grid6a.txt`, `grid6b.txt`, `grid6c.txt`)

For `K > 2` the trace of `diag(p) - p p^T` overestimates its largest eigenvalue (at the uniform `p`: `1 - 1/K`
against `1/K`). Both `max_k p_k` and the trace are upper bounds (proved: `diag(p) - p p^T <= diag(p)`, and a
positive semi-definite matrix is below its trace), so the minimum is one too; it is exact for two classes and at
the uniform `p`. With it, `c1 = 8`, `c2 = 0.8`, `bmax = 4`, gain 1, target 1, `eps_rel = 1` (the constants of
`sf_visit_auto`), plain mean of `P`, tuning seeds 0 and 1:

| dataset | target | this law, no tuning (mean of 2 seeds) | `adam_visit` default (evaluator, ten seeds) | `adam_visit` tuned (evaluator, ten seeds) |
|---|---|---|---|---|
| mushrooms | 18.5 | 17.5 | not reached | 17.5 (8/10) |
| phishing | 17.0 | 16.0 | 23 | 12 |
| codrna | 4.5 | 5.2 | 26 | 4.5 |
| ijcnn1 | 5.5 | 4.5 | 4.5 | 4.0 |
| seismic | 10 | 9.0 | 23 | 5.0 |
| connect4 | 10 | 6.0 | not reached | 5.5 |
| rcv1 | 9.0 | 6.8 | 6.5 | 6.5 |
| realsim | 8.0 | 5.5 | 6.0 | 5.5 |
| MNIST | 14 | (0/2) in 30 passes; 20.0 with `bmax = 8` | not run yet (author: 12) | not run yet (author: 12.5) |
| shuttle, protein, w8a, sensorless | 75, 33, 25, none | (0/2) in 60 passes | not reached | not reached |

Two seeds are not ten and the margins on mushrooms and phishing are within the spread that the evaluator reports
for `adam_visit` (phishing: 7.5 to 20 over ten seeds): these figures say that the law is of the right order on
eight datasets with no tuning, and nothing finer. Where it loses to the tuned step: codrna 5.2 against 4.5, seismic
9.0 against 5.0, phishing 16 against 12, ijcnn1 4.5 against 4.0, connect4 6.0 against 5.5, MNIST (below).
Neighbouring constants (same grid): (`c1`, `c2`, `bmax`, target) = (4, 0.8, 4, 1): 16.5, 16.0, 5.2, 4.5, 10.0, 6.5,
6.8, 5.8; (8, 0.4, 8, 2): 17.0, 14.0, 5.0, 4.0, 12.0, 6.2, 7.5, 7.8; (8, 1.6, 4, 2): 19.0, 20.0, 4.8, 5.2, 10.0, 5.8,
6.5, 6.5.

### 3.7 MNIST and the mean of the preconditioner (in progress at the time of writing)

MNIST is not on the scaled track: pixels that are almost always zero have a tiny second moment, hence the largest
`P`, and the plain mean of `P` over the features is dominated by them while no row carries them. The switch
`row_energy` (default True in the submitted file) weights each feature by its share of the mean squared row norm
(column mean squares from `prob.feature_stats()`): on the scaled dense track it is the plain mean. Result: see
Section 6.

## 4. The module, for the integrators (`adam/dev2/stepfree/_sf_law.py`)

```python
law = _sf_law.CurvatureLaw(prob, seed, every=16, warm=6, smooth=0.8, kind="rq", gauge=True)
row = _sf_law.RowLaw(prob, every=max(1, round(n / (8 * b))))          # reads prob.feature_stats() once
# in the loop, after P_t is known (diagonal: pdiag = 1/(sqrt(vhat) + eps)); t = updates already made:
if law.due(t):                                                         # one product, charged len(idx) gradients
    law.update(t, W, idx, cur, lambda Y: Y * pdiag, lambda Z: Z / pdiag)   # apply P, apply P^-1 (optional)
Lrow = row.value(t, R, seen) * row.pmean(pdiag)                        # R: the table of residuals; seen: mask or None
eta = 1.0 / (law.value() / 8.0 + Lrow / (0.8 * b))
# optional bounded boost from the free variance of the batch correction:
s2 = rho**2 * _sf_law.batch_variance(prob, cur - old, delta, idx, pdiag)   # delta = backproject(cur - old, idx)
eta *= snr.step(s2, float(np.vdot(mhat * pdiag, mhat)))                # snr = SnrLaw(n, b, beta1, 1.0, lo=1.0, hi=4.0, gain=1.0, guard=False)
```

For a matrix preconditioner pass `apply_P` as the product by `(V + lam I)^(-p)` and leave `apply_Pinv` out (the
tracker then uses the pair it keeps from the previous product); `RowLaw.pmean` has no matrix form yet: the per-row
quantity is `h(p_i) x_i^T P x_i`, which for a full matrix costs a projection per row (charged). **Not tested on a
matrix design tonight** (Section 7).

## 5. Submissions

| id | method | label | state at the time of writing |
|---|---|---|---|
| 1223-225300_stepfree_sf_prodigy | `sf_prodigy` | published | waiting |
| 1223-225301_stepfree_sf_dog | `sf_dog` | published | waiting |
| 1223-225301_stepfree_sf_sfadam | `sf_sfadam` | published | waiting |

(completed in Section 6)
