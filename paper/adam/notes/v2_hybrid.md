# Second round, lineage "hybrid": Newton-type methods with full gradients, and the floors they suggest

Written on 23 Dec 2026 from 22:40 (round 1 of the lineage), updated as the work goes. Every figure on the datasets
of the stage A table is a **development result** (protocol, Amendment 4, A4.2). Status labels: proved, derived,
numerical, heuristic, open, refuted. Kinds of figures: "one run", "tuning seeds" (seeds 0 and 1, never the
reporting seeds), "ten-seed median, own" (registered procedure run by the driver of the private copy of the
lineage), "ten-seed median, evaluator". A figure "a + b = c" is passes + matrix passes = the count that decides.
Files of the lineage: `adam/dev2/hybrid/` (method files, engines, scripts under `scripts/`, printed outputs under
`outputs/`). A script named `work/X` below is `adam/dev2/hybrid/scripts/X`, run from the root of a private copy.

## 0. Overview

**What the lineage is.** Label **other**: the methods here use exact gradients (of a nested subsample, then of all
the rows) and a sampled Hessian; there is no first-moment accumulator. They are a reference of what a
deterministic-gradient second-order method costs in passes + matrix passes, not an Adam-type method. The only
Adam-like element of the second method is that its step is preconditioned by an exponential average of a
curvature statistic (the past sampled Hessians).

**Prior art met during the night.** The no-growth, no-memory arm of the method (Newton with full gradients and a
Hessian on rows sampled in proportion to their curvature weight times their squared norm, Armijo test) is the
published sub-sampled Newton method with non-uniform sampling that the lineage base_published implemented at the
same time (`bp_ssn_bns`, from Xu et al., arXiv:1607.00559, not re-read here). It is in the targets since 22:55
(mushrooms 13.18, phishing 12.54, connect4 7.085, w8a 20.68, protein 32.75, shuttle 74.61). What this lineage adds
to it: the growing sample, one row sample per class-pair block, the Hessian memory, the blind unit step.

**Findings (numerical unless said).**

1. **Newton on a doubling sample reaches 1e-6 in 2 to 3 passes of gradients on codrna and ijcnn1** (Section 2):
   the sample doubles from n/64 to n with one Newton step per sample, so the first six or seven Newton iterations
   cost one pass in all. With a quarter of the rows in the Hessian the sum is 2.5 to 3.7 (tuning seeds), against
   targets of 4.5 and 5.5 and against 2.56 and 2.58 for the best Adam-type method of the scoreboard. From W = 0 on
   all the rows the same Newton iteration needs 6 passes on both.
2. **The growing sample is poison on the datasets with rare features or rare classes** (connect4 below a quarter
   of the rows, w8a, protein, shuttle, sensorless): the solution of a small sample is a bad starting point for the
   next one, the unit step is rejected for dozens of iterations (connect4: 4 to 6.25 without growth, 33 to
   failure with six doublings). The first sample size must be tuned (`m0frac`).
3. **A Hessian memory removes the rejected steps where Newton's method chases the solution** (shuttle, protein):
   stepping with the average of the past sampled Hessians and the present one, half and half, gave 19 + 4.75 =
   23.75 on shuttle on both tuning seeds with no rejected step (22 to failure without) and 16.25 to 17.5 on
   protein (26 to 38 without). Reading (heuristic): far from the solution the logistic curvature p(1 - p)
   decreases along the path, so the average of the past Hessians is larger than the present Hessian and shortens
   the step exactly where the quadratic model cannot be trusted. On the easy datasets the same memory costs 60 to
   100 % more passes (codrna 7.5 -> 12.5 without growth), so its weight is the second tuned hyperparameter.
4. **The registered tuning selects on passes alone**, so a tuned Hessian sample size is pushed to the exact
   Hessian: `hyb_grow` (tuned `phi`) got 15.88 on seismic (3.97 passes + 11.91 matrix passes) and 9.2 on connect4
   where a fixed quarter of the rows gives 6.3 to 7.6 and 4.7 to 6.25 on the tuning seeds. Any lineage that tunes
   a quantity whose cost goes to the matrix-pass column has this problem (the published `bp_ssn_bns` too: its
   default beats its tuned track on five datasets). `hyb_grow2` fixes phi = 0.25.
5. **Floors of a second-order tail with full gradients, from a gap of exactly 1e-3 to 1e-6** (Section 3, the
   table to read first for the other designers): 1.25 to 2.5 on codrna and ijcnn1, 2.5 to 5 on phishing, 2.5 to
   3.75 on connect4, 3.75 on seismic, 5 to 6.25 on mushrooms; at least 8 on w8a; and on shuttle between 9 and 38
   with a safeguard and no convergence at all with unit steps, exact Hessian included: **on shuttle (and
   sensorless) a gap of 1e-3 is not inside the basin of Newton's method**, which is where a stochastic method
   with curvature-proportional sampling (14.8 in all for `adam_curv_psi`) beats any deterministic tail.
6. **Sparse data and sensorless are out of reach of this family.** The matrix-free arm (conjugate gradients on a
   row-sampled Hessian) needs 23 to 39 passes on rcv1 and 26 to 30 on realsim (seed 0; targets 9 and 8). On
   sensorless no configuration went below a gap of 5e-3 in 100 passes.
7. **A switch from a table-fed Adam head to a Newton tail pays on w8a, and only there** (Sections 2.5 and 2.6).
   Read in the evaluator's cells, what the best Adam-type methods spend between 1e-3 and 1e-6 is at or below the
   range of a Newton tail with full gradients (1.0 on codrna and ijcnn1, 2.0 to 2.4 on seismic and connect4, 4.0
   to 4.4 on phishing and protein, 2.5 to 6.0 on mushrooms, 7.9 on shuttle), except on w8a: 13.5 to 15.1, against
   8 to 14.5 for the Newton tail. `adam_curv_psi` stopped after 3 passes and followed by Newton steps with the exact Hessian
   (K = 2: one matrix pass each) reaches 1e-6 on w8a in 8 + 5.55 = 13.55 on nine of the seeds 0 to 9 and in 17.55
   on the tenth, against 20.78 for the head alone (median; 39.08 and 45.59 on two seeds) and a target of 20.68.
   The three passes of the head replace the first six to seven iterations of Newton's method from W = 0 (which
   reaches a gap of 5.6e-3 after six and 1.6e-3 after seven; the head is at 3.3e-3 after three passes). On the
   six other datasets tried the switch does not pay (seeds 0 and 1: at best a tie on phishing; on shuttle one
   seed at 9.65 against 11.63 and the other at 27.41), so the switch time has to be tuned or driven by a signal:
   method `hyb_switch` (Section 1.3), w8a 15.69 by the registered procedure in the lineage's own copy.

**Two method files.**

- **`hyb_grow2`** (engine `_hyb_grow_v5.py`), label other, the best method of the lineage by its count:
  `dev_score.py` prints **"BETTER THAN THE BEST PUBLISHED METHOD ON 8 OF 14 DATASETS (10 run)"** in the
  evaluator's tree at 23:18 (MNIST not finished there; the submission was still "claimed") and the same ten-seed
  medians in the lineage's own copy (9 run). Better on codrna, ijcnn1, phishing, mushrooms, seismic, connect4,
  protein, shuttle; not on w8a (21 against 20.68) nor sensorless (0/10); rcv1 and realsim cannot run (dense only).
  Two warnings. Mushrooms is at 13.12 against 13.18, a margin of 0.5 %, against a target set by a variant of the
  same published family: the count is 8 with the targets of 23:18 and 7 as soon as that target moves. Shuttle is
  better than the published target (47.94 against 74.61) and worse than the study baseline (28.5): against
  published and study baselines together the count is 7.
- **`hyb_switch`** (engine `_hyb_switch.py`), label other, the file the integrators should read first: head
  `adam_curv_psi` (imported unchanged from the lineage design_adam_curv), Newton tail of `hyb_grow2`, tuned
  learning rate and switch time. Own ten-seed medians (four datasets run when this was written): **w8a 15.69
  against 20.68**, codrna 2.72, protein 13.23, phishing 9.99 (the head alone has 7.37 there: the selection on
  passes alone preferred the switch). Not run: the other datasets (account cap). Submitted to the evaluator at
  23:18. If the head keeps its figures on the other datasets, this is the head's count plus w8a.

**Ingredients others can take** (details in Section 1), most useful first: (a) the switch to a Newton tail with
the exact Hessian on w8a (any K = 2 dataset where the tail of the stochastic method is long); (b) the floors of
Section 3 and the head/tail table of Section 2.5, to know where a figure is near what a second-order method can
do; (c) do not tune what is paid in matrix passes; (d) the doubling sample with nested rows, where the Armijo
check of a step is the first half of the next gradient (free); (e) one row sample per class-pair block
`B_kl = mean p_ik p_il x_i x_i^T`, PSD whatever the draws, with capped Poisson inclusion probabilities; (f) the
Hessian memory as a damping; (g) the blind unit step.

**What failed** (Section 4): rescaling the sampled blocks to the exact diagonal; a fixed memory on easy data; a
memory level that comes back as soon as one step is good; the growing sample on rare-feature data; conjugate
gradients on sparse data; a Newton tail after the head anywhere but on w8a; everything on sensorless.

## 1. The methods

### 1.1 `hyb_grow2` (engine `_hyb_grow_v5.py`; the docstring of the engine holds versions 1 to 5)

Rows are permuted once (seed). Sample sizes `m_0 < ... < m_J = n`, `m_j = ceil(n / 2^(J - j))`, not below
`2 d (K - 1)`, `J = round(log2(1/m0frac))`; `S_j` = the first `m_j` rows of the permutation. Stage objective
`F_j(W) = (1/m_j) sum_{i in S_j} loss_i(W) + (lam_j/2)|W|^2`, `lam_j = lam n/m_j` (so `F_J = F`).

One iteration at stage j, from the residuals of the rows of `S_j` at `W` (already known):
1. `G = grad F_j(W)`.
2. Sampled Hessian. The data part of the Hessian of softmax regression is
   `sum_{k<l} B_kl (x) (e_k - e_l)(e_k - e_l)^T`, `B_kl = (1/m) sum_i p_ik p_il x_i x_i^T` (derived: `diag(p) -
   p p^T = sum_{k<l} p_k p_l (e_k - e_l)(e_k - e_l)^T`). Each block is estimated on its own rows: row i is kept
   with probability `pi_i = min(1, c q_i)`, `q_i = p_ik p_il (|x_i|^2 + mean |x|^2)`, `c` such that `sum pi_i` is
   the budget of the block, weight `p_ik p_il/(m pi_i)`. Unbiased, PSD whatever the draws (proved: positive
   weights on PSD terms), and the rows that carry most of the curvature are taken exactly. Budget of a Hessian:
   `phi m` rows in expectation, half shared equally between the `K(K-1)/2` blocks and half in proportion to the
   block masses `sum_i q_i`; a block whose budget reaches `m` is computed on all the rows of the sample. Charge:
   `prob.weighted_gram` on the kept rows, `len(rows)/n` matrix passes per block. The probabilities come from the
   residuals (no charge), the squared norms from `prob.feature_stats()` (no charge, its time counts).
3. Matrix used: `beta Hmem + (1 - beta) H_t`, `beta = 1 - (1 - hmem) 2^-k`, `Hmem` the running half-half
   average of the sampled Hessians of the previous iterations; plus `lam_j I`; Cholesky; `p = -Hused^{-1} G`.
4. Unit step, Armijo test on `F_j` (1e-4). The evaluation of the trial point on `S_j` costs `m_j` component
   gradients and gives the next gradient. If the test fails: while the sample grows the step is halved; on the
   whole dataset `k` is raised by one (more memory) and the direction is solved again with the same `H_t`, up to
   `k = 4`, then the step is halved. After a rejection the level `k` is held for 2, 4, 8, ... iterations (doubling
   at each new rejection) before `k - 1` is tried; an accepted unit step whose decrease is below a quarter of the
   decrease predicted by the quadratic model raises `k` by one.
5. After an accepted unit step the sample doubles: only the new rows are evaluated at the new iterate. After a
   backtracked step the stage is kept for one more iteration at most.
6. Blind unit step: when the previous iteration accepted its unit step at the first trial, the iterate is moved
   (`rec.after_update`) before the evaluation that checks it, and moved back along `p` if the check fails.

Charges: every evaluation of rows = that many component gradients; every Gram = matrix passes; nothing else
touches the data. **Two points for the auditor.** (i) Function values: the core has no counted primitive that
returns the loss; as `newton_cg.py` does (its docstring), the engine has one helper, `value_residuals`, that reads
`prob._X` and `prob._y`, computes the losses and the residuals of a set of rows from one product, and charges
`len(rows)` component gradients exactly as `prob.residuals` does. (ii) The blind step makes the last iterate
count one pass earlier than the accounting of `newton_exact.py` and `bp_ssn_bns` (which move the iterate after
the evaluation of the trial point): on a dataset where every step is a unit step this is one pass of difference
in favour of this method. The switch `{"_blind": 0}` gives the other accounting. A rejected blind step is visible
in the checkpoints as a gap that goes up and comes back.

Tuned hyperparameters (two): `m0frac` (box centre 1/8, ratio 4: 1/64, 1/16, 1/4, 1) and `hmem` (kind `log1m`,
centre 0.5: 0.75, 0.5, 0). Default rule: `m0frac = 1, hmem = 0`. Constants, the same on all datasets: phi = 0.25
(**chosen on seeds 0 and 1 of ten dense datasets of the stage A table**, Section 2.2), doubling, smallest sample
`2 d (K - 1)`, `lam_j = lam n/m_j`, Armijo 1e-4 with halving and 40 trials (the constants of `newton_cg.py`),
equal/mass split of the Hessian rows one half each, `k <= 4`, first hold 2, one extra iteration per stage. The
box centres, the rule `lam_j`, the hold and the split were all fixed while looking at seeds 0 and 1 of these
datasets; none was tuned on a reporting seed. No branch on a dataset name. Deterministic given the seed (one
generator: `np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])`). Dense data only.

What remains of Adam: no `m_t`; no stochastic gradient; the preconditioner is an exponential average of a
curvature statistic when `hmem > 0` or `k > 0`, the fresh sampled Hessian otherwise; exponent 1.

### 1.2 `hyb_grow` (first version, engine `_hyb_grow.py`)

Same growing sample; rows of a block drawn with replacement (multinomial) in proportion to `q_i`; no memory (a
rejected step is halved); tuned `phi` (centre 0.5: 0.0625 to 4) and `m0frac` (centre 1/8, ratio 8: 1/64, 1/8, 1).
Kept on the scoreboard as the version whose tuned `phi` shows finding 4.

### 1.3 `hyb_switch` (engine `_hyb_switch.py`)

Head: `adam_curv_psi` of the lineage design_adam_curv, through its stored engine `_curv.py` and its fixed options;
both are imported, neither is copied nor edited. The head runs behind a proxy recorder that forwards everything to
the recorder of the harness and reports "stop" once `hswitch` passes of component gradients are spent (the counter
of the problem: a free signal). If the head reaches the stopping gap of the harness before, nothing else happens.
Tail: the engine of `hyb_grow2` started at the head's iterate on all the rows, no growth, no base memory: one pass
for the first gradient, then per iteration one sampled Hessian, one Cholesky, one unit step whose check is the next
gradient. Rows per Hessian: `phi = 1` when K = 2 (one block: the exact Hessian costs one matrix pass, the price of
the gradient next to it), `phi = 0.25` otherwise. **This rule was chosen on seeds 0 and 1 of w8a** (Section 2.6:
with phi = 0.25 the tail needs 12 to 38 passes there, with phi = 1 it needs 5 to 6).

Tuned hyperparameters (two): `lr` (the head's learning rate, centre 0.1 as in `adam_curv_psi`; the scan of a
two-hyperparameter method has 4 coarse values of ratio 4 where the head alone has 8) and `hswitch` (centre 8,
ratio 4: 2, 8, 32, one extension step to 0.5 or 128). Default rule: the head's default learning rate and no switch
(`hswitch = 1e9`), that is the default of `adam_curv_psi`. Constants: those of the two parents. No branch on a
dataset name; the rule for phi branches on K. Deterministic given the seed. Dense data only.

**Points for the auditor.** (i) The method file loads one new engine of this lineage, and that engine imports two
stored engines (`_curv.py` of another lineage, `_hyb_grow_v5.py`) and the options of `adam_curv_psi`: a composite,
to be judged against the rule "one new engine". (ii) The tail inherits the two points of Section 1.1 (function
values through `value_residuals`, blind unit step). (iii) The registered tuning selects on passes alone: where the
switch saves less than one pass and adds several matrix passes it is selected all the same (phishing: selected
`lr = 0.8, hswitch = 0.5`, 5.51 + 5.49 = 9.99, where the head alone has 7.37 by the evaluator).

What remains of Adam: the head, entirely, for `hswitch` passes; the tail has none of Adam's recurrences.

Erratum of the docstring of the submitted file `hyb_switch.py` (immutable): it says that the head replaces "about
8 of its 12 gradient evaluations" of Newton's method on w8a; the measured figure is six to seven (overview,
finding 7).

## 2. Evidence

### 2.1 Commands

- Grids on the tuning seeds: `python3 adam/tools/cluster.py submit -c 12 -t 40 -n hybrid-X -- python3
  work/grow_diag.py --engine _hyb_grow_v5:run_grow --datasets D1,D2 --seeds 0,1 --cfgs '[{...}, ...]' --budget
  100`. `grow_diag.py` runs the engine with a recorder that computes the gap after **every** update (uncounted
  objective values, as the harness does at its checkpoints), so its "passes to 1e-6" is the cost at the first
  update below the target; the harness reads the same runs at its checkpoints (first update after 1.5, 2, 2.5,
  ... passes), which gives the same figure whenever an update costs at least half a pass. Compact view of a log:
  `python3 work/summ.py LOG`. Printed outputs: `adam/dev2/hybrid/outputs/hybrid-*.txt` (one file per job; the
  engine version of each is in Section 2.2).
- Registered procedure, own: `python3 adam/bench/drive.py submit --stage A --methods hyb_grow2 --only ...
  --max-jobs 6 --cores 8 --minutes 60`, then `python3 adam/tools/dev_score.py --methods hyb_grow2`.
- Evaluator: submissions `1223-224828_hybrid_hyb_grow` and `1223-225942_hybrid_hyb_grow2`.

### 2.2 Tuning seeds (0 and 1): what each ingredient does

All figures: passes + matrix passes = sum at the first update with a gap below 1e-6, seed 0 then seed 1; "FAIL" =
not reached in the budget (60 passes for the jobs phi-*, st-* and v2-*, 100 from v3-* on). "bt" = rejected trials.

**Hessian sample size and growth, no memory** (engine version 1, multinomial rows; outputs `hybrid-phi-a.txt`,
`hybrid-phi-b.txt`, six doublings; `hybrid-st-*.txt` for 0, 2, 4 doublings, seed 0 only):

| dataset | exact Hessian, no growth (st-*) | exact Hessian, six doublings | phi = 0.25, six doublings | phi = 0.0625, six doublings |
|---|---|---|---|---|
| codrna | 6 + 6 = 12 | 2.98 + 2.98, 1.98 + 1.98 | 3.55, 2.37 | 3.16, 3.16 |
| ijcnn1 | 6 + 6 = 12 | 1.98 + 1.98 (both) | 3.53, 3.53 | 3.44, 3.24 |
| phishing | 9 + 9 = 18 | 3.98 + 3.98 (both) | 7.32, 10.86 | 19.24, 15.13 |
| mushrooms | 10 + 10 = 20 | 5 + 5, 7 + 7 | 12.87, 19.34 | 19.79, 24.05 |
| seismic (K = 3) | 8 + 24 = 32 | 3.98 + 11.95 (both) | 6.41, 6.27 | 13.06, 13.44 |
| connect4 (K = 3) | 4 + 12 = 16 | FAIL (65 rejected trials) | FAIL | FAIL |
| protein (K = 3) | 8 + 24 = 32 | 5.96 + 17.87 (seed 0) | 43.89 (seed 0) | FAIL |
| w8a | 12 + 12 = 24 | FAIL (80 rejected trials) | FAIL | FAIL |
| shuttle (K = 7) | FAIL in 60 passes | 29.17 + 209, FAIL | 46.85, 51.64 | 59.80, FAIL |
| sensorless (K = 11) | FAIL | FAIL | FAIL | FAIL |

The exact-Hessian column without growth agrees with `newton_exact` up to the blind step (stored `newton_exact`:
w8a 13 + 12, connect4 5 + 12, protein 9 + 24).

**Rescaling the sampled blocks to the exact diagonal** ("calib", outputs `hybrid-st-*.txt`, seed 0, no growth,
phi = 0.25): worse on phishing (12.68 against 9.51), mushrooms (15.72 against 11.76), seismic (14.56 against
11.10), connect4 (40.23 against 6.15), better on protein (43.88 against 45.41). Refuted as a default; kept as a
switch (off).

**Capped Poisson rows against multinomial rows** (engine version 2, `hybrid-v2-*.txt`, no growth, phi = 0.25):
w8a 23.00, 27.00 against FAIL, FAIL; elsewhere within the seed-to-seed spread (codrna 7.50 against 7.22: the
Poisson sample keeps more distinct rows for the same budget). Kept.

**Hessian memory, fixed weight 1/2** (version 2, `hybrid-v2-*.txt`, no growth, phi = 0.25; without -> with):
shuttle FAIL/47.50 -> 23.75, 23.76 (0 rejected trial); protein FAIL/34.50 -> 17.52, 16.25; w8a 23.00, 27.00 ->
31.26, 31.25; connect4 5.00, 6.25 -> 10.00, 8.75; codrna 7.50 -> 12.50; mushrooms 12.50, 11.21 -> 23.76, 23.73;
sensorless FAIL -> FAIL (gap 1.5e-2 to 2.5e-2 after 60 passes against 0.17 to 0.25).

**Memory driven by the rejections** (versions 3, 4, 5; `hybrid-v3-*.txt`, `hybrid-v4-*.txt`, `hybrid-v5-*.txt`).
Version 3 (level back as soon as one step is good): shuttle 64.99, 41.01; protein 25.76, 45.74. Version 4
(hold that doubles): shuttle 32.25, 22.01; protein 26.01, 37.74; w8a 21.25, 24.50; but phishing with six
doublings 13.97, 20.35 (7.69, 7.83 in version 3). Version 5 (level moves on the whole dataset only, base weight
`hmem` tuned), phi = 0.25, the two tuning seeds, best of the eight configurations run:

| dataset | best (m0frac, hmem) of those run | sum, seed 0 and seed 1 | no growth, no memory |
|---|---|---|---|
| codrna | (1/64, 0) | 3.73, 2.48 | 7.50, 7.50 |
| ijcnn1 | (1/16, 0) | 3.67, 3.67 | 7.50, 7.50 |
| phishing | (1/64, 0) | 7.00, 7.74 | 10.00, 16.00 |
| mushrooms | (1/4, 0) | 10.95, 9.68 | 12.50, 11.21 |
| seismic | (1/64, 0) | 7.55, 6.33 | 11.25, 11.24 |
| connect4 | (1/4, 0) | 4.69, 4.69 | 5.00, 6.25 |
| protein | (1, 0.5) | 17.52, 16.25 | 26.01, 37.74 |
| w8a | (1, 0) | 21.25, 24.50 | same |
| shuttle | (1, 0.5) | 23.75, 23.76 | 32.25, 22.01 |
| sensorless | none reaches | gap 5e-3 to 2e-2 after 100 passes | FAIL |

These are the two seeds the registered tuning itself uses: the ten-seed figures of Section 2.3 are the test.

**MNIST** (version 3, seed 0, phi = 0.25, one run each, `python3 work/grow_diag.py --engine
_hyb_grow_v3:run_grow --datasets mnist --seeds 0 --cfgs '[{"stages":0,"phi":0.25},{"stages":3,"phi":0.25}]'
--budget 40 --stop-at 1e-6`): 16 + 3.77 = 19.77 without growth, 12.40 + 2.80 = 15.20 with three doublings; 120
loop seconds per run (a Cholesky of size 7840 per iteration). Target 14.

**Sparse data** (version 2, conjugate-gradient arm, seed 0, `hybrid-v2-s` job): rcv1 38.97 (phi = 1), 29.94
(phi = 4), 23.17 (phi = 4, 20 CG iterations); realsim 25.90 to 29.98. Targets 9.0 and 8.0. Not competitive.

### 2.3 Ten-seed figures of `hyb_grow2` (registered procedure: own copy and evaluator's tree agree)

`python3 adam/tools/dev_score.py --methods hyb_grow2`, read at 23:18 in the evaluator's tree (ten datasets) and in
the lineage's own copy (nine: the same figures to all printed digits, the method being deterministic given the
seed). Ten-seed medians of passes + matrix passes to 1e-6, [min, max] over the ten seeds, 10/10 seeds reach
everywhere except sensorless. Loop seconds: evaluator's tree. Full print: `outputs/dev_score_evaluator_2322.txt`,
`outputs/dev_score_own_2322.txt`.

| dataset | target (published best) | hyb_grow2 | passes + matrix | selected (m0frac, hmem) | loop s | better | at 1e-9 |
|---|---|---|---|---|---|---|---|
| mushrooms | 13.18 (bp_ssn_bns_c20) | 13.12 [11.09, 24.6] | 10.88 + 3.72 | (0.149, 0) | 0.10 | yes, by 0.06 | 15.8 |
| phishing | 12.54 (bp_ssn_bns_c20) | 7.46 [5.11, 25.54] | 5.97 + 3.32 | (0.037, 0) | 0.04 | yes | 9.96 |
| codrna | 4.50 (sketchysaga_nys) | 3.73 [2.48, 3.73] | 2.98 + 0.75 | (1/64, 0) | 0.06 | yes | 3.73 |
| ijcnn1 | 5.50 (sketchysaga_ssn) | 3.67 [3.67, 4.93] | 2.94 + 0.99 | (1/16, 0) | 0.07 | yes | 4.92 |
| seismic | 10 (sketchysaga_ssn) | 6.32 [6.30, 7.58] | 5.08 + 1.51 | (1/64, 0) | 0.54 | yes | 10.05 |
| connect4 | 7.085 (bp_ssn_bns_c20) | 5.94 [3.44, 28.19] | 5.75 + 2.44 | (1/4, 0) | 0.79 | yes | 7.81 |
| protein | 32.75 (bp_ssn_bns) | 16.86 [13.75, 18.75] | 14 + 3.75 | (0.84, 0.37) | 2.11 | yes | 28.62 |
| shuttle | 74.61 (bp_ssn_bns) | 47.94 [20.93, 76.19] | 42.75 + 8.44 | (0.21, 0.37) | 2.79 | yes (no against the study baseline 28.5) | 54.44 |
| w8a | 20.68 (bp_ssn_bns) | 21 [18.75, 23.5] | 17 + 4.50 | (1, 0) | 2.73 | no | 28 |
| sensorless | none reaches | not reached, 0/10 | | | | no | |

(The column "passes + matrix" holds the medians of each count; their sum is not the median of the sums. `hmem`
written 0 is 0.01: a `log1m` box of the harness does not go below 0.01.) Printed count: **8 of 14, ten
datasets run**; against published and study baselines together 7; at 1e-9: 7. Not run: MNIST (evaluator not
finished; own cell refused twice by the account cap), rcv1 and realsim (dense only).

What the ten seeds show that the two tuning seeds did not: the spread is wide where the growing sample is
selected (phishing up to 25.5, connect4 up to 28.2, mushrooms up to 24.6, shuttle 21 to 76): on some seeds the
solution of a small sample is a bad start (finding 2) and the selection, made on two seeds, cannot see it. On
shuttle the selection took a growing sample (m0frac 0.21) with 16.75 passes on the tuning seeds and the ten seeds
give 47.94; the no-growth configuration with memory gave 23.75 on both tuning seeds (its ten-seed figure was not
run). Status: numerical; the method is not robust to the seed on these four datasets.

### 2.4 Evaluator

`hyb_grow` (submission 1223-224828, tuned `phi` and `m0frac`), evaluator's tree, `python3
adam/tools/dev_score.py --methods hyb_grow`, read at 23:00, ten-seed medians of passes + matrix passes (passes,
matrix passes, loop seconds in brackets), targets as lowered by the added published methods at that time:

| dataset | target | hyb_grow | better |
|---|---|---|---|
| mushrooms | 13.18 (bp_ssn_bns_c20) | 11.94 [11.94, 18.94] (5.97 + 8.97; 0.13 s) | yes |
| phishing | 12.54 (bp_ssn_bns_c20) | 5.97 [5.28, 13.49] (4.97 + 2.65; 0.08 s) | yes |
| codrna | 4.50 (sketchysaga_nys) | 3.94 [3.94, 5.94] (1.97 + 2.97; 0.07 s) | yes |
| shuttle | 74.61 (bp_ssn_bns) | 75.86 [62.33, 96.4] (47.65 + 31.82; 1.15 s) | no |
| ijcnn1 | 5.50 (sketchysaga_ssn) | 3.97 [3.97, 5.97] (1.98 + 2.98; 0.09 s) | yes |
| protein | 32.75 (bp_ssn_bns) | 20.63 [17.17, 20.64] (5.96 + 14.68; 4.70 s) | yes |
| w8a | 20.68 (bp_ssn_bns) | 23 [23, 23] (11.5 + 11.5; 8.32 s) | no |
| seismic | 10 (sketchysaga_ssn) | 15.88 [15.88, 15.88] (3.97 + 11.91; 0.61 s) | no |
| connect4 | 7.085 (bp_ssn_bns_c20) | 9.23 [9.22, 9.23] (3.5 + 5.73; 1.33 s) | no |
| sensorless | none reaches | not reached, 0/10 | no |

Printed count: **5 of 14** (ten datasets run, same at 23:18; MNIST still running; rcv1, realsim cannot run). On
every dataset the tuning picked a large `phi` (the matrix passes are 0.5 to 3 times the passes): finding 4.

`hyb_grow2` (submission 1223-225942): the table of Section 2.3; state "claimed" at 23:18, MNIST missing.
`hyb_switch` (submission 1223-231834): no figure of the evaluator when this note was closed.

### 2.5 Head and tail of the leading stochastic methods (evaluator's cells)

`python3 work/head_tail.py <results folder of the evaluator> adam_curv_psi,table_adam_fisher,adam_visit,tad_floor,
hyb_grow` (output `outputs/head_tail_evaluator_2305.txt`, read at 23:05): for each stored cell, ten-seed medians
of passes + matrix passes at the first checkpoint below 1e-3, below 1e-6, and the difference ("tail"). The
checkpoints are half a pass apart at best, so a tail is known to within half a pass.

| dataset | method | to 1e-3 | to 1e-6 | tail | Newton tail of Section 3 (phi = 0.25, safeguarded) |
|---|---|---|---|---|---|
| codrna | adam_curv_psi / table_adam_fisher | 1.69 / 1.56 | 2.72 / 2.56 | 1.03 / 1.01 | 2.25 to 2.5 |
| ijcnn1 | table_adam_fisher | 1.57 | 2.58 | 1.01 | 2.25 to 2.5 |
| phishing | adam_curv_psi / table_adam_fisher | 3.34 / 2.83 | 7.37 / 7.08 | 4.03 / 4.25 | 2.5 to 5.0 |
| mushrooms | tad_floor / adam_curv_psi | 1.51 / 3.46 | 4.01 / 9.55 | 2.51 / 5.99 | 5.0 to 7.5 |
| seismic | table_adam_fisher | 2.65 | 4.69 | 2.04 | 2.5 to 3.75 |
| connect4 | adam_curv_psi | 2.23 | 4.58 | 2.35 | 2.5 |
| protein | table_adam_fisher / adam_curv_psi | 4.31 / 5.66 | 8.72 / 13.22 | 4.41 / 7.57 | 12.8 to 33.5 (exact Hessian: 5 to 20) |
| shuttle | adam_curv_psi | 6.87 | 14.76 | 7.90 | 9.25 to 38.3 |
| w8a | adam_curv_psi / tad_floor | 5.72 / 4.75 | 20.78 / 18.0 | 15.06 / 13.5 | 8.75 to 14.5 (exact Hessian: 8 to 12) |
| sensorless | adam_curv_psi | 44.0 | 104.6 | 60.6 | 60.8 to 76.3 |
| rcv1 / realsim | adam_visit | 3.0 / 2.5 | 6.51 / 5.5 | 3.51 / 3.0 | not available (sparse) |

Reading: everywhere but on w8a the stochastic tail is at or below the deterministic one. On codrna and ijcnn1 the
stochastic tail costs one pass, which is the cost of ONE full gradient: no method that evaluates a full gradient
after 1e-3 can do better than tie. On sensorless the two tails are equal within the spread (60.6 against 60.8 to
76.3): the difficulty there is the problem, not the method family (heuristic).

### 2.6 The switch (hybrid (i) of the task)

Diagnostic `work/switch_diag.py` (outputs `outputs/hybrid-switch.txt`: seven datasets, seeds 0 and 1;
`outputs/hybrid-switch-w8a.txt`: w8a, seeds 0 to 9). Head `adam_curv_psi` with the learning rate that the
evaluator's tuning selected for it on the dataset, stopped after h passes; tail = engine version 5 from the
head's iterate, no growth, no memory; recorder of the harness; figure = passes + matrix passes at the first
checkpoint below 1e-6, head included. "inf" = head alone. Seeds 0 and 1 unless said.

| dataset | head alone | h = 2 | h = 3 | h = 4 | h = 6 | tail phi |
|---|---|---|---|---|---|---|
| w8a | 20.79, 20.78 | 14.51, 12.52 | 13.55, 13.55 | 14.64, 12.64 | 14.80, 12.80 | 1 (exact, K = 2) |
| w8a | same | 33.51, 19.27 | 43.05, 16.80 | 34.14, 14.39 | 15.55, 15.30 | 0.25 |
| phishing | 7.37, 7.37 | 7.75, 7.76 | 7.67, 7.68 | 7.37, 8.87 | head done | 0.25 |
| phishing | same | 8.76, 10.76 | 9.93, 9.93 | 8.12, 11.12 | head done | 1 |
| protein | 13.24, 13.23 | 16.49, 28.46 | 17.78, 32.76 | 40.43, 29.90 | 35.11, 36.85 | 0.25 |
| mushrooms | 9.96, 9.54 | 12.79, 12.79 | 13.82, 27.04 | 12.80, 15.02 | 19.38, 18.36 | 0.25 |
| seismic | 5.59, 5.59 | 6.15, 6.15 | 7.23, 7.22 | 6.80, 6.80 | head done | 0.25 |
| connect4 | 3.99, 4.58 | 5.06, 5.06 | head done, 6.24 | head done | head done | 0.25 |
| shuttle | 11.63, 10.69 | 9.65, 27.41 | 11.55, 12.83 | 13.47, 11.99 | head done | 0.25 |

w8a on the seeds 0 to 9 (tail phi = 1), sum per seed:

| | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | median |
|---|---|---|---|---|---|---|---|---|---|---|---|
| head alone | 20.79 | 20.78 | 39.08 | 20.78 | 20.78 | 20.78 | 20.78 | 20.78 | 45.59 | 20.78 | 20.78 |
| h = 2 | 14.51 | 12.52 | 14.52 | 14.52 | 14.52 | 14.52 | 14.52 | 19.52 | 14.52 | 14.52 | 14.52 |
| h = 3 | 13.55 | 13.55 | 13.55 | 13.55 | 13.55 | 13.55 | 13.55 | 17.55 | 13.55 | 13.56 | 13.55 |
| h = 4 | 14.64 | 12.64 | 16.64 | 12.64 | 14.64 | 12.64 | 12.63 | 34.64 | 12.64 | 12.64 | 12.64 |
| h = 6 | 14.80 | 12.80 | 39.80 | 12.80 | 14.80 | 14.80 | 12.80 | 17.80 | 12.80 | 14.80 | 14.80 |

Status: numerical, design seeds (0 to 9), one learning rate (selected for the head alone by the evaluator on
seeds 0 and 1). On w8a every seed of h = 2 and h = 3 is below the target 20.68; h = 4 and h = 6 have one seed
each above 34. The gap at the switch is 8.4e-3 to 1.1e-2 at h = 2 and 3.2e-3 to 4.9e-3 at h = 3: the Newton
tail starts well before 1e-3. The two seeds where the head alone needs 39 and 45 (seeds 2 and 8) are ordinary
for the switch at h = 2 and 3 (at h = 6, seed 2 costs 39.80).

**Registered procedure, `hyb_switch`, own copy** (`python3 adam/bench/drive.py submit --stage A --methods
hyb_switch --only ... --cores 12`, then `dev_score.py --methods hyb_switch`; ten-seed medians, 10/10 seeds):

| dataset | target | hyb_switch | passes + matrix | selected (lr, hswitch) | loop s | `adam_curv_psi` by the evaluator |
|---|---|---|---|---|---|---|
| w8a | 20.68 | **15.69** [15.68, 15.69] | 8.26 + 7.43 | (0.021, 1.26) | 6.54 | 20.78 |
| codrna | 4.50 | 2.72 [2.719, 2.72] | 2.5 + 0.22 | (0.042, 5.04) | 0.19 | 2.72 |
| protein | 32.75 | 13.23 [13.22, 14.28] | 10.1 + 3.28 | (0.0149, 20.2) | 2.67 | 13.22 |
| phishing | 12.54 | 9.99 [9.98, 11.99] | 5.51 + 5.49 | (0.8, 0.5) | 0.07 | 7.37 |

Better than the published best on the four datasets run. On w8a the registered scan (4 coarse learning rates,
`hswitch` 2, 8, 32, one extension, one refinement; selection on passes) took (0.021, 1.26) and gives 15.69, where
the pair of the diagnostic (0.0459, 3), which is not on that grid, gives 13.55 on the seeds 0 to 9: the scan of a
two-hyperparameter method leaves about two units on the table here. On phishing the selection on passes alone
costs 2.6 against the head alone (still below the target). Not run
in the own copy: mushrooms, seismic, connect4, ijcnn1, sensorless, MNIST (account cap; one retry, refused);
shuttle was running when the note was closed. **Open:** whether the coarser learning-rate scan of a
two-hyperparameter method (4 coarse values instead of 8) and the passes-only selection keep the head's figures
on mushrooms, seismic, connect4 and shuttle; the evaluator's cells for `hyb_switch` will say.

## 3. Floors: what a second-order tail with full gradients costs from a gap of 1e-3

Script `work/tail_floor.py` (outputs `hybrid-tail.txt`, `hybrid-tail-safe.txt`). Start points at a relative gap
of 1e-3 exactly (bisection with uncounted objective values): "path" = on the segment between the two iterates of
exact Newton from W = 0 that bracket 1e-3; "rand0", "rand1" = `W* + t H*^{-1/2} xi`, an error isotropic in the
Newton metric at the reference solution. A stochastic head does not end at either kind of point: these are
three points per dataset, not a distribution (open).

**Unit steps, no safeguard** (`W <- W - (H + lam I)^{-1} grad F(W)`; each iteration charges one pass and the
matrix passes of its Hessian; the cost is the one at the first iterate below 1e-6, so the last gradient is not
charged). T = iterations with the exact Hessian (path, rand0, rand1). Sampled columns: range over the three
starts and three seeds of the row sample.

| dataset | T (exact Hessian) | sum, exact Hessian | sum, phi = 0.25 | sum, phi = 0.0625 | sum, one sampled Hessian (phi = 0.25) kept |
|---|---|---|---|---|---|
| codrna | 2, 1, 2 | 4, 2, 4 | 1.25 to 2.5 | 2.12 | 1.25 to 2.25 |
| ijcnn1 | 2, 1, 1 | 4, 2, 2 | 1.25 to 2.5 | 2.12 | 1.25 to 2.25 |
| phishing | 4, 2, 1 | 8, 4, 2 | 2.5 to 5.0 | 3.19 to 15.9, 3 failures of 9 | 2.25 to 19.25, 2 failures |
| mushrooms | 4, 5, 5 | 8, 10, 10 | 5.0 to 6.25 | 4.25 to 9.55 | 22 to 23 (path), fails (rand) |
| seismic (K = 3) | 2, 2, 2 | 8, 8, 8 | 3.75 (phi = 1: 4.0) | 6.38 to 21.25 | 3.25 to 6.25 |
| connect4 (K = 3) | 2, 1, 1 | 8, 4, 4 | 2.5 to 3.75 (phi = 1: 2.0 to 4.0) | 3.19 to 5.31, 1 failure | 2.25 to 3.25 |
| protein (K = 3) | 5, 1, 1 | 20, 4, 4 | fails (also phi = 1) | fails | fails |
| w8a | 4, 4, 6 | 8, 8, 12 | 8.75 to 22.5, 3 failures of 9 | fails | fails |
| shuttle (K = 7) | fails | fails | fails | fails | fails |
| sensorless (K = 11) | fails (rand; no path start) | fails | fails | fails | fails |

"fails" = no iterate below 1e-6 in 30 iterations, or divergence.

**With the safeguard of `hyb_grow2`** (the engine started at the same points, no growth; it verifies its first
step, so the same Newton iteration costs one pass more than in the table above; three seeds of the row sample):
codrna and ijcnn1 2.25 to 2.5; phishing 2.5 to 5.0; mushrooms 5.0 to 7.5; seismic 2.5 to 3.75; connect4 2.5;
shuttle, phi = 0.25: 9.25 (path), 25.25 to 26.5 (rand0), 27.25 to 38.26 (rand1) without memory and 14.25, 26.25
to 27.5, 23.0 to 24.5 with `hmem = 0.5`; exact Hessian on shuttle: 8 passes + 105 matrix passes (path), 21 to 24
passes + 210 (rand).

| dataset | start | phi = 0.25 | phi = 1 | exact Hessian |
|---|---|---|---|---|
| w8a (K = 2) | path | 8.75, 9.75, 9.50 | 4 + 4 = 8 | 4 + 4 = 8 |
| w8a | rand0 | 10.75, 14.00, 9.50 | 7 + 5 = 12 | 7 + 5 = 12 |
| w8a | rand1 | 14.50, 14.50, 11.00 | 6 + 6 = 12 | 6 + 6 = 12 |
| protein (K = 3) | path | 13.27, 28.25, 12.76 | 17.99, 21.97, 18.00 | 5 + 15 = 20 |
| protein | rand0 | 33.52, 26.24, 33.50 | 17.01, 20.98, 20.99 | 2 + 3 = 5 |
| protein | rand1 | 24.76, 25.75, 29.01 | 23.00, 19.98, 24.99 | 2 + 3 = 5 |
| sensorless (K = 11) | rand0 | 67.78, 76.30, 60.79 | 74.89, 128.84, 89.93 | 79 + 1595 |
| sensorless | rand1 | 71.54, 70.54, 65.79 | 97.92, 104.90, 101.89 | 62 + 1045 |

(Three seeds of the row sample per cell; no memory. With `hmem = 0.5`: w8a 8.75 to 14.75 at phi = 0.25 and 14 to
22 with the exact Hessian, protein 11.27 to 33.50, sensorless 64.03 to 85.79: the memory does not help a tail.)
On protein the sampled Hessian is what costs: from the two random starts the exact Hessian needs 2 iterations
and a quarter of the rows needs 23 to 31. On sensorless the exact Hessian needs 60 to 80 iterations from 1e-3:
Newton's method is far outside its quadratic basin there, whatever the Hessian sample.

**How to read it.** A method whose total is T_head (cost to 1e-3) + tail cannot have a second-order tail with
full gradients below the "phi = 0.25" column. The best totals of the scoreboard at 22:38 were codrna 2.56, ijcnn1
2.58, phishing 7.08, seismic 4.69, connect4 4.58, mushrooms 4.01, shuttle 14.76: on codrna and ijcnn1 the tail
alone (1.25 to 2.5) is half to all of the best total, so those totals are near what any second-order method can
do; on mushrooms the best total (4.0, `tad_floor`) is BELOW the deterministic tail alone (5 to 6.25): a stochastic
method beats every full-gradient Newton tail there; on shuttle the deterministic tail costs 9 to 38 and the best
total is 14.8: same conclusion. On phishing, seismic and connect4 a switch to full-gradient Newton steps at 1e-3
would cost 2.5 to 5, 3.75 and 2.5 to 3.75: Section 2.5 compares with what the table methods spend between 1e-3 and
1e-6 (4.0, 2.0 and 2.4), and Section 2.6 runs the switch.

**The floors in one line per dataset** (passes + matrix passes from a gap of 1e-3 to 1e-6, full gradients, the
cheaper of the sampled and the exact Hessian, safeguarded; the best stochastic tail of Section 2.5 in brackets):
codrna 2.25 to 2.5 [1.0]; ijcnn1 2.25 to 2.5 [1.0]; phishing 2.5 to 5.0 [4.0]; mushrooms 5.0 to 7.5 [2.5];
seismic 2.5 to 3.75 [2.0]; connect4 2.5 [2.4]; protein 5 (random starts, exact Hessian) to 12.8 and up to 28
(path start, sampled Hessian) [4.4]; w8a 8 to 12 [13.5]; shuttle 9.25 to 38 [7.9]; sensorless 61 to 76 [60.6];
rcv1, realsim, MNIST: not measured. A deterministic tail is clearly below the best stochastic tail on w8a only;
on phishing the ranges overlap and the switch of Section 2.6 gains nothing (7.67 to 7.76 against 7.37).

## 4. What failed, with figures

- Growing sample on connect4 (m0frac <= 1/16), w8a, protein, shuttle, sensorless: Section 2.2, first table.
- Diagonal rescaling of the sampled blocks: worse on 4 of 5 datasets (Section 2.2).
- A fixed Hessian memory everywhere: +60 to +100 % on the easy datasets (Section 2.2).
- Memory level that returns at once (version 3): one wasted pass at every second iteration on shuttle.
- Hold that doubles, applied during the growth too (version 4): phishing 7.7 -> 14 to 20.
- Tuned `phi`: pushed to the exact Hessian by a selection on passes alone (Section 2.4).
- Conjugate gradients on a row-sampled Hessian for sparse data: 23 to 39 passes (targets 9 and 8).
- sensorless: nothing reaches; the exact Hessian costs 55 matrix passes there and Newton's method itself is not
  in its basin at 1e-3 (Section 3).
- A Newton tail after `adam_curv_psi` on phishing, protein, mushrooms, seismic, connect4, shuttle: Section 2.6
  (protein 16.5 to 40 against 13.2; mushrooms 12.8 to 27 against 9.5 to 10).
- A sampled Hessian (phi = 0.25) in the tail on w8a: 14.4 to 43 against 12.5 to 14.6 with the exact one (h = 2 to
  4, seeds 0 and 1).
- `hyb_grow2` on w8a (21 against 20.68) and its seed-to-seed spread where a growing sample is selected.

## 5. Not checked

- No run at lam = 1e-2/n, no figure at 1e-9 beyond what the tables print, no timing by `run.py time`.
- The published sub-sampled Newton papers were not opened tonight by this lineage (the base_published lineage
  read them); no formula is quoted from them here.
- No test of the two honesty switches of A5.1: the method is not strict and has no Adam switch setting.
- The floors use three start points per dataset; a stochastic head ends elsewhere.
- The growth factor (2), the smallest sample, the rule lam_j = lam n/m_j (rho = 1; rho = 0 was run only on the
  sparse arm) and the equal/mass split were not varied.
- Memory on MNIST: three matrices of 7840 x 7840 per process (1.5 GB); the registered procedure with 16 workers
  was not tried in the private copy. No ten-seed figure on MNIST or sensorless in the own copy (account cap).
- `hyb_switch`: own ten-seed figures on four datasets only; no figure of the evaluator; the rule for the tail's
  phi (1 for K = 2) rests on w8a alone; no K = 2 dataset other than w8a has a long stochastic tail in the table,
  so the switch is confirmed on ONE dataset.
- The switch diagnostic used one learning rate per dataset and fixed pass counts; no free signal for the switch
  time was designed (the task's "until a free signal": not done).
- Hybrid (ii) of the task (an inexact-Newton or proximal-point outer loop with a table-fed inner loop in the
  Hessian metric) was not built: the lineage spent the night on (iii) and, late, on (i).

## 6. Next steps for the lineage

1. Read the evaluator's cells of `hyb_switch` (submission 1223-231834): the count of `adam_curv_psi` plus w8a if
   mushrooms, seismic, connect4 and shuttle keep the head's figures under the coarser scan.
2. Replace the tuned `hswitch` by a free signal, so that the learning rate keeps the eight-value scan of a
   one-hyperparameter method and the selection on passes cannot pick a costly switch (phishing 9.99 against
   7.37). Candidate signal (not tested): switch when the head's own decrease per pass, read on the table
   gradient, predicts more passes to the target than the Newton tail's floor of Section 3; only for K = 2.
3. Put the same tail behind `tad_floor` (18.0 on w8a, 4.75 to 1e-3) and `table_adam_fisher`.
4. `hyb_grow2`: make the choice of `m0frac` robust to the seed (a growing sample that falls back to all the rows
   after two rejected stages), then rerun shuttle, phishing, connect4, mushrooms.
