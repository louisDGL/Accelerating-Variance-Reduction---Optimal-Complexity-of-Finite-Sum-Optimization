# Second round, lineage freecurv: curvature at zero matrix passes (secant statistics, Anderson acceleration, SLBFGS)

Written on 23 Dec 2026 from 22:38, as the work went (round 1 of the lineage). Every figure on the stage A datasets
is a **development result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic,
open, refuted. Kinds of figures: "one run", "seeds below 10" (design runs), "ten-seed median of the registered
procedure" (mine or the evaluator's: said each time).

## 0. Overview

**Task.** Curvature at zero matrix passes: what a table-fed method sees for free (its iterates, its table
corrections, its steps), used (i) as a secant-fed second moment inside Adam, (ii) as Anderson acceleration; plus a
faithful SLBFGS as a published method to beat. Round 1 of the lineage, 22:38 to about 00:45.

**What the lineage found, in one paragraph.** Neither free source of curvature lowers a figure of the leading
methods at `lam = 1/n`. (1) The acceleration wrapper works where a method has a slow LINEAR tail and nowhere
else: on the diagonal method `adam_visit` it turns two failures into reaches (w8a: 48.5 passes, 10 seeds of 10,
the evaluator's figure; protein: 44 to 48 passes on seeds 0 and 1, mine) and brings the gap 1e-9 within reach on
phishing, seismic, connect4 and mushrooms (the evaluator: 31, 16, 25 and 37.5 passes, 10/10, where `adam_visit`
reaches on 0 or 1 seed of 10), without touching the datasets where the method is fast; but it never gets below a
target that the base method misses, and on the leading method of the scoreboard (`ms_adam_one_v2`, 13 of 13) it
is inert at `lam = 1/n` (identical runs on 11 datasets of 13, slightly worse on w8a and mushrooms). (2) The
secant-fed matrix second moment is a valid second moment (stable, convergent, 4.5 passes on codrna) and is not
competitive: it is a fourth-moment statistic of the features, slow to start and blind off the trajectory.
(3) SLBFGS, implemented from the paper, is better than the best published method on 0 datasets (the evaluator,
12 datasets) and lowers no target.

**Best method of the lineage: `fc_visit_aa`, label broad** (`adam_visit` + the wrapper). Evaluator's count at
23:28 with 12 of 13 datasets run (protein pending): **better on 7** (phishing 11, ijcnn1 4, seismic 5, connect4
5.5, rcv1 6.5, realsim 5.5, mnist 12.5); at 1e-9: 6; default track: 5; reached: 10. For comparison `adam_visit`
(strict) on the same scoreboard: 7, 5, 4, reached 9. It is NOT a candidate for the final method: the leaders are
at 13 of 13.

**Ingredients others can take (details in Section 6).**
1. `_fc_accel.GradAnderson` (4 lines in any loop): Anderson acceleration on per-pass averages of (iterate, step),
   with a trigger that leaves a fast method alone. Use it for tails: gap 1e-9, `lam = 1e-2/n`, a diagonal branch
   on an ill-conditioned dense dataset. Three facts that cost me a round each: feed the STEP, not the gradient;
   average over a whole pass, not a quarter; KEEP the history across jumps (no restart).
2. `fc_slbfgs.py`: the published SLBFGS, measured; it is a method beaten everywhere.
3. The secant statistic `S_t = (|B|/2)(y_t - y_{t-1})(y_t - y_{t-1})^T` normalised by an average of `<y_t, s_t>`
   (`second = "secmat"`, `_center = "diff"` in `_fc_sec.py`): free, strict in form, not competitive as built.
4. A negative fact worth keeping: on sparse data a secant-fed DIAGONAL adds nothing to the free exact diagonal of
   the Hessian that `_tas.py` already has (derived, Section 2, item 4).

**What failed.** The wrapper fed with raw gradients, with quarter-pass windows, with restarts, with a small cap
on the coefficients, or without the trigger (it then costs half a pass to one pass on every fast dataset);
the wrapper on shuttle and sensorless (no gain) and on mushrooms at 1e-6 (22 against 17.5, though 10 seeds of 10
instead of 8); the secant matrix in six versions; an L-BFGS two-loop on the first moment was NOT built (reason in
Section 2, item 2, and the wrapper is its multisecant equivalent on the same pairs).

**At `lam = 1e-2/n`** (Section 6.7): the wrapper matters more there, with gains and losses; read the table before
adopting it.

## 1. Where the files are

In the private copy of freecurv, folder `adam/bench/methods/`; copies kept under `adam/dev2/freecurv/`:

- `_fc_accel.py`: helper, class `GradAnderson` (acceleration wrapper, no data access).
- `_fc_sec.py`: engine. The loop and the switches of `_tas.py` (agent design_adam_sparse) copied so that the file
  stands alone, plus two additions: `second = "secmat"` (secant-fed matrix second moment) and `accel`.
- `fc_visit.py`: control arm, the configuration of `adam_visit` through `_fc_sec.py` (strict; it is `adam_visit`).
- `fc_visit_aa.py`: `adam_visit` + `GradAnderson` (label broad).
- `fc_secmat.py`: Adam with the secant-fed matrix second moment (label strict with qualifications, Section 3).
- `fc_slbfgs.py`: SLBFGS of Moritz, Nishihara and Jordan (label published).
- Scripts: `check_fc.py` (rule 1a), `explore.py` (design runs on seeds below 10; one line per run).

## 2. What a table-fed method sees for free (derived)

Setting: a table `T` of the `n x K` residuals, batches from a fresh permutation per pass. At update `t` the
estimator computes, for its batch `B_t`, the table correction
`y_t = (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T`. No other data access is needed for what follows.

1. `y_t` is a secant observation. `T_i` was stored at an earlier iterate `W_{t_i}`, so to first order
   `y_t = (1/|B_t|) sum_{i in B_t} H_i (W_t - W_{t_i})`, with `H_i` the Hessian of the loss of row `i`. Under
   reshuffling the rows of `B_t` were stored at positions spread over the previous pass, so their centroid is the
   mean iterate of the previous pass `Wc` up to `O(1/sqrt|B|)`: `y_t ~ H_{B_t} s_t`, `s_t = W_t - Wc`. No memory per
   row is needed. (When the table was filled at `W_0`, `Wc = W_0` during the first pass.)
2. What the pairs span. Within a pass `s_t` moves slowly: it is the displacement over about one pass. The mean
   parts `H s_t` of the pairs of one pass are therefore nearly collinear: averaged over a window they give ONE
   direction of curvature per window, along the trajectory. A quasi-Newton metric built from the mean parts
   (L-BFGS, block BFGS) learns the curvature along the path only, about one direction per pass: with targets of 5
   to 15 passes this is a handful of pairs (heuristic; it is why this round did not build the two-loop first).
3. The NOISE of the pairs is richer than their mean. Over the draw of the batch,
   `Cov(y_t) = (1/|B|) Cov_i(H_i s_t)`. For softmax regression `H_i s` is `x_i` times a class-curvature factor
   times `x_i^T s`, so `|B| Cov(y_t) / (s^T H s)` is a Hessian whose rows are reweighted by their share of the
   secant energy: full rank, off-diagonal structure included, in the units of the Hessian, not vanishing at the
   solution. This is the secant statistic that fits Adam's second recurrence (Section 3).
4. The diagonal case gives nothing new: the exact diagonal of the Hessian of a batch is already free in the
   harness (squared back-projection of `p o (1 - p)`, switch `second = "curv"` of `_tas.py`), and the diagonal of
   the secant statistic is a reweighted version of it. On sparse data, where no matrix can be stored, a
   secant-fed DIAGONAL second moment therefore cannot beat what `adam_visit` already tried (its note, Section 5:
   `curv` 6.5 to 7.5 passes on rcv1 against 6.5 for `fisher`). Not run by this lineage (derived, not measured).
5. Window averages `(Wbar_j, gbar_j)` of the iterates and of the estimates `g_t` are samples of the gradient field:
   for a quadratic `E[gbar_j] = grad F(Wbar_j)` whatever the path. This feeds the acceleration wrapper (Section 4).

## 3. The secant-fed second moment (`second = "secmat"`, method `fc_secmat`)

Recurrences (engine docstring has the same text):

    S_t = |B_t| vec(y_t) vec(y_t)^T                       rank one per update
    V_t = beta2 V_{t-1} + (1 - beta2) S_t                 Adam's second recurrence, matrix shape
    mu_t = beta2 mu_{t-1} + (1 - beta2) y_t               auxiliary: mean of y
    sigma_t = beta2 sigma_{t-1} + (1 - beta2) <y_t, s_t>  auxiliary: secant energy (a scalar)
    C_t = V^_t - b mu^_t mu^_t^T                          centred: removes the rank-one part H s s^T H
    P(V_t) = (C_t / sigma^_t + (lam + delta_t) I)^{-1},   delta_t = eps_rel tr(C_t/sigma^_t) / min(D, k_t)

`k_t = min(secant updates so far, 1/(1 - beta2))`: while the average is rank deficient the damping is the trace
spread over the directions it can hold. Shape: one `K d x K d` matrix when `K d <= 1300`, else one `d x d` block
per class. `beta2 = 1 - b/(2n)` (a memory of two passes). The inverse is refreshed 8 times per pass.
Charge: none beyond the gradients of the estimator. The statistic is the outer product of a vector the estimator
has already computed; no row of the data is read for it. (A per-sample version, `sum_i (dr_i)^2 x_i x_i^T` on the
batch, would be a weighted Gram matrix and would be charged `|B|/n` matrix passes: not used.)

Label: strict in the sense of A5.1 with these qualifications, to be judged by the auditor: `S_t` is not the square
of `g_t`; `V` is a matrix and enters with exponent one; two auxiliary averages (`mu`, `sigma`) with the same
`beta2` centre and normalise it; constant step. Rule 1a: `_fc_sec.PLAIN` gives the iterates of `adam.py` to the
last bit (Section 6).

## 4. The acceleration wrapper (`_fc_accel.GradAnderson`, method `fc_visit_aa`)

Every `win` pass the wrapper stores the window averages `(Wbar_j, gbar_j)` and, from `start` passes on, solves

    c = argmin_{1^T c = 1} | sum_j c_j gbar_j |^2 + reg (tr(G^T G)/M) |c|^2        over the last M windows

then ADDS `Delta = sum_j c_j (Wbar_j - Wbar_M)` to the present iterate. The jump is skipped when `sum |c_j| > cmax`.
The history is kept across jumps (the pairs stay valid samples of the gradient field). Source of the least-squares
form: Scieur, d'Aspremont and Bach, arXiv:1606.04133v1, Algorithm 1 (page 6: `c* = argmin_{c^T 1 = 1} |R c|`, output
`sum_i c*_i x_i`) and Proposition 2.4, eq. (15) (page 7: `c* = (R^T R)^{-1} 1 / (1^T (R^T R)^{-1} 1)`), read on the
rendered pages; their residuals are `x_{i+1} - x_i`, mine are window-averaged gradient estimates (for a gradient
step the two coincide up to the step). Their regularised form (Section 3.2 of the paper) was NOT read by me on a
rendered page: the `reg` term above is my own writing of a ridge on `c`, not a quoted formula.
Differences from the paper, all mine: gradient samples instead of fixed-point residuals; window averages;
the displacement is added to the present iterate; online (the base method continues from the moved iterate).

Label of `fc_visit_aa`: broad. It keeps the three recurrences of `adam_visit` between jumps; the jump is not of the
form `eta P(V) m`.

## 5. SLBFGS (`fc_slbfgs`, label published)

Source read on the rendered pages of arXiv:1508.02087: Algorithm 1 and eq. (4) (page 3), settings of Section 6
(page 6: `b` 20 or 100, `b_H` = 10b or 20b, `L = 10`, `M = 10`, `m = N/b`, constant step by grid search).
Choices where the source is silent or where I depart from it (all in the docstring of the file):
`b_H = 10 b`; a global counter for "t = 0 mod L"; first pair at the second correction (`u_0` undefined);
**option I (last inner iterate) instead of line 18 (random inner iterate)**, the switch `_option = "II"` gives
line 18; costs as the roster charges SVRG (`n` per epoch, `2b` per step) plus `b_H` per Hessian-vector product:
4 passes per epoch. One tuned hyperparameter (`eta`), centre and default `sqrt(min(1, 1/L_mean))` (my choice).

## 6. Evidence

All runs below are design runs on seeds 0 and 1 (never a reporting seed), made on the cluster with
`python3 work/explore.py <spec file> --passes P [--seeds 0]` from the root of the private copy (script and spec
files kept under `adam/dev2/freecurv/`); stop at a gap of 1e-6; "x@60" = final gap x after 60 passes. Kind: one or
two runs per configuration. Status of every figure: numerical, development.

### 6.1 Rule 1a (the label strict of the engine)

`python3 work/check_fc.py mushrooms` (23 Dec, 22:48 and again 22:52 after the engine changed): `_fc_sec.PLAIN`
against `adam.py`, seed 3, 600 updates, `lr = 0.02`: max |W - W_ref| = 0 (max |W_ref| = 0.652), same gradients
charged (76800), 17 checkpoints, max |gap - gap_ref| = 0. `fc_visit.py` against `adam_visit.py` (engine `_tas.py`),
`(lr, eps_rel) = (0.4, 1)`: max |W - W_ref| = 0. Only mushrooms was checked; the engine was changed again after
22:52 (the secant branch only): the check must be re-run on the final file (see the end of the note).

### 6.2 SLBFGS, seed 0, 60 passes (`work/s1_slbfgs.txt`)

| dataset | target | best eta of {0.003, 0.01, 0.03, 0.1, 0.3, 1} | passes to 1e-6 (option I) | option II, same eta |
|---|---|---|---|---|
| mushrooms | 18.5 | 0.01 | not reached (4.4e-6 at 59 passes) | (0.03: diverged) |
| phishing | 17.0 | 0.03 | 35.0 | 42.0 |
| rcv1 | 9.0 | 0.03 | 20.9 | 26.0 |
| ijcnn1 | 5.5 | 0.01 | 11.0 | 14.0 (eta 0.03 and 0.1) |

eta = 0.1 diverges on mushrooms and phishing, 0.3 on all four; the first centre (0.13 to 1) diverged on all four.
Option I (last inner iterate) is the stronger reading on the three datasets where both reach: it is the one
submitted. On these four datasets, one seed, SLBFGS is 2 to 2.3 times above the target: it should not lower any
target (to be confirmed by the evaluator: submission 1223-225246_freecurv_fc_slbfgs).

### 6.3 Acceleration wrapper on `adam_visit`

Round 1 (`work/s1_accel.txt`; residual = the raw table gradient estimate; a jump every window; at the
configuration that the evaluator's tuning selected for `adam_visit`; seeds 0 and 1; 60 passes).
Control `fc_visit` -> with the wrapper (win 0.25, mem 6, reg 1e-3):
protein 5.9e-5@60 -> 6.8e-4 and 1.1e-3 (worse); w8a 1.8e-5@60 -> 1.7e-6 and 1.8e-6 (better);
phishing 9.0/9.0 passes -> 12/10; mushrooms 18/17 -> 29/26; rcv1 6.5/6.5 -> 6.5/6.5; shuttle 7.8e-4 -> 2.2e-3;
sensorless 1.7e-3 -> 5.4e-3; seismic 5.0/5.0 -> 5.0/5.5; connect4 4.5/5.5 -> 6.5/6.5; realsim 5.5/5.5 -> 6.0/6.0.
Variants win 0.5 / 0.125, reg 1e-2 / 1e-5, mem 12: none changes the picture.

Round 2 (`work/s2_accel.txt`; residual = the STEP of the method; variants restart, guard). Same configurations.
protein 5.9e-5 -> 7.1e-5 to 9.5e-5 with restart and/or guard (5.6e-4 without); w8a 1.8e-5 -> 3.3e-6 to 1.5e-5;
phishing 9/9 -> 8 to 17; mushrooms 18/17 -> one seed of two leaves 1e-6 unreached in most variants; rcv1 6.5/6.5
-> 6.5/6.5 (6.5/6.0 with mem 4, restart, guard); shuttle and sensorless: unchanged within the seed spread;
seismic 5.0/5.0 -> 5.0/5.5. The guard undoes 40 to 50 % of the jumps on protein, shuttle, sensorless: at the
step size that the tuning selects for the base method, the window-averaged steps carry no usable signal.

Round 3 (`work/s3_accel.txt`; the step size divided by 2, 4, 8; control at the same step). The wrapper needs a
SMOOTHER base method than the tuning of the base method selects:
protein, lr 0.336 (half): control 1.5e-4@60, wrapper (no restart, no guard) 1.5e-6 and 1.8e-6@60 (a factor 90 at
equal step, a factor 35 below the control at its own best step, 5.9e-5); lr 0.168: 2.3e-4 -> 1.9e-5 and 3.1e-5.
w8a, lr 0.0074 (half): control 9.3e-5@60 -> 3.7e-6 and 3.8e-6. phishing, lr 1.9 (half): 52/52 passes -> 28/28
(28/17 with guard), but the control at the full step needs 9. mushrooms: no gain at any step. shuttle,
sensorless: no gain at any step.

Round 4 (`work/s5_accel.txt`, `work/s6_accel.txt`; 100 passes; protein and w8a; wrapper without restart or guard).
With the wrapper `adam_visit` REACHES 1e-6 on the two datasets where it fails 0/10 in the evaluator's cells
(final gaps there after 100 passes: protein 1.7e-5 to 1.9e-5, w8a 5.4e-6 to 6.9e-6):
protein, `(lr, eps_rel) = (0.34, 0.63)`: win 0.25: 66/70 passes; win 0.5: 49/53; win 1.0: 47/44; win 1.5 (mem 4):
46/49. w8a, `(0.0105, 0.1575)`: win 0.25: 90/not reached; win 0.5: 53/55; win 1.0: 50/51. Memory 4, 6, 8: within
the seed spread at win 1.0. mem 3, win 0.125, reg 0.1: lose the gain. Residual = raw gradient instead of the step:
85/78 on protein, 92/84 on w8a (the step is the better residual). All of the 36 configurations per dataset of
`s6_accel.txt` lie between 43 and 58 passes or do not reach: the gain saturates near 45 to 50 passes, ABOVE the
targets (33 and 25). The wrapper makes the diagonal method reach; it does not make it better there.

Round 5 (`work/s7_accel.txt`): the same wrapper at the selected configurations of the fast datasets COSTS half a
pass to one pass (win 0.5): rcv1 6.5/6.5 -> 7.0/6.5; realsim 5.5/5.5 -> 6.5/6.5; seismic 5.0/5.0 -> 5.5/5.5;
ijcnn1 4.0/4.0 -> 4.5/4.5; codrna 4.5/3.5 -> 4.5/6.5; phishing 9/9 -> 13/13; mnist (default configuration) 13/12
-> 12/12. Hence the trigger.

Round 6 (`work/s9_accel.txt`, 100 passes, stop 1e-6; `work/s10_accel9.txt` and `work/s12_accel.txt`, stop 1e-9):
the wrapper with the trigger `slow = 0.8` (a jump only if the window-mean step shrank by less than 0.8 per pass over
the memory), win 1.0, mem 6. Seeds 0 and 1, passes to 1e-6, control -> wrapper:
phishing 9.0/9.0 -> 9.0/9.0; rcv1 6.5/6.5 -> 6.5/6.5; realsim 5.5/5.5 -> 5.5/5.5; seismic 5.0/5.0 -> 5.0/5.0;
connect4 4.5/5.5 -> 4.5/5.5; codrna 4.5/3.5 -> 4.5/3.5; ijcnn1 4.0/4.0 -> 4.0/4.0; mnist (default) 13/12 -> 13/12
(identical runs: no jump before the target); protein fails -> 48/44; w8a fails -> 53/53;
shuttle: 1.1e-3@100 against 2.1e-4 to 6.5e-4@100 for the control in the evaluator's cells (another configuration
selection, ten other seeds: not a like-for-like comparison; at equal configuration and 60 passes the wrapper is
level or up to 2.5 times worse, round 5); sensorless 2.2e-3 to 2.6e-3@100, the control 6.8e-4 to 2.3e-3@100 in the
evaluator's cells: no gain on either; mushrooms 18/17 -> 28/not reached (worse: the base method does not contract
there, it leaves 1e-6 after reaching it, and the trigger reads that as slow).
Passes to 1e-9 (60 or 70 passes allowed), control -> wrapper:
phishing not reached (9.1e-9 and 4.4e-9@60) -> 30/30; seismic not reached (2.2e-8, 2.5e-9@60) -> 15/17;
connect4 not reached (9e-8@60) -> 25/37; codrna 7/7 -> 7/7; ijcnn1 7/7 -> 7/7; rcv1 10/10 -> 10/10;
mushrooms: neither. With `restart = True` the gain disappears (protein 6.1e-5@70, connect4 9e-8@70): THE HISTORY
MUST BE KEPT ACROSS JUMPS. `cmax = 5`: gain lost. `guard = True`: the same figures within one pass on phishing,
seismic, protein (44/45), w8a (53/53), connect4 (25/40): kept as a free safety net, not as a source of gain.
Thresholds 0.7 and 0.9: same figures on the 13 datasets up to two passes on protein and w8a.

Reading (heuristic). (a) Anderson acceleration needs residuals whose slow components are above the noise: per-pass
averages of the steps of a table-fed method qualify, quarter-pass averages do not, and the raw gradient is worse
than the step because its norm is dominated by the fast directions. (b) The history must be kept across jumps:
the pairs (mean iterate, mean step) remain valid samples of the step field wherever the iterate was moved.
(c) It only helps a method that contracts linearly and slowly: a method whose step grows near the solution
(mushrooms) or that is far from its linear regime within the budget (shuttle, sensorless) gets nothing.

Submitted to the evaluator at 23:13 as `fc_visit_aa` (label broad): id 1223-231301_freecurv_fc_visit_aa.
Rule 1a re-run on the final engine at 23:12 (`python3 work/check_fc.py mushrooms rcv1`): the four differences are 0.

### 6.4 The secant-fed matrix second moment (`fc_secmat`), seed 0, 40 passes

History of the versions, because the first two were wrong:
1. Damping `eps_rel tr / (number of directions held)`, inverse built at the first secant update
   (`work/s1_secmat.txt`): 61 runs of 63 diverged within 1.5 passes. Cause found afterwards: the centred second
   moment of ONE sample is zero, so the first inverse was `I/lam` (a step `n` times the gradient).
2. Damping `eps_rel tr`, same first inverse (`work/s2_secmat.txt`, log of job secmat2): everything diverged.
3. No inverse before 8 secant updates (`KMIN`), damping `eps_rel tr` (`work/s2_secmat.txt`, log secmat3): stable on
   every dataset and SLOW: codrna 29 passes (target 4.5), phishing 5.6e-5@40, mushrooms 1.3e-4@40, shuttle
   4.0e-3@40, sensorless 1.1e-2@40. The best ratio lr/eps_rel was the largest tried.
4. Centring by differences of consecutive corrections, `S_t = (|B|/2)(y_t - y_{t-1})(y_t - y_{t-1})^T`
   (`_center = "diff"`, no auxiliary mean; `work/s4_secmat.txt`): codrna 4.5 passes (ties the target; this
   includes the pass that fills the table) at `(lr, eps_rel) = (0.3, 1e-3)`; shuttle 3.7e-5@40; phishing
   1.8e-5@40; protein 2.6e-4@40; sensorless 1.7e-2@40; w8a 2.6e-3@40; mushrooms 2.6e-3@40. Divergence within two
   passes when `eps_rel <= 1e-3` on protein, sensorless, w8a, and for 7 to 10 of 18 configurations on phishing,
   mushrooms, shuttle. The mean-centred form is worse on every dataset but mushrooms.
5. Memory of 5 or 15 passes instead of 2 (`work/s8_secmat.txt`): shuttle 5.9e-6@40, phishing reaches 1e-6 at 28
   passes (target 17; `adam_visit` 9), codrna 4.5, mushrooms 3.9e-3@40. 1e-3 is reached only after 20 to 25
   passes on shuttle and phishing: the early phase is the slow one.
6. Exponent 0.75 or 0.5 on the matrix (`work/s11_secmat.txt`): shuttle 3.5e-6@40 (0.75), phishing 36 passes
   (0.75) or 2.1e-6@40 (0.5), mushrooms 8.0e-6@40 (0.75). No dataset reaches below its target.

Verdict (numerical, one seed): the secant-fed matrix second moment is a valid second moment (stable with a damping
at 0.3 to 3 % of its trace, converging, exact on the easy low-dimensional codrna) and it is NOT competitive: on no
dataset is it below the target, and it is slower than the diagonal `adam_visit` on phishing and mushrooms. It
beats the diagonal method only on shuttle (3.5e-6 to 5.9e-6@40 against 7e-4@60), where both fail. `fc_secmat` was
NOT submitted to the evaluator (its tuning on sensorless and protein would cost about an hour of cluster for a
count that these runs put at 0). Reasons (heuristic, not tested one by one): (i) the statistic weights each row by
its own secant energy `c_i (x_i^T s)^2`: it is a FOURTH-moment statistic of the features normalised by a second
moment, so with heavy-tailed rows it overestimates the curvature everywhere (small steps, slow start) while
missing the rows orthogonal to the trajectory (hence the trace-level damping, which caps the gain at a
deflation of the top of the spectrum); (ii) rank: one rank-one term per update, 139 updates per pass on protein
for 1068 dimensions; (iii) during the first pass the secants start at `W_0` and are long.

### 6.5 SLBFGS as measured by the evaluator (ten-seed medians of the registered procedure, the evaluator's)

Printed at 23:23 by `python3 adam/tools/dev_score.py --methods fc_slbfgs` in the evaluator's tree (12 of 13
datasets done then; mnist not yet). Passes to 1e-6 (no matrix pass; the Hessian-vector products are in the passes):
mushrooms 38.0 (8/10; target 13.18 after the added baselines), phishing 30.1 (12.54), codrna 13.5 (4.50), shuttle
not reached 0/10, ijcnn1 11.0 (5.50), protein 0/10, w8a 0/10, seismic 29.5 (10.0), connect4 18.0 (6/10; 7.09),
sensorless 0/10, rcv1 19.0 (9.00), realsim 19.0 (8.00). It is better than the best published method on 0 datasets
and lowers no target. Loop seconds (tuning pool, indicative): 0.12 to 0.23 s on the small datasets, 4.7 s on rcv1,
5.2 s on realsim. Its selected step: see the evaluator's cells; the default track (eta = 0.02) gives 11 on ijcnn1,
19 on rcv1, 22 on realsim, 29 on seismic.

### 6.6 The wrapper on the leading method of the scoreboard (`fc_one_aa` = `ms_adam_one_v2` + wrapper)

At 23:17 the scoreboard was led by `ms_adam_one_v2` (merge_strict) and `mf_merge3` (merge_free), both strict, 13 of
13 at 1e-6 and 10 of 13 at 1e-9 (not below the 1e-9 target on w8a 29.4, connect4 10.7, mnist 24.0, while reaching).
`_fc_ms_aa.py` is the engine `_ms_one_v2.py` of merge_strict with three marked insertions (the wrapper);
`fc_one_aa.py` is `ms_adam_one_v2.py` with that engine. Run at the step the evaluator's tuning selected for
`ms_adam_one_v2` on each dataset, seeds 0 and 1, 60 passes, stop at 1e-9 (`work/s14_one.txt`):
on phishing, codrna, ijcnn1, shuttle, protein, seismic, connect4, sensorless, rcv1, realsim, mnist the two methods
give IDENTICAL runs (the trigger never fires: the leading method contracts faster than 0.8 per pass there);
mushrooms seed 1: 1e-9 at 11 passes instead of 10; w8a: 1e-9 at 28/35 passes instead of 27/26 (the trigger fires
and the jumps do not help; with slow 0.9 one seed goes to 52). Verdict (numerical, two seeds): at lam = 1/n the
wrapper gives NOTHING to the leading method: it has no slow linear tail left. `fc_one_aa` was not submitted.
