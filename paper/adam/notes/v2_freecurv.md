# Second round, lineage freecurv: curvature at zero matrix passes (secant statistics, Anderson acceleration, SLBFGS)

Written on 23 Dec 2026 from 22:38, as the work went (round 1 of the lineage). Every figure on the stage A datasets
is a **development result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic,
open, refuted. Kinds of figures: "one run", "seeds below 10" (design runs), "ten-seed median of the registered
procedure" (mine or the evaluator's: said each time).

## 0. Overview

(Being written: see the end of the file for the state when the session stopped.)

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

