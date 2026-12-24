# Lineage sparse_dual (24 Dec 2026): the implicit own-row residual of dual methods inside table-fed Adam

Every figure on the stage A datasets is a **development result** (protocol, A4.2). Status labels: proved, derived,
numerical, heuristic, open, refuted. Kinds of figures: "seeds 0 and 1" (or 0 to 3): design runs, one run per seed;
"ten-seed median, registered procedure": tuning on seeds 0 and 1, then seeds 10 to 19, mine or the evaluator's (said
each time). `gap(p)` = median over the seeds of log10 of the relative gap at the first checkpoint with at least p passes.
Commands are given from the root of the private copy of sparse_dual (scripts in `work/`, engines and method files in
`adam/bench/methods/`); copies of the code: `adam/dev2/sparse_dual/`, printed outputs: `outputs/` there.

## 0. Overview

**Asked.** A strict diagonal shape strictly below the targets on rcv1 (5.5) and realsim (5.5) without losing mnist (14), with one
tuned hyperparameter and a good default; and why the dual methods win on data with unit rows at lam = 1/n.

**Found** (development results; ten-seed medians of the registered procedure, run by me, not yet by the evaluator).
1. Replacing the new table entry `r_i(W_t)` by the residual that holds after the row's own move (closed form, no charge) makes the
   strict table-fed diagonal Adam reach 1e-6 at **5.0** passes on rcv1, **4.501** on realsim and **9** on mnist, 10/10 seeds, tuned and default.
2. This own-row solve is what the dual methods have: with it and without it the same program needs 5.5 and 7.5 passes (Section 5).
3. In the matrix shape it does not improve the best figure but widens the stable range (Section 6).
4. **sd_lean** (strict, one dimensionless hyperparameter c, both shapes) is below the best published method on **12 of 13**
   datasets, tuned and with its default (Section 8). Submitted: sd_gate, sd_gate_all, sd_rho, sd_zero, sd_lean.

**Failed.** Mushrooms (5.754 against 5.5). sd_rho tuned on sensorless (4/10). Exact leverages in place of importance rows. The trace law
on the diagonal shape. The diagonal shape on dense correlated data with d > 4 b (proxies).

**Left.** The evaluator's cells; the matrix shape for dense d > 4 b; few-row datasets; rare slow seeds (sensorless, shuttle, w8a). The defaults
and the constant of the row rule were adjusted on these datasets, so the 12 of 13 is not a claim about fresh data.

## 1. The idea, derived

**The dual step written as a table method (derived).** Take the ridge problem with loss terms `f_i(z_i)`, `z_i = W x_i`,
residuals `r_i = p_i - e_{y_i}`, a table `R_i`, `Gbar = R^T X / n`. A dual method keeps `W = -Gbar/lam` at every step.
On that manifold `Gbar + lam W = 0`, so changing the entries of the batch by `D_i` and restoring the manifold is
`W <- W - (1/(lam n)) sum_B D_i x_i^T`: the table step with preconditioner `I/lam` and row weight `1/n` (SAG's weight).
What the dual method does not do is to take `D_i = r_i(W_t) - R_i`. Its one-dimensional problem gives the `D_i` for which
the new entry is the residual at the logits that hold AFTER the row's own correction:

    R_i + D_i = softmax(z_i - rho_i D_i) - e_{y_i},      rho_i = beta |x_i|^2 / (lam n).

**The same in a preconditioned table method (derived).** In `W <- W - lr P (Gbar + lam W + w_t sum_B D_i x_i^T)`, with
`w_t = (u_t/n)/|B_t|` the visit weight, the step moves the logits of row i by `-rho_i D_i` through its own correction,
with `rho_i = lr w_t x_i^T P x_i`. The implicit entry solves the displayed equation with this `rho_i`. One Newton step
from `D = 0` is the closed form used here:

    D_i = (I + rho_i H_i)^(-1) (r_i(W_t) - R_i),    H_i = diag(p_i) - p_i p_i^T        (diagonal plus rank one).

With `a = 1/(1 + rho p)` (entrywise), `v = r_i - R_i`: `D = a v + rho a p <p, a v> / sum(a p)` (Sherman-Morrison; the
denominator `1 - rho sum a p^2` equals `sum a p > 0` because `sum p = 1`). Properties, immediate from the formula: (i)
`r_i(W_t) = R_i` gives `D_i = 0`: the fixed points of the method and the vanishing of the variance at the solution are
unchanged; (ii) `sum_k D_ik = 0`: the gauge is kept; (iii) `0 <= (I + rho H)^(-1) <= I`: the correction is only shrunk,
along the directions in which the row has curvature; a row with `rho_i H_i` small is untouched.

**The only approximation of the data term: `x_i^T P x_i`.** An exact row-wise value needs one squared forward product per
batch (`(x_i o x_i)^T P_k` for each class). `core.py` has no such primitive: `project` and `residuals` multiply by X, only
`backproject` has `squared=True`; computed with `project` it would be charged. It is not needed. The code uses
`x_i^T P x_i = pbar_t |x_i|^2` with `pbar_t = <S_t, P_t> / mean_i(tr(H_i) |x_i|^2)`, S_t the exact table diagonal of the
curvature: this is the exact curvature-weighted mean over the rows and classes of `x_i^T P x_i`, relative to `|x_i|^2`,
read from quantities the engine already has (no charge).

## 2. First measurement: is the influence of a row on itself large? (numerical; seed 0, one run)

Command: `python3 work/ex.py work/j4.json` (method `msi_half_v2` at its selected lr, the implicit correction computed but
not applied; output `outputs/j4.txt`, where the last four columns are in units of 1e-9). Quantity: `rho_i h_i` for the
rows of the batch, at the weight of the first batch of a pass, `h_i = 1 - |p_i|^2`, passes 1 to 6.

| dataset | lr | median | 90 % quantile | maximum | rho of the median row |
|---|---|---|---|---|---|
| rcv1 | 1.04 | 0.04 to 0.11 | 0.26 to 0.41 | 0.50 to 0.53 | 1.05 |
| realsim | 0.52 | 0.01 to 0.04 | 0.16 to 0.33 | 0.39 to 0.45 | 0.9 |
| mnist | 0.22 | 0.02 to 0.10 | 0.36 to 0.70 | 0.7 to 2.0 | 1.3 |
| mushrooms | 2.07 | about 0 | below 0.01 until pass 5, then up to 0.11 | below 0.01 until pass 3, 0.2 to 2.8 after pass 3.9 | 3.6 to 51 |
| protein | 0.22 | 0.4 to 0.55 | 0.86 to 1.14 | 1.1 to 1.8 | 1.3 |
| the other eight | selected | below 0.1 | 0.03 to 0.26 | mostly 0.1 to 0.7; isolated batches 1 to 3.5 (shuttle, sensorless, connect4) and 2 to 19 (w8a) | 0.07 to 0.6 |

So the idea is alive on the sparse datasets and on mnist: the tuned step of the explicit method stops where the
largest `rho_i h_i` is about one half. On mushrooms the influence is concentrated on a few
rows of the batch, late in the run (the curvature of the others is almost zero): little to expect there.

## 3. The diagonal shape with the implicit residual (seeds 0 and 1, or 0 to 3; one run per seed)

Prototype `_sd_proto.py`: `msi_half_v2`'s diagonal shape (exact curvature diagonal of the table, `V + lam`, exponent 1/2,
visit weights), beta1 = 0.9 unless said; `own` multiplies rho (0: explicit; 1: derived value).

**3.1 Effect at equal lr, and after choosing lr on both sides** (rcv1, realsim: `work/j2.json`,
`outputs/j2.txt`, a rerun, lines with beta1 = 0.9; mnist: `work/j7.json`, `outputs/j7.txt`; seeds 0 and 1). Cell: gap(5) and passes to 1e-6 (rcv1, realsim); passes (mnist).

| | lr | explicit (own 0) | implicit (own 1) |
|---|---|---|---|
| rcv1 | 0.5 | -4.00, no (budget 7) | -4.09, no |
| | 1 | -5.16, 6.0 | -5.79, 5.5 |
| | 2 | -4.63, 7.0 | **-6.42, 5.0** |
| | 4 | -3.93, no | -5.57, 5.5 / 6.0 |
| realsim | 0.25 | -4.22, no | -4.27, no |
| | 0.5 | -5.61, 5.5 | -6.01, 5.0 / 5.5 |
| | 1 | -5.27, 6.0 | **-6.59, 4.5** |
| | 2 | -4.46, no | -5.99, 5.0 / 5.5 |
| mnist | 0.2 | 14 | 14 |
| | 0.4 | no (20 passes) | **9** |
| | 0.8 | no | 13 |

Two effects: at the explicit method's own best lr the implicit one is already better by 0.4 to 0.6 decades at 5 passes on
the sparse data; and it stays stable at the step twice as large, where the explicit one has degraded.

**3.2 Ablations at the best lr** (`work/j3.json`, `outputs/j3.txt`; seeds 0 and 1; rcv1 lr 2 / realsim lr 1; reference gap(5)
= -6.42 / -6.59).

| change | rcv1 gap(5) | realsim gap(5) | reading |
|---|---|---|---|
| factor of rho 0.6 / 0.8 / 1.2 | -6.18 / -6.37 / -6.34 | -6.45 / -6.56 / -6.56 | the derived value 1 is on the plateau: no constant |
| implicit equation solved by up to 8 Newton steps (reference) or by one step in closed form | -6.42 / -6.43 | -6.59 / -6.59 | the closed form is enough |
| the table stores r_i(W_t), the step uses the damped D_i | **-4.66** | **-5.23** | what is applied must be what is stored |
| beta2 = 0 / 0.99 per update instead of 0.5 | -6.42 / -6.42 | -6.59 / -6.58 | beta2 is irrelevant here |
| x_i^T P x_i bounded by |x_i|^2 / sqrt(lam) instead of pbar | -6.38 | -6.54 | the estimate of the leverage is not critical |
| exponent 1/4 / 3/4 | -2.54 / -2.97 | -2.40 / -3.03 | same lr, not re-tuned: not comparable |
| row weight max(1/2, u_t/n) | -6.13 | -6.29 | the visit weight u_t/n is better |
| row weight 1 (SAGA under reshuffling) | -5.16 | -5.36 | idem |

beta1 (`work/j8.json`, seeds 0 to 3, c = 1.5, Section 4; gap(5)): 0.5 / 0.8 / 0.9 give -6.73 / -6.64 / -6.40 on rcv1 (4.5 passes for
0.5 and 0.8, 5.0 for 0.9) and -6.58 / -6.55 / -6.51 on realsim. A smaller beta1 is a little better; Adam's 0.9 is kept.

## 4. The step size without a dimension: c

`c = lr pbar_0 mean|x|^2 / b` is the influence of a row of mean squared norm on its own logits, per unit of its residual,
through the first step of a pass. It uses only quantities the engine already has. Seeds 0 to 3, `work/j11.json`,
`outputs/j11.txt`, grid 0.1 to 2.4, one run per seed: in the matrix shape c = 0.3 is below the target on every dense
dataset except mushrooms, but the margin is thin on w8a, where c = 0.4 already loses one seed of four. In the diagonal
shape c = 1.5 gives lr 1.8 on rcv1, 1.3 on realsim, 0.3 on mnist. **Both values are adjusted on these datasets.**

## 5. Why the dual methods win on data with unit rows at lam = 1/n (for the report)

*Paragraph 1, the mechanism.* On rcv1 and realsim every row has norm one, and lam = 1/n, so `lam n = 1`. Seen as a table
method, a dual coordinate step is `W <- W - (1/(lam n)) sum_B D_i x_i^T`: through its own correction a row moves its own
logits by `rho_i D_i` with `rho_i = beta |x_i|^2/(lam n) = beta`, that is by an amount of order one, whatever n is
(derived). The two datasets have two classes, for which the curvature `H_i` has norm at most 1/2. The residual that a
stochastic gradient method computes, at the logits before the step, is therefore wrong by a factor of order one for the
very row being updated, and no small-step argument hides it at the step size that is needed to be fast. The dual method
does not make this error: its one-dimensional problem returns the residual at the logits that hold after the row's own
move, and that is also what it stores. The effect is one of rows and not of coordinates: it does not call for a better
preconditioner, but for a different new table entry.

*Paragraph 2, the measurement.* We took one program, preconditioner `I/lam`, row weight `1/n`, no momentum, batch 128, and
changed only the new table entry (seeds 0 to 3, one run per seed; every version at its best step size among 1/8, 1/4, 1/2, 1 and
1.5 times the dual step; from 2 on every version diverges, with or without the own-row solve, which is expected since the ridge term
alone multiplies W by 1 - step). With the ordinary residual, 1e-6 is reached at 7.5 passes on both datasets, and the
median relative gap after 5 passes is 10^-4.28 on rcv1 and 10^-4.40 on realsim. With the implicit residual it is reached at 5.5
passes on both, with gaps of 10^-5.96 and 10^-5.82; the safety factor 1.5 of the mini-batch dual method gives the same passes
(10^-5.98 and 10^-5.82), which are the passes of the published dual method. So two passes out of 7.5, or 1.4 to 1.7 decades at 5
passes, come from the own-row solve alone. Put into Adam, with its second moment and the visit weight, the same solve gives
5.0 and 4.5 passes (10^-6.40 and 10^-6.51). In agreement with the mechanism, the explicit table-fed Adam has its best step
where the largest `rho_i h_i` of a batch is about one half (0.50 to 0.53 on rcv1, 0.39 to 0.45 on realsim, one run; Section 2).

Command: `python3 work/ex.py work/j8.json`; output `outputs/j8.txt` ; extension of the step grid: `work/j22.json`, `outputs/j22.txt`.

What this does and does not show. The controlled comparison (status: numerical) shows that without the own-row solve the
same program needs 7.5 passes, more than the 5.5 of the best published method on these two datasets. The mechanism of paragraph 1 is derived for the influence of a row on itself; that the
coupling BETWEEN the rows of a batch stays harmless, because sparse rows are nearly orthogonal, is a **heuristic** reading: it was not
measured. Only two datasets have unit rows here, so "data with unit rows" means these two.

## 6. The implicit residual in the matrix shape: a wider stable range, not a better best figure

`acc_ms_gate` with and without it, seeds 0 to 7, `work/j16.json`, `outputs/j16.txt` (seeds 0 to 3 on a grid of lr: `j9`). Seeds reaching
1e-6 within the budget, explicit -> implicit:

| c | sensorless | w8a | shuttle | phishing | connect4 |
|---|---|---|---|---|---|
| 0.3 | 8 -> 8 | 8 -> 8 | 8 -> 8 | 8 -> 8 | 7 -> 7 |
| 0.6 | 5 -> 8 | 0 -> 7 | 7 -> 8 | 8 -> 8 (about 12 -> 8 passes) | 4 -> 7 |
| 1.2 | 0 -> 7 | 0 -> 0 | 2 -> 8 | 0 -> 8 | 0 -> 3 |

At the best step of each side the figures are close (`j9`). The rare failures of connect4 at c = 0.3 (one seed of eight on
both sides) are not removed.

**Exact leverages do not replace the importance rows (refuted).** `j10`, seeds 0 and 1, `x_i^T P x_i` computed exactly and not
charged (diagnosis only): without importance rows shuttle and sensorless still fail at all six step sizes, and w8a reaches only
at one small step (26 against 15 to 16 passes).

## 7. Rows of a curvature feed, and a step law: sd_lean

`sd_rho` draws max(1024, 8 D) rows per feed, D the side of the estimated matrix. With 4 D rows (`j14`, `j17`, seeds 0 to 7, c = 0.3) the small
datasets gain (mushrooms 11 to 8.4, phishing 7.3 to 5.35, protein 10 to 8.2) but w8a loses 3 seeds of 8 and sensorless
becomes erratic. The law `lr_t = c b / tr(V_t P_t)`, recomputed at each factorization, was first tried with those 4 D rows and
looked like a failure on w8a (`j18`): the two changes were confounded. With `4 (1 + psi) D` rows, psi the dispersion of the
squared row norms (0 for equal norms, near 1 on w8a), both work (`j20`, `j21`, seeds 0 to 7, one run per seed, medians):

| trace law, c | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.04 | 7.73 | 5.40 | 2.55 | 5.68 | 2.56 | 17.57 | 14.23 | 6.23 | 5.07 | 17.75 |
| 0.06 | 7.29 | 5.40 | 3.30 | 5.42 max 32 | 3.06 | 14.14 | 12.07 | 5.20 | 5.06 | 15.49 |
| 0.08 | 6.64 max 14 | 5.40 | 3.56 | 5.17 max 34 | 3.06 | 11.80 | 12.11 (6/8) | 5.20 | 5.06 | 14.32 |
| 0.1 | 6.63 | 5.40 | 3.56 | 5.17 max 28 | 3.57 | 10.71 | fail (1/8) | 5.20 | 5.06 | 14.30 max 34 |
| 0.14 | 6.62 | 5.88 | 3.56 | 5.43 (7/8) | 3.82 | 8.37 | fail (2/8) | 5.20 | 5.05 | 17.13 (7/8) |
| sd_rho law, c = 0.2 | 10.65 | 5.40 | 3.56 | 5.69 | 3.06 | 8.95 | 20.73 | 5.20 | 5.05 max 33 | 15.43 |
| sd_rho law, c = 0.3 | 9.48 | 5.40 | 3.56 | 5.18 max 24 | 3.57 | 8.37 | 16.93 max 39 | 4.94 | 5.58 | 14.26 |

The psi rule is a heuristic; its constant 4 and c = 0.06 were chosen on these seeds of these datasets. On the diagonal shape the
trace law is worse than a constant step (`j19`: rcv1 5.5, realsim 5.0 to 5.5), so `sd_lean` keeps sd_rho's rule there.

## 8. Registered procedure (tuning seeds 0 and 1, reporting seeds 10 to 19)

Runs in the private copy, `adam/bench/drive.py submit --stage A --methods <m>` then `adam/tools/dev_score.py --methods <m>`. **My runs, not the
evaluator's.** `max` = worst seed where it is far from the median.

**sd_lean, both tracks:**

| dataset | target | tuned: median (reaching; range over reaching seeds) | default | 1e-9, tuned | tuned c |
|---|---|---|---|---|---|
| mushrooms | 5.5 | 5.754 (10/10; 4.866 to 17.5) | 7.29 | 8.891 (10/10) | 0.48 |
| phishing | 12.54 | 5.398 (10/10; 4.853 to 7.462) | 5.398 | 9.565 (10/10) | 0.0463 |
| codrna | 4.501 | 2.549 (10/10; 1.539 to 2.549) | 3.304 | 3.557 (10/10) | 0.00344 |
| shuttle | 74.61 | 4.664 (10/10; 4.661 to 56.3) | 5.174 | 6.71 (10/10) | 0.131 |
| ijcnn1 | 5.502 | 2.556 (10/10; 2.556 to 3.063) | 3.063 | 4.325 (10/10) | 0.0327 |
| protein | 32.75 | 8.368 (10/10; 7.784 to 8.955) | 12.97 | 14.14 (10/10) | 0.131 |
| w8a | 20.68 | 13.15 (10/10; 12.07 to 17.47) | 13.15 | 48.63 (8/10) | 0.055 |
| seismic | 10 | 5.197 (10/10; 4.685 to 5.199) | 5.203 | 7.754 (10/10) | 0.11 |
| connect4 | 7.085 | 4.266 (10/10; 3.993 to 5.617) | 5.063 | 9.94 (10/10) | 0.0275 |
| sensorless | none | 11.95 (9/10; 10.8 to 76.63) | 15.49 | 49.95 (6/10) | 0.37 |
| rcv1 | 5.5 | 5 (10/10; 4.506 to 5) | 5 | 7.506 (10/10) | 1.64 |
| realsim | 5.5 | 4.501 (10/10; 4.501 to 4.501) | 4.501 | 7.501 (10/10) | 1.16 |
| mnist | 14 | 9 (10/10; 9 to 9) | 9 | 16 (10/10) | 1.95 |

Better than the best published method on **12 of 13** datasets, tuned and default (mushrooms is lost: 5.754 against 5.5). Weak cells:
sensorless tuned reaches on 9/10 with a worst seed at 76.6; w8a default reaches on 7/10 only; shuttle has a seed at 56.3. At 1e-9 it loses
w8a (48.63, 8/10, against 22.07) and connect4 (9.94 against 8.915).

**The earlier versions** (medians; 10/10 unless said):

| | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sd_gate, tuned | - | - | - | - | - | - | - | - | - | - | 5.0 | 4.501 | 9 |
| sd_rho, tuned | 6.405 | 6.779 | 2.72 | 4.938 | 3.283 | 10.05 | 19.2 max 82 | 5.306 | 5.544 | **fail 4/10** | - | - | - |
| sd_rho, default c = 0.3 (= sd_zero) | 11.19 | 6.79 | 3.76 | 5.99 max 14 | 3.80 | 10.04 | 17.58 max 83 | 4.82 | 5.24 | 14.37 | - | - | 9 (sd_zero) |

`-`: not run by me. sd_gate keeps the matrix shape of acc_ms_gate unchanged. sd_zero itself was run on mushrooms, sensorless and mnist.

`sd_rho` tuned **fails on sensorless (4/10)**: two tuning seeds selected c = 1.85, beyond the stable range, while the untuned
c = 0.3 reaches on 10/10 (14.37). This is a cost of tuning on two seeds that the figures at the best step do not show.

## 9. Where it does not work

- **Mushrooms** (target 5.5) is lost by every submitted version. With fewer rows and c = 4.8 to 9.6 single seeds go down to 4.0 to 5.2, but
  others need 12 to 22 (`j14`, `j17`).
- **Dense correlated data with d > 4 b** goes to the diagonal shape and fails: on two proxies (MNIST 4 against 9, 6000 rows, 604 and
  2522 features, root-mean-square scaled; seeds 0 and 1) the gap is 10^-1.4 to 10^-2.1 after 48 passes at every c, implicit or not (`j13`),
  while the full matrix reaches 1e-6 in 46 on the smaller one (`j15`). A dataset of that kind is likely to be lost.
- **Few rows, many features:** a feed can cost up to a full pass every half pass. Not tested.
- **lam = 1e-2/n** (`j12`, seeds 0 and 1): realsim 33 to 34 passes at c = 1.5, the explicit version not within the budget at any
  c; rcv1 not reached by either (10^-5.08 against 10^-3.88 at 48 passes).

## 10. Checks

`scripts/chk.py`, `chk2.py`, `chk3.py`, run on the cluster. Largest differences of the iterates: plain-Adam setting of the diagonal engine
against `adam.py` 0.0 (rcv1, mushrooms); own = 0 against `msi_half_v2` 0.0 (rcv1); `sd_gate` against `acc_ms_gate` 0.0 over 3 passes
(mushrooms, protein, shuttle); `sd_rho` against `sd_gate_all` at the corresponding lr 0.0. Closed form against a direct solve: at
most 1.3e-15 (K = 2, 3, 10). **A check that failed:** thirty unsafeguarded Newton steps on random extreme inputs (rho up to 30) do not
solve the implicit equation (residual near 1). No method uses more than the single closed-form step, so what is applied is a
one-step approximation of the implicit entry; on rcv1 and realsim up to 8 steps change nothing (Section 3.2).

## 11. Charges

`x_i^T P x_i` is replaced by `pbar_t |x_i|^2` and costs nothing (Section 1). Curvature rows are charged as in `acc_ms_gate`: gradients in
passes, Gram products in matrix passes. The figures at 1e-6 include both.

## 12. Not checked

The evaluator's own cells; the coupling between rows of a batch; dense data with d > 4 b outside the proxies; few-row datasets;
other batch sizes; the implicit entry in the leaders of other lineages; whether c = 0.06 and 4 (1 + psi) hold on fresh data.
