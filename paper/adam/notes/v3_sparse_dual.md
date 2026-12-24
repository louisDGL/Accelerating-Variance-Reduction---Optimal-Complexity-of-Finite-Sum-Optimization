# Lineage sparse_dual (24 Dec 2026): the implicit own-row residual of dual methods inside table-fed Adam

Every figure on the stage A datasets is a **development result** (protocol, A4.2). Status labels: proved, derived,
numerical, heuristic, open, refuted. Kinds of figures: "seeds 0 and 1" (or 0 to 3): design runs, one run per seed;
"ten-seed median, registered procedure": tuning on seeds 0 and 1, then seeds 10 to 19, mine or the evaluator's (said
each time). `gap(p)` = median over the seeds of log10 of the relative gap at the first checkpoint with at least p passes.
Commands are given from the root of the private copy of sparse_dual (scripts in `work/`, engines and method files in
`adam/bench/methods/`); copies of the code: `adam/dev2/sparse_dual/`, printed outputs: `outputs/` there.

## 0. Overview

@@OVERVIEW@@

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
from `D = 0`... is the closed form used here:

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
