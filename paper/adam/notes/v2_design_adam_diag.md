# Second round, design "diagonal Adam fed by a table" (agent design_adam_diag)

Started 23 Dec 2026, 19:32. Every figure of this note is a **development result** (protocol, Amendment 4, A4.2): the
datasets were used to design the method. Written as the work goes; "pending" marks what is not done yet.

## 0. Overview

pending (filled at the end)

## 1. Files

- `adam/dev2/design_adam_diag/_tad.py`: the engine (Adam's three recurrences with switches; imports the frozen
  `core.py` and `_wcs.py` unchanged). In the private copy it sits in `adam/bench/methods/`.
- `adam/dev2/design_adam_diag/tad_x.py`: scratch method file (every switch overridable), used for the local runs.
- `adam/dev2/design_adam_diag/q.py`: local runs on chosen seeds (`python3 work/q.py DATASET METHOD 'CFG;CFG' --seeds 0,1`).
- `adam/dev2/design_adam_diag/check_adam.py`: the check of rule 1a.

## 2. Check against plain Adam (rule 1a) — status: numerical

Command (private copy): `bash adam/tools/calc.sh -t 3 python3 work/check_adam.py phishing 6` (phishing, scaled track,
lam = 1/n, b = 128, 6 passes, seeds 10 and 3, `stop_gap = 0`).

- Switches `_tad.ADAM` = `{est: mb, order: iid, feed: g2, expo: 0.5, eps: 1e-8, beta1: 0.9, beta2: 0.999, bias: True,
  schedule: inv, gauge: False}` against `adam/bench/methods/adam.py`, `lr = 0.02`: 518 updates both, 11 checkpoints;
  largest entrywise difference of the final iterates 2.5e-16 (seed 10) and 2.2e-16 (seed 3), for a largest entry of
  0.76; largest difference of the recorded gaps 5.0e-17.
- Switches `_tad.TABLE_ADAM` (est saga, eps 0, beta1 = beta2 = 0.7, schedule geo, gauge) against
  `adam/bench/methods/table_adam.py`, `(lr, q) = (0.016, 0.75)`: 431 updates both; largest entrywise difference
  3.2e-15 and 3.5e-15 (largest entry 1.04); largest difference of the recorded gaps 1.0e-16.

## 3. Log of the variants tried

All local runs: private copy, `bash adam/tools/calc.sh -t N python3 work/grid.py|best.py ...` (scratch method
`tad_x`, tuning seeds 0 and 1, tuning runs with the stall rule, budget 100 passes); "x / y" = passes to 1e-6 on seeds
0 / 1. Kind: tuning seeds only, small hand grids, unless "registered" is written.

**3.1 A fixed diagonal curvature metric with a linear step (refuted as a route).** Switches `est saga, feed hess2,
expo 1/2` (V = average of the squared diagonal of the Hessian of the batch, so the step is `lr m / h`, a diagonal
Newton step), constant `lr`, no cooldown.
- phishing, seed 0, `beta1 = 0`: `lr = 0.03`: gap 5.0e-6 after 100 passes; `lr = 0.1`, 0.3, 1: diverged. With
  `beta1 = 0.9`: `lr = 0.1`: 81 passes; `lr = 0.2`: stalls at 5.6e-4; `lr >= 0.4` diverges for every `beta1` in
  {0.8, 0.9, 0.95, 0.98} (20 runs; best 58 passes at `beta1 = 0.8, lr = 0.1`). Tuned SAGA needs 46 there.
  Reading (heuristic): on the scaled track the features already have unit mean square, so the diagonal of the
  Hessian is close to a multiple of the identity and the step is SAGA's; the largest eigenvalue of the
  diagonally-scaled Hessian is of order the number of correlated features, which caps `lr` near 0.05; momentum does
  not buy an accelerated regime at b = 128 (the table noise diverges first).
- mushrooms, seed 0: `lr = 0.01`: 40 passes (iid); `lr >= 0.03` diverges; with the stratified sampler `lr = 0.01`
  does not converge (gap 2.2).
- rcv1 (sparse), seed 0, 40 passes: `lr = 0.03`: gap 1.6e-3; `lr = 0.1`: gap 2.4; larger: diverged. Rare features have
  a tiny diagonal curvature, hence huge steps: the diagonal that conditions the Hessian is not the diagonal that
  keeps the table estimator stable at b = 128.

**3.2 Second moment at the noise level of a minibatch (refuted as a route).** `feed raw2` (squares of the raw
minibatch gradient): diverges at the first update on phishing and mushrooms for every `lr` in {1e-3 .. 0.1}: a feature
absent from the first batch has `v = 0` and a non-zero first moment (the fact reported for MNIST in note N3). Fix:
`feed noise`, `S_t = g_t^2 + c^2 F_t / b` with `F_t` the per-sample second moment read off the table (note T4): the
expected square of a raw minibatch gradient. Constant `lr`, `(beta1, beta2) = (0.9, 0.99)`, seed 0, 12 configurations
per dataset: phishing best 76 passes (`c = 4, lr = 0.1`), 81 and 97 for two others, the rest stall between 3e-6 and
2e-2; mushrooms best 44 (`c = 1, lr = 0.003`). The normalized phase stalls at a floor of order `lr^2` before the
linear phase starts, and the linear phase is SAGA's: worse than `table_adam` (56 and 26.5).

**3.3 Step length taken from the dual norm instead of a cooldown (refuted).** `schedule dual`,
`eta_t = min(lr, k ||mhat_t||_1)`: on phishing and mushrooms, seed 0, 12 configurations each, none reaches 1e-6 in
100 passes (best final gaps 6.0e-5 and 3.1e-6). The l-infinity steepest-descent step is slow, as Corollary "nfl" of
note T4 predicts (`mu_inf = lam`).

**3.4 The law that draws the batch is the lever (kept).** Switches of `table_adam` (normalized step,
`beta1 = beta2 = 0.7`, eps = 0, cooldown `lr q^passes`), only the sampler changes; mushrooms, grid `lr` in {0.003,
0.01, 0.03, 0.1} x `q` in {0.5, 0.7, 0.85, 0.93}, best configuration of each sampler:
`iid` 27 / 20 (stored `table_adam`: 26.5); `rr` 18 / 19; `iid_q`, law `curv` 10 / 11; `strat`, law `curv` 8 / 10;
`strat`, law `gradnorm` 7.0 / 7.0. With the table filled during the first pass (`est lazy`) and `strat`/`gradnorm`:
5.5 / 5.0.

**3.5 onwards**: pending
