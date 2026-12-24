# Second round, design "diagonal Adam fed by a table" (agent design_adam_diag)

Started 23 Dec 2026, 19:32. Every figure of this note is a **development result** (protocol, Amendment 4, A4.2): the
datasets were used to design the method. Written as the work went; finished at 22:05.

## 0. Overview of the lineage after its second agent (PROVISIONAL, written from 23:10 on; the final text replaces it)

The second agent of the lineage started at 22:55 from the state below (Sections 0b to 11, first agent, unchanged
except for this insertion). Its work is in **Part II (Sections 12 and after)**. State at 23:10, to be completed:

- The targets moved after the first agent returned (added published baselines measured by the evaluator: mushrooms
  13.18, phishing 12.54, connect4 7.085, w8a 20.68, protein 32.75, shuttle 74.61). With them `tad_floor` (connect4
  7.5) is no longer better on connect4: its count is 7, the same seven datasets as `tad_gate`, the single-form
  method without the switch that the auditor doubts.
- New engines `_ad_u.py` (one more switch: a lower bound on Adam's per-coordinate rate by a linear rate read off
  the table) and `_ad_v.py` (the same plus importance weights that are exact under reshuffling for the stratified
  batch). Being measured on the tuning seeds (Section 12).

## 0b. Overview written by the first agent (22:05)

**Result.** The method proposed, `tad_floor`, is a diagonal Adam fed by a SAGA table. By the registered procedure
(`python3 adam/tools/dev_score.py --methods tad_floor`, ten reporting seeds) it is strictly below the best published
method on **8 of the 13 datasets counted** (mushrooms, shuttle, ijcnn1, w8a, connect4, rcv1, realsim, mnist), which is
the goal of the round (8). Seven of the eight are obtained by the same method without its last ingredient
(`tad_gate`: 7 of 13); the eighth, connect4, needs that ingredient, which is the weakest part of the design.

**The method in four sentences.** Adam's three recurrences are kept entrywise with `beta1 = beta2 = 0.7`, exponent
1/2 and no `eps`. The gradient fed to both moments is the SAGA table estimator; the table is filled during a first
pass of plain Adam steps, and afterwards half of each batch walks through a permutation while the other half is
drawn in proportion to the stored gradient norms. The step length is a geometric cooldown that pauses when Adam's own
ratio `|mhat| / sqrt(vhat)` says the steps no longer follow the gradient. When the tuned cooldown factor `q` is above
0.8, the per-sample second moment of the table is added to what feeds V, which makes the step linear in the first
moment near the solution; two tuned hyperparameters, `lr` and `q` (Section 4).

**What each change gives** (Section 10): plain Adam reaches 1e-6 on no dataset; fed by the table, on 7, better on
none; with `table_adam`'s constants, on 10, better on none; with the batch law, better on 6; with the first pass used
for steps, 7; with the gate, 7 and w8a on 10 seeds of 10 instead of 6; with the floor, 8.

**Where a diagonal cannot follow** (Section 7): phishing, protein and sensorless (dense correlated features: on
phishing every diagonal form tried is at least 2.4 times slower than the target, on protein and sensorless none
reaches 1e-6); codrna and seismic are not won
either (10 against 4.5; 19, or 10.0 against 10.0 with the floor form alone). It follows, against the expectation of
the diagnosis notes, on shuttle, w8a, mushrooms and ijcnn1, where the lever was the batch law and the cooldown, not
the metric.

**Main caveats** (Section 8): the second hyperparameter selects one of two step forms, and the tuning uses the second
form on two datasets only (connect4, and phishing where it fails); every constant and the choice among sixteen
variant files were made on these thirteen datasets, partly on the reporting seeds; at 1e-9 the count is 2; nothing is
proved; no fresh dataset was run.

## 1. Files

All under `adam/dev2/design_adam_diag/` (copies; in the private copy the engine and the method files sit in
`adam/bench/methods/` and the scripts in `work/`). Result files are not copied (they name the nodes).

- `tad_floor.py`: **the method proposed** (role candidate). `_tad.py`: its engine (Adam's three recurrences with
  switches; imports the frozen `core.py` and `_wcs.py` unchanged), frozen at 20:32.
- Ablation ladder: `tadL0.py` (the switches of plain Adam; not run, see Section 9), `tadL1.py` (Adam fed by the
  table), `tadL2.py` (+ geometric cooldown), `tad_strat.py` (the switches of `table_adam.py` + stratified batches),
  `tad_geo.py` (+ table filled during the first pass), `tad_gate.py` (+ gate; role candidate, the method without the
  floor), then `tad_floor.py`. `tad_lazy.py` and `tad_gt.py` are earlier names of `tad_geo.py` and `tad_gate.py`
  (same switches); `tad_floor_rep.py` is a replicate of `tad_floor.py`.
- Variants that were not kept: `tad_ct.py`, `tad_iq.py`, `tad_cv.py`, `tad_fi.py`, `tad_nz.py`, `tad_nz4.py`,
  `tad_nzb.py` (3.9).
- `_tad_dev.py`: development copy of the engine with one more switch (`vrate`, 3.11), used by `tad_y.py` only.
  `tad_x.py`, `tad_y.py`: scratch method files (every switch overridable by a cfg key), for the local runs.
- Scripts: `check_adam.py` (rule 1a), `q.py` (runs on chosen seeds), `grid.py`, `best.py` (small grids on the tuning
  seeds), `trace.py`, `vtrace.py` (traces of `rho_t`), `stats.py` (row-norm statistics), `secs.py` (loop seconds next
  to the method beaten), `ladder.py` (the table of Section 10).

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
- Re-run on the frozen engine at 21:12: the same four figures. A second dataset with K = 7, at 21:36
  (`... check_adam.py shuttle 3`, 3 passes, seeds 10 and 3): against `adam.py` 1019 updates both, largest entrywise
  difference 7.8e-16 and 8.9e-16 (largest entry 3.69), recorded gaps differing by at most 3.5e-17; against
  `table_adam.py` 679 updates both, 9.9e-15 and 1.2e-14 (largest entry 3.97), gaps differing by at most 3.1e-17.
- The differences are rounding (the two codes do not add the terms in the same order); they are not zero. The
  proposed file `tad_floor.py` has no value of its own hyperparameters that gives plain Adam: plain Adam is the
  setting `_tad.ADAM` of the switches of its engine (file `tadL0.py`), and the ladder of Section 10 goes from that
  setting to `tad_floor.py` one switch group at a time.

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

**3.5 First registered sweeps (cluster, `run.py tune`, ten reporting seeds; engine version before the switches
`gate`, `ctrl`, `clip` were added, so these cells are superseded by the final sweep of Section 5).** Files `tad_strat`
(`est saga`, `order strat`, `law gradnorm`, the rest as `table_adam`) and `tad_lazy` (the same with `est lazy`); box of
`table_adam` (lr centred on 0.016, q on 0.85). Command: `python3 adam/bench/drive.py submit --stage A --methods
tad_strat,tad_lazy --skip news20 --max-jobs 6 --cores 8 --minutes 60`, then `python3 adam/tools/dev_score.py --methods
tad_lazy,tad_strat`. Median passes to 1e-6 (no matrix pass), seeds reaching, against the target:

| dataset | target | `tad_strat` | `tad_lazy` | selected `(lr, q)` of `tad_lazy` |
|---|---|---|---|---|
| mushrooms | 18.5 | 6.5 (9/10) | 4.76 (10/10) | (0.032, 0.4) |
| phishing | 17.0 | 41.5 (9/10) | 46.0 (10/10) | (0.0024, 0.925) |
| codrna | 4.5 | 12 (10/10) | 10 (10/10) | (0.076, 0.7) |
| shuttle | 75 | 19.5 (10/10) | 18 (10/10) | (0.512, 0.7) |
| ijcnn1 | 5.5 | 10 (10/10) | 4.0 (10/10) | (0.054, 0.244), q at the edge of the values tried |
| protein | 47 | fails (0/10) | fails (0/10) | (0.0034, 0.953) |
| w8a | 98.5 | not run | 20 (6/10; the four other seeds end between 1e-6 and 5e-6) | (0.008, 0.7) |
| seismic | 10 | not run | 23 (10/10) | (0.038, 0.811) |
| connect4 | 10 | not run | 12 (10/10) | (0.0004, 0.762) |
| sensorless | none reaches | not run | fails (0/10; 1e-3 in 41.5 passes); cell not stamped (the engine was edited during the job) | - |
| rcv1 | 9.0 | not run | 6.5 (10/10) | (0.152, 0.244), q at the edge |
| realsim | 8.0 | not run | 6.0 (10/10) | (0.054, 0.4) |
| mnist | 14 | not run | 12 (10/10) | (0.0067, 0.7) |

`tad_lazy`: better than the best published method on 7 of the 13 counted datasets (mushrooms, shuttle, ijcnn1, w8a,
rcv1, realsim, mnist); not on phishing, codrna, protein, seismic, connect4, sensorless. The selected cooldowns freeze
the iterate just below 1e-6 (rcv1: gap 4.7e-7 from pass 10 on; connect4 6e-7; w8a 4.9e-7), which is why 1e-9 is
rarely reached and why w8a counts 6 seeds of 10 only.

**3.6 Momentum pairs (no effect found).** ijcnn1, `tad_lazy` switches, grid `lr` in {0.02, 0.05, 0.15} x `q` in
{0.25, 0.4}, best configuration per pair `(beta1, beta2)`, passes on seeds 0 / 1: (0.7, 0.7) 4.0 / 4.0; (0.5, 0.5)
4.0 / 4.0; (0, 0.7) 4.0 / 4.0; (0.9, 0.9) 4.0 / 5.0; (0.9, 0.99) 5.0 / 5.5; (0.9, 0.7) 5.5 / 5.5. The first moment is
not what makes the method fast on this dataset: `beta1 = 0` does as well.

**3.7 A faster cooldown does not help codrna.** `tad_lazy` switches, `lr` in {0.03, 0.1, 0.3} x `q` in {0.15, 0.25,
0.4, 0.55}: best 8.0 / 8.0 at (0.3, 0.55), 10 / 10 at (0.1, 0.55) and (0.3, 0.4); every `q <= 0.25` freezes above
1e-4. Target 4.5.

**3.8 Freeze detector, closed-loop cooldown, linear floor.** Trace of `rho_t` = mean of `|mhat| / sqrt(vhat)` on
mushrooms (`tad_lazy` switches, `lr = 0.03`, seed 0; `python3 work/trace.py mushrooms ...`): 0.25 to 0.29 when the
cooldown is slow (`q = 0.7`), 0.30 to 0.35 at the tuned `q = 0.4`, and it climbs 0.31, 0.44, 0.51, 0.66, 0.9, 1.0
while the iterate freezes at gap 1.8e-4 (`q = 0.2`). For sign-flipping noise the value is about
sqrt(2/pi) sqrt((1 - beta)/(1 + beta)) = 0.335 at beta = 0.7 (derived for Gaussian noise, heuristic here).
- `schedule gate` (cool only while `rho_t < theta`), `q = 0.2`: `theta = 0.35`: 6.0 / 4.5 (lr 0.1), 6.0 / 6.0,
  6.5 / 6.0; `theta >= 0.4` or `q = 0.05`: most runs still freeze (the gate holds the step, it never raises it).
- `schedule ctrl` (cool while `rho_t < theta = 0.37`, warm up otherwise, never above `lr`), `lr = 0.03`: `q = 0.4`:
  4.0 / 4.0 (open-loop cooldown: 4.5 / 5.0); `q = 0.2`: 8.0 / 5.0 (open loop: frozen at 1.8e-4).
- `clip table` (the step never below the linear step `lr m / sqrt(F)`): diverges on mushrooms for `q` in {0.2, 0.4}
  on both seeds (the per-sample second moment tends to zero on nearly separable data, so the linear step grows
  without bound). Refuted.

**3.9 Registered sweeps of the variants (cluster, `run.py tune`, ten reporting seeds; same box; development
results).** Files: `tad_ct` (`tad_lazy` + `schedule ctrl`), `tad_iq` (`order iid_q` instead of `strat`), `tad_cv`
(law `curv` instead of `gradnorm`), `tad_fi` (`feed tfisher`: V is the per-sample second moment `F_t` read off the
table, so the step is linear, `eta_t mhat / sqrt(F_t)`), `tad_nz`, `tad_nz4`, `tad_nzb` (`feed noise`,
`S_t = g_t^2 + c^2 F_t / b` with `c` = 1, 4, 11.3137 = sqrt(b)). Command per batch: `python3 adam/bench/drive.py
submit --stage A --methods <files> --skip news20 --max-jobs <k> --cores 8 --minutes 60 --only <datasets>`, read with
`python3 adam/tools/dev_score.py --methods <files>`. Median passes to 1e-6 (no matrix pass; "f" = fewer than 6 seeds
reach, with the count; "-" = not run):

| dataset (target) | `tad_lazy` | `tad_ct` | `tad_iq` | `tad_cv` | `tad_fi` | `tad_nz` (c = 1) | `tad_nz4` | `tad_nzb` |
|---|---|---|---|---|---|---|---|---|
| mushrooms (18.5) | 4.76 | 5.0 | - | - | 51.5 | 7.0 | 12 | 17.5 |
| phishing (17.0) | 46.0 | 48 | 46 | 46 | f 0/10 | - | - | - |
| codrna (4.5) | 10 | 9.0 | 9.5 | 8.0 | 5.75 | 5.75 | 6.0 | 6.25 |
| shuttle (75) | 18 | 18 | - | - | f 0/10 | 49 (9/10) | f 0/10 | f 0/10 |
| ijcnn1 (5.5) | 4.0 | 5.0 | - | - | 3.75 | 5.501 | 4.5 | 4.75 |
| protein (47) | f 0/10 | f | f | f | f | - | - | - |
| w8a (98.5) | 20 (6/10) | f 0/10 | - | - | f 0/10 | f 1/10 | f 0/10 | f 0/10 |
| seismic (10.0) | 23 | 25 | 22.5 | 48.5 | 10.0 [10, 10] | 45.5 (9/10) | 10.0 [10, 22] | 10.0 [10, 15] (9/10) |
| connect4 (10) | 12 | 12 | 30 | 12 | 7.25 | 13 | 7.5 | 5.75 |
| sensorless (none) | f 0/10 | f | f | f | f | - | - | - |
| rcv1 (9.0) | 6.5 | - | - | - | - | - | 7.5 | 7.76 |
| realsim (8.0) | 6.0 | - | - | - | - | - | 6.0 | 5.5 |
| mnist (14) | 12 | - | - | - | - | - | 13 | - (job cancelled) |

Counts of `dev_score.py` ("better" = strictly below the target): `tad_nz4` 7 of the 10 datasets run (mushrooms,
ijcnn1, seismic, connect4, rcv1, realsim, mnist), where seismic is a tie decided by 0.0015 pass (method 10.000 against
10.00154); `tad_nzb` 6 of the 9 run (the same without mnist, not run); `tad_fi` 3 of 10 (ijcnn1, seismic by the same
tie, connect4); `tad_nz` 3 of 7 (mushrooms, shuttle, ijcnn1 by 5.501 against 5.502).

Reading (numerical for the figures, heuristic for the mechanism). Two step forms come out, and they win on
different datasets:
- the **normalized** form (`S_t = g_t^2`, Adam proper, on a fast cooldown) wins where a scale-free step is needed:
  rare features (w8a, rcv1, realsim, mnist), rare classes (shuttle), nearly separable data (mushrooms);
- the **linear** form (`F_t` in V: near the solution the step is `eta mhat / sqrt(F_t)`, SAGA with momentum in a
  slowly varying diagonal metric) wins on dense data with correlated features, where the normalized step must use
  a very small `lr` (connect4: selected `lr` 4.2e-4 for the normalized form, 0.15 for `tad_fi`) and then pays its
  cooldown: connect4 7.25 against 12, seismic 10 against 23, codrna 5.75 against 10;
- the linear form fails on shuttle and w8a: for a coordinate that few rows touch (rare feature, rare class),
  `g^2 / (F / b)` is of order `b` times the fraction of rows concerned, so the coordinate stays below the floor and
  moves with a small linear step from the first update on;
- no weight `c` of the floor keeps both sets: `c = 1` already loses w8a (1/10) and gains nothing on connect4 (13),
  `c >= 4` gains connect4 and loses shuttle and w8a; the value in between is the worst on seismic (45.5).
The sampler changes little once it is weighted (`tad_iq`, `tad_cv`), except on connect4 (`iid_q` 30) and seismic (law
`curv` 48.5). The two-way controller `tad_ct` loses w8a (0/10).

**3.10 Gated cooldown (kept).** `tad_gt` = `tad_lazy` with `schedule gate`, `theta = 0.45`: the cooldown advances only
at the updates where `rho_t < theta`. Registered sweeps on six datasets: mushrooms 4.01 (10/10; 1e-9 in 7.76, 9/10,
against "not reached, 4/10" for the open-loop cooldown), ijcnn1 4.5, **w8a 18 [17, 20] with 10/10 seeds** (open loop:
20, 6/10), codrna 12.5, seismic 24, connect4 12. The gate does not help the dense datasets (their limit is not the
freeze) and makes the w8a result firm. `theta = 0.45` lies above the range 0.25 to 0.35 that `rho_t` takes on
mushrooms while the iterate still follows (trace of 3.8) and below the values it takes when it freezes; it is the
only value of the gate that went through the registered procedure (the local trials of 3.8 used 0.35 and above, and
the two-way controller 0.37); it was not tuned further.
The same switches in a second file (`tad_gate`, final sweep) selected another configuration on codrna, (0.054,
0.622) instead of (0.032, 0.85), hence 10.0 instead of 12.5. The two jobs ran on different nodes; a difference of
arithmetic between nodes is my guess, not established (the replicate of Section 5 gave identical cells on twelve
pairs of different nodes).

**3.11 Second moment frozen by a gate (refuted in the time available).** Development engine `_tad_dev.py` (the
engine plus a switch `vrate`): constant `lr`, the rate of V is `(1 - beta2) a_t`, with `a_t` multiplied by `q^(b/n)`
at the updates of the table phase where `rho_t < 0.45` (`gate`), and divided by it otherwise (`ctrl`); the ratio
`mhat / sqrt(vhat)` clipped to [-1, 1]. Idea: once V stops following `g^2`, the step is linear in `m` in a metric
that keeps Adam's per-coordinate scale. phishing, seed 0, 50 passes, `(lr, q)` in {(0.003, 0.4), (0.003, 0.7),
(0.01, 0.7), (0.001, 0.4)} for both: no run reaches 1e-6; final gaps 1.2e-6 to 7.3e-4 (`python3 work/q.py phishing
tad_y ...`); trace at (0.01, 0.4): `rho_t` is 0.28 from the first update of the table phase, so the gate closes at
once and V freezes at the noise level of the first pass; the gap then wanders between 1e-5 and 7e-4
(`python3 work/vtrace.py phishing ...`). One dataset, one seed, eight configurations: not a thorough test.

## 4. The method proposed: `tad_floor` (and the rung before it, `tad_gate`)

Files: `adam/dev2/design_adam_diag/tad_floor.py` (role candidate) and the engine `_tad.py`; in the private copy both
sit in `adam/bench/methods/`. The second moment is a K x d array (a vector per class) throughout: nothing is a matrix.

**Recurrences** (entrywise; `beta1 = beta2 = 0.7`, exponent 1/2, `eps = 0` with 0/0 counted as 0, both bias
corrections, the step projected on the gauge `1^T step = 0`):

    m_t = 0.7 m_{t-1} + 0.3 g_t
    V_t = 0.7 V_{t-1} + 0.3 S_t,        S_t = g_t o g_t + s F_t,     s = 1 if q > 0.8, else 0
    W_{t+1} = W_t - eta_t gauge( mhat_t / sqrt(Vhat_t) )

- `g_t`: the SAGA table estimator, with the table filled **during** the first pass: the first `ceil(n/b)` batches are
  the blocks of one permutation, `g_t` is the minibatch gradient there (a plain Adam step) and the residuals computed
  for it are stored; afterwards `g_t = Gbar + lam W + (1/b) sum_draws w_i (r_i(W) - R_i) x_i^T`.
- `F_t = (1/n) sum_i R_ik^2 x_ij^2`: the per-sample second moment read off the table (note T4; without the ridge
  term), i.e. the expected square of a one-sample gradient at the stored residuals. It is kept exact by adding
  `(new^2 - old^2)^T X_B^2 / n` when rows of the table are replaced, recomputed with the table mean every 10 passes,
  and during the first pass it is the running mean over the rows seen. It uses residuals already charged.
- **Sampling law** of the table phase: the sampler `strat` of the frozen engine `_wcs.py`, unchanged: half of the
  batch walks through a permutation, half is drawn independently with probabilities proportional to
  `|R_i| |x_i|` (law `gradnorm`: stored residual norm times row norm), with the unbiased weights `1/(n Q_i)`,
  `Q_i = 1/(2n) + p_i / 2`. With b = 128: 64 rows from the permutation, 64 draws; the probabilities `p_i` are rebuilt
  from the current table every `round(n / (20 b))` updates (20 times per pass); a row drawn several times is computed
  once (read in `_wcs.py`, class `Sampler`).
- **Schedules.** `s = 0`: gated geometric cooldown, `eta_0 = lr`, `eta_{t+1} = eta_t q^(b/n)` at the updates where
  `rho_t` (mean over the non-zero entries of `|mhat_t| / sqrt(Vhat_t)`) is below `theta = 0.45`, `eta` kept
  otherwise; the gate also acts during the first pass. `s = 1`: the ungated cooldown `eta_t = lr q^(t b/n)`.
- **Tuned**: `lr` and `q`, in the box of `table_adam.py` (`lr` centred on 0.016, kind log; `q` centred on 0.85, kind
  log1m). **Default rule**: `lr = 0.016`, `q = 0.75` (the default of `table_adam.py`; `s = 0`).
- **Charges**: n gradients for the first pass, then the distinct rows of each batch; no matrix pass. **Memory**:
  table and mean (`n K + K d`), `m`, `V` and `F` (`3 K d`), the sampler (`3 n`).
- **Constants and their origin.** `beta1 = beta2 = 0.7`, `eps = 0`, bias corrections, gauge: those of
  `table_adam.py` (note N3), not re-tuned (3.6: other pairs do not do better on ijcnn1). Split half / half of the
  sampler: that of `_wcs.py`. **Chosen while looking at the stage A datasets**: the law `gradnorm` and the sampler
  `strat` (3.4, mushrooms), the first pass that fills the table (3.4, 3.5), `theta = 0.45` (3.8, 3.10), the weight 1
  of `F_t` (among `c^2 / b` with `c` = 1, 4, sqrt(b); 3.9) and the threshold 0.8 on `q`.

**What the second tuned hyperparameter does, plainly.** `q` selects one of two step forms:
- `q <= 0.8` (`s = 0`): Adam's normalized step on a fast gated cooldown. This is `tad_gate.py` exactly (checked on
  mushrooms, seeds 10 and 11, `(lr, q) = (0.0381, 0.4)`: same 262 updates and the same final gaps 5.44e-7 and 9.81e-7
  from both files; `python3 work/q.py mushrooms tad_floor|tad_gate ...`).
- `q > 0.8` (`s = 1`): near the solution `g_t^2 << F_t` and the step is `eta_t mhat_t / sqrt(F_t)`: linear in the
  first moment, in a slowly varying diagonal metric. This is the development file `tad_nzb.py` (the same statistic
  written `g^2 + c^2 F / b` with `c = sqrt(b)`).
The threshold lies between the two lower values of the coarse grid of `q` (0.7 and 0.85), so that each refinement of
the registered tuning stays within one form (values tried by the tuning: 0.244, 0.4, 0.524, 0.622, 0.7, 0.762 on one
side; 0.811, 0.85, 0.881, 0.906, 0.925, 0.94, 0.953, 0.9625, 0.97 on the other). A reader may count this as a
categorical hyperparameter folded into `q`; Section 8 says what it costs and what it brings. What is given up: the
normalized step on a slow cooldown (`q > 0.8`), which `tad_gate` selects on phishing (0.925), seismic (0.811) and
protein (0.953).

**What is new compared with round one**: (i) the batch law of the table-fed Adam (stratified, half proportional to
the stored gradient norms) and the table filled during a first pass of plain Adam steps; (ii) the gate on the
cooldown; (iii) the per-sample second moment of the table added to `S_t`, which turns the step linear near the
solution. None of the three makes V a matrix.

## 5. Final sweep and the table of `dev_score.py` (status: numerical; development results)

Engine `_tad.py` frozen at 20:32 (md5 starting b6c0d8cd07b4), unchanged since; the check of Section 2 was re-run on it
at 21:12 with the same figures. Every cell below was produced after that by the registered procedure
(`run.py tune` through the driver of the private copy: tuning on seeds 0 and 1, then the ten reporting seeds 10 to
19; "reach" = at least 6 seeds of 10). Commands: `python3 adam/bench/drive.py submit --stage A --methods tad_floor
[,tad_gate,tad_geo] --skip news20 --max-jobs <k> --cores 8|16 --minutes 60 --only <datasets>` (13 jobs for
`tad_floor`, 21:18 to 21:26), then `python3 adam/tools/dev_score.py --methods tad_floor`. Output, verbatim:

```
targets read from the stored results of the repository, lam main; development results (A4.2)
== tad_floor (tuned track, passes + matrix passes to 1e-6, median of ten seeds)
  mushrooms   target 18.5 (saga_muon)             method 4.013 [4.004, 6.508] 10/10   (passes 4.013, matrix 0, loop s 0.04526)  better: YES | with study baselines 16 (saga_muon_rr): yes | 1e-9: 7.756 9/10 against 42 (lbfgs): yes | default track: 6.005 | {'lr': 0.03805462768008707, 'q': 0.3999999999999999}
  phishing    target 17.01 (sketchysaga_ssn)      method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines 17 (cov32_srg): no | 1e-9: not reached 0/10 against 29.01 (sketchysaga_ssn): no | default track: not reached | {'lr': 0.6088740428813931, 'q': 0.9404724605511925} EDGE of the box
  codrna      target 4.501 (sketchysaga_nys)      method 10 [10, 11] 10/10            (passes 10, matrix 0, loop s 0.6546)  better: no  | with study baselines 4.501 (sketchysaga_nys): no | 1e-9: 16 10/10 against 7.502 (sketchysaga_ssn): no | default track: 14 | {'lr': 0.05381737057623773, 'q': 0.6220236850315379}
  shuttle     target 75 (nus_saga)                method 17.5 [17, 18] 10/10          (passes 18, matrix 0, loop s 0.9018)  better: YES | with study baselines 28.5 (cov32_nus_m2): yes | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'lr': 0.15221851072034828, 'q': 0.7}
  ijcnn1      target 5.502 (sketchysaga_ssn)      method 4.502 [4.001, 5.502] 10/10   (passes 4.502, matrix 0, loop s 0.3399)  better: YES | with study baselines 5.502 (sketchysaga_ssn): yes | 1e-9: not reached 0/10 against 10 (sketchysaga_ssn): no | default track: 10 | {'lr': 0.03805462768008707, 'q': 0.24404737006307597} EDGE of the box
  protein     target 47 (cov_saga)                method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines 47 (cov_saga): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'lr': 0.019027313840043535, 'q': 0.76188984220477}
  w8a         target 98.5 (table_adam)            method 18 [17, 20] 10/10            (passes 18, matrix 0, loop s 1.946)  better: YES | with study baselines 98.5 (table_adam): yes | 1e-9: not reached 0/10 against - (None): no | default track: 25.5 | {'lr': 0.002, 'q': 0.7}
  seismic     target 10 (sketchysaga_ssn)         method 19 [14, 27] 8/10             (passes 18, matrix 0, loop s 2.072)  better: no  | with study baselines 10 (sketchysaga_ssn): no | 1e-9: not reached 0/10 against 16 (sketchysaga_ssn): no | default track: not reached | {'lr': 0.05381737057623773, 'q': 0.7}
  connect4    target 10 (cov_saga)                method 7.5 [7.5, 7.502] 10/10       (passes 7.5, matrix 0, loop s 0.9945)  better: YES | with study baselines 9 (cov32_srg): yes | 1e-9: not reached 0/10 against 15.5 (cov_saga): no | default track: not reached | {'lr': 0.03805462768008707, 'q': 0.9702362302755962} EDGE of the box
  sensorless  target none reaches                 method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines - (None): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'lr': 0.4305389646099018, 'q': 0.7}
  rcv1        target 9.003 (sketchysaga_nys)      method 6.505 [6.001, 7.002] 10/10   (passes 6.505, matrix 0, loop s 4.05)  better: YES | with study baselines 9.003 (sketchysaga_nys): yes | 1e-9: not reached 0/10 against 14 (sketchysaga_nys): no | default track: 12 | {'lr': 0.15221851072034828, 'q': 0.24404737006307597} EDGE of the box
  realsim     target 8 (sketchysaga_nys)          method 6.001 [6, 6.001] 10/10       (passes 6.001, matrix 0, loop s 3.192)  better: YES | with study baselines 8 (sketchysaga_nys): yes | 1e-9: 10 10/10 against 13.03 (sketchysaga_nys): yes | default track: 11 | {'lr': 0.03805462768008707, 'q': 0.3999999999999999}
  news20      target INCOMPLETE (17 published cells lack) method: not run
  mnist       target 14 (sketchysaga_ssn)         method 12 [12, 12] 10/10            (passes 12, matrix 0, loop s 4.231)  better: YES | with study baselines 14 (sketchysaga_ssn): yes | 1e-9: not reached 0/10 against 22.5 (sketchysaga_ssn): no | default track: 16 | {'lr': 0.013454342644059432, 'q': 0.6220236850315379}
  BETTER THAN THE BEST PUBLISHED METHOD ON 8 OF 14 DATASETS (13 run; goal at lam main: at least 8 of 14). Against published and study baselines together: 8. At 1e-9: 2. Default track against the tuned published best: 2.
```

**Count: `tad_floor` is strictly below the median passes of the best published method on 8 of the 13 datasets
counted** (mushrooms, shuttle, ijcnn1, w8a, connect4, rcv1, realsim, mnist; news20 is not counted: 17 published cells
lack). Against published and study baselines together: 8. At 1e-9: 2 (mushrooms, realsim). Default rule
(`lr = 0.016, q = 0.75`) against the tuned published best: 2 (mushrooms 6.0, w8a 25.5). No matrix pass anywhere.
Not better: phishing (no seed reaches), codrna (10 against 4.5), protein and sensorless (no seed reaches), seismic
(19, 8/10, against 10).

The form selected by the tuning: `s = 1` (`q > 0.8`) on connect4 (`q = 0.97`, the largest value tried) and on
phishing (where it fails); `s = 0` on the eleven others. So seven of the eight wins are those of `tad_gate`, with the
same selected configurations and the same medians (`python3 adam/tools/dev_score.py --methods tad_gate`: 7 of 13),
and the eighth, connect4, comes from the floor.

**Replicate of the whole sweep.** `tad_floor_rep.py` is the same code under another name (role arm); it was run by
the same procedure in thirteen other jobs (21:25 for connect4, 21:47 to 21:56 for the twelve others; `python3
adam/tools/dev_score.py --methods tad_floor_rep`): **8 of 13 again**, with the same selected configuration and the
same passes to 1e-6 and to 1e-9 seed by seed on every one of the thirteen datasets (compared from the result files;
the two cells ran on different nodes for twelve datasets, on the same node for mnist). The form `s = 0`
was also run from `tad_gt` (six datasets) and `tad_gate` (thirteen): identical medians on the seven wins it shares
with `tad_floor`; only codrna differs (`tad_gt` 12.5; `tad_gate`, `tad_floor`, `tad_floor_rep` 10.0: another
configuration selected, see 3.10). This shows that the count is reproducible by the procedure on these nodes; it is
not an independent confirmation (same data, same seeds).

Loop seconds to 1e-6 (median over the seeds that reach; **pool timings**, the jobs ran on different nodes under
different loads, not the timed track of the protocol), `tad_floor` against the best published method, on the eight
datasets where it is better in passes (`python3 work/secs.py --mine tad_floor`):

| dataset | best published method: passes + matrix passes, loop s | `tad_floor`: passes, loop s |
|---|---|---|
| mushrooms | `saga_muon` 18.5, 0.090 | 4.0, 0.045 |
| shuttle | `nus_saga` 75, 1.57 | 17.5, 0.90 |
| ijcnn1 | `sketchysaga_ssn` 5.56 (5.50 passes), 0.070 | 4.5, 0.34 |
| w8a | `table_adam` 98.5 (6/10), 12.6 | 18, 1.95 |
| connect4 | `cov_saga` 11 (10 passes), 0.66 | 7.5, 0.99 |
| rcv1 | `sketchysaga_nys` 9.0, 6.6 | 6.5, 4.1 |
| realsim | `sketchysaga_nys` 8.0, 13.6 | 6.0, 3.2 |
| mnist | `sketchysaga_ssn` 19.2 (14 passes), 116 | 12, 4.2 |

In these timings `tad_floor` is slower than the method it beats in passes on ijcnn1 (0.34 s against 0.070 s) and on
connect4 (0.99 s against 0.66 s), faster on the six others. The timings are loose: in the replicate sweep the same
runs took 0.25 s on ijcnn1, 0.66 s on connect4, 1.6 s on w8a, 4.3 s on realsim, 3.7 s on mnist and 12.0 s on rcv1
(against 4.1 s above, and 6.6 s for the method beaten). What holds in both sweeps: slower on ijcnn1 (3.5 to 4.9
times); faster on mushrooms (1.9 to 2.0 times), shuttle (1.7), w8a (6 to 8), realsim (3 to 4) and mnist (27 to 31);
connect4 is slower or equal (0.99 s and 0.66 s against 0.66 s) and rcv1 changes side.

## 6. Which of Adam's recurrences survive (rule 1b), plainly

- **First moment**: survives unchanged (`beta1 = 0.7`, bias correction). It is not what makes the method fast: on
  ijcnn1 `beta1 = 0` does as well (3.6; tuning seeds, one dataset).
- **Second moment**: the recurrence survives with `beta2 = 0.7` (a window of about three updates, so V is close to
  the current `S_t`); V is never frozen by the code and the exponent stays 1/2. What it estimates differs by form:
  - `s = 0`: `S_t = g_t^2` with `g_t` variance-reduced. This is Adam's normalized step. Near the solution V is the
    noise level of the table estimator and not a curvature (finding 1 of `paper/adam/notes/v2_diag_oracle.md`); the
    step is sign-like with length `eta_t`, and the run reaches 1e-6 because `eta_t` is cooled, not because V
    adapts. The selected cooldowns stop the iterate just below 1e-6: 1e-9 is reached on 2 datasets of 13.
  - `s = 1`: near the solution `F_t >> g_t^2`, so V is the per-sample second moment of the table, which changes
    slowly and does not vanish with the gradient: the normalization of Adam is switched off there and the step is
    `eta_t mhat_t / sqrt(F_t)`, linear in `m` (SAGA with momentum in a diagonal metric, on a cooldown). In effect V is
    frozen near the solution, although the recurrence keeps running.
- **Step**: `P(V) = V^(-1/2)` entrywise, `eps = 0`, then the gauge projection. `eta_t` is a geometric cooldown, gated
  by Adam's own ratio when `s = 0`.
- **First pass**: plain minibatch Adam (reshuffled batches, `beta1 = beta2 = 0.7`), the table being filled on the way.
- What is not Adam's: the estimator fed to both moments (a table), the law of the batches (weighted, with
  importance weights), `F_t` (a statistic of the table, not of `g_t`), the gate, the gauge projection.

## 7. Where a diagonal follows, and where it cannot (status: numerical for the figures, heuristic for the reasons)

Figures: ten-seed registered medians of this note; "oracle" figures are those of
`paper/adam/notes/v2_diag_oracle.md` (Section 7 of that note: exact Hessian at the solution, not charged).

- **It follows where the diagnosis expected a matrix**: shuttle 17.5 (oracle Hessian metric 15.0, target 75), w8a 18
  with 10/10 (oracle 24.0; exact Newton with its matrix passes 25, `paper/adam/notes/v2_diag_winners.md`), mushrooms
  4.0 (oracle 17.0), ijcnn1 4.5 (best oracle 9.0), and rcv1, realsim, mnist (6.5, 6.0, 12; no oracle run). On these
  the lever was not the metric: it was the batch law (rows drawn by stored gradient norm, half through a
  permutation), the first pass used for steps, and a cooldown as fast as the gate allows (`q` = 0.24 to 0.7).
- **connect4**: the normalized step needs `lr` = 4.2e-4, the smallest selected by `tad_gate` (4.8 times below w8a's
  0.002, 360 times below the 0.15 of shuttle and rcv1; every coordinate moves by `lr` at once, and my reading is
  that many of the d = 126 features are active in each row: the row density was not measured here), and then 12
  passes; the linear floor form takes 7.5 (5.75 for
  `tad_nzb`), below the target 10 and the oracle's 9.0. A diagonal follows, but not Adam's normalization.
- **seismic**: normalized 19 to 24; the linear floor form 10.0 on its own (`tad_fi`, `tad_nz4`, `tad_nzb`), which is
  the target (10.00154) to within 0.002 pass: a tie, not a win. In `tad_floor` the good configuration of the floor
  form on seismic (`q` = 0.76 for `tad_nzb`) falls on the normalized side of the threshold, and the result is 19
  (8/10). No oracle beats 10 there either (best 11.0).
- **codrna**: normalized 10, linear floor form 5.75 to 6.25, target 4.5 (set by a method that spends no pass on
  filling a table); the oracle with the exact Hessian needs 7.5. The limit is the first pass of a table method at
  least as much as the diagonal.
- **phishing**: the diagonal cannot follow. Normalized: 41 to 46 passes on a slow cooldown (`q` = 0.925), target
  17.0; the linear floor form does not reach 1e-6 (`tad_fi` 0/10; `tad_floor`, which selects `s = 1` there, 0/10).
  Oracle: 13.5 with the exact Hessian, and the diagonal oracle metrics fail. d = 68 dense correlated features.
- **protein, sensorless**: the diagonal cannot follow: no file of this note reaches 1e-6 on any seed (sensorless:
  1e-3 after 25 to 41 passes). Oracle: 15.0 and 16.5 with the exact Hessian (sensorless with batches drawn by
  curvature in that metric); the one published method that reaches protein uses the full feature covariance.
- Why (heuristic): on the scaled track every feature has unit mean square, so no diagonal improves the condition
  number (the diagnosis measures at most a factor 1.25); what a diagonal can still do is (a) normalize, which
  handles coordinates touched by few rows, and (b) set a per-coordinate noise scale, which makes a linear step safe.
  Neither removes the correlations between dense features, which is what phishing, protein and sensorless need.

## 8. Risks an attacker would raise

1. **Two step forms behind one hyperparameter.** The eighth win (connect4) exists only because `q > 0.8` switches
   the floor on; among the thirteen datasets the tuning selects that form twice (connect4, and phishing where it
   fails). One may call this a categorical hyperparameter, or two methods in one file. Without the switch the count
   is 7 (`tad_gate`); with the floor always on it is 7 of the 10 datasets run with `c = 4` (seismic by a tie; shuttle
   and w8a fail) and 6 of 9 with `c = sqrt(b)`.
2. **Cost of the switch.** `tad_floor` no longer reaches 1e-6 on phishing (0/10; `tad_gate` 46, 10/10) and reaches
   on 8/10 seeds on seismic (19; `tad_gate` 24, 10/10): the slow normalized cooldowns are not available any more.
3. **Development data and selection among variants.** All constants listed in Section 4 as "chosen on the stage A
   datasets" were set on these thirteen datasets, and sixteen method files were compared through their ten-seed
   registered medians (the reporting seeds), not only through the tuning seeds: the count 8 is optimistic by an
   amount I cannot quantify. Under Amendment 4 it supports no claim without fresh datasets.
4. **Margins.** ijcnn1: 4.5 against 5.5 with seeds from 4.0 to 5.5; mnist 12 against 14; connect4 7.5 against 10 (9
   for the study baseline `cov32_srg`); realsim 6 against 8; rcv1 6.5 against 9. Checkpoints are every half pass up to
   8 and every pass beyond.
5. **Exact Newton (A4.6, A5.3).** By the count of passes plus matrix passes it sets 25 on w8a and 33 on protein
   (`paper/adam/notes/v2_diag_winners.md`): w8a stays a win (18). If its passes alone were the figure to beat (the
   harsher reading in that note: w8a 13, connect4 5, mushrooms 11), w8a and connect4 would be lost: 6 of 13.
6. **Tuned for 1e-6.** The cooldown stops the iterate just below the target: at 1e-9 the count is 2. On ijcnn1,
   rcv1 (`q` = 0.244) and connect4 (`q` = 0.97) the selected `q` is the last value tried on its side.
7. **One cell was not reproduced**: the same switches selected two configurations on codrna (12.5
   and 10.0, files `tad_gt` and `tad_gate`). The replicate of the whole sweep of `tad_floor` gave identical cells on
   all thirteen datasets (Section 5), so this happened once in the cells I can compare; I did not find its cause.
8. **Seconds.** Slower than the method beaten on ijcnn1 and connect4 (Section 5); pool timings only.
9. **The gate acts during the first pass too**, where `rho_t` is low because of minibatch noise, not because the
   iterate is near the solution: part of the cooldown is spent there. Not studied.
10. **No theory.** Nothing here is proved: no convergence statement for the gated cooldown, the stratified law with
    a normalized step, or the floor.

## 9. What was not checked

- Fresh datasets (stage B, anything outside stage A), `lam` ill, news20, batch sizes other than 128, the raw track.
- The timed track of the protocol; the memory figures (only noted by the engine).
- The floor form against `tad_nzb` cell by cell (the weight is `b/b = 1` here and 11.3137^2 / 128 there; on mushrooms
  seeds 10 and 11 the passes are 16, 17 against 16, 19).
- Other seeds than the registered ones (tuning 0 and 1, reporting 10 to 19): the replicate of Section 5 repeats the
  same seeds. The cause of the one discrepancy between two files with the same switches (codrna, 3.10).
- The four changes bundled in the rung `table_adam` of the ladder (Section 10) were not separated.
- `tadL0.py` (the switches of plain Adam as a method file) was not run through the registered procedure: the stored
  cells of `adam.py` are used as rung 0, on the strength of the numerical check of Section 2 (two datasets, two
  seeds each, 6 and 3 passes).
- Why the floor form fails on phishing; why the gap of the normalized form on connect4 falls in steps two passes
  long (seen in the stored curves of `tad_lazy`, not studied); the mechanism given in 3.9 for shuttle and w8a (the
  order of magnitude is derived, the causal reading was not tested).
- A switch between the two forms that would read the data or the run instead of `q` (for example the share of
  coordinates below the floor at the end of the first pass): not tried.
- The frozen second moment of 3.11 beyond one dataset and one seed.
- The oracle and winners notes were read at 21:00 (top findings and the deliverable table of the oracle note; top
  findings of the winners note) and checked for changes at 21:31; I did not verify their figures.

## 10. Ablation ladder from plain Adam to `tad_floor` (status: numerical; development results)

Every rung is one method file run by the registered procedure on the thirteen datasets (ten reporting seeds), except
`adam` and `table_adam`, whose stored cells of the repository are used (round one, same procedure). Each rung is
tuned in its own box: `adam` and `tadL1` in the box of `adam.py` (`lr` centred on 1e-3), `tadL2` with `q` added
(centred on 0.85), the others in the box of `table_adam.py`. Commands: `python3 adam/bench/drive.py submit --stage A
--methods tad_strat,tadL1,tadL2 --skip news20 --max-jobs <k> --cores 8|16 --minutes 60 --only <datasets>` (13 jobs,
21:24 to 21:44), then `python3 work/ladder.py` (which reads the cells as `dev_score.py` does). Passes + matrix passes
to 1e-6 (no rung uses a matrix pass), median of ten seeds; "f k/10": fewer than 6 seeds reach; bold: strictly below
the target (median passes of the best published method).

| dataset (target) | `adam` | `tadL1` | `tadL2` | `table_adam` | `tad_strat` | `tad_geo` | `tad_gate` | `tad_floor` |
|---|---|---|---|---|---|---|---|---|
| mushrooms (18.5) | f 0/10 | f 0/10 | f 0/10 | 26.51 | **6.502** (9/10) | **4.757** | **4.013** | **4.013** |
| phishing (17.01) | f 0/10 | f 0/10 | f 0/10 | 56.01 | 41.01 (9/10) | 46.01 | 46.01 | f 0/10 |
| codrna (4.501) | f 0/10 | 11 | 11 | 12.5 | 12 | 10 | 10 | 10 |
| shuttle (75) | f 0/10 | f 0/10 | f 0/10 | f 0/10 | **19.5** | **18** | **17.5** | **17.5** |
| ijcnn1 (5.502) | f 0/10 | 10 | 10 | 10 | 10 | **4.001** | **4.502** | **4.502** |
| protein (47) | f 0/10 | f 0/10 | f 0/10 | f 0/10 | f 0/10 | f 0/10 | f 0/10 | f 0/10 |
| w8a (98.5) | f 0/10 | f 0/10 | f 0/10 | 98.5 (6/10) | **22** (8/10) | **20** (6/10) | **18** | **18** |
| seismic (10) | f 0/10 | 45 | 37 | 63.5 | 34 | 22.5 | 24 | 19 (8/10) |
| connect4 (10) | f 0/10 | 74 | 66.5 (9/10) | 18.5 | 12.5 | 12 | 12 | **7.5** |
| sensorless (none) | f 0/10 | f 0/10 | f 0/10 | f 0/10 | f 0/10 | f 0/10 | f 0/10 | f 0/10 |
| rcv1 (9.003) | f 0/10 | 16.51 | 16.01 | 15 | **8.004** | **6.505** | **6.505** | **6.505** |
| realsim (8) | f 0/10 | 17 | 15 | 15 | **7.501** | **6.001** | **6.001** | **6.001** |
| mnist (14) | f 0/10 | 40 | 26 | 22 | **14** | **12** | **12** | **12** |
| strictly below the target (datasets run) | 0 (13) | 0 (13) | 0 (13) | 0 (13) | 6 (13) | 7 (13) | 7 (13) | 8 (13) |

What each rung changes, and what it gives:

| rung | change from the rung before | datasets reaching 1e-6 | better than the target | main effects |
|---|---|---|---|---|
| `adam` | plain minibatch Adam (`beta` = 0.9, 0.999; `lr / (1 + t/t_0)`) | 0 | 0 | no dataset reaches 1e-6 |
| `tadL1` | `g_t` = SAGA table estimator (table filled at `W_0`) | 7 | 0 | codrna 11, ijcnn1 10, rcv1 16.5, realsim 17, mnist 40, seismic 45, connect4 74 |
| `tadL2` | geometric cooldown `lr q^passes`, `q` tuned | 7 | 0 | mnist 40 to 26, seismic 45 to 37, connect4 74 to 66.5 |
| `table_adam` | `beta1 = beta2 = 0.7`, `eps = 0`, gauge projection, its own box (round one) | 10 | 0 | adds mushrooms 26.5, phishing 56, w8a 98.5 (6/10); connect4 18.5; seismic 37 to 63.5 |
| `tad_strat` | stratified batches, half drawn by stored gradient norm | 11 | 6 | adds shuttle 19.5; mushrooms 6.5, w8a 22 (8/10), rcv1 8.0, realsim 7.5, connect4 12.5; mnist 14.001 against 14.00x (a tie counted as better) |
| `tad_geo` | table filled during the first pass (plain Adam steps) | 11 | 7 | ijcnn1 10 to 4.0, mnist 14 to 12, rcv1 6.5, realsim 6.0, mushrooms 4.8, seismic 34 to 22.5; w8a 20 but 6/10 |
| `tad_gate` | cooldown gated by `rho_t < 0.45` | 11 | 7 | w8a 18 with 10/10, mushrooms 4.0; ijcnn1 4.0 to 4.5; seismic 24 |
| `tad_floor` | `F_t` added to `S_t` when `q > 0.8` | 10 | 8 | connect4 12 to 7.5; phishing 46 to "no seed reaches"; seismic 19 (8/10) |

Reading: the table estimator is what lets Adam reach 1e-6 at all (0 to 7 datasets); the batch law is the largest
single step in the count (0 to 6, shuttle and w8a among them); the first pass used for steps decides ijcnn1 and makes
mnist a clear win; the gate makes w8a firm; the floor adds connect4 and removes phishing from the datasets reached.
The rung `table_adam` bundles four changes (momentum pair, `eps`, gauge, box) that were not separated here.

## 11. Operations

- Jobs: all through the driver of the private copy; none is queued or running at the end (checked at 21:57).
- At about 20:40 seven jobs of mine were queued or running for about 30 s, one above the cap of six; I cancelled
  one of them (rcv1, `tad_nz`), which is why that cell does not exist. At 21:21 I cancelled a second job of mine
  (mnist, `tad_nz4` and `tad_nzb`) after its `tad_nz4` cell was written, to free a slot: no `tad_nzb` cell on mnist.
- The engine `_tad.py` was edited while one job ran (sensorless, `tad_lazy`, before 20:32): the driver did not stamp
  that cell; it is superseded by the cells of `tad_geo`. No file was edited during the final, ladder or replicate
  sweeps.
- Nothing outside this note and `adam/dev2/design_adam_diag/` was written in the repository; no git command that
  changes the repository was run.

# Part II: second agent of the lineage (23 Dec 2026, from 22:55)

Every figure of Part II is a **development result** (A4.2). Kinds: "tuning seeds" = seeds 0 and 1, runs with the
stall rule of the tuning, budget 100 passes, grids of my own (not the registered box); "one run"; "ten-seed median
of the registered procedure" (mine, or the evaluator's: said each time). All runs: cluster jobs from the private
copy of the lineage (`python3 adam/tools/cluster.py submit|run ... -- python3 work/<script> ...`); nothing was
computed on the session's machine. Files: `adam/dev2/design_adam_diag/` (`_ad_u.py`, `_ad_v.py`, `ad_x.py`,
`ad_y.py`, `ad_bound.py`, `ad_gatev.py`, `ugrid.py`, `top.py`, `check_adam_v.py`, `lowtrace.py`).

## 12. What the second agent started from

- **The targets moved.** Added published baselines measured by the evaluator (scoreboard of 22:52 and
  `dev_score.py` of the evaluator's copy at 22:57): mushrooms 13.18, phishing 12.54, connect4 7.085 (a subsampled
  Newton method of the lineage base_published), shuttle 74.61, protein 32.75, w8a 20.68; the others unchanged
  (codrna 4.501, ijcnn1 5.502, seismic 10, rcv1 9.003, realsim 8, mnist 14; sensorless: none reaches).
  Consequence: `tad_floor` (connect4 7.5) is not better on connect4 any more. Its count is 7, the seven datasets of
  `tad_gate`; the second step form of `tad_floor` now wins nothing.
- **The auditor's verdict on `tad_floor`: doubt** (the tuned `q` carries a switch between two step forms, a third
  tuned choice). Way out named by the auditor: one file per form, or a rule in place of the threshold.
- **A fact the first agent's note has wrong** (Section 7, "phishing: the diagonal cannot follow"): `adam_visit`
  (lineage design_adam_sparse; diagonal, linear step) reaches phishing in 12 passes, seismic in 5, connect4 in 5.5
  (evaluator's ten-seed medians). The auditor adds that its scalar limit does as well on phishing. So the linear
  form loses in `tad_floor` because of its estimator and its coupling to the cooldown, not because it is diagonal.

## 13. One step form: Adam's rate bounded from below by a linear rate (engine `_ad_u.py`, then `_ad_v.py`)

**Definition.** Everything of `tad_gate` is kept (recurrences with `beta1 = beta2 = 0.7`, exponent 1/2, `eps = 0`,
gauge, table filled during a first pass of plain Adam steps, stratified batch with the law `gradnorm`, cooldown
gated by `rho_t < 0.45`). One change in the step:

    W_{t+1} = W_t - gauge( mhat_t o P_t ),
    P_t = max( eta_t / sqrt(Vhat_t),  gam / (sqrt(F_t) + sqrt(mean F_t)) )          (entrywise)

`F_t = (1/n) sum_i R_ik^2 x_ij^2` is the per-sample second moment read off the table (the statistic of the second
form of `tad_floor`; no charge, its time is counted), `mean F_t` its mean over the `K d` entries. `gam` is tuned
with `lr`; the factor of the cooldown is no longer tuned: `q = 0.7`. With `gam = 0` the engine is `tad_gate` with
`q = 0.7`, bit for bit (Section 13.1).

**What the bound does (numerical, one run per line, Section 16; the opposite of what I expected when I wrote it).**
The bound is active at the START of a run, where the gradient is large: a normalized step moves every coordinate
by at most `eta_t`, and on dense correlated data `eta_t` must be tiny (5e-4 on connect4), so the first passes are
slow; the linear step `gam mhat / (sqrt F + ...)` is larger there and does the first decades. As the gradient
shrinks the linear step falls under the normalized one and the run ends as `tad_gate` does, on the gated cooldown.
On connect4 the bound holds on 97 % of the moving coordinates in the first pass, 58 % in the second, 15 % in the
third and none afterwards; on phishing on all of them for twelve passes; on w8a, shuttle and mushrooms (selected
`gam` small) on none: there the method is `tad_gate`. So the method is "a momentum table step in a diagonal metric
while the gradient is large, Adam's normalized step afterwards", decided coordinate by coordinate by a maximum,
with no switch.

**Why `q` can be fixed (numerical, tuning seeds, Section 15).** The datasets where only the normalized step works
(w8a, shuttle) need a slow cooldown: `q = 0.4` reaches on neither, `q = 0.7` gives 17 and 17.5. The datasets that
selected a fast cooldown in `tad_gate` (ijcnn1 0.244, rcv1 0.244, realsim 0.4) are those where the linear start
makes the cooldown unimportant (ijcnn1 3.5 at `q = 0.7` with the bound, 7.5 without it). `q = 0.7` is therefore a
constant chosen on these datasets, and it costs mushrooms 5.5 instead of 4.0.

**Label: strict, with this qualification (A5.1 b).** The three recurrences run unchanged in every configuration
(`beta1 = beta2 = 0.7`, `S_t = g_t o g_t`, exponent 1/2); V enters the step through a clipped rate. On the
coordinates and updates where the bound is active the step does not depend on V: it is momentum SAGA in the
diagonal metric `sqrt(F) + sqrt(mean F)`. That is most of the first one to twelve passes on phishing, codrna,
seismic, ijcnn1, connect4, and a minority of coordinates on rcv1 and mnist (Section 16). Where the bound is never
active (w8a, shuttle, mushrooms) the method is Adam's normalized step fed by a table, with the reading of Section 6:
V is the noise level of the estimator and the run reaches 1e-6 because `eta_t` is cooled.

### 13.1 Check against plain Adam (rule 1a) — status: numerical

`python3 adam/tools/cluster.py run -c 4 -t 8 -n design_adam_diag-q -- bash -c "python3 work/check_adam_v.py
phishing 6 && python3 work/check_adam_v.py shuttle 3"` (23:11; seeds 10 and 3, `stop_gap = 0`):
- `_ad_v.ADAM` against `adam/bench/methods/adam.py`, `lr = 0.02`: phishing 518 updates both, largest entrywise
  difference of the final iterates 2.2e-16 on both seeds (largest entry 0.76), recorded gaps differing by at most
  5.0e-17; shuttle 1019 updates both, 1.3e-15 and 8.9e-16 (largest entry 3.69), gaps within 1.4e-17.
- `_ad_v.TABLE_ADAM` against `table_adam.py`, `(0.016, 0.75)`: phishing 431 updates both, 2.7e-15 and 6.0e-15;
  shuttle 679 updates both, 1.3e-14 and 1.7e-14; gaps within 1.0e-16.
- the switches of `tad_gate.py` in `_ad_v` (`visit` off, `low` none) against `tad_gate.py` (engine `_tad.py`),
  `(0.016, 0.7)`: phishing 523 updates, shuttle 1021 updates, difference of the final iterates and of the gaps
  exactly 0 on both seeds: the new engine with its new switches off is the first agent's engine.
- Not checked: `_ad_u.py` by the same script (it differs from `_ad_v.py` by the absence of `visit` and `first`;
  on mushrooms, seeds 0 and 1, `ad_x` with `gam = 0, q = 0.4` and `tad_gate` give the same passes, 4.0 and 4.0,
  and the same final gaps 6.4e-7 and 1.0e-6: one configuration).

## 14. Importance weights that are exact under reshuffling, for a stratified batch (switch `visit` of `_ad_v.py`)

The batch of `tad_gate` is the sampler `strat` of the frozen `_wcs.py`: `b_u = 64` rows walk through a permutation,
`b_c = 64` are drawn with probabilities `p_i` (law `gradnorm`), and every draw of row `i` gets the weight
`1/(n Q_i)`, `Q_i = (b_u/b)/n + (b_c/b) p_i`. That density is right when the permutation half is a uniform sample
of all the rows. Under reshuffling it is not: the permutation half is a uniform sample of the set `U` of the rows
the running permutation has not reached yet (`n_U` rows). The lineage design_adam_sparse found this bias for plain
reshuffled SAGA and removed most of it with its "visit weights" (weight `n_U/n` on the correction; the term of the
visited rows is dropped). For a stratified batch the bias can be removed entirely, because the importance half
reaches the visited rows:

    Q_i = (b_c/b) p_i + (b_u/b) 1[i in U] / n_U,
    g_t = Gbar + lam W + (1/b) sum_draws (r_i(W) - R_i) x_i^T / (n Q_i).

Status: **derived** (not written as a proof): given the past, a row of `U` is drawn by the permutation half with
probability `b_u/n_U` and by each importance draw with probability `p_i`, a visited row by the importance draws
only; the estimator is the balance-heuristic combination of the two samples, so its conditional expectation is
`Gbar + lam W + (1/n) sum_i (r_i(W) - R_i) x_i^T`, the full gradient, up to the without-replacement correction of
the permutation half (which the weights of `_wcs.py` ignore as well). A row with `p_i = 0` that the permutation
has already passed is never drawn and its correction is lost: with the law `gradnorm` that is a row whose stored
residual is exactly zero. The weights of a visited row can be large (`1/(n (b_c/b) p_i)`): no clipping was added
and no divergence was traced to it, but this was not studied. The permutation of the sampler covers the rows in two
passes of gradients (64 rows per update).

Effect (numerical, tuning seeds, `q = 0.7`, best configuration of each grid, passes on seeds 0 / 1; grids of
Section 15): connect4 7.5 / 7.5 -> 5.5 / 5.5; ijcnn1 5.5 / 5.5 -> 3.5 / 3.5; seismic 10 / 10 -> 9 / 9; phishing
12 / 14 -> 9 / 13 (and 12 / 12 at the neighbouring `lr`); codrna 6 / 6.5 -> 5 / 6; with the bound off (`gam = 0`,
the normalized step alone): connect4 12 / 12 -> 7.5 / 8, ijcnn1 7.5 / 7.5 -> 5.5 / 5.5, shuttle 17 / 18 -> 17 / 17,
w8a 17 / 17 -> 18 / 17, mushrooms 5.5 / 5.5 -> 5.5 / 5. It helps or leaves unchanged on every dataset tried, and
it is what makes connect4 a win again. The first pass of `adam_visit` (table mean plus share of unseen rows times
the minibatch gradient; switch `first = "visit"`) was tried in place of the plain first pass: better on seismic
(7 / 7 against 9 / 9) and w8a (16 / 16 against 18 / 17), worse on phishing (41 / 19 against 9 / 13) and ijcnn1
(4 / 4 against 3.5 / 3.5); not kept, because phishing is the dataset on the edge of its target.

### 14.1 Monte Carlo check of the weights (status: numerical)

`python3 work/check_weights.py 150000 <floor>` (job `design_adam_diag-cw`, 23:27; no data: a law `p` proportional
to a Gamma(1/2) variable plus a floor, `n = 400`, `b = 32`, a fixed vector `delta` with mean `mu`; 150000
independent samplers; the mean over the samplers of `(1/b) sum_draws delta_i / (n Q_i)` at the update `k` of the
first permutation, which has 25 updates). Two vectors: `delta` itself, and a "table-like" one that is zero on the
rows the permutation has already passed (the situation of a table: fresh rows have a small correction), whose
exact mean is `(1 - k b_u / n) mu`.

| law floor 0.1 (`mu` = 0.08596) | k = 0 | k = 5 | k = 12 | k = 20 | k = 24 |
|---|---|---|---|---|---|
| exact mean of the table-like vector | 0.08596 | 0.06877 | 0.04470 | 0.01719 | 0.00344 |
| weights of `_wcs.py` (`1/n`) | 0.08613 | 0.06501 | 0.03229 | -0.00041 | -0.01683 |
| weights of `_ad_v.py` (`1[U]/n_U`) | 0.08613 | 0.06943 | 0.04323 | 0.01720 | 0.00346 |

Standard errors 0.0019 to 0.0027. The weights `1/n` are off by 6 standard errors at mid-permutation and give the
wrong sign at its end; the new weights agree with the exact value within one standard error at every `k`. With the
floor 0.001 (heavier weights) the same picture: `1/n` gives 0.0352, 0.0018, -0.0156 against 0.0475, 0.0183, 0.0037
at `k` = 12, 20, 24; the new weights 0.0457, 0.0182, 0.0037. For the vector that does not depend on the past both
weightings are unbiased on average, as they must be; with the floor 0.1 all ten estimates are within 1.1 standard
errors of `mu`; with the floor 0.001 the estimate at `k = 24` is 2.3 standard errors above `mu` for the old weights
and 2.4 for the new ones, on the same random streams (my reading: a shared fluctuation of a heavy-tailed estimator
whose standard error is itself unreliable; not established).

## 15. Grids on the tuning seeds (status: numerical; seeds 0 and 1; passes to 1e-6 on seed 0 / seed 1)

Jobs `design_adam_diag-e1-*` (engine `_ad_u.py`, no `visit`; 23:02), `-e2-*` and `-e3-*` (engine `_ad_v.py`;
23:09 and 23:12). Command of one block: `python3 work/ugrid.py <datasets> '<base switches>' lr=... gam=...
[--method ad_x|ad_y]`; summary by `python3 work/top.py <logs>`. Grids: e1 `lr` in {0.0005, 0.002, 0.008, 0.032,
0.128, 0.512} x `gam` in {0, 0.0156, 0.0625, 0.25, 1, 4}; e2 `lr` in {0.0005, 0.002, 0.008, 0.032, 0.128} x `gam`
in {0, 0.0625, 0.25, 1, 4}; e3 (rcv1, realsim, mnist) `lr` in {0.0005, 0.008, 0.128} x `gam` in {0.0625, 0.25, 1}.
Best configuration `(lr, gam)` of each grid; "none" = no configuration reaches on both seeds.

| dataset (target) | bound off, old weights (`tad_gate`, q = 0.7) | bound, old weights | bound + exact weights (`ad_bound`) |
|---|---|---|---|
| mushrooms (13.18) | 5.5 / 5.5 (0.008) | 6.5 / 5.5 (0.008, 0.0156) | 5.5 / 5 (0.008, 0) and 6.5 / 5 (0.008, 0.0625) |
| phishing (12.54) | none | 12 / 14 (0.0005, 1) | 9 / 13 (0.002, 1); 12 / 12 (0.0005, 1) |
| codrna (4.501) | 10 / 11 (0.128) | 6 / 6.5 (0.0005, 4) | 5 / 6 (0.032, 4) |
| shuttle (74.61) | 17 / 18 (0.128) | 17 / 18 (0.128, 0.0156) | 17 / 17 (0.128, 0.0625) |
| ijcnn1 (5.502) | 7.5 / 7.5 (0.008) | 5.5 / 5.5 (0.0005, 1) | 3.5 / 3.5 (0.0005, 0.25) |
| protein (32.75) | none | none (best final gap 8.7e-5) | not run |
| w8a (20.68) | 17 / 17 (0.002) | 27 / 23 (0.032, 0.0156); at (0.002, 0.0156): fails / 19 | bound off: 18 / 17 (0.002); every `gam >= 0.0625` fails |
| seismic (10) | none | 10 / 10 (0.008, 1) | 9 / 9 (0.002, 1) |
| connect4 (7.085) | 12 / 12 (0.0005) | 7.5 / 7.5 (0.0005, 0.0625) | 5.5 / 5.5 (0.0005, 0.0625) |
| sensorless (none reaches) | none | none (best final gap 2.0e-4) | not run |
| rcv1 (9.003) | 15 / 15 (0.128; grid cut short) | grid cut short | 7.5 / 7.5 (0.0005, 0.25) |
| realsim (8) | 7.5 / 7.5 (0.008) | 7 / 7 (0.0005, 1) | 5 / 5 (0.0005, 0.25) |
| mnist (14) | 12 / 13 (0.008) | 12 / 12 (0.008, 0.0625) | 12 / 12 (0.008, 0.25) |

Other blocks of the same jobs: `q = 0.4` instead of 0.7 (old weights): shuttle none, w8a none without the bound
(46 / 63 with it), mnist 16 / 15, mushrooms 4.5 / 4, the linear datasets unchanged; two-way controller of the first
agent (`schedule ctrl`) instead of the gate: the same best figures within one pass, w8a 20 / 18.

Reading. (i) On the tuning seeds the last column is below the target on 10 datasets (mushrooms, shuttle, ijcnn1,
w8a, seismic, connect4, rcv1, realsim, mnist, and phishing by 11 or 12 against 12.54), not on codrna (5.5 against
4.5), protein and sensorless. This is a count on two seeds and on grids that are not the registered box: the
evaluator's count is the one that holds (Section 17). (ii) **w8a tolerates no linear part**: `gam = 0.0156` already
costs a seed, `gam >= 0.0625` fails. The registered box of `ad_bound` therefore starts at `gam = 0.0039` (coarse
values 0.0039, 0.0625, 1; ratio 16), where one run on seed 0 gives 17.0 with the bound never active (Section 16).
(iii) mushrooms, shuttle and w8a are won by the normalized step alone, phishing, seismic and codrna are reached by
the bound alone; ijcnn1, connect4, realsim, rcv1 are better with both.

## 16. Where the bound is active, and how far the runs go beyond 1e-6 (status: numerical, one run per line)

`python3 work/lowtrace.py <dataset:lr:gam> ...` (job `design_adam_diag-lt`, 23:17; method `ad_bound`, seed 0,
budget 40 passes, stop at 1e-9, no stall rule). Share of the moving coordinates on which the bound is active (the
step there does not depend on V), averaged over the updates of each window of `n/b` updates:

| run (lr, gam) | 1e-6 | 1e-9 | share on the bound, by window |
|---|---|---|---|
| connect4 (0.0005, 0.0625) | 5.5 | not in 40 (7.2e-8) | [0,1) 0.97, [1,2) 0.58, [2,3) 0.15, then 0.00 |
| phishing (0.0005, 1) | 12.0 | not in 40 (2.7e-7) | 1.00 up to 12, [12,16) 0.96, [16,24) 0.38, [24,40) 0.20 |
| phishing (0.002, 1) | 9.0 | not in 40 (2.5e-7) | 1.00 up to 3, [4,6) 0.95, [6,8) 0.62, then 0.18 |
| ijcnn1 (0.0005, 0.25) | 3.5 | 7.5 | [0,2) 1.00, [2,3) 0.69, [3,4) 0.01, then 0.00 |
| seismic (0.002, 1) | 9.0 | not in 40 (2.8e-9) | 1.00 up to 3, [3,4) 0.96, [4,6) 0.62, [6,8) 0.17, then at most 0.05 |
| mushrooms (0.008, 0.0039) | 5.5 | 13.0 | 0.00 throughout |
| mushrooms (0.008, 0.0625) | 6.5 | 13.0 | at most 0.06 |
| w8a (0.002, 0.0039) | 17.0 | not in 40 (1.5e-7) | 0.00 throughout |
| shuttle (0.128, 0.0625) | 17.0 | not in 40 (5.9e-8) | 0.00 up to 24, then at most 0.06 |
| codrna (0.032, 4) | 5.0 | 16.0 | 1.00 up to 3, [4,6) 0.66, then about 0.35 |
| rcv1 (0.0005, 0.25) | 7.5 | 12.0 | [0,1) 0.65, [1,2) 0.41, [2,3) 0.24, [3,4) 0.15, then at most 0.06 |
| mnist (0.008, 0.25) | 12.0 | 22.0 | [0,1) 0.45, [1,2) 0.15, [2,3) 0.13, then at most 0.04 |

The tail is still the tail of `tad_gate`: where the run ends on the gated cooldown with a small `eta_t` it freezes
between 1e-7 and 1e-9 (connect4, phishing, w8a, shuttle). The bound does not repair this, because near the solution
the linear step is the smaller of the two. Task (2) of the lineage (a step law that keeps converging) is open.

## 17. Submissions and the evaluator's figures (ten-seed medians of the registered procedure, the evaluator's runs)

Two submissions, both label strict, both diagonal, no matrix pass, engine `_ad_v.py`:
`1223-231456_design_adam_diag_ad_bound` (23:14) and `1223-231519_design_adam_diag_ad_gatev` (23:15).
Read with `(cd <the evaluator's copy> && python3 adam/tools/dev_score.py --methods ad_bound,ad_gatev)` at 23:38;
passes + matrix passes to 1e-6 (no matrix pass anywhere), [min, max] over the ten seeds, every cell 10/10 unless
said; `*` = strictly below the target. `tad_gate`: the first agent's own registered sweep (Section 10; not
re-measured by the evaluator), for the ladder.

| dataset (target at 23:38) | `tad_gate` (first agent's sweep) | `ad_gatev` = + exact weights | `ad_bound` = + lower bound, q fixed | selected `(lr, gam)` of `ad_bound` |
|---|---|---|---|---|
| mushrooms (13.18) | 4.013* | 4.008* [3.5, 5.5] | 5.01* [4.5, 5.5] | (0.0095, 0.0016) |
| phishing (12.54) | 46.01 | 44.01 [42, 49] | 16.51 [9.0, 29] | (0.0012, 1.0) |
| codrna (4.501) | 10 | 8.001 [6.0, 14] | 5.002 [4.5, 7.5] | (0.027, 2.52) |
| shuttle (74.61) | 17.5* | 17* [16, 18] | 17* [17, 18] | (0.152, 0.025) |
| ijcnn1 (5.502) | 4.502* | 3.751* [3.5, 4.0] | 3.502* [3.0, 4.0] | (0.00059, 0.40) |
| protein (32.75) | fails 0/10 | not finished at 23:38 | fails 0/10 | (0.032, 0.0625) |
| w8a (20.68) | 18* | 16.5* [15, 21] | 17* [17, 19] | (0.0012, 9.7e-5), edge of the values tried |
| seismic (10) | 24 | 23.5 [19, 32] | 8.5* [8, 9.0] | (0.0034, 1.0) |
| connect4 (7.085) | 12 | 7.251 [7.0, 8.0] | 4.002* [4.0, 4.5] | (2.6e-5, 0.0625) |
| sensorless (none reaches) | fails 0/10 | fails 0/10 | fails 0/10 | (0.512, 0.0039) |
| rcv1 (9.003) | 6.505* | 6.003* [6.0, 6.5] | 6.004* [6.0, 6.0] | (0.00021, 0.40) |
| realsim (8) | 6.001* | 6.001* [6.0, 6.0] | 5* [5.0, 5.0] | (0.0017, 0.40) |
| mnist (14) | 12* | 11* [11, 12] | 12* [12, 13] | (0.0095, 0.0016) |
| **better** | 7 | **7** (12 cells read) | **9** (13 cells) | |
| at 1e-9 | 2 (as `tad_floor`) | 3 | **5** (mushrooms 13.0, ijcnn1 7.75, rcv1 10, realsim 13, mnist 22) | |
| default rule against the tuned published best | 2 | 1 | **4** (mushrooms 6.5, ijcnn1 5.0, realsim 7.5, mnist 12) | |

**Count of the evaluator: `ad_bound` is better than the best published method on 9 of the 13 counted datasets**
(`dev_score.py` of the evaluator's copy: "9 of 14 datasets (13 run)", the same against published and study baselines
together; 5 at 1e-9; default rule 4), as one of about fifty submissions of twenty lineages on these datasets
(A6.4); `ad_gatev` on 7. Not better: phishing (16.5 against 12.54, seeds from 9 to 29), codrna (5.0 against 4.5),
protein and sensorless (no seed reaches). Best figure of the scoreboard at the time of reading, to my knowledge
(scoreboard of 23:17 plus these cells): connect4 4.002 (4.176 before), realsim 5.0 (5.501 before) for `ad_bound`,
mnist 11 (12 before) for `ad_gatev`; mushrooms 4.008 equals the 4.013 of `tad_floor`.

**The ladder inside the lineage** (each step one change, registered procedure; the first column comes from the
first agent's copy, the two others from the evaluator's): the exact weights improve or leave unchanged every
dataset that is reached (connect4 12 to 7.25, codrna 10 to 8, ijcnn1 4.5 to 3.75, w8a 18 to 16.5, mnist 12 to 11,
rcv1 6.5 to 6.0, shuttle 17.5 to 17) and change no count (connect4 stops at 7.25 for a target of 7.085). The lower
bound with `q` fixed adds seismic (23.5 to 8.5) and connect4 (7.25 to 4.0), brings phishing from 44 to 16.5 and
codrna from 8 to 5 (neither a win), improves realsim (6 to 5), and costs mushrooms 4.0 to 5.0, mnist 11 to 12,
w8a 16.5 to 17 (the price of the fixed `q` and of a non-zero `gam`).

**Seconds** (loop seconds to 1e-6, median over the seeds, pool timings of the evaluator's jobs for `ad_bound` and of
the stored or evaluator's cells for the method beaten: loose, not the timed track). Faster than the method beaten:
w8a 2.7 s against 3.7 s (`bp_ssn_bns`). About equal: mushrooms 0.11 s (0.075 s in my copy) against 0.077 s
(`bp_ssn_bns_c20`), rcv1 6.9 s against 6.6 s (`sketchysaga_nys`). Slower: ijcnn1 0.24 s against 0.070 s
(`sketchysaga_ssn`), seismic 1.45 s against 0.39 s (`sketchysaga_ssn`), shuttle 1.47 s against 0.60 s
(`bp_ssn_bns`), connect4 0.91 s (0.60 s in my copy) against 0.54 s (`bp_ssn_bns_c20`). realsim 8.8 s against 13.6 s
and mnist 11.0 s against 116 s (stored cells of `sketchysaga_nys` and `sketchysaga_ssn`). So in seconds the method
is better on 3 or 4 of its 9 datasets, not on 9. Per update it does one squared back-projection more than
`tad_gate` (the statistic F), which the harness does not charge.

## 18. `lam = 1e-2/n` (stage B), `ad_bound`, my own runs of the registered procedure

`python3 adam/bench/drive.py submit --stage B --methods ad_bound --only <datasets> --max-jobs 5|6 --cores 8
--minutes 60` (23:27 and 23:34), then `python3 adam/tools/dev_score.py --methods ad_bound --lam ill`.
RESULTS_STAGE_B

## 19. What was tried and did not work (status: numerical, tuning seeds unless said)

- **Two-way controller in place of the gate, for the tail** (`schedule ctrl`: warm `eta` up when `rho_t >= theta`;
  job `design_adam_diag-tail`, 60 passes, stop at 1e-9): passes to 1e-6 within one pass of the gate on the seven
  datasets tried, and no run reaches 1e-9 that the gate does not reach (connect4 5.3e-8 against 6.2e-8 after 60
  passes, w8a 2.8e-8 against 1.1e-7, shuttle and phishing unchanged; seismic 59 / 20 against none / 18).
- **Momentum pairs** (job `design_adam_diag-b1`, `-b2`; `theta` scaled to the same multiple of the noise level of
  `|mhat|/sqrt(vhat)`, 0.245): `(0.9, 0.9)` improves shuttle (12 / 12 against 17 / 17) and loses w8a (22 / 25
  against 19 / 17 on the same grid, target 20.68); phishing 31 / 13 against 9 / 13; elsewhere within half a pass.
  `(0.9, 0.99)`: w8a and mushrooms no longer reach. `(0.7, 0.7)` is kept.
- **A faster fixed cooldown** (`q = 0.4`): shuttle and w8a no longer reach (Section 15).
- **The first pass of `adam_visit`** (Section 14): helps seismic and w8a, hurts phishing and ijcnn1; not kept.
- **A linear part on w8a**: any `gam >= 0.0156` costs seeds (Section 15); the method wins w8a only because its box
  lets `gam` vanish (selected 9.7e-5, at the edge of the values tried).
- **Not tried, for lack of time**: a low-rank or matrix metric in the bound (task 3: phishing, protein, sensorless
  are not reached or not won by any diagonal form of this lineage; the lineages cheapcurv, merge_strict and
  merge_free cover these datasets with a matrix second moment); a rule for `gam` or `lr` from statistics of the
  data (the lineage stepfree reports that the curvature alone does not set the step of a table-fed Adam).

## 20. Risks an attacker would raise, and what was not checked

1. **Development data, many tries.** Every constant of `ad_bound` named in its docstring as chosen on these
   datasets was chosen on them (`q = 0.7`, the box centres, the ratio 16), on seeds 0 and 1; the 9 is the count of
   one submission among about fifty of twenty lineages on the same thirteen datasets. No fresh dataset was run.
2. **Is it one form or a union?** One formula, no branch; but the selected configurations fall in two groups:
   `gam` negligible (w8a 9.7e-5, mushrooms and mnist 0.0016, shuttle 0.025: the bound is never or almost never
   active and the method is `tad_gate` with `q = 0.7`) and `lr` small with `gam` of order 0.1 to 1 (connect4,
   ijcnn1, rcv1, realsim, seismic: the first passes are a linear table step). The tuning picks the group, as the
   tuned `q` of `tad_floor` picked a form. The difference: both hyperparameters are step lengths of one formula,
   the family is continuous, and four datasets (ijcnn1, connect4, realsim, rcv1) are better with both parts than
   with either (Section 15). An auditor may still read `gam` as a switch.
3. **Where the bound is active the step does not use V** (Section 16): on phishing, codrna, seismic for most of the
   run; on ijcnn1 and connect4 for the first two or three passes of 3.5 and 4.
4. **Margins.** seismic 8.5 against 10; w8a 17 [17, 19] against 20.68, with `gam` at the edge of the values
   tried; mnist 12 [12, 13] against 14; the other six wins have a factor 1.5 or more.
5. **The tail.** 1e-9 is reached on 5 datasets of 13; on connect4, w8a, shuttle and phishing the runs stall between
   1e-7 and 1e-8 (Section 16); seismic needs 44.5 passes.
6. **The weights of visited rows are unbounded** (`1/(n (b_c/b) p_i)`, Section 14): no defensive uniform share was
   added; no failure was traced to it; not studied.
7. **Seconds**: better on 3 or 4 datasets only (Section 17), pool timings.
8. **Not checked**: the timed track; memory; news20; batch sizes other than 128; the raw track; the cells of
   `ad_bound` in my copy against the evaluator's beyond mushrooms, phishing and ijcnn1 (identical figures on these
   three); a proof of the unbiasedness of Section 14 (a derivation and a Monte Carlo check only); why phishing is so
   irregular over the seeds (9 to 29 passes); the engine `_ad_u.py` against `adam.py` by the script (Section 13.1).
