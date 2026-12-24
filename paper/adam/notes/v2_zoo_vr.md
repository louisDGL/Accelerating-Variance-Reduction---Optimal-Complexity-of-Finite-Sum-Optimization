# Second round, lineage zoo_vr: variance-reduced estimators inside Adam (round 1 of the lineage)

Written on 23 Dec 2026 from 22:50, as the work went. Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2). Kinds of figures: "one run"; "seeds below 10"; "ten-seed median, mine" (the
registered procedure `run.py tune` run by the driver of the private copy of zoo_vr: tuning on seeds 0 and 1, then
seeds 10 to 19; printed by `python3 adam/tools/dev_score.py --methods <m>` from the root of that copy, or by
`python3 work/est_table.py <m1,m2,...>` which only reformats that output); "evaluator's" (the scoreboard of the shared
evaluation folder). Status labels: proved, derived, numerical, heuristic, open, refuted. Targets are those printed
by `dev_score.py` at 23:15, i.e. the stored best published method **lowered by the published methods added during
the round** (at that time `bp_ssn_bns` and `bp_ssn_bns_c20` of the lineage base_published: mushrooms 13.18,
phishing 12.54, shuttle 74.61, protein 32.75, w8a 20.68, connect4 7.085).

## 0. Overview

**Question (A6.2 b).** With the step and the second moment of `adam_visit` held fixed (diagonal per-sample second
moment read off the table, beta = (0.9, 0.99), relative epsilon, constant step, the same two tuned hyperparameters
and box), which estimator of the gradient should feed Adam's first moment?

**Answer (numerical, ten-seed medians, mine; table in Section 3).** Of the nine estimators compared, the
**visit-weighted reshuffled table** (the estimator of `adam_visit`) is the best or tied on every dataset where any
of them reaches, except ijcnn1 (frozen-mean table "avrg" 3.5 against 4.0) and mushrooms (not measured for the plain
visit table in my tree; 17.5 with 8/10 in the author's). In order: visit > avrg (frozen pass mean, AVRG-type) >
plain SAGA correction under reshuffling > SAGA with independent batches > loopless SVRG with stored residuals >
PAGE; SAG's average and STORM-type recursive momentum (MARS with gamma = 1) reach 1e-6 on none of the five or six
datasets run (SAG reaches on ijcnn1 only, 31.5). The estimators that pay two gradients per sample (PAGE, STORM) or a
full pass per refresh (SVRG) lose by factors 2 to 5 in passes.

**Can the visit weights be improved?** Two principled changes lose: a weight corrected for a linear drift of the
iterate within the pass (`visit_lin`), and a conditionally unbiased estimator that spends 16 rows of each batch on
rows already visited in the pass (`visit_u`). What gains is the **importance part of the batch law of
`adam_curv_psi`** (lineage design_adam_curv; a mixture of a permutation block and draws proportional to a curvature
proxy times `|x_i|^2`, with balance-heuristic weights that reduce to the visit weight without draws): on the six
datasets whose squared row norms are dispersed (psi >= 1/2) it takes the diagonal method from "fails" to
**shuttle 15.5, w8a 20.0 (9/10), sensorless 56** (no published method reaches sensorless) and lowers mushrooms
(11.0), connect4 (3.5); on phishing and codrna (psi 0.10 and 0.02) it loses badly (23 against 12; 14 against 4.5),
because the draws of already visited rows enter with weights `1/(n b_imp p_j)` that are large when `b_imp` is small
(one draw per batch on codrna). An "importance refresh" variant that lets the drawn rows enter only through the
table mean (`visit_ir`) does not lose on phishing and codrna but loses w8a.

**Method of the lineage: `zv_vi`** (strict; `adam/dev2/zoo_vr/zv_vi.py`, engine `_zv_est.py`): `adam_visit` with
the importance part switched on when psi >= 1/2 (the coefficient of variation of `|x_i|^2` is at least 1; the
threshold was chosen after seeing the cells: adjusted on these datasets). No matrix pass, no second-order primitive,
runs on dense and sparse data. Its cells are by construction those of `zv_e_visit_imp` (psi >= 1/2) and of
`adam_visit` (psi < 1/2): checked bit for bit (Section 2). Submitted at 23:13 (`1223-231357_zoo_vr_zv_vi`).
**Evaluator's cells (all 13 run at 23:52, read with `dev_score.py` in the evaluator's tree; the scoreboard file and
the feedback file had not been refreshed at 00:01): mushrooms 11.01*, phishing 12*, codrna 4.501 (tie, not
better), shuttle 15.5*, ijcnn1 4*, protein not reached (0/10), w8a 20* (9/10), seismic 6.501*, connect4 3.5*,
sensorless 56*, rcv1 6.506*, realsim 5.501*, mnist 12.5* (ten-seed medians of passes; matrix passes 0): better on
11 of 13; at 1e-9 on 7; default rule against the tuned published best on 6.** The evaluator's figures equal mine
on every cell both have. Fragile cells: w8a (9/10 seeds, 20.0 against
20.68), phishing (seeds from 7.5 to 20, 12 against 12.54). Loop seconds (evaluator, indicative): 0.11 to 1.0 s on
the small datasets, 2.8 w8a, 7.5 sensorless, 5.2 rcv1, 6.9 realsim, 7.4 mnist.

**`zv_vic` = `zv_vi` with the step clipped** (engine `_zv_est2.py`, submitted at 23:51 as
`1223-235128_zoo_vr_zv_vic`, strict): after the gauge projection the step is shortened to length 1 in the norm
`sqrt(sum_kj S_kj^2 s_j^2)` (`s_j` the feature root mean squares, free), the diagonal form of the clip of
`adam_curv_psi` (radius 1 from there). Mine, ten-seed medians: **codrna 4.0 [3.5, 5.0] (10/10) against the target
4.501, where the unclipped method ties at 4.5**; elsewhere equal or within half a pass of `zv_vi` (mushrooms 11.0,
phishing 12, ijcnn1 4.0 or 3.0 with importance, shuttle 16 against 15.5 (11 in the tune of `zv_vic` under its own
name on another node: a node effect near the divergence edge, Section 10), w8a 20 (9/10), seismic 6.5, connect4 3.5,
sensorless 56, rcv1 6.5, realsim 5.5, mnist 12.5; cells of `zv_e2_visc` and `zv_e2_impc`, which `zv_vic` equals by
construction on psi < 1/2 and psi >= 1/2). **Run under its own name in my tree (00:08): better on 12 of 13 (all
but protein), at 1e-9 on 7, default rule on 6** (Section 10.1); the evaluator's measurement was pending. It is the
best method of the lineage by its own count; `zv_vi` is the best by the evaluator's count (11). The clip was meant to test whether it makes the importance part safe
on phishing and codrna, as it might be in the curvature step: **refuted** (with the clip and without the threshold,
phishing 23.0 and codrna 14, as without the clip).

**Doubling the importance share** (`zv_e_visit_imp1`, `b_imp = round(b psi)`, mine) lowers sensorless to 33.0
(1e-9: 71, 10/10), shuttle to 11.5, mushrooms to 10.0, but w8a goes to 26.0 (above 20.68), seismic to 9.0 and
connect4 to 5.0: one dataset fewer. Not submitted (file `zv_vi2.py` written, not run as such).

**Published variance-reduced variants of Adam (A6.2 a)**, role `published`, submitted to the evaluator at 22:47:
`zv_mars` (MARS-AdamW, exact form), `zv_vradam` (VRADAM: SVRG inside Adam, Wang and Klabjan), `zv_vradam_sr` (the
same with the snapshot residuals stored). **Evaluator: MARS reaches 1e-6 on none of 12 datasets; VRADAM on 6
(mushrooms 34.0, codrna 14, ijcnn1 13.5, seismic 90.5, rcv1 17, realsim 18), its stored-residual form on 5 (23.0,
15, 11.0, 74, realsim 12); none lowers a target.** STORM with Adam's normalization: MARS with gamma = 1 is STORM's
recursion inside AdamW (derived, Section 5), and the STORM estimator inside the step of `adam_visit` is row `storm`
of the table (never reaches); no separate published STORM-Adam file was written.

**The same comparison inside the curvature step of `adam_curv_psi`** (Section 7, mine, 8 dense datasets): the same
ranking (importance + visit > visit > plain SAGA correction > classic table with independent batches); there the
importance part gains also on phishing and ijcnn1 (it loses only on seismic, 5.6 against 5.1).

**Ingredients for the integrators**, most useful first: (1) the importance part with balance-heuristic weights on
top of the visit-weighted table, in a diagonal step only for data with dispersed row norms (psi >= 1/2): it gives a
diagonal Adam with no matrix pass shuttle, w8a, sensorless; (2) the diagonal clip of the step (radius 1, free):
codrna 4.0 instead of 4.5 for the diagonal method; (3) the confirmation, in both steps, that the visit-weighted
table is the estimator to keep, with the ranking of the alternatives and the published VR-Adam methods (none lowers
a target); (4) the importable estimator `_zv_vr.VisitTable` (visit table, optional importance part, table second
moment), checked bit for bit against `adam_visit` and `zv_e_visit_imp`.

## 1. Files

All under `adam/dev2/zoo_vr/` (copies of the files of the private copy of zoo_vr, where the method files and engines
sit in `adam/bench/methods/` and the scripts in `work/`):

- `_zv_est.py`: the engine of the comparison (submitted with `zv_vi`; immutable since 23:13). The step, the second
  moment and the constants of `adam_visit` (lineage design_adam_sparse, engine `_tas.py`), the estimator `g_t` as
  the switch `est`. Its docstring defines `visit`, `saga_rr0`, `sag`, `avrg`, `saga`, `lsvrg`, `page`, `storm`; the
  four estimators added after it was written are defined in Section 4 below and in comments of the code:
  `visit_lin`, `visit_u`, `visit_imp` (switches `imp_share`, `law_floor`, `law_lip`, `imp_rule`), `visit_ir`.
  `PLAIN` is the setting that is minibatch Adam (`adam.py`).
- `zv_e_<est>.py`: one thin method file per estimator (box centred on `(lr, eps_rel) = (0.4, 1)`, default rule
  `(0.4, 1)`, as `adam_visit`).
- `zv_vi.py`: the method of the lineage (Section 4); `zv_vi2.py` (importance share 1.0, not run under that name);
  `zv_e_visit_imp1.py` (the same estimator file with share 1.0).
- `_zv_est2.py`: `_zv_est.py` plus the switch `clip` (immutable since 23:51, submitted with `zv_vic`);
  `zv_vic.py` (`zv_vi` with the clip), `zv_e2_visc.py`, `zv_e2_impc.py` (visit and importance estimators with the
  clip).
- `_zv_curv.py`: the engine `_curv.py` of design_adam_curv copied unchanged (first docstring line only);
  `zv_c_strat.py`, `zv_c_rr.py`, `zv_c_rr0.py`, `zv_c_saga.py`: the estimator comparison inside its step (Section 7).
- `_zv_vr.py`: the importable estimator `VisitTable(prob, seed, imp_share=0 or 0.5)`.
- `zv_mars.py`, `zv_vradam.py`, `zv_vradam_sr.py`: published baselines (Section 5).
- `work/check_zv.py`, `work/check_vr.py`, `work/check_vi.py`, `work/smoke_pub.py`: checks; `work/rowstats.py`: row
  norm statistics; `work/est_table.py`: the tables of this note from `dev_score.py`.
- `_zv_est2.PLAIN` against `adam.py` and `_zv_est2` with `clip = None` against `zv_vi`: difference 0 on shuttle and
  codrna (`work/check_vi.py`, 600 and 1000 updates).

## 2. Checks (numerical)

All run on the cluster from the root of the private copy (`python3 adam/tools/cluster.py run -c 2..4 -t 9 -n
zoo_vr-q -- ...`), seed 3, b = 128.

- `est = "visit"` against `adam_visit.py` (engine `_tas.py` of design_adam_sparse), `(lr, eps_rel) = (0.4, 1)`,
  600 updates (`work/check_zv.py mushrooms|rcv1|phishing`): largest difference of the iterates **0** on the three,
  same gradients charged, gaps identical at every checkpoint.
- `PLAIN` against `adam/bench/methods/adam.py`, `lr = 0.02`, 600 updates: largest difference **0** on mushrooms,
  rcv1, phishing, shuttle (`check_zv.py`, then `check_vi.py` on the final engine): requirement (a) of A5.1.
- `zv_vi` against `adam_visit` on phishing (psi 0.102, 1500 updates) and rcv1 (psi 0.000, 800 updates), against
  `zv_e_visit_imp` on shuttle (psi 0.940, 1500 updates) (`work/check_vi.py`): difference **0**, same gradients.
- `_zv_vr.VisitTable` in a loop with the step of `adam_visit` against `adam_visit` (imp_share 0) and against
  `zv_e_visit_imp` (imp_share 0.5), shuttle and mushrooms, 1500 updates (`work/check_vr.py`): difference **0**.
- `zv_vradam_sr` against `zv_vradam` (`work/smoke_pub.py mushrooms`, `(lr, gamma) = (1e-2, 0.8)`, 300 updates):
  iterates identical, 79020 against 117420 gradients charged.
- Gradients charged per update (10 passes on mushrooms, `check_zv.py`): 127.0 for the reshuffled table estimators
  (shorter last block of a pass), 142.2 for `saga` (its initial pass), 218.8 for `lsvrg`, 317.7 for `page`, 255.6
  for `storm`.

## 3. The estimator comparison (ten-seed medians, mine)

Command: `python3 work/est_table.py zv_e_visit,zv_e_avrg,...` from the root of the private copy (it calls
`dev_score.py`). Cells: median over seeds 10 to 19 of passes (no matrix pass in any of these files) to 1e-6, `(k/10)`
when fewer than ten seeds reach, `-` not reached (fewer than 6/10), `.` not run; `*` strictly below the target. Each
cell is one registered tune (24 configurations on seeds 0 and 1, box centred on (0.4, 1), extension rule of README
Section 4). Same step, same second moment, same box in every row; only `g_t` and the batch law change.

(Table: see Section 3.1, filled from `work/table_*.txt`.)

### 3.1 Table at 23:15

| estimator | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim | mnist |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 13.18 | 12.54 | 4.501 | 74.61 | 5.502 | 32.75 | 20.68 | 10 | 7.085 | none | 9.003 | 8 | 14 |
| `visit` (adam_visit) | . (17.5, 8/10, author) | 12* | 4.501 | - | 4* | - | - | 5* | 5.5* | - | 6.506* | 5.501* | 12.5* |
| `avrg` | 20.5 | 13 | 5.501 | . | 3.502* | . | . | 7.5* | 5.5* | . | 6.506* | 6* | 17 |
| `saga_rr0` | . | 14 | 6.75 | . | 4.502* | . | . | 9* | 9 | . | 10 | 7.501* | 18 |
| `saga` (iid, full table) | . | 19 | 11 | . | 10 | . | . | 15 | 10 | . | . | . | . |
| `sag` | . | - | - | . | 31.5 | . | . | - | - | . | . | . | . |
| `lsvrg` (stored residuals) | - | 25.5 | 11.5 | . | 8.654 | . | . | 17.67 | 11 | . | 15.49 | 15 | . |
| `page` | 58.02 (7/10) | - | 31.41 | . | 15 | . | . | - | 21.5 | . | 23.68 | 24.5 | . |
| `storm` | . | - | - | . | - | . | . | - | - | . | - | - | . |
| `visit_lin` | 18 (8/10) | 17 | 5.501 | . | 4.502* | . | . | . | . | . | . | . | . |
| `visit_u` | 38.5 (7/10) | 23.51 | 5.001 | . | 3.502* | . | . | . | . | . | . | . | . |
| `visit_imp` | 11.01* | 23.01 | 14 (9/10) | 15.5* | . | - | 20 (9/10)* | 6.501* | 3.5* | 56* | . | . | . |
| `visit_ir` | 13.51 | 13 | 4.5 (see note) | . | . | . | - | 7.001* | 5.001* | . | . | . | . |
| `visit_imp1` (share 1.0) | 10.01* | . | . | 11.5* | . | . | 26 | 9* | 5* | 33* | . | . | . |
| `zv_vi` (kept) | 11.01* | 12* | 4.501 | 15.5* | 4* | - | (20, 9/10)* | (6.501)* | (3.5)* | (56)* | (6.506)* | (5.501)* | (12.5)* |

Notes. "author" = the ten-seed medians of `adam_visit` in the note of design_adam_sparse (not my tree): the job
that held `zv_e_visit` on mushrooms stalled in the state COMPLETING and was cancelled, so the plain visit table on
mushrooms is not in my tree (mushrooms has psi 0.707: `zv_vi` uses the importance part there). Since then mnist
`visit` was measured in my tree: 12.5, as the author's. Parenthesized `zv_vi` cells: not run under that name in my
tree, equal by construction (bit for bit, Section 2) to the `visit_imp` or `visit` cell of the same column, and
equal to the evaluator's cells. `visit_ir` on codrna, 4.50011 against the stored target 4.50095, is a checkpoint
artefact (the permutation block of 127 rows moves the checkpoint by a fraction of a gradient), not a win.

Reading (numerical; each cell is one registered tune, a difference of half a pass is the resolution of the
checkpoints):
- The visit weights win against the plain SAGA correction on every dataset run (phishing 12 against 14, codrna 4.5
  against 6.75, ijcnn1 4 against 4.5, seismic 5 against 9, connect4 5.5 against 9, rcv1 6.5 against 10, realsim 5.5
  against 7.5); this reproduces rung 4 to 5 of the ladder of design_adam_sparse in an independent tree.
- The frozen pass mean (AVRG-type) is second: it beats the plain SAGA correction everywhere and the visit weights on
  ijcnn1 (3.5 against 4.0), ties on rcv1 and connect4, loses elsewhere (mushrooms 20.5, seismic 7.5, mnist 17
  against 12.5 for the author's visit).
- The estimators without a table of their own lose by factors 2 to 5: loopless SVRG with stored residuals (8.7 to
  25.5), PAGE (15 to 58), STORM-type recursive momentum (never reaches: with a constant step its error does not
  vanish). SAG's average under reshuffling fails with Adam's momentum and the constant step (31.5 on ijcnn1 only).

## 4. Attempts to improve the visit weights

Notation: in a pass, `U` the rows not yet visited by the permutation, `u = |U|/n`, `V` the rows refreshed in this
pass, `T` the table. The visit estimator `g = Gbar + lam W + u mean_B(r(W) - T) x` has conditional mean
`(1/n)[sum_V T_i + sum_U grad_i(W)] + lam W`; its bias is `-(1-u) mean_V(grad_i(W) - T_i)`, the staleness of the
rows refreshed in the running pass (derived by design_adam_sparse, Section 3.1 of its note).

- `visit_lin` (heuristic): if the iterate moves linearly, rows of `V` are on average `(1-u)/2` pass old and rows of
  `U` `1/2 + (1-u)` pass old, so the dropped term is about `kappa = (1-u)/(3-2u)` times the estimated one; weight
  `rho = u + (1-u) kappa`. Result: worse on the four datasets run (phishing 17 against 12, codrna 5.5 against 4.5,
  mushrooms 18 (8/10), ijcnn1 4.5 against 4). Consistent with the `rho_pow` scan of design_adam_sparse (a weight
  above `u` loses on codrna).
- `visit_u` (derived: conditionally unbiased): 16 of the 128 rows of each batch drawn uniformly from `V`, weight
  `(1-u)/16` on their correction, `u/112` on the permutation rows. Result: worse on mushrooms (38.5, 7/10),
  phishing (23.5), codrna (5.0); better on ijcnn1 (3.5). Removing the bias costs more variance than it saves.
- `visit_imp` (the batch law of `adam_curv_psi`): `b_imp = round(b * 0.5 * psi)` independent draws from
  `p_i = 0.9 a_i/sum(a) + 0.1/n`, `a_i = (kappa_i + mean kappa)|x_i|^2`, `kappa_i = 1 - |p_i|^2` at the table point,
  plus a permutation block of `b - b_imp` rows; correction weights `cnt_j/(n Q_j |B|)` with `Q_j` the density of the
  mixture (balance heuristic): unbiased for the whole correction, `V` included. Result: large gains on the
  datasets with dispersed squared row norms, large losses on the others (table). Row statistics
  (`work/rowstats.py`): psi = 0.707 mushrooms, 0.102 phishing, 0.020 codrna, 0.940 shuttle, 0.258 ijcnn1, 0.121
  protein, 0.951 w8a, 0.653 seismic, 0.588 connect4, 0.995 sensorless, 0.000 rcv1, 0.001 realsim, 0.117 mnist;
  `b_imp` = 45, 7, 1, 60, 16, 8, 61, 42, 38, 64, 0, 0, 7; largest `|x_i|^2` over the mean: 44, 3.2, 2.6, 367, 5.5,
  2.8, 200, 13.6, 32.6, 1706, 1.0, 1.0, 3.4. Why it loses on codrna with a single draw per batch (heuristic): a
  row of `V` drawn by importance enters with weight `1/(n b_imp p_j)`, about the weight of the whole permutation
  block when `b_imp = 1` and `p_j ~ 1/n`.
- `visit_ir` ("importance refresh", mine): the same draws, but the drawn rows (outside the permutation block) enter
  `g` only through the table mean, weight `1/n`, as in SAG; no importance weight ever multiplies a correction.
  Result: no loss on phishing (13) and codrna (4.5), smaller gains than `visit_imp` on mushrooms (13.5), seismic
  (7.0), connect4 (5.0), and w8a is lost. Not kept.
- **Kept: `zv_vi` = `visit_imp` when psi >= 1/2, `visit` otherwise.** The threshold is a round value of the
  coefficient of variation of `|x_i|^2` (cv >= 1), chosen after seeing the cells above: adjusted on these datasets.
  It separates the gains (psi 0.59 to 0.995) from the losses (psi 0.02 and 0.10) with no dataset between 0.26 and
  0.58.

## 5. Published variance-reduced variants of Adam (A6.2 a), role `published`

Submitted to the evaluator at 22:47 (ids `1223-224725_zoo_vr_zv_mars`, `..._zv_vradam`, `..._zv_vradam_sr`). Figures
below: **evaluator's** cells, read at 23:20 with `python3 adam/tools/dev_score.py --methods <m>` run read-only in
the evaluator's tree (ten-seed medians of passes to 1e-6, tuned track). None of the three lowers a target.

**`zv_mars`: MARS-AdamW, exact form.** Source: Yuan, Liu, Wu, Zhou, Gu, arXiv:2411.10438v4, read on its HTML
rendering (Algorithm 2 with Eqs. (3.9) to (3.12), Remark 3.3, Appendices E.4 and E.5; read through a fetch of the
page, not on the PDF). `c_t = g(x_t, xi_t) + gamma beta1/(1 - beta1) (g(x_t, xi_t) - g(x_{t-1}, xi_t))`, clipped to
norm 1, fed to Adam's `m` and `v` (bias-corrected), step `eta_t (m^/(sqrt(v^) + eps) + lambda x)`. Constants of the
paper: `(beta1, beta2) = (0.95, 0.99)`, `gamma = 0.025` (E.4, E.5). Adaptations (stated in the file): decoupled
weight decay 0 (the ridge term is in F); eps = 1e-8 (not found in the part of the paper read); the schedule of
`adam.py` (`lr/(1 + t b/n)`; the paper uses cosine or multi-step schedules on deep networks); tuned `lr` (box of
`adam.py`) and `gamma` (log box centred on 0.1: coarse 0.025, 0.1, 0.4). Charged 2|B| per update (the batch at two
iterates). **Evaluator: reaches 1e-6 on none of the 12 datasets run.** (Expected: with `gamma < 1` the variance is
not reduced to zero and the step decays as `1/t`.)

**STORM with Adam's normalization.** Derived: without clipping, MARS gives `m_t = beta1 m_{t-1} + (1 - beta1) g_t +
gamma beta1 (g_t - g(x_{t-1}, xi_t))`; with `gamma = 1`, `m_t = g_t + beta1 (m_{t-1} - g(x_{t-1}, xi_t))`, the
recursion of STORM with `1 - a = beta1` (as STORM is usually written; the paper of Cutkosky and Orabona was **not
opened** in this session). So `zv_mars` with `gamma = 1` is STORM inside AdamW; its box stops at 0.4 (extension to
1.6 if the edge is selected). The STORM estimator inside the step of `adam_visit` is the row `storm` of Section 3
(never reaches). No separate STORM-Adam file (SuperAdam and STORM+ not read).

**`zv_vradam`: VRADAM** (Wang and Klabjan, arXiv:2210.05607v2, read on its HTML rendering: Algorithm 2 with Option
(A), Section 6.2, Appendices A and D): an SVRG estimator `g = grad F_B(w) - grad F_B(w~) + grad F(w~)` inside Adam,
the Adam states reset at each snapshot (Option A, recommended in Appendix A), inner loop of one epoch (`round(n/b)`
steps, Section 6.2), step `alpha_t diag(v~ + eps)^(-1/2) m~`, `beta = (0.9, 0.999)`. Tuned: `alpha_0` (log box
centred on 1e-3) and the geometric decay per outer iteration `gamma` (log1m box centred on 0.8; the paper's grid
{0.6, 0.8, 0.95}). eps = 1e-8 (not reported by the paper). Charged 2|B| per inner step plus n per snapshot.
`zv_vradam_sr`: the same iterates with the snapshot residuals stored, |B| per inner step (as `lsvrg_sr.py`; not a
form printed in the source).

| method (evaluator) | mush | phish | codrna | shuttle | ijcnn1 | protein | w8a | seismic | conn4 | sensl | rcv1 | realsim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| target | 13.18 | 12.54 | 4.501 | 74.61 | 5.502 | 32.75 | 20.68 | 10 | 7.085 | none | 9.003 | 8 |
| `zv_mars` | - | - | - | - | - | - | - | - | - | - | - | - |
| `zv_vradam` | 33.95 | - | 14 | - | 13.51 | - | - | 90.5 | - | - | 17 | 18 |
| `zv_vradam_sr` | 22.97 | - | 15 | - | 11.01 | - | - | 74 | - | - | . | 12 |

(mnist not run by the evaluator at 23:20; rcv1 of `zv_vradam_sr` not yet.)

## 6. Stage B (`lam = 1e-2/n`), `zv_vi` only (ten-seed medians, mine; partial)

Command: `python3 adam/bench/drive.py submit --stage B --methods zv_vi --only mushrooms,phishing,codrna,ijcnn1,seismic,
connect4,shuttle,w8a --max-jobs 8 --cores 4 --minutes 45`, then `python3 adam/tools/dev_score.py --methods zv_vi --lam
ill`. Targets: the stored best published method at `lam = 1e-2/n` (no lowering by added methods is printed there).

(Filled in Section 6.1 as the cells arrive.)

### 6.1 Cells at 23:40 (8 datasets run)

| `zv_vi`, lam = 1e-2/n | mush | phish | codrna | shuttle | ijcnn1 | w8a | seismic | conn4 |
|---|---|---|---|---|---|---|---|---|
| target (stored best published) | 20 (lbfgs) | 20 (table_adam) | 4.501 | none reaches | 5.502 | none reaches | 11 | incomplete |
| `zv_vi` | 20.01 | 21.5 [11, 80] | 4.501 | - (0/10) | 4* | - (0/10) | 7.001* | 3.5 |

Better on 2 of the 8 run (ijcnn1, seismic); at 1e-9 on 4 (mushrooms 29 against 46, codrna 7 against 7.5, ijcnn1 6
against 10, seismic 13 (6/10) against 16). **The importance part does not carry over to the ill-conditioned
setting**: shuttle and w8a are not reached (no published method reaches them either, so reaching would have counted).
mushrooms misses by 0.01 pass (a checkpoint effect: 20.01 against 20). Same weakness as `adam_visit` (its author
reports 98 passes on rcv1 at this lam): a diagonal metric is not enough when lam is 100 times smaller.

## 7. The same comparison inside the curvature step of `adam_curv_psi` (ten-seed medians, mine; partial)

Files `zv_c_strat.py` (control: the options of `adam_curv_psi`, i.e. lazy table, permutation block plus importance
part, visit weights), `zv_c_rr.py` (permutation only: visit-weighted lazy table, no importance part), `zv_c_rr0.py`
(permutation only, plain SAGA correction), `zv_c_saga.py` (independent batches, table filled at W_0), all on the
engine `_zv_curv.py` = `adam/dev2/design_adam_curv/_curv.py` of design_adam_curv copied unchanged (only the first
docstring line differs; checked with `diff`). One tuned hyperparameter (`lr`) as `adam_curv_psi`; the count is
passes + matrix passes.

(Table: Section 7.1.)

## 8. What was not checked

- `visit` (plain `adam_visit` estimator) on mushrooms in my tree (the job stalled); `zv_vi` under its own name on
  w8a, seismic, connect4, sensorless, rcv1, realsim, mnist in my tree (equal by construction to cells of other names,
  checked bit for bit on three datasets only, and equal to the evaluator's cells).
- The estimators `avrg`, `saga_rr0`, `saga`, `sag`, `lsvrg`, `page`, `storm`, `visit_lin`, `visit_u` on shuttle,
  protein, w8a, sensorless (only `visit`, `visit_imp`, `visit_imp1` were run there); `visit_lin`, `visit_u` on
  seismic, connect4, the sparse pair and mnist.
- STORM-type estimators with a decreasing `a_t` or a decaying step (STORM's own schedule); PAGE with another
  probability than `b/(n+b)`; loopless SVRG with another refresh probability. Each was run with one standard
  setting only.
- The prior art of the visit weight (open, as in the note of design_adam_sparse) and of AVRG (abstract only, body not
  read); the STORM paper (not opened); SuperAdam and STORM+ (not read).
- Seconds on a common node: the loop seconds quoted are the tuning pools' (indicative), and those of the methods
  beaten come from stored cells measured on other nodes.
- The default track of `zv_vi` against the tuned published best (printed by `dev_score.py`, not discussed here); the
  raw track; batch sizes other than 128; news20.
- Why the importance part helps in the curvature step on phishing and codrna-like data but hurts in the diagonal
  step (heuristic explanation in Section 9, not tested).

## 9. Next steps for the next agent of the lineage

1. Read the evaluator's final count of `zv_vi` (expected 11 of 13: ijcnn1 and protein were still running at 23:35).
2. Test the heuristic that the clipping of the step of `adam_curv_psi` (step shortened to a root-mean-square logit
   change of 1) is what makes the importance part safe there: add the same clip to the diagonal step (a new engine
   `_zv_est2.py`; `_zv_est.py` is immutable since its submission) and run `visit_imp` without the psi threshold on
   phishing and codrna. If it holds, the threshold (a constant adjusted on these datasets) can go.
3. If the integrators want a diagonal fallback for sparse data with the importance part: `_zv_vr.VisitTable` with
   `imp_share = 0.5` reproduces `zv_e_visit_imp` bit for bit; on sparse data with unit-norm rows psi = 0 and it is
   the plain visit table.
4. Stage B: the importance part does not rescue shuttle and w8a at `lam = 1e-2/n` with a diagonal metric; this is a
   question for the matrix designs, not for the estimator.

### 7.1 Table at 23:44 (passes + matrix passes to 1e-6, ten-seed medians, mine)

| estimator inside the curvature step | mush | phish | codrna | shuttle | ijcnn1 | w8a | seismic | conn4 |
|---|---|---|---|---|---|---|---|---|
| target | 13.18 | 12.54 | 4.501 | 74.61 | 5.502 | 20.68 | 10 | 7.085 |
| `zv_c_strat` (= adam_curv_psi) | 9.546* | 7.374* | 2.72* | 14.76* | 3.283* | 20.78 | 5.591* | 4.576* |
| `zv_c_rr` (visit, no importance) | 11.17* | 8.543* | 2.721* | 57.32* | 3.802* | 25.61 | 5.104* | 5.164* |
| `zv_c_rr0` (plain SAGA correction) | 11.18* | 9.806* | 3.755* | 62.29* | 4.842* | 50.91 | 7.208* | 6.339* |
| `zv_c_saga` (iid, full table) | 15.12 | 14.22 | 9.408 | 67.02* | 10.5 | 37.94 | 13.06 | 11.95 |

Reading (numerical). `zv_c_strat` reproduces the evaluator's cells of `adam_curv_psi` on every dataset of the table
(same code, independent tree). The ranking of Section 3 holds inside the curvature step: visit weights against the
plain SAGA correction gain on all eight (largest: w8a 25.6 against 50.9, codrna 2.7 against 3.8); the classic table
with independent batches loses everywhere. The importance part gains on seven of eight **including phishing (8.5 to
7.4) and ijcnn1 (3.8 to 3.3)**, unlike in the diagonal step, and loses only on seismic (5.1 against 5.6); on shuttle
it is the whole difference (57.3 to 14.8).

## 10. `zv_vic` under its own name, and a reproducibility caveat (00:10)

Command: `python3 adam/bench/drive.py submit --stage A --methods zv_vic ...` (all 13 datasets), then
`python3 work/est_table.py zv_vi,zv_vic`. Cells at 00:08 (ten-seed medians, mine): mushrooms 11.01*, codrna 4*,
shuttle **11*** [10, 11], ijcnn1 4*, protein not reached (0/10), w8a 20* (9/10), seismic 6.501*, sensorless 56*,
rcv1 6.506* (phishing, connect4, realsim, mnist still running; Section 10.1 if they arrive).

**Caveat (numerical): near the edge of stability a tuned cell depends on the node.** On shuttle `zv_e2_impc` and
`zv_vic` run the same code (checked: `run.py one` at the same configuration and seed gives the same passes for both
files, 17.0 at (3.2, 0.0625) and 11.0 at (21.5, 4.0), seed 10), yet their registered tunes, run on two different
nodes, agree on the 12 coarse configurations and then differ on the extension configurations with a large step
(lr 12.8 and 51.2, and (3.2, 0.0625): 16.5 against 20.5 passes on the tuning seeds), and select different
configurations: (3.2, 0.0625) with 16 passes for one, (21.5, 4.0) with 11 passes for the other. The likely cause is
the floating-point arithmetic of the node (the study's notes record that bit-exact replays need a fixed BLAS core
type), amplified by a chaotic regime at large steps: heuristic, not tested. Consequence: a figure of a cell whose
selected step is near the divergence edge can move by several passes from one node to another, in my tree and in
the evaluator's alike; shuttle 11 against 15.5 or 16 is of that kind and should not be read as an effect of the
clip.

### 10.1 All 13 cells of `zv_vic` (00:08, mine)

`python3 adam/tools/dev_score.py --methods zv_vic` from the root of the private copy of zoo_vr prints **"BETTER THAN
THE BEST PUBLISHED METHOD ON 12 OF 14 DATASETS (13 run)"**; against published and study baselines together 12; at
1e-9: 7; default track against the tuned published best: 6. Cells (ten-seed medians of passes, matrix passes 0;
[min, max]; loop seconds of the tuning pool, indicative): mushrooms 11.01 [10.0, 13] (0.09 s), phishing 12 [7.5,
20] (0.13 s), codrna **4.0 [3.5, 5.0]** (0.16 s), shuttle 11 [10, 11] (0.76 s; node effect, Section 10), ijcnn1 4
[3.5, 4.5] (0.15 s), protein not reached (0/10), w8a 20 [19, 24] (9/10; 2.8 s), seismic 6.501 [6.5, 6.502]
(1.0 s), connect4 3.5 [3.5, 4] (0.8 s), sensorless 56 [56, 61] (7.3 s), rcv1 6.506 (4.9 s), realsim 5.501 (6.1 s),
mnist 12.5 [12, 13] (6.9 s). The evaluator's measurement (`1223-235128_zoo_vr_zv_vic`) was not available when this
note was last written. Fragile: w8a (9/10 seeds, 20 against 20.68), phishing (range 7.5 to 20, 12 against 12.54),
codrna (4.0 against 4.501: one checkpoint of half a pass).

## R2. Round 2 of the lineage (24 Dec 2026, from 00:10): what limits the leading method at 1e-9

**Choice (b) of the task.** At 00:10 the scoreboard (written 23:17) has three methods at 13 of 13 (`ms_adam_one_v2`
of merge_strict, `mf_merge3` of merge_free, `zm_mf_adan` of zoo_momentum), and `mf_merge4` is at 13 in the
evaluator's tree; the best method of this lineage is `zv_vi` (11 of 13, evaluator's tree) or `zv_vic` (12 of 13,
mine). The lineage is dominated at 1e-6. Every 13-of-13 method loses the same three datasets at a gap of 1e-9
(evaluator's cells of `ms_adam_one_v2`: w8a 29.42 against 22.07, connect4 10.73 against 8.915, mnist 24 against
22.5), and the choice of the final method (A6.4) breaks ties by the count at `lam = 1e-2/n`, then at 1e-9. So round
2 takes the leading method (`ms_adam_one_v2`, files copied from the queue folder of the shared evaluation folder,
engine sha256 prefix 26e76d6e41fa) and asks the estimator question there: is the 1e-9 tail limited by the variance
of the table estimator?

Engine of this round: `_zv_ms.py` = `_ms_one_v2.py` copied unchanged plus switches marked `ZV:` (off by default).
Diagnostic switches (never in a method file): `zv_oracle` (g_t replaced by the exact gradient, NOT charged),
`zv_exactV` (each feed of V uses the exact curvature on all rows at the current iterate; its Gram matrices are
charged as matrix passes, its residuals are not), `zv_pswitch = (P, p')` (the exponent of the step set to p' from
pass P on). Script: `work/diag_tail.py` (passes + matrix passes at which the gap first falls to 1e-6 ... 1e-10).
Method file used: `zv_msd.py` (= `ms_adam_one_v2.py` on `_zv_ms.py`). Each line below is ONE run, seed 0 or 1
(design seeds), at the lr the evaluator's tune selected for `ms_adam_one_v2` on that dataset, budget 60 passes.

### R2.1 Diagnosis (one run each; jobs zoo_vr-d1, zoo_vr-d2 of the private copy)

| dataset (p = 1 - psi/2) | variant | seed | 1e-6 | 1e-7 | 1e-8 | 1e-9 | 1e-10 |
|---|---|---|---|---|---|---|---|
| connect4 (0.706) | base | 0 | 3.62 | 4.73 | 7.48 | 10.18 | 13.48 |
| connect4 | base | 1 | 4.17 | 6.37 | 9.08 | 12.38 | 15.68 |
| connect4 | exact gradient (oracle) | 0 | 2.52 | 4.18 | 6.93 | 10.18 | 13.49 |
| connect4 | exact V (passes 12 at 1e-10 as base) | 0 | 22.85 | 27.29 | 38.36 | 49.94 | 58.80 |
| connect4 | oracle + exact V (passes 12 at 1e-10) | 0 | 16.21 | 25.08 | 36.15 | 45.51 | 58.81 |
| connect4 | p = 1 from the start | 0 | 4.17 | 4.72 | 5.27 | 5.82 | 6.92 |
| connect4 | p = 1 from pass 3 | 0 | 3.62 | 4.17 | 5.28 | 5.83 | 6.38 |
| connect4 | p = 1 from pass 3 | 1 | 4.17 | 4.17 | 5.27 | 5.83 | 6.37 |
| connect4 | oracle + p = 1 | 0 | 1.97 | 1.97 | 1.97 | 1.97 | 1.97 |
| w8a (0.524) | base | 0 | 15.42 | 18.66 | 22.95 | 29.40 | 36.97 |
| w8a | base | 1 | 17.57 | 19.74 | 25.11 | 28.35 | 33.72 |
| w8a | exact gradient (oracle) | 0 | 14.33 | 18.67 | 22.95 | 29.40 | 36.98 |
| w8a | exact V (passes 34 at 1e-10 as base) | 0 | 44.16 | 56.16 | 67.16 | 84.16 | 102.16 |
| w8a | oracle + exact V | 0 | 44.16 | 53.16 | 67.16 | 81.16 | 102.16 |
| w8a | oracle + p = 1 | 0 | 5.72 | 6.26 | 6.26 | 6.26 | 6.80 |
| w8a | p = 1 from pass 8 or 12, p = 0.75 from pass 8 | 0, 1 | - | - | - | - | - (gap 0.2 to 0.5: blows up) |
| seismic (0.674) | base | 0 | 5.32 | 5.84 | 6.87 | 7.91 | 9.46 |
| seismic | oracle | 0 | 4.83 | 5.32 | 5.32 | 5.84 | 6.35 |
| mushrooms (0.647) | base | 0 | 9.96 | 11.19 | 11.19 | 12.44 | 13.52 |
| mushrooms | oracle | 0 | 9.54 | 9.54 | 9.96 | 11.20 | 11.20 |
| mnist (diagonal, 1/2) | base | 0 | 13 | 16 | 20 | 24 | 28 |
| mnist | base | 1 | 12 | 16 | 20 | 24 | 28 |
| mnist | lr 0.673, eps_rel 2.52 (the cell of `zv_vi`) | 0 | 12 | 16 | 19 | 22 | 26 |
| shuttle (0.530) | base | 0 | 5.47 | 8.60 | 9.66 | 9.66 | 10.71 |
| sensorless (0.502) | base | 0 | 15.52 | 17.74 | 21.18 | 24.54 | 27.98 |
| mushrooms, seismic, shuttle, sensorless, mnist | p raised to 1 (or 0.75) at a pass | 0 | blows up or stalls | | | | |

Reading (numerical, one run per line; status of each claim in brackets):
1. **At the selected step the tail of the leading method on w8a and connect4 is NOT limited by the variance of the
   estimator** [numerical]: with the exact gradient in place of the table estimator (everything else unchanged) the
   gap reaches 1e-9 at the same pass (connect4 10.18 and 10.18, w8a 29.40 and 29.40). Nor is it limited by the
   sampling of V: the exact curvature as V leaves the passes to 1e-10 unchanged (12 and 34; only its matrix
   passes are added). On seismic and mushrooms the estimator costs part of the tail (1e-9 at 7.91 against 5.84,
   12.44 against 11.20).
2. **What sets the tail is the exponent p < 1 of the step** [numerical]: with p = 1 the same runs reach 1e-9 at
   5.8 on connect4 (both seeds, whether p = 1 from the start or from pass 3) and, with the exact gradient, at 6.26
   on w8a (1e-6 at 5.72 instead of 15.42). The step (V + lam)^(-p) with p = 1 - psi/2 leaves the directions of
   small curvature h a rate of order lr h^(1-p) per update.
3. **Why p < 1 is needed: the estimator** [numerical on w8a, derivation heuristic]: with the table estimator,
   p = 1 at the same lr blows up on w8a, mushrooms, seismic, shuttle, sensorless and (diagonal shape) mnist, while
   with the exact gradient p = 1 converges on w8a in 5.7 passes. Heuristic reading: when a row that carries a
   direction almost alone is sampled, its table correction enters with weight u/b instead of 1/n, i.e. amplified
   u n/b times (up to 388 on w8a); in the metric V^(-1) that is a step of lr u n/b Newton steps of the change of
   that row's residual, an overshoot that the next visit of the row amplifies again. The exponent p < 1 damps the
   directions of small curvature, which hides the spike and slows the tail. So the variance of the estimator in
   the Newton metric is what forbids p = 1: an estimator whose corrections are not amplified in the rare
   directions would let the step keep p near 1 and recover the oracle's tail.

### R2.2 Attempts to let the step keep p near 1 with the table estimator (one run each, seed 0; jobs zoo_vr-d3 to d6)

All at the lr the evaluator selected for `ms_adam_one_v2`, budget 60 passes. "blows up" = the run never reaches
1e-6 and ends with a gap between 1e-3 and 1 (often after reaching 1e-3).

- **Cap on the amplification of a row's correction** (switch `zv_acap = (P, A)`: the weight of a row's table
  correction over its deterministic weight 1/n is capped at A; A = 1 is SAG's average, A = n/b the visit table at
  the start of a pass), with p = 1 from pass 0 or 8: w8a blows up for every A in {1, 4, 16, 64} and both switch
  times; p = 0.8 with A = 16 blows up too. With p unchanged and A = 16 w8a reaches 1e-6 at 33.7 (base 15.4).
  connect4 with p = 1: 23.3 (A = 16) and 40.9 (A = 4) instead of 4.2 without the cap; seismic, mushrooms, shuttle,
  sensorless with p = 1 blow up for A = 4 and 16. **Refuted**: the heuristic of R2.1 item 3 (spikes of rare rows
  amplified u n/b times) is not what makes p = 1 unstable, or not alone: SAG's average (no amplification at all)
  blows up as well. The remaining explanation (heuristic) is the staleness of the table in the directions of small
  curvature: with p = 1 and this lr the iterate moves by many Newton steps per pass in those directions, and every
  table estimator lags by up to one pass there; the exact gradient (oracle) has no lag.
- **Exponent switch that keeps the step of the stiffest direction** (`zv_pnorm`: lr' = lr hmax^(p' - p0), hmax the
  largest eigenvalue of V_hat + lam I): p' = 1 blows up on w8a (switch at 0, 4, 8; also p' = 0.8), seismic,
  shuttle, sensorless; on mushrooms it is neutral (13.5 at 1e-9 from pass 5) or better from pass 0 (1e-6 at 8.24
  instead of 9.96, 1e-9 at 11.19 instead of 12.44); connect4 5.83 to 6.92 at 1e-9; codrna, ijcnn1, phishing,
  protein unchanged within a checkpoint (p is already 0.87 to 0.99 there). mnist (diagonal shape): p' = 0.75 from
  pass 6 slows it (1e-6 at 19), p' = 1 blows up.
- **Importance law in the metric of the curvature at W_0** (the switch `law_metric = "sigma"` that design_adam_curv
  wrote and did not keep; 8 or 16 Gaussian directions, charged by `prob.project`) with p = 1, lr times 1, 0.4,
  0.15 (w8a) or 1, 0.3 (others): blows up on w8a, seismic, shuttle, sensorless; mushrooms reaches only at lr times
  0.3 (1e-9 at 15.4). With p unchanged it lowers shuttle (1e-9 at 8.0 instead of 9.7, 1e-6 at 5.40 instead of
  5.47) and loses seismic (1e-6 at 6.83 instead of 5.32) and w8a (blows up).
- **Larger step in the tail** (`zv_lrswitch = (P, f)`: lr times f from pass P on, P chosen near 1e-5 of each
  dataset): f = 4 helps connect4 only (1e-9 at 6.38 instead of 10.18; f = 2: 6.93); f = 2 or 4 slows or blows up
  mushrooms (f = 4), seismic (1e-9 at 10.5 and 29.1), shuttle, sensorless, w8a (f = 2: 1e-8 at 59.6; f = 4 blows
  up), mnist. **The selected lr is at the edge of stability in the tail as well**, on every dataset but connect4.

Reading: on the heavy-tailed datasets (w8a, seismic, shuttle, sensorless, mushrooms) the leading method's tail runs
at the largest stable step for its exponent, and no change of the step law alone (exponent, normalization, larger
lr) or of the weights of the table estimator lets it go faster. connect4 is the exception: its rows have no rare
directions that matter, and p = 1 (or a 4 times larger step) from pass 3 reaches 1e-9 at 5.8 to 6.4 against a
target of 8.915; but no rule that is not a threshold placed between connect4 (psi 0.588) and seismic (psi 0.653)
selects p = 1 there, so it is not proposed.
