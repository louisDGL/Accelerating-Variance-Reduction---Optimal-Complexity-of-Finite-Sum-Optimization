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
`adam_visit` (psi < 1/2): checked bit for bit (Section 2). **Expected count from my cells: 11 of 13** (all but codrna,
a tie at 4.5, and protein, which no diagonal method reaches); being re-measured in my tree and by the evaluator
(submission `1223-231357_zoo_vr_zv_vi`). Its figures are passes only, so where a matrix method is ahead in
passes + matrix passes it may still be the cheaper one in seconds (not measured yet).

**Published variance-reduced variants of Adam (A6.2 a)**, role `published`, submitted to the evaluator at 22:47:
`zv_mars` (MARS-AdamW, exact form), `zv_vradam` (VRADAM: SVRG inside Adam, Wang and Klabjan), `zv_vradam_sr` (the
same with the snapshot residuals stored). STORM with Adam's normalization: MARS with gamma = 1 is STORM's recursion
inside AdamW (derived, Section 5), and the STORM estimator inside the step of `adam_visit` is row `storm` of the
table; no separate published STORM-Adam file was written.

**Ingredients for the integrators**, most useful first: (1) the importance part with balance-heuristic weights on
top of the visit-weighted table for data with dispersed row norms (gives a diagonal Adam shuttle, w8a, sensorless);
(2) the confirmation that the visit-weighted table is the estimator to keep, with the ranking of the alternatives;
(3) the importable estimator `_zv_vr.VisitTable` (visit table, optional importance part, table second moment),
checked bit for bit against `adam_visit` and `zv_e_visit_imp`.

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
- `zv_vi.py`: the method of the lineage (Section 4).
- `_zv_vr.py`: the importable estimator `VisitTable(prob, seed, imp_share=0 or 0.5)`.
- `zv_mars.py`, `zv_vradam.py`, `zv_vradam_sr.py`: published baselines (Section 5).
- `work/check_zv.py`, `work/check_vr.py`, `work/check_vi.py`, `work/smoke_pub.py`: checks; `work/rowstats.py`: row
  norm statistics; `work/est_table.py`: the tables of this note from `dev_score.py`.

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
| `visit` (adam_visit) | . (17.5, 8/10, author) | 12* | 4.501 | - | 4* | - | - | 5* | 5.5* | - | 6.506* | 5.501* | . (12.5, author) |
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

Notes. "author" = the ten-seed medians of `adam_visit` in the note of design_adam_sparse (not my tree): the job
that held `zv_e_visit` on mushrooms stalled in the state COMPLETING and was cancelled; `visit` on mushrooms is
re-measured as `zv_vi` (identical code path there? no: mushrooms has psi 0.707, so `zv_vi` uses the importance part
on mushrooms). `visit_ir` on codrna, 4.50011 against the stored target 4.50095, is a checkpoint artefact (the
permutation block of 127 rows moves the checkpoint by a fraction of a gradient), not a win. On mnist `visit` is
running in my tree.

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
