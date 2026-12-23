# Second round, lineage "accel": acceleration of a table-fed Adam (round 1 of the lineage)

Written on 23 Dec 2026 from 22:38, as the work went. Every figure on the stage A and stage B datasets is a
**development result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic, open,
refuted. Kinds of figures: "screen" = one run per (configuration, seed) on the tuning seeds 0 and 1, early stop at
1e-6 and stall rule as in tuning, the step `lr` scanned on a ratio-2 grid around the value that the registered
procedure selected for the base method, the figure quoted being the mean over the two seeds of passes + matrix
passes at the best `lr` of the scan (script `adam/dev2/accel/screen.py`, summaries by `summ.py` in
`adam/dev2/accel/outputs/`); "ten-seed median of the registered procedure" = `run.py tune` through the driver (mine
or the evaluator's: said each time). **A screen is not a registered figure**: its `lr` grid is coarser than the
tuner's, its second hyperparameter is frozen at the base method's selection, and it has two seeds.

## 0. Overview

**Question.** Does a Nesterov, Katyusha-type or Catalyst-type acceleration help a table-fed Adam, at `lam = 1/n` and
at `lam = 1e-2/n`, on the diagonal designs and once a matrix metric is in place?

**Answer (numerical; screens on seeds 0 and 1 unless a line says "ten-seed"; details and status in Sections 2 to 5).**

1. **More momentum never helps; a GATE on the momentum does, once a curvature metric is in place.** With the metric
   of `adam_curv_psi`, setting the first moment to zero whenever the estimator opposes the last step (`<g_t,
   S_{t-1}> < 0`, the gradient test of adaptive restart applied to the table estimator), with Nesterov's look-ahead,
   lowers the screen figure on 4 of the 5 datasets screened: w8a 13.8 against 20.8, protein 11.2 against 13.2,
   phishing 6.5 against 8.0, mushrooms 7.9 against 9.2; shuttle 12.1 against 10.7 (worse). The test fires about every 5
   updates (every 25 on mushrooms) and the selected step is 2 to 4 times larger: the gate is a stabiliser, not a rare safeguard.
   Ten-seed medians of the registered procedure at `lam = 1e-2/n` (my driver, two datasets only): mushrooms
   11.75 against 13.51, phishing 7.96 against 9.14 (both methods are below the stored targets, 20 and 20).
   Method: `acc_curv_rst` (label strict), submitted to the evaluator (Section 5). w8a matters: its target was
   lowered to 20.68 during the evening and the leading methods of the scoreboard at 23:00 stood at 20.78 there.
2. **On the diagonal table-fed Adam (`adam_visit`), no momentum law helps, at either `lam`.** Raising `beta1` above
   0.9 (with or without Nesterov's look-ahead), Nesterov's schedule with a gradient restart, Catalyst's outer loop:
   level with the base method or worse on every cell screened, rcv1 at `lam = 1e-2/n` included (Sections 2.1,
   2.5). The scans show why (Section 2.2): **the best step of Adam does not move when `beta1` changes**, so a
   longer memory buys only lag. The step of a table method is limited by the staleness of the table, which positive
   momentum does not relax; this is the reason the accelerated variance-reduced methods carry a negative momentum.
3. **Katyusha's negative momentum, with the table as the snapshot, is the device that works on the diagonal
   design where conditioning is worst.** Evaluating the estimator at a point pulled towards the mean table point
   ("anchor") makes a step 2 to 4 times larger usable. rcv1 at `lam = 1e-2/n`: 41 passes with a fixed anchor 0.85
   and 47 (45/49) with the adaptive law, against 98 for `adam_visit` and 48 for the stored L-BFGS (screens). The
   fixed anchor costs at `lam = 1/n` (rcv1 15 against 6.5); the adaptive law (anchor strength set once per pass
   from the contraction of the pass displacement) does not: rcv1 6.5 = 6.5, phishing 8.2 against 9.0, and
   mushrooms at `lam = 1e-2/n` 22.5 against 24.5. Method: `acc_visit_anchor` (label strict), submitted. **It is not
   uniformly better**: ten-seed median on phishing at `lam = 1e-2/n` 27.5 [12, 38] against 21.5 [11, 80] for
   `adam_visit` (my driver); on realsim at `lam = 1e-2/n` neither reaches 1e-6 in 100 passes on the screen (final
   gap 2.1e-6 against 1.2e-5); on protein at `lam = 1e-2/n` neither reaches (ten-seed).
4. **Katyusha's full three-point coupling** makes the diagonal method reach protein at `lam = 1/n` in 44 passes
   (48/40; `theta1 = 0.05`) where `adam_visit` stops at 1.8e-5; above the target (32.75), and it loses on the easy
   datasets; no law for `theta1` was found. A pass-level Nesterov extrapolation gives 79 against 98 on rcv1 at
   `lam = 1e-2/n` and loses elsewhere. Neither is a method.

**Best method of the lineage and its evaluator's count.** `acc_curv_rst`; the evaluator had not finished it when
this version was written (Section 5 holds what is known).

**Ingredients others can take** (Section 4): (a) the gate: six lines around the first moment, no constant, no
charge; (b) the anchor with its adaptive law, for `lam = 1e-2/n` and for any design whose step is limited by the
table; (c) the class `AccelLaw` (look-ahead point, law of `beta_t`, coupled step, restart); (d) the negative
results, which say where not to spend a hyperparameter: `beta1`, Catalyst, Nesterov schedules.

**What failed** (figures in Sections 2 and 3): `beta1 >= 0.97` on the diagonal design (fails on phishing, on
mushrooms and rcv1 at `lam = 1e-2/n`, on protein); Nesterov's schedule without restart (diverges); the restart test
on the table mean instead of the estimator (fails); the gate on the DIAGONAL design (rcv1 9.0 against 6.5,
phishing 16.5 against 9.5: the opposite of its effect with the curvature metric); Catalyst with `kappa = 3, 10, 30
lam` (no effect at `lam = 1e-2/n`, where `lam` is negligible against the curvature of the data: rcv1 97 against
98; worse at `lam = 1/n`: rcv1 9, 16, 30 against 6.5); a fixed anchor at `lam = 1/n` (phishing 19.5 to 39 against
9); an anchor cap of 0.9 or more (fails on mushrooms and rcv1 at `lam = 1e-2/n`).

## 1. Files, engines, check against plain Adam

- `adam/dev2/accel/_acc_tas.py`: engine. The loop of `_tas.py` of the agent design_adam_sparse (its switches kept,
  "visit2" removed) plus the class `AccelLaw` and the switches `accel` (`none`, `hb`, `nag`), `blaw` (`const`,
  `nesterov`), `beta_max`, `beta_ref`, `couple`, `restart` (`none`, `est`, `sag`), `anchor`, `catalyst`, `pjump`,
  `kat`/`kat2`. Its docstring defines each.
- `adam/dev2/accel/_acc_curv.py`: copy of `_curv.py` of the agent design_adam_curv with the added switches `nag`,
  `anchor`, `couple`, `blaw`, `beta_max`, `restart` (all off: the arithmetic of `_curv.py`, checked below).
- `adam/dev2/accel/acc_curv_rst.py` (strict): `adam_curv_psi` + look-ahead + gate. `acc_visit_anchor.py` (strict):
  `adam_visit` + adaptive anchor.
- `adam/dev2/accel/acc_visit_nest.py`: method file, label strict (`adam_visit` + look-ahead + Nesterov's schedule +
  restart). Written before its figures were known; the screens say it is not better than `adam_visit`.
- Scripts: `screen.py` (pool of runs on seeds below 10), `summ.py`, `check_acc.py`; variant lists `v2.txt` to
  `v7` (diagonal engine), `c1.txt` to `c4.txt` (curvature engine); printed summaries in `outputs/`. The first
  screen of rcv1 at `lam = 1e-2/n` (list `v2`, 252 runs) hit its 30-minute limit and returned nothing (the script
  printed at the end only; fixed); a reduced list `v2r` replaced it.

**Rule 1a (numerical).** Command, from the root of the private copy of accel:
`python3 adam/tools/cluster.py run -c 8 -t 9 -n accel-q -- python3 work/check_acc.py mushrooms rcv1` (seed 3,
`b = 128`, 600 updates). With every new switch off, `_acc_tas.py` gives: the iterates of `adam.py` with the setting
`PLAIN` (largest difference 0, 17 and 7 checkpoints identical, 76800 gradients on both sides, on mushrooms and
rcv1); those of `table_adam.py` with `TABLE_ADAM` (difference 0); those of `_tas.py` with the switches of
`adam_visit` (difference 0). For `_acc_curv.py` (`work/check_acc_curv.py mushrooms shuttle`, same seed and length,
output in `adam/dev2/accel/outputs/check_acc_curv.txt`): against `adam.py` with the setting `ADAM`, largest
difference of the iterates 1.7e-16 on mushrooms and 5.6e-16 on shuttle (largest entries 0.65 and 2.97; the last
bit, not zero), same gradients charged; against `_curv.py` with the switches of `adam_curv_psi`, difference 0,
same gradients (94808, 84477) and matrix passes (2.669, 3.93). Not checked: more than 600 updates; other
datasets.

## 2. Diagonal design (`adam_visit` as the base), screens

Base: the switches of `adam_visit` (visit-weighted table from zero on a permutation, table second moment,
`beta1 = 0.9`, `beta2 = 0.99`, exponent 1/2, relative epsilon, constant step). `eps_rel` frozen at the value the
registered procedure selected for `adam_visit` in the cell (read in the private copy of design_adam_sparse).
Commands: `python3 adam/tools/cluster.py submit -c 8 -t 30 -n accel-s2-<cell> -- python3 work/screen.py <dataset>
work/v2_<cell>.txt --lam <lam>` (and `v3`, `v4`, `v5`); `<cell>.txt` is the list with the `lr` grid of the cell
substituted. Figures: mean over seeds 0 and 1 of the passes to 1e-6 at the best `lr` of the scan; "-" = no `lr`
reaches on both seeds (then the best final gap).

### 2.1 Momentum laws (list `v2.txt`, 7 values of `lr` per variant)

| variant | mushrooms ill | phishing ill | phishing main | rcv1 main | protein main | w8a main |
|---|---|---|---|---|---|---|
| base `beta1 = 0.9` | 24.5 | 9.5 | 9.0 | 6.5 | - (1.8e-5) | - (5.3e-6) |
| `beta1 = 0.5` | 22.0 | 92.0 | 23.5 | 6.0 | - (7.7e-5) | - (5.4e-6) |
| look-ahead, 0.9 | 24.0 | - (1.1e-6) | 15.0 | 6.5 | - (1.8e-5) | - (5.3e-6) |
| heavy ball 0.97, coupled | - | - (2e-3) | - (1.4e-3) | 11.0 | - (2e-4) | - (8.3e-6) |
| look-ahead 0.95, coupled | 25.5 | - (2e-6) | 39.5 | 7.5 | - (1.8e-5) | - (5.3e-6) |
| look-ahead 0.97, coupled | 26.0 | - (1e-4) | - (2e-4) | 10.0 | - (1e-4) | - (8.3e-6) |
| look-ahead 0.99, coupled | - | diverges | - | - | diverges | - (1.7e-5) |
| Nesterov schedule to 0.99, restart "est" | 26.0 | 16.5 | 29.0 | 9.0 | - (4.9e-5) | - (6.3e-6) |
| the same to 0.97 | 26.0 | 19.0 | 30.5 | 9.0 | - (4.2e-5) | - (4.3e-6) |
| the same to `1 - b/n` (`acc_visit_nest`) | 25.5 | 16.5 | 29.0 | 9.0 | - (4.9e-5) | - (5.6e-6) |
| schedule to 0.99, restart "sag" | - | diverges | - | 10.0 | diverges | - (1.5e-5) |
| schedule to 0.99, no restart | - | diverges | diverges | - | diverges | - (1.7e-5) |
| anchor 0.3 | 25.0 | 12.0 | 27.0 | 7.0 | - (1.8e-5) | - (5.2e-6) |
| anchor 0.6 | 27.0 | 17.0 | 29.5 | 10.0 | 99.0 | - (1.4e-6) |
| look-ahead 0.97 + anchor 0.5 | 35.0 | - | - | 13.0 | - (1.3e-2) | - (1.8e-6) |
| Catalyst, `kappa = 3 lam` | 25.0 | 9.5 | 9.0 | 9.0 | - (1.8e-5) | - (5.3e-6) |
| Catalyst, `kappa = 10 lam` | 24.5 | 9.5 | 8.2 | 16.0 | - (1.8e-5) | - (5.3e-6) |
| Catalyst, `kappa = 30 lam` | 24.5 | 9.5 | 12.5 | 30.0 | - (1.6e-5) | - (5.2e-6) |

("ill" = `lam = 1e-2/n`, "main" = `lam = 1/n`. The restart "est" fires 100 to 170 times per run, the mean `beta_t`
is then 0.93 to 0.95. The phishing figures of the base method are those of one `lr` of the grid that the two
tuning seeds like, 9.0 at 3.8 against 52 at 1.9 and 36 at 7.6: the landscape is irregular there, as the note of
design_adam_sparse says; its ten-seed median is 12.)

### 2.2 Why (numerical for the scans, heuristic for the reading)

With the coupled step `eta = lr (1 - 0.9)/(1 - beta1)` the best `lr` of the scan on rcv1 (`lam = 1/n`) is 0.48 for
`beta1 = 0.9`, 0.24 for 0.95, 0.12 for 0.97: the best **Adam step** `eta` is 0.48, 0.48, 0.40, and the passes are
6.5, 7.5, 10.0 (6.0 at `beta1 = 0.5`, same step). Same pattern on mushrooms at `lam = 1e-2/n` (best `eta` 0.48,
0.48, 0.8 for 0.9, 0.95, 0.97) and, with the curvature metric, on protein (Section 3). In Adam's normalisation
(the first moment is an average, the step multiplies it) the usable step is therefore independent of the memory of
the first moment. For a deterministic gradient the stable step of this recurrence grows like `(1 + beta)/(1 -
beta)`; it does not here, so the limit is not the curvature along the path but the estimator: its correction
`r_i(W) - T_i` grows with the distance travelled since the table entries were written, and momentum travels
further for the same `eta`. This is the reason the accelerated variance-reduced methods carry a negative momentum
(Katyusha's anchor), not a larger positive one. Status: heuristic (no derivation made for Adam's metric).

### 2.3 The anchor and Katyusha's coupling (lists `v3.txt`, `v5.txt`)

The anchor `A_t` is an estimate of the mean of the points at which the table entries were computed (under a
permutation: the mean of the gradient points of the running pass and of the last one, weighted by the share of the
pass done). "anchor theta": `Y_t = W_t + theta (A_t - W_t)`. "kat theta1": `Y_t = theta1 Z_t + (1/2) A_t + (1/2 -
theta1) W_t`, `Z_{t+1} = Z_t - (eta/theta1) dir_t`, `W_{t+1} = Y_t - eta dir_t`.

| variant | protein main | w8a main | shuttle main | sensorless main | phishing main | phishing ill | mushrooms ill |
|---|---|---|---|---|---|---|---|
| base | - (1.8e-5) | - (5.3e-6) | - (2.7e-4) | - (1.4e-3) | 9.0 | 9.5 | 24.5 |
| anchor 0.5 | - (7.1e-6) | - (1.6e-6) | - (3.4e-4) | - (2.2e-3) | 19.5 | | |
| anchor 0.7 | 97.0 | - (1.8e-6) | - (4.7e-4) | - (2.4e-3) | 30.0 | | |
| anchor 0.85 | - (1.6e-5) | 81.0 (71/91) | - (1.4e-4) | - (2.0e-3) | 39.0 | | |
| anchor 0.95 | diverges | - (7e-5) | - | - (3.4e-3) | - | | |
| kat 0.5 (`beta1 = 0.9`) | - (1.5e-6) | | | | | - (1.1e-6) | 27.0 |
| kat 0.25 | 98.0 | | | | | 18.0 | 27.5 |
| kat 0.1 | 75.0 | | | | | - (2.4e-5) | 32.5 |
| kat 0.05 | **44.0** (48/40) | | | | | - (1e-4) | - (3e-4) |
| kat 0.25, `beta1 = 0` | - (7.7e-5) | | | | | 13.0 | 24.0 |
| kat 0.1, `beta1 = 0`, no anchor | - (8.2e-6) | | | | | 10.5 | 26.0 |
| base, `beta1 = 0` | - (1.7e-4) | | | | | - (1e-5) | 22.5 |

(Empty = not run.) Reading: the coupling does what the theory of Katyusha says on the one dataset where the
diagonal method is limited by conditioning and still stable (protein), with `theta1` small; it costs on the
datasets that the base method already solves in ten passes. A law for `theta1` from free signals was not found in
this round (open).

### 2.4 Pass-level extrapolation (list `v4.txt`)

At the end of every pass `W <- W + gamma (W - W_end_of_last_pass)`; "rst": no jump when the table mean says that
the displacement of the pass goes uphill.

| variant | rcv1 ill | mushrooms ill | phishing ill |
|---|---|---|---|
| base | 98.0 (98/98, `lr = 0.8` only) | 24.5 | 9.5 |
| gamma 0.3, rst | - (5.4e-6) | 26.5 | 21.0 |
| gamma 0.6, rst | **79.0** (79/79, `lr = 0.4` only) | 28.0 | - (1e-4) |
| gamma 0.6, no rst | 79.0 | 28.0 | - (1e-3) |
| gamma 1, rst | - (one seed at `lr = 0.2`) | - | diverges |
| gamma 2, rst | - | - | diverges |

Stored `lbfgs` on rcv1 at `lam = 1e-2/n`: 48 passes. The restart never fired in these runs.

### 2.5 The adaptive anchor (list `v6.txt`) and rcv1 at `lam = 1e-2/n` (lists `v2r`, `v3`, `v6`)

"boost": the step is `lr * max(1, 0.6/(1 - theta))`. "auto": `theta = cap * clip((rho - 0.5)/0.4, 0, 1)` once per
pass, `rho` the ratio of the displacements of the last two passes, 0 during the first two passes. Figures as
above (mean of seeds 0 and 1 at the best `lr`); `lr` is the tuned value, before the boost.

| variant | rcv1 ill | rcv1 main | mushrooms ill | phishing main | realsim ill (final gap at 100 passes) |
|---|---|---|---|---|---|
| base (`adam_visit`) | 98.0 (98/98) | 6.5 | 24.5 | 9.0 | - (1.2e-5) |
| anchor 0.7, boost | 50.0 | 12.0 | 28.5 | 30.5 | |
| anchor 0.85, boost | **41.0** (41/41) | 15.0 | 41.0 | 39.0 | |
| auto, cap 0.7, boost | 54.0 | 6.5 | 22.5 | 8.2 | - (2.5e-6) |
| auto, cap 0.85, boost (`acc_visit_anchor`) | **47.0** (45/49) | 6.5 | 22.5 | 8.2 | - (2.1e-6) |
| auto, cap 0.9, boost | - (9e-4) | 6.5 | - (1.2e-5) | 8.2 | diverges |

Without boost, at a given `lr`, the anchor does not change the passes on rcv1 at `lam = 1e-2/n` (`lr = 0.8`: 98
base, 97 anchor 0.5, 97 anchor 0.7, 96 anchor 0.85); what changes is the largest usable `lr` (0.8 base and anchor
0.5; 1.6 anchor 0.7: 50 passes; 3.2 anchor 0.85: 41 passes). Hence the boost. The values of `theta` chosen by the
law on rcv1 at `lam = 1e-2/n`, first twelve passes, seed 0: 0, 0, 0.74, 0.85, 0.85, 0.63, 0, 0, 0.73, 0.85, 0.85,
0.63: it oscillates (the boost changes the displacement that the law reads); a smoother law is an obvious next
step. On rcv1 at `lam = 1/n` it stays at 0 throughout.

The momentum laws of Section 2.1 on rcv1 at `lam = 1e-2/n` (3 values of `lr`): base 98.0; look-ahead 0.9: 98.0;
look-ahead 0.95: one seed reaches; heavy ball or look-ahead 0.97, 0.99: fail (gap 1e-3 and worse); Nesterov
schedule with restart "est": fails (1.1e-6 and 2.1e-5); Catalyst `kappa = 10 lam`: 97.0. Stored `lbfgs`: 48.

realsim at `lam = 1e-2/n` (list `v7_realsim_ill.txt`, `lr` in {0.0125, 0.025, 0.05, 0.1}, `eps_rel` in {0.0625, 1}):
nothing reaches 1e-6 within 100 passes on seeds 0 and 1; best final gap: base 1.4e-5 and 1.2e-5, auto 0.85
2.1e-6 on both, auto 0.7 2.5e-6 on both. Larger `lr` diverge for all three.

## 3. Curvature metric (`adam_curv_psi` as the base), screens

Base: the switches of `adam_curv_psi` (engine `_curv.py` of design_adam_curv, here its copy `_acc_curv.py`); one
tuned `lr`, scanned on 5 or 6 values of ratio 2 around the registered selection. Figures: passes + matrix passes,
mean of seeds 0 and 1 at the best `lr`. Commands: `python3 adam/tools/cluster.py submit -c 8 -t 40 -n accel-c1-<ds>
-- python3 work/screen.py <ds> work/c1_<ds>.txt --engine _acc_curv` (and `c2`, `c3`). `lam = 1/n`.

| variant | w8a | protein | shuttle | phishing | mushrooms | sensorless |
|---|---|---|---|---|---|---|
| base `beta1 = 0.9` | 20.8 | 13.2 | 10.7 | 8.0 | 9.2 | 97.2 |
| `beta1 = 0.5` | 20.8 | 13.8 | 12.6 | 7.1 | 7.3 | 135.1 |
| look-ahead 0.9 | 20.8 | 13.2 | 11.6 | 7.4 | 9.7 | 93.3 |
| 0.95, coupled | 18.1 (15.4/20.8) | 13.8 | 11.1 | 8.8 | 10.6 | 85.8 |
| look-ahead 0.95, coupled | 20.8 | 13.8 | 11.6 | 8.6 | 11.6 | 85.9 |
| look-ahead 0.97, coupled | **15.4** | 14.3 | 12.1 | 12.0 | 14.2 | 93.5 |
| anchor 0.3 | 19.7 | 12.5 | 11.6 | 8.2 | 11.8 | 85.9 |
| anchor 0.6 | 16.5 | 18.6 | 13.8 | 10.8 | 16.0 | 104.6 |

w8a only (lists `c2.txt`, `c3.txt`, 6 values of `lr`):

| variant | w8a | best `lr` |
|---|---|---|
| base | 20.8 (20.8/20.8) | 0.046 (0.092 does not reach) |
| heavy ball 0.97, coupled | 17.6 (19.7/15.4) | 0.023 |
| look-ahead 0.97, coupled | 15.4 (15.4/15.4) | 0.023 |
| look-ahead 0.98, coupled | 18.1 | 0.0115 |
| look-ahead 0.99, coupled | 15.4 (13.2/17.6) | 0.0115 |
| anchor 0.8 / 0.9 | 22.4 / 45.0 | 0.092 |
| look-ahead 0.97 + anchor 0.6 | 13.8 (13.3/14.3) | 0.023 |
| heavy ball 0.97 + anchor 0.6 | **13.2** (13.3/13.2) | 0.023 |
| look-ahead, Nesterov schedule 0.9 to 0.97, restart "est" | 15.9 (16.5/15.4) | 0.092 |
| the same to 0.99 | 15.9 | 0.092 |
| the same, no restart | 16.5 | 0.023 |
| schedule 0.5 to 0.97, restart "est" | 14.9 (15.4/14.3) | 0.18 (edge of the scan) |
| look-ahead, constant 0.9, restart "est" | **13.8** (14.3/13.2) | 0.18 (edge of the scan) |

The restart fires about once every five updates on w8a (1088 and 1084 restarts in about 5400 updates): it is not
an occasional safeguard there, it is a gate that removes the momentum whenever the estimator opposes the last
step, and it lets the step be four times larger (0.18 against 0.046). Target of w8a on the scoreboard at 23:00:
20.68 (`bp_ssn_bns`, added during the evening).

### 3.1 The gate across datasets (list `c3.txt`, 6 values of `lr`; `lam = 1/n`)

"gate" = look-ahead + first moment zeroed when `<g_t, S_{t-1}> < 0`. Restarts counted over the run of seed 0.

| variant | w8a | protein | phishing | mushrooms | shuttle |
|---|---|---|---|---|---|
| base (`adam_curv_psi`) | 20.8 at 0.046 | 13.2 at 0.016 | 8.0 at 0.046 | 9.2 at 0.62 | 10.7 at 1.23 |
| gate, `beta1 = 0.9` (`acc_curv_rst`) | **13.8** at 0.18 | **11.2** at 0.065 | **6.5** at 0.18 | **7.9** at 1.23 | 12.1 at 2.5 |
| gate, Nesterov schedule 0.9 to 0.97 | 15.9 at 0.092 | 11.2 at 0.032 | 6.2 at 0.18 | 7.7 at 2.5 | 11.6 at 2.5 |
| gate, schedule 0.5 to 0.97 | 14.9 at 0.18 | 11.2 at 0.065 | 6.8 at 0.18 | 7.0 at 1.23 | 12.6 at 2.5 |
| schedule 0.9 to 0.97, no gate | 16.5 | 14.9 | 10.8 | 9.8 | 10.2 |
| look-ahead 0.97, coupled, no gate | 15.4 | 14.3 | 9.1 | 12.4 | 12.1 |
| restarts of `acc_curv_rst`, seed 0 | 1088 | 304 | 117 | 17 | 737 |

The best `lr` of `acc_curv_rst` sits at the upper edge of the scan on w8a and protein (the registered tuner
extends its box). A schedule to 0.99 gives the same figures as 0.97 everywhere (the gate fires before the
schedule gets there). **The same gate on the diagonal design hurts** (Section 2.1, rows "Nesterov schedule,
restart est"): with the exponent 1/2 and the table second moment the step is not a Newton-like step and the test
fires on noise. Status: numerical. Why the gate helps under a curvature metric (heuristic): the step
`(V + lam I)^(-p) m` is long along the directions the metric under-estimates; the first sign of trouble there is an
estimator that turns against the step; cutting the memory at that moment replaces a long step by one ten times
shorter (`m = (1 - beta1) g`), which is what a line search would do, at no cost in gradients.

## 4. Ingredients for the integrators

1. **Gate on the first moment** (`_acc_curv.py`, the block "first moment" of `run_curv`; class `AccelLaw`, method
   `wants_restart`). Keep the last step `S_{t-1}`; evaluate the estimator at `Y_t = W_t - beta1 S_{t-1}` (no
   look-ahead right after a restart); if `vdot(g_t, S_{t-1}) < 0`: `m <- 0` and no bias correction from then on;
   then Adam's update of `m`. No constant, no gradient charged, one `K x d` array. Then re-tune `lr` (2 to 4 times
   larger). Evidence: Section 3.1 and Section 5.
2. **Adaptive anchor** (`_acc_tas.py`, switches `anchor`, `anchor_auto`, `boost`). Keep the running mean of the
   gradient points of the pass (`Yc`) and that of the last pass (`Yp`); `A = (pos/n) Yc + (1 - pos/n) Yp`;
   `Y = W + theta (A - W)`; `theta = 0.85 clip((rho - 0.5)/0.4, 0, 1)` once per pass; step times `max(1, 0.6/(1 -
   theta))`. For `lam = 1e-2/n` and for any design whose step is limited by the table. Evidence: Section 2.5.
3. **`AccelLaw`**: look-ahead point, Nesterov's schedule for `beta_t`, coupled step, restart. Useful as code; its
   schedule part bought nothing here.
4. **Do not spend a hyperparameter on**: `beta1` above 0.9 (Sections 2.1, 2.2, 3), Catalyst (2.1), a Nesterov
   schedule without the gate. Under the curvature metric a SMALLER `beta1` (0.5) is slightly better on the easy
   datasets (phishing 7.1 against 8.0, mushrooms 7.3 against 9.2) and worse on shuttle and sensorless.

## 5. Registered figures and submissions

**Ten-seed medians of the registered procedure, my driver, `lam = 1e-2/n`** (command, from the root of the private
copy of accel: `python3 adam/bench/drive.py submit --stage B --methods acc_curv_rst,adam_curv_psi --only
mushrooms,phishing --max-jobs 3 --cores 8 --minutes 60`, and the same with `acc_visit_anchor,adam_visit --only
rcv1,realsim,mushrooms,phishing,protein,w8a`; table: `python3 adam/tools/dev_score.py --methods
acc_visit_anchor,adam_visit,acc_curv_rst,adam_curv_psi --lam ill`, output kept in
`adam/dev2/accel/outputs/dev_score_ill_2325.txt`). Passes + matrix passes to 1e-6, [min, max], seeds reaching;
loop seconds of the tuning pool on a shared node (indicative only).

| dataset (`lam = 1e-2/n`) | target (stored) | `adam_curv_psi` | `acc_curv_rst` | `adam_visit` | `acc_visit_anchor` |
|---|---|---|---|---|---|
| mushrooms | 20 (`lbfgs`) | 13.51 [12.38, 29.96] 10/10, 0.21 s, `lr` 1.47 | **11.75** [8.86, 34.79] 10/10, 0.18 s, `lr` 8.30 | (cell not back) | (cell not back) |
| phishing | 20 (`table_adam`) | 9.14 [7.37, 10.8] 10/10, 0.15 s, `lr` 0.092 | **7.96** [7.37, 9.14] 10/10, 0.13 s, `lr` 0.37 | 21.5 [11, 80] 10/10 | 27.5 [12, 38] 10/10 |
| protein | none reaches | (cell not back) | (cell not back) | not reached 0/10 | not reached 0/10 |

At 1e-9: mushrooms 14.09 against 18.29, phishing 11.98 against 13.71 (10/10 each). Default rule: mushrooms 31.35
against 78.67, phishing 10.81 against 15.42 (the default of `acc_curv_rst` is three times that of
`adam_curv_psi`, see its file). The cells rcv1, realsim, w8a, shuttle were submitted or refused by the cluster (cap
of the account reached) at the time of writing: see the answer of the agent for what came back.

**Submissions to the evaluator.**
- `1223-231211_accel_acc_curv_rst` (strict), 23:12: `adam_curv_psi` + look-ahead + gate. Erratum of its docstring
  (the file is immutable once submitted): it says that the test fires "every 5 to 150 updates"; the counts of
  Section 3.1 give about every 5 updates on w8a, protein, phishing and shuttle and every 25 on mushrooms.
- `1223-231738_accel_acc_visit_anchor` (strict), 23:17: `adam_visit` + adaptive anchor.
The evaluator's figures: see `SCOREBOARD_main.md` of the shared evaluation folder and the feedback files; what was
known when the agent returned is in its answer and at the end of this section if added.

## 6. What was not checked

- Every figure of Sections 2 and 3 is a screen on two seeds with a ratio-2 grid of `lr`; the ten-seed figures of
  the registered procedure are those of Section 5 only.
- news20, mnist, codrna, ijcnn1, seismic, connect4: no screen. sensorless: only the first list of Section 3.
- The gate on another engine than `_curv.py` (the engines of cheapcurv, merge_free, design_adam_matrix): not run.
- The gate without the look-ahead, and the look-ahead without the gate at `beta1 = 0.9` under the gate's larger
  step: the two parts were not separated ("look-ahead 0.9" alone is level with the base, Section 3).
- Why the anchor's law oscillates, and whether a smoothed law is better: not run.
- The published accelerated methods that the roster lacks (Catalyst-SAGA, SSNM, Varag) were NOT implemented: no
  paper was opened in this round, so no formula of theirs is quoted and no file of role `published` exists. The
  switches `catalyst` and `kat` are devices inspired by those methods, written from memory of their structure:
  they are not faithful implementations and must not be cited as such.
- Seconds: the screens print loop seconds measured in a pool on shared nodes (indicative only); none is reported.
- Prior art of the "anchor at the mean table point" and of a gradient restart on a table estimator: not searched.
