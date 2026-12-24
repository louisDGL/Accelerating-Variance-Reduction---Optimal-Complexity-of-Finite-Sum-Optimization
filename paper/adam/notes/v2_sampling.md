# Second round, lineage `sampling`: the law that draws the minibatch of a table-fed Adam

Round 1 of the lineage, 23 Dec 2026, 22:38 to about 00:45. Every figure of this note is a **development result**
(protocol, Amendment 4, A4.2): the datasets were used to design the methods. Status labels: proved, derived,
numerical, heuristic, open, refuted. Kinds of figures: "tuning seeds" (seeds below 10, script `abl.py`, never a
reporting seed), "ten-seed median of the registered procedure, mine" (driver of my private copy, read by
`adam/tools/dev_score.py`), "evaluator's" (scoreboard). The note is written as the work goes.

## 0. Overview

**What was asked.** The law that draws the minibatch and orders the samples, as a module for any table-fed Adam,
with ablations at equal metric and step, for the two leading designs: the dense matrix design `adam_curv_psi`
(design_adam_curv) and the diagonal design `adam_visit` (design_adam_sparse).

**Main result: the batch law is what the diagonal design was missing.** `smp_visit_mix` is `adam_visit` with one
change: half of `psi` of each batch (`psi` = dispersion of the squared row norms, 0 on normalized rows) is drawn by
importance on a curvature bound, the rest walks through the permutation, and the table correction keeps the
structure of the visit weight (Section 2.2, weights "visit"). Every constant, the box and the default rule are
those of `adam_visit`; no matrix pass, no second-order primitive. Ten-seed medians of the registered procedure,
**mine** (the evaluator's are in Section 5 when they exist), against the evaluator's cells of `adam_visit`:
(missing: HEAD_VISIT)
The count printed by `dev_score.py` in my copy is given in Section 5 with the targets in force at that time (they
were lowered during the night by added published baselines). **Caveats that a reader must have before quoting
it**: (i) mushrooms (13.01 against a target of 13.18) and phishing (12.5 against 12.54) are below their targets by
less than the resolution of the checkpoints (one pass above 8 passes, half a pass below), and phishing ranges from
7.5 to 19 over the seeds; (ii) on w8a the method reaches 1e-6 on ten seeds of ten but in 48 passes, far above the
target; (iii) at 1e-9 the count of the same runs is lower (Section 5); (iv) the loop seconds are 1.5 to 3.5 times
those of `adam_visit` on the small datasets (the law costs a cumulative sum over `n` every `n/(20 b)` updates and a
`unique` per batch; pool timings, indicative); (v) the choice of the weights was made on the tuning-seed tables of
Section 4, and five law variants of the diagonal design were looked at on these datasets before this one was
submitted; (vi) nothing was run at `lam = 1e-2/n`.

**Second result: one change of weights takes the matrix design below the new w8a target.** `smp_curv_vis` is
`adam_curv_psi` with the weights "visit" and the floor 0.03 of the law. Registered procedure, mine: (missing: HEAD_CURV)
The first candidate, `smp_curv_pmax` (a minimum importance share of a quarter of the batch), gives phishing 6.78
against 7.37 and protein 12.54 against 13.22 and is identical elsewhere among the five datasets run.

**What is delivered.**
1. `adam/dev2/sampling/_smp_law.py`, class `BatchLaw` (and `_smp_law_v2.py`, the same with capped weights): six
   laws (independent batches, permutation, permutation with visit weights, stratified permutation, permutation
   part + importance part, pure importance), four scores (row norms, curvature bound, stored residual norms,
   curvature alone), four weightings (exactly unbiased, "visit", "cap", "refresh"), three rules for the size of
   the importance part. Three calls per update (Section 2). Nothing in it is charged: it reads row norms and
   residuals that the loop has computed anyway.
2. Two engines that use it and reproduce the two base designs **to the last bit** on their original settings
   (Section 6): `_smp_curv.py` (= `_curv.py` + the law) and `_smp_tas.py` (= `_tas.py` + the law).
3. Three method files, label **strict**, submitted to the evaluator (Section 5): `smp_visit_mix`, `smp_curv_vis`,
   `smp_curv_pmax`.
4. The tables "law x dataset" of Sections 3 and 4 (tuning seeds, three to eight seeds per cell).

**What the ablations say (numerical, tuning seeds; Sections 3 and 4).**
- **Both parts of the mixed law are needed, in this order**: (i) a permutation part with the visit weight
  (permutation without it: geometric-mean ratio 1.40 to the base in the matrix design, 1.66 in the diagonal
  design); (ii) an importance part on the datasets with dispersed rows (without it the matrix design does not
  reach shuttle and sensorless and needs 33.5 passes instead of 20.2 on w8a; the diagonal design reaches neither
  shuttle, w8a nor sensorless). Pure importance sampling without a permutation part is the worst law of both
  designs (1.57 and 1.62).
- **Score.** The curvature bound `(kappa_i + mean kappa) |x_i|^2` beats the row norms alone, the stored residual
  norms of `tad_floor` (they fail on shuttle and sensorless in the matrix design and on shuttle and w8a in the
  diagonal design) and the "square-root" law that a staleness argument suggests (refuted, Section 2.3). The floor
  0.1 and the offset 1 of the law are near a flat optimum.
- **Exact unbiasing against biased variants.** Matrix design: the exactly unbiased weights are level with the
  weights "visit" on average (1.00 against 1.02 over ten datasets) but the two differ by dataset: "visit" is
  better on w8a (at every step tried, by 1 to 2 passes, eight seeds), sensorless and protein, and worse on ijcnn1
  and connect4 by half a pass. Diagonal design: the unbiased weights lose on seismic, phishing and codrna (whose
  importance part is one row of 128, with weights up to 1280) and win on shuttle (10.1 against 14.2); "visit" is
  the only mixed law that loses nowhere by more than 15 %.
- **Size of the importance part.** `b psi/2` (the rule of design_adam_curv) is confirmed against fixed shares
  (1/4, 3/8, 1/2, 5/8, 3/4) and against `psi` and `psi/4`. A floor of a quarter of the batch helps the matrix
  design on phishing and protein (tuning seeds and reporting seeds agree).
- **Leverage-type scores in the metric** (row sizes `x_i^T (Sigma + K lam)^-1 x_i` from Gaussian directions,
  charged): a real gain on sensorless in the matrix design (64.2 against 89.6, eight seeds, with twice the step),
  not worth their charge on the binary datasets, unstable on w8a with few directions (Section 3.3).
- **Sparse data**: no law improves on the visit weight (rows are normalized; importance by `kappa_i` alone or by
  residual norms does not help). With the rule `psi` the mixed law is exactly `adam_visit` there.
- **Stratified reshuffling** (every batch takes one row of each of `b` score groups; free): level with the plain
  permutation with visit weights; not kept.

**What failed** is listed in Section 7, what was not checked in Section 8.

## 1. Setting, files, commands

Private copy of the harness made with `bash adam/tools/dev_copy.sh sampling`; all runs are cluster jobs sent with
`adam/tools/cluster.py` from the root of that copy. Copies kept in the repository, `adam/dev2/sampling/`:

- `_smp_law.py` (the module), `_smp_curv.py`, `_smp_tas.py` (the engines), `smp_curv_pmax.py`, `smp_visit_mix.py`
  (the method files);
- `abl.py` (the ablation script), `table.py` (prints the tables below from its raw lines), `check_equiv.py`,
  `check_adam.py` (Section 6);
- `tables/`: the tables of this note as text and the output of `check_equiv.py`.

The ablation, "at equal metric and step". `python3 work/abl.py --engine curv|tas --dataset D --round R --seeds ...
--mults ...`: the base method with every option of its file, only the batch law changed; the step is the value
selected by the evaluator's registered tuning of the base method on that dataset (table `LR` of `abl.py`; for mnist
the designers' own tuned value), times each multiplier of `--mults`, so that a law is not charged for a step tuned
for another law (`eps_rel` of `adam_visit` is kept at its tuned value). A run stops at a relative gap of 1e-6 or
at 100 passes. Cell of a table: the median over the seeds of passes + matrix passes to 1e-6, with the log-linearly
interpolated crossing between the two checkpoints around it (the registered figure has a resolution of one pass
above 8 passes, too coarse to compare laws), at the best multiplier for which **every** seed reaches (the
multiplier in brackets); "-": no multiplier with every seed reaching; "nr": not run. The last columns give the
number of datasets reached, the number at or below the base, and the geometric mean of cell/base over the datasets
where both reach (with their number).

**Limits of these tables, to be read before any figure.** (a) Three seeds (round 1), four (round 2), eight
(round 3): a difference of 5 to 10 % between two cells is within the noise. (b) The best of three or four steps on
a ratio-2 grid is not the registered tuning (24 configurations on a ratio-2^(1/4) grid): a law whose best step lies
between two grid points is penalized. (c) The seeds 0 and 1 are also the tuning seeds of the registered procedure.
(d) The interpolated crossing is not the registered figure. Only Section 5 gives registered figures.

## 2. The module

### 2.1 Contract

```python
law = _smp_law.BatchLaw(prob, seed, b, law="mix", score="curv", weights="balance",
                        share=0.5, share_rule="psimax", share_min=0.25, floor=0.1, lip=1.0)
idx, coef, nb = law.draw()            # distinct rows; coef: None, a float, or one weight per row; nb: divisor
cur = prob.residuals(W, idx)          # the only charged call
g = law.estimator(prob, W, R, Gbar, idx, coef, nb, cur)   # g_t; updates the table R, its mean Gbar and the scores
```

`estimator` computes `g = Gbar + lam W + (1/nb) sum_j coef_j (cur_j - R_j) x_j^T` with the table before the update
(one back-projection for the weighted and the unweighted sums), then writes the rows. An engine that keeps its own
table code calls `law.draw()` and `law.wrote(idx, cur)` only (this is what the two engines do). Options `rng`,
`sizes`, `kap` let the engine share its generator, its row sizes and its `kappa` array with the law; `set_sizes`
replaces the row sizes (for instance by sizes in a metric, computed and charged by the caller). Deterministic
given the seed. Memory: at most 5 n floats.

### 2.2 Laws, scores, weights

| law | rows of the batch | weight of the table correction |
|---|---|---|
| `iid` | the common independent stream of the harness | 1 |
| `rr` | blocks of a fresh permutation per pass | 1 (plain SAGA under reshuffling: biased) |
| `rrw` | the same | `u/n`, `u` = rows not yet visited in the pass (visit weight of `adam_visit`, `rrw` of `_curv.py`) |
| `srw` | stratified permutation: rows sorted by score, cut into `b` groups, one row of each group per batch | `u/n` |
| `mix` | `b - b_imp` rows of the permutation + `b_imp` independent draws from `p` | `balance`, `visit` or `refresh` |
| `imp` | `b` independent draws from `p` | `1/(n p_j)` |

`p_i = (1 - floor) s_i^power / sum(s^power) + floor/n`. Scores `s_i`: `norm` `|x_i|^2`; `curv`
`(kappa_i + lip mean kappa) |x_i|^2` with `kappa_i = 1 - |p_i|^2` at the table point of row `i` (a bound of the
curvature of the loss of row `i`; `1 - 1/K` before the row is written); `resid` `(|R_i| + lip mean|R|) |x_i|` (stored
gradient norms, the law of `tad_floor`); `kappa` (no row size).

Weights of the law `mix`, with `Q_j = ((b - b_imp)/b) 1[j unvisited]/u + (b_imp/b) p_j` the density of the mixture
actually sampled:
- `balance`: `1/(n Q_j)` for every draw. **Derived**: conditionally on the past, the expectation of
  `(1/b) sum_draws D_j/(n Q_j)` is `(1/n) sum_j D_j [((b - b_imp)/b) 1[j unvisited]/u + (b_imp/b) p_j] / Q_j =
  (1/n) sum_j D_j`: the estimator of the table-mean correction is exactly unbiased, whatever the scores. With
  `b_imp = 0` it is the visit weight `u/n` restricted to the unvisited rows, which is then biased by the dropped
  visited part; with `b_imp > 0` the importance part covers the visited rows, with weights up to `b/(b_imp floor)`.
  This is the law `strat` of `_curv.py` (design_adam_curv), unchanged.
- `visit`: the same weight for the rows not yet visited in the pass, 0 for the rows already visited (their draw
  only refreshes the table). Unbiased for the unvisited part of the correction, drops the visited part as the
  visit weight does; the weights are bounded by `n/u * b/(b - b_imp)`.
- `refresh`: the importance rows only refresh the table; the permutation rows carry `u/n`.

Size of the importance part: `b_imp = round(b share psi)` (`psi`: `psi = 1 - (mean z)^2/mean z^2` of the row sizes
`z_i = |x_i|^2`; rule of `adam_curv_psi`), `round(b share)` (`fixed`), or `round(b max(share_min, share psi))`
(`psimax`). Values of `b_imp` under the rule `psi` with share 1/2 (read in the runs): mushrooms 45, phishing 7,
codrna 1, shuttle 60, ijcnn1 16, protein 8, w8a 61, seismic 42, connect4 38, sensorless 64 of 128; 0 on rcv1 and
realsim (normalized rows).

### 2.3 A heuristic that the runs refute

The variance of the correction is `sum_i |D_i|^2/(n^2 p_i)` and `|D_i|` grows like `L_i` times the age of the table
entry, itself `1/(b p_i)` updates: minimizing `sum_i L_i^2/p_i^3` gives `p_i` proportional to `sqrt(L_i)`. The
option `power=0.5` implements it. **Refuted** in the matrix design (table of Section 3.1, lines `mix-root-*`):
it fails on shuttle and sensorless and loses on mushrooms and w8a. What the heuristic misses is, I believe, that
the stable step is set by the largest `L_i/(n p_i)` (a smoothness bound), not by the variance (heuristic, not
tested further).

## 3. The matrix design (`adam_curv_psi`, engine `_smp_curv.py`)

### 3.1 Round 1: 17 laws, seeds 0, 1, 2, multipliers 0.5, 1, 2

Command, one per dataset: `python3 work/abl.py --engine curv --dataset D` (round 1 is the default).
`base(strat)` is `adam_curv_psi` as submitted (original code path); `mix-curv-psi` is the same law through the
module (same cells: the iterates are identical, Section 6). mnist was not run with this engine (the base method
fails there for a reason that is not the law: its exponent rule, note of design_adam_curv, Section 9b).

| law | mushrooms | phishing | codrna | shuttle | ijcnn1 | protein | w8a | seismic | connect4 | sensorless | reached | <= base | gm ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base(strat) | 9.67 [1] | 7.19 [1] | 2.35 [1] | 10.37 [1] | 2.69 [1] | 12.54 [1] | 20.23 [1] | 5.20 [1] | 4.14 [1] | 88.62 [1] | 10 | 10 | 1.000 (10) |
| rr | 10.83 [0.5] | 8.94 [1] | 3.69 [2] | - | 3.71 [2] | 12.77 [2] | 39.85 [0.5] | 7.17 [2] | 7.44 [0.5] | - | 8 | 0 | 1.403 (8) |
| rrw | 10.63 [0.5] | 7.86 [1] | 2.43 [1] | - | 3.35 [1] | 11.37 [2] | 33.53 [0.5] | 4.74 [1] | 4.95 [0.5] | - | 8 | 2 | 1.123 (8) |
| srw-norm | 9.15 [1] | 8.10 [1] | 2.44 [1] | - | 2.76 [1] | 11.26 [2] | 33.83 [0.5] | 4.70 [1] | 4.96 [0.5] | - | 8 | 3 | 1.080 (8) |
| srw-curv | 9.12 [1] | 8.21 [1] | 2.33 [1] | - | 3.42 [1] | 11.42 [2] | 33.52 [0.5] | 4.78 [1] | 4.97 [0.5] | - | 8 | 4 | 1.108 (8) |
| mix-curv-psi | 9.67 [1] | 7.19 [1] | 2.35 [1] | 10.37 [1] | 2.69 [1] | 12.54 [1] | 20.23 [1] | 5.20 [1] | 4.14 [1] | 88.62 [1] | 10 | 10 | 1.000 (10) |
| mix-curv-.25 | 9.08 [1] | 6.19 [1] | 2.25 [1] | 11.06 [0.5] | 2.92 [1] | 10.51 [2] | 19.97 [1] | 5.00 [1] | 3.95 [1] | 134.85 [0.5] | 10 | 7 | 1.004 (10) |
| mix-curv-.5 | 9.09 [1] | 7.32 [2] | 2.58 [1] | 12.15 [0.5] | 3.69 [0.5] | 12.86 [1] | 13.12 [2] | 5.75 [1] | 4.92 [1] | 88.62 [1] | 10 | 3 | 1.040 (10) |
| mix-norm-psi | 9.15 [1] | 8.76 [0.5] | 3.13 [1] | 13.83 [0.5] | 2.96 [1] | 12.69 [1] | 20.74 [1] | 5.39 [1] | 4.17 [1] | 131.15 [1] | 10 | 1 | 1.137 (10) |
| mix-resid-psi | 7.91 [2] | 8.13 [0.5] | 2.45 [1] | - | 2.81 [1] | 12.85 [1] | 20.11 [1] | 5.27 [1] | 4.19 [1] | - | 8 | 2 | 1.006 (8) |
| mix-resid-.25 | 9.13 [1] | 6.67 [1] | 2.31 [1] | - | 2.93 [1] | 11.55 [2] | 20.31 [1] | 5.21 [1] | 4.11 [1] | - | 8 | 5 | 0.982 (8) |
| mix-root-psi | 9.21 [2] | 8.20 [0.5] | 2.48 [0.5] | - | 2.88 [1] | 12.55 [1] | 20.32 [1] | 5.12 [1] | 4.27 [1] | - | 8 | 2 | 1.028 (8) |
| mix-root-.25 | 10.70 [0.5] | 7.31 [1] | 2.20 [2] | - | 2.93 [1] | 12.97 [1] | 34.67 [0.5] | 5.07 [1] | 4.21 [1] | - | 8 | 2 | 1.092 (8) |
| mix-curv-psi-visit | 8.72 [2] | 7.47 [0.5] | 2.38 [1] | 11.56 [0.5] | 3.27 [2] | 11.35 [1] | 18.79 [1] | 5.42 [1] | 4.57 [2] | 81.97 [1] | 10 | 4 | 1.014 (10) |
| mix-curv-psi-refresh | 10.27 [0.5] | 7.36 [0.5] | 2.41 [1] | 13.76 [0.5] | 3.56 [2] | 11.40 [1] | 18.62 [1] | 5.56 [1] | 6.00 [1] | 89.63 [1] | 10 | 2 | 1.099 (10) |
| imp-curv | 10.53 [0.5] | 7.47 [1] | 3.72 [1] | 11.49 [1] | 5.18 [1] | 17.89 [1] | 30.73 [1] | 22.56 [0.5] | 10.03 [0.5] | 92.69 [1] | 10 | 0 | 1.570 (10) |
| lev8(strat,sigma) | 9.51 [2] | 8.07 [1] | 4.08 [2] | 10.28 [1] | 4.83 [1] | 13.77 [2] | 27.56 [0.5] | 6.95 [1] | 5.77 [1] | 69.07 [2] | 10 | 3 | 1.222 (10) |

The same at the multiplier 1 only (the step tuned for the base law):

| law | mushrooms | phishing | codrna | shuttle | ijcnn1 | protein | w8a | seismic | connect4 | sensorless | reached | <= base | gm ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base(strat) | 9.67 | 7.19 | 2.35 | 10.37 | 2.69 | 12.54 | 20.23 | 5.20 | 4.14 | 88.62 | 10 | 10 | 1.000 (10) |
| rr | 14.32 | 8.94 | 3.73 | - | 4.62 | 15.43 | - | 7.71 | 8.37 | - | 7 | 0 | 1.517 (7) |
| rrw | 11.87 | 7.86 | 2.43 | - | 3.35 | 11.64 | - | 4.74 | 6.05 | - | 7 | 2 | 1.115 (7) |
| srw-norm | 9.15 | 8.10 | 2.44 | - | 2.76 | 11.57 | - | 4.70 | 6.03 | - | 7 | 3 | 1.047 (7) |
| srw-curv | 9.12 | 8.21 | 2.33 | - | 3.42 | 11.50 | - | 4.78 | 6.01 | - | 7 | 4 | 1.075 (7) |
| mix-curv-psi | 9.67 | 7.19 | 2.35 | 10.37 | 2.69 | 12.54 | 20.23 | 5.20 | 4.14 | 88.62 | 10 | 10 | 1.000 (10) |
| mix-curv-.25 | 9.08 | 6.19 | 2.25 | - | 2.92 | 12.76 | 19.97 | 5.00 | 3.95 | - | 8 | 6 | 0.969 (8) |
| mix-curv-.5 | 9.09 | 7.33 | 2.58 | 12.30 | 3.76 | 12.86 | 20.13 | 5.75 | 4.92 | 88.62 | 10 | 3 | 1.089 (10) |
| mix-norm-psi | 9.15 | 24.47 | 3.13 | - | 2.96 | 12.69 | 20.74 | 5.39 | 4.17 | 131.15 | 9 | 1 | 1.252 (9) |
| mix-resid-psi | 9.09 | 8.46 | 2.45 | - | 2.81 | 12.85 | 20.11 | 5.27 | 4.19 | - | 8 | 2 | 1.029 (8) |
| mix-resid-.25 | 9.13 | 6.67 | 2.31 | - | 2.93 | 13.12 | 20.31 | 5.21 | 4.11 | - | 8 | 4 | 0.997 (8) |
| mix-root-psi | 12.37 | 10.20 | 2.54 | - | 2.88 | 12.55 | 20.32 | 5.12 | 4.27 | - | 8 | 1 | 1.100 (8) |
| mix-root-.25 | 16.65 | 7.31 | 2.40 | - | 2.93 | 12.97 | 74.68 | 5.07 | 4.21 | - | 8 | 1 | 1.283 (8) |
| mix-curv-psi-visit | 8.99 | 7.49 | 2.38 | 16.65 | 3.41 | 11.35 | 18.79 | 5.42 | 5.97 | 81.97 | 10 | 4 | 1.089 (10) |
| mix-curv-psi-refresh | 10.47 | 7.50 | 2.41 | - | 3.84 | 11.40 | 18.62 | 5.56 | 6.00 | 89.63 | 9 | 2 | 1.090 (9) |
| imp-curv | 36.96 | 7.47 | 3.72 | 11.49 | 5.18 | 17.89 | 30.73 | 24.55 | 10.29 | 92.69 | 10 | 0 | 1.800 (10) |
| lev8(strat,sigma) | 10.31 | 8.07 | 4.11 | 10.28 | 4.83 | 14.44 | - | 6.95 | 5.77 | 82.11 | 9 | 2 | 1.249 (9) |

Reading (numerical, three seeds).
1. `rr` -> `rrw`: the visit weight is worth a factor 1.25 in the geometric mean (1.40 -> 1.12 at the best
   multiplier), on every dataset.
2. `rrw` -> `mix-curv-psi`: the importance part is what reaches shuttle and sensorless and takes w8a from 33.5 to
   20.2; elsewhere the two are level (mushrooms 10.6 / 9.7, phishing 7.9 / 7.2, protein 11.4 / 12.5, seismic 4.7 /
   5.2, connect4 5.0 / 4.1).
3. `imp-curv` (no permutation part) loses a factor 1.57: seismic 22.6 against 5.2, connect4 10.0 against 4.1.
   With an empty table and no permutation the table is never guaranteed complete, and the visit structure is lost.
4. Scores: `mix-norm-psi` 1.14 (sensorless 131 against 89, shuttle 13.8 against 10.4); `mix-resid-*` and
   `mix-root-*` fail on shuttle and sensorless.
5. Weights: `visit` 1.01, `refresh` 1.10: the exact unbiasing costs nothing in this design.
6. Share: the fixed quarter is better than the rule on phishing and protein and worse on sensorless (134.9 against
   88.6) and shuttle; the fixed half is worse on five datasets. This is what suggested the rule
   `max(1/4, psi/2)` tested in round 2.

### 3.2 Round 2: the constants of the law, seeds 0 to 3, multipliers 0.5, 1, 2, 4

Command: `python3 work/abl.py --round 2 --seeds 0,1,2,3 --mults 0.5,1,2,4 --engine curv --dataset D`; on w8a
(multipliers 1, 2, 4) and sensorless (0.5, 1, 2) a subset of nine laws was run (`--laws`), the others are "nr".

| law | mushrooms | phishing | codrna | shuttle | ijcnn1 | protein | w8a | seismic | connect4 | sensorless | reached | <= base | gm ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base(strat) | 9.34 [2] | 7.25 [1] | 2.39 [1] | 11.00 [1] | 2.72 [1] | 12.60 [1] | 20.20 [1] | 5.21 [1] | 4.11 [1] | 88.91 [1] | 10 | 10 | 1.000 (10) |
| mix-curv-pmax | 9.34 [2] | 6.15 [1] | 2.17 [1] | 11.00 [1] | 2.90 [1] | 10.47 [2] | 20.20 [1] | 5.21 [1] | 4.11 [1] | 88.91 [1] | 10 | 9 | 0.963 (10) |
| mix-curv-.375 | 9.14 [1] | 6.56 [1] | 2.26 [1] | 10.85 [1] | 3.19 [1] | 11.42 [2] | 20.25 [1] | 5.29 [1] | 4.33 [1] | 134.56 [0.5] | 10 | 5 | 1.037 (10) |
| mix-curv-psi-fl.03 | 9.06 [1] | 7.27 [1] | 2.39 [1] | 9.65 [1] | 2.71 [1] | 12.49 [1] | 19.98 [1] | 5.20 [1] | 4.17 [1] | 85.27 [1] | 10 | 7 | 0.980 (10) |
| mix-curv-psi-fl.3 | 10.40 [0.5] | 8.03 [0.5] | 2.45 [0.5] | 11.77 [0.5] | 2.82 [1] | 12.50 [1] | nr | 5.21 [1] | 4.18 [1] | nr | 8 | 1 | 1.045 (8) |
| mix-curv-psi-lip.25 | 9.09 [1] | 7.16 [1] | 2.30 [1] | 14.25 [0.5] | 2.64 [1] | 12.53 [1] | nr | 4.99 [1] | 4.05 [1] | nr | 8 | 7 | 1.011 (8) |
| mix-curv-psi-lip4 | 9.80 [1] | 8.19 [0.5] | 2.50 [1] | 12.28 [0.5] | 2.86 [1] | 12.62 [1] | nr | 5.38 [1] | 4.13 [1] | nr | 8 | 0 | 1.054 (8) |
| mix-curv-psi-visit | 9.07 [2] | 7.40 [1] | 2.38 [1] | 11.53 [0.5] | 3.27 [2] | 11.38 [1] | 18.79 [1] | 5.42 [1] | 4.65 [2] | 85.51 [1] | 10 | 5 | 1.017 (10) |
| mix-curv-.25-visit | 9.18 [1] | 6.99 [1] | 3.02 [2] | 12.51 [0.5] | 3.49 [2] | 11.38 [1] | nr | 5.20 [1] | 4.71 [2] | nr | 8 | 4 | 1.077 (8) |
| mix-kappa-.25 | 9.26 [1] | 6.28 [1] | 2.29 [1] | - | 2.96 [1] | 11.85 [2] | nr | 5.27 [1] | 4.56 [0.5] | nr | 7 | 4 | 0.993 (7) |
| lev8 | 9.58 [2] | 8.34 [1] | 4.08 [1] | 10.14 [1] | 4.83 [1] | 13.75 [2] | - | 6.93 [1] | 5.79 [1] | 84.23 [1] | 9 | 2 | 1.229 (9) |
| levK | 9.68 [1] | 9.12 [0.5] | 2.84 [1] | 9.82 [1] | 3.73 [0.5] | 12.54 [1] | - | 6.61 [1] | 5.45 [0.5] | 64.10 [2] | 9 | 3 | 1.097 (9) |
| lev8rule | 9.20 [2] | 9.12 [0.5] | 2.39 [1] | 10.14 [1] | 3.78 [1] | 13.60 [1] | - | 6.76 [1] | 5.34 [1] | 84.23 [1] | 9 | 4 | 1.119 (9) |
| levK-visit | 9.45 [1] | 8.11 [0.5] | 3.49 [2] | 10.41 [1] | 4.41 [2] | 12.29 [1] | - | 6.76 [1] | 6.52 [1] | 66.73 [2] | 9 | 3 | 1.161 (9) |

Reading (numerical, four seeds).
1. `mix-curv-pmax` (`b_imp = b max(1/4, psi/2)`): the law differs from the base on phishing, codrna, ijcnn1 and
   protein only (32 importance rows instead of 7, 1, 16, 8); better on three of the four, worse on ijcnn1 by
   0.18 pass. Why a floor makes sense (heuristic): `psi` measures the dispersion of the row norms, while the score
   also carries `kappa_i`, which becomes dispersed during the run whatever the norms (well-classified rows have
   `kappa` near 0). The value 1/4 was chosen on these runs: adjusted on these datasets.
2. Floor of the law: 0.03 is level or slightly better (0.98; shuttle 9.65 against 11.0), 0.3 is worse. Offset
   `lip`: 0.25 and 4 are both worse than 1 on shuttle. These two constants of design_adam_curv stand.
3. `mix-kappa-.25` (score without the row norms): fails on shuttle; the row norms are needed in the score.
4. Leverage-type sizes: Section 3.3.

### 3.3 Leverage-type scores in the metric, and the heavy-tailed datasets (round 3)

The engine can replace `|x_i|^2` in the score by an estimate of `x_i^T (Sigma + K lam)^-1 x_i` (`Sigma` the Gram
matrix of update 0) from `r` Gaussian directions (`prob.project`, charged `r/(2K)` passes; option `law_metric
"sigma"` of `_curv.py`, which design_adam_curv tried and did not keep). Lines `lev8` (`r = 8`), `levK`
(`r = K - 1`, at most half a pass), `lev8rule` (`r = round(8 psi)`) of the table above: the charge is not
recovered on the binary datasets (codrna, ijcnn1, seismic, connect4), w8a fails or loses a seed, and sensorless is
the one dataset with a gain (64.1 against 88.9 with `levK` at twice the step).

Round 3 looks at w8a and sensorless alone, with eight seeds (0 to 7) and a finer grid of multipliers. Command:
`python3 work/abl.py --round 3 --seeds 0,1,2,3,4,5,6,7 --engine curv --mults ... --dataset D`.

| law | w8a | sensorless | reached | <= base | gm ratio |
|---|---|---|---|---|---|
| base(strat) | 15.09 [1.68] | 89.15 [1] | 2 | 2 | 1.000 (2) |
| mix-curv-psi-visit | 13.32 [1.68] | 77.91 [1.41] | 2 | 2 | 0.878 (2) |
| mix-curv-psi-fl.03 | 15.61 [1.68] | 81.58 [1.19] | 2 | 1 | 0.973 (2) |
| mix-curv-psi-fl.03-visit | 12.78 [2] | 74.33 [1.41] | 2 | 2 | 0.840 (2) |
| mix-curv-.625 | 15.75 [1.68] | 77.48 [1.41] | 2 | 1 | 0.952 (2) |
| mix-curv-.75 | 17.18 [1.68] | 77.48 [1.68] | 2 | 1 | 0.995 (2) |
| mix-curv-.75-visit | 14.65 [1.68] | 84.57 [1.68] | 2 | 2 | 0.960 (2) |
| lev8 | nr | 68.81 [1.68] | 1 | 1 | 0.772 (1) |
| levK | nr | 63.92 [2] | 1 | 1 | 0.717 (1) |
| lev20 | nr | 67.47 [2] | 1 | 1 | 0.757 (1) |
| levK-visit | nr | 66.73 [2] | 1 | 1 | 0.749 (1) |

(missing: ROUND3_TEXT)

Round 5 of the matrix design: the cap on the weight of the rows already visited, seeds 0 to 5
(`python3 work/abl.py --round 4 --engine curv --seeds 0,1,2,3,4,5 --mults ... --dataset D`; multipliers 0.71, 1,
1.41, 2; on w8a 1 to 2.38 and on sensorless 0.84 to 1.41 as in round 3):

| law | codrna | shuttle | ijcnn1 | w8a | connect4 | reached | <= base | gm ratio |
|---|---|---|---|---|---|---|---|---|
| base(strat) | 2.35 [1] | 10.54 [0.71] | 2.73 [1] | 20.40 [1] | 4.12 [1] | 5 | 5 | 1.000 (5) |
| mix-curv-psi-visit | 2.37 [1] | 10.92 [0.71] | 3.34 [1] | 18.79 [1] | 4.56 [1.41] | 5 | 1 | 1.054 (5) |
| cap8 | 2.32 [1] | 10.54 [0.71] | 2.78 [1] | 20.20 [1] | 4.15 [1] | 5 | 3 | 1.000 (5) |
| cap1 | 2.37 [1] | 10.50 [0.71] | 3.16 [1] | 18.99 [1] | 4.39 [1.41] | 5 | 2 | 1.029 (5) |
| cap4 | 2.35 [1] | 10.89 [1] | 2.89 [1] | 19.65 [1] | 4.16 [1] | 5 | 2 | 1.011 (5) |
| cap2-fl.03 | 2.36 [1] | 10.56 [0.71] | 3.01 [1.41] | 19.19 [1] | 4.25 [1.41] | 5 | 1 | 1.014 (5) |
| cap2 | 2.37 [1] | 10.85 [0.71] | 3.04 [1] | 19.01 [1] | 4.27 [1.41] | 5 | 1 | 1.022 (5) |
| cap2-pmax | 2.43 [2] | 10.85 [0.71] | 2.98 [1] | 19.01 [1] | 4.27 [1.41] | 5 | 1 | 1.023 (5) |

(missing: CURV_R5_TEXT)

## 4. The diagonal design (`adam_visit`, engine `_smp_tas.py`)

Round 1, 16 laws, seeds 0, 1, 2, multipliers 0.5, 1, 2 of the tuned `lr` (`python3 work/abl.py --engine tas
--dataset D`). `base(visit)` is `adam_visit` as submitted; `rrw` the same law through the module (identical).

| law | mushrooms | phishing | codrna | shuttle | ijcnn1 | protein | w8a | seismic | connect4 | sensorless | rcv1 | realsim | mnist | reached | <= base | gm ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base(visit) | 16.59 [1] | 8.21 [1] | 4.05 [1] | - | 3.71 [1] | - | - | 4.71 [1] | 5.09 [1] | - | 6.14 [1] | 5.47 [1] | 11.89 [1] | 9 | 9 | 1.000 (9) |
| rr | - | 19.65 [2] | 6.38 [1] | - | 4.46 [1] | - | - | 9.82 [1] | 7.42 [1] | - | 9.32 [1] | 8.26 [1] | 21.81 [0.5] | 8 | 0 | 1.661 (8) |
| rrw | 16.59 [1] | 8.21 [1] | 4.05 [1] | - | 3.71 [1] | - | - | 4.71 [1] | 5.09 [1] | - | 6.14 [1] | 5.47 [1] | 11.89 [1] | 9 | 9 | 1.000 (9) |
| srw-curv | 22.64 [0.5] | 9.85 [1] | 4.38 [0.5] | - | 3.56 [1] | - | - | 5.06 [1] | 5.18 [1] | - | 6.25 [1] | 5.47 [1] | 11.89 [1] | 9 | 2 | 1.073 (9) |
| srw-resid | 22.28 [0.5] | 8.41 [1] | 4.37 [0.5] | - | 3.48 [1] | - | - | 5.02 [1] | 5.64 [1] | - | 6.08 [1] | 5.48 [1] | 11.73 [1] | 9 | 3 | 1.054 (9) |
| mix-curv-psi | 12.74 [2] | 26.56 [1] | - | - | 2.81 [1] | - | - | 7.86 [1] | 3.32 [2] | - | 6.14 [1] | 5.47 [1] | nr | 7 | 5 | 1.108 (7) |
| mix-curv-.25 | 12.76 [2] | 14.88 [2] | 4.56 [1] | - | 2.87 [1] | - | - | 7.98 [1] | 3.19 [2] | - | 6.30 [1] | 5.78 [1] | 21.81 [0.5] | 9 | 3 | 1.110 (9) |
| mix-curv-.5 | 12.58 [2] | 6.63 [2] | 4.92 [1] | - | 3.61 [1] | - | - | 8.04 [1] | 4.05 [2] | - | 6.52 [1] | 5.87 [1] | 12.11 [1] | 9 | 4 | 1.015 (9) |
| mix-resid-.25 | 12.53 [2] | 11.35 [2] | 4.41 [1] | - | 2.94 [1] | - | - | 7.89 [1] | 3.51 [2] | - | 6.19 [1] | 5.75 [1] | 21.80 [0.5] | 9 | 3 | 1.081 (9) |
| mix-resid-.5 | 12.67 [2] | 8.28 [2] | 4.45 [1] | - | 3.64 [1] | - | - | 7.88 [1] | 4.10 [2] | - | 6.45 [1] | 5.87 [1] | 12.49 [1] | 9 | 3 | 1.032 (9) |
| mix-root-.25 | 14.17 [2] | 14.86 [2] | 4.38 [1] | - | 3.22 [1] | - | - | 7.87 [1] | 4.08 [2] | - | 6.79 [1] | 6.77 [1] | 21.86 [0.5] | 9 | 3 | 1.193 (9) |
| mix-curv-.25-visit | 13.02 [2] | 6.77 [1] | 4.60 [0.5] | - | 4.09 [2] | - | - | 5.19 [1] | 4.73 [1] | - | 6.34 [1] | 5.57 [1] | 11.35 [1] | 9 | 4 | 0.980 (9) |
| mix-resid-.5-visit | 12.87 [2] | 16.52 [1] | 5.89 [0.5] | - | 4.38 [1] | - | - | 6.30 [1] | 6.08 [2] | - | 6.73 [1] | 5.91 [1] | 11.31 [1] | 9 | 2 | 1.191 (9) |
| mix-curv-.25-refresh | 13.54 [2] | 9.87 [1] | 4.72 [0.5] | - | 4.27 [0.5] | - | - | 5.42 [1] | 4.76 [1] | - | 6.72 [1] | 6.14 [1] | 15.47 [1] | 9 | 2 | 1.095 (9) |
| imp-curv | 12.63 [2] | 12.18 [2] | 6.64 [0.5] | - | 4.90 [0.5] | - | - | 26.20 [0.5] | 8.76 [1] | - | 8.80 [1] | 7.72 [1] | 13.92 [1] | 9 | 1 | 1.563 (9) |
| imp-resid | 12.25 [2] | 12.73 [2] | 6.82 [1] | - | 4.98 [1] | - | - | 12.77 [1] | 7.94 [1] | - | 9.11 [1] | 8.30 [1] | 13.68 [1] | 9 | 1 | 1.450 (9) |

At the multiplier 1 only:

| law | mushrooms | phishing | codrna | shuttle | ijcnn1 | protein | w8a | seismic | connect4 | sensorless | rcv1 | realsim | mnist | reached | <= base | gm ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base(visit) | 16.59 | 8.21 | 4.05 | - | 3.71 | - | - | 4.71 | 5.09 | - | 6.14 | 5.47 | 11.89 | 9 | 9 | 1.000 (9) |
| rr | - | 27.78 | 6.38 | - | 4.46 | - | - | 9.82 | 7.42 | - | 9.32 | 8.26 | 68.35 | 8 | 0 | 2.001 (8) |
| rrw | 16.59 | 8.21 | 4.05 | - | 3.71 | - | - | 4.71 | 5.09 | - | 6.14 | 5.47 | 11.89 | 9 | 9 | 1.000 (9) |
| srw-curv | - | 9.85 | 4.44 | - | 3.56 | - | - | 5.06 | 5.18 | - | 6.25 | 5.47 | 11.89 | 8 | 2 | 1.043 (8) |
| srw-resid | - | 8.41 | 4.61 | - | 3.48 | - | - | 5.02 | 5.64 | - | 6.08 | 5.48 | 11.73 | 8 | 3 | 1.030 (8) |
| mix-curv-psi | 15.72 | 26.56 | - | - | 2.81 | - | - | 7.86 | 4.57 | - | 6.14 | 5.47 | - | 7 | 5 | 1.196 (7) |
| mix-curv-.25 | 15.66 | 26.97 | 4.56 | - | 2.87 | - | - | 7.98 | 4.57 | - | 6.30 | 5.78 | - | 8 | 3 | 1.205 (8) |
| mix-curv-.5 | 15.83 | 28.02 | 4.92 | - | 3.61 | - | - | 8.04 | 4.71 | - | 6.52 | 5.87 | 12.11 | 9 | 3 | 1.243 (9) |
| mix-resid-.25 | 15.42 | 26.27 | 4.41 | - | 2.94 | - | - | 7.89 | 4.57 | - | 6.19 | 5.75 | - | 8 | 3 | 1.193 (8) |
| mix-resid-.5 | 15.17 | 27.27 | 4.45 | - | 3.64 | - | - | 7.88 | 4.64 | - | 6.45 | 5.87 | 12.49 | 9 | 3 | 1.219 (9) |
| mix-root-.25 | 15.67 | 26.92 | 4.38 | - | 3.22 | - | - | 7.87 | 4.56 | - | 6.79 | 6.77 | - | 8 | 3 | 1.250 (8) |
| mix-curv-.25-visit | 15.85 | 6.77 | 5.74 | - | 4.29 | - | - | 5.19 | 4.73 | - | 6.34 | 5.57 | 11.35 | 9 | 4 | 1.032 (9) |
| mix-resid-.5-visit | 15.39 | 16.52 | 6.94 | - | 4.38 | - | - | 6.30 | 6.46 | - | 6.73 | 5.91 | 11.31 | 9 | 2 | 1.246 (9) |
| mix-curv-.25-refresh | 15.96 | 9.87 | 5.46 | - | 4.28 | - | - | 5.42 | 4.76 | - | 6.72 | 6.14 | 15.47 | 9 | 2 | 1.134 (9) |
| imp-curv | 15.76 | 27.36 | 9.45 | - | 5.45 | - | - | 30.83 | 8.76 | - | 8.80 | 7.72 | 13.92 | 9 | 1 | 1.877 (9) |
| imp-resid | 15.33 | 26.80 | 6.82 | - | 4.98 | - | - | 12.77 | 7.94 | - | 9.11 | 8.30 | 13.68 | 9 | 1 | 1.615 (9) |

Round 2, weights "visit", seeds 0 to 3, multipliers 0.5, 1, 2 (`--round 2 --seeds 0,1,2,3`; the four datasets
that no law reaches and mnist were not run again):

| law | mushrooms | phishing | codrna | ijcnn1 | seismic | connect4 | rcv1 | realsim | reached | <= base | gm ratio |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base(visit) | 16.90 [1] | 8.39 [1] | 4.33 [1] | 3.69 [1] | 4.59 [1] | 5.03 [1] | 6.18 [1] | 5.47 [1] | 8 | 8 | 1.000 (8) |
| mix-curv-.25-visit | 13.03 [2] | 7.71 [1] | 4.51 [0.5] | 4.14 [2] | 5.21 [1] | 4.76 [1] | 6.33 [1] | 5.59 [1] | 8 | 3 | 0.991 (8) |
| mix-curv-.125-visit | 13.18 [2] | 7.53 [1] | 4.57 [1] | 3.84 [1] | 4.78 [1] | 4.70 [1] | 6.13 [1] | 5.50 [1] | 8 | 4 | 0.964 (8) |
| mix-curv-.5-visit | 12.88 [2] | 15.40 [1] | 5.89 [0.5] | 4.38 [1] | 6.54 [1] | 6.19 [2] | 6.78 [1] | 5.93 [1] | 8 | 1 | 1.214 (8) |
| mix-curv-psi-visit | 13.05 [2] | 7.39 [1] | 4.37 [1] | 3.84 [1] | 5.51 [1] | 4.87 [1] | 6.18 [1] | 5.47 [1] | 8 | 5 | 0.977 (8) |
| mix-curv-pmax-visit | 13.05 [2] | 7.71 [1] | 4.51 [0.5] | 4.14 [2] | 5.51 [1] | 4.87 [1] | 6.33 [1] | 5.59 [1] | 8 | 3 | 1.002 (8) |
| mix-kappa-.25-visit | 14.79 [2] | 11.67 [1] | 4.96 [0.5] | 4.27 [0.5] | 5.42 [1] | 5.66 [1] | 6.33 [1] | 5.57 [1] | 8 | 1 | 1.106 (8) |
| mix-resid-.25-visit | 13.06 [2] | 7.33 [1] | 4.88 [0.5] | 4.24 [2] | 5.23 [1] | 4.71 [1] | 6.25 [1] | 5.54 [1] | 8 | 3 | 0.995 (8) |
| mix-curv-.25 | 12.74 [2] | 13.65 [2] | 4.63 [1] | 2.88 [1] | 7.96 [1] | 3.21 [2] | 6.29 [1] | 5.78 [1] | 8 | 3 | 1.025 (8) |

Round 4, at the configuration that the registered tuning selected for `smp_visit_mix` on each dataset (option
`--base`; seeds 0 to 5, multipliers 0.5, 0.71, 1, 1.41, 2 of that `lr`; `python3 work/abl.py --round 4 --engine tas
--seeds 0,1,2,3,4,5 --mults 0.5,0.71,1,1.41,2 --dataset D --base lr,eps_rel`). First line: the law of
`smp_visit_mix`; `rrw` is the law of `adam_visit` at this configuration:

| law | mushrooms | codrna | shuttle | w8a | connect4 | reached | <= base | gm ratio |
|---|---|---|---|---|---|---|---|---|
| mix-curv-psi-visit | 11.61 [1.41] | 4.09 [1] | 14.16 [1] | 46.31 [1] | 4.39 [1] | 5 | 5 | 1.000 (5) |
| rrw | - | 4.29 [0.71] | - | - | 16.83 [0.5] | 2 | 0 | 2.004 (2) |
| mix-curv-psi | 10.83 [2] | - | 10.14 [1.41] | 47.93 [1] | 3.33 [0.5] | 4 | 3 | 0.851 (4) |
| mix-curv-psi-refresh | 13.17 [0.5] | 4.07 [1] | 27.22 [0.5] | - | 4.93 [0.5] | 4 | 1 | 1.249 (4) |
| mix-resid-psi-visit | 12.00 [0.71] | 4.14 [1] | - | - | 4.93 [0.5] | 3 | 0 | 1.055 (3) |
| mix-norm-psi-visit | - | 3.86 [1] | 24.54 [0.71] | 51.88 [1] | 4.41 [1] | 4 | 1 | 1.165 (4) |
| mix-curv-psi-visit-fl.03 | 12.36 [0.71] | 4.06 [1] | 13.95 [1] | 47.82 [1] | 4.44 [1] | 5 | 2 | 1.017 (5) |
| mix-curv-psi-visit-fl.3 | 12.34 [0.71] | 4.14 [1] | 16.75 [1] | 46.52 [1] | 4.41 [1] | 5 | 0 | 1.051 (5) |
| mix-curv-1psi-visit | 11.55 [1] | 4.10 [1] | 19.18 [0.71] | 47.55 [1] | 5.19 [0.71] | 5 | 1 | 1.104 (5) |
| mix-curv-.25psi-visit | 12.15 [1] | 4.09 [1] | 19.57 [0.71] | 52.50 [1] | 4.55 [1] | 5 | 1 | 1.112 (5) |

Round 5, the cap on the weight of the rows already visited (`cap1`: at most the plain SAGA weight 1; `visit` is
the cap 0, `mix-curv-psi` the cap infinity), same configurations and seeds, first line = the exactly unbiased
weights:

| law | mushrooms | phishing | codrna | shuttle | seismic | connect4 | reached | <= base | gm ratio |
|---|---|---|---|---|---|---|---|---|---|
| mix-curv-psi | 10.83 [2] | 25.12 [1] | - | 10.14 [1.41] | 6.32 [1.41] | 3.33 [0.5] | 5 | 5 | 1.000 (5) |
| cap8 | 10.83 [2] | 23.94 [1] | 4.32 [0.71] | 10.14 [1.41] | 6.16 [1.41] | 3.30 [0.5] | 6 | 5 | 0.983 (5) |
| mix-curv-psi-visit | 11.61 [1.41] | 7.49 [1] | 4.09 [1] | 14.16 [1] | 5.17 [1] | 4.39 [1] | 6 | 3 | 0.864 (5) |
| cap2 | 11.02 [2] | 10.99 [1] | 4.02 [1] | 10.16 [1.41] | 5.72 [1.41] | 3.57 [0.5] | 6 | 3 | 0.846 (5) |
| cap4 | 11.00 [1.41] | 16.33 [1] | 4.07 [1] | 10.18 [1.41] | 5.93 [1.41] | 3.38 [0.5] | 6 | 3 | 0.912 (5) |
| cap1 | 11.14 [1.41] | 6.99 [1] | 4.03 [1] | 10.14 [1.41] | 5.48 [1.41] | 4.06 [1] | 6 | 4 | 0.787 (5) |

(missing: TAS_R45_TEXT)

Reading (numerical).
1. `rr` -> `rrw`: confirms the finding of design_adam_sparse on every dataset (1.66 -> 1.00; mushrooms is not
   reached without the visit weight).
2. Mixed laws with the exactly unbiased weights let the step double on mushrooms (12.6 against 16.6) and
   connect4 (3.2 to 4.1 against 5.1) and lose on seismic (7.9 against 4.7) and phishing; pure importance loses
   everywhere but mushrooms.
3. With the weights `visit` the losses disappear (seismic 4.8 to 5.5, phishing 7.4 to 7.7 against 8.4) and part of
   the gains too (connect4 4.7 to 4.9, ijcnn1 3.8 to 4.1 against 3.7). Shares: an eighth and the rule `psi/2` are
   level (0.96 and 0.98), a half is worse (1.21).
4. Sparse data: no law improves on the visit weight (rcv1 6.13 to 6.78 against 6.18; realsim 5.47 to 5.93
   against 5.47). With the rule `psi` the law is exactly `adam_visit` there (`psi = 0`).
5. shuttle, protein, w8a, sensorless: no cell in any of the 16 x 3 law-step pairs. The steps are multiples of a
   tuned step of a method that fails there, so this does not prove that no step works; `tad_floor` reaches shuttle
   and w8a with a diagonal, an importance half-batch **and a cooldown**, which `adam_visit` does not have.

## 5. The method files, registered procedure

All are label **strict**: they are the base methods with another batch law; the three recurrences, the constants,
the boxes and the default rules are those of the base files (stated in each docstring, with what survives of
Adam). Each loads two new files (its engine and the helper `_smp_law.py` or `_smp_law_v2.py`): the auditor may
count the helper against the rule "one new engine file"; pasting the helper into the engine changes no number.

(missing: SUBMISSIONS)

Ten-seed medians of the registered procedure, **mine** (`python3 adam/bench/drive.py submit --stage A --methods M
--only ... --cores 8 --minutes 60`, then `python3 adam/tools/dev_score.py --methods M` in my copy), next to the
evaluator's figures of the base methods (scoreboard of 23 Dec, 22:38):

| dataset | target | `adam_curv_psi` (evaluator) | `smp_curv_pmax` (mine) | `smp_curv_vis` (mine) | `adam_visit` (evaluator) | `smp_visit_mix` (mine) | `smp_visit_cap` (mine) |
|---|---|---|---|---|---|---|---|
| mushrooms | 13.18 (bp_ssn_bns_c20, added) | 9.546 [8.837, 9.958] 10/10* (0.2277 s) | nr | 9.545 [8.831, 13.51] 10/10* (0.1775 s) | 17.5 [17, 18] 8/10 (0.1337 s) | 13.01 [11.01, 13.02] 10/10* (0.217 s) | nr |
| phishing | 12.54 (bp_ssn_bns_c20, added) | 7.374 [7.36, 8.549] 10/10* (0.115 s) | 6.776 [6.193, 7.955] 10/10* (0.1147 s) | nr | 12 [7.509, 20] 10/10* (0.1609 s) | 12.5 [7.507, 19.01] 10/10* (0.1798 s) | nr |
| codrna | 4.501 (sketchysaga_nys) | 2.72 [2.72, 2.722] 10/10* (0.191 s) | 2.72 [2.203, 2.721] 10/10* (0.202 s) | nr | 4.501 [4.501, 5.501] 10/10 (0.1725 s) | 4.002 [3.501, 4.5] 10/10* (0.5466 s) | nr |
| shuttle | 74.61 (bp_ssn_bns, added) | 14.76 [10.67, 92.9] 10/10* (0.4765 s) | nr | nr | not reached 0/10 (- s) | 14 [14, 16] 10/10* (1.184 s) | nr |
| ijcnn1 | 5.502 (sketchysaga_ssn) | 3.283 [2.761, 3.283] 10/10* (0.2092 s) | 3.281 [3.281, 3.282] 10/10* (0.2205 s) | 3.802 [3.282, 4.323] 10/10* (0.3679 s) | 4 [3.502, 4.502] 10/10* (0.1399 s) | 4.001 [4.001, 4.002] 10/10* (0.4816 s) | nr |
| protein | 32.75 (bp_ssn_bns, added) | 13.22 [11.83, 13.24] 10/10* (2.3 s) | 12.54 [10.54, 21.61] 10/10* (2.357 s) | 11.83 [10.83, 11.84] 10/10* (2.234 s) | not reached 0/10 (- s) | nr | nr |
| w8a | 20.68 (bp_ssn_bns, added) | 20.78 [19.74, 20.79] 10/10 (3.105 s) | 20.78 [19.74, 20.79] 10/10 (5.158 s) | 13.25 [12.17, 54.19] 10/10* (3.586 s) | not reached 0/10 (- s) | 48 [46, 50] 10/10 (16.16 s) | nr |
| seismic | 10 (sketchysaga_ssn) | 5.591 [5.102, 5.592] 10/10* (0.6995 s) | nr | nr | 5 [5, 5.5] 10/10* (0.2222 s) | 5.501 [5.001, 6.002] 10/10* (0.7577 s) | nr |
| connect4 | 7.085 (bp_ssn_bns_c20, added) | 4.576 [3.988, 4.577] 10/10* (0.6654 s) | nr | 4.577 [4.576, 5.163] 10/10* (1.362 s) | 5.5 [5, 5.5] 10/10* (0.2618 s) | 4.501 [4.501, 5.001] 10/10* (0.7064 s) | nr |
| sensorless | none reaches | 104.6 [82.06, 188.1] 10/10* (5.462 s) | nr | nr | not reached 0/10 (- s) | 69 [69, 70] 10/10* (9.019 s) | nr |
| rcv1 | 9.003 (sketchysaga_nys) | nr | nr | nr | 6.506 [6.506, 6.506] 10/10* (4.412 s) | 6.506 [6.506, 6.506] 10/10* (13.53 s) | nr |
| realsim | 8 (sketchysaga_nys) | nr | nr | nr | 5.501 [5.501, 5.501] 10/10* (7.057 s) | 5.501 [5.501, 5.501] 10/10* (5.473 s) | nr |
| mnist | 14 (sketchysaga_ssn) | 107.9 [107.9, 107.9] 9/10 (214.6 s) | nr | nr | 12.5 [12, 13] 10/10* (5.811 s) | 12 [12, 13] 10/10* (7.956 s) | nr |
| better (run) | | 9 (11) | 4 (5) | 5 (5) | 7 (13) | 11 (12) | 0 (0) |

(missing: REGISTERED_TEXT)

## 6. Checks

- `work/check_equiv.py` (cluster job; output in `tables/check_equiv.txt`): `adam_curv_psi` through `_curv.py`
  against `_smp_curv.py` with the law `mix / curv / balance / psi`, on mushrooms (12 passes) and shuttle (6 passes),
  seeds 0 and 1: largest difference of the final iterates **0.0**, recorded gaps equal, same passes and matrix
  passes. `adam_visit` through `_tas.py` against `_smp_tas.py` with the law `rrw`, on mushrooms, shuttle and rcv1
  (4 passes), seeds 0 and 1: difference **0.0**. Run twice (before and after the options `psimax` and
  `law_rank "K"` were added): same output.
- `work/check_adam.py` (requirement (a) of the label strict): the setting `_smp_tas.PLAIN` against
  `adam/bench/methods/adam.py`, seed 3, 600 updates, `lr = 0.02`: largest difference of the iterates 0.0 on
  mushrooms and on rcv1 (76,800 gradients charged on both sides); the setting `_smp_curv.ADAM` against `adam.py` on
  mushrooms: 1.1e-16. `smp_visit_mix` against `adam_visit` on rcv1 (`psi = 0`), 300 updates: 0.0.
- Not checked: the unbiasedness of the weights `balance` by a Monte-Carlo test (it is derived in Section 2.2 and
  the code path is the one of `_curv.py`, which design_adam_curv ran; I did not write a separate test); the laws
  `srw`, `imp`, the weights `visit` and `refresh` have no unit test beyond running.

## 7. What failed (with figures)

(missing: FAILED)

## 8. Not checked, and operations to disclose

- No law was run at `lam = 1e-2/n`, at the gap 1e-9, on news20, or with another batch size than 128.
- The tables use seeds 0 to 3 (0 to 7 in round 3); seeds 0 and 1 are the tuning seeds of the registered
  procedure. No reporting seed (10 to 19) was used for a design decision; the choice between the two candidates of
  each design was made on the tables.
- The value 1/4 of `smp_curv_pmax` and the choice of the weights `visit` for `smp_visit_mix` were made on these
  datasets (said in the method files).
- Loop seconds: the laws with an importance part cost one cumulative sum over `n` every `n/(20 b)` updates and one
  `unique` per batch; the seconds printed by `dev_score.py` are in the table of Section 5. No timing by the
  protocol's `time` command.
- The mnist column of the diagonal design in round 1 is from the same script; mnist was not run in round 2.
- (missing: NSUB)

## 9. For the next agent of the lineage

(missing: NEXT)
