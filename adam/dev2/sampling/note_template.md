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
{HEAD_VISIT}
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
`adam_curv_psi` with the weights "visit" and the floor 0.03 of the law. Registered procedure, mine: {HEAD_CURV}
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

{TABLE_curv_}

The same at the multiplier 1 only (the step tuned for the base law):

{TABLE_curv_at1}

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

{TABLE_curvr2_}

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

{TABLE_curvr3_}

{ROUND3_TEXT}

Round 5 of the matrix design: the cap on the weight of the rows already visited, seeds 0 to 5
(`python3 work/abl.py --round 4 --engine curv --seeds 0,1,2,3,4,5 --mults ... --dataset D`; multipliers 0.71, 1,
1.41, 2; on w8a 1 to 2.38 and on sensorless 0.84 to 1.41 as in round 3):

{TABLE_curvr5_}

{CURV_R5_TEXT}

## 4. The diagonal design (`adam_visit`, engine `_smp_tas.py`)

Round 1, 16 laws, seeds 0, 1, 2, multipliers 0.5, 1, 2 of the tuned `lr` (`python3 work/abl.py --engine tas
--dataset D`). `base(visit)` is `adam_visit` as submitted; `rrw` the same law through the module (identical).

{TABLE_tas_}

At the multiplier 1 only:

{TABLE_tas_at1}

Round 2, weights "visit", seeds 0 to 3, multipliers 0.5, 1, 2 (`--round 2 --seeds 0,1,2,3`; the four datasets
that no law reaches and mnist were not run again):

{TABLE_tasr2_}

Round 4, at the configuration that the registered tuning selected for `smp_visit_mix` on each dataset (option
`--base`; seeds 0 to 5, multipliers 0.5, 0.71, 1, 1.41, 2 of that `lr`; `python3 work/abl.py --round 4 --engine tas
--seeds 0,1,2,3,4,5 --mults 0.5,0.71,1,1.41,2 --dataset D --base lr,eps_rel`). First line: the law of
`smp_visit_mix`; `rrw` is the law of `adam_visit` at this configuration:

{TABLE_tasr4_}

Round 5, the cap on the weight of the rows already visited (`cap1`: at most the plain SAGA weight 1; `visit` is
the cap 0, `mix-curv-psi` the cap infinity), same configurations and seeds, first line = the exactly unbiased
weights:

{TABLE_tasr5_}

{TAS_R45_TEXT}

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

{SUBMISSIONS}

Ten-seed medians of the registered procedure, **mine** (`python3 adam/bench/drive.py submit --stage A --methods M
--only ... --cores 8 --minutes 60`, then `python3 adam/tools/dev_score.py --methods M` in my copy), next to the
evaluator's figures of the base methods (scoreboard of 23 Dec, 22:38):

{REGISTERED_TABLE}

{REGISTERED_TEXT}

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

{FAILED}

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
- {NSUB}

## 9. For the next agent of the lineage

{NEXT}
