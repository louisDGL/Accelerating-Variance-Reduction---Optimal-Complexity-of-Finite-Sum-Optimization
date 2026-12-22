# Independent check of the five "variant" method files (KEY = variants)

Reviewer: an agent other than the author of the files, 22 Dec 2026, 23:33 to 23:58. Read only for the code: no file
under `adam/bench/` was edited, no git command that changes anything, no cluster job. Local runs: one process, one
BLAS thread, `nice -n 19`, about 8 minutes of computing in total, development data only (digits, MNIST), every
harness output redirected with `ADAM_BENCH_OUT` to the scratch folder `/tmp/adam-study/own-review-variants/` (scripts
and logs are there). Stored results were read, never written.

Files checked: `adam/bench/methods/cov_saga_box2.py`, `lkatyusha_mu.py`, `lsvrg_sr.py`, `lkatyusha_sr.py`,
`lkatyusha_cov_sr.py`, each next to its parent (`cov_saga.py`, `lkatyusha.py`, `lsvrg.py`, `lkatyusha_cov.py`), with
`core.py`, `run.py`, `drive.py`, `headline.py` (role derivation), `_wcs.py` (box constants), README Sections 1 to 6,
11, 12, and `paper/adam/process/BENCH_PROTOCOL.md`.

Status words: **measured** = printed by a command given here; **derived** = computed from stored runs, not run;
**read** = from the code.

## Verdict in five lines

1. The three `_sr` files compute the iteration of their parent: same batches, same coin, same refresh moments, same
   iterates (largest relative difference 5.4e-16 on digits, 0 on MNIST, over 6 and 2 refreshes). `lkatyusha_mu` and
   `cov_saga_box2` are bit-identical to their parent at equal constants. Costs, memory and budget are right.
2. **`lkatyusha_mu` and `lkatyusha_sr` are handicapped by their `mu_mult` box (V1).** On MNIST, rcv1 and realsim the
   published `mu = lam` is the better value and the grid cannot reach it where it matters. Stored cells:
   `lkatyusha_mu` needs 53.1 and 53.5 passes to 1e-6 on rcv1 and realsim against 28.9 and 27.1 for the published
   form, and fails on MNIST (1/10) where the published form succeeds (62.2, 10/10). `lkatyusha_sr` is behind the
   published form on the same three cells although it pays two thirds of its cost per update. The orchestrator
   added `lkatyusha_sr1.py` at 23:36 (stored-residual form at `mu = lam`), which closes the gap for the denominators;
   README Section 12 does not list that file yet, and the docstring of `lkatyusha_sr.py` still calls the tuned form
   "the strongest form".
3. The SVRG-type loops stop at a refresh that does not fit in the budget: `_sr` runs end between 99.02 and 100.00
   passes (mean 99.71). Three borderline seeds end 2.6 to 12.7 % above the 1e-6 target with 0.5 to 0.7 pass unused (V2).
4. Documentation: Amendment 2, cited by README Section 12 and by `lkatyusha_mu.py`, is not in the protocol file;
   four files carry the role `published` while their own `source` says they are not a printed form (V4, V5).
5. Traceability: the stamp of a variant hashes its own file only, not the parent file that holds its arithmetic (V6).

## 1. Algorithm

### On paper

`f_i(W) = logsumexp(W x_i) - (W x_i)_{y_i} + (lam/2)||W||^2`, so `grad f_i(W) = r_i(W) x_i^T + lam W` with
`r_i(W) = softmax(W x_i) - e_{y_i}`, a function of `W` and of row `i` only. For a batch `B` of size `b`, a point `x`
and a reference `w`:

    g = (1/b) sum_{i in B} [grad f_i(x) - grad f_i(w)] + grad F(w)
      = (1/b) sum_{i in B} (r_i(x) - r_i(w)) x_i^T + lam x - lam w + (1/n) R(w)^T X + lam w
      = backproject(Rx - R(w)[B], B)/b + gw + lam x,          gw = R(w)^T X / n.

The parent computes `R(w)[B]` by `prob.residuals(w, idx)`; the variant reads rows `idx` of the table
`Rw = prob.full_residuals(w)` that produced `gw`. The two are the same numbers as long as (a) the table was filled at
the current reference and (b) the reference does not move between two refreshes. Read in the code:

- `lsvrg_sr.py` lines 53 to 61: one `coin.random()` per update, after the estimator and before the step, as
  `lsvrg.py` lines 78 to 86; the copy `w = W.copy()` is taken before `W -= eta * g` (line 54 before line 55), so the
  new reference is `x^k`; `Rw` and `gw` are replaced together (lines 60, 61) before the next batch is drawn.
- `lkatyusha_sr.py` lines 66 to 75 and `lkatyusha_cov_sr.py` lines 67 to 76: same order as `lkatyusha.py` lines 91
  to 99 and `lkatyusha_cov.py` lines 125 to 133; `w = y` binds the old `y`, and `y`, `z` are then rebound to new
  arrays (never written in place), so `w` is `y^k`.
- Coin generator `SeedSequence(seed).spawn(2)[1]`, batches `core.batches(prob, seed, b, "iid")`: identical lines.
- Constants of the Katyusha files: `p = b/n`, `theta2 = 0.5` (read from the parent's `SPEC`),
  `theta1 = min(sqrt(2 sigma/(3p)), 0.5)`, `eta = theta2/((1 + theta2) theta1)`, `sigma = mu/L`: identical
  expressions. `lkatyusha_cov_sr.py` lines 40 to 46 repeat the parent's `delta` rule, eigendecomposition and
  `mu = lam/(lambda_min + delta)`.

Nothing is stale after a refresh. The only arithmetic difference is `(X w^T)[idx]` against `X[idx] w^T` (rounding).

### Numerically (measured)

Script `equiv.py` of the scratch folder: a recorder that copies the iterate at every `rec.after_update` and logs
every counted primitive; parent and variant with the same constants and seed, compared update by update with
`||W_variant - W_parent||_F / ||W_parent||_F`.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 19 python3 equiv.py digits 16 12 10
    ... python3 equiv.py mnist 128 7 10 lsvrg,lkatyusha,lkatyusha_cov

| pair (constants) | data | updates compared | refreshes inside | largest relative difference, where |
|---|---|---|---|---|
| `lsvrg` / `lsvrg_sr` (lr 0.1289) | digits, b 16 | 561 | 6 | 2.9e-16, update 502 |
| `lkatyusha` / `lkatyusha_sr` (L 3.879, mu 16 lam) | digits, b 16 | 561 | 6 | 3.0e-16, update 400 |
| same, mu = lam (`mu_mult` 1) | digits, b 16 | 561 | 6 | 1.3e-16, update 557 |
| `lkatyusha_cov` / `lkatyusha_cov_sr` (L 0.0625) | digits, b 16 | 561 | 6 | 5.4e-16, update 405 |
| `lsvrg` / `lsvrg_sr` (lr 0.02236) | MNIST, b 128 | 1600 | 2 | 0 (bit-identical) |
| `lkatyusha` / `lkatyusha_sr` (L 22.36, mu 16 lam and mu = lam) | MNIST, b 128 | 1600 | 2 | 0 |
| `lkatyusha_cov` / `lkatyusha_cov_sr` (L 0.0625) | MNIST, b 128 | 1600 | 2 | 0 |

Refreshes fall after the same updates in parent and variant: 0-based updates 8, 17, 78, 114, 264, 387 on digits; 662
and 1252 on MNIST. (The script printed "same places: False" on MNIST: the coin also comes up at update 1599, where
the variant's 7-pass budget has no room for a full pass and the run ends, while the parent, given a larger budget to
make as many updates, refreshes. Same coin, see V2.) Where a checkpoint of the two runs falls on the same update
(13 on digits, 9 on MNIST) the gaps agree to 3.3e-15 at worst.

- `lkatyusha_mu` with `mu_mult` 1 against `lkatyusha` (digits, L 3.879, seed 10, 12 passes): 336 updates each,
  iterates bit-identical, 21,534 gradients each, same checkpoints. With `mu_mult` 16 against `lkatyusha` given
  `cfg["mu"] = 16 lam`: bit-identical.
- `cov_saga_box2` against `cov_saga` (digits, lr 1, delta 2.346, seed 10, 12 passes): 1235 updates each, iterates
  bit-identical, 21,557 gradients, one matrix pass, memory 22,706 floats each.
- Indirect check on held-out data, from stored runs only (script `derive.py`, **derived**): the passes of `lsvrg` at
  its first checkpoint below 1e-6, minus `b U / n` for its `U` updates, give the cost of the same iterate with stored
  residuals. Where both files selected the same step this reproduces the stored `lsvrg_sr` cell: codrna 22.00
  against 22.0015 stored, rcv1 (sparse) 14.50 against 14.5001, seismic 43.00 against 43.0005, connect4 14.56 against
  14.81, ijcnn1 9.32 against 9.57 (the last two differ by the checkpoint grid).

## 2. Cost

Calls in the loops (**read**), with the charge of `core.py`:

| file | call | charge |
|---|---|---|
| `lsvrg_sr.py` | l. 46 `full_residuals(W)`, l. 47 `full_backproject` | n, 0 (start) |
| | l. 51 `residuals(W, idx)`, l. 52 `backproject` | b, 0 (each update) |
| | l. 60 `full_residuals(w)`, l. 61 `full_backproject` | n, 0 (each refresh) |
| `lkatyusha_sr.py` | l. 56, 57; l. 62, 63; l. 74, 75 | same pattern |
| `lkatyusha_cov_sr.py` | l. 40 `feature_stats` (through `parent.delta_rule`), l. 41 `weighted_gram()` | 0; one matrix pass |
| | l. 57, 58; l. 63, 64; l. 75, 76 | same pattern |
| `lkatyusha_mu.py`, `cov_saga_box2.py` | none of their own: `run` of the parent | the parent's |

No access to `prob._X`, `prob._y`, `prob.objective`, `prob.grads` or `prob.matrix` in the five files
(`grep -n "_X\|_y\b\|objective\|\.grads\|\.matrix"`: no hit in code). `Rw[idx]` indexes the method's own table.

**Measured** (log of the primitives, `equiv.py`): digits, 12 passes: `lsvrg_sr` 7 calls of `full_residuals` (12,579 =
7 x 1797) and 561 of `residuals` (8,976 = 561 x 16), total 21,555 = `prob.grads`. Charge seen between two updates:
{16, 1813} for the variants, {32, 1829} for the parents on digits; {128, 60128} against {256, 60256} on MNIST: a
refresh is charged n, an update b against 2b. Gradients charged at the same update: 21,555 against 30,531 at update
561 on digits (ratio 1.42), 384,800 against 589,600 at update 1600 on MNIST (1.53). The asymptotic ratio is 3/2, not
2: with `p = b/n` a parent pays 2b + b per update on average and a variant b + b. The stored cells agree
(`lkatyusha_sr`/`lkatyusha_mu`, same selected constants: rcv1 35.6/53.1 = 0.67, realsim 0.67, connect4 0.64).

Memory (`rec.note_memory`): `2Kd + nK` (`lsvrg_sr`), `4Kd + nK` (`lkatyusha_sr`), `4Kd + d^2 + nK`
(`lkatyusha_cov_sr`). Measured 19,250 / 20,530 / 24,626 floats on digits and 615,680 / 631,360 / 1,246,016 on MNIST,
equal to the formulas; equal to the formulas in every stored cell of `lsvrg_sr`, `lkatyusha_sr`, `lkatyusha_mu`,
`cov_saga_box2`. See V9 for a harmless over-count in `lsvrg_sr`.

## 3. Stopping and recording

- Budget: `rec.room(b)` before an update and `rec.room(n)` before a refresh, so `prob.grads` never passes the limit.
  Stored cells: no run of the four variants above 100 passes (130 reporting runs each).
- `rec.room(b)` against the parent's `rec.room(2b)`: each tests its own next charge; the stop on `rec.stop` and the
  test `if renew and not rec.stop` are identical. No update is gained or lost relative to the parent at a target.
- Checkpoints are on the pass grid of the recorder, so they fall at other updates than the parent's (about 1.5 times
  as many updates per pass); the recorded passes are the true charge of the recorded iterate in both.
- Two effects of the refresh on what is recorded, shared with the parents: V2 (end of the budget) and V3 (checkpoint
  resolution).

## 4. Boxes

- `cov_saga_box2`: centres `lr = 4.0` and `delta = 10 x mean(feature_stats()[1]**2)`. **Measured** on digits: the
  `Axis` centres are (4.0, 2.34596859566291), bit-equal to those of `cs_saga` and `cov32_saga`
  (`_wcs.LR_LINEAR = 4.0`, `_wcs.DELTA_MULT_CENTER = 10.0`, `_wcs.mean_eigenvalue` is the same expression as
  `cov_saga.mean_eigenvalue`). The constants are written again in the file, not imported from `_wcs` (V7).
- `lkatyusha_mu`, `lkatyusha_sr` with the grid of `run.py` (**measured** by enumerating `coarse_grid`,
  `extension_grid`, `refine_grid`): coarse `mu_mult` in {4, 16, 64}; values that can ever be run: 0.63, 1, 1.59,
  2.52, 4, 6.35, 10.1, 16, 25.4, 40.3, 64, 101.6, 161.3, 256, 406.4. **`mu_mult = 1` is outside the coarse box.**
  It is run only if the best coarse point has `mu_mult = 4`, and then only at the four coarse values of `L`: when the
  best coarse point is at the corner (smallest `L`, `mu_mult = 4`) the two one-sided extensions give
  `L` x 4^-1, 4^-2 with `mu_mult` in {4, 16, 64} and `mu_mult = 1` with the four coarse `L`; the corner (extended
  `L`, `mu_mult = 1`) is never run. The published form is still its own method (`lkatyusha.py`, role published,
  stored on 14 datasets). `theta1`'s cap and every constant are the parent's (Section 1). Consequences: V1.

## 5. SPEC blocks and roles

| file | role (`SPEC.get("role", "published")`) | needs_dense | hypers (centres) | default |
|---|---|---|---|---|
| `cov_saga_box2` | published | True | lr 4, delta 10 x mean eigenvalue | None |
| `lkatyusha_mu` | published | False | L (parent's rule), mu_mult 16 | None |
| `lsvrg_sr` | published | False | lr (parent's rule) | parent's (`lr = 1/(6 L_b)`, `p = b/n`) |
| `lkatyusha_sr` | published | False | L (parent's rule), mu_mult 16 | None |
| `lkatyusha_cov_sr` | study-baseline | True | L 0.5 | None |

**Measured**: `drive.all_methods()` and `headline.spec_static()` return exactly these roles and `needs_dense` values
(the `SPEC` dictionaries are literal enough for the static reader), i.e. the roles README Section 12 states; every
stored cell of the four files carries `"role": "published"`. The `source` strings say what is printed in the paper
and what is the study's ("not a form printed in the source", "implementation variant of the study"): truthful. The
role label is discussed in V4.

## 6. Fairness against the methods: tuned comparison on digits, b = 16

One full cell: `ADAM_BENCH_OUT=... python3 adam/bench/run.py tune --dataset digits --method lsvrg_sr --b 16
--workers 1` (109 s): 24 configurations, selected `lr = 4.125` (a coarse value; its refined neighbours 3.78 and 4.50
end at 2.1e-3 and 7.2e-3: the selection sits on the stability limit), 1e-3 in 33.1 passes (10/10), 1e-6 not reached
(final gaps of nine seeds 1.6e-6 to 1.5e-5, seed 15 at 1.0e-3). Default `lr = 0.02966`: 1e-3 not reached.

A full cell costs about 110 s on one core, so the other eight were **reduced** (script `reduced_tune.py`: the coarse
stage and the edge extension of `run.py`, its own `execute` and `score`, stall rule on, **tuning seed 0 only, no
refinement, no reporting seeds**):

| method | best of coarse + extension (seed 0) |
|---|---|
| `lsvrg` | lr 1.031: final gap 1.4e-3 (lr 4.125: stopped as stalled at 44 passes, gap 0.018) |
| `lsvrg_sr` (seed 0 of the full cell) | lr 4.125: final gap 2.9e-6; lr 1.031: 4.2e-4 |
| `lkatyusha` | L 0.2424: final gap 4.9e-6 |
| `lkatyusha_mu` | (L 0.2424, mu_mult 4): final gap 9.4e-5; mu_mult 1 run only at L 0.97, 3.9, 15.5, 62 |
| `lkatyusha_sr` | (L 0.2424, mu_mult 4): final gap 1.3e-5 |
| `lkatyusha_cov` | L 0.0156: 72.0 passes to 1e-6 |
| `lkatyusha_cov_sr` | L 0.0156: 48.65 passes (ratio 0.676); L 0.0625: 75.5 passes where the parent does not reach |
| `cov_saga` | (16, 3.754), extension: 62.0 passes; (4, 0.938): 63.0 |
| `cov_saga_box2` | (8, 2.346) and (32, 9.384): 74.0 passes; (2, 0.5865): 82.0 (no extension; not refined) |

Reading: `lsvrg_sr` and `lkatyusha_cov_sr` are at least as good as their parents (same box, same default, more
updates per gradient). `lkatyusha_mu` is 19 times behind `lkatyusha` in final gap after the coarse and extension
stages, and `lkatyusha_sr` is behind `lkatyusha` too: V1 again, on a third development cell. The two `cov_saga`
boxes overlap on digits and nothing can be concluded from the reduced comparison. The `lsvrg` line is distorted by
the stall rule (V8).

## 7. Stored results (read only, `adam/results/bench/scaled/main/`, b = 128, script `stored.py`)

Median passes to 1e-6 (seeds reaching it); a dash is a failure (fewer than 6 of 10).

| dataset | `lkatyusha` | `lkatyusha_mu` | `lkatyusha_sr` | `lsvrg` | `lsvrg_sr` | `cov_saga` | `cov_saga_box2` |
|---|---|---|---|---|---|---|---|
| codrna | 51.7 | 48.6 | 27.8 | 32.5 | 22.0 | 9.0 | 9.0 |
| connect4 | 31.5 | 23.5 | 15.0 | 22.4 | 14.8 | 10.0 | 10.0 |
| ijcnn1 | 18.0 | 18.0 | 12.0 | 12.6 | 9.6 | 10.0 | 10.0 |
| mnist | 62.2 | **- (1/10)** | **69.2** | - (0/10) | 98.9 (6/10) | 18.5 | 18.5 |
| mushrooms | - | - | - | - | - | - (0/10) | 55.0 |
| phishing | - (0/10) | 91.8 (6/10) | 59.8 (9/10) | - (1/10) | 87.0 (8/10) | 24.5 | 24.0 |
| protein | - | - | - | - | - | 47.0 (7/10) | **- (0/10)** |
| rcv1 | 28.9 | **53.1** | **35.6** | 21.5 | 14.5 | n/a | n/a |
| realsim | 27.1 | **53.5** | **35.8** | 23.9 | 15.0 | n/a | n/a |
| seismic | 69.6 | 54.8 | 37.6 | 64.0 | 43.0 | 15.0 | **16.0** |
| sensorless, shuttle, w8a | - | - | - | - | - | - | - |

Every cell where a variant is worse than its parent, with the cause:

- `lkatyusha_mu` against `lkatyusha`, 1e-6: MNIST (fails, final gap 1.5e-6, against 62.2), rcv1 (53.1 against 28.9),
  realsim (53.5 against 27.1). Cause: the box (V1). Also worse at 1e-3 on these three and on shuttle (86.4 against
  65.2 passes, neither reaches 1e-6; four coarse values of `L` instead of eight and a coarser refinement), and at
  1e-9 on codrna (5/10 against 9/10, while better at 1e-6: the selection target is 1e-6). Not a bug: the code is
  the parent's.
- `lkatyusha_sr` against `lkatyusha`, 1e-6: MNIST (69.2 against 62.2), rcv1 (35.6 against 28.9), realsim (35.8
  against 27.1). Same cause: the two files selected the same `(L, mu_mult)` on the three cells, `mu_mult = 2.52`.
- `cov_saga_box2` against `cov_saga`, 1e-6: protein (fails, final gap 1.9e-6, against 47.0 with 7/10): the smallest
  `delta` its box reaches is 0.394, the parent selects 0.0394, and both selections are flagged at the lower edge of
  `delta`. Seismic 16.0 against 15.0 and connect4 at 1e-9 (16.5 against 15.5): one grid step, different selected
  points. Mushrooms at 1e-3 (31.0 against 13.0): another selected point, which reaches 1e-6 where the parent fails.
- `lsvrg_sr` against `lsvrg`: no cell worse, tuned or default, on 13 datasets.
- `lkatyusha_cov_sr`: no stored cell yet.

## Findings

**V1 (unfair-against) `lkatyusha_mu.py`, `lkatyusha_sr.py`: the `mu_mult` box excludes the published value where it
is the best one.** Evidence. (a) Stored tuning tables, rcv1: `lkatyusha` selects `L = 0.00358` (27.7 passes on the
tuning seeds); `lkatyusha_mu` scores 71.0 at (0.0039, 4), 51.4 at (0.0023, 2.52), above 98 at 6.35: monotone in
`mu_mult` (at 6.35 one tuning seed no longer reaches 1e-6), 2.52 being the smallest value tried at these `L`;
`mu_mult = 1` was run only at `L` = 0.0625, 0.25, 1, 4. Same pattern on realsim and MNIST (at `L = 0.349`: 66 passes with `mu = lam` in the parent's table, gap 8.4e-6 with
`mu_mult = 4`). (b) The flag `selected_at_edge_of_tried_values` says `mu_mult: False` on the three cells, because
`mu_mult = 1` was tried at other values of `L`; on MNIST and realsim no axis is flagged and `report` prints no
"AT EDGE" (on rcv1 the `L` axis is flagged). (c) **Measured**: `python3
adam/bench/run.py one --dataset mnist --method lkatyusha_sr --cfg '{"L": 0.2693639879902536, "mu_mult": 1.0}' --seed
10 --stop-gap 1e-6` reaches 1e-6 at 43.81 passes (9287 updates); the stored `lkatyusha_sr` cell needs 76.69 passes
on seed 10, the stored `lkatyusha` 63.62 passes at the same update 9287 (63.62 - 128 x 9287/60000 = 43.81).
(d) **Derived** from the stored `lkatyusha` runs, ten seeds: stored residuals at the parent's own `L` would give
41.5 (MNIST), 19.1 (rcv1), 18.1 (realsim) median passes; the cells of `lkatyusha_sr1` written during this review
give 41.46 (10/10), 19.07 and 18.16, and its MNIST seed 10 is the run of (c) to the last digit (43.81227 passes,
9287 updates), against 69.2, 35.6 and 35.8 for `lkatyusha_sr`. (e) Digits, b = 16: Section 6.
A reason, read from the update and not tested separately: at the parent's selected `L` with `mu = lam`, the formula
of `theta1` gives 1.21 on rcv1 and 1.32 on realsim, so the cap 1/2 is active, `x = (z + w)/2`, and a larger `mu`
only strengthens the pull of `z` toward `x`. On MNIST the formula gives 0.34 at `mu = lam` (cap not active) and the
cap is reached at `mu_mult = 2.52` (0.54): not analysed further.
Consequence: on 3 of the 13 datasets where they are stored the "tuned mu" forms are 1.7 to 2 times behind what the
same code does at `mu = lam`; the sentence "strongest form of the accelerated baseline that the study could assemble"
(`lkatyusha_sr.py`, docstring) is false there. The denominators of the headline are probably unaffected on the cells
stored today: the best stored method needs 9.0 passes on rcv1, 8.0 on realsim, 17.0 on MNIST, and `lkatyusha_sr1`
now carries the missing form. Not checked: `lam = 1e-2/n`.
Proposed: keep `lkatyusha_sr1.py` as a method to beat, list it in README Section 12 and in Amendment 2; state in
both places that `lkatyusha_mu` and `lkatyusha_sr` do not contain the published form and are behind
it on rcv1, realsim and MNIST; do not edit the two docstrings (the hash of the files would change), correct the
claim in the README instead.

**V2 (unfair-against, small) the three `_sr` files and their parents: a refresh that does not fit ends the run.**
`if not rec.room(n): break` (`lsvrg_sr.py` l. 58, `lkatyusha_sr.py` l. 72, `lkatyusha_cov_sr.py` l. 73). Stored
cells, runs ending "complete": `lsvrg_sr` and `lkatyusha_sr` end between 99.02 and 100.00 passes (mean 99.71), their
parents 99.07 to 100 (mean 99.88), `saga` 99.99 to 100. A variant draws its coin about n/b times in the last pass
(a parent n/(2b) times), so it is cut more often. Borderline seeds in stored cells: MNIST `lsvrg_sr` seed 18 ends at
99.51 passes with gap 1.034e-6 (it lost 7 % over its last half pass), in a cell that reaches 1e-6 on exactly 6 of 10
seeds; phishing `lsvrg_sr` seed 12 ends at 99.28 with 1.026e-6; rcv1 `lsvrg_sr` default seed 18 at 99.29 with
1.127e-6 (cell at 6/10). Whether these seeds would have reached the target with the unused 0.5 to 0.7 pass was not
run. Proposed: disclose (the budget of the SVRG-type forms is 99 to 100 passes), or let the loop keep its old
reference when a refresh does not fit (in the Katyusha files the assignment `w = y` must then move after the room
test); the second option changes five method files and their cells.

**V3 (note) checkpoint resolution of the SVRG-type forms.** The pass of a refresh is charged between two updates,
so the first checkpoint "with at least c passes" can be up to one pass beyond `c`. Stored cells, first checkpoint at
or below 1e-6: mean excess over the whole pass 0.16 (`lsvrg_sr`), 0.41 (`lkatyusha_sr`), 0.12 and 0.26 for the
parents, 0.002 for `saga` and `cov_saga`; maximum 1.0. The recorded passes are the true charge of the recorded
iterate; the target may have been met up to two passes earlier instead of one. Proposed: one sentence next to the
"resolution" sentence of README Section 1.

**V4 (doc) role `published` on four files that are not published forms.** `lkatyusha_mu`, `lsvrg_sr`,
`lkatyusha_sr` (and `lkatyusha_sr1`) have no `"role"` key, hence `published`, while their `source` says "not a form
printed in the source" / "implementation variant of the study"; A1.3 defines *published* as "the methods of Section
6, as registered, and non-uniform SAGA" and *study baseline* as "variants assembled by the study from published
pieces". Consequence: denominator (i), "the best published method per dataset, as registered", contains unregistered
variants. This can only raise the bar for a candidate, and denominator (ii) is the same either way, but a table that
prints "published" next to them misdescribes them. Proposed: say it in Amendment 2 (changing the `SPEC` would change
the hashes; and by note N10 of `headline.py` a method with two roles stays in both denominators anyway).

**V5 (doc) Amendment 2 is cited and does not exist.** README Section 12 (line 588: "They are recorded in Amendment
2"), `lkatyusha_mu.py` (docstring, "disclosed in Amendment 2 of the protocol") and Section 12's text on the `_sr`
files rely on it; `grep -n "Amendment 2" paper/adam/process/BENCH_PROTOCOL.md` finds only A1.3 and A1.12 announcing
it (file last modified at 22:03). Until it is written, the `_sr` files contradict the registered cost sentence
(Section 4: "the second gradient of an SVRG-type step" counts) without a registered text. It should also state the
tuning effort given to the families: the Katyusha family now has four files (24 to 28, 30 to 34, 30 to 34 and 24 to 28
configurations per cell on the 13 stored datasets, 1,516 in all against 24 to 34 per cell for one method) and the best of several noisy ten-seed medians enters the denominators; README
gives the count only for `cov_saga` (48 against 24).

**V6 (note) the stamps do not cover the parent files.** `drive.code_hashes` hashes the method file, `core.py`,
`run.py` and the files of `methods/` whose name starts with an underscore. **Measured**: keys for `cov_saga_box2`,
`lkatyusha_mu`, `lsvrg_sr`, `lkatyusha_sr`, `lkatyusha_cov_sr`: `core, method, run` only. The whole arithmetic of
`cov_saga_box2` and `lkatyusha_mu` is in `cov_saga.py` and `lkatyusha.py`; the constants, default and box centre of
the others come from the parent and from `saga.py`. An edit of a parent would leave the variant's cells "done" and
absent from `drive.py stale`. No wrong number today: the parents were last modified at 21:49 to 22:42, before the
first stamps (23:00). Proposed: add the files loaded by `spec_from_file_location` to `code_hashes` (in `drive.py`,
which is not stamped) under keys that `done()` ignores for old stamps, and back-fill the existing stamps.

**V7 (note) `cov_saga_box2`: the box is the engine's, by copy, and one arm has left it.** The constants 4.0 and
10.0 are typed in the file. `wcs_linear_strat.py` (arm, modified at 23:32) now centres on `lr = 8` and
`delta = 2 mean||x_i||^2 / b`, i.e. `d/64` times the mean eigenvalue at b = 128: 0.125 on codrna (d = 8), 0.34 on
ijcnn1, against 1 for `cov_saga` and 10 for `cov_saga_box2`. On codrna and protein both `cov_saga` files select
their smallest `delta` (0.0394 and 0.394, flagged at the edge). If that arm, or a candidate frozen with that box, is
compared with the covariance-metric SAGA, the reason for which `cov_saga_box2` was written applies again. The
candidate `cs_saga` still has the box of `cov_saga_box2`.

**V8 (note, outside the five files) the stall rule cut the parent, not the variant, on digits.** **Measured**:
`run.py one --dataset digits --b 16 --method lsvrg --cfg '{"lr": 4.124935111992602}' --seed 0 --stop-gap 1e-6`
(no stall rule): gap 0.018 at 44.0 passes, 0.0041 at 48, 5.2e-5 at 100; the tuning run of the same configuration
stops as "stalled" at 44 passes and is scored 0.018. `lsvrg_sr` has the same iterates (gap 0.001545 at update 2251
in both logs) on another checkpoint grid, is not stopped, and ends at 2.9e-6. Noisy trajectories near the largest
stable step are exposed to this rule; a parent/variant difference in a failing cell can come from it.

**V9 (note) `lsvrg_sr`: memory over-counted by K d.** The reference point is kept only during a refresh
(`w = W.copy() if renew else None`); between refreshes the method holds `gw` and `Rw`: `Kd + nK`, noted `2Kd + nK`.
During a refresh the new and the old table coexist (the parents also hold an n x K temporary there). Harmless.

**V10 (note) `lkatyusha_cov_sr` ignores `cfg["mu"]`, `cfg["mu_rule"]`, `cfg["metric"]`,** which its parent accepts
(test options, not used by the benchmark): a test written for the parent would silently run the default rule.

## Not checked

- No run on a held-out dataset; the sparse path of the `_sr` files (`full_residuals` on CSR data, `Rw[idx]`) was not
  executed here (indirect evidence: the rcv1 cell of `lsvrg_sr` equals the value derived from `lsvrg`).
- Seconds, `run.py time`, `b = 1024`, `lam = 1e-2/n`, the raw track.
- A full tuned cell on digits for eight of the nine methods (reduced comparison, seed 0, Section 6); no tuned cell
  of `lkatyusha_cov_sr` anywhere.
- The source paper (arXiv:1901.08689) was not re-read: the parents were checked against it by others; nothing was
  downloaded.
- V2: the three borderline seeds were not rerun with another end-of-budget rule.
- `run.py` was modified at 23:33 during this review (the stamps of the cells carry another hash of it than the
  present file); the earlier version was not seen. `lkatyusha_sr1.py` (23:36) is not one of the five files: read
  (it calls `lkatyusha_sr.run` with `mu_mult = 1`, the pair checked in Section 1), and its MNIST, rcv1 and realsim
  cells compared with the derived values, nothing more.
- Whether the box of `mu_mult` was fixed before any candidate ran on held-out data: no candidate or arm file is in
  `adam/results/bench/scaled/main/` at 23:51; the history of the folder was not examined.
