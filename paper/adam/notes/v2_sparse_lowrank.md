# Second round, lineage sparse_lowrank: a low-rank part of the second moment on sparse data (round 1)

Written on 23 Dec 2026 from 22:40, as the work went. Every figure on the stage A and stage B datasets is a
**development result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic, open,
refuted. Kinds of figures: "one run", "seeds below 10" (design runs: `work/explore.py` of the private copy, one run
per configuration and seed, tuning seeds only), "ten-seed median of the registered procedure" (mine, through the
driver of my private copy, or the evaluator's: said each time).

SECTION 0 IS REWRITTEN AT THE END OF THE ROUND; the sections below it are the evidence in the order it was obtained.

## 0. Overview

(see the end of the file while the round runs: Section 7 "State at the last save")

## 1. Where the files are

- `adam/dev2/sparse_lowrank/_sl_nys.py`: engine of the submitted method `sl_adam_nys` (the engine `_tas.py` of the
  agent design_adam_sparse, copied, plus the class `LowRank`: an exponential average of randomized Nystrom sketches
  of the whitened Hessian, in factored form). With `rank = 0` it is `adam_visit.py` to the last bit.
- `adam/dev2/sparse_lowrank/sl_adam_nys.py`: the method file submitted to the evaluator (label strict).
- `adam/dev2/sparse_lowrank/_sl_sec.py`: the same engine plus the class `Secant` (low-rank part built from free
  secant pairs of the table mean; switches `source = "secant"` and `"ritz"`).
- `adam/dev2/sparse_lowrank/explore.py`, `explore_sec.py`: design runs on seeds below 10 (input: variant lists
  `v*.txt`); `check_sl.py`: the check against `adam.py`, `table_adam.py` and `adam_visit.py`.
- `adam/dev2/sparse_lowrank/outputs/`: the printed outputs quoted below (text).
All runs were made in the private copy of sparse_lowrank, on the cluster, through `adam/tools/cluster.py`.

## 2. Check against plain Adam (rule 1a) - numerical

Command (private copy): `python3 adam/tools/cluster.py run -c 4 -t 8 -n sparse_lowrank-q -- python3
work/check_sl.py mushrooms rcv1` (seed 3, `b = 128`, 600 updates; iterate after the 600th update and recorded gaps).
Output (`outputs/check_sl.out`), identical before and after the class `Secant` was added to the engine:

| dataset | setting of the switches | reference | cfg | largest difference of the iterates | of the gaps | gradients charged |
|---|---|---|---|---|---|---|
| mushrooms | `_sl_nys.PLAIN` | `adam.py` | `lr = 0.02` | 0 | 0 (17 checkpoints) | 76800 both |
| mushrooms | `_sl_nys.TABLE_ADAM` | `table_adam.py` | `(0.016, 0.75)` | 0 | 0 (18) | 84924 both |
| mushrooms | adam_visit's switches, `rank = 0` | `adam_visit.py` | `(0.4, 1)` | 0 | 0 (17) | 76188 both |
| rcv1 | `_sl_nys.PLAIN` | `adam.py` | `lr = 0.02` | 0 | 0 (7) | 76800 both |
| rcv1 | `_sl_nys.TABLE_ADAM` | `table_adam.py` | `(0.016, 0.75)` | 0 | 0 (9) | 97042 both |
| rcv1 | adam_visit's switches, `rank = 0` | `adam_visit.py` | `(0.4, 1)` | 0 | 0 (7) | 76470 both |

So the ladder is: `adam.py` -> ... -> `adam_visit` (the ladder of design_adam_sparse) -> `sl_adam_nys` (one switch:
`rank = 10`). Not checked: more than 600 updates, other datasets, `K > 2`; the engine `_sl_sec.py` was not put
through this check (it differs from `_sl_nys.py` only inside the branches `source = "secant"/"ritz"`: not verified
by a run).

## 3. The low-rank part in Adam's recurrence form (`sl_adam_nys`, label strict)

    g_t = Gbar_t + lam W_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T      adam_visit's estimator
    m_t = beta1 m_{t-1} + (1 - beta1) g_t                      beta1 = 0.9
    v_t = beta2 v_{t-1} + (1 - beta2) S_t                      beta2 = 0.99; S_t: adam_visit's table Fisher diagonal
    M_k = beta_L M_{k-1} + (1 - beta_L) N_k                    beta_L = 0.5; one term per refresh (once per pass)
    W_{t+1} = W_t - lr * gauge( s_t o Pi_k (s_t o m^_t) )      s_t = (sqrt(v^_t) + eps_t)^(-1/2) entrywise

`N_k` is the rank-10 randomized Nystrom approximation of the whitened Hessian `A = diag(s) H_S(W) diag(s)` on a
Hessian batch `S` of `floor(sqrt(n))` rows (the construction of `sketchysaga_nys.py`, class `NystromSSN`: test
matrix, shift, Cholesky factor; 10 Hessian-matrix products through `prob.hess_vec_residuals`, each charged
`floor(sqrt(n))` gradients, the charge of `sketchysaga_nys.py`). `M_k` is kept as `F F^T` with `F` of shape
`(K d, keep)`: the average is formed on the stacked factors `[sqrt(beta_L) F, sqrt(1 - beta_L) B]` and cut back to
rank `keep` through the eigendecomposition of their small Gram matrix; the sparse data are touched only by the
Hessian products. `Pi_k = I + U diag(tau / max(Lam, tau) - 1) U^T` with `(U, Lam)` the eigenpairs of the
bias-corrected `M_k` and `tau` the smallest kept eigenvalue: the kept directions are brought down to the curvature
level `tau` in the whitened coordinates (a deflation), everything else is adam_visit. Cost per update between two
refreshes: two products with `U` (`2 K d keep` flops), no access to the data. Lazy updates: the method (like
adam_visit) updates dense `K x d` arrays at every step; nothing is lazy, and nothing needs to be for `K d` up to
`10^6` (news20: `1.2 10^6`).

### 3.1 What it gives on rcv1 and realsim (seeds 0 and 1, design runs) - numerical

Commands (private copy): `python3 work/explore.py rcv1 --lam main --budget 15 --curve < work/v1_main.txt` (output
`outputs/x1_rcv1_main_sketch.out`), the same with `v2_main.txt` (`x4_...`), `realsim` with `v1_rs.txt` (`x3_...`),
`rcv1 --lam ill --budget 100` with `v1_ill.txt` (`x2_...`). Passes to 1e-6 on seed 0 / seed 1 (the charged
sketches are in the passes; "-" = not reached in the budget; `eps_rel` fixed at the value adam_visit selected).

rcv1, `lam = 1/n`, `eps_rel = 2.5`:

| lr | adam_visit (`rank 0`) | rank 10 | rank 20 (sketch 10) | rank 20, Hessian batch x4 | rank 20, sketch 20 | rank 40, two refreshes per pass |
|---|---|---|---|---|---|---|
| 0.24 | 10.0 / 10.0 | | | | | |
| 0.48 | **6.5 / 6.5** | 7.0 / 7.0 | 7.0 / 7.0 | | | |
| 0.95 | 7.0 / 7.0 | 7.5 / 7.5 | 7.5 / 7.5 | 9.0 / 9.0 | 8.0 / 8.0 | 8.0 / 8.0 |
| 1.9 | 10.0 / 10.0 | 11.0 / 12.0 | 11.0 / 12.0 | 12.0 / 13.3 | 12.0 / 13.0 | 11.0 / 11.0 |
| 3.8 | not run | - / - | - / - | - / - | - / - | - / - |

Without the warm start of the test matrix (rank 10) and with `tau` three times higher (rank 20): the same figures as
rank 10 at lr 0.95 and 1.9. With a larger `eps_rel` (a metric closer to the Euclidean one), rcv1, `lam = 1/n`:
`eps_rel = 16`: adam_visit 6.5 / 6.5 (lr 1.5), 7.0 / 7.0 (lr 3), 9.0 / 9.0 (lr 6), - (lr 12); rank 10: 7.5 / 7.5
(lr 3), 10.0 / 10.0 (lr 6), - (lr 12 to 48). `eps_rel = 100`: adam_visit 6.5 / 6.5 (lr 10), 7.5 / 8.0 (lr 20),
11.0 / 14.0 (lr 40), - (lr 80); rank 10: 8.0 / 7.5 (lr 20), 12.0 / 14.0 (lr 40), - (lr 80 to 640).

realsim, `lam = 1/n`, `eps_rel = 0.0625`: adam_visit 9.0 / 9.0 (lr 0.1), **5.5 / 5.5** (lr 0.2), 6.5 / 6.5 (lr 0.4);
rank 10 and rank 20: 6.0 / 6.0 (lr 0.2), 7.0 / 7.0 (lr 0.4), - (lr 0.8 to 3.2); Hessian batch x4: 7.5 / 7.5 (lr 0.4).

rcv1, `lam = 1e-2/n`, `eps_rel = 16`: adam_visit - (lr 0.4: gap 2.6e-5 at 100 passes), **98.0 / 98.0** (lr 0.8),
- (lr 1.6: stalls at 1.1e-3); rank 10 and rank 20: - / - at lr 0.8 (gap 1.3e-6 at 100 passes: the same curve plus
the cost of the sketches), - at lr 1.6 to 12.8; Hessian batch x4, rank 40 with sketch 20, `eps_rel = 4`: - / -.

**Reading (numerical, seeds 0 and 1).** In no configuration does the low-rank part allow a larger step: at every
step size the run with the sketch needs the passes of adam_visit plus the charged sketches (0.07 pass per pass on
rcv1, 0.04 on realsim) or more, and the largest stable step is the same. The loop seconds roughly double (rcv1,
lr 0.48: 5.2 s against 10.7 s).

### 3.2 Why: the sampling noise is above the top eigenvalue - derived and numerical

For a table estimator on batches of `b` rows in a metric `P`, the admissible step is set by the larger of two
levels (the expected-smoothness bound of minibatch SAGA, heuristic here for the Adam-type step): the top eigenvalue
`lambda_1(A)` of the whitened Hessian `A = P^{-1/2} H P^{-1/2}`, and the per-sample level, of order `tr(A)/b`
(`tr(A)` is the mean over the rows of the whitened per-row curvature `h_i^T P^{-1} h_i`-type term; its maximum over
the rows is larger still). A deflation of the top `r` eigen-directions lowers the first level from `lambda_1` to
`lambda_{r+1}` and leaves the second unchanged. It can therefore buy at most a factor
`lambda_1 / max(lambda_{r+1}, tr(A)/b)` in the step, and nothing when `tr(A)/b >= lambda_1`.

Both levels are measurable at no charge: `lambda_1` from the sketch, and `tr(A) = sum(s^2 o diag(H))` with
`diag(H)` read off the table by one squared back-projection (switch `trace_log`, diagnostic only). One run, seed 0,
command `python3 work/explore.py DATASET --lam LAM --seeds 0 [--full] < work/v3_trace.txt` (output
`outputs/x5_trace_diagnostic.out`); values at the last refresh of the run:

| dataset, lam | `eps_rel` | `lambda_1(A)` (sketch) | `lambda_10(A)` | `tr(A)/b`, b = 128 | `tr(A)/b` over `lambda_1` |
|---|---|---|---|---|---|
| rcv1, 1/n (7 passes) | 2.5 | 0.72 | 0.054 | 19 | 26 |
| rcv1, 1/n | 16 | 0.23 | 0.018 | 3.4 | 15 |
| rcv1, 1/n | 100 | 0.047 | 0.0036 | 0.56 | 12 |
| rcv1, 1/n | 1000 (nearly Euclidean) | 0.0049 | 0.00038 | 0.056 | 11 |
| realsim, 1/n (6 passes) | 2.5 | 0.28 | 0.033 | 1.9 | 6.8 |
| realsim, 1/n | 1000 | 0.0016 | 0.00016 | 0.0061 | 3.8 |
| rcv1, 1e-2/n (12 passes) | 2.5 | 0.64 to 1.1 | 0.11 | 0.95 | about 1 |
| rcv1, 1e-2/n | 16 | 0.11 to 0.40 | 0.017 | 0.15 | 0.4 to 1.4 |
| rcv1, 1e-2/n | 1000 | 0.0026 to 0.0062 | 0.00035 | 0.0020 | 0.3 to 0.8 |

(`lambda_1` from a rank-10 sketch on 142 rows is itself noisy: two successive refreshes are given where they differ
by more than 30 %.)

**Statement of what the low-rank part buys (numerical for these two datasets, derived for the mechanism).**
At `lam = 1/n`, with `b = 128`, the per-sample level is 4 to 26 times the top eigenvalue on rcv1 and realsim,
whatever the diagonal: the top of the spectrum is not what limits the step, and a low-rank deflation buys nothing;
it would start to matter for batches about 4 to 26 times larger. (In addition the tail there is fast: adam_visit
gains a factor of about 9 per pass on rcv1, so little is left for any metric.) At `lam = 1e-2/n` the two levels
are equal within the noise of the sketch, so the bound on the gain is a factor of order one to two in the step,
and the measured gain is nil (Section 3.1). The slow tail at `lam = 1e-2/n` (a factor 0.92 per pass on rcv1) comes
from the SMALL eigenvalues along which the iterates still travel, which a sketch of the top of the spectrum does
not see. This is the opposite end of the spectrum, and it is what Section 5 addresses.

Not checked: realsim at `lam = 1e-2/n`; news20; other batch sizes (the prediction "useful from b about 1500 on
rcv1" is not tested); sketches of rank above 40; a Fisher sketch instead of a Hessian sketch.

## 4. Submission 1: `sl_adam_nys` (label strict), an ablation rung

Submitted at 22:52 (id `1223-225226_sparse_lowrank_sl_adam_nys`): adam_visit with the same box plus the low-rank
part of Section 3 with the constants of `sketchysaga_nys.py` (rank 10, Hessian batch `floor(sqrt(n))`), `beta_L =
0.5`, one refresh per pass. It is submitted to have the evaluator's measure of "what the low-rank sketch buys" on
the 13 datasets; by Section 3 the expected answer on the sparse datasets is adam_visit's figure plus 0.5 pass.
Evaluator's figures: see Section 7.

## 5. The low-rank part that helps at `lam = 1e-2/n`: curvature along the directions of travel, read off the table

### 5.1 The idea - derived

Under reshuffling every row is visited exactly once per pass. At the end of pass `k` the table mean is therefore
`Gbar_k = (1/n) sum_i grad f_i(W at the visit of row i in pass k)`, the gradient of the data term at (about) the
mean `Wbar_k` of the iterates of the pass: for a quadratic objective with equal per-row Hessians the identity is
exact; in general the error is `(1/n) sum_i (H_i - H)(W_visit(i) - Wbar_k)`, a sum of terms whose signs the
permutation randomizes. So

    ds_k = Wbar_k - Wbar_{k-1},      dy_k = Gbar_k - Gbar_{k-1} + lam ds_k

is a secant pair of `F` (`dy ~ H ds`) that costs no gradient: both members are by-products of the table. The
displacement of one pass points along the directions in which the iterates still travel, which in the tail are the
slow ones. The scalars `ds_i^T dy_j` then give, by a Rayleigh-Ritz step on the span of the last displacements (in
the coordinates whitened by Adam's diagonal), the curvature `c_j` of `F` along orthonormal directions `u_j` of that
span. With the first moment `m_t = beta1 m_{t-1} + (1 - beta1) g_t` and a step `lr` in the whitened coordinates, a
direction of curvature `c` contracts per update by about `1 - lr c` as long as `lr c` is below
`(1 - sqrt(beta1))^2 / (1 - beta1)` (0.026 for `beta1 = 0.9`; above it the contraction is `sqrt(beta1)` per update
whatever `c`: computed from the characteristic polynomial `z^2 - (1 + beta1 - (1 - beta1) lr c) z + beta1`). On
rcv1 at `lam = 1e-2/n` adam_visit's tail contracts by 0.92 per pass of 158 updates, that is `lr c` about 5e-4: fifty
times below that level. The method multiplies the step along `u_j` by `f_j = min(max_boost, kappa / (lr c_j))` when
`0 < lr c_j < kappa`, so that the boosted direction contracts as if `lr c = kappa`.

What is boosted is the bottom of the spectrum (where the sketch of Section 3 sees nothing), and only along
directions the iterates actually use; the sampling-noise argument of Section 3.2 does not forbid it, because a
direction of low curvature contributes little to `tr(A)`. Its limit is the noise of the pairs: `dy` is small along
a slow direction by definition, and the error term above does not vanish with it.

### 5.2 Two forms tried on rcv1 at `lam = 1e-2/n` - numerical, seeds below 10

Base: adam_visit at `(lr, eps_rel) = (0.8, 16)`, the configuration its tuning selected in this cell; 98.0 / 98.0
passes on seeds 0 / 1 in my runs (`outputs/x2_rcv1_ill_sketch.out`).

(a) **Block BFGS form (switch `source = "secant"`): refuted.** The update of `lr * I` by the last 10 pairs,
`(I - S D Y^T) lr (I - Y D S^T) + kappa S D S^T`, uses the vectors `dy`. None of 13 configurations (`kappa` from
0.03 to 1, 5 to 20 pairs, cap of the boost 10 to 10^4, two values of `eps_rel`) reaches 1e-6 on either seed; final
gaps between 2e-3 and 0.4, three runs diverge (`outputs/x6_rcv1_ill_secant_bfgs.out`). The vectors `dy` carry the
error term in every coordinate, and the oblique projectors spread it over the whole step.

(b) **Rayleigh-Ritz form (switch `source = "ritz"`): works, with a guard.** Only the scalars `ds_i^T dy_j` are used.
Passes to 1e-6, one run per seed (`outputs/x7_rcv1_ill_ritz.out` seeds 0 / 1; `outputs/x8_rcv1_ill_ritz_safeguards.out`
seeds 0 / 1 / 2; `outputs/x9_...` seeds 0 to 3 when it exists):

| variant (10 pairs, `kappa = 0.01`, cap 100 unless said) | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| adam_visit (no boost) | 98.0 | 98.0 | not run |
| no safeguard | 35.0 | - (7e-4) | - (4e-5) |
| `kappa = 0.003`, no safeguard | 38.0 | 69.0 | 38.0 |
| `kappa = 0.03`, lr 0.4, no safeguard (x7) | 42.0 | - | not run |
| Gram cut-off 1e-2 | 41.0 | - | 41.0 |
| noise gate 3 | 80.0 | 79.0 | 58.0 |
| noise gate 3 + Gram cut-off 1e-2 | 41.0 | 57.0 | 41.0 |
| pairs over two passes (`lag = 2`) | - | - | - |
| `lag = 3` + gate | 51.0 | 67.0 | 71.0 |
| **guard on the table gradient norm (ratio 1)** | **34.0** | **40.0** | **49.0** |
| guard + gate + cut-off | 40.0 | 63.0 | 41.0 |
| cap 10 + gate + cut-off | 42.0 | 67.0 | 42.0 |
| cap 30 + gate + cut-off + `lag = 2` + guard | 48.0 | 48.0 | 49.0 |
| 3 pairs + gate + cut-off | - | - | - |

Without a safeguard the boost first works (seed 0: gap 1e-5 at 25 passes, where adam_visit is at 6e-4) and then, at
gaps between 1e-5 and 1e-6, a wrong curvature (the Ritz values then include negative ones as large as the positive
ones) triggers a boost that throws the iterate back by two orders of magnitude. The guard watches a free quantity,
`|Gbar_k + lam Wbar_k|` (the table's estimate of the gradient norm at the pass mean): when it rises from one pass to
the next the pairs are dropped and the boost is off until new pairs exist. With it the three seeds reach
(34, 40, 49 passes; the stored L-BFGS needs 48, adam_visit 98).

### 5.3 Soundness on the other datasets (seeds 0, 1, 2; adam_visit's selected configurations) - numerical

Command: `bash work/sound.sh` in the private copy (output `outputs/x10_soundness.out`). Passes to 1e-6, seeds
0 / 1 / 2, adam_visit then with the boost (`kappa = 0.01`, guard):

| cell | (lr, eps_rel) | adam_visit | with the boost |
|---|---|---|---|
| rcv1, 1/n | (0.476, 2.52) | 6.5 / 6.5 / 6.5 | 6.5 / 6.5 / 6.5 |
| realsim, 1/n | (0.2, 0.0625) | 5.5 / 5.5 / 5.5 | 5.5 / 5.5 / 5.5 |
| ijcnn1, 1/n | (0.673, 1.587) | 4.0 / 4.0 / 4.0 | 4.0 / 4.0 / 4.0 |
| mushrooms, 1/n | (0.1, 1) | 23 / 22 / 22 | 18 / 18 / 19 |
| mushrooms, 1/n | (0.2, 1) | 18 / 17 / 17 | 17 / 16 / 16 |
| mushrooms, 1/n | (0.4, 1) | - / - / 15 | - / - / - |
| phishing, 1/n | (1.9, 16) | 52 / 52 / 52 | 15 / 14 / 15 |
| phishing, 1/n | (3.8, 16) | 9.0 / 9.0 / 7.5 | 9.0 / 12 / 7.5 |
| phishing, 1/n | (7.6, 16) | 39 / 33 / 43 | 14 / 12 / 12 |
| mushrooms, 1e-2/n | (0.24, 2.52) | 26 / 26 / 26 | 25 / 25 / 25 |
| mushrooms, 1e-2/n | (0.476, 2.52) | 25 / 24 / 25 | 22 / 23 / 23 |
| mushrooms, 1e-2/n | (0.95, 2.52) | 25 / - / - | 23 / 23 / 23 |
| phishing, 1e-2/n | (0.4, 1) | - / - / - | 18 / 20 / 27 |
| phishing, 1e-2/n | (0.8, 1) | 9.0 / 10 / 14 | 10 / 10 / 14 |
| phishing, 1e-2/n | (1.6, 1) | - / - / - | 66 / 41 / 49 |
| ijcnn1, 1e-2/n | (0.673, 1.587) | 4.0 / 4.0 / 4.0 | 4.0 / 4.0 / 4.0 |

Reading: where a run lasts fewer than about eight passes the boost has no time to act and changes nothing (the
first pair exists at the end of the second pass). On the longer runs it shortens the tail away from the best step
size (phishing: 52 -> 15 at half the best step) and is neutral or slightly worse at the best one (phishing, seed
1: 9.0 -> 12). One cell is worse: mushrooms at `lam = 1/n` with lr 0.4 (seed 2: 15 -> not reached). It does not
cure adam_visit's known defect on mushrooms (the gap leaves 1e-6 after having reached it: one run of
`sl_adam_ritz` at (0.2, 1), seed 0, reaches 1e-6 at 17 passes and is at 4e-4 after 100).

### 5.4 How sharp the constants are (rcv1, `lam = 1e-2/n`, seeds 0 / 1 / 2 / 3, with the guard) - numerical

Command: `python3 work/explore_sec.py rcv1 --lam ill --budget 100 --seeds 0,1,2,3 --curve < work/v7_ill.txt`
(`outputs/x9_rcv1_ill_ritz_guard_variants.out`). Passes to 1e-6, one run per seed; the reference row is the
configuration of `sl_adam_ritz` (10 pairs, `kappa = 0.01`, cap 100, guard ratio 1, Gram cut-off 1e-6):

| variant | (lr, eps_rel) | seed 0 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|---|
| reference | (0.4, 16) | 41 | 40 | 41 | 40 |
| reference | (0.8, 16) | 34 | 40 | 49 | 54 |
| reference | (1.6, 16) | - | - | - | - |
| reference | (1.6, 64) | 39 | 40 | 40 | 43 |
| reference | (3.2, 64) | - | - | - | - |
| reference | (0.4, 4) and (0.8, 4) | - | - | - | - |
| `kappa = 0.003` | (0.8, 16) | 38 | 76 | 56 | 72 |
| `kappa = 0.03` | (0.8, 16) | - | - | - | - |
| cap 30 | (0.8, 16) | 34 | 68 | 49 | - |
| 5 pairs | (0.8, 16) | - (5e-6) | - | - | - |
| 20 pairs | (0.8, 16) | 63 | - | - | - |
| guard ratio 0.8 | (0.8, 16) | 89 | - | 93 | - |
| guard ratio 1.5 | (0.8, 16) | 35 | - | 54 | - |
| Gram cut-off 1e-2 | (0.8, 16) | 40 | 68 | 41 | - |
| Gram cut-off 1e-3 | (0.8, 16) | 36 | 70 | 46 | 67 |

**Reading.** With the reference constants the twelve runs of the three configurations that work reach 1e-6 in 34
to 54 passes (adam_visit: 98; stored L-BFGS: 48), and at half the step the four seeds agree within one pass (40 or
41). But the constants are sharp: three times more or less `kappa`, half or twice the window, another guard ratio
each lose seeds or the gain. The window of 10 pairs and `kappa = 0.01` were chosen on seeds 0 to 2 of this very
cell (Section 5.2); the method is therefore TUNED TO rcv1 at `lam = 1e-2/n` in these two constants, and nothing
here says they transfer. Status of "the boost halves the passes of adam_visit on rcv1 at `lam = 1e-2/n`":
numerical, seeds 0 to 3, design runs; the registered ten-seed figure is in Section 6.

For comparison, the lineage accel reports for the same cell a pass-level extrapolation of the iterates at 79 passes
on both tuning seeds (its note, Section 0, item 4; not re-run by me).

### 5.5 The module, for the integrators

`adam/dev2/sparse_lowrank/_sl_sec.py`, class `Secant` (methods `add`, `refresh_ritz`, `apply_ritz`; about 60 lines)
and three places of the loop `run_tas` marked `if sec:`. It needs: (1) batches from a fresh permutation per pass
(every row once per pass); (2) a table of residuals whose mean `Gbar` is kept up to date (any SAGA-type method has
it); (3) a step of the form `W -= lr * s o (s o m^)` or, for a matrix metric, any symmetric square root `s` of the
preconditioner (the pairs are whitened by `ds / s` and the boost is applied between the two factors). In the loop:

    Wsum += |B| * W; wcount += |B|                    # before the update, at every batch
    at the end of a pass, once the table is full:
        Wbar = Wsum / wcount; gn = |Gbar + lam Wbar|
        if gn > guard * gn_prev: drop the pairs, boost off          # the guard
        if a previous (Wbar, Gbar) exists: low.add(Wbar - Wbar_prev, Gbar - Gbar_prev + lam (Wbar - Wbar_prev))
        keep (Wbar, copy of Gbar); Wsum = 0; wcount = 0
    before the next step: low.refresh_ritz(s, lr, t)                # once per pass: one (K d) x 10 Gram matrix
    step = s * low.apply_ritz((s * m^).ravel(), lr)                 # two products with U: 2 * K d * 10 flops

Nothing is charged: no gradient, no Hessian product, no matrix pass; the data are not touched. Memory: 2 x 10 pairs
and `U`, 30 `K d` floats. It does not apply to a method that samples with replacement or by importance only (the
table mean at the end of a "pass" is then not a gradient at one point), nor to a method without a table.

### 5.6 A gate on the asymmetry of `S^T Y`: tried, not kept - numerical

For exact secant pairs of a quadratic `S^T Y` is symmetric, so its antisymmetric part measures the error of the
pairs; engine `_sl_sec2.py` (switch `agate`) boosts a direction only when its curvature is above `agate` times the
norm of the corresponding row of that antisymmetric part in the Ritz basis. rcv1, `lam = 1e-2/n`, (0.8, 16), seeds
0 to 3 (`outputs/x13_rcv1_ill_asymmetry_gate.out`): `agate = 1` with the guard 45 / 45 / 60 / 65 (reference:
34 / 40 / 49 / 54); `agate = 3` with the guard 69 / 99 / 84 / 90; `agate = 1` without the guard 41 / 70 / - / 85.
It makes the windows of 5 and 20 pairs reach (41 / 53 / 57 / 52 and 60 / 71 / 74 / 89, where they failed) but is
worse than the reference at 10 pairs, and `kappa = 0.03` still fails. Not kept.

### 5.7 Where the boost does not help: the hard dense datasets but one, and news20 - numerical

Hard dense datasets at `lam = 1/n` (seeds 0 / 1, grid lr in {0.2, 0.8, 3.2} x `eps_rel` in {1, 16}, command
`bash work/hard.sh`, output `outputs/x12_hard_dense.out`; adam_visit fails on all four by the evaluator, 0/10):
- protein: adam_visit reaches in none of the six configurations (best final gap 1.9e-5); with the boost four of
  six reach: 34 / 34 at (3.2, 16), 46 / 44 at (0.8, 1), 54 / 61 at (0.2, 1), - / 74 at (0.8, 16). The target there is
  32.75, so this is "reaches", not "better" (the matrix methods of the round need 9 to 13).
- shuttle, w8a, sensorless: no configuration of the grid reaches, with or without the boost (the evaluator's tuning
  of `sl_adam_ritz` does find a configuration that reaches on w8a: Section 6).

news20 at `lam = 1/n`, one run each, seed 0, 45 passes (`outputs/x11_news20_single_runs.out`; about 25 s per pass):
adam_visit at (0.025, 1): gap 3.7e-2 at 8 passes, 5.5e-3 at 30, 3.9e-3 at 45; with the boost, same configuration:
2.2e-2 at 8, 5.7e-3 at 30, 3.4e-3 at 45; with the boost at lr 0.05 and 0.1: plateaus at 1.2e-2 and 3.3e-2. The boost
is ahead during the first ten passes and level afterwards: the plateau of adam_visit on news20 is not a
conditioning effect (the agent design_adam_sparse attributes it to the bias left by the visit weights), and the
boost does not touch it. Nothing reaches 1e-3 in 45 passes. One seed: no claim.

## 6. Ten-seed figures of the registered procedure

### 6.1 The evaluator's figures at `lam = 1/n` (the ones that count; read at 23:31)

Command: `(cd <the evaluator's copy> && python3 adam/tools/dev_score.py --methods sl_adam_ritz,sl_adam_nys,adam_visit)`.
Ten-seed medians of passes + matrix passes to 1e-6 (no method here has a matrix pass), `[min, max]`, seeds reaching;
targets as lowered by the published methods added during the evening. "-": cell not run yet at that time.

| dataset | target | adam_visit (strict) | `sl_adam_nys` (strict) | `sl_adam_ritz` (broad) |
|---|---|---|---|---|
| mushrooms | 13.18 | 17.5 [17, 18] 8/10 | 19.55 [19.01, 48] | 16 [16, 17] 10/10 |
| phishing | 12.54 | 12 [7.5, 20] yes | 12.51 [7.51, 26.01] yes | 12.5 [9, 13] yes |
| codrna | 4.501 | 4.501 (tie) | 4.002 [3.5, 4.5] yes | 4.501 (tie) |
| shuttle | 74.61 | fails 0/10 | fails 0/10 | fails 0/10 |
| ijcnn1 | 5.502 | 4 yes | 4.502 yes | 4 yes |
| protein | 32.75 | fails 0/10 | fails 0/10 | - |
| w8a | 20.68 | fails 0/10 | fails 0/10 | **49 [44, 59] 10/10** (reaches, not better) |
| seismic | 10 | 5 yes | 5.001 yes | 4.5 yes |
| connect4 | 7.085 | 5.5 yes | 5.501 yes | 5 yes |
| sensorless | none reaches | fails 0/10 | fails 0/10 | fails 0/10 |
| rcv1 | 9.003 | 6.506 yes | **7.003** [7.003, 7.003] yes | 6.506 yes |
| realsim | 8 | 5.501 yes | **6.001** [6.001, 6.001] yes | 5.501 yes |
| mnist | 14 | 12.5 yes | - | - |
| count (better / run) | | 7 / 13 | 7 / 12 | 6 / 11 |

At 1e-9 (same command): `sl_adam_ritz` reaches with 10 seeds of 10 on phishing (24; adam_visit 0/10; target 15.84),
seismic (15.5, below the target 16; adam_visit 1/10) and connect4 (79; adam_visit 0/10; target 8.9), and is level
with adam_visit on rcv1 (10) and better on realsim (10 against 11). Loop seconds to 1e-6 (medians printed by the
same command, the evaluator's nodes): rcv1 adam_visit 4.4 s, `sl_adam_nys` 14.0 s, `sl_adam_ritz` 9.0 s (stored
`sketchysaga_nys`: 6.5 s); realsim 7.1 s, 13.8 s, 8.8 s (stored `sketchysaga_nys`: 12.0 s).

**Reading.** (1) The sketch of Section 3 costs exactly what Section 3.1 predicted on the sparse datasets: plus half
a pass on rcv1 and on realsim, and two to three times the seconds; it changes no failure into a success. Its one
counted gain over adam_visit, codrna (4.0 against a tie at 4.5), is within the spread of the seeds ([3.5, 4.5]) and
I do not attribute it to the low-rank part. (2) The boost of Section 5 is neutral on the short runs (rcv1, realsim,
ijcnn1, codrna), makes mushrooms reach with ten seeds (16 against 17.5 with eight; the target moved to 13.18 during
the evening, so neither is better), reaches on w8a where adam_visit fails, and extends three datasets to 1e-9. Its
count at 1e-6 is that of adam_visit minus mnist and protein, which were not yet run.
