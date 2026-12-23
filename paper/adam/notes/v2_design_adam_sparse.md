# Second round, design for sparse data: Adam fed by a reshuffled table with visit weights (agent design_adam_sparse)

Written on 23 Dec 2026 from 19:32, as the work goes. **IN PROGRESS**: the sections marked "pending" are not done.
Every figure on the stage A datasets is a **development result** (protocol, Amendment 4, A4.2): the datasets were
used to design the method. Status labels: proved, derived, numerical, heuristic, open, refuted. Kinds of figures:
"one run", "tuning seeds" (seeds below 10, never a reporting seed), "ten-seed median of the registered procedure"
(`run.py tune` through the driver of the private copy, read by `adam/tools/dev_score.py`).

## 0. Overview (provisional, 20:20)

pending: rewritten at the end. State at 20:20: the provisional candidate `adam_visit` is better than the best
published method on 7 of the 9 datasets run so far (mushrooms, phishing, ijcnn1, rcv1, realsim, seismic, connect4;
tie on codrna; fails on shuttle and sensorless), ten-seed medians of the registered procedure, development results.

## 1. Where the files are

- Engine: `adam/dev2/design_adam_sparse/_tas.py` (one loop, every change of Adam's recurrences is a switch).
- Method files: `adam/dev2/design_adam_sparse/adam_visit*.py` (the candidate and its variants), `tas_rr.py`,
  `tas_rr0.py`, `tas_v.py` (rungs of the ladder).
- Scripts: `check_tas.py` (rule 1a), `explore.py` (runs on seeds below 10), the variant lists `v*.txt` it reads.
- All runs are made in the private copy of the harness (`bash adam/tools/dev_copy.sh design_adam_sparse`); the
  commands below are given from its root, with the method files and the engine in `adam/bench/methods/` and the
  scripts in `work/`.

## 2. Check against plain Adam (rule 1a) — numerical

Command: `bash adam/tools/calc.sh -t 5 python3 work/check_tas.py mushrooms rcv1` (seed 3, `b = 128`, 600 updates,
the iterate after the 600th update and the gaps at the checkpoints compared).

| dataset | setting of the switches | reference file | cfg | largest difference of the iterates | of the recorded gaps | gradients charged |
|---|---|---|---|---|---|---|
| mushrooms | `_tas.PLAIN` | `adam.py` | `lr = 0.02` | 0 (largest entry 0.652) | 0 (17 checkpoints) | 76800 both |
| mushrooms | `_tas.TABLE_ADAM` | `table_adam.py` | `(0.016, 0.75)` | 0 (largest entry 1.466) | 0 (18 checkpoints) | 84924 both |
| rcv1 | `_tas.PLAIN` | `adam.py` | `lr = 0.02` | 0 (largest entry 2.863) | 0 (7 checkpoints) | 76800 both |
| rcv1 | `_tas.TABLE_ADAM` | `table_adam.py` | `(0.016, 0.75)` | 0 (largest entry 3.986) | 0 (9 checkpoints) | 97042 both |

`_tas.PLAIN` = `{est: minibatch, order: iid, second: grad, expo: 0.5, beta1: 0.9, beta2: 0.999, bias: True,
eps: 1e-8, gauge: False, sched: inv}` is plain minibatch Adam with the schedule of `adam.py`; the engine then
computes the same floating-point operations in the same order, hence the exact zero. The second rung of the ladder
(`_tas.TABLE_ADAM`) is `table_adam.py` to the last bit as well, so the stored cells of `adam` and `table_adam` are the
first two rungs of the ladder. (The check was run on the first version of the engine; it is run again on the final
one: see the end of this section when filled.)

## 3. The method as it stands

pending (final description). Working description:

    g_t = Gbar_t + lam W_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T
    m_t = beta1 m_{t-1} + (1 - beta1) g_t                      beta1 = 0.9
    V_t = beta2 V_{t-1} + (1 - beta2) S_t                      beta2 = 0.99
    S_t = (1/n_seen) sum_{i seen} (T_i o T_i)^T (x_i o x_i)    (per-sample second moment of the table entries)
    W_{t+1} = W_t - lr * gauge( m^_t / (sqrt(V^_t) + eps_t) )  (bias corrections, exponent one half)

`B_t`: consecutive blocks of a fresh permutation per pass; `T`: the table of residuals, zero at the start, no
initial pass; `Gbar = T^T X / n`; `rho_t` = share of the rows not yet visited in the running pass (1 at the first
batch of a pass, `|B|/n` at the last).

### 3.1 Why the visit weights (derived)

Under reshuffling the batch `B` is drawn among the rows `U` not yet visited in the running pass (`u = |U|/n`), not
among all rows. Let `V` be the rows already visited in this pass. The exact gradient is

    grad F(W) = Gbar + lam W + u * mean_U(grad_i(W) - T_i) + (1 - u) * mean_V(grad_i(W) - T_i),

and `E[(1/|B|) sum_B (grad_i(W) - T_i) | past] = mean_U(grad_i(W) - T_i)`. The plain SAGA estimator applies this
correction with weight 1 instead of `u` and has the conditional bias

    (1 - u) [ mean_U(grad_i(W) - T_i) - mean_V(grad_i(W) - T_i) ],

the difference between the staleness of the entries of the previous pass and of the entries refreshed in this one:
it grows along the pass and points back towards the previous iterates. With the weight `u` the first term is exact
in expectation, the bias is `-(1 - u) mean_V(grad_i(W) - T_i)` (only the entries refreshed during the running pass),
and the variance of the correction is multiplied by `u^2`. With a zero table the same formula gives, in the first
pass, `g = Gbar + lam W + u * (minibatch gradient of the data term)`: the minibatch gradient at the first batch
(plain Adam), the table mean at the last; the weight-1 convention of SketchySAGA (Algorithm 4 as implemented in
`sketchysaga_ssn.py`) gives up to twice the gradient at the end of the first pass. Status: derived (the two
displayed identities are two lines of algebra; "the size of the gain" is numerical, Section 5). With independent
batches the plain estimator is unbiased and the weights are not defined. Prior art: not searched yet (pending); the
weights interpolate between SAGA (`rho = 1`) and SAG (`rho = |B|/n`).

## 4. Results of the registered procedure

pending

## 5. Log of the variants tried (every variant, including those that failed)

All figures: passes (plus matrix passes, always 0 here) to the relative gap 1e-6, `b = 128`, `lam = 1/n`, scaled
track. "local": `bash adam/tools/calc.sh -t T python3 work/explore.py DATASET --seeds ... < work/vN.txt` on seeds
below 10 (one run per seed, written `a/b`), "sweep": ten-seed median of the registered procedure through
`python3 adam/bench/drive.py submit --stage A --methods ... --only ...`, read by `python3 adam/tools/dev_score.py
--methods ...`.

### 5.1 First local scans (19:45 to 19:55)

- `work/v2.txt`, mushrooms, seeds 0/1, sign-like family of `table_adam` (Adam(0.7, 0.7), `eps = 0`, cooldown `q`),
  `(lr, q)` on a 3 x 2 grid: independent batches 26/- at best; reshuffled 24/19 and 22/19; zero table 22/22; visit
  weights 24/28 and 18/-. Noisy: with a sign-like step the cooldown decides, and the estimator matters little.
- `work/v3.txt`, mushrooms, seeds 0/1, visit weights + zero table + reshuffling, second moment read off the table,
  constant step: `fisher`, `eps = 0`, betas (0.7, 0.7): diverges at every `lr` tried (0.1 to 25); betas
  (0.9, 0.99): 19 on one seed at `lr = 0.1`; `beta1 = 0`: 21/19; relative damping `eps_rel = 0.1`: 20/19;
  `curv` with exponent 1: 28/27 at `lr = 0.01`; `curv` with exponent 1/2: 23/15 at `lr = 0.64`; `batch`: -/17.
- `work/v4.txt`, rcv1, seed 0 only: `fisher`, `eps = 0`: diverges (three `lr`); `fisher`, `eps_rel = 0.3`,
  `lr = 0.4`: **6.5**; `eps_rel = 3`: 7.0 (`lr = 0.4`), 8.0 (`lr = 1.6`); `curv`, exponent 1/2: 7.5 (`lr = 0.6`
  and 2.4); `curv`, exponent 1, `lr = 0.01`: 6.5. (Target on rcv1: 9.0; `table_adam`: 15.)

### 5.2 What each ingredient gives on rcv1 (local, seeds 0/1, `work/v5.txt`)

Second moment `fisher`, betas (0.9, 0.99), `eps_rel = 1` (running anchor), `lr = 0.4` (`lr = 0.8` in brackets):

| estimator | table at the start | order | passes to 1e-6, seeds 0/1 |
|---|---|---|---|
| SAGA | full pass at `W_0` | independent | 15.0/15.0 (-/-) |
| SAGA | zero | independent | 15.0/14.0 (-/-) |
| SAGA | full pass at `W_0` | reshuffled | 12.0/12.0 (-/-) |
| SAGA | zero | reshuffled | 11.0/11.0 (-/-) |
| visit weights | full pass at `W_0` | reshuffled | 7.5/7.0 (8.0/8.0) |
| visit weights | zero | reshuffled | **6.5/6.5** (7.0/7.0) |
| visit weights, `beta1 = 0` (no first moment: outside the round) | zero | reshuffled | 6.0/6.0 (7.0/7.0) |

Reading (numerical, two seeds, one configuration): reshuffling gives 3 passes, the zero table 1, the visit weights
4.5. The curves show the mechanism of Section 3.1: with the plain SAGA estimator under reshuffling the gap falls
during the first half of each pass and stalls or rises during the second half (seed 0: 4.8e-3 at 2.5 passes, 4.5e-3
at 3.0, 1.5e-3 at 3.5, 1.7e-3 at 4.0); with the visit weights it falls by a factor 7 to 9 per pass without steps
(6.6e-3 at 2, 7.9e-4 at 3, 9.3e-5 at 4, 1.2e-5 at 5, 1.7e-6 at 6). The same staircase is in the stored curves of
`saga_muon_rr` on rcv1 and realsim. The first moment does not help on rcv1 (`beta1 = 0`: half a pass less).

### 5.3 First sweep (19:54): the provisional candidate and three rungs of the ladder

`adam_visit` (provisional): the recurrences of Section 3 with `eps_t = eps_rel * sqrt(mean of V^_t over its positive
entries)` (running anchor), tuned `(lr, eps_rel)`, box centred on `(0.4, 1)`, default `(0.4, 1)`, constant step.
`tas_rr`: `table_adam` with reshuffling; `tas_rr0`: plus the zero table; `tas_v`: plus the visit weights (these
three keep the sign-like step of `table_adam`, betas (0.7, 0.7), `eps = 0`, and its box `(lr, q)`).
Ten-seed medians of the registered procedure (`work/score_sweep1.txt`, engine before the switches `vmax` and
`eps_anchor` were added; `k/10` given when below 10):

| dataset | target | `table_adam` (stored) | `tas_rr` | `tas_rr0` | `tas_v` | `adam_visit` | selected `(lr, eps_rel)` |
|---|---|---|---|---|---|---|---|
| mushrooms | 18.5 | 26.5 | 19 | 16 | 20 | **17.5** (8/10, see 5.4) | (0.2, 1) |
| phishing | 17.0 | 56.0 | 64.5 | 66 | 43 | **12** [7.5, 20] | (3.81, 16) |
| codrna | 4.5 | 12.5 | 12 | 7.25 | 9 (9/10) | 4.5 (tie) | (5.38, 1.59) |
| ijcnn1 | 5.5 | 10.0 | 10 | 4.5 | 4.5 | **4.0** | (0.673, 1.59) |
| rcv1 | 9.0 | 15.0 | 12 | 7.5 | job cancelled | **6.5** [6.5, 6.5] | (0.476, 2.52) |
| realsim | 8.0 | 15.0 | 11 | 7.0 | job cancelled | **5.5** [5.5, 5.5] | (0.2, 0.0625) |

At 1e-9 on the sparse pair: rcv1 10 passes (10/10) against 14 for `sketchysaga_nys`; realsim 11 (10/10) against
13.0. Loop seconds to 1e-6 in the tuning pool (indicative, different nodes): rcv1 5.5 s against 6.5 s stored for
`sketchysaga_nys`; realsim 10.6 s against 12.0 s. The two jobs of rcv1 and realsim were cancelled by me after
`tas_rr0` (to free the job slots): `tas_v` is missing there.

### 5.4 The step grows as the second moment shrinks: instability on mushrooms, and three attempts to stop it

In the first sweep the selected configuration on mushrooms reaches 1e-6 on 8 of 10 seeds and **leaves it on all 8**
(the stored curves go down to about 3e-7 at 18 passes and then wander between 1e-6 and 1e-3). Mechanism
(heuristic): near the minimizer the residuals of the well-classified rows shrink, so the table second moment and
`eps_t` shrink and the step `lr / (sqrt(V) + eps_t)` grows without limit, while the curvature of the hardest rows
does not shrink; the minibatch part of the estimator is then amplified beyond stability, the gap rises, the
residuals and `V` grow back, and so on.

- **`vmax` (the device of AMSGrad: the largest `V^` so far), refuted.** mushrooms, seeds 0 to 3, `work/v6.txt`:
  no `lr` in {0.1, 0.2, 0.4, 0.8} reaches 1e-6 within 60 passes (gaps 4e-5 to 3e-4), with `eps_rel` 0.25, 1 or 4 and
  with `beta1` 0.5 or 0.9, against 17 to 18 passes without it (`lr = 0.2`). The growth of the step is what makes
  the method fast on this dataset; a frozen preconditioner loses it.
- **`beta2`** (`work/v7.txt`, mushrooms, seeds 0 to 2, 50 passes without stopping): 0.999: 1e-6 not reached (best
  gap 2e-6 to 5e-6); 0.9: unstable (reached once, at 42 passes); 0.99: 17 to 18 passes, then leaves. `beta1 = 0.5`
  instead of 0.9: 16 to 17 passes, leaves as well.
- **A fixed slow cooldown `q = 0.95` per pass** (same file): `lr = 0.3`: 20/19/19 passes and the gap keeps falling
  (1.1e-10 to 1.6e-10 at 50 passes); `lr = 0.2`: 22/22/22. `q = 0.9`: 25 at `lr = 0.4`. Stable, one to two passes
  slower than the constant step on this dataset. Variant file `adam_visit_q.py`.
- **Adam's absolute eps (`eps_anchor = first`)**: `eps = eps_rel * sqrt(mean of V^_1)`, computed at the first update
  and kept, so that the step cannot grow beyond `lr / eps`. mushrooms (`work/v8.txt`, seeds 0 to 2, 50 passes
  without stopping): monotone, final gap = smallest gap in every run; `(lr, eps_rel) = (0.4, 0.03)`: 20/22/24
  passes, final gap 3e-12 to 8e-9; `(0.2, 0.03)`: 28/29/29; `eps_rel = 0.1`: 43 to 45 at `lr = 0.4`, not reached
  below; `eps_rel = 0.3`: not reached (gaps 5e-5 to 2e-4). rcv1 (`work/v9.txt`, seed 0): 6.5 to 7.0 for `eps_rel`
  from 0.03 to 1 at `lr = 0.4` (12 at `eps_rel = 3`), 6.5 at `lr = 0.8` with `eps_rel` 1 or 3: a wide plateau.
  Variant file `adam_visit_e1.py` (box centred on `(0.4, 0.1)`).

## 6. Risks an attacker would raise, and what was not checked

pending
