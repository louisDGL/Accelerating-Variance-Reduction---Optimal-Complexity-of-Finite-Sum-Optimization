# Second round, design for sparse data: Adam fed by a reshuffled table with visit weights (agent design_adam_sparse)

Written on 23 Dec 2026 from 19:32, as the work went; final version of the same evening. Every figure on the stage A
datasets is a **development result** (protocol, Amendment 4, A4.2): the datasets were used to design the method,
and nothing here is held-out evidence. Status labels: proved, derived, numerical, heuristic, open, refuted. Kinds
of figures: "one run", "seeds below 10" (design runs, never a reporting seed), "ten-seed median of the registered
procedure" (`run.py tune` through the driver of the private copy: tuning on seeds 0 and 1, then seeds 10 to 19;
read by `adam/tools/dev_score.py`).

## 0. Overview (state of the lineage after its second agent; written 23 Dec 2026, 23:30, PROVISIONAL: runs in progress)

Part I below is the note of the first agent (method `adam_visit`), unchanged. Part II (Sections 8 onwards) is the
work of the second agent. This overview is being completed; the sections of Part II hold what is established.

# Part I — first agent of the lineage (23 Dec 2026, 19:32 to 21:15), unchanged

## I.0 Overview of the first agent (as written on 23 Dec 2026 at 21:15; corrected by Part II where Section 0 says so)

**The method.** `adam_visit` keeps Adam's three recurrences with `beta1 = 0.9`, `beta2 = 0.99`, the exponent one
half and the bias corrections, and changes three things: (1) what feeds the first moment: a table estimator of SAGA
type on a fresh permutation per pass, the table starting at zero (no initial pass), with the correction weighted by
the share of the rows not yet visited in the running pass ("visit weights"); (2) what feeds the second moment: the
per-sample second moment of the gradients stored in the table (the empirical Fisher diagonal of note T4) instead of
the square of the estimator; (3) Adam's epsilon, set relative to the present root mean second moment. The step is
constant (no cooldown). Two tuned hyperparameters: `lr` and `eps_rel`. No matrix pass, no second-order primitive:
the count is passes only. It runs unchanged on dense and on sparse data.

**The result at `lam = 1/n` (ten-seed medians of the registered procedure, development results).** On the two
sparse datasets of the count the method needs **6.5 passes on rcv1 (target 9.0, `table_adam` 15) and 5.5 on realsim
(target 8.0, `table_adam` 15)**, ten seeds of ten below the target on both, and 10 and 11 passes to 1e-9 (targets
14 and 13.0). On the four dense datasets of my suite it is below the target on mushrooms (17.5 against 18.5: a
fragile win, see (a)), phishing (12 against 17.0) and ijcnn1 (4.0 against 5.5) and ties on codrna (4.5 against 4.5:
not better). I also ran the final file on the other datasets of the stage A table, because the count of the round
is over 14: it is better on seismic (5.0 against 10.0), connect4 (5.5 against 10.0) and MNIST (12.5 against 14.0)
and fails on shuttle, protein, w8a and sensorless. **`dev_score.py` prints "better than the best published method
on 8 of 14 datasets (13 run)"** for the final file (Section 4.1); against the published and the study baselines
together 7, at 1e-9 5, with the default rule against the tuned published best 4.

**What carries the gain (numerical).** The estimator, not the metric. Ladder on rcv1 (ten-seed medians, same second
moment, same box, Section 4.2): table-fed Adam 14.0; plus reshuffling 10.0; plus the zero table 10.0; plus the
visit weights 6.5. The visit weights lower the count on each of the eight datasets where the rung before them
reaches. Under reshuffling the plain SAGA estimator is biased (derived, Section 3.1): its correction is right for
the rows not yet visited and is applied to all; the visit weight removes that part of the bias and divides the
variance of the correction. This part is independent of the second moment and of the basis, and it is what the
designers of the dense methods can take unchanged (Section 3.2).

**What limits the result, in the order an attacker would raise it (details in Section 6).**
(a) mushrooms is a first-passage win: 8 seeds of 10 reach 1e-6 (after 17 or 18 passes), all 8 leave it afterwards,
and at 100 passes the gap is between 3e-6 and 9e-5 on the ten seeds. The step grows as the table second moment
shrinks; four attempts to stop it cost the win or another dataset (Section 5.4). Without mushrooms the count is 7.
(b) **The sparse-data gain is a result at `lam = 1/n` on two binary text datasets, and it does not extend.** At
`lam = 1e-2/n` (stage B) the method needs 98 passes on rcv1 (7 seeds of 10) where the stored L-BFGS needs 48
(Section 4.5). On the third sparse dataset, news20 (20 classes, `d = 62061 > n`), single runs on seed 0 show no
advantage that I can state: the default rule stalls at a gap of 0.3; the best of four configurations is level with
the stored curve of `saga_muon_rr` at 8 passes and below it at 30 (0.0055 against 0.013), with a decrease that has
nearly stopped (Section 5.7). No stored method reaches 1e-6 on news20, so it cannot enter the
count either way.
(c) At `lam = 1e-2/n` on the dense datasets run (five): better on ijcnn1 and seismic only; mushrooms 25 against 20,
phishing 21.5 against 20, codrna a tie.
(d) phishing: the passes range from 7.5 to 20 over the seeds (8 of 10 below the target), and the tuning seeds gave
9.0 for a reporting median of 12: the tuning landscape is irregular there.
(e) At 1e-9 the method is better only where a diagonal metric is enough (codrna, ijcnn1, rcv1, realsim, MNIST); on
seismic, connect4, phishing and mushrooms it reaches 1e-6 and then crawls or leaves; on the four ill-conditioned
dense datasets it fails like every diagonal method of the table.
(f) If the exact Newton method that the agent diag_winners added is read by its passes alone (the harsher reading
of A5.3), the count falls to 5 (Section 4.6; figures of that agent's note, not re-run by me).
(g) In loop seconds (tuning pool, indicative) it is slower than the method it beats on mushrooms, phishing and
ijcnn1, faster on the five others. (h) The default rule is weak outside rcv1, realsim, ijcnn1 and MNIST.

## 1. Where the files are

- Final method: `adam/dev2/design_adam_sparse/adam_visit.py`; its engine: `adam/dev2/design_adam_sparse/_tas.py`
  (one loop; every change of Adam's recurrences is a switch).
- Ladder and ablation files (thin files on the same engine): `tas_fi.py`, `tas_fr.py`, `tas_fr0.py` (rungs),
  `tas_vfull.py` (removal of the zero table); first ladder through the sign-like family: `tas_rr.py`, `tas_rr0.py`,
  `tas_v.py`; variants tried: `adam_visit_e1.py`, `adam_visit_q.py`, `adam_visit_e1b.py`, `adam_visit_b.py`.
- Scripts: `check_tas.py` (rule 1a), `explore.py` (design runs on seeds below 10) with its variant lists
  `v1.txt` to `v12.txt`, `final_table.py` (Section 4.1), `ladder_table.py` (4.2), `landscape.py` (4.4),
  `stored.py` (stored cells of the repository). Printed outputs: folder `outputs/`.
- All runs are made in the private copy of the harness (`bash adam/tools/dev_copy.sh design_adam_sparse`). The
  commands below are given from its root, with the method files and the engine in `adam/bench/methods/` and the
  scripts in `work/`. The result cells stay in the private copy; nothing was written under `adam/results/`.

## 2. Check against plain Adam (rule 1a) — numerical

Command: `bash adam/tools/calc.sh -t 5 python3 work/check_tas.py mushrooms rcv1` (seed 3, `b = 128`, 600 updates; the
iterate after the 600th update and the gaps at the checkpoints are compared). Run on the first version of the engine,
on the final one at 20:30, and once more after the last job (21:00, output `outputs/check_tas_final.out`), same output
each time:

| dataset | setting of the switches | reference file | cfg | largest difference of the iterates | of the recorded gaps | gradients charged |
|---|---|---|---|---|---|---|
| mushrooms | `_tas.PLAIN` | `adam.py` | `lr = 0.02` | 0 (largest entry 0.652) | 0 (17 checkpoints) | 76800 both |
| mushrooms | `_tas.TABLE_ADAM` | `table_adam.py` | `(0.016, 0.75)` | 0 (largest entry 1.466) | 0 (18 checkpoints) | 84924 both |
| rcv1 | `_tas.PLAIN` | `adam.py` | `lr = 0.02` | 0 (largest entry 2.863) | 0 (7 checkpoints) | 76800 both |
| rcv1 | `_tas.TABLE_ADAM` | `table_adam.py` | `(0.016, 0.75)` | 0 (largest entry 3.986) | 0 (9 checkpoints) | 97042 both |

`_tas.PLAIN` = `{est: minibatch, order: iid, second: grad, expo: 0.5, beta1: 0.9, beta2: 0.999, bias: True,
vmax: False, eps: 1e-8, eps_rel: None, gauge: False, sched: inv}` is plain minibatch Adam with the schedule of
`adam.py`; the engine then performs the same floating-point operations in the same order, hence the exact zero.
`_tas.TABLE_ADAM` is `table_adam.py` to the last bit as well. The stored cells of `adam` and `table_adam` are
therefore the first two rungs of the ladder. Not checked: more than 600 updates; other datasets; `K > 2`.

## 3. The method, exactly

    g_t = Gbar_t + lam W_t + rho_t (1/|B_t|) sum_{i in B_t} (r_i(W_t) - T_i) x_i^T        what g_t is: changed
    m_t = beta1 m_{t-1} + (1 - beta1) g_t                      beta1 = 0.9                Adam's
    V_t = beta2 V_{t-1} + (1 - beta2) S_t                      beta2 = 0.99               what S_t is: changed
    S_t = (1/n_seen) sum_{i seen} (T_i o T_i)^T (x_i o x_i)    (o: entrywise product; K x d)
    W_{t+1} = W_t - lr * gauge( m^_t / (sqrt(V^_t) + eps_t) )  m^_t = m_t/(1 - beta1^t), V^_t = V_t/(1 - beta2^t)
    eps_t = eps_rel * sqrt(mean of V^_t over its positive entries)

- **Sampling law.** `B_t`: consecutive blocks of `prob.b` rows of a fresh permutation per pass (`core.batches`,
  order `rr`; the last block of a pass is shorter when `b` does not divide `n`).
- **Table.** `T` (`n x K`) holds the residuals `softmax(W x_i) - e_{y_i}` at the last visit of each row and is
  **zero at the start: no initial pass is charged**. `Gbar_t = T^T X / n` is updated with the table and recomputed
  from it every `core.REMEAN_PASSES = 10` passes, as `core.saga_run` does (not charged by the harness, its time is
  counted). After `g_t` is formed the rows of `B_t` are refreshed; `S_t` is read after the refresh.
- **Visit weight.** `rho_t = (n - number of rows of the running pass visited before B_t) / n`: 1 at the first batch
  of a pass, `|B|/n` at the last.
- **Second moment.** `S_t` is the per-sample second moment of the data-term gradients stored in the table, over
  the `n_seen` rows visited so far (`n_seen = n` after the first pass); it is kept up to date by the squared
  back-projection of each batch, `prob.backproject(new o new - old o old, idx, squared=True)/n`, which the harness
  does not charge ("the second half of the same gradients", README Section 1; its time is counted), and recomputed
  from the table with `Gbar`. The ridge term is not in `S_t`. This is the statistic `V = (R o R)^T (X o X)/n` of
  note T4.
- **Step.** Adam's, with bias corrections and the exponent one half; `gauge` projects the step on `1^T S = 0`
  (as `table_adam.py`; for `K = 2` it changes nothing).
- **Schedules.** `lr` constant; `beta1`, `beta2` constant. No cooldown.
- **Tuned (two).** `lr` and `eps_rel`, box of the registered shape (README Section 4) centred on `(0.4, 1)`, both
  of kind `log` with the coarse ratio 4. **Default rule:** `(lr, eps_rel) = (0.4, 1)`.
- **Constants and where they come from.** `beta1 = 0.9`: Adam's default (0.5 was tried: Section 5.5).
  `beta2 = 0.99`: three values were tried on mushrooms (Section 5.4): **adjusted on these datasets**. The centre
  `(0.4, 1)`: the first configuration that reached 1e-6 on rcv1, of the right order on mushrooms (Sections 5.1 and
  5.2): **adjusted on these datasets**. Nothing else is tunable; there is no branch on the dataset and no
  dependence on `n, d, K` beyond the formulas.
- **Charged.** `|B_t|` gradients per update (the residuals of the batch). No matrix pass, no projection, no
  Hessian product. The count that decides is therefore the passes.
- **Memory.** `n K + 4 K d` floats beyond the iterate (table, `Gbar`, `m`, `V`, the table second moment), as
  reported to the recorder: 418372 on rcv1, 312282 on realsim, 631360 on MNIST, 5283580 on news20. The `K x d`
  arrays are dense, also on sparse data (as in `core.saga_run`): there is no lazy update, so nothing has to be kept
  exact; the cost is in the seconds (Section 4.3).
- **Deterministic given the seed**: the only randomness is the permutation stream of `core.batches`. Reruns of the
  registered cell gave identical figures (mushrooms, phishing, codrna, rcv1, seismic, MNIST twice; ijcnn1 three
  times).

**Which of Adam's recurrences survive (rule 1b).** All three: a first-moment accumulator with `beta1 = 0.9`, a
second-moment accumulator with `beta2 = 0.99` that is not frozen, a step with the exponent one half and the bias
corrections. What is not Adam's: `g_t` is a table estimator, not the minibatch gradient; `S_t` is not `g_t o g_t`
but the per-sample second moment of the table (so `V` does not vanish with the gradient and the direction
`m^/(sqrt(V^) + eps)` does: the method needs no cooldown and is, near the minimizer, a SAGA-type step
preconditioned by the root of an empirical Fisher diagonal, with momentum); epsilon follows a rule; the step is
projected on the gauge subspace. Where the tuner selects a large `eps_rel` (16 on phishing) the preconditioner is
nearly a scalar, `lr / (eps_rel * root mean second moment)`: the second moment then acts as a common scale that
grows the step as the residuals shrink, not as a per-coordinate metric. It should be called "Adam fed by a
visit-weighted table, with the table's second moment", not "Adam".

### 3.1 Why the visit weights (derived)

Under reshuffling the batch `B` is drawn among the rows `U` not yet visited in the running pass (`u = |U|/n`), not
among all rows. Let `V` be the rows already visited in this pass. The exact gradient is

    grad F(W) = Gbar + lam W + u * mean_U(grad_i(W) - T_i) + (1 - u) * mean_V(grad_i(W) - T_i),

and `E[(1/|B|) sum_B (grad_i(W) - T_i) | past] = mean_U(grad_i(W) - T_i)`. The plain SAGA estimator applies this
correction with weight 1 instead of `u`; its conditional bias is

    (1 - u) [ mean_U(grad_i(W) - T_i) - mean_V(grad_i(W) - T_i) ],

the difference between the staleness of the entries of the previous pass and of the entries refreshed in this one.
It grows along the pass and points back towards the previous iterates. With the weight `u` the first term is exact
in expectation, the conditional bias is `-(1 - u) mean_V(grad_i(W) - T_i)` (only entries refreshed during the
running pass), and the variance of the correction is multiplied by `u^2`. With a zero table the same formula gives,
in the first pass, `g = Gbar + lam W + u * (minibatch gradient of the data term)`: the minibatch gradient at the
first batch, as plain Adam, and the table mean at the last, as SAG. The weight-1 convention with a zero table
(SketchySAGA's Algorithm 4 as implemented in `sketchysaga_ssn.py`) has conditional mean `(1 - u) mean_V(T) +
mean_U(grad_i(W))`, up to about twice the gradient at the end of the first pass. Status: derived (two lines of
algebra from the definitions). **Nothing is proved about convergence**: the estimator stays biased, by a term of
the order of the displacement of the iterate within one pass; that this bias contracts with the iterate is observed
on rcv1 and realsim at `lam = 1/n` (linear decrease to 1e-9) and is not observed on news20 (Section 5.7). The size
of the gain is numerical (Sections 4.2 and 5.2); a power of the weight other than 1 is worse on codrna (Section
5.6). With independent batches the plain estimator is unbiased and the weights are not defined.

Prior art: **not established.** One web search (20:32) and the arXiv abstract page of Ying, Yuan and Sayed,
"Variance-Reduced Stochastic Learning under Random Reshuffling", arXiv:1708.01383v3 (abstract page opened; the
body was **not read**): the abstract states a linear-convergence guarantee for SAGA under random reshuffling and a
new method, AVRG. I do not know whether a weight of this kind is in that paper or in later work: open. The weights
interpolate between SAGA (`rho = 1`) and SAG (`rho = |B|/n`).

### 3.2 What would change on dense data, for the designers of the dense methods

- **Nothing in the estimator**: the visit weights, the zero table and the permutation use only the residuals and
  the back-projection of the batch, in any dimension. On the dense datasets this part alone (rung `tas_fi` against
  `adam_visit`: same second moment, same box) moves the table-fed Adam from 10 to 4.0 passes on ijcnn1, 11 to 4.5
  on codrna, 15 to 5.0 on seismic, 10 to 5.5 on connect4 (Section 4.2). The note of the agent diag_oracle finds
  that the metric alone cannot bring a table method below about 12 passes on such datasets (its finding 5, read
  at 20:47); the estimator is the other lever.
- **The second moment is diagonal in the feature basis.** On shuttle, protein, w8a and sensorless the method does
  not reach 1e-6 (gap at 100 passes over the ten seeds: 5.4e-6 to 6.9e-6 on w8a, 1.7e-5 to 1.9e-5 on protein,
  2.1e-4 to 6.5e-4 on shuttle, 6.8e-4 to 2.3e-3 on sensorless) and on seismic, connect4 and phishing it reaches
  1e-6 and then crawls (gap at 100 passes: 7.8e-8 to 9.4e-8 on connect4): the tail is limited by the conditioning
  that a diagonal does not see. A dense method would keep `g_t` and `m_t` and change the basis in which `V` enters
  the step (a whitened or low-rank-plus-diagonal basis, as `table_adam_white.py` or the engine `_wcs.py`, charged
  in matrix passes). The table statistic `S_t` cannot be rotated for free: the per-sample second moment in another
  basis needs the projected rows (`prob.project`, `n r/(2K)` gradients per refresh), so in a rotated basis `S_t`
  has to be the square of the rotated estimator, a Kronecker form (class-side second moment of the table times a
  feature-side covariance), or the diagonal kept in the feature basis and followed by a fixed feature-side metric.
  I did not run any of these.
- **Not to take as it is: the common scale.** The relative epsilon makes the step grow as the residuals shrink;
  this is what leaves the target on mushrooms (Section 5.4). A method with a curvature metric has the right scale
  from the metric and does not need it.
- **On sparse data none of the dense metrics can run** (`weighted_gram` refuses), and a low-rank part would be
  charged through `gram_matvec`/`hess_vec_residuals` as `sketchysaga_nys.py` is. I did not need it on rcv1 and
  realsim at `lam = 1/n`: the diagonal method is 2.5 passes below `sketchysaga_nys` on both. At `lam = 1e-2/n` and
  on news20 a diagonal is not enough (Sections 4.5 and 5.7); a low-rank part there is not run.

## 4. Results of the registered procedure

All cells of this section were produced by the final engine and the final method file (final sweep, 20:25 to 20:50:
`python3 adam/bench/drive.py submit --stage A --methods adam_visit,tas_fi,tas_fr,tas_fr0,tas_vfull --only DATASETS`;
MNIST: `adam_visit` only). The figures of `adam_visit` are identical to those of the earlier sweeps of the same
file. `python3 adam/bench/drive.py plan --stage A --methods adam_visit,tas_fi,tas_fr,tas_fr0,tas_vfull` (21:12)
reports no missing cell on the twelve datasets from mushrooms to realsim, that is, every result carries a stamp
that matches the present method file and engine; missing: news20 (five files) and MNIST for the four ladder files.
No job of mine was left running and no local process (checked at 21:10).

### 4.1 The table printed by `dev_score.py` for the final file

`python3 adam/tools/dev_score.py --methods adam_visit` (output kept in `outputs/score_final.txt`):

    targets read from the stored results of the repository, lam main; development results (A4.2)
    
    == adam_visit (tuned track, passes + matrix passes to 1e-6, median of ten seeds)
      mushrooms   target 18.5 (saga_muon)             method 17.5 [17, 18] 8/10           (passes 17, matrix 0, loop s 0.129)  better: YES | with study baselines 16 (saga_muon_rr): no | 1e-9: not reached 0/10 against 42 (lbfgs): no | default track: not reached | {'lr': 0.2, 'eps_rel': 1.0}
      phishing    target 17.01 (sketchysaga_ssn)      method 12 [7.509, 20] 10/10         (passes 14, matrix 0, loop s 0.09998)  better: YES | with study baselines 17 (cov32_srg): yes | 1e-9: not reached 0/10 against 29.01 (sketchysaga_ssn): no | default track: 23 | {'lr': 3.8054627680087076, 'eps_rel': 16.0}
      codrna      target 4.501 (sketchysaga_nys)      method 4.501 [4.501, 5.501] 10/10   (passes 4.501, matrix 0, loop s 0.265)  better: no  | with study baselines 4.501 (sketchysaga_nys): no | 1e-9: 7 10/10 against 7.502 (sketchysaga_ssn): yes | default track: 26 | {'lr': 5.3817370576237735, 'eps_rel': 1.5874010519681994}
      shuttle     target 75 (nus_saga)                method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines 28.5 (cov32_nus_m2): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'lr': 0.23784142300054423, 'eps_rel': 1.0}
      ijcnn1      target 5.502 (sketchysaga_ssn)      method 4 [3.502, 4.502] 10/10       (passes 4, matrix 0, loop s 0.1358)  better: YES | with study baselines 5.502 (sketchysaga_ssn): yes | 1e-9: 6 10/10 against 10 (sketchysaga_ssn): yes | default track: 4.502 | {'lr': 0.6727171322029717, 'eps_rel': 1.5874010519681994}
      protein     target 47 (cov_saga)                method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines 47 (cov_saga): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'lr': 0.6727171322029717, 'eps_rel': 0.6299605249474366}
      w8a         target 98.5 (table_adam)            method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines 98.5 (table_adam): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'lr': 0.014865088937534014, 'eps_rel': 0.15749013123685915} EDGE of the box
      seismic     target 10 (sketchysaga_ssn)         method 5 [5, 5.5] 10/10             (passes 5, matrix 0, loop s 0.2529)  better: YES | with study baselines 10 (sketchysaga_ssn): yes | 1e-9: not reached 1/10 against 16 (sketchysaga_ssn): no | default track: 23 | {'lr': 0.6727171322029717, 'eps_rel': 0.25}
      connect4    target 10 (cov_saga)                method 5.5 [5, 5.5] 10/10           (passes 5.5, matrix 0, loop s 0.3017)  better: YES | with study baselines 9 (cov32_srg): yes | 1e-9: not reached 0/10 against 15.5 (cov_saga): no | default track: not reached | {'lr': 0.04204482076268573, 'eps_rel': 1.0}
      sensorless  target none reaches                 method not reached 0/10             (passes -, matrix 0, loop s -)  better: no  | with study baselines - (None): no | 1e-9: not reached 0/10 against - (None): no | default track: not reached | {'lr': 0.08408964152537146, 'eps_rel': 0.39685026299204984}
      rcv1        target 9.003 (sketchysaga_nys)      method 6.506 [6.506, 6.506] 10/10   (passes 6.506, matrix 0, loop s 5.276)  better: YES | with study baselines 9.003 (sketchysaga_nys): yes | 1e-9: 10 10/10 against 14 (sketchysaga_nys): yes | default track: 6.506 | {'lr': 0.47568284600108846, 'eps_rel': 2.5198420997897464}
      realsim     target 8 (sketchysaga_nys)          method 5.501 [5.501, 5.501] 10/10   (passes 5.501, matrix 0, loop s 3.293)  better: YES | with study baselines 8 (sketchysaga_nys): yes | 1e-9: 11 10/10 against 13.03 (sketchysaga_nys): yes | default track: 6 | {'lr': 0.2, 'eps_rel': 0.0625}
      news20      target INCOMPLETE (17 published cells lack) method: not run
      mnist       target 14 (sketchysaga_ssn)         method 12.5 [12, 13] 10/10          (passes 13, matrix 0, loop s 4.017)  better: YES | with study baselines 14 (sketchysaga_ssn): yes | 1e-9: 22 10/10 against 22.5 (sketchysaga_ssn): yes | default track: 12 | {'lr': 0.6727171322029717, 'eps_rel': 2.5198420997897464}
      BETTER THAN THE BEST PUBLISHED METHOD ON 8 OF 14 DATASETS (13 run; goal at lam main: at least 8 of 14). Against published and study baselines together: 7. At 1e-9: 5. Default track against the tuned published best: 4.

How to read it: "method a [b, c] k/10" is the median, the smallest and the largest of passes + matrix passes over
the ten seeds, a failure counted as infinite, and the number of seeds that reach; the bracket "(passes x" is the
upper median of the passes over the reaching seeds (another convention, hence 14 next to 12 on phishing). A figure
such as 6.506 is the checkpoint 6.5 (a pass is not a whole number of batches). The target is the stored median of
the passes of the best published method, **its matrix passes not added** (the header of `dev_score.py`): this
asymmetry is against the candidate (with them `sketchysaga_ssn` is at 17.3 on phishing, 10.2 on seismic, 19.2 on
MNIST; `python3 work/stored.py sketchysaga_ssn`).

The same cells with the seeds below the target, the seeds that leave it afterwards (a later checkpoint above
1e-5), and the loop seconds of both sides (`python3 work/final_table.py adam_visit`):

| dataset | target (best published) | its loop s | method: median [min, max] | reach | seeds below target | leave after | loop s | passes to 1e-9 (reach) | default track | selected (lr, eps_rel) |
|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 18.5 (saga_muon) | 0.0897 | **17.5 [17, 18]** | 8/10 | 8/10 | 8 | 0.129 | not reached (0/10) | not reached (1/10) | (0.2, 1) |
| phishing | 17.01 (sketchysaga_ssn) | 0.0791 | **12 [7.509, 20]** | 10/10 | 8/10 | 0 | 0.09998 | not reached (0/10) | 23 (10/10) | (3.81, 16) |
| codrna | 4.501 (sketchysaga_nys) | 0.067 | 4.501 [4.501, 5.501] | 10/10 | 0/10 | 0 | 0.265 | 7 (10/10) | 26 (10/10) | (5.38, 1.59) |
| shuttle | 75 (nus_saga) | 1.57 | not reached | 0/10 | 0/10 | 0 | - | not reached (0/10) | not reached (0/10) | (0.238, 1) |
| ijcnn1 | 5.502 (sketchysaga_ssn) | 0.0697 | **4 [3.502, 4.502]** | 10/10 | 10/10 | 0 | 0.1358 | 6 (10/10) | 4.502 (10/10) | (0.673, 1.59) |
| protein | 47 (cov_saga) | 2 | not reached | 0/10 | 0/10 | 0 | - | not reached (0/10) | not reached (0/10) | (0.673, 0.63) |
| w8a | 98.5 (table_adam) | 12.6 | not reached | 0/10 | 0/10 | 0 | - | not reached (0/10) | not reached (0/10) | (0.0149, 0.157) |
| seismic | 10 (sketchysaga_ssn) | 0.391 | **5 [5, 5.5]** | 10/10 | 10/10 | 0 | 0.2529 | not reached (1/10) | 23 (10/10) | (0.673, 0.25) |
| connect4 | 10 (cov_saga) | 0.659 | **5.5 [5, 5.5]** | 10/10 | 10/10 | 0 | 0.3017 | not reached (0/10) | not reached (0/10) | (0.042, 1) |
| sensorless | none reaches | - | not reached | 0/10 | 0/10 | 0 | - | not reached (0/10) | not reached (0/10) | (0.0841, 0.397) |
| rcv1 | 9.003 (sketchysaga_nys) | 6.59 | **6.506 [6.506, 6.506]** | 10/10 | 10/10 | 0 | 5.276 | 10 (10/10) | 6.506 (10/10) | (0.476, 2.52) |
| realsim | 8 (sketchysaga_nys) | 13.6 | **5.501 [5.501, 5.501]** | 10/10 | 10/10 | 0 | 3.293 | 11 (10/10) | 6 (10/10) | (0.2, 0.0625) |
| news20 | incomplete | - | not run | | | | | | | |
| mnist | 14 (sketchysaga_ssn) | 116 | **12.5 [12, 13]** | 10/10 | 10/10 | 0 | 4.017 | 22 (10/10) | 12 (10/10) | (0.673, 2.52) |

Better than the best published method on 8 of 14 datasets (the same count as `dev_score.py`).

Per seed (seeds 10 to 19), passes to 1e-6: mushrooms `adam_visit` 17, -, 18, 17, -, 17, 18, 17, 18, 17 against
`saga_muon` 28, 17, 18, 27, 18, 30, 18, 24, 19, 17 (ten of ten); codrna `adam_visit` six seeds at 4.5, three at
5.0, one at 5.5 against `sketchysaga_nys` one at 3.5, eight at 4.5, one at 5.0 (the two medians are the same
checkpoint; `dev_score.py` prints "no"); phishing `adam_visit` 14, 7.5, 10, 10, 20, 9, 15, 14, 18, 10.

### 4.2 The ablation ladder from plain Adam (ten-seed medians, passes to 1e-6; `k/10` when fewer than ten reach)

`python3 work/ladder_table.py`. `adam` and `table_adam`: stored cells of the repository (their own boxes). The four
`tas_*` files and `adam_visit` share the engine, the second moment (`fisher`), the betas (0.9, 0.99), the relative
epsilon, the constant step and the box centred on `(0.4, 1)`; they differ by one switch at a time.

| rung | file | what changes |
|---|---|---|
| 0 | `adam` | plain minibatch Adam, `lr/(1 + t b/n)` |
| 1 | `table_adam` | `g_t`: SAGA table (full first pass, independent batches); betas (0.7, 0.7), `eps = 0`, cooldown `q` tuned |
| 2 | `tas_fi` | `S_t`: second moment of the table; betas (0.9, 0.99); relative epsilon; constant step |
| 3 | `tas_fr` | batches: a fresh permutation per pass |
| 4 | `tas_fr0` | table zero at the start, no initial pass |
| 5 | `adam_visit` | visit weights on the correction |
| 5' | `tas_vfull` | rung 5 with the full first pass put back (removal of rung 4) |

| dataset | adam | table_adam | tas_fi | tas_fr | tas_fr0 | adam_visit | tas_vfull |
|---|---|---|---|---|---|---|---|
| mushrooms | - (0/10) | 26.51 | 34.5 | 35 | 33 | 17.5 (8/10) | 18.5 (6/10) |
| phishing | - (0/10) | 56.01 | 19 | 21 | 14 | 12 | 12 |
| codrna | - (0/10) | 12.5 | 11 | 11 | 6.75 | 4.501 | 5.501 |
| shuttle | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) |
| ijcnn1 | - (0/10) | 10 | 10 | 11 | 4.502 | 4 | 5 |
| protein | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) |
| w8a | - (0/10) | 98.5 (6/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) |
| seismic | - (0/10) | 63.5 | 15 | 14 | 9 | 5 | 6.5 |
| connect4 | - (0/10) | 18.5 | 10 | 11 | 9 | 5.5 | 6 |
| sensorless | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) | - (0/10) |
| rcv1 | - (0/10) | 15 | 14 | 10 | 10 | 6.506 | 7 |
| realsim | - (0/10) | 15 | 14 | 11 | 7.501 | 5.501 | 6.501 |
| mnist | - (0/10) | 22 | not run | not run | not run | 12.5 | not run |

Reading (numerical; each cell is one registered tune, and a difference of half a pass is the resolution of the
checkpoints):
- Rung 0 (plain Adam, stored cells): does not reach 1e-6 on any dataset.
- Rung 1 to 2 (second moment of the table, constant step instead of a sign-like step with a cooldown): about equal
  on the sparse pair (15 to 14) and ijcnn1, a large gain on phishing (56 to 19), seismic (63.5 to 15) and connect4
  (18.5 to 10), a loss on mushrooms (26.5 to 34.5) and w8a (98.5 with 6/10 to not reached). Not a uniform gain.
- Rung 2 to 3 (reshuffling): a gain on sparse data only (rcv1 14 to 10, realsim 14 to 11); within one pass
  elsewhere, slightly worse on four dense datasets.
- Rung 3 to 4 (zero table): a gain on seven of the eight datasets that reach, more than the pass saved on codrna
  (11 to 6.75), ijcnn1 (11 to 4.5), phishing (21 to 14), seismic (14 to 9), realsim (11 to 7.5); none on rcv1.
- Rung 4 to 5 (visit weights): a gain on all eight (mushrooms 33 to 17.5 with two seeds lost, phishing 14 to 12,
  codrna 6.75 to 4.5, ijcnn1 4.5 to 4.0, seismic 9 to 5, connect4 9 to 5.5, rcv1 10 to 6.5, realsim 7.5 to 5.5).
- Rung 5': with the visit weights the zero table is worth 0.5 to 1.5 passes (rcv1 7.0 against 6.5, realsim 6.5
  against 5.5, codrna 5.5 against 4.5); on mushrooms the full table loses two more seeds (6/10).
- Counts printed by `dev_score.py` (`outputs/score_ladder.txt`): `tas_fi` 0, `tas_fr` 0, `tas_fr0` 5 (phishing,
  ijcnn1, seismic, connect4, realsim), `tas_vfull` 7 (one of them, mushrooms, is 18.5 against a target stored as
  18.5047 with 6/10 seeds: an artefact of the checkpoint positions, not a win), `adam_visit` 8.

The first ladder, through the sign-like step of `table_adam`, is in Section 5.3.

### 4.3 Seconds (indicative only)

Loop seconds to 1e-6 (median over the reaching seeds, measured inside the tuning pools on different nodes: not
protocol timings), the best published method then `adam_visit`: mushrooms 0.090 / 0.129; phishing 0.079 / 0.100;
ijcnn1 0.070 / 0.136; seismic 0.39 / 0.25; connect4 0.66 / 0.30; rcv1 6.6 / 5.3; realsim 13.6 / 3.3; MNIST 116 /
4.0. So the candidate is slower on the three small dense datasets that it wins and faster on the five others. The
same cell of realsim measured 10.6 s in an earlier sweep on another node (identical passes): the seconds are
node-dependent by a factor of three and I draw nothing from them beyond the order of magnitude. Protocol timing
(`run.py time`) was not run.

### 4.4 Tuning landscape of the final file (`python3 work/landscape.py adam_visit`)

| dataset | configurations tried | reaching 1e-6 | selected | tuning score | at the edge | wall s of the cell |
|---|---|---|---|---|---|---|
| mushrooms | 24 | 13 | lr 0.2, eps_rel 1 | [0, 17.5, 16.897] | {'lr': False, 'eps_rel': False} | 3.9 |
| phishing | 28 | 17 | lr 3.81, eps_rel 16 | [0, 9.0, 8.38912] | {'lr': False, 'eps_rel': False} | 7.7 |
| codrna | 30 | 22 | lr 5.38, eps_rel 1.59 | [0, 4.00095, 3.75479] | {'lr': False, 'eps_rel': False} | 16.4 |
| shuttle | 24 | 0 | lr 0.238, eps_rel 1 | [1, 0.000253039, 0.0] | {'lr': False, 'eps_rel': False} | 29.4 |
| ijcnn1 | 24 | 24 | lr 0.673, eps_rel 1.59 | [0, 4.0, 3.68616] | {'lr': False, 'eps_rel': False} | 2.8 |
| protein | 24 | 0 | lr 0.673, eps_rel 0.63 | [1, 1.80405e-05, 0.0] | {'lr': False, 'eps_rel': False} | 59.6 |
| w8a | 34 | 0 | lr 0.0149, eps_rel 0.157 | [1, 5.46791e-06, 0.0] | {'lr': False, 'eps_rel': True} | 62.8 |
| seismic | 28 | 24 | lr 0.673, eps_rel 0.25 | [0, 5.0, 4.83997] | {'lr': False, 'eps_rel': False} | 24.6 |
| connect4 | 30 | 21 | lr 0.042, eps_rel 1 | [0, 5.0002, 4.81604] | {'lr': False, 'eps_rel': False} | 29.4 |
| sensorless | 34 | 0 | lr 0.0841, eps_rel 0.397 | [1, 0.00142243, 0.0] | {'lr': False, 'eps_rel': False} | 45.3 |
| rcv1 | 28 | 25 | lr 0.476, eps_rel 2.52 | [0, 6.50588, 6.17751] | {'lr': False, 'eps_rel': False} | 120.3 |
| realsim | 28 | 25 | lr 0.2, eps_rel 0.0625 | [0, 5.50096, 5.47233] | {'lr': False, 'eps_rel': False} | 87.0 |
| news20 | not run | | | | | |
| mnist | 28 | 19 | lr 0.673, eps_rel 2.52 | [0, 12.5, 11.9129] | {'lr': False, 'eps_rel': False} | 150.3 |

The tuning score is the tuner's triple (0 when the target is reached, then the passes on the two tuning seeds and
a tie-breaker; where the target is not reached, the final gap). On rcv1 and realsim 25 of the 28 configurations
tried reach 1e-6 (seven of them at 6.5 passes on rcv1); on ijcnn1 all 24. On mushrooms 13 of 24 and on phishing 17
of 28. The selection is at the edge of the tried values on w8a only (where the method fails). Tuning score against
reporting median: phishing 9.0 against 12, mushrooms 17.5 against 17.5, codrna 4.0 against 4.5.

### 4.5 Stage B (`lam = 1e-2/n`), final file only

`python3 adam/bench/drive.py submit --stage B --methods adam_visit --only mushrooms,phishing,codrna,ijcnn1,seismic`
(and `--only rcv1 --cores 16`), then `python3 adam/tools/dev_score.py --lam ill --methods adam_visit` and
`python3 work/final_table.py adam_visit ill`. Ten-seed medians, development results:

| dataset | target (best published) | its loop s | method: median [min, max] | reach | seeds below target | leave after | loop s | passes to 1e-9 (reach) | default track | selected (lr, eps_rel) |
|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 20 (lbfgs) | 0.669 | 25 [25, 26] | 10/10 | 0/10 | 10 | 0.2023 | not reached (0/10) | 25 (10/10) | (0.476, 2.52) |
| phishing | 20 (table_adam) | 0.138 | 21.5 [11, 80] | 10/10 | 5/10 | 0 | 0.3454 | not reached (0/10) | not reached (0/10) | (0.8, 1) |
| codrna | 4.501 (sketchysaga_nys) | 0.109 | 4.501 [4.501, 5.501] | 10/10 | 0/10 | 0 | 0.1815 | 7 (10/10) | 29 (10/10) | (5.38, 1.59) |
| ijcnn1 | 5.502 (sketchysaga_ssn) | 0.114 | **4 [3.502, 4.502]** | 10/10 | 10/10 | 0 | 0.1382 | 6 (10/10) | 4.502 (10/10) | (0.673, 1.59) |
| seismic | 11 (sketchysaga_ssn) | 0.467 | **5 [5, 5.5]** | 10/10 | 10/10 | 0 | 0.3564 | not reached (4/10) | 27 (10/10) | (0.8, 0.25) |
| rcv1 | incomplete (L-BFGS 48, the only stored cell that reaches) | 3.4 (L-BFGS) | 98 [98, 98] | 7/10 | no target | 0 | 58.76 | not reached (0/10) | not reached (0/10) | (0.8, 16) |

- Better on ijcnn1 and seismic; a tie on codrna; **not better on mushrooms (25 against L-BFGS 20; leaves on the ten
  seeds) and phishing (21.5 against `table_adam` 20; range 11 to 80, tuning score 9.5)**. So two of the three wins
  on the small dense datasets at `lam = 1/n` do not hold at `lam = 1e-2/n`.
- **rcv1 at `lam = 1e-2/n`: 98 passes, 7 seeds of 10** (selected `(0.8, 16)`, the only one of the 28 tuning
  configurations that reaches 1e-6; 1e-3 after 22 passes, ten seeds; 1e-9 not reached; default rule: 1e-3 after 17
  passes, 1e-6 not reached). The target is incomplete there (12 published cells lack); of the eight stored cells
  (`adam`, `adamsaga`, `lbfgs`, `lsvrg` and four `lkatyusha` forms) only L-BFGS reaches: 48 passes, ten seeds
  (`python3 work/stored.py adam,adamsaga,lbfgs,lkatyusha,lkatyusha_mu,lkatyusha_sr1,lkatyusha_sr,lsvrg ill`). The curve of seed 10 is a slow
  linear decrease (1.0e-3 at 22 passes, 7.5e-5 at 40, 2.3e-5 at 53). **The gain on rcv1 at `lam = 1/n` does not
  carry over**: at the weaker ridge the method is slower than L-BFGS on sparse data.
- realsim, connect4, MNIST and the four failing datasets: not run at stage B.

### 4.6 The count, both ways

- By the registered procedure (`dev_score.py`, A4.3): **8 of 14** (13 run): mushrooms, phishing, ijcnn1, seismic,
  connect4, rcv1, realsim, MNIST. Not better: codrna (tie), shuttle, protein, w8a, sensorless (not reached);
  news20 has no target (published cells lack) and no registered cell.
- Robust part of the count, in my reading: the six datasets where ten seeds of ten are below the target (ijcnn1,
  seismic, connect4, rcv1, realsim, MNIST). phishing has 8 seeds of 10 below the target; mushrooms has 8 of 10 and
  does not stay below.
- With the exact Newton method added under A4.6 by the agent diag_winners (`paper/adam/notes/v2_diag_winners.md`,
  finding 1 and the table of its Section 1, read at 20:55; **its figures, not re-run by me**): counted by passes
  plus matrix passes (A5.3) it changes the targets of protein (33) and w8a (25) only, where `adam_visit` fails
  anyway: the count stays 8. Read by its passes alone (the harsher reading that A5.3 asks to print) it is at 11 on
  mushrooms, 10 on phishing, 9 on seismic, 5 on connect4, 7 on codrna and ijcnn1: `adam_visit` (17.5, 12, 5.0,
  5.5, 4.5, 4.0) would then lose mushrooms, phishing and connect4, and the count would be **5 of 14** (MNIST: that
  agent's Newton job was still running; if its passes were below 12.5 the harsher count would be 4).

## 5. Log of the variants tried (every variant, including those that failed)

All figures: passes (plus matrix passes, always 0 here) to the relative gap 1e-6, `b = 128`, `lam = 1/n`, scaled
track. "local": `bash adam/tools/calc.sh -t T python3 work/explore.py DATASET --seeds ... < work/vN.txt` on seeds
below 10 (one run per seed, written `a/b`; `-`: not reached within the budget of the scan), "sweep": ten-seed median
of the registered procedure through `python3 adam/bench/drive.py submit --stage A --methods ... --only ...`, read by
`python3 adam/tools/dev_score.py --methods ...`.

### 5.1 First local scans (19:45 to 19:55)

- `v1.txt`, rcv1, seeds 0/1, sign-like family of `table_adam`: independent batches `(0.027, 0.7)`: 14/15;
  reshuffled: 13/12; reshuffled with `q` 0.6 or 0.5 at the same `lr`: frozen at 4e-4 and 3e-3 (the scan was stopped
  there: one run took 15 to 35 s on the shared machine).
- `v2.txt`, mushrooms, seeds 0/1, same family, `(lr, q)` on a 3 x 2 grid: independent batches 26/- at best;
  reshuffled 24/19 and 22/19; zero table 22/22; visit weights 24/28 and 18/-. Noisy: with a sign-like step the
  cooldown decides.
- `v3.txt`, mushrooms, seeds 0/1, visit weights + zero table + reshuffling, second moment read off the table,
  constant step: `fisher`, `eps = 0`, betas (0.7, 0.7): diverges at every `lr` tried (0.1 to 25); betas
  (0.9, 0.99): 19 on one seed at `lr = 0.1`; `beta1 = 0`: 21/19; relative damping `eps_rel = 0.1`: 20/19;
  `curv` (Gauss-Newton diagonal of the table) with exponent 1: 28/27 at `lr = 0.01`; `curv` with exponent 1/2:
  23/15 at `lr = 0.64`; `batch` (per-sample second moment of the batch): -/17.
- `v4.txt`, rcv1, seed 0 only: `fisher`, `eps = 0`: diverges (three `lr`); `fisher`, `eps_rel = 0.3`,
  `lr = 0.4`: **6.5**; `eps_rel = 3`: 7.0 (`lr = 0.4`), 8.0 (`lr = 1.6`); `curv`, exponent 1/2: 7.5 (`lr = 0.6`
  and 2.4); `curv`, exponent 1, `lr = 0.01`: 6.5. (Target on rcv1: 9.0; `table_adam`: 15.)

### 5.2 What each ingredient gives on rcv1 (local, seeds 0/1, `v5.txt`, output `outputs/v5.out`)

Second moment `fisher`, betas (0.9, 0.99), `eps_rel = 1`, `lr = 0.4` (`lr = 0.8` in brackets):

| estimator | table at the start | order | passes to 1e-6, seeds 0/1 |
|---|---|---|---|
| SAGA | full pass at `W_0` | independent | 15.0/15.0 (-/-) |
| SAGA | zero | independent | 15.0/14.0 (-/-) |
| SAGA | full pass at `W_0` | reshuffled | 12.0/12.0 (-/-) |
| SAGA | zero | reshuffled | 11.0/11.0 (-/-) |
| visit weights | full pass at `W_0` | reshuffled | 7.5/7.0 (8.0/8.0) |
| visit weights | zero | reshuffled | **6.5/6.5** (7.0/7.0) |
| visit weights, `beta1 = 0` (no first moment: outside the round) | zero | reshuffled | 6.0/6.0 (7.0/7.0) |

The curves show the mechanism of Section 3.1 (numerical, two seeds, one configuration): with the plain SAGA
estimator under reshuffling the gap falls during the first half of each pass and stalls or rises during the second
half (seed 0: 4.8e-3 at 2.5 passes, 4.5e-3 at 3.0, 1.5e-3 at 3.5, 1.7e-3 at 4.0); with the visit weights it falls
by a factor 7 to 9 per pass without steps (6.6e-3 at 2, 7.9e-4 at 3, 9.3e-5 at 4, 1.2e-5 at 5, 1.7e-6 at 6). The
same staircase is in the stored curves of `saga_muon_rr` on rcv1 and realsim.

Other local ablations on rcv1 (`v10.txt`, seeds 0/1, visit weights, zero table, `lr = 0.4`, absolute eps of
Section 5.4 with `eps_rel = 0.3`; output `outputs/v10.out`): `beta1` 0.5 / 0.9 / 0.95: 6.0/6.0, 6.5/6.5, 7.5/7.5
(the first moment does not help on rcv1; it does on mushrooms and phishing, Section 5.5); `beta2` 0.9 / 0.99 /
0.999: 6.5/6.5 each; `batch` instead of `fisher`: 6.5/6.5 (the cheaper statistic does as well here); `curv` with
exponent 1/2: 14/14 at `lr = 0.4`, 7.5/7.5 at `lr = 0.8`; `grad` (Adam's own `g o g`) with the same eps: 11/10 at
`lr = 0.05`, not reached at `lr = 0.2`.

### 5.3 First sweep (19:54): the provisional candidate and the sign-like ladder

`adam_visit` as in Section 3 (the file was later given its final docstring and explicit switches: same arithmetic,
same figures in every rerun). `tas_rr`: `table_adam` with reshuffling; `tas_rr0`: plus the zero table (plain SAGA
estimator); `tas_v`: plus the visit weights. These three keep the sign-like step of `table_adam` (betas
(0.7, 0.7), `eps = 0`, `S_t = g_t o g_t`) and its box `(lr, q)`. Ten-seed medians (`k/10` when below 10; first
version of the engine; the rcv1 and realsim jobs were cancelled by me after `tas_rr0` to free the job slots;
output `outputs/score_sweep1.txt`):

| dataset | target | `table_adam` (stored) | `tas_rr` | `tas_rr0` | `tas_v` | `adam_visit` |
|---|---|---|---|---|---|---|
| mushrooms | 18.5 | 26.5 | 19 | 16 | 20 | 17.5 (8/10) |
| phishing | 17.0 | 56.0 | 64.5 | 66 | 43 | 12 |
| codrna | 4.5 | 12.5 | 12 | 7.25 | 9 (9/10) | 4.5 |
| ijcnn1 | 5.5 | 10.0 | 10 | 4.5 | 4.5 | 4.0 |
| rcv1 | 9.0 | 15.0 | 12 | 7.5 | not run | 6.5 |
| realsim | 8.0 | 15.0 | 11 | 7.0 | not run | 5.5 |

So the sign-like table Adam with a permutation and a zero table (`tas_rr0`, no visit weights, tuned `(lr, q)` in
the registered cooldown box) is already below the targets on rcv1 (7.5 against 9.0), realsim (7.0 against 8.0),
mushrooms and ijcnn1; it loses phishing (66) and codrna, and its selected `q` is at the edge of the box on codrna
and ijcnn1 (0.52 and 0.24). With a sign-like step the visit weights do not help uniformly (`tas_v`: better on
phishing, worse on mushrooms and codrna): the cooldown sets the rate, not the estimator. These three files were
not re-run with the final engine (the later edits added switches and left their arithmetic as it was; the check of
Section 2 covers the `TABLE_ADAM` setting, not these three files).

### 5.4 The step grows as the second moment shrinks: instability on mushrooms, and four attempts to stop it

The selected configuration on mushrooms reaches 1e-6 on 8 of 10 seeds and **leaves it on all 8** (after the
target the gap comes back to between 3.5e-4 and 3e-3 on every one of them; at 100 passes it is between 3.2e-6 and
9.4e-5 on the ten seeds; the two seeds that fail come down to 1.3e-6 and 1.4e-6). Mechanism (heuristic): near the
minimizer the residuals of the well-classified rows shrink, so the table second moment and `eps_t` shrink and the
step `lr / (sqrt(V) + eps_t)` grows without limit, while the curvature of the hardest rows does not shrink; the
minibatch part of the estimator is then amplified beyond stability, the gap rises, the residuals and `V` grow back.

- **`vmax` (the device of AMSGrad: the largest `V^` so far), refuted.** mushrooms, seeds 0 to 3, `v6.txt`: no `lr`
  in {0.1, 0.2, 0.4, 0.8} reaches 1e-6 within 60 passes (gaps 4e-5 to 3e-4), with `eps_rel` 0.25, 1 or 4 and with
  `beta1` 0.5 or 0.9, against 17 to 18 passes without it (`lr = 0.2`). The growth of the step is what makes the
  method fast on this dataset; a frozen preconditioner loses it. So `V` must not be frozen here.
- **`beta2`** (`v7.txt`, mushrooms, seeds 0 to 2, 50 passes without stopping): 0.999: 1e-6 not reached (best gap
  2e-6 to 5e-6); 0.9: unstable (reached once, at 42 passes); 0.99: 17 to 18 passes, then leaves. `beta1 = 0.5`
  instead of 0.9: 16 to 17 passes, leaves as well.
- **A fixed slow cooldown `q = 0.95` per pass** (same file): `lr = 0.3`: 20/19/19 passes and the gap keeps falling
  (1.1e-10 to 1.6e-10 at 50 passes); `q = 0.9`: 25 at `lr = 0.4`. Stable. Sweep (`adam_visit_q`, ten-seed
  medians): mushrooms 19 (10/10, one seed leaves; 1e-9 in 30.5 passes, 10/10) but **phishing not reached (2/10)**;
  codrna 4.5, ijcnn1 3.5, seismic 5.0, connect4 5.5, the four hard dense datasets not reached. Rejected: it loses
  two datasets of the count (mushrooms at 19 is above 18.5).
- **Adam's absolute eps** (`eps = eps_rel * sqrt(mean of V^_1)`, computed at the first update and kept, so that the
  step cannot grow beyond `lr / eps`). mushrooms (`v8.txt`, seeds 0 to 2, 50 passes without stopping): monotone
  in every run; `(lr, eps_rel) = (0.4, 0.03)`: 20/22/24 passes, final gap 3e-12 to 8e-9; larger `eps_rel`: 43 or
  more, or not reached. rcv1 (`v9.txt`, seed 0): 6.5 to 7.0 for `eps_rel` from 0.03 to 1 at `lr = 0.4`. Sweep
  (`adam_visit_e1`, box centred on `(0.4, 0.1)`, ten-seed medians): mushrooms 18 (9/10, **leaves on the 9**: the
  tuner selects an `eps_rel` so small that the bound is not active), phishing 26, codrna 5, ijcnn1 4.0, seismic
  5.0, connect4 5.5, rcv1 6.0, MNIST 13.0, the four hard dense datasets not reached, realsim not run. Better on 6
  of the 13 run: rejected against the running rule (8), and it does not stop the leaving under the registered
  tuner. With `beta1 = 0.5` (`adam_visit_e1b`): mushrooms 17 [16, 90], phishing 23.5, codrna 4.5, ijcnn1 4.5, rcv1
  5.5 (the best figure seen on rcv1). (Sweeps of the variants: `outputs/score_variants.txt`.)

Conclusion (numerical): on mushrooms the method is either fast and unstable (the registered tuner picks this,
because it scores the first passage) or stable and at 19 passes or more, above the target of 18.5. **The win on
mushrooms is therefore an artefact of the first-passage criterion as much as a property of the method.** I kept
the running rule and report it. Not tried: a cap on the growth of the common scale; a second moment that is not
the Fisher one for the common scale; a cooldown as the second tuned hyperparameter with `eps_rel` fixed.

### 5.5 The first moment (sweep, ten-seed medians)

`adam_visit_b` = the final method with `beta1 = 0.5`: mushrooms not reached (2/10), phishing 30.5, codrna 4.5,
ijcnn1 4.5. So `beta1 = 0.9` is needed on mushrooms and phishing, although it costs half a pass on rcv1 (5.2).

### 5.6 Two changes of the visit weight, both without gain (local, codrna)

- `visit2` (`v11.txt`, seeds 0 to 2): `rho_t` raised by a secant guess of the dropped term (the staleness of the
  rows refreshed in this pass taken as a share `kappa` of that of the others, `kappa` from the mean iterates of
  the running and of the previous pass). At the selected configuration: 4.0/4.5/5.5 against 4.5/3.5/5.0; at
  `lr = 3.8`: 4.5/4.5/5.0 against 4.5/5.0/5.0. No gain beyond the noise. Dropped.
- `rho_pow` (`v12.txt`, seeds 0 to 3): weight `rho_t ** p`. `p = 1`: 4.5/3.5/5.0/5.0; `p = 1.5`: 5.5/5.5/6.0/5.5
  (4.5 to 5.5 at a larger `lr`); `p = 2`: 6.5/6.5/6.5/5.5; `p = 0.7`: 4.5/4.5/5.5/5.5 (4.5/4.0/4.5/5.5 at a
  smaller `lr`). The derived weight (`p = 1`) is the best of those tried.

### 5.7 news20, the third sparse dataset: single runs, nothing established

news20 (`n = 15935`, `d = 62061`, `K = 20`) has no target: 17 published cells lack, and none of the four stored
cells reaches 1e-6 (L-BFGS reaches 1e-3 after 82 passes, `saga_muon_rr` after 72 to 80; stored cells of the
repository). A registered cell costs about an hour of a node for one method (wall seconds of the stored cells:
2500 to 5700), so I made **single runs only, seed 0, one run each**
(`bash adam/tools/calc.sh -t 12 python3 adam/bench/run.py one --dataset news20 --method adam_visit --cfg CFG --seed 0
--passes P`; outputs in `outputs/news20_*.out`; 15 to 18 s per pass on the shared machine):

| `(lr, eps_rel)` | passes run | gap at 2 | at 4 | at 8 | at 10 | afterwards |
|---|---|---|---|---|---|---|
| default `(0.4, 1)` | 30 | 0.30 | 0.26 | 0.30 | 0.33 | 0.34 at 30: **stalls from the first checkpoint** |
| `(0.1, 1)` | 10 | 0.093 | 0.053 | 0.041 | 0.039 | plateau near 0.04 from 6 passes on |
| `(0.4, 16)` | 10 | 0.13 | 0.073 | 0.055 | 0.059 | plateau near 0.055 from 6 passes on |
| `(0.025, 1)` | 10 | 0.21 | 0.106 | 0.037 | 0.025 | still falling at 10 |
| `(0.025, 1)`, a second run to 30 passes | 30 | 0.21 | 0.106 | 0.037 | 0.025 | 0.014 at 14, 0.0092 at 20, 0.0070 at 25, 0.0055 at 30: the decrease slows from pass 16 on (0.0107 at 16 and at 17, about 0.007 from 21 to 28) |

Stored curves for comparison (tuned, seed 10, read from the stored cells; another seed than mine): `saga_muon_rr`
0.074 at 4.5 passes, 0.038 at 8, 0.013 at 29; L-BFGS 0.22 at 7, 0.098 at 13, 0.018 at 31.

Reading (numerical, one seed): with a constant step the gap stops at a level that falls with `lr` (0.3, 0.055, 0.04
for the three larger steps): the method does not converge linearly on news20 at the steps that make it fast elsewhere.
At the smallest step tried it is level with `saga_muon_rr` at 8 passes (0.037 against 0.038) and lower at 30 (0.0055
against 0.013 at 29 for `saga_muon_rr` and 0.018 at 31 for L-BFGS; other seed, tuned by the registered procedure), but
its decrease has nearly stopped there, while those two methods go on to 1e-3 after 72 to 82 passes: one run, which
says neither that the method is better on news20 nor that it would reach 1e-3. The default rule fails. Heuristic
explanation, not tested: the bias left by the visit weights is of the order of the displacement within one pass, and
with 20 classes and more features than rows the diagonal metric does not make that displacement contract. **The
sparse-data hypothesis is supported on rcv1 and realsim at `lam = 1/n` (two classes) and not on news20, nor on rcv1 at
`lam = 1e-2/n` (Section 4.5).** Not run on news20: the registered tune, any other seed, a cooldown, `beta1 = 0.5`.

### 5.8 Other batch sizes on rcv1 (single runs, seed 0; the benchmark and every figure above are at `b = 128`)

`bash adam/tools/calc.sh -t 3 python3 adam/bench/run.py one --dataset rcv1 --method M --cfg CFG --seed 0 --passes 25
--b B --stop-gap 1e-6` (output `outputs/rcv1_batch_sizes.out`; one run each, `eps_rel = 1`):

| `b` | `adam_visit`, default `lr = 0.4` | `adam_visit`, other steps tried | `tas_fr0` (no visit weights), `lr = 0.4` |
|---|---|---|---|
| 32 | 11.0 | `lr = 0.2`: 7.0; `lr = 0.8`: not reached in 25 (1e-3 at 5.0) | not reached in 25 (1e-3 at 15.0) |
| 128 | 6.5 (Section 5.2) | `lr = 0.8`: 7.0 | 11.0 (Section 5.2) |
| 512 | 19.0 | `lr = 0.8`: 10.0; `lr = 1.6`: 13.0 | 20.0 |

Reading (numerical, one seed, two or three steps per batch size): the best step moves with the batch size (0.2,
0.4, 0.8 for 32, 128, 512), so **the default rule `lr = 0.4` is a rule for `b = 128`**: at the two other sizes it
costs 4 and 9 passes against the best step tried. With the step re-chosen the method needs 7.0 passes at `b = 32`
and 10.0 at `b = 512` against 6.5 at `b = 128`. No target exists at these batch sizes (the stored cells are at
`b = 128`), so nothing is said about the comparison there. The visit weights help at `b = 32` (11.0 against not
reached) and hardly at `b = 512` at this untuned step (19.0 against 20.0).

## 6. Risks an attacker would raise

1. **Development data.** The 14 datasets were used for the design (Amendment 4); `beta2`, the centre of the box,
   the choice of the running epsilon rule and the choice among the five variants were made on them, partly on the
   ten-seed medians themselves (the variants B to E were compared by their registered counts). The count of 8 is
   a selection among variants scored on the same data: it is optimistic. No fresh dataset was run, sparse or dense.
2. **mushrooms is not a sound win** (Sections 4.1 and 5.4): 8/10 seeds, first passage at 17 to 18 passes, then the
   gap leaves the target on all of them and is above 1e-6 at 100 passes on the ten seeds; the best published
   method there reaches on ten seeds of ten. At `lam = 1e-2/n` the method loses mushrooms (25 against 20).
3. **phishing is a noisy win**: 12 [7.5, 20], 8 seeds of 10 below 17.0, selected `(3.81, 16)` far from the default
   `(0.4, 1)` (default: 23 passes), tuning score 9.0; lost at `lam = 1e-2/n` (21.5 [11, 80] against 20).
4. **The count is 8 by one dataset.** Without mushrooms it is 7; codrna is a tie at the same checkpoint. Under the
   harsher reading of the exact Newton method it is 5 (Section 4.6).
5. **The sparse-data claim is narrow**: two binary text datasets at `lam = 1/n`. On rcv1 at `lam = 1e-2/n` the
   method needs 98 passes (7/10) against 48 for L-BFGS; on news20 it does not work at its default and shows no
   advantage in single runs (Sections 4.5 and 5.7).
6. **What is free in the count.** The squared back-projection of each batch and the recomputation of the table
   mean and of the table second moment every 10 passes are not charged by the harness (README Section 1;
   `core.saga_run` does the same for the mean). In operations the method does about two back-projections per
   batch instead of one; this shows in the seconds (Section 4.3), not in the passes. `sketchysaga_nys` pays its
   curvature in gradients; `adam_visit` gets its second moment for free under the harness rule.
7. **Seconds**: slower than the method it beats on mushrooms, phishing and ijcnn1; the seconds are pool figures
   on different nodes, and no protocol timing was made.
8. **1e-9**: better on 5 datasets only; not reached on mushrooms, phishing (0/10), connect4 (0/10), seismic
   (1/10), where the published target reaches.
9. **Fails on shuttle, protein, w8a, sensorless** (0/10), like the other diagonal methods; on w8a the published
   `table_adam` reaches (98.5, 6/10) and the candidate does not.
10. **The default rule** reaches the target of the tuned published best on 4 datasets only (ijcnn1, rcv1, realsim,
    MNIST); it does not reach 1e-6 on mushrooms and connect4 and needs 23 to 26 passes on phishing, codrna,
    seismic. The method depends on its tuning on dense data.
11. **No theory.** The estimator is biased; no convergence statement is proved; the instability mechanism of
    Section 5.4 and the explanation of news20 are heuristic.
12. **Novelty not established** (Section 3.1): one abstract read. The visit weight may be known.
13. **Is it Adam?** The three recurrences survive with Adam's constants except `beta2` (0.99), but `g_t`, `S_t`
    and epsilon are all changed, and where `eps_rel` is large the second moment is a common scale more than a
    per-coordinate metric (Section 3).
14. **The study's own baselines**: against the published and the study baselines together the count is 7
    (`saga_muon_rr` is at 16 on mushrooms); the round-one candidate `wcs_polar_strat` is reported at 8.5 on
    mushrooms and 10.0 on MNIST in the note of the agent diag_winners (not checked by me), below `adam_visit`.
15. **Asymmetries in my favour that I know of**: none in the count (the target's matrix passes are not added,
    which is against the candidate); the tuning budget is the registered one for both sides; the reporting seeds
    are the same (10 to 19).
16. **One batch size.** Everything is at `b = 128`; the default step is tied to it (Section 5.8: 11 passes at
    `b = 32` and 19 at `b = 512` with the default, on rcv1, one seed), and no comparison with the published
    methods exists at another batch size.

## 7. What was not checked

- No fresh dataset (A4.2): nothing here is evidence beyond the development data.
- news20: no registered cell; single runs on seed 0 only.
- Stage B: `adam_visit` only, on mushrooms, phishing, codrna, ijcnn1, seismic and rcv1; not on realsim, connect4,
  MNIST or the four failing datasets; the ladder files not at all.
- Protocol timing (`run.py time`); the raw track; other batch sizes than 128 beyond the eight single runs of
  Section 5.8 (rcv1, seed 0, no target at those sizes).
- An independent rerun by another person or on another node type (my reruns are on the same cluster and gave
  identical passes).
- The rule 1a check beyond 600 updates, two datasets and `K = 2`.
- The literature beyond one abstract page; the body of arXiv:1708.01383 was not read.
- The Newton figures of Section 4.6 and the `wcs_polar_strat` figures of risk 14 (taken from the other agent's
  note as it stood at 20:55).
- The three sign-like ladder files of Section 5.3 and the variants B to E were not re-run with the final engine.
- Whether the visit weights help a method with a non-diagonal metric: not run (Section 3.2 is a proposal).
- This note was not reviewed by anyone else.

# Part II — second agent of the lineage (23 Dec 2026, 22:55 onwards)

Same conventions as Part I: every figure is a development result (A4.2); kinds of figures and status labels as in
the header of the note. All runs were made on the cluster through the tools of the private copy of the lineage
(`python3 adam/tools/cluster.py run|submit -- ...`, the driver `adam/bench/drive.py`), from its root; the commands
below are given without that prefix. Design runs use seeds below 10 only.

## 8. Files of Part II

Under `adam/dev2/design_adam_sparse/` (in the private copy: engine and method files in `adam/bench/methods/`,
scripts and variant lists in `work/`):

- Engine `_av_tas.py`: the engine `_tas.py` of Part I plus three switches (`replay`, `cap`, and the diagnostic
  hooks `trace` and `probe`); the switches `visit2` and `rho_pow`, tried and dropped in Part I, are removed.
- Method files: `av_lam.py` (**the method proposed by Part II**, submitted to the evaluator), `av_lam_v.py` (the
  same without the replay block), `av_replay.py` (replay block, constant `lr`: the rung between `adam_visit` and
  `av_lam`), `av_replay_cap.py` (`av_replay` with the step capped at `0.3 b/Lam_t`), `av_replay50.py` (replay share
  1/2).
- Scripts: `av_check.py` (rule 1a for the new engine), `av_explore.py` (design runs, a pool per dataset; every run
  goes on to 1e-9 and reports whether the gap comes back after its first passage below 1e-6), `av_bias.py`
  (numerical check of Proposition 1), `av_bias_table.py` (its summary). Variant lists `v20.txt` (mushrooms),
  `v21.txt` (rcv1 at `lam = 1e-2/n`), `v22.txt` (news20). Printed outputs: `outputs/v20.out`, `outputs/v21.out`,
  `outputs/v22.out`, `outputs/av_bias_<dataset>.out`.

**Rule 1a for the new engine (numerical).** `python3 work/av_check.py mushrooms shuttle` (seed 3, `b = 128`, 600
updates; iterates after the 600th update and recorded gaps compared): `_av_tas.PLAIN` against `adam.py`
(`lr = 0.02`), `_av_tas.TABLE_ADAM` against `table_adam.py` (`(0.016, 0.75)`), and `_av_tas.ADAM_VISIT` (the new
switches off) against `adam_visit.py` on its engine `_tas.py` (`(0.4, 1)`): largest difference of the iterates 0 and
of the gaps 0 in the six comparisons (mushrooms, `K = 2`, and shuttle, `K = 7`), same gradients charged (76800 and
76800; 84924 and 84924 on mushrooms, 120300 and 120300 on shuttle; 76188 and 76188, 76780 and 76780). Not checked:
more than 600 updates, sparse data with the new engine.

## 9. Proposition 1: table estimators under reshuffling (task item 5)

### 9.1 Setting and statement

Let `F(W) = (1/n) sum_{i=1..n} f_i(W) + R(W)` with `f_i` and `R` differentiable (here `R` is the ridge). A **table**
is any family `T_1, ..., T_n` of arrays of the shape of `W`; `Gbar = (1/n) sum_i T_i`. (In the engine `T_i` is the
gradient of `f_i` at the iterate of the last visit of row `i`, or zero before the first visit; the statements (i)
to (iv) do not use this.)

Consider one update inside a pass. Let `sigma` be the permutation of the pass. Let `P` (the "past") be everything
drawn before the pass, the first `p` rows `sigma(1), ..., sigma(p)` of the pass, and any other random variable
used so far. Write `V = {sigma(1), ..., sigma(p)}` (visited), `U` for its complement (not yet visited),
`N = |U| = n - p >= 1`, `u = N/n`. The iterate `W` and the table `T` at this update are functions of `P`. The batch
is `B = {sigma(p+1), ..., sigma(p+b')}`, `b' = min(b, N)`. Put

    d_i = grad f_i(W) - T_i,      a = (1/N) sum_{i in U} d_i,      c = (1/(n-N)) sum_{i in V} d_i   (c = 0 if V is empty).

**Hypothesis H.** Given `P`, the batch `B` is uniformly distributed among the subsets of `U` with `b'` elements.
(True when `sigma` is uniform among the `n!` permutations and independent of what precedes the pass, and when the
other random variables in `P` are drawn independently of `sigma(p+1), ..., sigma(n)` given the earlier ones: given
`sigma(1..p)` the order of the remaining rows is then a uniform permutation of `U`. This is the stream `"rr"` of
`core.batches`.)

For a weight `rho` that is a function of `P`, let `g_rho = Gbar + grad R(W) + (rho/b') sum_{i in B} d_i`. The plain
SAGA estimator is `g_1`; the estimator of `adam_visit` is `g_u`.

**Proposition 1.**
(i) (identity) `grad F(W) = Gbar + grad R(W) + u a + (1 - u) c`.
(ii) (conditional bias) Under H, `E[g_rho | P] - grad F(W) = (rho - u) a - (1 - u) c`. For plain SAGA this is
`(1 - u)(a - c)`; for the visit weight it is `-(1 - u) c`. If `|c| <= |a|/2` the second is not larger in norm than
the first.
(iii) (conditional variance) Under H and for `N >= 2`, the trace of the conditional covariance of `g_rho` is
`rho^2 (1/b') (1 - b'/N) S2`, `S2 = (1/(N-1)) sum_{i in U} |d_i - a|^2`. At the same state the visit estimator has
exactly `u^2` times the conditional variance of plain SAGA.
(iv) (replay block: exact unbiasedness) Let `q` be a probability law on the rows with `q_i > 0` for every `i`, and
`alpha` a number in `[0, 1]`, both functions of `P`; let `J_1, ..., J_m` (`m >= 1`) be drawn independently from `q`,
independently of `B` given `P`. Define

    g = Gbar + grad R(W) + (1 - alpha) (u/b') sum_{i in B} d_i
        + (1/m) sum_{k=1..m} d_{J_k} / (n q_{J_k}) * (alpha if J_k in U, 1 if J_k in V).

Then under H, `E[g | P] = grad F(W)`, and the trace of its conditional covariance is
`(1 - alpha)^2 u^2 (1/b')(1 - b'/N) S2 + (1/m) [ sum_i w_i^2 |d_i|^2 / (n^2 q_i) - |alpha u a + (1 - u) c|^2 ]` with
`w_i = alpha` on `U` and `1` on `V`.

**Status: (i) to (iv) proved** (below; elementary). They say nothing about convergence.

**Proof.** (i) `(1/n) sum_i grad f_i(W) = (1/n) sum_i T_i + (1/n) sum_{i in U} d_i + (1/n) sum_{i in V} d_i
= Gbar + u a + (1 - u) c`, since `|U| = u n` and `|V| = (1 - u) n`; add `grad R(W)`.
(ii) `W`, `T`, `rho`, `U` are functions of `P`, so the `d_i` are fixed given `P`. Under H each row of `U` belongs to
`B` with probability `b'/N`, hence `E[(1/b') sum_{i in B} d_i | P] = a` and `E[g_rho | P] = Gbar + grad R(W) + rho a`;
subtract (i). If `|c| <= |a|/2` then `|a - c| >= |a| - |c| >= |c|`.
(iii) Given `P`, `(1/b') sum_{i in B} d_i` is the mean of a simple random sample without replacement of size `b'`
from the `N` fixed arrays `(d_i)_{i in U}`; each coordinate of that mean has variance `(1/b')(1 - b'/N)` times the
`(N-1)`-denominator variance of the coordinate over `U` (the classical formula for sampling without replacement);
summing over the coordinates gives `(1/b')(1 - b'/N) S2`, and the factor `rho` gives `rho^2`.
(iv) For one draw `J` from `q`: `E[ d_J/(n q_J) 1(J in V) | P ] = sum_{i in V} q_i d_i/(n q_i) = (1 - u) c`, and the
same with `U`: `u a`. So the conditional mean of the last sum of `g` is `alpha u a + (1 - u) c`, that of the
permutation term is `(1 - alpha) u a` by (ii), and the total is `u a + (1 - u) c`: conclude with (i). The two terms
are conditionally independent, the first has the covariance of (iii) times `(1 - alpha)^2 u^2`, and the second is the
mean of `m` independent copies of `xi = w_J d_J/(n q_J)`, whose covariance has the trace `E|xi|^2 - |E xi|^2`. QED.

Remarks. (1) The weight that cancels the bias in (ii) is not available: it would need `c`. (2) (iv) is what the
visit weight lacks: the part `(1 - u) c` of the correction, carried by the rows already refreshed in the pass, is
estimated by the draws that fall in `V`. With `alpha = 0` the draws that fall in `U` only refresh the table. The
engine uses `alpha = m/(b' + m)`, the share of the draws in the batch (a choice, not derived). (3) (iv) holds for
any `q` positive everywhere; the engine takes `q_i = 1/(2n) + (1/2) w_i/sum(w)` with `w_i` the norm of the stored
gradient, recomputed 8 times per pass (so `q` is a function of the past, as required).

**A model for the size of the two biases (derived inside the model; the model itself is heuristic).** Assume that
every `f_i` is quadratic with the same Hessian `H`, that every row was visited exactly once in the previous pass and
that `T_i` is the gradient at the iterate of the last visit, that the iterate moves by the same vector `v` at every
update, and that `b` divides `n`. At the position `s = p/n = 1 - u` of the pass, a row of `V` was refreshed
`s n/(2b)` updates ago on average, and a row of `U` `(s + 1/2) n/b` updates ago on average (its position in the
previous pass is uniform and independent of the present permutation). Hence, in expectation over the permutations,
`a = (n/b)(s + 1/2) H v` and `c = (n/b)(s/2) H v`, and by (ii)

    bias of plain SAGA = + (n/b) s(1 + s)/2 * H v,        bias of the visit weight = - (n/b) s^2/2 * H v.

In this model the two biases have opposite signs (SAGA over-corrects, the visit weight lags), the ratio of their
norms is `s/(1 + s) <= 1/2`, and the mean over a pass of the squared norms is in the ratio `(1/20)/(31/120)
= 6/31 = 0.19`. The measurements of 9.2 show that the model gives the order of magnitude only.

### 9.2 Numerical check (three datasets, seeds 0 and 1)

`python3 work/av_bias.py mushrooms 0.2 1.0`, `... ijcnn1 0.673 1.587`, `... rcv1 0.476 2.52` (the configurations
selected for `adam_visit`; seeds 0 and 1; 8 passes; one cluster job), then `python3 work/av_bias_table.py mushrooms
ijcnn1 rcv1`. For each seed the engine is run twice, with the visit weight and with plain SAGA on the same
permutations (zero table in both). Before every update a probe computes, with the whole data, `a`, `c`,
`grad F(W)`, the two biases of (ii) and the variance of (iii); the counters of the problem are restored, so the
trajectory is the one of the method. At three updates of the third pass per trajectory (`s` = 0.2, 0.5, 0.8) the
formulas are compared with 4000 batches drawn in `U`, and the replay estimator of (iv), re-implemented from its
formula in the script (96 permutation rows, 32 draws), with 4000 draws of its batch.

| check | mushrooms | ijcnn1 | rcv1 |
|---|---|---|---|
| (i): largest entry of the difference of the two sides, over all updates | 1.1e-16 | 3.0e-16 | 8.9e-18 |
| (iii): empirical variance / formula, 12 points per dataset | 0.924 to 1.028 | 0.963 to 1.014 | 0.991 to 1.006 |
| (iv): distance of the empirical mean to the exact correction / its expected Monte Carlo error, 12 points | 0.30 to 1.24 | 0.85 to 1.60 | 0.96 to 1.05 |

(ii) is checked through (i) and the Monte Carlo mean of the batch correction (its distance to `a` is 0.54 to 1.96 times
the expected Monte Carlo error at the 36 points). So (i), (iii), (iv) hold numerically at the precision of the
check. Then the sizes, as means over the updates of a pass of each quantity divided by `|grad F(W)|^2` at the same
update, smallest and largest of the 14 pass-means (passes 2 to 8, two seeds):

| dataset, trajectory | SAGA: bias^2 | SAGA: variance | visit: bias^2 | visit: variance | `<bias, grad F>/|grad F|^2`, SAGA | same, visit |
|---|---|---|---|---|---|---|
| mushrooms, visit | 0.17 to 68 | 2.2 to 370 | 0.011 to 0.8 | 0.66 to 140 | -0.54 to 0.30 | -0.27 to 0.07 |
| mushrooms, SAGA | 0.21 to 32 | 2.0 to 400 | 0.13 to 0.42 | 0.6 to 170 | -0.29 to 0.14 | -0.32 to -0.06 |
| ijcnn1, visit | 0.64 to 2.6 | 24 to 34 | 0.37 to 0.42 | 4.3 to 7.2 | -0.05 to 0.14 | -0.52 to -0.49 |
| ijcnn1, SAGA | 0.28 to 0.57 | 11 to 14 | 0.34 to 0.46 | 2.4 to 4.7 | -0.11 to 0.05 | -0.51 to -0.44 |
| rcv1, visit | 3.8 to 48 | 69 to 170 | 0.35 to 0.46 | 16 to 28 | -0.19 to 1.3 | -0.38 to -0.06 |
| rcv1, SAGA | 2.3 to 7.0 | 34 to 92 | 0.36 to 0.97 | 7.7 to 28 | -0.16 to 0.12 | -0.52 to -0.36 |

Reading (numerical; three datasets, two seeds, one configuration each, 8 passes):

1. **Both estimators are dominated by their variance, not by their bias.** With `b = 128` the conditional variance
   of the plain SAGA estimator under reshuffling is 2 to 400 times `|grad F|^2`; the visit weight divides it by 2.2
   to 7.9 in the 84 pass-means (exactly `u^2` at each update, and the variance is larger late in the pass, where `u` is
   small). **The overview of Part I ("the visit weight removes that part of the bias") names the smaller of the two
   effects: what the visit weight buys is first a variance reduction.** Corrected here.
2. The squared bias of the visit weight is below that of plain SAGA in 75 of the 84 pass-means: all 28 on rcv1
   (by a factor 2.7 to 120), 26 of 28 on mushrooms (factor 0.65 to 400), 21 of 28 on ijcnn1 (14 of 14 along the
   visit trajectory, factor 1.6 to 6.9; 7 of 14 along the SAGA trajectory, factor 0.62 to 1.6: no difference
   there). The sum bias^2 + variance is lower for the visit weight in all 84, by a factor 2.1 to 9.7.
3. **The bias of the visit weight is not small: about 0.6 `|grad F|` in norm on ijcnn1 and rcv1, and directed
   against the gradient** (`<bias, grad F>/|grad F|^2` is -0.49 to -0.52 on ijcnn1, -0.06 to -0.38 on rcv1 along
   its own trajectory). In expectation the visit estimator is therefore a gradient shortened by up to one half,
   plus an orthogonal part: the weight acts partly as a step reduction that grows along the pass. Plain SAGA has no
   such systematic shortening (-0.19 to 0.14 outside two pass-means).
4. The constant-drift model is not accurate: by tenth of the pass the measured ratio of the two bias norms on
   mushrooms is 0.03 to 0.22 along the visit trajectory of seed 0 and 0.16 to 1.2 along the SAGA trajectory of
   seed 1, where the model gives 0.05 to 0.49 (`outputs/av_bias_mushrooms.out`). Order of magnitude only.
5. The scalar weight that minimizes the one-step mean squared error is far below `u`: 0.03 to 0.24 on mushrooms,
   0.06 to 0.12 on ijcnn1, 0.01 to 0.04 on rcv1 (mean `u`: 0.5). At that weight the estimator is nearly the table
   mean and its bias is of the size of the gradient, so the one-step error is not the criterion that orders the
   methods (Part I, 5.6: a weight `u^1.5` or `u^2` is worse than `u` on codrna). Not pursued.
6. **The replay estimator of (iv) is unbiased and pays for it in variance late in the pass.** Mean squared error
   of the replay estimator (96 + 32 rows) over that of the visit estimator (128 rows) at the same state: mushrooms
   0.76 to 0.88 at `s = 0.2`, 0.62 to 0.79 at 0.5, 0.42 to 1.00 at 0.8; ijcnn1 0.93 to 1.03, 1.23 to 1.58, 2.4 to
   4.4; rcv1 0.99 to 1.21, 1.6 to 4.7, 6.7 to 25 (four points each). On ijcnn1 and rcv1 the 32 importance draws
   cost more variance than the bias they remove. Plain SAGA over visit at the same points: 1.5 to 1.6, 2.0 to 4.5,
   6.4 to 28 over the three datasets.

Not checked: other configurations, other seeds, more than 8 passes, `K > 2`; the bias and variance of the replay
estimator along its own trajectory (the probe is not called by the replay path of the engine: the check of (iv)
uses the states of the two other trajectories and a second implementation of the formula, not the engine's own
lines); prior art for (ii) to (iv) (nothing read in Part II; Part I read one abstract).

