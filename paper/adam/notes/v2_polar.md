# Second round, lineage `polar`: the normalized family (normalized, polar and clipped steps in a counted curvature metric)

Agent of round 1 of the lineage, 23 Dec 2026, 22:38 to about 00:45. Every figure of this note is a **development
result** (protocol, Amendment 4, A4.2): the datasets were used to design the methods. Status of each statement:
numerical unless labelled otherwise. Kinds of figures: "tuning seeds" = seeds 0 and 1, the best configuration of a
small grid, mean over the two seeds of passes + matrix passes to a relative gap of 1e-6 (my own quick loop);
"evaluator" = ten-seed median of the registered procedure measured by the evaluator (the figures that count, A6.3).
Paths are relative to the repository root; "the private copy" is the private copy of the harness of this lineage.

## 0. Overview

**Question of the lineage.** The oracle diagnosis found that a normalized step in a Hessian-type metric on a
geometric cooldown wins on the hard dense datasets. What does the normalization give in a *legal* method (counted
curvature), beyond the linear step in the same metric and beyond Adam's ratio with memory, dataset by dataset, and
can the cooldown be made automatic?

**What was built.** One switch, `form`, added to the engine `_curv.py` of the lineage design_adam_curv (engine
`_pol_curv.py`), and the same switch added to the engine `_mf_engine3.py` of the lineage merge_free (engine
`_pol_mf3.py`). With the default form the two engines give the iterates of their parents bit for bit (Section 2).
Forms: linear, clipped linear (the parents' step), normalized (two norms), polar, **polar_sig** (the polar
direction with the length measured as a root-mean-square change of the logits), Adam's ratio with memory for a
scalar second moment, a trust region with a tuned radius, two sign-adapted radii.

**Methods submitted (label broad, all three).**

| method file | what it is | evaluator, lam main |
|---|---|---|
| `pol_psig_k` (1223-230905) | `adam_curv_psi` with the polar_sig step, the Kronecker shape for K > 2, `beta1 = 1 - 1/(K-1)`; tuned `lr`, `q` | see Section 6 (filled at the end of the session) |
| `pol_psig_b9` (1223-230905) | the same with `beta1 = 0.9` | see Section 6 |
| `pol_mf3_psig` / `pol_mf3_fl` | `mf_merge3` (merge_free) with the polar_sig step in its matrix shapes (and a linear floor of the length) | see Section 6 |

**What the lineage found (the answer for the integrators; evidence in Sections 3 to 7).**

1. **Which step form on which data** (tuning seeds; Section 3). In the same counted metric and with the same
   estimator:
   - *codrna, ijcnn1, connect4, seismic* (targets of 4.5 to 10 passes, the method is near the solution after two
     passes): the linear step and the normalized step are level within half a pass once the cooldown may be as fast
     as `q = 0.3` per pass. Nothing to gain; the normalized step needs one more tuned number.
   - *mushrooms, phishing, protein*: the normalized step without first moment gains 1 to 3 passes on the clipped
     linear step (mushrooms 6.8 against 8.9, phishing 6.5 against 7.1, protein 10.7 against 13.8).
   - *w8a*: the largest gain for two classes. With the exponent 1 the linear and clipped steps fail within 40
     passes at every gain from 0.002 to 1 and the normalized step reaches in 19.7; with the exponent rule
     `p = 1 - psi/2` the clipped step needs 17.6 and the normalized step without first moment 11.7.
   - *sensorless, shuttle* (many classes, dispersed row norms): in the full matrix shape of `adam_curv_psi` every
     form costs 67 to 135 passes + matrix passes on sensorless (the K(K-1)/2 Gram matrices per refresh). In the
     **Kronecker shape** (one Gram matrix per refresh) the clipped linear step fails on both datasets, the
     normalized step needs 37.8 on sensorless, and the **polar step needs 18.7** with 0.7 matrix pass: here the
     polar factor (every singular direction of the whitened first moment at the same length) is what makes the
     cheap metric sufficient. (The lineage cheapcurv solved the same cost with an exact edge form of the full
     matrix: 16.1 on sensorless with the clipped linear step, evaluator.)
2. **The length of a normalized step should be measured on the logits, not in the metric** (tuning seeds). The same
   direction normalized in the norm of `V` (which for two classes is exactly the polar/Muon step in whitened
   coordinates) is slower on every dataset: mushrooms 15.4 against 8.6, phishing 13.2 against 8.3, w8a 20.3
   against 19.7, codrna 4.8 against 2.7 (b1 = 0). `polar_sig` = polar direction + logit length carries this to
   K > 2 and beats both the pure polar step and the normalized step there.
3. **First moment**: for two classes it only costs (the normalized step is best with `beta1 = 0` on five datasets
   of five, by 0.5 to 2.7 passes); for many classes it is needed by the polar step (sensorless 36.3, 30.6, 21.8,
   18.7 for `beta1` = 0, 0.5, 0.7, 0.9). The rule `beta1 = 1 - 1/(K-1)` was fitted on these runs.
4. **Beyond Adam's ratio with memory**: the form `ratio` (a scalar second moment with `beta2 = 0.99` in the same
   norm) sits between the clipped and the normalized step on most datasets and still needs the cooldown
   (mushrooms 8.8, w8a 14.3, protein 14.3, sensorless 78.3 in the full shape). Its ratio does not cool the step by
   itself: with a table estimator the noise and the signal shrink together.
5. **The cooldown is not automatic, and it is the weakness of the family.** A sign-adapted radius (longer while
   the new estimator points along the last step, shorter otherwise) fails on 6 of 10 datasets (it is a symmetric
   random walk once the noise dominates). The pair (`lr`, `q`) must be tuned; the registered tuning on two seeds
   then picks the fastest cooldown that still reaches on those two seeds, and some reporting seeds freeze above
   1e-6 (evaluator: `pol_psig_k` on w8a reaches with 6 seeds of 10) and most freeze above 1e-9. Section 7 gives
   the remedy tried: a linear floor of the step length.
6. **Rounding.** The polar step amplifies rounding differences between processor classes: the same configuration
   and seeds on two nodes gave 7.0 and 8.0 to 9.0 passes on shuttle (Section 8).

**What failed** (Section 9): the sign-adapted radius and gain; the trust region with a tuned radius at linear gains
of 0.125 and 0.5; the pure polar step for two classes; every form on mnist in the Kronecker shape with the exponent
rule (the exponent 1/2 with the polar step reaches in 14.7 to 15.4 on the tuning seeds, above the target 14); one
default pair (`lr`, `q`) for all datasets.

## 1. The forms, and where they sit between Muon and Adam

Notation: `m_hat` the bias-corrected first moment of the table estimator, `V_hat` the curvature second moment
(exponential average over the refreshes, `beta2 = 0.5`), `p` the exponent, `N = (V_hat + lam I)^(-p) m_hat` on the
gauge subspace, `|N|_Sigma = sqrt(trace(N Sigma N^T))` with `Sigma` the Gram matrix of the curvature rows of
update 0 (the root mean square over the rows of the change of the logits), `c_t = q^(passes)`.

| form | step | what it is |
|---|---|---|
| `clip` (parents) | `eta N`, shortened to `|.|_Sigma <= 1` | Adam's step with a matrix second moment (linear in `m`) |
| linear | `eta N` | the same without the clip |
| `norm` | `lr c_t N / |N|_Sigma` (or the norm of `V`) | a scalar second moment without memory (`beta2 = 0`) on top of `V` |
| `ratio` | `lr c_t N / sqrt(s_hat)`, `s = 0.99 s + 0.01 |N(g_t)|^2` | Adam's ratio with memory for that scalar second moment |
| `polar` | `lr c_t (V_hat + lam I)^(-p/2) U`, `U` the polar factor of `Z = (V_hat + lam I)^(-p/2) m_hat` | a left matrix second moment `Z Z^T` without memory: Muon in the metric `V` |
| `polar_sig` | `lr c_t P / |P|_Sigma`, `P = (V_hat + lam I)^(-p/2) U` | the polar direction, the length of `norm` |
| `trust` | `min(lr, rho c_t / |N|_Sigma) N` | clip with a tuned radius |
| `hyper`, `hyperlin` | radius or gain multiplied by `exp(+-a)` by the sign of `<g_t, S_(t-1)>` | sign-adapted (no schedule) |

Derived (one line each). (a) For K = 2 the gauge subspace has one row, so `U = Z/|Z|` and the polar step is
`N / sqrt(<m_hat, (V_hat + lam I)^(-p) m_hat>)`: the normalized step in the norm of `V` (checked numerically:
largest difference of the iterates 3.4e-13 after 6 passes, Section 2). (b) A normalized step is Adam's update
`m_hat / sqrt(v_hat)` for one block with `v = |m_hat|^2`, i.e. `beta2 = 0` (note `t6_matrix_family.tex`); the polar
step is the same with the matrix second moment `Z Z^T`. So **the family has two second moments**: the curvature
one, with memory, sets the metric; the normalizing one, without memory, sets the length (scalar) or the lengths of
the K - 1 singular directions (polar). Muon is the end `V = I`, `Sigma = I`; Adam with a matrix second moment
(`adam_curv_psi`) is the end where the normalizing moment is absent. The form `ratio` is the intermediate point
where the normalizing moment has memory.

Label: every method that selects `norm`, `polar` or `polar_sig` is **broad**: its step is not `eta P(V) m` (A5.1),
and for two classes the rule `beta1 = 1 - 1/(K-1)` leaves no first moment.

## 2. Checks (commands from the root of the private copy, through the cluster helper)

- `python3 work/check_same.py phishing 4` (after the last change of `_pol_curv.py`): form `clip` against the
  submitted `_curv.py` with the fixed options of `adam_curv_psi`, seeds 0 and 10, 285 and 286 updates: largest
  entrywise difference of the final iterates 0, of the recorded gaps 0. The switches of plain Adam
  (`_pol_curv.ADAM`) against `adam/bench/methods/adam.py`, `lr_0 = 0.02`, 345 updates, seeds 0 and 10: largest
  difference of the iterates 2.8e-16 and 2.2e-16 (largest entry 0.74), of the gaps 0 and 5.0e-17. Polar against
  normalized (norm of `V`, exponent 1) on phishing (K = 2), seed 0: 7.7e-13 (4 passes; 3.4e-13 in the run of 6
  passes).
- `python3 work/check_mf3.py <dataset> <passes> [lr]`: `_pol_mf3.py` with the fixed options of `mf_merge3` against
  the submitted `_mf_engine3.py`, seeds 0 and 10: phishing (full shape, 285 updates), shuttle (full shape with the
  edge form, 948), protein (Kronecker, 273), rcv1 (diagonal, 317): largest difference of the iterates 0 and of the
  gaps 0 in the eight runs, same matrix passes. Rerun on phishing and shuttle after the floor was added: 0.
- Not checked: unbiasedness of the estimators (inherited from the parents, not retested); the polar factor against
  `core.polar_gauge`.

## 3. The ablation of the step forms (tuning seeds 0 and 1; one job per dataset)

Commands: `python3 work/abl.py <dataset> [--groups main|sup|lo|b4|b5]` (cluster jobs `polar-abl-*`, `polar-sup-*`,
`polar-b4-*`, `polar-b5-*`), summary `python3 work/summary.py`; per-dataset tables in
`adam/dev2/polar/tables/abl_<dataset>.txt`. Engine `_pol_curv.py` on the fixed options of `adam_curv_psi`, one
switch changed per column; 40 passes at most, stop at 1e-6. Grids: linear gains 0.002 to 1 (10 values); radii
`lr` in {0.0025, 0.01, 0.04, 0.16, 0.64} (2.56 for some) times `q` in {0.3, 0.5, 0.7, 0.85}; 6 to 20
configurations per cell. Cell = the best configuration of the grid, mean over the two seeds of passes + matrix
passes; "-" = no configuration reaches on both seeds within 40 passes; "n.r." = not run. **These are minima over
grids of unequal size on two seeds, selected and scored on the same seeds: they rank forms, they are not
estimates of what the registered procedure gives** (Section 6 has those).

| dataset | linear p=1 | clip p=1 | clip p=psi | clip p=psi kron | ratio | norm p=1 b1=.9 | norm p=1 b1=0 | norm p=psi b1=0 | norm, norm of V | polar | polar kron | norm kron p=psi | polar_sig kron2 b1=0 | b1=.5 | b1=.7 | b1=.9 | sign-adapted |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 10.6 | 10.6 | 8.9 | n.r. | 8.8 | 8.6 | 7.3 | 6.8 | 15.4 | 8.9 | n.r. | n.r. | 6.8 | 6.4 | 7.6 | 7.9 | 9.7 |
| phishing | 8.0 | 8.0 | 7.1 | n.r. | 6.8 | 8.3 | 6.5 | 6.8 | 13.2 | 12.0 | n.r. | n.r. | 6.8 | 6.8 | 7.4 | 8.3 | - |
| codrna | 2.7 | 2.7 | 2.7 | n.r. | 3.2 | 5.3 | 2.7 | 3.0 | 4.8 | 5.3 | n.r. | n.r. | 3.0 | 3.2 | 3.0 | 3.8 | 7.1 |
| ijcnn1 | 3.0 | 3.0 | 3.3 | n.r. | 3.3 | 4.3 | 3.3 | 3.3 | 5.9 | 5.4 | n.r. | n.r. | 3.3 | 3.8 | 3.8 | 3.8 | 3.3 |
| w8a | - | - | 17.6 | n.r. | 14.3 | 19.7 | 20.8 | 11.7 | 20.3 | 16.5 | n.r. | n.r. | 11.7 | 13.3 | 13.8 | 14.3 | - |
| seismic | 6.1 | 6.1 | 5.6 | 6.3 | 5.3 | 5.1 | 5.1 | 5.6 | 8.0 | 6.9 | 6.8 | 5.5 | 5.2 | 5.7 | 5.2 | 5.2 | 7.5 |
| connect4 | 4.3 | 4.3 | 4.6 | 3.2 | 4.6 | 4.6 | 4.6 | 5.5 | 6.3 | 6.3 | 4.8 | 3.7 | 3.7 | 4.2 | 3.7 | 3.7 | 5.2 |
| protein | 13.8 | 13.8 | 13.8 | 13.8 | 14.3 | 16.2 | 10.7 | 11.8 | 14.3 | 15.6 | 15.6 | 10.7 | 10.1 (a) | 10.8 | 13.2 | 15.6 | - |
| shuttle | 11.7 | 11.7 | 11.2 | - | 10.7 | 11.7 | 10.7 | 10.7 | 14.6 | 14.1 | 10.1 | 9.6 | 13.2 | 12.2 | 12.7 | 9.0 | - |
| sensorless | 134.9 | 134.9 | 89.6 | - | 78.3 | 82.3 | 66.7 | 72.6 | 97.7 | 82.3 | 18.7 | 37.8 | 36.3 | 30.6 | 21.8 | 18.7 | - |

(a) protein, `beta1 = 0`: the group of the last batch is incomplete for this cell (13 of 40 runs written; its best
configuration complete on both seeds gives 18.0, which is what `python3 work/summary.py` prints). The cell shows
the complete group of an earlier batch with the same options (shape Kronecker, which is what the shape rule gives
for K = 3): 10.05 at (`lr`, `q`) = (0.16, 0.3).

Reading, column by column (the shape is "full" up to dimension 512 and Kronecker beyond unless the column says
Kronecker; `b1` is `beta1`):
- linear against clip at `p = 1`: identical cells (at the best gains the clip of radius 1 binds only in the first
  steps); both fail on w8a, and need 135 on sensorless.
- the exponent rule helps the clipped step on w8a, sensorless, mushrooms; the normalized step needs it on w8a only
  (20.8 to 11.7).
- `norm p=1 b1=.9` against `norm p=1 b1=0`: the first moment costs on the two-class datasets.
- "norm, norm of V" and "polar" (full shape) against the columns that use the logit norm: slower everywhere.
- Kronecker columns (K > 2 only): "polar kron" 18.7 on sensorless against 37.8 for the normalized step and a
  failure for the clipped step; on connect4 the Kronecker shape is the better metric for every form (3.2 to 3.7
  against 4.3 to 4.6).
- the last four columns are the candidate form for four values of `beta1` (Section 5).
- sign-adapted: Section 9.

## 4. The Kronecker metric and the polar step on many-class data

Shape "kron" of the parent engine: `V = A (x) B`, `A` the (K-1) x (K-1) average of `Q^T (diag(p) - p p^T) Q`, `B`
the weighted Gram matrix of the curvature rows, one `prob.weighted_gram` per refresh (rows/n matrix passes) whatever
K; the full shape costs K(K-1)/2 of them (55 on sensorless). Tuning seeds, sensorless (K = 11, d = 48):

| form in the Kronecker shape, exponent rule (p = 0.50) | passes + matrix passes | matrix passes |
|---|---|---|
| clipped linear | fails (gap 7.6e-5 at 40 passes) | - |
| normalized (logit norm) | 37.8 | 1.3 |
| polar | 18.7 | 0.72 |
| polar_sig | 18.7 | 0.72 |
| polar_sig, `beta1 = 0` | 36.3 | 1.3 |
| every form in the full shape (55 Gram matrices per refresh) | 66.7 to 134.9 | 59 to 117 |

Evaluator, ten seeds: `pol_psig_b9` reaches on sensorless with 10 seeds of 10 in 18.21 [17.69, 21.82] (18 passes +
0.82 matrix pass, 3.3 loop seconds); `adam_curv_psi` needs 104.6 there and `mf_merge3` (edge form, clipped linear)
16.12. Heuristic reading: the Kronecker metric is a coarse approximation of the Hessian when K is large, a linear
step trusts its scale direction by direction and fails, the polar factor discards the scales of the K - 1 singular
directions of the whitened first moment and keeps only their directions. On shuttle (K = 7) the three normalized
forms are level in the Kronecker shape (9.0 to 10.6) and the clipped step fails; on seismic and connect4 (K = 3)
all forms are within one pass.
mnist (K = 10, d = 784, Kronecker shape): the exponent rule gives p = 0.94 and every form fails within 40 passes
(best: polar, gap 5.0e-6); with the exponent 1/2 the polar step reaches in 15.4 and polar_sig in 14.7 (partial grid
of 9 configurations), the clipped step in 24.0: above the target 14. Not pursued: `mf_merge3` sends mnist to its
diagonal shape (12, evaluator).

## 5. The first moment

Candidate form (Kronecker for K > 2, exponent rule, polar_sig), tuning seeds, columns `b1` of the table of
Section 3: two classes: `beta1 = 0` is best or level on mushrooms (6.8; 6.4 at 0.5), phishing, codrna, ijcnn1, w8a
(11.7 against 14.3 at 0.9); K = 3: level on seismic and connect4, protein best at 0 and 0.5 (10.1 and 10.8; 13.2 at 0.7, 15.6 at 0.9); K = 7
and 11: 0.9 is best (shuttle 9.0 against 12.2 to 13.2; sensorless 18.7 against 36.3 at 0). The rule
`beta1 = 1 - 1/(K-1)` (0, 0.5, 0.83, 0.9 for K = 2, 3, 7, 11) was written **after** these runs: it is fitted on ten
datasets and has one heuristic reason (the polar factor needs about K - 1 independent estimators to place K - 1
singular directions; with one row there is nothing to place and the average only delays the step). `pol_psig_b9`
is the arm without the rule.

SECTION_6

## 7. The weakness of the family: frozen runs, and the linear floor

**7.1 The mechanism.** The normalized forms prescribe the length of the step, `lr q^passes` (root mean square
change of the logits), whatever the estimator says. The path still available after `P` passes is the geometric sum
`lr q^P / (1 - q^(b/n))`, about `lr q^P (n/b) / ln(1/q)`, in the same unit: it is finite. A run whose remaining
distance exceeds it stops for good: the gap stays where it is ("frozen"). This is not a first-passage
effect (no run leaves 1e-6 after reaching it). The registered tuning ranks configurations by passes to 1e-6 on two
seeds, so it selects the fastest cooldown that still passes on those two seeds: the evaluator's selected `q` are
0.01 (codrna), 0.06 (ijcnn1), 0.2 (phishing, seismic, connect4), 0.42 to 0.69 elsewhere.

**7.2 What it costs (evaluator, ten reporting seeds).** `pol_psig_k`: w8a is counted with 6 seeds of 10 (the
four others end between 1.2e-6 and 1.5e-5, auditor's reading); 1e-9 is not reached on codrna (0 of 10), w8a (3 of
10), sensorless (0 of 10) and is reached by 6 seeds of 10 on shuttle and seismic. `pol_psig_b9`: phishing 6 of 10,
codrna 9 of 10; 1e-9 on 4 datasets. The auditor's verdict on both files is "doubt, on the count, not on the
rules" for this reason, and names the count at 1e-9 (7 and 4) as the honest measure. I agree with that reading.

**7.3 Probe on eight fresh seeds** (seeds 2 to 9: design seeds, not the reporting seeds; `python3 work/robust.py
<dataset> pol_mf3_psig _m3 m3k m3k+_floor_gain=0.005 m3k+_floor_gain=0.01 m3k+_floor_gain=0.02 m3clip`, cluster
jobs `polar-rb-*`; table `adam/dev2/polar/tables/robust.txt`). Merged engine `_pol_mf3.py`. For each form the
configuration is the best of the grid of Section 7.5 on the tuning seeds 0 and 1, **whose smallest `q` is 0.3**
(`lr` in {0.0025, 0.01, 0.04, 0.16, 0.64}, `q` in {0.3, 0.5, 0.7, 0.85}; the floor columns of 7.4 reuse the
configuration of the column without floor), then run once on seeds 2 to 9 with a budget of 60 passes and a stop at 1e-9.
Median over the eight seeds of passes + matrix passes (largest value in brackets); "k/8" = seeds that reach.

| dataset | polar_sig, 1e-6 | clip (= `mf_merge3`), 1e-6 | polar_sig, 1e-9 | clip, 1e-9 |
|---|---|---|---|---|
| mushrooms | 7.03 (9.98) | 8.85 (26.4) | 12.5 | 11.2 |
| phishing | 6.19 (6.79) | 7.37 (7.96) | 10.3 | 12.0 |
| codrna | 2.72 (3.76) | 2.72 (3.24) | 5.8 | 4.5 |
| ijcnn1 | 3.28 (3.28) | 3.02 (3.28) | 5.9 | 4.3 |
| w8a | 12.17 (13.25) | 17.58 (36.97) | 24.6 | 33.2 (7/8) |
| seismic | 4.82 (4.82) | 5.32 (5.32) | 7.4 | 8.4 |
| connect4 | 4.20 (4.75) | 4.16 (4.71) | 6.9 | 6.4 |
| protein | 10.84 (11.84) | 13.76 (16.71) | **1/8** (worst final gap 5.6e-7) | 21.0 |
| shuttle | 4.94 (4.95) | 6.50 (21.25) | 7.6 | 12.8 |
| sensorless | 10.84 (13.13) | 14.36 (34.77) | 17.6 (7/8, worst final gap 2.3e-8) | 29.7 |

All cells 8/8 unless said. Reading: with `q >= 0.3` the polar_sig step reaches 1e-6 on every fresh seed of every
dataset; it is ahead of the clipped linear step on mushrooms, phishing, w8a, seismic, protein, shuttle,
sensorless (by 0.5 to 5.4 passes at the median) and level or 0.3 behind on codrna, ijcnn1, connect4. The larger
effect is on the **spread**: the clipped step has seeds at 21 to 37 on mushrooms, w8a, shuttle, sensorless; the
normalized step has none above 13.3. At 1e-9 the picture is mixed: ahead on phishing, w8a, seismic, shuttle,
sensorless, behind by 0.6 to 1.6 on mushrooms, codrna, ijcnn1, connect4, and frozen on protein. On sensorless the plain
normalized step (`m3norm`) gives 13.14 (max 15.44) at 1e-6 and 17.65 at 1e-9 with 8/8.

**7.4 The linear floor** (`floor_gain` of `_pol_mf3.py`, method `pol_mf3_fl`). Length
`L_t = max(lr q^passes, min(gamma |N|_Sigma, lr))`: when the cooldown has shortened the step below `gamma` times
the length of the linear step `N`, the length is that of the linear step with gain `gamma` (the direction stays
the polar one). The method then ends as a linear method with a small gain and cannot freeze. Same probe:

| dataset | gamma = 0 | 0.005 | 0.01 | 0.02 |
|---|---|---|---|---|
| protein, 1e-6 (median) | 10.84 | 10.84 | 11.82 | 13.75 |
| protein, 1e-9 | 1/8 | 28.5 (8/8) | 21.0 (8/8) | 19.2 (8/8) |
| codrna, 1e-6 | 2.72 | 2.72 | 3.24 | 3.24 |
| w8a, 1e-9 | 24.6 | 25.7 | 24.0 | 25.1 |
| sensorless, 1e-9 | 17.6 (7/8) | n.r. | 17.6 (7/8) | n.r. |

The other cells of the probe do not move by more than 0.5 (mushrooms, phishing, ijcnn1, seismic, connect4,
shuttle: medians identical to the second decimal for gamma <= 0.01). `gamma = 0.01` was **chosen on this probe** (ten
datasets, seeds 2 to 9): it is a constant adjusted on the datasets of the study. It does not repair sensorless at
1e-9 (one seed of eight ends at 1e-8). Evaluator's figures for the floor: Section 6.

**7.5 The merged engine on the tuning seeds** (`python3 work/abl.py <dataset> --method pol_mf3_psig --tag _m3
--groups m3k+m3b9+m3norm+m3clip+m3fl2+m3fl5+m3fl2b9`, `python3 work/summary.py _m3`; same reading rules as
Section 3). Shapes of `mf_merge3`: full with the edge form of the curvature for K > 2 up to (K-1)d = 512,
Kronecker up to d = 512.

| dataset | clip (= mf_merge3) | norm, rule beta1 | polar_sig, rule beta1 | polar_sig, beta1 0.9 | rule + floor 0.02 | rule + floor 0.05 | 0.9 + floor 0.02 |
|---|---|---|---|---|---|---|---|
| mushrooms | 8.9 | n.r. | 6.8 | 7.9 | 6.8 | 6.8 | 7.9 |
| phishing | 7.1 | n.r. | 6.8 | 8.3 | 6.8 | 6.2 | 8.3 |
| codrna | 2.7 | n.r. | 3.0 | 3.8 | 2.7 | 2.7 | 3.8 |
| ijcnn1 | 3.3 | n.r. | 3.3 | 3.8 | 3.3 | 3.3 | 3.8 |
| w8a | 17.6 | n.r. | 11.7 | 14.3 | 10.6 | 12.7 | 15.4 |
| seismic | 5.1 | 4.6 | 4.8 | 5.3 | 4.8 | 4.8 | 5.3 |
| connect4 | 4.2 | 4.2 | 4.2 | 4.2 | 4.2 | 4.2 | 4.2 |
| protein | 13.8 | 11.8 | 10.8 | 15.6 | 13.2 | - | 13.8 |
| shuttle | 4.9 | 5.5 | 4.7 | 4.7 | 4.7 | 4.7 | 4.7 |
| sensorless | 20.6 | 13.7 | 11.4 | 11.4 | 11.4 | n.r. | 11.4 |

On sensorless the edge-form metric with the polar_sig step gives 11.4 where the clipped step gives 20.6 and the
normalized step 13.7; in the Kronecker shape of `pol_psig_k` the same step gave 18.7: the better metric and the
polar factor add up. On shuttle the gain is small on the two tuning seeds (4.7 against 4.9); the probe of 7.3
shows it on the spread (largest of eight seeds 4.95 against 21.25).

**7.6 Gap 1e-9 with a configuration selected for it** (tag `_e9`, tuning seeds, budget 60, engine `_pol_curv.py`,
tables `adam/dev2/polar/tables/abl_e9_<dataset>.txt`): the polar_sig step in the Kronecker shape reaches 1e-9 on
the ten dense datasets once `q` is selected for 1e-9 (w8a 24.6 against 33.2 for the clipped step; ijcnn1 5.9
against 4.3; codrna 5.0 against 4.3; sensorless 56.4 in the Kronecker shape). So the failures at 1e-9 of the
evaluator's cells come from the selection of `q` for 1e-6, not from the form.

**7.7 Is the cooldown automatic?** No. What was tried: the sign-adapted radius (fails, Section 9); Adam's ratio
with memory (does not cool, Section 0 item 4); the floor (removes the freezing, does not remove `q`). What the
probe suggests and was **not** tested: fixing `q` at a single value in [0.3, 0.5] for all datasets together
with the floor, leaving `lr` as the only tuned number (in the probe the selected `q` is 0.3 on seven datasets,
0.5 on two, 0.7 on w8a).


## 8. Rounding and determinism

The same code, configuration (`lr = 0.64`, `q = 0.5`, exponent rule, polar_sig, Kronecker, `beta1 = 0.9`) and seeds
0 and 1 on shuttle, run in two jobs on two nodes: 7.0 and 7.0 passes in one, 9.0 and 8.0 in the other (final gaps
6.8e-7 and 7.5e-7 on seed 0). The runs are deterministic given the seed on one machine (same job: identical); across
processor classes the linear algebra (eigendecompositions, the SVD of the polar factor) rounds differently and the
normalized steps amplify it, as README Section 7 records for `saga_muon`. Figures with a resolution of one pass
near the threshold can therefore move by one or two passes between the evaluator's tree and a rerun.

## 9. What failed (figures)

- **Sign-adapted radius (`hyper`) and gain (`hyperlin`)**, `a` in {0.01, 0.03, 0.1}, three starting values: reach
  on mushrooms (9.7), codrna (7.1), ijcnn1 (3.3), seismic (7.5), connect4 (5.2) only; final gaps of 5e-3 (phishing),
  6e-4 (protein), 0.14 (shuttle), 0.21 (sensorless) and a divergence on w8a. Reason (heuristic): once the
  estimator noise dominates, the sign of `<g_t, S_(t-1)>` is a fair coin and the log-radius is a random walk
  without drift.
- **Trust region with a tuned radius** (`lr` in {0.125, 0.5}, `rho` in {0.1, 0.3, 3}): fails on w8a, protein,
  shuttle, sensorless, connect4 (gaps 1.5e-4 to 0.39): these linear gains are 2 to 30 times the gains that the
  linear step tolerates on these datasets (0.015 to 0.06).
- **The pure polar step for two classes** (= normalized in the norm of `V`): 2 to 7 passes slower than the logit
  norm (Section 0, item 2), also with radii down to 0.0006.
- **One default pair for all datasets**: no (`lr`, `q`) of the grid is below the target on more than 6 of 10
  datasets on the tuning seeds (`python3 work/default_scan.py f_b0,f_b5,f_b7,f_b9,mixed`,
  `adam/dev2/polar/tables/default_scan.txt`); (0.64, 0.7) with `beta1 = 0.9` reaches on 10 of 10 but is below the
  target on 4. The default rule of the method files (`lr = 0.16 * 4^(psi^8)`, `q = 0.3 + 0.4 psi`) is a fit to these
  grids.
- **mnist** in the Kronecker shape (Section 4).

## 10. What was not checked

- lam = 1e-2/n: nothing of this lineage was run there (the evaluator's second scoreboard will say).
- The sparse datasets and mnist with the methods of this lineage: `pol_psig_k` and `pol_psig_b9` cannot run on
  sparse data; `pol_mf3_*` runs `mf_merge3`'s diagonal branch there, unchanged in code, but with 8 values of `lr`
  in the registered tuning instead of 24 (the second hyperparameter has no effect in that branch).
- Seconds: only the loop seconds printed by `dev_score.py` in the evaluator's tree (pool timings, indicative); the
  SVD of the (K-1) x d whitened first moment at every update is not charged in passes.
- No literature search was made by this lineage; no novelty claim. A polar step in a whitened metric is round
  one's `wcs_polar_strat` (covariance metric); Muon and Shampoo-type Kronecker metrics are prior art that
  `lit_matrix_family_sota.md` covers; none of these papers was reopened in this session.
- The unbiasedness of the mixed batch law and of the visit weights is inherited from the parent engines and was
  not retested.
- The ablation is on two seeds with grids of unequal size; no confidence interval is given for any cell.
- The rule `beta1 = 1 - 1/(K-1)`, the form, the box and the default rule were all chosen on the datasets they are
  scored on.

## 11. Files

Private copy: engines `adam/bench/methods/_pol_curv.py`, `_pol_mf3.py`; method files `pol_psig_k.py`,
`pol_psig_b9.py`, `pol_mf3_psig.py`, `pol_mf3_fl.py`; scripts `work/abl.py` (the grids of every batch),
`work/abl_table.py`, `work/summary.py`, `work/default_scan.py`, `work/check_same.py`, `work/check_mf3.py`,
`work/smoke.py`; raw runs `work/abl/<dataset>[_m3|_e9|_mn].jsonl` (not copied). Copies in the repository:
`adam/dev2/polar/` (engines, method files), `adam/dev2/polar/scripts/`, `adam/dev2/polar/tables/` (text tables).
