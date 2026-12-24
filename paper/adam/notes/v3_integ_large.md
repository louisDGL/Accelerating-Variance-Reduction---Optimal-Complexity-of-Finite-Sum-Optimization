# Integrator "large": branch L (dense data, many updates per pass)

Development note, night of 24 December 2026, written while the work goes. Every figure is a development result. Cost = passes + matrix
passes to a relative gap of 1e-6, lambda = 1/n, batch 128, interpolated between checkpoints 1/8 pass apart (the registered grid gives up to half a pass
more). "8 seeds" = seeds 0 to 7, one run each; [x] = worst seed that reaches; "2/8 fail" = seeds that do not reach within the budget of the run (18 to 40 passes).
Code: `adam/dev2/integ_large/` (`_al_1.py` the engine, `al_1.py` the method file, `work/` the scripts and the lists of settings).

## Ready to take (for integrator "one")

**`al_1` (engine `_al_1.py`) replaces `sd_lean` everywhere in the dense matrix shape, and replaces (F) for every problem with more than two classes, small ones and
protein included.** Entry: `run_al(prob, {"c": 0.12}, seed, rec, opts)`, with `opts = {}` in general and `opts = {"heavy": 1e-6, "ltr": True, "kron": 1024}` when
n <= 20 (K-1) d. One hyperparameter c, default 0.12, flat from 0.06 to 0.24. **Keep (F) for K = 2 with n/d below about 1,000** (w8a, mushrooms, phishing, px_w8a2k, px_codrna3k: (F) is
1.1 to 2 times faster); on codrna and ijcnn1 `al_1` is ahead (2.4 and 2.7 against 2.9 and 3.4). Submitted to the evaluator at 23:16 (1224-231624_integ_large_al_1).

@@TABLE@@

## 1. Why some seeds of sd_lean are slow (question 1)

Three slow runs were followed update by update (exact gradient and exact curvature recomputed from the data, for the diagnosis only).

- **shuttle, seed 4 (31 passes instead of 5).** After pass 2 a single row makes 50 to 98 % of the squared error of the table, twenty rows all of it. These rows are
  long (|x_i|^2 is 50 to 130 times the mean) and were saturated at both visits: kappa_i goes from 1e-4 to 1e-13 while the row FLIPS from one confident class to another.
  Read with the visit weight, a flipped row kicks the iterate (on that update the error of g is 10 to 1,000 times that of the table). The implicit own-row
  step should damp the kick but does not: it is one Newton step taken at the present point, where the curvature of a saturated row is zero. At the same time the step
  is too long in one direction: lr max eig(PH) reaches 1.5 to 7.9 on these updates, against a median of 0.05.
- **w8a (7 seeds of 10 at the default).** The rows that matter are not the long ones: they are short rows with rare features (|x_i|^2 between 0.1 and 2 times the mean) whose
  influence on themselves is 5 to 60 times what the length says. One such row, flipped and not visited again for 1.5 passes, holds the gap at 9e-4.
- **sensorless.** Rows 1,100 to 1,700 times longer than the mean are read at almost every update and still make nearly the whole error; their curvature
  switches between 1e-7 and 0.5 from one visit to the next. V misses their direction when they are saturated at the refresh.

So the first suspect of the brief (a row is too old for the distance travelled) is only a part of the answer: on sensorless the bad rows have age 1. What is missing is
the damping of a flip, a bound on the step along the top direction of V, the true sensitivity of a row, and the curvature of the few extreme rows.
Cures, one at a time, in sd_lean's engine (8 seeds): the cap of the step alone brings the worst shuttle seed from 31 to 5.6 at c = 0.06 and 0.12; the exact own-row solution alone
repairs connect4 at c = 0.24 (2/8 fail and one seed at 46, then 4.5 to 5.0 on 8/8) but leaves 1 to 3 slow shuttle seeds; the measured sensitivity
repairs w8a at c = 0.12 (6/8 fail, then 9.3 to 10.8 on 8/8).

**The radius rule** (a row is read again when the travel since its last visit exceeds tau (1 + log(1/(2 kappa_i))) / ell_i, and the step is limited accordingly) was put in the new engine
in place of the importance rows; 8 seeds:

| | shuttle | sensorless | w8a |
|---|---|---|---|
| tau = 1 | 5.71 [6.1] | 8/8 fail | **8.13 [9.0]** |
| tau = 2 | 4.71 [4.9] | 21.0 [22.4] | 8.60 [10.1] |
| importance rows (same engine) | **3.97 [5.6]** | **7.82 [8.6]** | 16.2 [17.0] |

It removes the slow seeds too, and it is the right rule for w8a, but it is slower on shuttle and unusable on sensorless, where nearly every step is clipped by the few rows whose radius
is tiny. Refuted as a general rule for K > 2; confirmed for w8a.

## 2. The first pass of (F) in branch L (question 2)

No, not for every dataset. In sd_lean's engine at c = 0.06 (seeds 0 to 3): the exponent that starts at 1/2 and grows with the rows seen (`pm`) helps codrna
(3.09 to 2.35), hardly protein and connect4, and makes one w8a seed fail; the whole set (`pm`, `a0`, `trav0`, `ridge0`) helps protein (13.3 to 11.8) and codrna but
hurts shuttle, sensorless and w8a (2/4 fail); `forget` hurts everywhere. In the new engine `pm` changes nothing by more than 3 %. One idea of (F) is kept: V is fed by rows already
visited, so that no gradient is paid for it, and the stored curvature is scaled by n / rows seen during the first pass.
What makes the default close to the tuned figure is not the first pass but the cap of the step and the exact own-row solution: between c = 0.06 and 0.24 the figures of `al_1`
move by less than 25 % on seven datasets of eight, while sd_lean loses seeds on shuttle, connect4 and w8a at 0.24.

## 3. Paying the curvature of the few heavy rows (question 3)

A row is heavy when kappa_i q_i exceeds three times its mean. At the end of a run they are 0.3 % of the rows on shuttle and 1.2 % on connect4; over a whole run 0.1 to 0.2
(row, pair) payments per row, that is 0.1 to 0.2 matrix passes in all.

- It allows a larger exponent, 1 - psi/3 instead of 1 - psi/2, with a gain on the datasets with extreme rows (seeds 0 to 5, V refreshed every half pass): sensorless 11.9 to 7.8, shuttle 4.9 to 4.0; no change on
  connect4, seismic, protein, codrna. Without the payments the same exponent gives sensorless 15.9 (2/6 fail) and shuttle 7.0 (1/7 fail).
- **It does not allow the exponent 1**: 6/6 seeds of shuttle and of sensorless fail. 1 - psi/4 already loses a w8a seed and has a sensorless seed at 12; 1 - 0.15 psi fails on sensorless.
- Longer steps are possible but no longer needed: c = 0.48 runs (shuttle 4.0, sensorless 7.0 with 2/7 fail) without being faster than 0.12.
- Paying more rows (threshold 1 instead of 3) is worse on the large datasets (seismic 6.3 instead of 4.9), and paying all of them is 1.5 to 2 times slower (question 4).

## 4. One engine for everything? (question 4)

**Yes for K > 2, no for K = 2.** The engine is the same with two levels of payment: the heavy rows only, or every row.

| K > 2 | rows per unknown n/((K-1)d) | heavy rows only | every row | (F), brief or my runs |
|---|---|---|---|---|
| px_protein2k | 2.8 | 68.5 [70.2] | **14.7 [15.2]** | 12.2 to 13 |
| px_sensorless2k | 4.2 | 31.6 [38.3] | **21.3 [21.8]** | 46 to 61 |
| px_connect2k | 7.9 | 22.5 [24.3] | **10.6 [11.1]** | 11.1 to 11.4 |
| px_shuttle2k | 37 | **6.6 [7.5]** | 13.9 [14.5] | 9.4 to 10.1 (7.0 with the weighted measure of movement) |
| shuttle | 805 | **3.97 [5.6]** | 7.6 [8.0] | 18; 4.7 with the weighted measure |
| sensorless | 122 | **7.8 [8.6]** | 14.1 [14.2] | not within 18 passes |
| connect4 | 214 | **3.24 [3.3]** | 5.1 | 6.1 to 7.3 |
| seismic | 788 | **4.9 [6.1]** | 7.0 | 8.3 |

(seeds 0 to 3 on px, 0 to 7 for "heavy rows only" on the large datasets, 0 to 2 for "every row" there; V refreshed every half pass.) The switch at n = 20 (K-1) d lies between 8 and 37. When every row is paid
the exponent no longer matters (1 gives 10.4, 21.3, 14.6 on the first three) and neither do the regression coefficient, the scaling of H, the sensitivity
(all within 5 %); the exact own-row solution matters on px_sensorless2k only (24 without); the cap of the step is indispensable (4/4 fail without it on every problem), since it IS the step law there:
lr = 1 / max eig(V P).

For K = 2 the engine stays behind (F) with any setting I tried, the radius rule included: mushrooms 6.0 to 6.9 against 3.7, phishing 3.8 to 5.0 against 3.6, px_w8a2k 12 to 27 against 9.9,
px_codrna3k 3.6 to 4.4 against 3.4, w8a 8.1 to 14 against 6.1 to 8.7. Reason not established (candidates: the first pass of (F), its step of a constant length per pass).

@@REST@@
