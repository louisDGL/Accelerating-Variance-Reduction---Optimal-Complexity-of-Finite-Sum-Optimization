# Third session, lineage `thinned`: visiting fewer rows per pass

Started 24 Dec 2026, 19:11. Every figure is a **development result** (protocol, A4.2). Status labels: proved, derived,
numerical, heuristic, open, refuted. The note is written as the work goes; Section 0 is kept up to date.

## 0. Overview

**Asked.** After the first pass the table knows the curvature weight a_i = (1 - |p_i|^2) |x_i|^2 of every row; can the later
passes visit fewer rows?

**Found.**
1. The proposed rule (visit rate proportional to a_i, floor 0.1) is **refuted**, even with the weights of the solution: up
   to 1.9 times slower (Section 2). The age of a table entry counts exponentially, not linearly, because the iterate
   contracts by a constant factor per round.
2. The rule this suggests, **age 1 + log(mean a/a_i)/2**, works with the weights of the table, at no cost (Section 3): at
   the best step on each side it lowers the cost to 1e-6 by 15 to 29 % on shuttle, codrna, ijcnn1, rcv1 and realsim, 10 % on seismic, and by 28 % on
   mnist; it is level (within 8 %) on the other six datasets, where the rate is per gradient and not per round.
3. Fewer curvature rows (second idea): min(8 D, max(2 D, n/16)) instead of 8 D lowers mushrooms by 11 % and protein
   by 33 % (Section 4) and changes little elsewhere.
4. The method `th_log2` (strict; Sections 4 and 5) puts these on the common core with the exponent rule 1 - psi/2 and the gate
   of the lineage accel, and adds two safeguards against the edge of stability. In my registered runs it is below the
   target on 12 of the 13 datasets measured (Section 6; the mnist cell was run under the name th_log): **rcv1 5.003 and realsim 4.001, which all twelve tied leaders lose,
   are won; mushrooms (8.043 against 5.5) is lost.**

**Failed**: one visit law replacing the importance share psi/2; weights 1/pi_i; every change of the visit weight; shrinking
V. **Left**: rare long runs at the selected step (one seed of ten on w8a and on connect4), mushrooms, L read off the run
instead of fixed at 2, the ill-conditioned track.

## 1. Setting

Private copy made with `bash adam/tools/dev_copy.sh thinned`. Engine `_th_two.py` = `_msi_two.py` of the lineage
merge_simple plus the thinned order (switch `thin`; `thin = 0` gives the same crossings as `_msi_two.py` to the
printed digits on phishing, 3 steps x 2 seeds). Script `work/thexp.py <list.json> 60`, sent with
`adam/tools/cluster.py submit -c 4`.

**Kind of the figures of Sections 2 and 3**: one run per seed, tuning seeds (0, 1 or 0 to 3), cost = passes + matrix
passes at the crossing of 1e-6 (or 1e-9), interpolated log-linearly between checkpoints 0.25 pass apart; median over
the seeds, best `lr` of a grid of ratio 2 (the selected `lr` of the evaluator's cell of `msi_half_v2`, times 1/2, 1,
2). They are NOT registered figures (the registered checkpoints are 0.5 to 1 pass apart).

The order. Round 1 visits every row. From round 2 on, row i has a visit rate `pi_i <= 1` and is visited when the
running sum of its `pi_i` passes an integer ("credit": random phase, so the marginal probability is `pi_i` and the age
is at most `ceil(1/pi_i)`), or independently with probability `pi_i` ("pois"). The rows of the round, in the order of a
fresh permutation, are cut into batches, and `g_t = Gbar + lam W + (|U|/n) mean_B(D_i)` ("none") or with `D_i/pi_i`
("ht", unbiased).

## 2. First test: thinning with the weights of the solution (oracle)

Base: `msi_half_v2`. a_i = (1 - |p_i|^2) |x_i|^2 at the solution. Cells: cost to 1e-6 / to 1e-9. "share" = mean |S|/n of
the rounds after the first. Tables `adam/dev2/thinned/tables/e1*.txt`, `e2*.txt`, `e3*.txt` (seeds 0 and 1).

| dataset | base | rate max(0.1, a/mean a), credit, best of ht / none | same, floor 0.5 (none) | independent draws, floor 0.1 (best) |
|---|---|---|---|---|
| mushrooms | 10.50 / 14.58 | 9.57 / 16.30 | 10.80 / 15.50 | 9.66 / 17.63 |
| phishing | 9.11 / 16.33 | 11.04 / 18.37 | 8.47 / 15.45 | 13.40 / 28.38 |
| codrna | 3.13 / 4.81 | 5.82 / 8.03 | 2.94 / 4.67 | 7.79 / 24.95 |
| ijcnn1 | 3.58 / 5.87 | 4.90 / 7.99 | 3.00 / 5.06 | 5.07 / 17.42 |
| rcv1 | 5.89 / 9.38 | 7.60 / 12.64 | 5.09 / 7.83 (e4c) | 24.5 / 41.1 |
| connect4 | 5.28 / 21.25 | 6.50 / 19.91 | 4.90 / 19.90 (e4e) | 6.73 / 24.07 |

**The rule as proposed (rate proportional to a_i, floor 0.1) is refuted, oracle weights included**: it is up to 1.9 times
SLOWER, although a round costs only 0.4 to 0.7 of a pass. The leverage trace(H_i (H + lam I)^-1) in place of a_i does not
repair it (e2a).

Why (derived, first order, under a geometric decrease of the error by a factor rho per round). A row last visited T
rounds ago leaves in the table mean the error (1/n) H_i (W_t - W_{t - T}), of size about a_i rho^{-T} times the present
distance to the solution: the age enters EXPONENTIALLY, not linearly. These methods contract by a factor 3 to 10 per
round in distance, so a row of a tenth of the mean curvature that is skipped five times weighs more than all the others
together. Minimizing the cost sum_i 1/T_i under a bound on (1/n) sum_i a_i rho^{-T_i} gives, with L = log(1/rho),

    L T_i + 2 log T_i = const - log a_i,    that is, dropping the slowly varying term,   T_i = 1 + log(mean a / a_i)/L

for the rows below the mean: **the age may grow only like the logarithm of 1/a_i**. This is the "log law"
pi_i = 1/T_i (heuristic: the dropped term, the trace in place of the metric, L constant). It has no floor.

## 3. The log law with the weights of the table

a_i = kappa_i |x_i|^2 at the table point (free). Weights "none". Tables e4*.txt; four seeds on the first five rows, two
on the others. Best `lr` of the grid on each side.

| dataset | base 1e-6 / 1e-9 | log law, L = 2 | ratio at 1e-6 | share |
|---|---|---|---|---|
| mushrooms | 10.89 / 15.07 | 11.74 / 16.06 | 1.08 | 0.33 |
| phishing | 8.58 / 15.79 | 8.02 / 15.07 | 0.93 | 0.57 |
| shuttle | 8.68 / 11.57 | 6.20 / 9.57 | 0.71 | 0.55 |
| codrna | 3.08 / 4.62 | 2.44 / 3.97 | 0.79 | 0.67 |
| ijcnn1 | 3.59 / 5.86 | 3.06 / 4.81 | 0.85 | 0.66 |
| w8a | 15.05 / 31.82 | 14.63 / 31.69 | 0.97 | 0.24 |
| sensorless | 14.27 / 23.99 | 15.10 / 24.93 | 1.06 | 0.69 |
| protein | 19.89 / 36.76 | 19.23 / 36.49 | 0.97 | 0.87 |
| connect4 | 5.28 / 21.25 | 5.15 / 20.09 | 0.98 | 0.82 |
| seismic | 5.29 / 9.13 | 4.77 / 7.93 | 0.90 | 0.81 |
| rcv1 | 5.89 / 9.38 | 4.88 / 7.72 | 0.83 | 0.76 |
| realsim | 5.31 / 8.47 | 3.95 / 6.30 | 0.74 | 0.66 |

**Per round or per gradient?** Both occur, and the table tells them apart. Where the rate is limited by the staleness of
the table (codrna, ijcnn1, shuttle, seismic, rcv1, realsim) it is a rate per ROUND and a cheaper round pays. Where it is
limited by the number of updates (w8a: a round of 0.24 n gives the same cost as a round of n; protein, sensorless,
mushrooms, connect4 at the exponent 1/2) it is a rate per GRADIENT and thinning changes nothing, for better or worse.

Refuted: one law replacing the importance share psi/2 (visit rates above 1 for the heavy rows, laws "mix" and "one", no
importance refreshes): shuttle and sensorless do not reach (e4a, e4j, e6). The share psi/2 stays.

## 4. The assembled method `th_log` (strict)

Decisions, all on seeds 0 to 3 (tables e5 to e14); cost to 1e-6 at the best `lr` of the grid on each side.

- Exponent 1 - psi/2 in the matrix shapes instead of 1/2: the log law still helps or is neutral (e5a, e5e, e5g): codrna
  2.44 -> 2.30, ijcnn1 3.65 -> 3.35, phishing 7.31 -> 6.41, seismic 5.51 -> 4.90, connect4 5.28 -> 4.94, protein 16.3 ->
  14.9, mushrooms 9.48 -> 9.70. The constant L: 1, 2, 3 are close (e5, e12); 2 is kept; 1 is better on the sparse data
  (e8: rcv1 4.51 against 4.88, realsim 3.58 against 3.86) and worse on connect4 and mushrooms (e12).
- The gate of the lineage accel, on top of the log law: large on w8a (14.18 -> 9.04 on two seeds; the gate without thinning
  has 13.76: both are needed), phishing 6.38 -> 5.60, mushrooms 9.36 -> 8.15; shuttle needs it (without it no `lr` of the
  upper half of the grid reaches); it costs 0.9 on seismic, 0.5 on connect4 and 1.6 on sensorless (e9).
- **Second idea of the task: fewer curvature rows.** 2 rows per dimension instead of 8 (e7, e11): mushrooms 8.30 -> 7.37,
  protein 13.93 -> 9.30, sensorless 12.02 -> 10.91, phishing and shuttle level; but w8a then FAILS on two seeds of three
  (600 rows; 11.07 with 2400). The law 0.1/n + 0.9 a/sum(a) instead of the half-half mixture brings nothing reliable. Rule kept: min(8 D,
  max(2 D, n/16)) rows: 8 per dimension where they are cheap. Below 2 per dimension: codrna, shuttle degrade (e7).
- Not kept (no gain, e13, e14): curvature rows read at the table points (free of gradients, stale), 2 times instead of 4
  times the rows at update 0, a slower clock, a faster clock, V rescaled between feeds by the table diagonal.
- mnist (e10, two seeds): diagonal shape 14.0 without thinning, 10.0 with it.

Checks (`work/chk.py`, phishing and sensorless, 3 passes, seed 0): `_th_two.py` with PLAIN_ADAM gives the iterates of
`adam.py` exactly (difference 0), with the options of `msi_half_v2` those of `_msi_two.py` (difference 0); `th_log` is
deterministic; the residuals counted independently equal the charge.

### 4.1 Registered procedure, my driver, ten reporting seeds (`drive.py`, `dev_score.py --methods th_log`)

| dataset | target | th_log | reach |
|---|---|---|---|
| rcv1 | 5.5 | 5.003 | 10/10 |
| realsim | 5.501 | 4.001 | 10/10 |
| mnist | 14 | 10 | 10/10 |
| mushrooms | 5.5 | 45.99 | 8/10 |

rcv1 and realsim are two of the three datasets that all twelve tied leaders lose.

**mushrooms shows a defect of th_log.** The cost is flat in `lr` from 0.6 to 2.4 (7.0 to 7.5 on the tuning seeds), the
two tuning seeds select 2.2, and at that step 4 or more of the ten reporting seeds diverge for a while. Reach counts on seeds 0 to 9
(e15): 10/10 up to `lr` = 1.1 with a median 7.9, 9/10 at 1.56 and 2.2, 7/10 at 3.1. The same method without thinning: 10/10 at
1.56, 8/10 at 2.2, 5/10 at 3.1: thinning is not the cause.

## 5. `th_log2`: two safeguards against the edge of stability

The defect of Section 4.1 is general: the cost is flat in `lr` up to the edge of stability, so a tuning on two seeds can
select a step at which other seeds diverge for a while (evaluator's cells of th_log: mushrooms 45.99 with 8/10, shuttle
12.88 with a worst seed at 43.07). What was tried, seeds 0 to 7 at 1 to 4 times the best step (e15 to e26):

| change | outcome |
|---|---|
| clip of the step at a root-mean-square logit change 1, 0.5, 0.25 | does not remove the failures, costs up to 2 passes (e15, e16) |
| visit weight (u/n)^2, (u/n)^3, u/(2n), u/(4n), SAG's 1/n | slower everywhere or level; SAG's weight fails on five datasets (e20, e21) |
| V shrunk towards its exact table diagonal, or rescaled to it | phishing, shuttle, sensorless two to four times slower (e23) |
| 1 - p_{i,y_i} in place of kappa_i in a_i; a_i + 0.1 mean kappa |x_i|^2 | level (e17, e18, e19) |
| importance share 0.45 (connect4), 0.25 (w8a) | steadier, about 1 pass slower on connect4 (e19, e22) |
| **lr <= 1 in the matrix shapes** (never longer than a Newton step at exponent 1) | mushrooms and shuttle: every seed reaches whatever the `lr` proposed (e18) |
| **halving test at the end of a round** | below |

Halving test (free): nu = <G, P(V) G>, G = Gbar + lam W read off the table; if nu > 3 x (its smallest value so far) and nu
has not halved since the round before, lr <- lr/2. Seeds reaching at twice the best step (e16, e26): sensorless 1/8 at 0.87
without; 6/6 at 0.74 with. connect4 at 0.13: 6/8 -> 8/8. w8a at 0.154: worst seed 31.95 of eight -> 10.50 of six. Not repaired: connect4 at 0.18
(3/8), w8a at 0.22 (1/6), and one seed of six fails on w8a at 0.109. The factor 3 against 10: level. It is a heuristic, with no proof of anything.

connect4 fails above `lr` = 0.06 with AND without thinning (e17: 7/8, 6/8, 6/8 at 0.065, 0.091, 0.13 in both): the
sampled matrix underestimates the curvature along rare features. A longer memory of V (beta2 = 0.8) repairs it there (e22)
but slows shuttle and mushrooms (e7).

## 6. Registered procedure, `th_log2`, my driver (ten reporting seeds; passes + matrix passes; median [min, max])

`python3 adam/bench/drive.py submit --stage A --methods th_log2 --only ...`, read from the result cells. "Best leader" = the
smallest figure among acc_ms_gate, ms_adam_one_v2, mf_merge4, mf_merge5, pol_mf3_fl and msi_half_v2 (evaluator, scoreboard of 19:08).

| dataset | target | best leader | th_log2 to 1e-6 | reach | to 1e-9 (reach) | default rule, 1e-6 (reach) |
|---|---|---|---|---|---|---|
| mushrooms | 5.5 | 6.414 | 8.043 [7.482, 8.051] | 10 | 11.34 (10) | 11.34 (10) |
| phishing | 12.54 | 5.989 | 7.352 [6.254, 9.004] | 10 | 13.33 (10) | 5.714 (10) |
| codrna | 4.501 | 2.205 | 2.516 [2.013, 3.017] | 10 | 4.018 (10) | 2.515 (10) |
| shuttle | 74.61 | 4.154 | 5.723 [5.718, 7.768] | 10 | 8.791 (10) | 11.87 (10) |
| ijcnn1 | 5.502 | 2.763 | 3.051 [3.049, 3.051] | 10 | 5.064 (10) | 4.058 (10) |
| protein | 32.75 | 10.83 | 11.57 [9.705, 12.84] | 10 | 24.32 (9) | 13.93 (10) |
| w8a | 20.68 | 11.13 | 10.59 [10.04, inf] | 9 | 24.57 (9) | 12.17 (8) |
| seismic | 10 | 4.288 | 6.306 [5.787, 6.307] | 10 | 10.4 (10) | 6.301 (10) |
| connect4 | 7.085 | 4.176 | 5.273 [5.271, 89.06] | 10 | 8.838 (9) | 5.272 (10) |
| sensorless | none reaches | 8.627 | 13.67 [11.95, 17.72] | 10 | 23.82 (10) | 17.75 (10) |
| rcv1 | 5.5 | 6 | **5.003** [5.001, 5.005] | 10 | 7.504 (10) | 11 (10) |
| realsim | 5.501 | 5.501 | **4.001** [4, 4.002] | 10 | 6.001 (10) | 6.001 (10) |
| mnist (cell of th_log, same code path in the diagonal shape) | 14 | 12 | 10 [10, 11] | 10 | 19 (10) | 16 (10) |

The evaluator's cells of th_log2 that exist at 22:07 (phishing, ijcnn1, protein, seismic) are identical to these.

Reading: th_log2 wins the most datasets but it is NOT the lowest method on the dense ones: the best leader, a different
method from row to row, is lower on nine of the ten. The gain of th_log2 is on the sparse data, mnist and w8a. The log law is a
change of the row order and can be put into the other engines; that was not done.
On phishing the default rule beats the tuned step: with two tuning seeds and checkpoints one half to one pass apart, the
selection picks a step to the right of the best one.

## 7. Few rows: random subsamples of 3,000 rows (`work/small.py 3000`)

The fresh datasets have few rows; none was opened. Random subsamples (seed 123) of the development datasets, lam = 1/3000,
features rescaled; tuning seeds 0 to 3; cost to 1e-6 interpolated, median (worst); budget 60 passes. "Best" = best `lr` of a grid of
ratio 2 with 11 values. "Range" = the values of `lr`/best at which all four seeds reach (the extremes; the values between
them were not checked one by one).

| dataset | th_log2 default | acc_ms_gate default | th_log2 best | th_log2 without thinning, best | acc_ms_gate best | range th_log2 | range acc_ms_gate |
|---|---|---|---|---|---|---|---|
| codrna | 6.64 (7.22) | 12.10 (12.56) | 4.59 (5.27) | 4.89 (6.68) | 7.51 (8.21) | 0.008 to 4 | 0.03 to 4 |
| ijcnn1 | 8.36 (9.42) | 12.12 (12.41) | 6.81 (7.23) | 8.40 (8.41) | 8.39 (9.00) | 0.06 to 32 | 0.016 to 1 |
| phishing | 8.48 (8.73) | 16.47 (20.03) | 7.69 (8.28) | 10.83 (11.53) | 12.31 (12.43) | 0.06 to 32 | 0.03 to 4 |
| shuttle (5 classes left) | 13.77 (one seed fails) | 18.11 (19.71) | 12.02 (23.79) | 11.95 (25.01) | 17.96 (37.39) | 0.25 to 1 | 0.13 to 2 |
| mushrooms | 17.13 (17.59) | 27.66 (28.09) | 10.44 (26.46) | 10.53 (13.94) | 11.31 (16.87) | 0.06 to 8 | 0.03 to 1 |
| seismic | 20.50 (21.12) | 41.50 (43.10) | 16.70 (20.90) | 20.66 (28.77) | 20.44 (20.61) | 0.25 to 16 | 0.06 to 1 |
| connect4 | 18.91 (19.82) | 30.59 (33.86) | 15.90 (16.04) | 17.33 (18.97) | 23.23 (23.42) | 0.13 to 2 | 0.13 to 2 |
| w8a | 44.32 (57.14) | 79.52 (one seed fails) | 27.47 (35.90) | 49.69 (62.98) | 43.17 (51.21) | 0.5 to 1 | 0.25 to 1 |
| sensorless | 63.06 (63.17) | fails | 23.36 (23.58) | 23.63 (24.91) | 29.88 (30.85) | 0.13 to 4 | 0.25 to 1 |
| realsim | 24.15 (24.31) | **10.52** (12.74) | 8.47 (8.53) | 8.73 (9.69) | 10.52 (12.74) | 0.25 to 1 | 0.25 to 16 |

With 3,000 rows th_log2 is below acc_ms_gate on the ten datasets that finished at the best step (by 7 to 39 %), and at the default rule on
the nine dense ones (by 23 to 51 % where acc_ms_gate reaches), not on realsim: the default 0.4 of the diagonal shape is too small there (24.15
against 10.52), as it is on rcv1 (11 passes against 5.003 tuned). Part of it is thinning (best step: 44 % on w8a, 28 % on phishing, 19 % on ijcnn1 and seismic, 8 % on connect4, 6 % on codrna, level on shuttle and
mushrooms); the rest is the cheaper curvature sample (acc_ms_gate draws at least 1,024 rows per feed, a third of these data) and the safeguards.
protein and rcv1 were in the list and did not finish in the time of the job.
The stable range of th_log2 is NARROWER than that of acc_ms_gate on shuttle, w8a and realsim.

## 8. Not checked

The ill-conditioned track (lam = 1e-2/n); the log law inside the engines of the other lineages (pol_mf3_fl, mf_merge5,
sd_gate); L estimated during the run; loop seconds on a quiet machine; the contraction factor per round behind the
derivation was not measured directly; prior art for a logarithmic visit law (no literature search was made: novelty is not claimed). The heuristic law has no convergence proof.
