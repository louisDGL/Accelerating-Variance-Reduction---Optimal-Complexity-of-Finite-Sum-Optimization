# Third session, lineage `thinned`: visiting fewer rows per pass

Started 24 Dec 2026, 19:11. Every figure is a **development result** (protocol, A4.2). Status labels: proved, derived,
numerical, heuristic, open, refuted. The note is written as the work goes; Section 0 is kept up to date.

## 0. Overview

(in progress; see Sections 2 to 4)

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
