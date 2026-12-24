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
