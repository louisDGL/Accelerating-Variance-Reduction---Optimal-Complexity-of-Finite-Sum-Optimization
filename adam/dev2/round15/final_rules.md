# The last choices of the method (25 December 2026, 18:30 to 19:15)

Printed name: **RampSAGA**. In the programs and in this folder: `grit`, or `psa` for the versions used during the design.

Development figures on opened data. Reads of the data (rows visited / n, plus every other look at the data) to the relative gaps 1e-2 / 1e-3 / 1e-6; median over the seeds, geometric mean over the problems, a gap that is not reached counts as 200 reads.
SMALL: 32 subsamples, ridge 1/n, 10 seeds. ILL: the same with the ridge 1e-2/n. BIG: 17 full sets, ridge 1/n, 5 seeds, 12 reads at most. HARD: ten synthetic problems (columns in different units, offsets, long rows, counts), 10 seeds or 70.
Reference code: `psa_r6.{c,py}` in this folder, options `ord=8,cut=0.6` for two classes and `ord=8,cut=0.6,B=16,grp=8,every=2` for more (`psa_r5` is the version before the last change below). The definition is
`adam/recognized/grit_rules.md`.

## 1. What was adopted on top of the rules R2

| choice | SMALL | ILL | HARD | BIG | decision |
|---|---|---|---|---|---|
| own step max(eta_i/2, eta_i - 1/L_i) instead of eta_i (3+y)/(6+y), y = eta_i L_i | 1.004/1.003/.982 | 1.005/.999/1.015 | 1.015/1.000/.975 | 1.009/1.009/.984 | adopted: same reads, simpler, and it meets the condition of the theorem for every step |
| average updated once every 32 visits | 1.001/.998/1.003 | .993/1.007/1.010 | 1.017/1.014/1.018 | 1.000/1.000/1.002 | adopted: cheaper |
| energy of the mean direction = squared norm of the mean row (coh = 1); L_i never below a tenth of its last value (mem = 0.1); renewals of the scales in the first pass from plain column sums (plain = 1) | see `adam/dev2/round8/hostile.md` | | | | adopted: safeguards against one very long row, free on the opened data |
| **evenly spaced visits** (row i comes back every 1/v_i pass, each visit moved by at most a quarter of this interval) instead of a fresh random order at each pass | .968/.922/.913 | .967/.953/.932 | .953/1.018/1.007 | .972/.968/.964 | adopted |
| drift and ridge once per 16 visits (two groups of eight) instead of 8, with evenly spaced visits | 1.002/1.000/1.001 | .998/1.000/1.000 | 1.020/1.028/.988, 697 of 700 runs against 700 | .999/.975/1.010 | adopted for more than two classes only: all the losses on HARD are on two-class problems |

**The last change (19:12): the own step is max(eta_i/2, eta_i - 0.6/L_i)** and not max(eta_i/2, eta_i - 1/L_i). The theorem for a step that grows (note of the agent `fitted`) asks that the part cut from
the own step, in units of 1/L_i, and the growth of the step per pass, in the same units, add up to at most one. The growth is 1/3, so the cut must stay below 2/3. The price is 2 to 3 percent of the reads
at the smallest gap; nothing is lost at the others.

| cut (1 = before) | SMALL, 10 seeds | ILL, 10 seeds | HARD, 20 or 40 seeds | BIG, 5 seeds |
|---|---|---|---|---|
| 1.5 | 1.000/1.001/.993 | 1.000/.996/.987 | .997/.989/.993 | 1.000/1.000/1.001 |
| 0.75 | 1.003/1.002/1.015 | 1.001/1.005/1.021 (278 runs of 320 at 1e-6 instead of 280) | 1.003/.984/1.017 | 1.000/1.000/1.009 |
| 2/3 | 1.002/.997/1.022 | 1.001/1.007/1.019 | 1.018/1.005/1.025 | 1.000/1.000/1.024 |
| **0.6 (adopted)** | 1.001/.997/1.028 | 1.003/1.009/1.027 | .994/1.008/1.032 | 1.011/1.000/1.029 |
| 0.5 | 1.001/1.001/1.049 | 1.006/1.015/1.035 | 1.005/.997/1.045 | 1.011/1.000/1.036 |
| 0.6, drift once per 16 visits | 1.001/.997/1.027 | .998/1.010/1.026 | 1.009/1.044/1.031, 398 runs of 400 (two-class problems) | .999/.981/1.031 |

## 2. What was refused

| change | result |
|---|---|
| power of the column scale chosen among five by a criterion | .996/.993/.971, 1.003/.991/.992, .983/1.000/.987, but HARD 1.000/.997/1.311 and 95 runs of 100 (kept in the sparse engine only) |
| power 1/2 of the column scale | HARD 1.95 times more reads, 76 runs of 100 |
| drift once per 32 or 64 visits, even spacing | HARD 1.099 and 1.183 at 1e-3; 99 and 89 runs of 100 |
| sixteen rows at the same point, even spacing | ILL 250 runs of 320 (280 with eight), HARD 84 of 100 |
| visits moved by half an interval (w = 1) or three eighths (w = .75) instead of a quarter | the same within 2 percent on SMALL, ILL, BIG |

## 3. The rules against the strongest tuned Adam, in reads (cut = 1, before the last change)

`adam_star.py`: thousands of configurations per problem, chosen for the reads and for this gap on seeds 0 to 6; both are reported on seeds 10 to 19, at most 100 passes. The method has no tuning. See `against_tuned_adam.md`.

| problems | fewer reads at 1e-2 | at 1e-3 | at 1e-6 | median ratio where both arrive |
|---|---|---|---|---|
| 30 subsamples prepared like the final test | 25 of 30 | 30 of 30 | 30 of 30 | .75 / .31 / .12 (Adam absent on 18 at 1e-6) |
| 7 whole CC18 tasks, opened | 1 of 7 | 7 of 7 | 7 of 7 | 1.26 / .50 / .06 (Adam absent on 5) |
| 11 development sets, whole | 4 of 11 | 8 of 11 | 11 of 11 | 1.25 / .74 / .16 (Adam absent on 7) |

At 1e-3 the three losses are mushrooms, ijcnn1 and codrna: many rows per unknown and an easy problem, where Adam needs less than one pass. Seconds are not in this page.
