# Adam's best chance at high precision (development measurement, 25 December 2026)

Every figure is a development result: ct_adam10 was designed on these datasets. "ct" = ct_adam10. All problems are convex and linear in the parameters.

## Overview
1. **Passes, lam = 1/n.** With independent batches (the batches of `adam.py`) and the best of three tuned schedules, Adam reaches 1e-6 within 100 passes on 1 dataset of 13 (mushrooms, 90.5 passes, 8 seeds of 10)
   and 1e-9 on none. The protocol's assumption "Adam does not reach 1e-6" is thus nearly right for that Adam, but it had not been measured, and it depends on the batches (point 2).
   ct_adam10 needs fewer passes than the best Adam on 13 of 13 at 1e-3, at 1e-6 and at 1e-9.
2. **Random permutations matter more than the choice between the exponential and the cosine schedule.** One permutation per pass instead of independent batches lowers Adam's smallest gap by a factor of at least 3.7 on 10 of the 12 datasets where both were run (up to 92 on ijcnn1; 1.6 on sensorless, none on mushrooms; best of the exponential and cosine schedules that were run on each side; table 1c); Adam then reaches 1e-6 on 2 of 13
   (mushrooms 51.5 passes, ijcnn1 23.5) and just misses it on codrna (5 seeds of 10) and connect4 (1.6e-6). At lam = 1e-2/n, with 8 datasets finished, it reaches 1e-6 on 3 (ijcnn1,
   seismic, connect4). A fair final test must therefore include Adam on permutations: one shuffle per epoch is also common practice (not verified at a source here).
3. **At 1e-3 the advantage in passes shrinks when Adam is tuned properly.** Ratio (Adam passes)/(ct passes), geometric mean: 6.9 over 12 datasets with the three schedules, 4.7 over 13 with every variant (smallest 1.3 on
   ijcnn1, 1.4 on mushrooms; largest 14 on protein). At lam = 1e-2/n Adam needs fewer passes than ct on mushrooms (1.5 against 2.0).
4. **Seconds, batch 128, one machine.** To 1e-3 the best Adam is faster than ct on 10 of 13 datasets; ct is faster on rcv1 and realsim (clearly) and level on seismic (0.297 s against 0.300 s). To 1e-6
   ct is faster than Adam on 13 of 13 (Adam does not get there, except on mushrooms, and on ijcnn1 with permutations, where ct is still faster in the second job). But L-BFGS or SAGA is faster than ct on 8 of 13 at 1e-6, and at
   least one of Adam, SAGA, L-BFGS is faster than ct on 13 of 13 at 1e-3. Within the budget of 100 passes ct is the fastest of the four at 1e-6 on codrna, shuttle, w8a, protein, sensorless, but protein is an effect of the budget: L-BFGS needs 165 passes there,
   about 1.5 s against 4.9 s for ct. With a longer budget L-BFGS needs 142, 156 and 442 passes on shuttle, w8a and sensorless, about 0.9, 3.3 and 7.0 s, more than ct (0.44, 1.8, 4.4 s). So ct stays first of the four on 4 of 13.
   For Adam the budget does not explain the failures: on protein, sensorless and mnist, where 100 passes of Adam cost less time than ct, 500 passes (more time than ct) do not reach 1e-6 either (point 6).
5. **A larger batch helps ct in seconds, not enough at 1e-3.** On the nine datasets timed at both batches on the same machine, ct reaches 1e-6 between 1.05 and 1.98 times faster at batch 1024 than at 128. At 1e-3 and
   batch 1024 ct is faster than Adam at 1024 on 4 of 9 (mushrooms, shuttle and seismic by at most 10 %, rcv1 clearly); on mushrooms Adam at batch 128 is faster than both.
6. **Five times the passes** (500, two seeds, small grid) brings Adam to 1e-6 only on codrna and ijcnn1 of the 10 datasets tried (all but mushrooms, rcv1, realsim).

So the claim that these data support is: at lam = 1/n, fewer passes than Adam on all 13 datasets, and less time than Adam when high precision (1e-6) is wanted; not "faster than Adam" at 1e-3, and not "fastest method" at 1e-6.

## What was run
- Adam as in `adam/bench/methods/adam.py` (beta 0.9 and 0.999, eps 1e-8, batch 128), two tuned numbers each: the initial step and one parameter of the schedule.
  `adam_exp`: lr q^passes; `adam_inv`: lr / (1 + passes / t0); `adam_cos`: cosine to zero at T passes (at most 100). Engine: `_adam_fair.py`.
- Check of the loop: with t0 = 1 pass `adam_inv` gives the iterates of `adam.py` bit for bit (phishing, mushrooms, rcv1; seed 10; 5 passes).
- Tuning: procedure of the harness (24 configurations plus the counted extension, 34 at most seen; seeds 0 and 1; then seeds 10 to 19; budget 100 passes).
- Added to give Adam more chances: `_t3` = the same three schedules selected at 1e-3 instead of 1e-6; `_rr` = one random permutation per pass instead of independent
  batches; `amsgrad_exp` = AMSGrad with the exponential schedule.
- Departures from the registered procedure, all in favour of Adam: (a) the box of the step is centred on 0.02, near the middle of the steps already selected for adam.py on these datasets,
  not on the default 1e-3; (b) the stall rule of the tuning is off (`--no-stall`), because a slow cosine looks stalled at first; (c) the best variant is taken per
  dataset AND per target after seeing the reporting seeds, separately for passes and seconds; ct has one configuration for all targets.

## Table 1: passes, three schedules with independent batches (the registered kind of batches), plus adam.py at 1e-3
Median over ten seeds of the first checkpoint at or below the gap; "-" = fewer than 6 seeds of 10 reach it. ct: stored cells of the evaluator, gradient passes + matrix
passes. Seconds here come from pools on various machines: indicative only.

| dataset | Adam passes 0.001 | ct passes 0.001 | Adam s 0.001 | ct s 0.001 | Adam passes 1e-06 | ct passes 1e-06 | Adam s 1e-06 | ct s 1e-06 | Adam passes 1e-09 | ct passes 1e-09 | Adam s 1e-09 | ct s 1e-09 | best gap Adam | schedule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 3.26 (cos) | 1.79 | 0.0166 | 0.349 | 90.5 (exp) | 3.75 | 0.464 | 0.617 | - (0/10) | 5.1 | - | 0.854 | 4.6e-07 | adam_exp lr=0.538 q=0.925 |
| phishing | 17.5 (adam) | 1.89 | 0.0621 | 0.13 | - (0/10) | 3.77 | - | 0.228 | - (0/10) | 4.9 | - | 0.291 | 7.8e-05 | adam_exp lr=0.0238 q=0.925 |
| codrna | 3.75 (adam) | 1.88 | 0.0847 | 0.704 | - (0/10) | 1.88 | - | 0.706 | - (0/10) | 3.12 | - | 1.24 | 3.7e-06 | adam_exp lr=0.0673 q=0.906 |
| shuttle | 26.5 (adam) | 1.88 | 0.38 | 0.506 | - (0/10) | 4.37 | - | 1.26 | - (0/10) | 5.61 | - | 1.62 | 5.8e-05 | adam_exp lr=0.538 q=0.906 |
| ijcnn1 | 4 (inv) | 1.87 | 0.106 | 0.196 | - (0/10) | 2.5 | - | 0.271 | - (0/10) | 3.74 | - | 0.438 | 1.2e-05 | adam_exp lr=0.00841 q=0.906 |
| protein | - (3/10) | 5.07 | - | 8.39 | - (0/10) | 8.74 | - | 10.1 | - (0/10) | 10.4 | - | 11.3 | 1.0e-03 | adam_inv lr=0.0119 t0=0.157 |
| w8a | 21 (inv) | 3.66 | 1.73 | 4.69 | - (0/10) | 6.24 | - | 7.95 | - (0/10) | 8.5 | - | 10.1 | 1.5e-04 | adam_exp lr=0.00595 q=0.94 |
| seismic | 35.5 (inv) | 1.87 | 1.61 | 0.473 | - (0/10) | 4.37 | - | 0.983 | - (0/10) | 6.24 | - | 1.41 | 1.2e-04 | adam_exp lr=0.0673 q=0.906 |
| connect4 | 10 (adam) | 2.5 | 0.53 | 2.83 | - (0/10) | 4.38 | - | 5.4 | - (0/10) | 6.25 | - | 7.81 | 4.6e-05 | adam_exp lr=0.000526 q=0.94 |
| sensorless | 50 (exp) | 5.7 | 3.85 | 18.3 | - (0/10) | 8.18 | - | 27.4 | - (0/10) | 11.3 | - | 37.3 | 4.2e-04 | adam_cos lr=0.0238 T=127 |
| rcv1 | 47 (adam) | 2 | 9.71 | 2.1 | - (0/10) | 4.5 | - | 4.66 | - (0/10) | 6.5 | - | 6.67 | 4.0e-04 | adam_exp lr=0.0238 q=0.94 |
| realsim | 22 (adam) | 2 | 7.3 | 0.813 | - (0/10) | 3.5 | - | 1.4 | - (0/10) | 5.5 | - | 2.14 | 3.1e-04 | adam_exp lr=0.0042 q=0.953 |
| mnist | 42.5 (adam) | 3.77 | 7.26 | 26.9 | - (0/10) | 6.75 | - | 92.5 | - (0/10) | 8.87 | - | 150 | 1.9e-04 | adam_exp lr=0.0238 q=0.925 |
0.001: passes Adam better 0, ct better 13; pool seconds Adam better 9, ct better 4; neither reaches 0
1e-06: passes Adam better 0, ct better 13; pool seconds Adam better 1, ct better 12; neither reaches 0
1e-09: passes Adam better 0, ct better 13; pool seconds Adam better 0, ct better 13; neither reaches 0

## Table 1b: the same with every variant tried (* = selected at 1e-3). More variants per dataset: more in favour of Adam
| dataset | Adam passes 0.001 | ct passes 0.001 | Adam s 0.001 | ct s 0.001 | Adam passes 1e-06 | ct passes 1e-06 | Adam s 1e-06 | ct s 1e-06 | Adam passes 1e-09 | ct passes 1e-09 | Adam s 1e-09 | ct s 1e-09 | best gap Adam | schedule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 2.5 (cos_rr) | 1.79 | 0.0155 | 0.349 | 51.5 (cos_rr) | 3.75 | 0.304 | 0.617 | - (0/10) | 5.1 | - | 0.854 | 4.6e-07 | adam_exp lr=0.538 q=0.925 |
| phishing | 9.01 (exp*) | 1.89 | 0.0621 | 0.13 | - (0/10) | 3.77 | - | 0.228 | - (0/10) | 4.9 | - | 0.291 | 1.5e-05 | adam_cos_rr lr=0.0168 T=127 |
| codrna | 3.75 (exp*) | 1.88 | 0.0847 | 0.704 | - (5/10) | 1.88 | - | 0.706 | - (0/10) | 3.12 | - | 1.24 | 9.9e-07 | adam_cos_rr lr=0.0168 T=127 |
| shuttle | 11 (exp*) | 1.88 | 0.345 | 0.506 | - (0/10) | 4.37 | - | 1.26 | - (0/10) | 5.61 | - | 1.62 | 1.0e-05 | adam_cos_rr lr=0.0951 T=127 |
| ijcnn1 | 2.5 (exp*) | 1.87 | 0.0914 | 0.196 | 23.5 (exp_rr) | 2.5 | 0.469 | 0.271 | - (0/10) | 3.74 | - | 0.438 | 1.3e-07 | adam_cos_rr lr=0.0021 T=63.5 |
| protein | 71.5 (exp_rr) | 5.07 | 2.13 | 8.39 | - (0/10) | 8.74 | - | 10.1 | - (0/10) | 10.4 | - | 11.3 | 1.8e-04 | adam_cos_rr lr=0.0476 T=127 |
| w8a | 15 (exp*) | 3.66 | 1.56 | 4.69 | - (0/10) | 6.24 | - | 7.95 | - (0/10) | 8.5 | - | 10.1 | 1.3e-05 | adam_exp_rr lr=0.00841 q=0.94 |
| seismic | 12 (exp*) | 1.87 | 0.897 | 0.473 | - (0/10) | 4.37 | - | 0.983 | - (0/10) | 6.24 | - | 1.41 | 1.0e-05 | adam_cos_rr lr=0.0673 T=127 |
| connect4 | 4.5 (exp*) | 2.5 | 0.448 | 2.83 | - (0/10) | 4.38 | - | 5.4 | - (0/10) | 6.25 | - | 7.81 | 1.6e-06 | adam_cos_rr lr=0.000372 T=80 |
| sensorless | 37 (cos*) | 5.7 | 1.8 | 18.3 | - (0/10) | 8.18 | - | 27.4 | - (0/10) | 11.3 | - | 37.3 | 2.6e-04 | adam_cos_rr lr=0.0238 T=127 |
| rcv1 | 21 (cos_rr) | 2 | 9.71 | 2.1 | - (0/10) | 4.5 | - | 4.66 | - (0/10) | 6.5 | - | 6.67 | 1.9e-05 | adam_cos_rr lr=0.00595 T=127 |
| realsim | 22 (adam) | 2 | 7.3 | 0.813 | - (0/10) | 3.5 | - | 1.4 | - (0/10) | 5.5 | - | 2.14 | 3.1e-04 | adam_exp lr=0.0042 q=0.953 |
| mnist | 42.5 (adam) | 3.77 | 7.26 | 26.9 | - (0/10) | 6.75 | - | 92.5 | - (0/10) | 8.87 | - | 150 | 7.6e-06 | adam_cos_rr lr=0.00595 T=127 |
0.001: passes Adam better 0, ct better 13; pool seconds Adam better 10, ct better 3; neither reaches 0
1e-06: passes Adam better 0, ct better 13; pool seconds Adam better 1, ct better 12; neither reaches 0
1e-09: passes Adam better 0, ct better 13; pool seconds Adam better 0, ct better 13; neither reaches 0

## Table 1c: smallest gap within 100 passes (median of ten seeds) and seeds reaching 1e-6; nm = not run
| dataset | adam_exp | adam_exp_rr | adam_cos | adam_cos_rr | adam_inv | amsgrad_exp |
|---|---|---|---|---|---|---|
| mushrooms | 4.6e-07 (8/10, 90.5 passes) | 9.1e-07 (5/10) | 1.3e-06 (2/10) | 4.8e-07 (9/10, 51.5 passes) | 5.7e-06 (0/10) | 4.4e-06 (3/10) |
| phishing | 7.8e-05 (0/10) | 1.6e-05 (0/10) | 1.2e-04 (0/10) | 1.5e-05 (0/10) | 1.4e-04 (0/10) | 8.3e-05 (0/10) |
| codrna | 3.7e-06 (0/10) | 1.0e-06 (4/10) | 9.7e-06 (0/10) | 9.9e-07 (5/10) | 5.0e-05 (0/10) | 4.3e-06 (0/10) |
| shuttle | 5.8e-05 (0/10) | 1.2e-05 (0/10) | 6.8e-05 (0/10) | 1.0e-05 (0/10) | 2.3e-04 (0/10) | 5.7e-05 (0/10) |
| ijcnn1 | 1.2e-05 (0/10) | 5.1e-07 (10/10, 23.5 passes) | 2.1e-05 (0/10) | 1.3e-07 (10/10, 53.5 passes) | 1.8e-05 (0/10) | 1.2e-05 (0/10) |
| protein | 1.2e-03 (0/10) | 3.0e-04 (0/10) | 1.5e-03 (0/10) | 1.8e-04 (0/10) | 1.0e-03 (0/10) | 1.2e-03 (0/10) |
| w8a | 1.5e-04 (0/10) | 1.3e-05 (0/10) | 2.2e-04 (0/10) | 1.7e-05 (0/10) | 2.2e-04 (0/10) | 1.4e-04 (0/10) |
| seismic | 1.2e-04 (0/10) | 2.4e-05 (0/10) | 1.7e-04 (0/10) | 1.0e-05 (0/10) | 4.3e-04 (0/10) | 1.2e-04 (0/10) |
| connect4 | 4.6e-05 (0/10) | 1.7e-06 (0/10) | 6.6e-05 (0/10) | 1.6e-06 (0/10) | 8.3e-05 (0/10) | 4.5e-05 (0/10) |
| sensorless | 4.4e-04 (0/10) | 3.8e-04 (0/10) | 4.2e-04 (0/10) | 2.6e-04 (0/10) | 1.0e-03 (0/10) | 6.0e-04 (0/10) |
| rcv1 | 4.0e-04 (0/10) | nm | nm | 1.9e-05 (0/10) | nm | nm |
| realsim | 3.1e-04 (0/10) | nm | 3.8e-04 (0/10) | nm | nm | nm |
| mnist | 1.9e-04 (0/10) | nm | 2.5e-04 (0/10) | 7.6e-06 (0/10) | nm | nm |

## lam = 1e-2/n (only adam.py at 1e-3, adam_exp, adam_exp_rr, adam_cos_rr; the datasets finished in time)
| dataset | Adam passes 0.001 | ct passes 0.001 | Adam s 0.001 | ct s 0.001 | Adam passes 1e-06 | ct passes 1e-06 | Adam s 1e-06 | ct s 1e-06 | Adam passes 1e-09 | ct passes 1e-09 | Adam s 1e-09 | ct s 1e-09 | best gap Adam | schedule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mushrooms | 1.51 (adam) | 2 | 0.0103 | 0.102 | - (0/10) | 4.25 | - | 0.173 | - (0/10) | 6.92 | - | 0.291 | 6.9e-06 | adam_cos_rr lr=0.0476 T=127 |
| phishing | 18.5 (adam) | 1.89 | 0.0971 | 0.0768 | - (0/10) | 4.7 | - | 0.182 | - (0/10) | 6.14 | - | 0.228 | 2.4e-06 | adam_exp_rr lr=0.135 q=0.925 |
| codrna | 5.25 (adam) | 1.88 | 0.116 | 0.301 | - (3/10) | 2.19 | - | 0.324 | - (0/10) | 3.12 | - | 0.529 | 1.1e-06 | adam_exp_rr lr=0.0336 q=0.963 |
| shuttle | - (0/10) | 3.15 | - | 1.37 | - (0/10) | 5.63 | - | 2.39 | - (0/10) | 8.73 | - | 3.72 | 1.3e-03 | adam_cos_rr lr=0.269 T=127 |
| ijcnn1 | 6 (exp_rr) | 1.87 | 0.095 | 0.259 | 24 (exp_rr) | 2.5 | 0.866 | 0.356 | - (0/10) | 3.74 | - | 0.517 | 1.3e-07 | adam_cos_rr lr=0.0021 T=63.5 |
| protein | 78 (exp_rr) | 5.04 | 3.08 | 9.38 | - (0/10) | 10.6 | - | 13.2 | - (0/10) | 13.6 | - | 15.7 | 3.3e-04 | adam_cos_rr lr=0.16 T=160 |
| seismic | 40.5 (exp_rr) | 1.87 | 1.54 | 1.52 | 97 (exp_rr) | 4.37 | 7.34 | 3.34 | - (0/10) | 6.25 | - | 4.41 | 9.0e-07 | adam_exp_rr lr=0.0476 q=0.925 |
| connect4 | 10 (cos_rr) | 2.5 | 0.425 | 5.66 | 57 (cos_rr) | 4.38 | 4.22 | 9.92 | - (0/10) | 6.25 | - | 14.1 | 4.5e-07 | adam_cos_rr lr=0.000372 T=63.5 |
0.001: passes Adam better 1, ct better 7; pool seconds Adam better 5, ct better 3; neither reaches 0
1e-06: passes Adam better 0, ct better 8; pool seconds Adam better 1, ct better 7; neither reaches 0
1e-09: passes Adam better 0, ct better 8; pool seconds Adam better 0, ct better 8; neither reaches 0

## Table 2: seconds, one machine reserved, one process, one BLAS thread, seed 10, median of 3 repetitions
Loop seconds, set-up included, objective evaluations excluded. "best Adam" is again the best of the variants timed; it is one seed, so a lucky run counts for Adam too.
The variants selected at 1e-3 were not available for sensorless, rcv1, realsim and mnist when this job read them: there Adam at 1e-3 could be somewhat faster than printed.

batch 128, lam main, Intel(R) Core(TM) Ultra 7 265K, load at start 0.00, at end 1.00

| dataset | ct 1e-3 | best Adam 1e-3 | SAGA 1e-3 | L-BFGS 1e-3 | ct 1e-6 | best Adam 1e-6 | SAGA 1e-6 | L-BFGS 1e-6 |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 0.0607 | 0.00771 (inv_t3) | 0.0779 | 0.014 | 0.109 | 0.191 (exp) | 0.137 | 0.0344 |
| phishing | 0.0449 | 0.0341 (exp_t3) | 0.0196 | 0.0213 | 0.0846 | - | 0.146 | 0.053 |
| codrna | 0.149 | 0.0388 (inv_t3) | 0.048 | 0.113 | 0.149 | - | 0.184 | 0.176 |
| shuttle | 0.179 | 0.13 (exp_t3) | 0.908 | 0.365 | 0.442 | - | - | - |
| ijcnn1 | 0.134 | 0.0284 (exp_t3) | 0.0369 | 0.0575 | 0.186 | - | 0.0937 | 0.0753 |
| seismic | 0.297 | 0.3 (exp_t3) | 0.164 | 0.313 | 0.707 | - | 0.484 | 0.944 |
| rcv1 | 0.313 | 4.09 (adam) | 0.463 | 0.131 | 0.697 | - | 0.992 | 0.216 |
| realsim | 0.599 | 3.77 (adam) | 0.801 | 0.24 | 1.04 | - | 1.72 | 0.395 |
| connect4 | 0.593 | 0.236 (adam) | 0.0796 | 0.263 | 0.944 | - | 0.255 | 0.47 |
| w8a | 1.21 | 0.554 (adam) | 2.61 | 0.569 | 1.81 | - | - | - |
| protein | 4.4 | 1.11 (inv_t3) | 0.0991 | 0.146 | 4.91 | - | - | - |
| sensorless | 3.56 | 0.973 (exp) | - | - | 4.37 | - | - | - |
| mnist | 14.5 | 4.67 (adam) | 1.2 | 8.33 | 45.5 | - | 6.13 | - |

0.001: ct faster / slower than: best Adam 3/10, SAGA 6/7, L-BFGS 3/10, the best of those timed 0/13

1e-06: ct faster / slower than: best Adam 13/0, SAGA 9/4, L-BFGS 7/6, the best of those timed 5/8

largest max/min over the 3 repetitions: 27.61, median 1.00

### Second job, another machine (never compare its seconds with those above): Adam on permutations, batch 128
batch 128, lam main, Intel(R) Xeon(R) W-1270P CPU @ 3.80GHz, load at start 0.72, at end 1.00

| dataset | ct 1e-3 | best Adam 1e-3 | SAGA 1e-3 | L-BFGS 1e-3 | ct 1e-6 | best Adam 1e-6 | SAGA 1e-6 | L-BFGS 1e-6 |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 0.0945 | 0.0159 (cos_rr) | nm | nm | 0.179 | 0.24 (cos_rr) | nm | nm |
| phishing | 0.0816 | 0.137 (exp_rr) | nm | nm | 0.159 | - | nm | nm |
| codrna | 0.295 | 0.215 (exp_rr) | nm | nm | 0.295 | - | nm | nm |
| shuttle | 0.332 | 0.733 (exp_rr) | nm | nm | 0.813 | - | nm | nm |
| ijcnn1 | 0.266 | 0.135 (exp_rr) | nm | nm | 0.365 | 0.564 (exp_rr) | nm | nm |
| seismic | 0.529 | 2.55 (exp_rr) | nm | nm | 1.28 | - | nm | nm |
| connect4 | 0.878 | 0.617 (exp_rr) | nm | nm | 1.48 | - | nm | nm |
| rcv1 | 0.551 | 3.63 (cos_rr) | nm | nm | 1.23 | - | nm | nm |
| w8a | 1.47 | 1.51 (exp_rr) | nm | nm | 2.43 | - | nm | nm |
| protein | 3.75 | 1.65 (exp_rr) | nm | nm | 4.29 | - | nm | nm |
| sensorless | 4.05 | 2.05 (exp_rr) | nm | nm | 5.29 | - | nm | nm |
| mnist | 13.8 | nm | nm | nm | 38 | nm | nm | nm |

0.001: ct faster / slower than: best Adam 5/6, the best of those timed 5/6

1e-06: ct faster / slower than: best Adam 11/0, the best of those timed 11/0

largest max/min over the 3 repetitions: 1.10, median 1.01

### Same machine as the second job: batch 1024, each method tuned at 1024 (nm = not timed)
batch 1024, lam main, Intel(R) Xeon(R) W-1270P CPU @ 3.80GHz, load at start 0.00, at end 0.72

| dataset | ct 1e-3 | best Adam 1e-3 | SAGA 1e-3 | L-BFGS 1e-3 | ct 1e-6 | best Adam 1e-6 | SAGA 1e-6 | L-BFGS 1e-6 |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 0.045 | 0.0491 (cos_rr) | nm | nm | 0.102 | - | nm | nm |
| phishing | 0.051 | 0.0267 (cos_rr) | nm | nm | 0.0839 | - | nm | nm |
| codrna | 0.15 | 0.0193 (exp_t3) | nm | nm | 0.213 | - | nm | nm |
| shuttle | 0.28 | 0.308 (exp_t3) | nm | nm | 0.584 | - | nm | nm |
| ijcnn1 | 0.133 | 0.0229 (exp_t3) | nm | nm | 0.185 | 0.457 (cos_rr) | nm | nm |
| seismic | 0.28 | 0.299 (exp_t3) | nm | nm | 0.677 | - | nm | nm |
| connect4 | 0.625 | 0.144 (exp_t3) | nm | nm | 1.15 | - | nm | nm |
| rcv1 | 0.394 | 1.01 (exp_t3) | nm | nm | 1.16 | - | nm | nm |
| w8a | 1.17 | 0.691 (exp_t3) | nm | nm | 1.72 | - | nm | nm |

0.001: ct faster / slower than: best Adam 4/5, the best of those timed 4/5

1e-06: ct faster / slower than: best Adam 9/0, the best of those timed 9/0

largest max/min over the 3 repetitions: 1.47, median 1.01

The spread 27.61 of the first job is the first call of L-BFGS on mushrooms (loading of scipy); the median of three removes it.

## Five times the budget (outside the protocol; two seeds; 9 configurations; permutations, exponential schedule)
The step grid is 1/2, 1, 2 times the step selected for `adam_exp`: on protein and connect4 it is probably badly placed (on protein `adam_cos_rr` does better in 100 passes), so read these lines as
"not found", not as "impossible".

```
codrna best (lr, q) (0.03363585661014858, 0.96) gaps ['8.64e-07', '6.95e-07'] passes to 1e-6 [83.0, 86.0] seconds (pool) [1.9794603359769098, 2.055931390976184] s of the run [1.98, 2.06]
shuttle best (lr, q) (0.5381737057623773, 0.975) gaps ['1.97e-06', '2.01e-06'] passes to 1e-6 [None, None] seconds (pool) [None, None] s of the run [10.23, 10.17]
ijcnn1 best (lr, q) (0.004204482076268573, 0.96) gaps ['7.29e-07', '9.00e-07'] passes to 1e-6 [79.0, 70.0] seconds (pool) [1.7474401609943016, 1.5509381870069774] s of the run [1.75, 1.55]
phishing best (lr, q) (0.04756828460010884, 0.985) gaps ['4.82e-06', '3.43e-06'] passes to 1e-6 [None, None] seconds (pool) [None, None] s of the run [1.51, 1.51]
seismic best (lr, q) (0.13454342644059433, 0.985) gaps ['1.49e-06', '1.40e-06'] passes to 1e-6 [None, None] seconds (pool) [None, None] s of the run [13.09, 13.08]
protein best (lr, q) (0.0029730177875068025, 0.985) gaps ['3.21e-04', '3.18e-04'] passes to 1e-6 [None, None] seconds (pool) [None, None] s of the run [7.96, 7.89]
w8a best (lr, q) (0.005946035575013605, 0.985) gaps ['5.31e-06', '5.36e-06'] passes to 1e-6 [None, None] seconds (pool) [None, None] s of the run [33.02, 33.05]
connect4 best (lr, q) (0.0002627801297667858, 0.975) gaps ['1.40e-06', '1.39e-06'] passes to 1e-6 [None, None] seconds (pool) [None, None] s of the run [27.11, 27.63]
sensorless best (lr, q) (0.03363585661014858, 0.985) gaps ['1.14e-04', '1.19e-04'] passes to 1e-6 [None, None] seconds (pool) [None, None] s of the run [22.18, 22.8]
mnist best (lr, q) (0.01189207115002721, 0.985) gaps ['2.34e-06', '2.31e-06'] passes to 1e-6 [None, None] seconds (pool) [None, None] s of the run [196.72, 196.72]
```

## Not checked
- `adam_inv` on rcv1, realsim, mnist and `adam_cos` on rcv1; Adam on permutations on realsim; the exponential schedule with permutations on rcv1 and mnist; the variants selected at 1e-3 on rcv1, realsim, mnist; lam = 1e-2/n on w8a, sensorless, rcv1, realsim and,
  with independent batches, on connect4; batch 1024 on sensorless, realsim, mnist and, for Adam, protein.
- The passes of L-BFGS beyond 100 were counted in one deterministic run; its seconds there are passes times the seconds per pass of table 2, not a timing. SAGA was not run beyond 100 passes.
- Published methods other than SAGA and L-BFGS were not timed here. SAGA and L-BFGS were not timed at batch 1024 (L-BFGS does not depend on it).
- Seconds are numpy, one core, one seed. Adam's update is dense also on sparse data; a sparse implementation could be faster on rcv1 and realsim. No GPU, no compiled code.
- beta1, beta2, eps stay at their defaults (two tuned numbers at most). No warm-up, no averaging of the iterates, no growing batch: each could help Adam at high precision.
- With the best variant taken after the reporting seeds, Adam's figures are optimistic; the figures of ct are those of its development data, also optimistic.
- Procedure: for under a minute five of my jobs ran at once instead of four (an ending job was miscounted); three jobs of mine were cancelled (one of them stuck on a failing machine and started again) and three reached their time limit: the cells they left are those listed as not run.

Scripts: `adam_fair/` next to this note. Tables: `python3 work/table1.py main`, `work/rr.py`, `work/table2.py FILE` from the private copy.
