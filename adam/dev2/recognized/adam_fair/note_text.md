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

{{T1}}

## Table 1b: the same with every variant tried (* = selected at 1e-3). More variants per dataset: more in favour of Adam
{{T1ALL}}

## Table 1c: smallest gap within 100 passes (median of ten seeds) and seeds reaching 1e-6; nm = not run
{{RR}}

## lam = 1e-2/n (only adam.py at 1e-3, adam_exp, adam_exp_rr, adam_cos_rr; the datasets finished in time)
{{ILL}}

## Table 2: seconds, one machine reserved, one process, one BLAS thread, seed 10, median of 3 repetitions
Loop seconds, set-up included, objective evaluations excluded. "best Adam" is again the best of the variants timed; it is one seed, so a lucky run counts for Adam too.
The variants selected at 1e-3 were not available for sensorless, rcv1, realsim and mnist when this job read them: there Adam at 1e-3 could be somewhat faster than printed.

{{T2}}

### Second job, another machine (never compare its seconds with those above): Adam on permutations, batch 128
{{T2RR}}

### Same machine as the second job: batch 1024, each method tuned at 1024 (nm = not timed)
{{T2B}}

The spread 27.61 of the first job is the first call of L-BFGS on mushrooms (loading of scipy); the median of three removes it.

## Five times the budget (outside the protocol; two seeds; 9 configurations; permutations, exponential schedule)
The step grid is 1/2, 1, 2 times the step selected for `adam_exp`: on protein and connect4 it is probably badly placed (on protein `adam_cos_rr` does better in 100 passes), so read these lines as
"not found", not as "impossible".

```
{{LONG}}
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
