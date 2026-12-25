# A cheaper dense shape for CT-Adam (third design round, agent "fast", 25 December 2026)

Every figure is a development result. "Passes" are counted passes (gradient passes + matrix passes). "ct10" = `ct_adam10`.
All methods in numpy, one process, one BLAS thread.

## Overview
1. **Same passes, fewer seconds.** `ct_fast8` keeps the batch of the harness (128). On 106 dense cells with D = (K-1) d <= 1024 (10 datasets of stage A at both ridges, 86 synthetic cells; seeds 0 to 5)
   it needs 1.002 times the passes of ct10 to 1e-6 (geometric mean), with the same number of successful seeds in every cell. Three cells lose more than 10 % (listed below).
   In seconds, timed alone (seeds 0 to 2, median): 1.8 times faster to 1e-6 on the 10 datasets (1.4 to 2.8), 1.9 times on the 86 synthetic cells (1.0 to 4.4).
2. **A batch for the seconds.** `ct_fast8b` sets b = min(2048, max(128, n/40, min(D/2, n/8))). It needs 1.046 times the passes (geometric mean over the 106 cells; up to 1.69 on a cell) and is
   2.7 times faster than ct10 to 1e-6 on the 10 datasets (1.8 to 3.5), 2.1 times on the synthetic cells.
3. **Where this leaves the comparison.** To 1e-6, first of the four methods (Adam, SAGA, L-BFGS, ours) on 8 datasets of 13 (4 of 13 for ct10 in the same job). To 1e-3 the best tuned Adam,
   with its batch chosen between 128 and 1024, stays faster by more than 10 % on 9 of 13 (11 of 13 for ct10); two more are ties. So "faster than Adam at 1e-3" is still not supported.
4. **The largest single cost was the eigenvalue decomposition of the first pass** (about 20 Cholesky factorizations each). A sum of four fractions replaces it without loss of passes.

## Where the seconds went in ct10
Micro-benchmark, microseconds, one core, one machine:

| D | matrix x vector | two triangular solves | Cholesky | inverse from the factor | eigh | eigh / Cholesky |
|---|---|---|---|---|---|---|
| 22 | 0.6 | 1.3 | 2.1 | 1.7 | 40 | 19 |
| 54 | 0.8 | 2.1 | 6 | 9 | 148 | 25 |
| 112 | 1.6 | 4.8 | 27 | 60 | 710 | 27 |
| 300 | 7.7 | 25 | 377 | 764 | 7400 | 20 |
| 712 | 44 | 152 | 4650 | 9160 | 75600 | 16 |

Shares of a run at batch 128, timers around the functions, loaded machine (shares only):
- D = 8 to 100 with n of 40,000 or more (codrna, ijcnn1, shuttle, seismic): 17 to 23 % in the search for expired rows (n logarithms, 50 times per pass); most of the rest is some hundred small numpy calls per update.
- D about 112 (mushrooms): expired rows 20 %, eigh 18 %. D = 300 (w8a): eigh 14 %, expired rows 11 %, length of the step 8 %.
- D = 480 with n = 5000 (st_oh_5k): eigh 58 %, the matrix work around it 15 %. The product H[W] and the triangular solves are never the main cost (1 to 3 %).

## What was changed (`_ct_fast8.py`, about 340 lines; the wide and sparse shapes are untouched)
| change | kind | constants |
|---|---|---|
| V^-p of the first pass = sum of 4 fractions c_j / (x + s_j): geometric shifts, least-squares weights on 24 points, 4 Cholesky factorizations | method | poles = 4 |
| V refreshed min(20, max(10, 40 D / n)) times per pass instead of 20 | method | 10, 20, 40 |
| Expired rows looked for 20 times per pass instead of 50 | method | check = 20 |
| Path length at which a row expires computed at the visit (b rows) with the common ratio of that moment; all rows again if that ratio moved by more than a quarter | method, tiny | 0.25 |
| One array with one line per row, read and written once per update; probabilities stored in place of residuals | arithmetic | |
| G, h, m and the step in K-1 class coordinates; one slice and one back-projection per update instead of up to three | arithmetic | |
| LAPACK called directly; H updated by symmetric blocks | arithmetic | |
| Option batch = 1: the rule for b | method | 40, 128, 2048, D/2, n/8 |

The three recurrences, the law of the learning rate and kappa are those of ct10. The first-pass metric is still a function of V_t only (a rational one).
Ablation, timed alone, seconds to 1e-6 relative to ct10, 10 datasets: ct10's own schedule (20 refreshes, 50 checks) with all the other changes 1.60 times faster; with the lighter schedule 1.77; with the rule for b 2.71.

## Seconds on the 13 datasets
Whole machine reserved, seeds 0, 1, 2, median, all methods of a row in the same job. rcv1, realsim and mnist use shapes that were not changed: they come from another job on another
machine, one seed; compare within a row only. Adam = best of up to nine tuned variants per batch, chosen per dataset and per target after seeing the times; ours has one configuration. SAGA and L-BFGS: stored tuned
cells, SAGA at batch 128 only, L-BFGS with 500 passes allowed, the others 100 (loop cap 60 s). "-" = not reached, except that Adam was run to 1e-6 only on mushrooms and ijcnn1 at batch 128, the two
datasets where `adam_fair.md` found that a majority of seeds gets there; every other Adam run was stopped at 1e-3.


### To 1e-3

| dataset | b of the rule | ct_adam10 (128) | fast (128) | fast, rule for b | SAGA | L-BFGS | best Adam at b = 128 | best Adam, 128 or 1024 |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 203 | 0.0616 | 0.026 | 0.0208 | 0.0839 | 0.0142 | 0.00591 adam_cos_rr | 0.00591 adam_cos_rr@128 |
| phishing | 276 | 0.0454 | 0.0265 | 0.02 | 0.0207 | 0.0214 | 0.0244 adam_exp_t3 | 0.0119 adam_cos_rr@1024 |
| codrna | 1488 | 0.148 | 0.101 | 0.0439 | 0.0418 | 0.114 | 0.0451 adam | 0.0194 adam_exp_t3@1024 |
| shuttle | 1087 | 0.178 | 0.158 | 0.131 | 0.941 | 0.366 | 0.131 adam_exp_t3 | 0.131 adam_exp_t3@128 |
| ijcnn1 | 1249 | 0.133 | 0.0866 | 0.0442 | 0.0368 | 0.0572 | 0.0284 adam_exp_t3 | 0.0135 adam_exp_t3@1024 |
| seismic | 1970 | 0.398 | 0.233 | 0.191 | 0.164 | 0.313 | 0.275 adam_exp_t3 | 0.155 adam_exp_t3@1024 |
| connect4 | 1688 | 0.492 | 0.439 | 0.217 | 0.08 | 0.265 | 0.171 adam_exp_t3 | 0.0821 adam_exp_t3@1024 |
| w8a | 1243 | 1.19 | 0.702 | 0.411 | 2.61 | 0.568 | 0.443 adam_cos_t3 | 0.435 adam_exp_t3@1024 |
| protein | 444 | 4.07 | 1.18 | 0.913 | 0.0987 | 0.146 | 0.769 adam_exp_rr | 0.769 adam_exp_rr@128 |
| sensorless | 1462 | 3.54 | 1.94 | 1.28 | - | 2.21 | 0.74 adam_exp_t3 | 0.74 adam_exp_t3@128 |
| rcv1 | (unchanged shape) | 0.354 | - | - | 0.466 | 0.124 | 2.82 adam_cos_rr | 0.661 adam_exp_t3@1024 |
| realsim | (unchanged shape) | 0.703 | - | - | 0.935 | 0.226 | 4.63 adam | 4.63 adam@128 |
| mnist | (unchanged shape) | 15.7 | - | - | 1.55 | 9.73 | 5.15 adam | 5.15 adam@128 |

- ct_adam10 against Adam128 : ahead 2 of 13 ; ahead by more than 10 % 2 , behind by more than 10 % 11
- ct_adam10 against Adam : ahead 2 of 13 ; ahead by more than 10 % 2 , behind by more than 10 % 11
- ct_adam10 against SAGA : ahead 6 of 13 ; ahead by more than 10 % 6 , behind by more than 10 % 7
- ct_adam10 against LBFGS : ahead 1 of 13 ; ahead by more than 10 % 1 , behind by more than 10 % 12
- ct_adam10 against all : ahead 0 of 13 ; ahead by more than 10 % 0 , behind by more than 10 % 13
- fast against Adam128 : ahead 3 of 13 ; ahead by more than 10 % 3 , behind by more than 10 % 9
- fast against Adam : ahead 2 of 13 ; ahead by more than 10 % 2 , behind by more than 10 % 11
- fast against SAGA : ahead 6 of 13 ; ahead by more than 10 % 6 , behind by more than 10 % 7
- fast against LBFGS : ahead 4 of 13 ; ahead by more than 10 % 4 , behind by more than 10 % 9
- fast against all : ahead 0 of 13 ; ahead by more than 10 % 0 , behind by more than 10 % 13
- rule against Adam128 : ahead 7 of 13 ; ahead by more than 10 % 4 , behind by more than 10 % 6
- rule against Adam : ahead 4 of 13 ; ahead by more than 10 % 2 , behind by more than 10 % 9
- rule against SAGA : ahead 7 of 13 ; ahead by more than 10 % 6 , behind by more than 10 % 5
- rule against LBFGS : ahead 8 of 13 ; ahead by more than 10 % 7 , behind by more than 10 % 5
- rule against all : ahead 2 of 13 ; ahead by more than 10 % 0 , behind by more than 10 % 11
- fast@128 speed-up over ct_adam10: geometric mean 1.71, smallest 1.12, largest 3.44
- fast_rule@rule speed-up over ct_adam10: geometric mean 2.63, smallest 1.36, largest 4.45

### To 1e-6

| dataset | b of the rule | ct_adam10 (128) | fast (128) | fast, rule for b | SAGA | L-BFGS | best Adam at b = 128 | best Adam, 128 or 1024 |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 203 | 0.106 | 0.0395 | 0.037 | 0.151 | 0.0349 | 0.121 adam_cos_rr | 0.121 adam_cos_rr@128 |
| phishing | 276 | 0.0845 | 0.0451 | 0.0338 | 0.15 | 0.0531 | -  | -  |
| codrna | 1488 | 0.148 | 0.101 | 0.0662 | 0.172 | 0.176 | -  | -  |
| shuttle | 1087 | 0.443 | 0.329 | 0.249 | - | 0.885 | -  | -  |
| ijcnn1 | 1249 | 0.186 | 0.111 | 0.0543 | 0.117 | 0.0749 | 0.232 adam_exp_rr | 0.232 adam_exp_rr@128 |
| seismic | 1970 | 0.704 | 0.468 | 0.277 | 0.534 | 0.943 | -  | -  |
| connect4 | 1688 | 0.955 | 0.684 | 0.368 | 0.283 | 0.474 | -  | -  |
| w8a | 1243 | 1.87 | 1.06 | 0.556 | - | 3.26 | -  | -  |
| protein | 444 | 4.76 | 1.69 | 1.36 | - | 1.52 | -  | -  |
| sensorless | 1462 | 4.54 | 2.53 | 1.61 | - | 7.07 | -  | -  |
| rcv1 | (unchanged shape) | 0.788 | - | - | 0.931 | 0.198 | -  | -  |
| realsim | (unchanged shape) | 1.22 | - | - | 2.02 | 0.37 | -  | -  |
| mnist | (unchanged shape) | 40.5 | - | - | 7.06 | 26.1 | -  | -  |

- ct_adam10 against Adam128 : ahead 13 of 13 ; ahead by more than 10 % 13 , behind by more than 10 % 0
- ct_adam10 against Adam : ahead 13 of 13 ; ahead by more than 10 % 13 , behind by more than 10 % 0
- ct_adam10 against SAGA : ahead 9 of 13 ; ahead by more than 10 % 9 , behind by more than 10 % 4
- ct_adam10 against LBFGS : ahead 5 of 13 ; ahead by more than 10 % 5 , behind by more than 10 % 8
- ct_adam10 against all : ahead 4 of 13 ; ahead by more than 10 % 4 , behind by more than 10 % 9
- fast against Adam128 : ahead 13 of 13 ; ahead by more than 10 % 13 , behind by more than 10 % 0
- fast against Adam : ahead 13 of 13 ; ahead by more than 10 % 13 , behind by more than 10 % 0
- fast against SAGA : ahead 11 of 13 ; ahead by more than 10 % 10 , behind by more than 10 % 2
- fast against LBFGS : ahead 6 of 13 ; ahead by more than 10 % 6 , behind by more than 10 % 7
- fast against all : ahead 6 of 13 ; ahead by more than 10 % 6 , behind by more than 10 % 7
- rule against Adam128 : ahead 13 of 13 ; ahead by more than 10 % 13 , behind by more than 10 % 0
- rule against Adam : ahead 13 of 13 ; ahead by more than 10 % 13 , behind by more than 10 % 0
- rule against SAGA : ahead 11 of 13 ; ahead by more than 10 % 11 , behind by more than 10 % 2
- rule against LBFGS : ahead 9 of 13 ; ahead by more than 10 % 9 , behind by more than 10 % 3
- rule against all : ahead 8 of 13 ; ahead by more than 10 % 8 , behind by more than 10 % 4
- fast@128 speed-up over ct_adam10: geometric mean 1.78, smallest 1.34, largest 2.81
- fast_rule@rule speed-up over ct_adam10: geometric mean 2.71, smallest 1.78, largest 3.50


"all" = the fastest of Adam (128 or 1024), SAGA and L-BFGS. Names: ct_adam10; fast = ct_fast8; rule = ct_fast8b.

## Passes
Common measure, seeds 0 to 5, against ct10 on the same seeds (run with `ct_fast7`, the same iterates as `ct_fast8`, which only corrects the memory count).

| | cells | passes to 1e-3 | passes to 1e-6 | worst cell at 1e-6 | cells above 1.10 |
|---|---|---|---|---|---|
| ct_fast8, b = 128 | 106 | 1.015 | 1.002 | 1.66 (st_60k:main) | 3 |
| ct_fast8b, rule | 106 | 1.046 | 1.046 | 1.69 (codrna:main) | 24 |

- ct_fast8, the three cells: st_60k:main (1.87 to 3.12), st_mush2k:ill (1.14), st_w8a1k:ill (1.17, 5 seeds of 6 for both). The gap is read every half pass, so one missed checkpoint is worth up to 0.6 counted pass.
  st_60k:main misses 1e-6 narrowly at the first checkpoint; on st_60k:ill ten seeds gave 1.88 against 1.87.
- To 1e-9 (24 cells, seeds 0 to 5, all seeds that ct10 reaches): ct_fast8 within 6 % of ct10 except st_zipf10:ill (12.1 against 10.1); ct_fast8b up to 23 % more.
- ct_fast8b loses one or two half passes when n is large (codrna, seismic, connect4, shuttle) and most on sx_k46d20:ill (1.33, K = 46) and sensorless:ill (1.27).

## The batch
ct_fast3 (an earlier version, same arithmetic), seconds to 1e-6 timed alone, seeds 0 to 2:

| dataset | n | 128 | 256 | 512 | 1024 | 2048 | 4096 | rule |
|---|---|---|---|---|---|---|---|---|
| mushrooms | 8124 | 0.038 | 0.035 | 0.048 | 0.042 | 0.057 | 0.068 | 203 |
| phishing | 11055 | 0.046 | 0.034 | 0.029 | 0.034 | 0.047 | 0.047 | 276 |
| protein | 17766 | 1.60 | 1.42 | 1.25 | 1.29 | 1.24 | 1.43 | 444 |
| shuttle | 43500 | 0.337 | 0.304 | 0.232 | 0.240 | 0.290 | 0.363 | 1087 |
| w8a | 49749 | 1.02 | 0.761 | 0.641 | 0.587 | 0.596 | 0.624 | 1243 |
| ijcnn1 | 49990 | 0.114 | 0.079 | 0.074 | 0.053 | 0.063 | 0.079 | 1249 |
| sensorless | 58509 | 2.50 | 1.94 | 1.65 | 1.57 | 1.66 | 1.81 | 1462 |
| codrna | 59535 | 0.099 | 0.069 | 0.054 | 0.055 | 0.067 | 0.062 | 1488 |
| connect4 | 67557 | 0.631 | 0.506 | 0.389 | 0.375 | 0.358 | 0.403 | 1688 |
| seismic | 78823 | 0.461 | 0.345 | 0.282 | 0.288 | 0.270 | 0.308 | 1970 |

The minimum is flat; n/40 is near it everywhere. Below about 20 updates per pass the passes grow fast (n = 2000: b = 512 doubles them). For n <= 5000 and D < 256 the rule gives 128 and nothing changes.
The term min(D/2, n/8) acts only for D > 256 with few rows: 1.1 to 1.8 times faster than b = 128 on most of these cells, but 10 to 20 % slower on st_protnoise (D = 357). It can be dropped if simplicity is preferred.

## What was tried and failed
- p = 1 from the start (no fractional power, `ramp` = 0): no loss on the synthetic cells, but mushrooms 3.5 to 4.5 passes, w8a 6.5 to 8.0. A larger ridge in the first pass (`guard` 16 or 64) repairs w8a partly, not mushrooms.
- 5 refreshes per pass everywhere: st_counts (n = 2 D) goes from 11 to 71 passes with a seed lost, in ct10 as well; st_zipf10:ill from 6.0 to 7.9 (ten seeds). Hence the rule 40 D / n and the floor of 10.
- 3 or 2 fractions: 3 lose half a pass on st_zipf10 and st_60k (ten seeds); 2 also on w8a. 5 bring nothing.
- Not adopted after the micro-benchmark: the explicit inverse (at D = 300 it pays only beyond 45 updates per refresh and saves a few per cent); single precision (Cholesky twice as fast, solves not faster; at most 10 % of a run, unsafe at large condition numbers).
- Not tried: updating H[W] - h instead of recomputing it (its product is 1 to 3 % of a run).
- Faster versions of two harness primitives (symmetric product in `weighted_gram`, no temporary in `feature_stats`; `work/prim.py`): 4 to 6 % on average on the ten datasets. Not used in any figure above.

## Not checked
- Other processors than the two used for the timings; more than one BLAS thread; batches other than 128 for SAGA, other than 128 and 1024 for Adam (1024 was not tuned for protein, sensorless, realsim, mnist).
- The evaluator's seeds (10 to 19); stage C and every fresh dataset (not opened).
- Why ct10 and this version both lose a seed on st_w8a1k:ill and sx_off1e4:main.

## Files (private copy `r3_fast`)
`adam/bench/methods/_ct_fast8.py` (engine), `ct_fast8.py` (batch of the harness), `ct_fast8b.py` (rule for b); `work/timing4.py` (13 datasets), `work/timeb.py`, `work/sweep.py`, `work/lines.py`, `work/micro.py`; results `work/T7.json`, `work/T5.json`,
`work/T8a.json`, `work/T8s.json`, `work/t1.json`, `work/r3_ct_fast7.json`, `work/r3_ct_fast7b.json`.
