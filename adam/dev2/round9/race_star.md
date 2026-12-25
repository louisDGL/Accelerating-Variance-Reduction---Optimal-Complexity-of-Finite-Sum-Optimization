# The race in seconds: RampSAGA against the strongest tuned Adam (25 December 2026, evening)

Everything here is a DEVELOPMENT result on opened data. No set of the final test was opened; only the public sizes of its 64 tasks are used, for the prediction.

## Overview

1. **To a gap of 1e-3 the final code is ahead of the strongest tuned Adam that we have, but it is not certain to pass the mark of the final test (44 wins of 64).** Measured on 61 opened problems: 45 wins, 8 ties, 8 losses (a win or a loss is
   a difference of more than 10 %), geometric mean of the time ratio 0.76, median 0.75. Carried over to the 64 sizes of the final test: 48 wins if every group of sizes behaves as here (50 when the groups are "fewer than 5,000 rows" and the others), 43 by a linear model of the ratio (5 to 95 %: 38 to 49). **So: a chance of one half or a little more; not a safe pass.**
2. **To 1e-6 it passes with a wide margin**: 61 wins of 61, mean ratio 0.21 where both arrive; on 9 of the 61 Adam does not arrive within its limit of passes. Model: 59 of 64 (55 to 62).
3. **To 1e-2 it fails**: 10 wins, 10 ties, 41 losses, mean ratio 1.25. Adam is there after a few passes at most on nearly every problem, and its passes are cheaper.
4. At 1e-3 the method reads less than Adam on 59 problems of 61 (at 1e-2 on 43); **what it loses, it loses in nanoseconds per row** (about 1.4 to 3.3 times those of Adam on the problems not won). Only on `mushrooms` and the full `ijcnn1` does it also read more to 1e-3: Adam reaches 1e-3 there in half a pass to three quarters of a pass.
5. The code that existed at 18:00 (rules R1) failed clearly: 11 wins, 7 ties, 30 losses on 48 problems at 1e-3, ratio 1.24. The new rules and the new loops made the difference.
6. The opponent also moved: the newer loops and the newer tuning of Adam take back a good part of the gain. Against the Adam of the afternoon the same final code has 54 wins of 61 at 1e-3 (ratio 0.58).

## How it was measured

- **Problems (61).** 30 subsamples prepared like the tasks of the final test, the 7 opened CC18 tasks, 11 full development sets, and 13 subsamples with few columns added for this race (codrna, ijcnn1, shuttle, two CC18 tasks, seismic; 600 to 20,000 rows). `rcv1` and `realsim` are sparse and were
  not timed: the two programs raced here take dense data. The 61 problems come from only 18 parent sets: they are not independent, and no significance test is claimed.
- **Our side.** `psa_k2_final` (two classes) and `psa_kn_final` (more), single precision, default constants on every problem, no tuning. The machine code raced is the delivered one; one default of `psa_kn_final` was changed after the start of the race (tolerance of the row equation 0.5 instead of 1; its author measured the same time).
- **Adam's side.** The configuration that the tuning (thousands of configurations per problem, tuning seeds 0 to 6 and more) chose for SECONDS at that gap. "Strongest" = the newer loops (faster on short rows) and the newer menu (Nesterov form), tuned anew on 48 of the 61 problems; the 13 largest sets
  (`protein`, `connect4`, `sensorless`, ...) keep the choice of the earlier tuning with the newer loops, so Adam may be a little understated there. "Tuned Adam, older loops" = the program of the afternoon.
- **Clock.** One process, one fast core (Core Ultra 7 265K), machine otherwise empty, one problem after the other. Seeds 10 to 19, the methods in random order inside a seed. A first run finds the checkpoint (grid of the design) at which each gap is met; the same run is repeated without evaluation at least 3 times and until 0.2 s; median of
  the repetitions, then of the seeds; a seed that does not arrive counts as infinite.
- **Repeatability.** The same Adam timed in two races 40 minutes apart: mean ratio 1.00, 80 % of the problems within 2 %, the worst 24 %.

## Is the clock honest on both sides?

| point | finding |
|---|---|
| what is inside | both clocks start at the entry of the C function: permutations, tables, column sums, metric, moments, copies are inside. Measured from outside, a call lasts 1.001 times (ours) and 1.004 times (Adam) what the inner clock says (medians) |
| conversion of the data | Adam: single precision copy charged when its configuration uses it (none in double precision). Ours: the copy is made inside every run. Labels to 32-bit integers: charged to both |
| memory | both are timed warm: our code keeps its memory between two calls, Adam's conversion counts its second execution |
| first run of a new process (seed 11, 5 processes, against the older Adam) | 43 wins, 3 ties, 15 losses at 1e-3, ratio 0.80, instead of 54 / 1 / 6 and 0.58 warm: **cold, our code loses much more on the large sets** (over 100 rows per unknown: 1.40 instead of 0.72); probable reason, not isolated: the first touch of the memory of our copy of the data |
| compiler and precision | same compiler, same options but one: Adam is compiled for the processor of the machine, ours for AVX2 (`-march=haswell`), which can only favour Adam. Single precision allowed to both |
| same run | the timed run has the visits of the evaluated run (checked by the program at every seed) |
| not charged | the tuning of Adam; the last few operations that form the returned point from the average, on both sides |

## By size

Each cell: wins / ties / losses, then the geometric mean of the time ratio ours / Adam where both arrive. "Final test": number of its 64 tasks in the group.

| n / ((K-1) d) | problems | final test | strongest Adam, 1e-2 | strongest Adam, 1e-3 | strongest Adam, 1e-6 | tuned Adam, older loops, 1e-2 | tuned Adam, older loops, 1e-3 | tuned Adam, older loops, 1e-6 |
|---|---|---|---|---|---|---|---|---|
| 0 to 3 | 7 | 13 | 3 / 1 / 3, 0.99 | 7 / 0 / 0, 0.54 | 7 / 0 / 0, 0.28 | 4 / 2 / 1, 0.88 | 7 / 0 / 0, 0.44 | 7 / 0 / 0, 0.24 |
| 3 to 10 | 13 | 11 | 0 / 5 / 8, 1.23 | 12 / 1 / 0, 0.63 | 13 / 0 / 0, 0.25 | 6 / 4 / 3, 0.94 | 13 / 0 / 0, 0.46 | 13 / 0 / 0, 0.16 |
| 10 to 30 | 11 | 11 | 0 / 2 / 9, 1.40 | 9 / 2 / 0, 0.72 | 11 / 0 / 0, 0.18 | 3 / 1 / 7, 1.11 | 11 / 0 / 0, 0.55 | 11 / 0 / 0, 0.11 |
| 30 to 100 | 11 | 17 | 1 / 1 / 9, 1.64 | 6 / 3 / 2, 0.92 | 11 / 0 / 0, 0.19 | 3 / 1 / 7, 1.19 | 10 / 0 / 1, 0.65 | 11 / 0 / 0, 0.11 |
| over 100 | 19 | 12 | 6 / 1 / 12, 1.11 | 11 / 2 / 6, 0.92 | 19 / 0 / 0, 0.17 | 5 / 1 / 13, 1.06 | 13 / 1 / 5, 0.72 | 19 / 0 / 0, 0.09 |
| all | 61 | 64 | 10 / 10 / 41, 1.25 | 45 / 8 / 8, 0.76 | 61 / 0 / 0, 0.21 | 21 / 9 / 31, 1.04 | 54 / 1 / 6, 0.58 | 61 / 0 / 0, 0.13 |

The model: log of the ratio, linear in log n, log d, log(K-1), two classes or not, and the square of log(n / ((K-1) d)); fitted on these 61 problems, errors taken by leaving out one parent set at a time (typical error: a factor 1.57 at 1e-3). It is a model, not a measure.

## What is not won at 1e-3, and why

Time ratio = (ratio of the reads) x (ratio of the nanoseconds per row read).

| problem | reads x nanoseconds = time | |
|---|---|---|
| mushrooms | 2.25 x 1.38 = 3.11 | lost: reads and nanoseconds |
| ijcnn1 (49,990 rows) | 1.67 x 1.46 = 2.43 | lost: reads and nanoseconds |
| codrna@5000 | 0.84 x 2.04 = 1.72 | lost: nanoseconds |
| cc18_14952 | 0.75 x 1.94 = 1.47 | lost: nanoseconds |
| ijcnn1@20000 | 0.71 x 1.96 = 1.40 | lost: nanoseconds |
| cc18_6 (18,000 rows) | 0.50 x 2.40 = 1.21 | lost: nanoseconds |
| phishing | 0.75 x 1.60 = 1.20 | lost: nanoseconds |
| seismic (78,823 rows) | 0.58 x 2.00 = 1.17 | lost: nanoseconds |
| ijcnn1@5000, shuttle, cc18_14952@4000, cc18_32, cc18_7592@4000, cc18_146195@2000, cc18_32@4000, cc18_146195@4000 | 0.31 to 0.55 x 1.9 to 3.3 = 0.91 to 1.08 | ties: nanoseconds |

These are mostly large problems with many rows per unknown: Adam needs 0.5 to 3 passes, our method 1 to 2.5, so the first pass (random reading of the rows, copy, renewal of the metric) decides. **All 8 losses have 5,000 rows or more. On the 36 problems with fewer than 5,000 rows there are 31 wins, 5 ties and no loss**; 47 of the 64 tasks of the final test are of that kind.

How much is missing: with seconds 5 % lower, 48 wins of 61 (51 of 64 by group); 20 % lower, 53 (57 of 64). Four of the ties need 1 to 6 % only.

## Steps of the evening (gap 1e-3, wins / ties / losses, mean ratio)

| code | against tuned Adam, older loops | against the newer loops |
|---|---|---|
| rules R1 (18:15, 48 problems) | 11 / 7 / 30, 1.24 | - |
| 18:52 (48 problems) | 38 / 4 / 6, 0.70 | - |
| 20:00, 24 problems (same configurations of Adam) | 19 / 1 / 4, 0.68 | 18 / 2 / 4, 0.77 |
| 20:31 (61 problems) | 50 / 4 / 7, 0.62 | 42 / 7 / 12, 0.79 |
| final, 21:21 (61 problems) | 54 / 1 / 6, 0.58 | 45 / 8 / 8, 0.76 |

In the race of 20:00 the fastest of ALL the candidates of Adam (those chosen for reads and for seconds, both precisions, every version of the loops, picked on the reporting seeds, which favours Adam) gave 17 / 1 / 6 and 0.81: the choice made for seconds is close to the best available.

## Not checked

- One processor only for the times (the other machines were shared). Sparse data not timed. The ridge 1e-2/n not raced.
- The other conditions of the final test (37 of 53 families, signed ranks) cannot be checked on 18 parent sets. The median ratio, 0.75, is below the 0.80 that is asked, without much room.
- The rules and the code were improved during the evening while these same problems were looked at: the figures may be a little optimistic for new data.

## All problems (strongest Adam)

| problem | n | d | K | ms to 1e-2, ours / Adam | ms to 1e-3 | ms to 1e-6 | time ratio 1e-2, 1e-3, 1e-6 | reads to 1e-3, ours / Adam | reads to 1e-6 | seeds of 10 at 1e-2, 1e-3, 1e-6: ours; Adam | ns per row to 1e-3, ours / Adam |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cc18_28@500 | 500 | 61 | 10 | 0.0495 / 0.0476 | 0.0791 / 0.127 | 0.16 / 0.411 | 1.04, 0.62, 0.39 | 3.15 / 8 | 6.67 / 39 | 10, 10, 10; 10, 10, 10 | 50 / 32 |
| digits@500 | 500 | 58 | 10 | 0.0517 / 0.0871 | 0.0778 / 0.184 | 0.158 / 0.928 | 0.59, 0.42, 0.17 | 3.16 / 14.8 | 6.68 / 89 | 10, 10, 10; 10, 10, 10 | 49 / 25 |
| cc18_6@500 | 500 | 17 | 26 | 0.0853 / 0.0726 | 0.122 / 0.171 | 0.252 / 0.392 | 1.17, 0.72, 0.64 | 4.4 / 15 | 9.64 / 37 | 10, 10, 10; 10, 10, 10 | 56 / 23 |
| protein@1000 | 1000 | 356 | 3 | 1.02 / 0.708 | 1.38 / 2.01 | 2.47 / 11.2 | 1.45, 0.68, 0.22 | 18.1 / 62 | 34.1 / 393 | 10, 10, 10; 10, 10, 10 | 76 / 32 |
| digits@1000 | 1000 | 61 | 10 | 0.0942 / 0.111 | 0.142 / 0.352 | 0.288 / 2.16 | 0.85, 0.40, 0.13 | 2.84 / 14.3 | 5.97 / 105 | 10, 10, 10; 10, 10, 10 | 50 / 25 |
| cc18_28@1000 | 1000 | 60 | 10 | 0.0926 / 0.079 | 0.142 / 0.249 | 0.292 / 0.866 | 1.17, 0.57, 0.34 | 2.85 / 10 | 6.11 / 40.5 | 10, 10, 10; 10, 10, 10 | 50 / 25 |
| cc18_2074@500 | 500 | 37 | 6 | 0.0442 / 0.0494 | 0.0654 / 0.137 | 0.147 / 0.476 | 0.90, 0.48, 0.31 | 4.91 / 19.3 | 11.6 / 97 | 10, 10, 10; 10, 10, 10 | 27 / 14 |
| digits | 1797 | 64 | 10 | 0.145 / 0.153 | 0.252 / 0.793 | 0.571 / - | 0.95, 0.32, only ours | 2.81 / 17 | 6.58 / - | 10, 10, 10; 10, 10, 0 | 50 / 26 |
| cc18_32@500 | 500 | 17 | 10 | 0.0366 / 0.0333 | 0.052 / 0.0782 | 0.105 / 0.242 | 1.10, 0.67, 0.43 | 3.66 / 12.5 | 7.94 / 53 | 10, 10, 10; 10, 10, 10 | 28 / 13 |
| cc18_146195@1000 | 1000 | 124 | 3 | 0.108 / 0.0827 | 0.156 / 0.182 | 0.448 / 1.7 | 1.31, 0.85, 0.26 | 4.09 / 14 | 13.1 / 144 | 10, 10, 10; 10, 10, 10 | 38 / 13 |
| sensorless@2000 | 2000 | 48 | 11 | 0.237 / 0.194 | 0.373 / 0.71 | 0.831 / 7.7 | 1.22, 0.53, 0.11 | 4.3 / 15.8 | 10.1 / 216 | 10, 10, 10; 10, 10, 10 | 43 / 23 |
| cc18_6@2000 | 2000 | 17 | 26 | 0.245 / 0.194 | 0.373 / 0.491 | 0.891 / 2.62 | 1.26, 0.76, 0.34 | 3.33 / 11 | 8.55 / 65 | 10, 10, 10; 10, 10, 10 | 56 / 22 |
| cc18_2074@1000 | 1000 | 37 | 6 | 0.0735 / 0.0772 | 0.117 / 0.202 | 0.268 / 1.14 | 0.95, 0.58, 0.23 | 4.35 / 16 | 10.6 / 121 | 10, 10, 10; 10, 10, 10 | 27 / 13 |
| cc18_7592@500 | 500 | 86 | 2 | 0.0279 / 0.026 | 0.0389 / 0.0579 | 0.083 / 0.182 | 1.08, 0.67, 0.46 | 4.42 / 23 | 11.2 / 84 | 10, 10, 10; 10, 10, 10 | 18 / 5 |
| cc18_32@1000 | 1000 | 17 | 10 | 0.0562 / 0.0429 | 0.0871 / 0.131 | 0.188 / 0.512 | 1.31, 0.67, 0.37 | 3.09 / 11 | 7.09 / 56 | 10, 10, 10; 10, 10, 10 | 28 / 12 |
| cc18_28@4000 | 4000 | 63 | 10 | 0.336 / 0.239 | 0.542 / 0.999 | 1.11 / 5.74 | 1.40, 0.54, 0.19 | 2.55 / 9.25 | 5.54 / 68 | 10, 10, 10; 10, 10, 10 | 53 / 27 |
| cc18_14952@500 | 500 | 69 | 2 | 0.0214 / 0.0217 | 0.0285 / 0.0536 | 0.0519 / 0.153 | 0.99, 0.53, 0.34 | 3.54 / 18.5 | 7.67 / 80 | 10, 10, 10; 10, 10, 10 | 16 / 6 |
| cc18_146195@2000 | 2000 | 126 | 3 | 0.193 / 0.123 | 0.277 / 0.294 | 0.93 / 5.23 | 1.57, 0.94, 0.18 | 3.3 / 10.5 | 13.3 / 224 | 10, 10, 10; 10, 10, 10 | 42 / 14 |
| cc18_28 | 5058 | 63 | 10 | 0.433 / 0.286 | 0.702 / 1.19 | 1.42 / 9.26 | 1.52, 0.59, 0.15 | 2.53 / 10 | 5.42 / 89 | 10, 10, 10; 10, 10, 10 | 55 / 24 |
| cc18_6@4000 | 4000 | 17 | 26 | 0.429 / 0.261 | 0.639 / 0.809 | 1.58 / 6.76 | 1.64, 0.79, 0.23 | 2.8 / 7 | 7.56 / 86 | 10, 10, 10; 10, 10, 10 | 57 / 29 |
| cc18_7592@1000 | 1000 | 95 | 2 | 0.0495 / 0.0384 | 0.0669 / 0.105 | 0.15 / 0.564 | 1.29, 0.64, 0.27 | 3.58 / 15.5 | 10.1 / 118 | 10, 10, 10; 10, 10, 10 | 19 / 7 |
| cc18_6@5000 | 5000 | 17 | 26 | 0.465 / 0.279 | 0.768 / 0.992 | 1.97 / 8.74 | 1.67, 0.77, 0.23 | 2.67 / 9.11 | 7.54 / 89 | 10, 10, 10; 10, 10, 10 | 58 / 22 |
| cc18_32@2000 | 2000 | 17 | 10 | 0.0975 / 0.0645 | 0.162 / 0.211 | 0.351 / 1.49 | 1.51, 0.77, 0.24 | 2.81 / 10 | 6.56 / 86 | 10, 10, 10; 10, 10, 10 | 29 / 11 |
| cc18_14952@1000 | 1000 | 69 | 2 | 0.03 / 0.0284 | 0.0441 / 0.0627 | 0.0908 / 0.372 | 1.06, 0.70, 0.24 | 2.58 / 8.51 | 6.71 / 95 | 10, 10, 10; 10, 10, 10 | 17 / 7 |
| cc18_146195@4000 | 4000 | 126 | 3 | 0.402 / 0.25 | 0.542 / 0.592 | 1.68 / 13.7 | 1.61, 0.91, 0.12 | 2.77 / 7 | 11.5 / 292 | 10, 10, 10; 10, 10, 10 | 49 / 21 |
| cc18_7592@2000 | 2000 | 103 | 2 | 0.0938 / 0.0854 | 0.146 / 0.414 | 0.321 / 1.26 | 1.10, 0.35, 0.26 | 3.66 / 33 | 10 / 127 | 10, 10, 10; 10, 10, 10 | 20 / 6 |
| cc18_2074@4000 | 4000 | 37 | 6 | 0.21 / 0.164 | 0.358 / 0.554 | 0.919 / 9.79 | 1.28, 0.65, 0.09 | 3.29 / 11 | 9.05 / 260 | 10, 10, 10; 10, 10, 10 | 27 / 13 |
| protein | 17766 | 356 | 3 | 5.24 / 3.65 | 8.34 / 9.55 | 61.9 / - | 1.44, 0.87, only ours | 3.05 / 5 | 33 / - | 10, 10, 10; 10, 10, 0 | 154 / 108 |
| cc18_32@4000 | 4000 | 17 | 10 | 0.195 / 0.0986 | 0.301 / 0.327 | 0.663 / 3.46 | 1.98, 0.92, 0.19 | 2.56 / 7.13 | 6.04 / 100 | 10, 10, 10; 10, 10, 10 | 29 / 11 |
| shuttle@1000 | 1000 | 9 | 5 | 0.0305 / 0.0202 | 0.0396 / 0.0513 | 0.0995 / 0.561 | 1.51, 0.77, 0.18 | 2.09 / 7.51 | 5.61 / 139 | 10, 10, 10; 10, 10, 10 | 19 / 7 |
| cc18_14952@2000 | 2000 | 69 | 2 | 0.0545 / 0.0462 | 0.0699 / 0.0928 | 0.165 / 1.29 | 1.18, 0.75, 0.13 | 2.04 / 6.76 | 6.04 / 169 | 10, 10, 10; 10, 10, 10 | 17 / 7 |
| cc18_2074 | 5787 | 37 | 6 | 0.273 / 0.193 | 0.485 / 0.72 | 1.36 / - | 1.41, 0.67, only ours | 3.04 / 9.75 | 9.03 / - | 10, 10, 10; 10, 10, 0 | 28 / 13 |
| cc18_7592@4000 | 4000 | 107 | 2 | 0.237 / 0.168 | 0.319 / 0.331 | 0.728 / 3.87 | 1.41, 0.97, 0.19 | 2.77 / 7 | 9.02 / 184 | 10, 10, 10; 10, 10, 10 | 29 / 12 |
| cc18_6 | 18000 | 17 | 26 | 1.37 / 0.51 | 2.11 / 1.74 | 6.02 / 76.6 | 2.69, 1.21, 0.08 | 2.02 / 4 | 6.3 / 208 | 10, 10, 10; 10, 10, 10 | 58 / 24 |
| ijcnn1@1000 | 1000 | 22 | 2 | 0.016 / 0.0165 | 0.0235 / 0.0331 | 0.0491 / 0.0603 | 0.97, 0.71, 0.81 | 2.45 / 8.51 | 6.09 / 26 | 10, 10, 10; 10, 10, 10 | 10 / 4 |
| seismic@5000 | 5000 | 50 | 3 | 0.227 / 0.18 | 0.412 / 0.582 | 0.941 / 12.2 | 1.27, 0.71, 0.08 | 3.06 / 12.5 | 7.78 / 378 | 10, 10, 10; 10, 10, 10 | 27 / 9 |
| cc18_14952@4000 | 4000 | 69 | 2 | 0.0958 / 0.0414 | 0.149 / 0.142 | 0.336 / 3.04 | 2.31, 1.05, 0.11 | 1.77 / 3.25 | 5.02 / 199 | 10, 10, 10; 10, 10, 10 | 21 / 11 |
| cc18_32 | 9892 | 17 | 10 | 0.407 / 0.153 | 0.592 / 0.585 | 1.47 / 15.6 | 2.67, 1.01, 0.09 | 2.01 / 5 | 5.43 / 184 | 10, 10, 10; 10, 10, 10 | 30 / 12 |
| mushrooms | 8124 | 112 | 2 | 0.101 / 0.0338 | 0.397 / 0.128 | 0.661 / 1.64 | 2.98, 3.11, 0.40 | 1.13 / 0.504 | 2.76 / 18.5 | 10, 10, 10; 10, 10, 10 | 43 / 31 |
| codrna@600 | 600 | 8 | 2 | 0.00448 / 0.00904 | 0.00724 / 0.017 | 0.0171 / 0.12 | 0.50, 0.43, 0.14 | 1.64 / 4.13 | 4.41 / 128 | 10, 10, 10; 10, 10, 10 | 7 / 7 |
| shuttle@4000 | 4000 | 9 | 6 | 0.117 / 0.0505 | 0.151 / 0.166 | 0.414 / 3.24 | 2.33, 0.91, 0.13 | 1.8 / 5.75 | 5.31 / 136 | 10, 10, 10; 10, 10, 10 | 21 / 7 |
| ijcnn1@2000 | 2000 | 22 | 2 | 0.0299 / 0.0181 | 0.0334 / 0.0431 | 0.0972 / 0.118 | 1.65, 0.78, 0.82 | 1.79 / 5 | 6.04 / 27 | 10, 10, 10; 10, 10, 10 | 9 / 4 |
| sensorless | 58509 | 48 | 11 | 6.88 / 5.04 | 10.4 / 28.9 | 23.7 / - | 1.37, 0.36, only ours | 2.55 / 20.5 | 7.27 / - | 10, 10, 10; 10, 10, 0 | 70 / 24 |
| codrna@1000 | 1000 | 8 | 2 | 0.00547 / 0.01 | 0.0112 / 0.0198 | 0.0249 / 0.181 | 0.55, 0.56, 0.14 | 1.57 / 3.13 | 4.09 / 84 | 10, 10, 10; 10, 10, 10 | 7 / 6 |
| cc18_14952 | 9949 | 69 | 2 | 0.228 / 0.103 | 0.402 / 0.274 | 0.833 / 21.1 | 2.22, 1.47, 0.04 | 1.51 / 2 | 4.51 / 78.5 | 10, 10, 10; 10, 10, 10 | 27 / 14 |
| phishing | 11055 | 68 | 2 | 0.197 / 0.097 | 0.419 / 0.349 | 0.853 / - | 2.03, 1.20, only ours | 1.51 / 2 | 4.13 / - | 10, 10, 10; 10, 10, 0 | 25 / 16 |
| w8a | 49749 | 300 | 2 | 11.7 / 11.2 | 15.5 / 18.7 | 25.4 / - | 1.04, 0.83, only ours | 2.5 / 4.75 | 5.5 / - | 10, 10, 10; 10, 10, 0 | 125 / 79 |
| shuttle@10000 | 10000 | 9 | 7 | 0.333 / 0.135 | 0.424 / 0.515 | 1.06 / 12.1 | 2.46, 0.82, 0.09 | 1.77 / 6.76 | 4.79 / 213 | 10, 10, 10; 10, 10, 10 | 24 / 8 |
| seismic@20000 | 20000 | 50 | 3 | 0.893 / 0.718 | 1.56 / 2.35 | 3.07 / 76.4 | 1.24, 0.66, 0.04 | 2.52 / 5.25 | 5.77 / 357 | 10, 10, 10; 10, 10, 10 | 31 / 22 |
| ijcnn1@5000 | 5000 | 22 | 2 | 0.0633 / 0.0274 | 0.0758 / 0.0704 | 0.21 / 0.245 | 2.31, 1.08, 0.86 | 1.64 / 3 | 5.01 / 22 | 10, 10, 10; 10, 10, 10 | 9 / 5 |
| cc18_146195 | 60801 | 127 | 3 | 2.9 / 6.61 | 6.5 / 9.35 | 17.3 / 103 | 0.44, 0.70, 0.17 | 1.3 / 1.51 | 4.77 / 67.5 | 10, 10, 10; 10, 10, 10 | 82 / 102 |
| codrna@2000 | 2000 | 8 | 2 | 0.00712 / 0.0117 | 0.0196 / 0.0231 | 0.0463 / 0.307 | 0.61, 0.85, 0.15 | 1.41 / 2.26 | 3.78 / 73 | 10, 10, 10; 10, 10, 10 | 7 / 5 |
| connect4 | 67557 | 126 | 3 | 3.24 / 2.36 | 7.05 / 8.3 | 17.7 / 53 | 1.37, 0.85, 0.33 | 1.25 / 1.75 | 4.27 / 28 | 10, 10, 10; 10, 10, 10 | 83 / 70 |
| cc18_7592 | 43957 | 109 | 2 | 2.22 / 1.71 | 3.8 / 6.51 | 7.76 / - | 1.30, 0.58, only ours | 1.5 / 4 | 5.25 / - | 10, 10, 10; 10, 10, 0 | 58 / 37 |
| codrna@5000 | 5000 | 8 | 2 | 0.00902 / 0.0161 | 0.0489 / 0.0285 | 0.113 / 1.04 | 0.56, 1.72, 0.11 | 1.27 / 1.51 | 3.27 / 104 | 10, 10, 10; 10, 10, 10 | 8 / 4 |
| seismic | 78823 | 50 | 3 | 3.17 / 1.6 | 5.36 / 4.59 | 10.1 / - | 1.98, 1.17, only ours | 1.75 / 3 | 4.01 / - | 10, 10, 10; 10, 10, 0 | 39 / 19 |
| shuttle | 43500 | 9 | 7 | 1.6 / 0.477 | 2.2 / 2.04 | 5.21 / - | 3.36, 1.08, only ours | 1.89 / 5.75 | 4.78 / - | 10, 10, 10; 10, 10, 0 | 27 / 8 |
| ijcnn1@20000 | 20000 | 22 | 2 | 0.105 / 0.0712 | 0.288 / 0.205 | 0.69 / 1.34 | 1.47, 1.40, 0.51 | 1.25 / 1.76 | 3.75 / 30 | 10, 10, 10; 10, 10, 10 | 11 / 6 |
| ijcnn1 | 49990 | 22 | 2 | 0.165 / 0.117 | 0.833 / 0.342 | 1.83 / 3.4 | 1.41, 2.43, 0.54 | 1.25 / 0.75 | 3.5 / 17 | 10, 10, 10; 10, 10, 10 | 13 / 9 |
| codrna@20000 | 20000 | 8 | 2 | 0.0229 / 0.0596 | 0.151 / 0.175 | 0.454 / 2.85 | 0.38, 0.86, 0.16 | 1.13 / 2.51 | 3.25 / 68.5 | 10, 10, 10; 10, 10, 9 | 7 / 3 |
| codrna | 59535 | 8 | 2 | 0.0656 / 0.295 | 0.191 / 0.28 | 1.48 / 8.89 | 0.22, 0.68, 0.17 | 0.501 / 1 | 3.25 / 59.5 | 10, 10, 10; 10, 10, 10 | 6 / 5 |

Programs and raw results are kept with the study: race_star.py (the race), race_table.py (tables), predict.py (the model), race_star.json (all the figures).
