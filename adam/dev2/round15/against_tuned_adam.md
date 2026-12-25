# RampSAGA (`grit`) against the tuned Adam of the final test, in reads of the data (opened data, development; 25 December 2026, 18:52)

Measured before the last change of a constant (cut 1 instead of 0.6, `final_rules.md`), which costs 2 to 3 percent of the reads at 1e-6 and nothing at 1e-3.

One line per problem: reads of the method (`psa_r5` with `ord=8`, no tuning, seeds 10 to 19, median, seeds that arrive) / passes of tuned Adam (`adam_star.py`: thousands of
configurations per problem, chosen for reads and for this gap on seeds 0 to 6, reported on seeds 10 to 19, at most 100 passes). `sub`: subsamples of opened data prepared like
the tasks of the final test. Drift once per 8 visits on every problem (for more than two classes the registered program makes it once per 16: same reads). Seconds are not in this table.

```
== sub: reads, ours / tuned Adam (seeds that arrive)
cc18_14952@500     n    500 d    69 K   2 |   2.53 (10) /   3.38 ( 8) |   3.52 (10) /   14.2 ( 6) |   7.52 (10) /     79 (10)
cc18_32@500        n    500 d    17 K  10 |   2.28 (10) /      3 (10) |   3.54 (10) /   10.8 (10) |   7.77 (10) /     51 (10)
cc18_7592@500      n    500 d    86 K   2 |   2.78 (10) /   4.75 (10) |   4.51 (10) /     21 (10) |   10.6 (10) /     77 (10)
cc18_2074@500      n    500 d    37 K   6 |   3.28 (10) /   5.62 (10) |   5.03 (10) /   22.5 (10) |   10.8 (10) /    inf ( 0)
cc18_6@500         n    500 d    17 K  26 |    2.8 (10) /   4.75 (10) |   4.27 (10) /     14 (10) |   9.53 (10) /     42 (10)
cc18_28@500        n    500 d    61 K  10 |   2.02 (10) /    2.5 (10) |   3.03 (10) /      8 (10) |   6.54 (10) /     42 (10)
digits@500         n    500 d    58 K  10 |   2.02 (10) /   3.75 (10) |   3.25 (10) /   17.5 (10) |   6.66 (10) /     84 (10)
cc18_14952@1000    n   1000 d    69 K   2 |   1.51 (10) /      2 (10) |   2.52 (10) /   7.38 (10) |   6.26 (10) /    inf ( 0)
cc18_32@1000       n   1000 d    17 K  10 |   2.02 (10) /    2.5 (10) |   3.04 (10) /      9 (10) |   6.78 (10) /     63 (10)
cc18_7592@1000     n   1000 d    95 K   2 |   2.51 (10) /      4 (10) |   3.55 (10) /     16 (10) |   9.55 (10) /    inf ( 0)
cc18_2074@1000     n   1000 d    37 K   6 |   2.52 (10) /      5 (10) |   4.29 (10) /   20.5 (10) |   9.54 (10) /    inf ( 0)
cc18_146195@1000   n   1000 d   124 K   3 |   2.51 (10) /   5.25 (10) |   4.03 (10) /     21 (10) |   12.5 (10) /    inf ( 0)
cc18_28@1000       n   1000 d    60 K  10 |   1.79 (10) /      2 (10) |   2.78 (10) /      9 (10) |   6.04 (10) /     47 (10)
digits@1000        n   1000 d    61 K  10 |   1.79 (10) /   3.26 (10) |    2.8 (10) /   15.8 (10) |   5.79 (10) /    inf ( 0)
protein@1000       n   1000 d   356 K   3 |   12.5 (10) /     26 (10) |   17.6 (10) /     76 (10) |     33 (10) /    inf ( 0)
codrna@2000        n   2000 d     8 K   2 |  0.516 (10) /      1 (10) |    1.5 (10) /   3.25 ( 9) |   3.54 (10) /    inf ( 1)
ijcnn1@2000        n   2000 d    22 K   2 |    1.5 (10) /   1.12 (10) |   1.76 (10) /      5 (10) |   5.79 (10) /     29 (10)
cc18_14952@2000    n   2000 d    69 K   2 |    1.4 (10) /   1.38 (10) |   2.02 (10) /      6 (10) |   5.65 (10) /    inf ( 0)
cc18_7592@2000     n   2000 d   103 K   2 |   2.25 (10) /      4 (10) |   3.78 (10) /     31 (10) |   9.53 (10) /    inf ( 0)
cc18_146195@2000   n   2000 d   126 K   3 |   2.02 (10) /   3.77 (10) |   3.27 (10) /   10.5 (10) |   12.5 (10) /    inf ( 0)
cc18_6@2000        n   2000 d    17 K  26 |   2.02 (10) /      3 (10) |   3.27 (10) /    inf ( 3) |   8.02 (10) /     69 (10)
sensorless@2000    n   2000 d    48 K  11 |   2.55 (10) /   3.62 (10) |   4.27 (10) /   16.2 (10) |     10 (10) /    inf ( 0)
shuttle@4000       n   4000 d     9 K   6 |   1.27 (10) /  0.875 (10) |   2.03 (10) /    5.5 (10) |   5.25 (10) /    inf ( 0)
cc18_14952@4000    n   4000 d    69 K   2 |   1.27 (10) /   0.75 (10) |   1.77 (10) /      3 (10) |   5.02 (10) /    inf ( 0)
cc18_32@4000       n   4000 d    17 K  10 |   1.52 (10) /    1.5 (10) |   2.29 (10) /      6 (10) |   5.54 (10) /    inf ( 0)
cc18_7592@4000     n   4000 d   107 K   2 |   1.77 (10) /      2 (10) |   2.77 (10) /   7.13 (10) |   9.02 (10) /    inf ( 0)
cc18_2074@4000     n   4000 d    37 K   6 |   1.77 (10) /   2.25 (10) |   3.26 (10) /     12 (10) |   8.04 (10) /    inf ( 0)
cc18_28@4000       n   4000 d    63 K  10 |   1.52 (10) /   1.75 (10) |   2.28 (10) /      9 (10) |   5.01 (10) /     96 (10)
cc18_6@4000        n   4000 d    17 K  26 |   1.77 (10) /      2 (10) |   2.78 (10) /      8 (10) |   7.26 (10) /     90 (10)
cc18_146195@4000   n   4000 d   126 K   3 |   1.77 (10) /      2 (10) |   2.79 (10) /      6 (10) |   11.5 (10) /    inf ( 0)
  gap 0.01: 25 fewer, 5 more, of 30; both arrive on 30: geometric mean 0.741, median 0.752, range 0.48 to 1.69; Adam absent 0, ours absent 0
  gap 0.001: 30 fewer, 0 more, of 30; both arrive on 29: geometric mean 0.288, median 0.309, range 0.12 to 0.59; Adam absent 1, ours absent 0
  gap 1e-06: 30 fewer, 0 more, of 30; both arrive on 12: geometric mean 0.118, median 0.122, range 0.05 to 0.23; Adam absent 18, ours absent 0
== cc18: reads, ours / tuned Adam (seeds that arrive)
cc18_28            n   5058 d    63 K  10 |   1.52 (10) /    1.5 (10) |   2.26 (10) /      9 (10) |   5.03 (10) /    inf ( 0)
cc18_2074          n   5787 d    37 K   6 |   1.52 (10) /      2 (10) |   3.05 (10) /     11 (10) |   8.02 (10) /    inf ( 0)
cc18_32            n   9892 d    17 K  10 |   1.26 (10) /      1 (10) |   2.01 (10) /   4.88 (10) |   5.04 (10) /    inf ( 0)
cc18_14952         n   9949 d    69 K   2 |  0.773 (10) /    0.5 (10) |   1.51 (10) /      2 (10) |   4.39 (10) /   80.5 ( 9)
cc18_6             n  18000 d    17 K  26 |   1.25 (10) /      1 (10) |   2.01 (10) /      4 (10) |   6.03 (10) /    inf ( 0)
cc18_7592          n  43957 d   109 K   2 |  0.784 (10) /   0.75 (10) |    1.5 (10) /      3 (10) |   5.29 (10) /    inf ( 0)
cc18_146195        n  60801 d   127 K   3 |  0.796 (10) /    0.5 (10) |    1.5 (10) /   1.63 (10) |   4.76 (10) /   67.5 (10)
  gap 0.01: 1 fewer, 6 more, of 7; both arrive on 7: geometric mean 1.177, median 1.255, range 0.76 to 1.59; Adam absent 0, ours absent 0
  gap 0.001: 7 fewer, 0 more, of 7; both arrive on 7: geometric mean 0.470, median 0.501, range 0.25 to 0.92; Adam absent 0, ours absent 0
  gap 1e-06: 7 fewer, 0 more, of 7; both arrive on 2: geometric mean 0.062, median 0.063, range 0.05 to 0.07; Adam absent 5, ours absent 0
== stageA: reads, ours / tuned Adam (seeds that arrive)
digits             n   1797 d    64 K  10 |   1.52 (10) /   2.63 (10) |   2.79 (10) /   15.5 (10) |   6.27 (10) /    inf ( 0)
mushrooms          n   8124 d   112 K   2 |  0.255 (10) /   0.15 (10) |   1.26 (10) /    0.5 (10) |   2.75 (10) /   15.2 (10)
phishing           n  11055 d    68 K   2 |  0.772 (10) /    0.5 (10) |   1.51 (10) /      2 (10) |   4.27 (10) /    inf ( 0)
protein            n  17766 d   356 K   3 |    1.5 (10) /   1.63 (10) |   3.04 (10) /      5 (10) |     30 (10) /    inf ( 0)
shuttle            n  43500 d     9 K   7 |   1.25 (10) /      1 (10) |   1.75 (10) /   5.75 (10) |   4.55 (10) /    inf ( 0)
w8a                n  49749 d   300 K   2 |    1.5 (10) /      1 (10) |   2.53 (10) /   4.75 (10) |   5.28 (10) /    inf ( 0)
ijcnn1             n  49990 d    22 K   2 |  0.212 (10) /    0.1 (10) |   1.25 (10) /   0.75 (10) |   3.52 (10) /   13.5 ( 9)
sensorless         n  58509 d    48 K  11 |    1.5 (10) /      3 (10) |   2.53 (10) /     20 (10) |   6.78 (10) /    inf ( 0)
codrna             n  59535 d     8 K   2 | 0.0554 (10) /    0.1 (10) |  0.755 (10) /    0.5 (10) |   3.03 (10) /   58.5 (10)
connect4           n  67557 d   126 K   3 |  0.502 (10) /    0.5 (10) |   1.25 (10) /   1.63 (10) |   4.02 (10) /   27.5 (10)
seismic            n  78823 d    50 K   3 |      1 (10) /   0.75 (10) |   1.75 (10) /   2.38 (10) |      4 (10) /    inf ( 0)
  gap 0.01: 4 fewer, 7 more, of 11; both arrive on 11: geometric mean 1.069, median 1.252, range 0.50 to 2.12; Adam absent 0, ours absent 0
  gap 0.001: 8 fewer, 3 more, of 11; both arrive on 11: geometric mean 0.629, median 0.737, range 0.13 to 2.52; Adam absent 0, ours absent 0
  gap 1e-06: 11 fewer, 0 more, of 11; both arrive on 4: geometric mean 0.137, median 0.163, range 0.05 to 0.26; Adam absent 7, ours absent 0
```
