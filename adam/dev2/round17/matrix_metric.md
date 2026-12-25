# Three changes tried on the final rules (25 December, evening)

All figures: opened data, development. Ratios of reads to the gaps 1e-2 / 1e-3 / 1e-6 against the final rules
(`adam/dev2/round15/psa_r6.py`, `ord=8,cut=0.6`), geometric means over the cells; a gap that is not reached counts as
200 reads. Lists: SMALL = 32 subsamples (10 seeds), BIG = 17 full sets (5 seeds), HARD = 10 synthetic families built
to break the method (20 seeds). "Runs" = runs that reach 1e-6. The options were compared on the same data that gives
the figures.

## 1. A matrix in place of the column scales (`grit_m2.py`)

Metric: P = geometric mean of D^2 and S^-1, where D^2 = diag(1 / (second moment + 4 lam)) and S = mean over the rows
read of h_i x_i x_i', h_i the curvature of the row at its visit. S is renewed each time the number of rows read in the
first pass has doubled, and at the end of that pass. The rows are rotated once per renewal; the loops of the method do
not change.

| list | rules | 1e-2 / 1e-3 / 1e-6 | runs | runs, final rules |
|---|---|---|---|---|
| SMALL, ridge 1/n | matrix | .881 / .888 / .855 | 320 of 320 | 320 |
| SMALL, ridge 1/n | without the factor for the distance | .904 / .909 / .873 | 320 | 320 |
| SMALL, ridge .01/n | matrix | .806 / .770 / .749 | 320 of 320 | 310 |
| SMALL, ridge .01/n | without the factor | .823 / .787 / .782 | 320 | 310 |
| BIG, ridge 1/n | matrix | .886 / .781 / .729 | 85 of 85 | 80 |
| BIG, ridge 1/n | without the factor | .940 / .837 / .759 | 85 | 80 |
| HARD, ridge 1/n | matrix | .885 / .926 / 1.014 | 196 of 200 | 200 |
| HARD, ridge 1/n | without the factor | .945 / .957 / 1.151 | 196 | 200 |

* S from at most 100 d or 200 d rows gives the same reads within 1.5 %; from 50 d rows, within 2.5 %.
* Without the renewal at the end of the first pass: HARD loses 61 runs of 200 (139 arrive). This renewal is needed.
* Largest gains at the gap 1e-3 on the full sets: codrna .755 -> .158 read, ijcnn1 1.25 -> .78, mushrooms 1.26 -> .81,
  seismic 1.75 -> 1.25, phishing 1.56 -> 1.31.
* Price: about 1.5 d^2 multiplications per row of the first pass, and one eigen-decomposition per renewal. My estimate
  (not measured with the compiled codes): no gain in seconds from about 20 columns on for two classes.

## 2. The matrix in the drift only (`psa_r7.py`): refused

Rows keep the diagonal metric; only the drift and the ridge use the matrix (a running Newton direction). It costs one
matrix product per 8 visits instead of a rotation of the rows.

* SMALL: .95 / .94 / 1.01 to 1.03 with 310 of 320 runs (10 runs of cc18_28@600 diverge); ridge .01/n: .90 / .89 / 1.15,
  298 of 320 runs, against 310; BIG .989 / .995 / .82 with 85 of 85 runs.
* HARD: 160 of 200 runs at best, against 200.
* Reason, for one direction of the space: the row steps see the old scale, so the rows' own damping no longer balances a
  drift that is larger by the ratio of the two metrics; the condition "own step + growth <= 1" of the theorem on the
  fitted step is lost there.

## 3. Entries of the table corrected for the coming drift (`psa_r8.py`): refused

Stored entry = residual + rho x (residual - residual of the visit before). Six small problems, 4 seeds, against rho = 0:
rho = .25: 1.006 / 1.007 / .960; rho = .5: 1.006 / 1.032 / 1.102; rho = 1: half of the runs do not arrive;
rho = -.25: 1.000 / .992 / 1.107. The gain at rho = .25 is within the spread of a six-cell comparison.
