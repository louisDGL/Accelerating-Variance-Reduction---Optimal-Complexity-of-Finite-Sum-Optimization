# N1 numerics: Adam's stationary mean field in dimension one (H9 instrument; H8/H11, H2, H3, H4, H1)

Agent N1, wave 1b, 2026-12-22 (replaces two runs interrupted on 2026-12-21; their library and first results were
reviewed, tested and kept). Every number below is *numerical*: either a deterministic quadrature of formula H9
(error stated) or a Monte Carlo estimate (standard error, seed and sample size stated). Nothing here is proved.
Notation of `paper/adam/process/BRIEF.md`; `lambda = b pi`, `c = (1-b1)(1-b2)/(1-b1 b2)`,
`S = sum_j w_j/sqrt(u_j)`, `C(b1, b2)` = the Gaussian functional of H2 (`meanfield.C_gauss`).

## 0. Files, commands, compute

- Library `adam/lab/meanfield.py` (written by the first run, unchanged; reviewed line by line: Laplace formula,
  aligned grid `h = ln(1/b2)/m` so that every lag falls on the grid, exact series for the lags below the grid, eps
  kernel `pi^(-1/2) lam^(-1/2) (1 - sqrt(pi) x erfcx(x))`, `x = eps sqrt(lam)`, tail control 1e-17).
- `adam/checks/n1_validate.py` (parts A-G2) -> `adam/results/n1_validate.json`
- `adam/checks/n1_rare.py` (parts table, eps, reddi, dyn, dynpost) -> `adam/results/n1_rare.json`
- `adam/checks/n1_laws.py` (parts h3, h2, h1, h1long) -> `adam/results/n1_laws.json`
- Commands (repository root; each through `python3 adam/tools/cluster.py run -c <n> -t 9 -- ...`):
  `python3 adam/checks/n1_validate.py --part ABC` (first run, 2026-12-21), `--part D --workers 8`,
  `--part E --workers 12`, `--part F --workers 4`, `--part G --workers 5`, `--part G2 --workers 3`; `python3 adam/checks/n1_rare.py --part table,eps,reddi
  --workers 16`, `--part dyn --workers 14`, `--part dynpost --workers 3`; `python3 adam/checks/n1_laws.py --part
  h3,h2,h1 --workers 16`, `--part h1long`. Seeds are fixed in the scripts and stored in the JSON rows.
- Compute (2026-12-22): 10 cluster jobs of 3 to 16 cores, each about one minute: about 1.5 core-hours allocated (at
  most 2), plus a few minutes of single-core checks on the workstation.

## 1. The instrument and its validation (lead H9)

`phi(G) = pi^(-1/2) int_0^inf lam^(-1/2) [sum_j w_j a_j/c_j] prod_k c_k dlam` (H9), evaluated on a uniform grid in
`t = ln lam` (trapezoid rule), eps > 0 through the kernel above. Requires `0 < b2 < 1` and `b1^2 < b2`.

| test | what | result |
|---|---|---|
| A | formula with 2-3 lags vs brute-force enumeration, 3 finite laws x 4 (b1,b2) x 4 G x eps in {0, 1e-3, 0.3} (288 cases) | max abs. diff 6.4e-14 |
| B | aligned grid (infinite memory) vs K explicit lags (b2^K < 1e-12), lattice and Gaussian-mixture laws (32 cases) | max abs. diff 8.6e-14; finer grid changes <= 1.4e-15 |
| C | vs simulation (2000 chains x 2e4-4e4 steps, 10 groups), 12 values incl. eps > 0 and a Bernoulli law | max abs. z 2.14 (lattice b = 3) |
| D1 | the lattice cases of C, new seeds, 8000 chains x 4e4 steps, 20 groups | z = +0.26, +0.27 (b1,b2 = 0.9,0.95); -2.50, -2.44 (0, 0.5; same noise stream) |
| E | the same at G = 0, 6 more seeds each (8000 x 6e4) | pooled: (0, 0.5) -0.0345228 +- 0.0000154 vs exact -0.0345321 (z = +0.60); (0.9, 0.95) -0.0064134 +- 0.0000184 vs -0.0064298 (z = +0.89); scatter chi2 3.8 and 1.5 on 5 dof |
| D2 | rare-event model at its zeros (p_eq/pi down to 2.9e-15): grid vs explicit lags (1100-2300 lags) | max abs. diff 5.4e-15 |
| D3 | rare-event model, simulation at p = (0.5, 1, 2) p_eq, 20000 chains x 3e4 steps | max abs. z 1.41 (9 values, table below) |
| F | b1 = 0: independent conditional Monte Carlo (renewal structure of the occurrences, exact average over the current batch; no Laplace transform), 2e6 samples per value, down to p_eq/pi = 5e-59 | max abs. z 1.85 (12 values, table below) |
| G | the same for b1 = 0.9 and 0.95 (m and v exact given the occurrence history), down to p_eq/pi = 4e-56 | max abs. z 3.01 (15 values, table below); that value ((0.9, 0.95), b pi = 0.003, p = 0.1 p_eq) redone with 2 new seeds x 4e6 samples (G2): z = -1.85, +0.73 (pooled -0.77); there the grid and 2264 explicit lags agree to 1e-9 |

Verdict on H9: **validated (numerical)**. The formula is exact to 1e-13 against brute force; the quadrature is
converged to about 1e-15 absolute; 66 Monte Carlo comparisons (C, D1, D3, E, F, G, G2) give max |z| = 3.01 (one
value among 66, not confirmed by fresh seeds) and otherwise |z| <= 2.50, consistent with chance; the two early
2-sigma deviations of the lattice case (C, D1) did not survive 12 more seeds (E). Error bar
of every exact number below: about 1e-14 absolute on phi; zeros to the bracketing tolerance (1e-11 in ln p, 1e-12
relative in G).

D3 (simulation in the collapsed regime; seeds 303, 404, 505):

| (b1, b2) | b pi | eps | p_eq/pi | p/p_eq | exact phi | simulated phi | z |
|---|---|---|---|---|---|---|---|
| (0.0, 0.95) | 0.01 | 0 | 0.002392 | 0.5 | -0.009832 | -0.009914 ± 0.000078 | -1.04 |
| (0.0, 0.95) | 0.01 | 0 | 0.002392 | 1 | -0.000000 | -0.000104 ± 0.000085 | -1.22 |
| (0.0, 0.95) | 0.01 | 0 | 0.002392 | 2 | +0.012864 | +0.012733 ± 0.000093 | -1.41 |
| (0.9, 0.95) | 0.02 | 0 | 0.1554 | 0.5 | -0.035743 | -0.035698 ± 0.000076 | +0.59 |
| (0.9, 0.95) | 0.02 | 0 | 0.1554 | 1 | -0.000000 | +0.000054 ± 0.000090 | +0.60 |
| (0.9, 0.95) | 0.02 | 0 | 0.1554 | 2 | +0.055560 | +0.055623 ± 0.000103 | +0.62 |
| (0.0, 0.95) | 0.01 | 0.0001 | 0.02694 | 0.5 | -0.019409 | -0.019446 ± 0.000037 | -0.97 |
| (0.0, 0.95) | 0.01 | 0.0001 | 0.02694 | 1 | -0.000000 | -0.000059 ± 0.000054 | -1.08 |
| (0.0, 0.95) | 0.01 | 0.0001 | 0.02694 | 2 | +0.032476 | +0.032386 ± 0.000080 | -1.13 |

F (independent conditional Monte Carlo, b1 = 0, b = 8; seeds 701-704):

| (b1, b2) | b pi | p_eq/pi | p/p_eq | exact phi | conditional MC | z |
|---|---|---|---|---|---|---|
| (0.0, 0.95) | 0.01 | 0.002392 | 0.5 | -0.009832 | -0.010020 ± 0.000102 | -1.85 |
| (0.0, 0.95) | 0.01 | 0.002392 | 1 | -0.000000 | +0.000022 ± 0.000116 | +0.19 |
| (0.0, 0.95) | 0.01 | 0.002392 | 2 | +0.012864 | +0.012861 ± 0.000131 | -0.03 |
| (0.0, 0.95) | 0.003 | 2.857e-15 | 0.1 | -0.003098 | -0.003089 ± 0.000067 | +0.13 |
| (0.0, 0.95) | 0.003 | 2.857e-15 | 1 | -0.000000 | -0.000058 ± 0.000077 | -0.75 |
| (0.0, 0.95) | 0.003 | 2.857e-15 | 10 | +0.004055 | +0.004032 ± 0.000088 | -0.27 |
| (0.0, 0.95) | 0.001 | 5.083e-59 | 0.01 | -0.000730 | -0.000753 ± 0.000042 | -0.55 |
| (0.0, 0.95) | 0.001 | 5.083e-59 | 1 | +0.000000 | +0.000064 ± 0.000047 | +1.37 |
| (0.0, 0.95) | 0.001 | 5.083e-59 | 100 | +0.000873 | +0.000960 ± 0.000051 | +1.71 |
| (0.0, 0.99) | 0.001 | 3.233e-09 | 0.1 | -0.003543 | -0.003563 ± 0.000051 | -0.40 |
| (0.0, 0.99) | 0.001 | 3.233e-09 | 1 | -0.000000 | +0.000070 ± 0.000064 | +1.09 |
| (0.0, 0.99) | 0.001 | 3.233e-09 | 10 | +0.005602 | +0.005691 ± 0.000080 | +1.11 |

G (independent conditional Monte Carlo, b1 > 0, b = 8; seeds 801-805):

| (b1, b2) | b pi | p_eq/pi | p/p_eq | exact phi | conditional MC | z |
|---|---|---|---|---|---|---|
| (0.9, 0.95) | 0.01 | 0.004236 | 0.5 | -0.012272 | -0.012201 ± 0.000138 | +0.51 |
| (0.9, 0.95) | 0.01 | 0.004236 | 1 | -0.000000 | -0.000134 ± 0.000153 | -0.88 |
| (0.9, 0.95) | 0.01 | 0.004236 | 2 | +0.016045 | +0.016159 ± 0.000170 | +0.68 |
| (0.9, 0.95) | 0.003 | 2.46e-14 | 0.1 | -0.003985 | -0.004246 ± 0.000087 | -3.01 |
| (0.9, 0.95) | 0.003 | 2.46e-14 | 1 | -0.000000 | +0.000013 ± 0.000097 | +0.14 |
| (0.9, 0.95) | 0.003 | 2.46e-14 | 10 | +0.005217 | +0.005382 ± 0.000109 | +1.51 |
| (0.9, 0.95) | 0.001 | 4.143e-56 | 0.01 | -0.000947 | -0.000970 ± 0.000054 | -0.43 |
| (0.9, 0.95) | 0.001 | 4.143e-56 | 1 | -0.000000 | +0.000043 ± 0.000058 | +0.73 |
| (0.9, 0.95) | 0.001 | 4.143e-56 | 100 | +0.001134 | +0.001088 ± 0.000063 | -0.73 |
| (0.95, 0.95) | 0.003 | 5.611e-13 | 0.1 | -0.005745 | -0.005881 ± 0.000099 | -1.37 |
| (0.95, 0.95) | 0.003 | 5.611e-13 | 1 | -0.000000 | -0.000025 ± 0.000112 | -0.23 |
| (0.95, 0.95) | 0.003 | 5.611e-13 | 10 | +0.007522 | +0.007617 ± 0.000127 | +0.76 |
| (0.9, 0.99) | 0.001 | 4.024e-09 | 0.1 | -0.003701 | -0.003759 ± 0.000070 | -0.83 |
| (0.9, 0.99) | 0.001 | 4.024e-09 | 1 | -0.000000 | +0.000118 ± 0.000080 | +1.47 |
| (0.9, 0.99) | 0.001 | 4.024e-09 | 10 | +0.005852 | +0.005841 ± 0.000094 | -0.11 |

At b pi = 0.001, (0, 0.95) the MC places the zero at ln p = ln p_eq - 0.37 +- 0.27 (slope 1.74e-4 per unit of
ln p), i.e. it confirms `p_eq/pi = 5e-59` to a factor 0.69 in p (one-standard-error range 0.53-0.90), 0.3 percent in
ln(p_eq/pi).

## 2. H8 / H11: rare events

Model of H8: `g = p - K/b`, `K ~ Bin(b, pi)`, frozen p; `p_eq` = zero of phi in p (searched in ln(p/pi), with a
check of three points below every zero: no second sign change in about 1000 searches). b = 8 and b = 512.

### 2.1 Table (eps = 0): p_eq/pi and the three approximations

Columns: exact zero at b = 8 and b = 512; (i) `1 - c/(2 lambda)`; (i') `1 - C(1-2 pi)/lambda` (exact first-order
law with the Gaussian constant of H2, b = 512); (ii) Kar's periodic formula `kappa/(2(exp(kappa/2)-1))`,
`kappa = (1-b2)/lambda` (as reported by `paper/adam/notes/lit_adam_limit.md`, Q4; not re-read by me); (iii) H11:
zero of the most-recent-occurrence sum, and its crude closed form; theta = ln(1/b2)/(2 lambda). At b = 8,
b pi = 5 has pi > 1/2 and the bias changes sign (zero above pi).

**(beta1, beta2) = (0.0, 0.95)**

| b pi | exact b=8 | exact b=512 | 1-c/(2 b pi) | 1-C(1-2pi)/(b pi) | Kar periodic | H11 sum zero | H11 crude | theta |
|---|---|---|---|---|---|---|---|---|
| 10 | – | 0.9979 | 0.9975 | 0.9979 | 0.9988 | – | – | 0.00 |
| 5 | 1.0011 | 0.9958 | 0.9950 | 0.9958 | 0.9975 | – | – | 0.01 |
| 3 | 0.9982 | 0.9929 | 0.9917 | 0.9929 | 0.9958 | – | – | 0.01 |
| 2 | 0.9945 | 0.9893 | 0.9875 | 0.9893 | 0.9938 | – | – | 0.01 |
| 1 | 0.9835 | 0.9784 | 0.9750 | 0.9786 | 0.9876 | – | – | 0.03 |
| 0.5 | 0.9611 | 0.9563 | 0.9500 | 0.9571 | 0.9752 | – | – | 0.05 |
| 0.3 | 0.9304 | 0.9260 | 0.9167 | 0.9285 | 0.9589 | 0.9900 | 0.7643 | 0.09 |
| 0.2 | 0.8911 | 0.8871 | 0.8750 | 0.8927 | 0.9388 | 0.9589 | 1.1022 | 0.13 |
| 0.1 | 0.7702 | 0.7672 | 0.7500 | 0.7853 | 0.8802 | 0.8218 | 1.8191 | 0.26 |
| 0.05 | 0.5406 | 0.5387 | 0.5000 | 0.5706 | 0.7707 | 0.5715 | 2.0742 | 0.51 |
| 0.03 | 0.2989 | 0.2978 | 0.1667 | 0.2842 | 0.6405 | 0.3193 | 1.3384 | 0.85 |
| 0.02 | 0.1181 | 0.1176 | -0.2500 | -0.0737 | 0.5019 | 0.1288 | 0.5058 | 1.28 |
| 0.01 | 2.392e-03 | 2.378e-03 | -1.5000 | -1.1475 | 0.2236 | 2.768e-03 | 7.736e-03 | 2.56 |
| 0.005 | 5.620e-08 | 5.579e-08 | -4.0000 | -3.2950 | 0.0339 | 6.829e-08 | 1.529e-07 | 5.13 |
| 0.003 | 2.857e-15 | 2.834e-15 | -7.3333 | -6.1584 | 2.004e-03 | 3.552e-15 | 7.341e-15 | 8.55 |
| 0.002 | 2.411e-25 | 2.390e-25 | -11.500 | -9.7377 | 4.658e-05 | 3.038e-25 | 6.032e-25 | 12.82 |
| 0.001 | 5.083e-59 | 5.032e-59 | -24.000 | -20.475 | 3.472e-10 | 6.510e-59 | 1.239e-58 | 25.65 |

**(beta1, beta2) = (0.0, 0.99)**

| b pi | exact b=8 | exact b=512 | 1-c/(2 b pi) | 1-C(1-2pi)/(b pi) | Kar periodic | H11 sum zero | H11 crude | theta |
|---|---|---|---|---|---|---|---|---|
| 10 | – | 0.9995 | 0.9995 | 0.9995 | 0.9998 | – | – | 0.00 |
| 5 | 1.0002 | 0.9991 | 0.9990 | 0.9991 | 0.9995 | – | – | 0.00 |
| 3 | 0.9996 | 0.9984 | 0.9983 | 0.9984 | 0.9992 | – | – | 0.00 |
| 2 | 0.9988 | 0.9976 | 0.9975 | 0.9976 | 0.9988 | – | – | 0.00 |
| 1 | 0.9964 | 0.9952 | 0.9950 | 0.9952 | 0.9975 | – | – | 0.01 |
| 0.5 | 0.9915 | 0.9903 | 0.9900 | 0.9904 | 0.9950 | – | – | 0.01 |
| 0.3 | 0.9850 | 0.9839 | 0.9833 | 0.9839 | 0.9917 | 0.9995 | 0.3395 | 0.02 |
| 0.2 | 0.9769 | 0.9758 | 0.9750 | 0.9759 | 0.9876 | 0.9975 | 0.5088 | 0.03 |
| 0.1 | 0.9524 | 0.9514 | 0.9500 | 0.9517 | 0.9752 | 0.9805 | 1.0000 | 0.05 |
| 0.05 | 0.9030 | 0.9022 | 0.9000 | 0.9034 | 0.9508 | 0.9261 | 1.8654 | 0.10 |
| 0.03 | 0.8370 | 0.8363 | 0.8333 | 0.8389 | 0.9190 | 0.8530 | 2.7245 | 0.17 |
| 0.02 | 0.7546 | 0.7540 | 0.7500 | 0.7584 | 0.8802 | 0.7665 | 3.3369 | 0.25 |
| 0.01 | 0.5183 | 0.5179 | 0.5000 | 0.5167 | 0.7707 | 0.5277 | 3.1440 | 0.50 |
| 0.005 | 0.1781 | 0.1779 | -8.882e-16 | 0.0333 | 0.5820 | 0.1857 | 0.9850 | 1.01 |
| 0.003 | 0.0229 | 0.0229 | -0.6667 | -0.6111 | 0.3881 | 0.0248 | 0.0938 | 1.68 |
| 0.002 | 8.162e-04 | 8.151e-04 | -1.5000 | -1.4167 | 0.2236 | 9.151e-04 | 2.693e-03 | 2.51 |
| 0.001 | 3.233e-09 | 3.227e-09 | -4.0000 | -3.8333 | 0.0339 | 3.779e-09 | 8.906e-09 | 5.03 |

**(beta1, beta2) = (0.9, 0.95)**

| b pi | exact b=8 | exact b=512 | 1-c/(2 b pi) | 1-C(1-2pi)/(b pi) | Kar periodic | H11 sum zero | H11 crude | theta |
|---|---|---|---|---|---|---|---|---|
| 10 | – | 0.9985 | 0.9983 | 0.9985 | 0.9988 | – | – | 0.00 |
| 5 | 1.0008 | 0.9970 | 0.9966 | 0.9970 | 0.9975 | – | – | 0.01 |
| 3 | 0.9987 | 0.9949 | 0.9943 | 0.9949 | 0.9958 | – | – | 0.01 |
| 2 | 0.9961 | 0.9923 | 0.9914 | 0.9923 | 0.9938 | – | – | 0.01 |
| 1 | 0.9882 | 0.9844 | 0.9828 | 0.9846 | 0.9876 | – | – | 0.03 |
| 0.5 | 0.9721 | 0.9685 | 0.9655 | 0.9691 | 0.9752 | – | – | 0.05 |
| 0.3 | 0.9500 | 0.9465 | 0.9425 | 0.9485 | 0.9589 | 0.2664 | 0.7819 | 0.09 |
| 0.2 | 0.9212 | 0.9180 | 0.9138 | 0.9227 | 0.9388 | 0.3452 | 1.1404 | 0.13 |
| 0.1 | 0.8269 | 0.8242 | 0.8276 | 0.8454 | 0.8802 | 0.4629 | 1.9477 | 0.26 |
| 0.05 | 0.6175 | 0.6155 | 0.6552 | 0.6908 | 0.7707 | 0.4529 | 2.3778 | 0.51 |
| 0.03 | 0.3639 | 0.3626 | 0.4253 | 0.4846 | 0.6405 | 0.3029 | 1.6806 | 0.85 |
| 0.02 | 0.1554 | 0.1548 | 0.1379 | 0.2268 | 0.5019 | 0.1386 | 0.7117 | 1.28 |
| 0.01 | 4.236e-03 | 4.213e-03 | -0.7241 | -0.5464 | 0.2236 | 4.091e-03 | 0.0153 | 2.56 |
| 0.005 | 1.953e-07 | 1.939e-07 | -2.4483 | -2.0929 | 0.0339 | 1.978e-07 | 5.994e-07 | 5.13 |
| 0.003 | 2.460e-14 | 2.441e-14 | -4.7471 | -4.1548 | 2.004e-03 | 2.547e-14 | 7.153e-14 | 8.55 |
| 0.002 | 6.471e-24 | 6.416e-24 | -7.6207 | -6.7322 | 4.658e-05 | 6.787e-24 | 1.835e-23 | 12.82 |
| 0.001 | 4.143e-56 | 4.103e-56 | -16.241 | -14.465 | 3.472e-10 | 4.416e-56 | 1.147e-55 | 25.65 |

**(beta1, beta2) = (0.9, 0.99)**

| b pi | exact b=8 | exact b=512 | 1-c/(2 b pi) | 1-C(1-2pi)/(b pi) | Kar periodic | H11 sum zero | H11 crude | theta |
|---|---|---|---|---|---|---|---|---|
| 10 | – | 0.9996 | 0.9995 | 0.9996 | 0.9998 | – | – | 0.00 |
| 5 | 1.0002 | 0.9991 | 0.9991 | 0.9991 | 0.9995 | – | – | 0.00 |
| 3 | 0.9996 | 0.9985 | 0.9985 | 0.9985 | 0.9992 | – | – | 0.00 |
| 2 | 0.9989 | 0.9978 | 0.9977 | 0.9978 | 0.9988 | – | – | 0.00 |
| 1 | 0.9966 | 0.9956 | 0.9954 | 0.9956 | 0.9975 | – | – | 0.01 |
| 0.5 | 0.9922 | 0.9911 | 0.9908 | 0.9911 | 0.9950 | – | – | 0.01 |
| 0.3 | 0.9862 | 0.9851 | 0.9847 | 0.9852 | 0.9917 | 0.2698 | 0.3398 | 0.02 |
| 0.2 | 0.9787 | 0.9776 | 0.9771 | 0.9778 | 0.9876 | 0.3556 | 0.5094 | 0.03 |
| 0.1 | 0.9560 | 0.9550 | 0.9541 | 0.9555 | 0.9752 | 0.5168 | 1.0023 | 0.05 |
| 0.05 | 0.9099 | 0.9091 | 0.9083 | 0.9110 | 0.9508 | 0.6491 | 1.8741 | 0.10 |
| 0.03 | 0.8473 | 0.8466 | 0.8471 | 0.8517 | 0.9190 | 0.6905 | 2.7458 | 0.17 |
| 0.02 | 0.7677 | 0.7671 | 0.7706 | 0.7775 | 0.8802 | 0.6720 | 3.3761 | 0.25 |
| 0.01 | 0.5327 | 0.5323 | 0.5413 | 0.5550 | 0.7707 | 0.5037 | 3.2182 | 0.50 |
| 0.005 | 0.1857 | 0.1855 | 0.0826 | 0.1101 | 0.5820 | 0.1857 | 1.0321 | 1.01 |
| 0.003 | 0.0245 | 0.0244 | -0.5291 | -0.4832 | 0.3881 | 0.0256 | 0.1013 | 1.68 |
| 0.002 | 9.048e-04 | 9.035e-04 | -1.2936 | -1.2249 | 0.2236 | 9.809e-04 | 3.026e-03 | 2.51 |
| 0.001 | 4.024e-09 | 4.017e-09 | -3.5872 | -3.4498 | 0.0339 | 4.550e-09 | 1.124e-08 | 5.03 |

**(beta1, beta2) = (0.9, 0.999)**

| b pi | exact b=8 | exact b=512 | 1-c/(2 b pi) | 1-C(1-2pi)/(b pi) | Kar periodic | H11 sum zero | H11 crude | theta |
|---|---|---|---|---|---|---|---|---|
| 10 | – | 1.0000 | 1.0000 | 1.0000 | 1.0000 | – | – | 0.00 |
| 5 | 1.0000 | 0.9999 | 0.9999 | 0.9999 | 1.0000 | – | – | 0.00 |
| 3 | 1.0000 | 0.9998 | 0.9998 | 0.9998 | 0.9999 | – | – | 0.00 |
| 2 | 0.9999 | 0.9998 | 0.9998 | 0.9998 | 0.9999 | – | – | 0.00 |
| 1 | 0.9996 | 0.9995 | 0.9995 | 0.9995 | 0.9998 | – | – | 0.00 |
| 0.5 | 0.9991 | 0.9990 | 0.9990 | 0.9990 | 0.9995 | – | – | 0.00 |
| 0.3 | 0.9985 | 0.9984 | 0.9983 | 0.9984 | 0.9992 | 0.2703 | 0.1058 | 0.00 |
| 0.2 | 0.9977 | 0.9975 | 0.9975 | 0.9975 | 0.9988 | 0.3571 | 0.1588 | 0.00 |
| 0.1 | 0.9952 | 0.9951 | 0.9950 | 0.9951 | 0.9975 | 0.5260 | 0.3181 | 0.01 |
| 0.05 | 0.9902 | 0.9901 | 0.9901 | 0.9901 | 0.9950 | 0.6877 | 0.6354 | 0.01 |
| 0.03 | 0.9836 | 0.9835 | 0.9835 | 0.9835 | 0.9917 | 0.7811 | 1.0532 | 0.02 |
| 0.02 | 0.9754 | 0.9753 | 0.9752 | 0.9753 | 0.9876 | 0.8339 | 1.5633 | 0.03 |
| 0.01 | 0.9506 | 0.9505 | 0.9504 | 0.9506 | 0.9752 | 0.8790 | 2.9860 | 0.05 |
| 0.005 | 0.9011 | 0.9010 | 0.9009 | 0.9012 | 0.9508 | 0.8676 | 5.2612 | 0.10 |
| 0.003 | 0.8348 | 0.8347 | 0.8348 | 0.8354 | 0.9190 | 0.8169 | 7.1226 | 0.17 |
| 0.002 | 0.7519 | 0.7518 | 0.7522 | 0.7531 | 0.8802 | 0.7418 | 7.9354 | 0.25 |
| 0.001 | 0.5073 | 0.5072 | 0.5045 | 0.5062 | 0.7707 | 0.5058 | 5.6313 | 0.50 |

**(beta1, beta2) = (0.95, 0.95)**

| b pi | exact b=8 | exact b=512 | 1-c/(2 b pi) | 1-C(1-2pi)/(b pi) | Kar periodic | H11 sum zero | H11 crude | theta |
|---|---|---|---|---|---|---|---|---|
| 10 | – | 0.9989 | 0.9987 | 0.9989 | 0.9988 | – | – | 0.00 |
| 5 | 1.0006 | 0.9977 | 0.9974 | 0.9977 | 0.9975 | – | – | 0.01 |
| 3 | 0.9990 | 0.9961 | 0.9957 | 0.9962 | 0.9958 | – | – | 0.01 |
| 2 | 0.9970 | 0.9942 | 0.9936 | 0.9942 | 0.9938 | – | – | 0.01 |
| 1 | 0.9911 | 0.9882 | 0.9872 | 0.9884 | 0.9876 | – | – | 0.03 |
| 0.5 | 0.9789 | 0.9762 | 0.9744 | 0.9767 | 0.9752 | – | – | 0.05 |
| 0.3 | 0.9622 | 0.9595 | 0.9573 | 0.9611 | 0.9589 | 0.1479 | 0.8101 | 0.09 |
| 0.2 | 0.9403 | 0.9377 | 0.9359 | 0.9416 | 0.9388 | 0.2037 | 1.2026 | 0.13 |
| 0.1 | 0.8665 | 0.8642 | 0.8718 | 0.8832 | 0.8802 | 0.3146 | 2.1659 | 0.26 |
| 0.05 | 0.6871 | 0.6852 | 0.7436 | 0.7664 | 0.7707 | 0.3680 | 2.9405 | 0.51 |
| 0.03 | 0.4402 | 0.4389 | 0.5726 | 0.6107 | 0.6405 | 0.2858 | 2.3945 | 0.85 |
| 0.02 | 0.2103 | 0.2095 | 0.3590 | 0.4160 | 0.5019 | 0.1509 | 1.2104 | 1.28 |
| 0.01 | 8.757e-03 | 8.715e-03 | -0.2821 | -0.1680 | 0.2236 | 6.868e-03 | 0.0443 | 2.56 |
| 0.005 | 1.107e-06 | 1.100e-06 | -1.5641 | -1.3360 | 0.0339 | 9.019e-07 | 5.014e-06 | 5.13 |
| 0.003 | 5.611e-13 | 5.571e-13 | -3.2735 | -2.8933 | 2.004e-03 | 4.653e-13 | 2.466e-12 | 8.55 |
| 0.002 | 8.553e-22 | 8.486e-22 | -5.4103 | -4.8400 | 4.658e-05 | 7.167e-22 | 3.713e-21 | 12.82 |
| 0.001 | 1.093e-51 | 1.083e-51 | -11.821 | -10.680 | 3.472e-10 | 9.286e-52 | 4.694e-51 | 25.65 |

### 2.2 Where each approximation is within 10 percent of p_eq/pi

b = 512 (b = 8 identical up to the end points); grid of 0.1 decade in lambda (each boundary known to a factor
1.26); "log" = within 10 percent of ln(p_eq/pi), for the collapsed points (p_eq/pi < 0.5).

| (b1, b2) | 1 - c/(2 lambda) | 1 - C(1-2pi)/lambda | Kar periodic | H11 sum (ratio) | H11 sum (log) | H11 crude (log) |
|---|---|---|---|---|---|---|
| (0, 0.95) | lambda >= 0.05 | >= 0.03 | >= 0.16 | [0.02, 0.4] | <= 0.04 | <= 0.0063 |
| (0, 0.99) | >= 0.0079 | >= 0.0079 | >= 0.03 | [0.003, 0.4] | <= 0.0079 | <= 0.0013 |
| (0.9, 0.95) | >= 0.05 | >= 0.063 | >= 0.1 | [0.001, 0.016] | <= 0.02 | <= 0.005 |
| (0.9, 0.99) | >= 0.0063 | >= 0.0063 | >= 0.03 | [0.002, 0.016] | <= 0.0079 | <= 0.0013 |
| (0.9, 0.999) | whole grid (>= 0.001) | whole grid | >= 0.0032 | <= 0.0126 | no collapsed point | no collapsed point |
| (0.95, 0.95) | >= 0.05 | >= 0.063 | >= 0.063 | nowhere | <= 0.0126 | <= 0.004 |

In terms of `kappa = (1-b2)/lambda`: the first-order law holds to 10 percent for kappa <= 1.0-1.6; Kar's periodic
formula only for kappa <= 0.32-0.33 (b1 = 0, (0.9, 0.99), (0.9, 0.999)), 0.5 (0.9, 0.95), 0.8 (0.95, 0.95). At first order the
random-arrival bias is `C/lambda`, which tends to `kappa/2` as b2 -> 1 (b1 = 0), twice Kar's periodic `kappa/4`:
e.g. (0, 0.99), lambda = 0.1: 1 - p_eq/pi = 0.0486 (b = 512), periodic 0.0248.

### 2.3 The collapse

- Half point: p_eq/pi = 1/2 at lambda_1/2 = 0.92 (1-b2) for (0, 0.95), 0.97 (1-b2) for (0, 0.99), 0.78 (1-b2) for
  (0.9, 0.95), 0.94 (1-b2) for (0.9, 0.99), 0.68 (1-b2) for (0.95, 0.95) (below the grid for (0.9, 0.999)); i.e.
  kappa_1/2 = 1.03-1.48, against 2.51 for Kar's periodic formula.
- Faster than exponential in 1/lambda: `lambda ln(p_eq/pi)` keeps decreasing like `(ln(1/b2)/2) ln lambda`; at
  lambda = 0.001 it is -0.1342 (0, 0.95), -0.0196 (0, 0.99), -0.1275 (0.9, 0.95), -0.0193 (0.9, 0.99), -0.1174
  (0.95, 0.95); the crude closed form of H11 gives -0.1333, -0.0185, -0.1265, -0.0183, -0.1159; the periodic law
  tends to the constant -(1-b2)/2 (-0.0218 and -0.0034 at lambda = 0.001). Example: (0, 0.95), lambda = 0.001:
  p_eq/pi = 5.0e-59 (random arrivals, confirmed by F; (0.9, 0.95): 4.1e-56, confirmed by G) against 3.5e-10
  (periodic).
- H11 crude closed form / exact zero, for theta >= 2.5: between 2.46 and 5.08 (52 grid points; max at (0.95, 0.95),
  lambda = 0.01): the brief's "within a factor of about 5" holds. H11 sum / exact for theta >= 1: 0.68 to 1.29.
- Dependence on b at fixed lambda: |ln(p_eq,b=8 / p_eq,b=512)| <= 0.0101 for lambda <= 1; relative difference of
  ln(p_eq/pi) <= 1.8 percent in the collapsed regime. p_eq/pi is a function of lambda (and b1, b2) to 1 percent.

Verdict on H8 (eps = 0): first part **supported with a corrected constant**: the relative underestimate is
`C(b1,b2)(1-2pi)/(b pi)` to 10 percent for kappa <= 1-1.6, where `C/(c/2)` = 0.86 (0, 0.95), 0.97 (0, 0.99),
0.90 (0.9, 0.95), 0.97 (0.9, 0.99), 0.997 (0.9, 0.999), 0.91 (0.95, 0.95); `c/(2 b pi)` overestimates it by 0.3-16
percent (b2 = 0.999 to 0.95). Second part (sign descent, b1 = b2 = 0): exact without numerics, `E sign g = 2(1-pi)^b - 1`
for p < 1/b, so p is driven to 0 iff `(1-pi)^b > 1/2`. For Adam with b2 > 0 and eps = 0 a positive zero exists at
every lambda tested (down to 0.001), but it collapses super-exponentially once lambda < about (1-b2). H11 **supported**:
the zero of its sum tracks ln(p_eq/pi) to 10 percent for lambda <= 0.008 (b2 = 0.99) and lambda <= 0.013-0.04
(b2 = 0.95).

### 2.4 eps > 0: where the collapse stops

Zeros for eps in {1e-8, 1e-6, 1e-4}, lambda from 1 to 1e-5. Entries: p_eq/pi at lambda = 1e-3 / 1e-4 / 1e-5,
then [eps b S_eps ; eps b S], with `S_eps = sum_j w_j/(sqrt(u_j) + eps b)` (full table in the JSON, part `eps`).

| (b1, b2) | b | eps = 1e-8 | eps = 1e-6 | eps = 1e-4 |
|---|---|---|---|---|
| (0.0, 0.95) | 8 | 6.364e-07 / 3.790e-07 / 3.598e-07 [3.578e-07; 3.578e-07] | 5.312e-05 / 3.722e-05 / 3.592e-05 [3.578e-05; 3.578e-05] | 4.420e-03 / 3.643e-03 / 3.573e-03 [3.565e-03; 3.578e-03] |
| (0.0, 0.95) | 512 | 3.460e-05 / 2.386e-05 / 2.299e-05 [2.290e-05; 2.290e-05] | 2.882e-03 / 2.339e-03 / 2.290e-03 [2.285e-03; 2.290e-03] | 0.1981 / 0.1875 / 0.1864 [0.1863; 0.2290] |
| (0.0, 0.99) | 8 | 1.297e-05 / 1.055e-06 / 8.224e-07 [8.000e-07; 8.000e-07] | 4.901e-04 / 9.620e-05 / 8.149e-05 [7.999e-05; 8.000e-05] | 0.0192 / 8.710e-03 / 8.011e-03 [7.937e-03; 8.000e-03] |
| (0.0, 0.99) | 512 | 3.439e-04 / 6.212e-05 / 5.220e-05 [5.120e-05; 5.120e-05] | 0.0134 / 5.640e-03 / 5.146e-03 [5.094e-03; 5.120e-03] | 0.4010 / 0.3452 / 0.3393 [0.3386; 0.5120] |
| (0.9, 0.95) | 8 | 8.282e-07 / 4.945e-07 / 4.696e-07 [4.669e-07; 4.669e-07] | 6.910e-05 / 4.856e-05 / 4.688e-05 [4.669e-05; 4.669e-05] | 5.739e-03 / 4.745e-03 / 4.655e-03 [4.645e-03; 4.669e-03] |
| (0.9, 0.95) | 512 | 4.501e-05 / 3.113e-05 / 3.001e-05 [2.988e-05; 2.988e-05] | 3.744e-03 / 3.048e-03 / 2.985e-03 [2.979e-03; 2.988e-03] | 0.2402 / 0.2279 / 0.2266 [0.2265; 0.2988] |
| (0.9, 0.99) | 8 | 1.361e-05 / 1.104e-06 / 8.615e-07 [8.380e-07; 8.380e-07] | 5.127e-04 / 1.007e-04 / 8.535e-05 [8.379e-05; 8.380e-05] | 0.0200 / 9.117e-03 / 8.388e-03 [8.310e-03; 8.380e-03] |
| (0.9, 0.99) | 512 | 3.598e-04 / 6.505e-05 / 5.468e-05 [5.363e-05; 5.363e-05] | 0.0140 / 5.904e-03 / 5.389e-03 [5.334e-03; 5.363e-03] | 0.4125 / 0.3556 / 0.3496 [0.3489; 0.5363] |
| (0.9, 0.999) | 8 | 0.5073 / 3.090e-05 / 3.275e-06 [2.541e-06; 2.541e-06] | 0.5076 / 1.216e-03 / 2.986e-04 [2.541e-04; 2.541e-04] | 0.5339 / 0.0477 / 0.0266 [0.0248; 0.0254] |
| (0.9, 0.999) | 512 | 0.5075 / 8.517e-04 / 1.928e-04 [1.626e-04; 1.626e-04] | 0.5255 / 0.0335 / 0.0173 [0.0160; 0.0163] | 0.8336 / 0.6635 / 0.6242 [0.6192; 1.6264] |
| (0.95, 0.95) | 8 | 1.237e-06 / 7.470e-07 / 7.104e-07 [7.065e-07; 7.065e-07] | 1.031e-04 / 7.334e-05 / 7.089e-05 [7.062e-05; 7.065e-05] | 8.447e-03 / 7.064e-03 / 6.938e-03 [6.924e-03; 7.065e-03] |
| (0.95, 0.95) | 512 | 6.717e-05 / 4.703e-05 / 4.538e-05 [4.520e-05; 4.521e-05] | 5.534e-03 / 4.557e-03 / 4.469e-03 [4.459e-03; 4.521e-03] | 0.2949 / 0.2809 / 0.2795 [0.2793; 0.4521] |

- Limit (numerical): p_eq/pi -> `eps b S_eps` as lambda -> 0 (b, eps fixed); at lambda = 1e-5 within 2 percent whenever
  lambda J_eps < 0.02 (0.8 percent in the one case with eps b > sqrt(1-b2), where J_eps < 0). The H11 guess `eps b S` is the limit eps b << sqrt(1-b2) of this; it is 23
  percent too high at (0, 0.95), b = 512, eps = 1e-4 and a factor 2.6 too high at (0.9, 0.999), b = 512, eps = 1e-4.
- Approach (heuristic law, checked against the exact evaluator): `p_eq/pi = eps b S_eps exp(lambda J_eps)`,
  `J_eps = ln((1-b2)/(eps b)^2)/ln(1/b2)` = the number of steps after an occurrence before sqrt(v) falls below eps
  (renewal argument: the down-push p/eps acts only then, with probability (1-lambda)^J_eps). Ratio of the exact zero
  to this law (cases with J_eps > 0): [0.994, 1.016] for lambda J_eps <= 0.1 (98 grid points), [0.979, 1.036] for <= 0.5 (144), [0.865,
  1.036] for <= 1 (168); it fails beyond (the eps = 0 zero takes over). So the collapse stops at
  `p_eq ~ eps lambda S_eps e^(lambda J_eps)` if this exceeds the eps = 0 zero. With the default eps = 1e-8 and
  b = 512 the floor is p_eq/pi = 2e-5 to 1.6e-4: eps does not rescue a rare class unless eps b S_eps is of order one.

### 2.5 Dynamic check: the actual Adam iteration on the logit

z = logit p, gradient p - K/b, b = 64, constant lr, 1000 chains, m = 0 and v = pi(1-pi)/b at start, starts at
p = pi and at p = p_eq/e; mean-field ODE `dx/d(lr t) = -(1-p) phi(p)`, x = ln(p/pi), exact phi tabulated (116
points). Window = last 2/(rate lr) steps; "sim - ODE" compares window means (removes the residual transient).
Seeds 1000 + 10 case + 2 k + start.

| case | start | lr | steps | x_eq | window mean of x (sim) | ODE window mean | sim - ODE (z) | mean speed over first 5 percent, sim / ODE (per lr per step) | max abs(median - ODE) |
|---|---|---|---|---|---|---|---|---|---|
| (0.9, 0.99), b pi = 0.05 | pi | 0.001 | 22002 | -0.0952 | -0.0905 ± 0.0012 | -0.0923 | +0.0018 (+1.45) | -0.0172 / -0.0185 | 0.007 |
| (0.9, 0.99), b pi = 0.05 | pi | 0.0003 | 73342 | -0.0952 | -0.0912 ± 0.0007 | -0.0923 | +0.0012 (+1.71) | -0.0179 / -0.0183 | 0.003 |
| (0.9, 0.99), b pi = 0.05 | below | 0.001 | 35768 | -0.0952 | -0.0974 ± 0.0012 | -0.0982 | +0.0008 (+0.62) | +0.1205 / +0.1214 | 0.005 |
| (0.9, 0.99), b pi = 0.05 | below | 0.0003 | 119226 | -0.0952 | -0.0980 ± 0.0006 | -0.0982 | +0.0002 (+0.35) | +0.1219 / +0.1218 | 0.003 |
| (0.9, 0.95), b pi = 0.02 | pi | 0.001 | 111246 | -1.8651 | -1.8657 ± 0.0048 | -1.8623 | -0.0034 (-0.71) | -0.1384 / -0.1374 | 0.024 |
| (0.9, 0.95), b pi = 0.02 | pi | 0.0003 | 370821 | -1.8651 | -1.8607 ± 0.0026 | -1.8623 | +0.0016 (+0.63) | -0.1346 / -0.1343 | 0.010 |
| (0.9, 0.95), b pi = 0.02 | below | 0.001 | 114549 | -1.8651 | -1.8735 ± 0.0051 | -1.8681 | -0.0054 (-1.06) | +0.0426 / +0.0419 | 0.022 |
| (0.9, 0.95), b pi = 0.02 | below | 0.0003 | 381830 | -1.8651 | -1.8681 ± 0.0028 | -1.8681 | +0.0000 (+0.01) | +0.0416 / +0.0416 | 0.014 |
| (0.0, 0.95), b pi = 0.01 | pi | 0.002 | 242993 | -6.0409 | -6.0589 ± 0.0155 | -6.0382 | -0.0207 (-1.33) | -0.1377 / -0.1388 | 0.093 |
| (0.0, 0.95), b pi = 0.01 | pi | 0.001 | 485986 | -6.0409 | -6.0500 ± 0.0108 | -6.0382 | -0.0118 (-1.09) | -0.1365 / -0.1370 | 0.054 |
| (0.0, 0.95), b pi = 0.01 | pi | 0.0005 | 971973 | -6.0409 | -6.0320 ± 0.0079 | -6.0382 | +0.0062 (+0.78) | -0.1326 / -0.1330 | 0.030 |
| (0.0, 0.95), b pi = 0.01 | below | 0.002 | 222443 | -6.0409 | -6.0410 ± 0.0158 | -6.0441 | +0.0030 (+0.19) | +0.0124 / +0.0116 | 0.101 |
| (0.0, 0.95), b pi = 0.01 | below | 0.001 | 444886 | -6.0409 | -6.0376 ± 0.0108 | -6.0441 | +0.0064 (+0.59) | +0.0122 / +0.0116 | 0.056 |
| (0.0, 0.95), b pi = 0.01 | below | 0.0005 | 889773 | -6.0409 | -6.0365 ± 0.0077 | -6.0441 | +0.0076 (+0.98) | +0.0120 / +0.0115 | 0.038 |

Extrapolation of (sim - ODE) to lr -> 0 (weighted linear fit): +0.0009 +- 0.0011 (pi) and -0.0000 +- 0.0011 (below)
for (0.9, 0.99), b pi = 0.05; +0.0038 +- 0.0042 and +0.0024 +- 0.0045 for (0.9, 0.95), b pi = 0.02; +0.0136 +-
0.0115 and +0.0092 +- 0.0114 for (0, 0.95), b pi = 0.01 (x_eq = -6.041). Verdict: the iteration drifts to the
predicted p_eq, including the collapsed case p_eq = 2.4e-3 pi: the lr -> 0 limits agree with the prediction within
1.2 standard errors, the standard error being 0.011 in ln p (1.1 percent in p); the speed matches the mean field to
within 7 percent (0.1-1 percent in most runs) (e.g. -0.1326 vs -0.1330 lr per step for the initial fall of ln p in
the collapsed case). Time to come within 0.05 of x_eq from p = pi: lr t = 3.0, 48.7, 238.5; relaxation rate at
p_eq: 0.210, 0.0639, 0.0162 per unit of lr t (so about 2.4e5 steps at lr = 1e-3 for the collapsed case).

### 2.6 The Reddi et al. counterexample (g = +1010 w.p. 0.01, -10 otherwise; mean +0.2)

| b1 | b2 | phi (exact) |
|---|---|---|
| 0.0 | 0.5 | -0.882939 |
| 0.0 | 0.82 | -0.708681 |
| 0.0 | 0.9 | -0.563883 |
| 0.0 | 0.95 | -0.367766 |
| 0.0 | 0.99 | -0.061112 |
| 0.0 | 0.995 | -0.025410 |
| 0.0 | 0.999 | -0.003013 |
| 0.0 | 0.9995 | -0.000497 |
| 0.0 | 0.9999 | +0.001481 |
| 0.9 | 0.82 | -0.651503 |
| 0.9 | 0.9 | -0.541039 |
| 0.9 | 0.95 | -0.357339 |
| 0.9 | 0.99 | -0.059139 |
| 0.9 | 0.995 | -0.024664 |
| 0.9 | 0.999 | -0.002971 |
| 0.9 | 0.9995 | -0.000487 |
| 0.9 | 0.9999 | +0.001481 |

phi < 0 (Adam moves the wrong way at the frozen gradient) iff b2 < 0.999600 for b1 = 0 and iff b2 < 0.999599 for
b1 = 0.9 (root and quadrature errors below 1e-9; the two thresholds differ by 1.4e-6). Sign descent: E sign g = -0.98.

## 3. H2, H3, H4 (one skewed law with a density, one lattice law) and H1

Laws: gaussmix (per sample 0.8 N(-0.4, 0.36) + 0.2 N(1.6, 0.36): mean 0, sigma^2 = 1, kappa_3 = 0.768; batch means
exact Gaussian mixtures); twopoint (per sample {-1, 2} w.p. (2/3, 1/3), paper II: sigma^2 = 2, kappa_3 = 2; batch
means exact). Zeros from the exact evaluator (tolerance 1e-12 relative in G).

H2, `b G* sigma^2/kappa_3`: gaussmix at b = 1 ... 4096, then `4096 (bG - C)` (the 1/b correction, constant from b = 64
on), then twopoint at b = 16/17/18 and 1024/1025/1026:

| (b1, b2) | C (Gaussian functional) | C/(c/2) | b=1 | 4 | 16 | 64 | 256 | 1024 | 4096 | 4096 (bG - C) | twopoint 16/17/18 | twopoint 1024/1025/1026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (0.0, 0.5) | 0.109622 | 0.4385 | 0.17060 | 0.12007 | 0.11202 | 0.11021 | 0.10977 | 0.10966 | 0.10963 | +0.0372 | 0.11622 / 0.10833 / 0.11014 | 0.109651 / 0.109651 / 0.109651 |
| (0.0, 0.9) | 0.038075 | 0.7615 | 0.04647 | 0.03981 | 0.03848 | 0.03817 | 0.03810 | 0.03808 | 0.03808 | +0.0064 | 0.03856 / 0.03853 / 0.03850 | 0.038082 / 0.038082 / 0.038082 |
| (0.9, 0.95) | 0.015465 | 0.8969 | 0.01701 | 0.01581 | 0.01555 | 0.01549 | 0.01547 | 0.01547 | 0.01546 | +0.0013 | 0.01557 / 0.01556 / 0.01556 | 0.015466 / 0.015466 / 0.015466 |
| (0.9, 0.99) | 0.004450 | 0.9701 | 0.00456 | 0.00448 | 0.00446 | 0.00445 | 0.00445 | 0.00445 | 0.00445 | +0.0001 | 0.00446 / 0.00446 / 0.00446 | 0.004450 / 0.004450 / 0.004450 |
| (0.9, 0.999) | 0.000494 | 0.9966 | 0.00050 | 0.00049 | 0.00049 | 0.00049 | 0.00049 | 0.00049 | 0.00049 | +0.0000 | 0.00049 / 0.00049 / 0.00049 | 0.000494 / 0.000494 / 0.000494 |
| (0.95, 0.95) | 0.011680 | 0.9110 | 0.01273 | 0.01191 | 0.01174 | 0.01169 | 0.01168 | 0.01168 | 0.01168 | +0.0009 | 0.01175 / 0.01174 / 0.01174 | 0.011681 / 0.011681 / 0.011681 |

- H2 **supported**: `G* = C kappa_3/(sigma^2 b) + D kappa_3/(sigma^2 b^2) + ...` with D law-dependent (D = 0.0372
  for gaussmix and 0.029 for twopoint at (0, 0.5)), C as listed (6 digits), `C -> c/2` as b2 -> 1 (C/(c/2) =
  0.9966 at (0.9, 0.999), 0.99965 at (0.9, 0.9999)), and `C(0, b2 -> 0) -> 1/6` (0.1666656 at b2 = 1e-6). The
  check `C(b1, 0) = (1-b1^2)/(6(1+b1+b1^2))` asked by the brief is not a property of Adam for b1 > 0 (section 4).
- H4 (twopoint, residue classes of b mod 3): the class spread of b G* sigma^2/kappa_3 is 7.9e-3 (b = 16), 2.5e-4
  (64), 2.8e-6 (256), 6.0e-8 (1024) at (0, 0.5) (factors 32, 88, 47 per factor 4 in b), and 5.5e-5 (16) down to
  1.5e-8 (1024) at (0, 0.9), about b^-2 for every b2 >= 0.9; the class means converge to the same C as the smooth law. **Supported for b2 >= 0.5** (smaller b2:
  agent T3).

H3 (batch size 1), `G*/(c E[xi^3]/(2 E[xi^2]))`:

| law | b1 | 1-b2 | G* | c E xi^3/(2 E xi^2) | ratio | (ratio-1)/(1-b2) |
|---|---|---|---|---|---|---|
| gaussmix | 0.0 | 0.1 | 3.568920e-02 | 3.840000e-02 | 0.92941 | -0.706 |
| gaussmix | 0.0 | 0.03 | 1.128448e-02 | 1.152000e-02 | 0.97956 | -0.681 |
| gaussmix | 0.0 | 0.01 | 3.814277e-03 | 3.840000e-03 | 0.99330 | -0.670 |
| gaussmix | 0.0 | 0.003 | 1.149701e-03 | 1.152000e-03 | 0.99800 | -0.665 |
| gaussmix | 0.0 | 0.001 | 3.837451e-04 | 3.840000e-04 | 0.99934 | -0.664 |
| gaussmix | 0.9 | 0.1 | 1.979484e-02 | 2.021053e-02 | 0.97943 | -0.206 |
| gaussmix | 0.9 | 0.03 | 8.977429e-03 | 9.070866e-03 | 0.98970 | -0.343 |
| gaussmix | 0.9 | 0.01 | 3.505007e-03 | 3.522936e-03 | 0.99491 | -0.509 |
| gaussmix | 0.9 | 0.003 | 1.119664e-03 | 1.121714e-03 | 0.99817 | -0.609 |
| gaussmix | 0.9 | 0.001 | 3.803297e-04 | 3.805748e-04 | 0.99936 | -0.644 |
| twopoint | 0.0 | 0.1 | 5.541043e-02 | 5.000000e-02 | 1.10821 | +1.082 |
| twopoint | 0.0 | 0.03 | 1.546104e-02 | 1.500000e-02 | 1.03074 | +1.025 |
| twopoint | 0.0 | 0.01 | 5.050407e-03 | 5.000000e-03 | 1.01008 | +1.008 |
| twopoint | 0.0 | 0.003 | 1.504511e-03 | 1.500000e-03 | 1.00301 | +1.002 |
| twopoint | 0.0 | 0.001 | 5.005004e-04 | 5.000000e-04 | 1.00100 | +1.001 |
| twopoint | 0.9 | 0.1 | 2.813799e-02 | 2.631579e-02 | 1.06924 | +0.692 |
| twopoint | 0.9 | 0.03 | 1.212092e-02 | 1.181102e-02 | 1.02624 | +0.875 |
| twopoint | 0.9 | 0.01 | 4.630916e-03 | 4.587156e-03 | 1.00954 | +0.954 |
| twopoint | 0.9 | 0.003 | 1.464884e-03 | 1.460565e-03 | 1.00296 | +0.986 |
| twopoint | 0.9 | 0.001 | 4.960333e-04 | 4.955401e-04 | 1.00100 | +0.995 |

H3 **supported** for both laws: ratio 1 + a (1-b2) + ..., a = -0.66 (gaussmix), +1.00 (twopoint) at b1 = 0 (still
drifting at b1 = 0.9: -0.64, +0.995 at 1-b2 = 1e-3); the next term is law-dependent (opposite signs for two laws
of similar skewness, 0.59 and 0.50 in squared skewness, and different kurtosis, 3.10 and 1.5).

H1 (Adam with lr_t = lr0 t^-0.6 on x^2/2 + noise, batch size 1, 1000 chains, x averaged over the second half):

| law | (b1, b2) | eps | G* (exact zero) | steps | seed | mean x (sim) | z |
|---|---|---|---|---|---|---|---|
| gaussmix | (0.0, 0.9) | 0 | 0.035689 | 200000 | 11 | 0.035623 ± 0.000096 | -0.69 |
| gaussmix | (0.9, 0.99) | 0 | 0.003505 | 200000 | 11 | 0.003446 ± 0.000094 | -0.63 |
| gaussmix | (0.9, 0.99) | 1e-08 | 0.003505 | 200000 | 11 | 0.003446 ± 0.000094 | -0.63 |
| gaussmix | (0.9, 0.99) | 10 | 0.000318 | 200000 | 11 | 0.000269 ± 0.000093 | -0.53 |
| twopoint | (0.0, 0.5) | 0 | 0.411143 | 200000 | 11 | 0.410764 ± 0.000181 | -2.09 |
| twopoint | (0.5, 0.9) | 0 | 0.050095 | 200000 | 11 | 0.050178 ± 0.000135 | +0.62 |
| twopoint | (0.0, 0.5) | 0 | 0.411143 | 200000 | 12 | 0.410671 ± 0.000181 | -2.61 |
| twopoint | (0.0, 0.5) | 0 | 0.411143 | 800000 | 12 | 0.411012 ± 0.000096 | -1.38 |
| twopoint | (0.0, 0.5) | 0 | 0.411143 | 800000 | 13 | 0.411265 ± 0.000096 | +1.26 |

H1 **supported** in these 6 settings: phi monotone on a 41-point grid of [-1, 1], a single zero, and the iteration
settles at it; the only deviation (twopoint (0, 0.5), z = -2.1 and -2.6 at 2e5 steps, about 4e-4 = 0.1 percent of
G*) shrinks with the horizon (z = -1.4 and +1.3 at 8e5 steps): a finite-step bias.

## 4. Corrections to the brief and anomalies

1. "b2 = 0, eps = 0 is signum" is false for b1 > 0: with b2 = 0, v_t = g_t^2 and the step is m_t/|g_t|, not
   sign(m_t); its mean field contains b1 E[m_{t-1}] E[1/|g_t|], infinite or undefined for noise with a positive density at
   0 (and E|m_t/g_t| is infinite).
   Hence H2's `C(b1, 0) = (1-b1^2)/(6(1+b1+b1^2))` (paper I's signum constant) is not the b2 -> 0 limit of Adam for
   b1 > 0 (the evaluator needs b1^2 < b2 anyway); only C(0, 0+) = 1/6 is meaningful, and it holds.
2. H8: the constant is C(b1, b2)(1-2pi), not c/2 (C is 0.3-14 percent smaller for b2 = 0.999 to 0.95).
3. H11's eps floor: `eps b S` -> `eps b S_eps e^(lambda J_eps)` (section 2.4).
4. Kar's periodic law is a poor model of random arrivals beyond kappa ~ 0.3-0.8: half the first-order bias, collapse
   at kappa 2.5 instead of 1.0-1.5, exponential instead of super-exponential.
5. Anomalies found and resolved: the z = 2.1 / -2.5 lattice simulations (resolved by E); the z = -3.0 value of G
   (fresh seeds: -1.85, +0.73); the H1 z = -2.6 (finite horizon). Not found, within the scans made (41-point grids
   for H1, three points below every rare-event zero, 1026 zero searches): a non-monotone field, a second zero, a
   non-settling iteration.

## 5. What a verifier should recompute first

1. The conditional Monte Carlo of F/G with other seeds, larger lambda J* and b = 512 (only b = 8 was checked
   independently; the b-dependence of the exact zeros is below 1 percent).
2. The dynamic collapsed case at smaller lr (2.5e-4, 1.2e-4) to shrink the lr -> 0 error bar (now +- 0.012 in ln p).
3. The eps-floor law beyond lambda J_eps = 1, and with b1 = 0.95.
4. The Reddi threshold by simulation at b2 = 0.9990 and 0.9999 (signs of phi).

## 6. Algorithmic consequences (heuristic, not tested here)

- Rare classes: Adam's stationary bias on a class of frequency pi is governed by kappa = (1-b2)/(b pi). It stays
  below 10 percent only for kappa <~ 0.2 (e.g. b2 = 0.999 keeps classes with b pi >= 0.005; b2 = 0.95 only b pi >=
  0.25), and the logit collapses (p_eq < pi/2) once kappa >~ 1. A per-coordinate b2 chosen from the observed
  frequency (1 - b2_i ~ 0.2 b pi_i, i.e. a second-moment memory longer than five inter-arrival times) would remove the
  effect where it matters (output biases, embedding rows of rare tokens) at no extra cost; to be compared with SGD
  or AMSGrad on those coordinates (both unbiased in Kar's periodic model, according to the literature note).
- eps is not a remedy at its usual sizes: the floor eps b S_eps is 2e-5 to 1.6e-4 (times pi) for eps = 1e-8, b = 512.
