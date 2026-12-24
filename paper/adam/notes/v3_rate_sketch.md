# How fast can the table method go? A rate law, and what it says about the design (sketch, 24 December 2026)

Status: derivation of the orchestrator, checked by one simulation written by the same author. Not proved, not
re-derived by anybody else. Everything about real data below is a development result. Scripts and logs:
`adam/dev2/orchestrator/` (`ratelaw.py`, `sched.py`, `flatc.py`, `heavy2.py` and their logs).

## 1. The question

The theorem of the note `t7_visit_table.tex` gives the factor per pass of the *mean* error of the visit-weighted
table: a direction of curvature h is multiplied by q(ch) = 1 - 2xF(x), x = sqrt(ch/2). It says nothing about the
noise. With a good second moment every direction has the same curvature, c can be chosen so that q = 0, and the noise
is all that is left. How fast is the method then?

## 2. The model

Quadratic loss, rows i = 1..n with curvature H_i, H = (1/n) sum H_i. In the metric of the curvature,
M_i = (H+lam)^(-1/2) H_i (H+lam)^(-1/2) has mean about I. The one number that measures the noise is

    r = (1/n^2) sum_i M_i^2   (a multiple of the identity in the isotropic model);  r = D/n for homogeneous rows,
                                                                                     D = number of unknowns.

One pass = N blocks, a fresh permutation per pass, table with the visit weight, exact second moment, step c/N per
update. The change of the residual of a row between two visits is proportional to the displacement of W between them,
so the noise is multiplicative and the second moments close: with E = E|w|^2 at the end of a pass, M the mean square
of the path during the pass and X the mean of <w_end, w_s>, the vector (E, M, X) is multiplied per pass by an explicit
3 x 3 matrix (`sched.py`). Its spectral radius is the factor of the gap per pass.

## 3. The law

Small r, and c with q(c) near 0: the factor of the gap per pass is sqrt(r C Lambda_1), where C is the mean square of
the path for a unit start and Lambda_1 the gain of the noise of one pass on the end point; sqrt(C Lambda_1) = 0.194 at
c = 1.708 and 0.185 at c = 2.5. In words: **the gap is divided by about 5 sqrt(n/D) per pass, whatever the
conditioning.** The square root, instead of r itself, comes from the fact that a pass that starts far away leaves
a noise that the *next* pass inherits through the table.

Simulation (512 blocks, isotropic rows), natural logarithm of the factor of the gap per pass at the best c, and the
3 x 3 map at the same c:

| n/D | 512 | 128 | 32 | 8 | 4 |
|---|---|---|---|---|---|
| simulated | -4.84 | -4.02 | -3.24 | -2.19 | -1.96 |
| map | -4.73 | -4.01 | -3.26 | -2.44 | -2.00 |

## 4. The step may be much larger than the best one

Same map, factor per pass as a function of c (`flatc.py`, 400 blocks, exact second moment):

| n/D | c=0.5 | 1 | 1.7 | 2.5 | 4 | 7 | 12 | 24 | 48 |
|---|---|---|---|---|---|---|---|---|---|
| 2000 | -1.11 | -2.58 | -5.42 | -3.50 | -2.53 | -2.89 | -4.00 | -4.63 | -4.57 |
| 512 | -1.11 | -2.58 | -4.73 | -3.45 | -2.51 | -2.83 | -3.63 | -3.80 | -3.45 |
| 128 | -1.11 | -2.55 | -4.01 | -3.27 | -2.46 | -2.64 | -2.95 | -2.69 | -2.08 |
| 32 | -1.10 | -2.46 | -3.26 | -2.85 | -2.24 | -2.11 | -1.90 | -1.23 | -0.07 |
| 8 | -1.10 | -2.21 | -2.44 | -2.12 | -1.58 | -0.98 | -0.19 | +4.57 | +5.14 |

* A step that is too short (ch < 1.7) is expensive: the factor goes to exp(-2ch).
* A step that is too long costs little as long as c r is below about 0.2: between c = 1.7 and c = 0.2/r the factor
  is never worse than exp(-2.4) for n/D >= 128.
* The second moment is never exact: the eigenvalues of V^(-1) H that we measure lie between about 0.2 and 2. The step
  has to serve the *smallest* of them. So the right step is the largest that the noise allows, c = kappa/r with kappa
  about 0.2, that is
      lr = kappa b / D_eff,   D_eff = n r,
  a step per update that does not depend on n. It explains why the tuning of the earlier methods chose c near 26 on
  phishing (n/D = 163) and not 1.7.

## 5. Which rows make the noise

r is a sum of squares over the rows, so a few rows make most of it. 1/r (number of effective rows per unknown) at the
minimizers, lambda = 1/n, for all rows and when the curvature of the heaviest rows is known exactly (`heavy2.log`,
rows ranked by the trace of M_i):

| dataset | n/D | 1/r | without 0.1 % | 1 % | 3 % | 10 % |
|---|---|---|---|---|---|---|
| codrna | 7442 | 2154 | 2334 | 3218 | 4857 | 11200 |
| ijcnn1 | 2272 | 613 | 663 | 903 | 1365 | 3490 |
| phishing | 163 | 53.5 | 61 | 88 | 154 | 500 |
| mushrooms | 73 | 17.3 | 32 | 57 | 111 | 409 |
| seismic | 788 | 150 | 210 | 374 | 589 | 1480 |
| connect4 | 268 | 96 | 169 | 283 | 429 | 710 |
| shuttle | 806 | 1.9 | 656 | 2514 | 3598 | 7206 |
| w8a | 166 | 6.0 | 11 | 53 | 213 | 2220 |
| protein | 25 | 18 | 19 | 20 | 23 | 30 |
| sensorless | 122 | 3.7 | 64 | 145 | 254 | 593 |

Two cures, with their price:

* **pay for the curvature of these rows** (a Gram matrix of a few per cent of the rows, 1/n matrix pass per pair of
  classes): the table then predicts their change exactly and they stop making noise. Choice of the number m of paid
  curvatures: maximize speed(r_m) / (1 + chi m/n), speed(r) = 1.56 + log(1/r)/2 - 1.25 r.
* **visit them more often**: a group of m rows gets a share f of every batch, hence a cycle of its own of length
  m/(n f) of a pass. The squared change between two visits is divided by the square of that length. Choice of (m, f):
  minimize (light/(1-f)^2 + heavy (m/(nf))^2).

## 6. What this gives on the data (development results, two or three seeds each)

Prototype `_hx.py` (not a registered method; two runs per dataset, seeds 0 and 1, checkpoints every eighth of a pass,
so slightly optimistic against the registered grid), one single setting for all: passes plus matrix passes to 1e-6:
codrna 1.83 1.83; ijcnn1 1.95 1.87; seismic 4.48 4.26; shuttle 4.32 3.90; phishing 3.73 3.73. The best strict
candidate so far (`acc_ms_gate`, tuned, median of ten seeds on the registered grid): 2.21, 2.76, 5.31, 5.99, 6.48.
Not solved at the time of writing: w8a (diverges), mushrooms (5.6 to 8), connect4 (one seed out of two).

Predicted total for a method at the best step with an exact second moment, 1 + (13.8 - log 1/r)/(1.56 + log(1/r)/2):
codrna 2.1, ijcnn1 2.55.

## 7. For the theorist who takes this over

1. Prove, for quadratics with the exact metric: for every N, E|w|^2 is multiplied per pass by at most K sqrt(r) (or
   the exact statement for the 3 x 3 map: closed form of its entries when N goes to infinity, spectral radius for small
   r). Anisotropic M_i: which norm of (1/n^2) sum M_i^2 replaces r?
2. Is c r < const the exact condition of mean-square stability for large c? Constant?
3. Add the paid rows: their drift acts on the present point, the others on the table. Best c as a function of the share.
4. Compare with SVRN (Derezinski, arXiv:2206.02702), whose factor per outer iteration is also of the form
   sqrt or power of D/n up to logarithms: read it before any sentence about novelty.
