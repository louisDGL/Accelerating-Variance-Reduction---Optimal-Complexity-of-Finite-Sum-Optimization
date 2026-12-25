# Third design round: one engine, all reads counted

Every figure here is a development result (status: numerical; opened data and synthetic problems; seeds 0 to 7). "Reads" = gradient passes + matrix passes, everything that touches the data is counted. Batch 128.
The engine is `adam/bench/methods/_ct_adam12.py` (method file `ct_adam12.py`); its docstring states the whole method. This note says how it was reached, which rules are needed and which are not.

## What the method is now

Adam keeps two averages over time: of the gradients, and of their squares. The engine keeps the recurrences and replaces both inputs by averages over the data, taken from one table:

- every row keeps its last residual and a few weights of its last curvature; the table predicts the gradient of every row at the current point;
- `g_t` = prediction of the table for all the rows + correction by the rows just read (what the table did not predict);
- `V_t` = running average of the curvature of the same table, a matrix, and the step is `(V_t + lam)^-1 m_t`: no square root any more;
- the averages over time (`beta1` = 0.3, `beta2` = 0.5) only smooth. With both at 0 the figures hardly change (small losses on the smallest problems).

So the message is: the average over the data does the work that Adam asks of the average over time.

## The error that made the wide shape fail, and its repair

With K classes a row has K (K - 1)/2 weights of curvature, and at most one weight per row read is paid. The first pass draws the weights without bias: the few that are drawn are too large, the others are zero.
The second pass paid the largest changes first, that is, it lowered the weights that were too large and left the zeros. The curvature that is counted fell to about 1/66 of the true one for K = 12, and the steps became up to 50
times too long: on `sx_w_offset` the gap reached 1e-4 in 3 passes, then rose again above 1. Found by comparing, at every update, the curvature `V` and the exact curvature along the step (ratio 0.018).

Repair: the largest changes still come first, but the curvature counted must stay above `mass` x (learning rate) times the curvature of the rows; when it would not, fewer decreases and more increases are paid. `mass` = 4.

| reads to 1e-3 / 1e-6, lam = 1/n | before | with the floor | ct_adam10 (+1 read not counted) |
|---|---|---|---|
| sx_w_offset (K = 12, features of mean 100) | 14.1 / 36.1 | 3.6 / 6.1 | 35.7 / not reached |
| sx_w_rank (K = 12, rank 10 plus noise) | 9.2 / 20.2 | 6.1 / 11.1 | 11.3 / 17.8 |
| mushrooms | 1.34 / 4.40 | 1.34 / 4.40 | 0.94 / 3.29 |
| shuttle | 1.88 / 3.43 | 1.94 / 3.89 | 1.56 / 4.06 |

Other repairs tried on the same problems, 4 to 8 seeds:

- unbiased draws in every pass: repairs the wide problems (offset 3.9 / 7.1) but costs 1 to 6 reads at 1e-6 elsewhere (mushrooms 5.7, st_oh_5k 15.8 instead of 9.9): the draws never become exact;
- the largest weights first, whatever their entry (no bias either): offset 3.6 / 6.6, but entries drawn long ago are never corrected (mushrooms 12.4, shuttle at the small ridge not reached);
- missing curvature replaced by the same amount of the second moment of the data: fails when a few rows are very long (sx_cauchy 17 to 21 reads instead of 7);
- missing curvature given the shape of the curvature paid: better for two classes and rows of similar lengths (mushrooms 1.03 / 4.40, phishing 1.38 / 3.14, codrna 0.49 / 1.74), worse for heavy tails and several classes
  (shuttle 6.8, sx_cauchy 17, st_logn 15): not kept.

## Rules that are needed (removing them breaks at least one problem)

| rule | what happens without it |
|---|---|
| entries out of date are read again | several problems never converge |
| speed measured row by row | rows of unusual lengths are missed |
| step limited by the number of rows that go out of date | divergence on sx_cauchy, w8a |
| floor on the ridge in the first pass (`guard`) and shorter steps at the start (`first`, `start`) | the first steps are far too long |
| 50 checks per pass (10 are not enough) | w8a |
| long rows drawn more often | sx_cauchy, sensorless |
| a very long row speaks for itself only (`apart`) | connect4 at the small ridge: 5 seeds of 6 instead of 6, 5.8 reads instead of 3.4 |
| re-read rows counted again in the mean squares of the columns | w8a at the small ridge: 2 seeds of 8 instead of 8 |
| the floor on the curvature counted (`mass`) | the wide problems above |

## Rules of ct_adam10 that were removed (no loss)

The full read of the row lengths and column statistics before the start (it was not counted); the exponent of `V` between 1/2 and 1 during the first pass and its eigenvalue decompositions; the factor theta on the curvature
part of the prediction; the mixing of two priors; the list of columns of ones; the separate rules of the wide shape (Kronecker preconditioner, no payment in the first pass, own-row step).

## Insensitive constants

Halving or doubling: refreshes per pass (5 to 20), `pay` (5 to 25), `tol` (0.15 to 0.5), weight of the prior (0.3 to 3), `kappa` (0.5 to 2, except 0.5 on the smallest problems), cap of the learning rate (0.5 to 1),
rows of the prior (d instead of 2 d), long rows per batch (1/8 instead of 1/4).

## Tried and dropped: a measured trust in the new rows

Weight of the new rows in `g_t` = (1 + s (u - b1) / b1) / n, with s = 1 - |B1 - B2|^2 / |B1 + B2|^2 averaged over ten updates, B1 and B2 the corrections from the two halves of the new rows, in the metric of the step
(s = 1: no bias; s = 0: noise only, the weight of SAG). Idea of the agent "iter". Wide problems: sx_w_logn 22 reads instead of 28 to 1e-6, sx_w_onehot at the small ridge reached in 60 reads (not reached without);
but sx_w_zipf, sx_w_sep and sx_w_offset at the small ridge lose about 4 reads, and problems with two classes lose 10 to 20 %. Not kept: one more rule for a mixed result.
