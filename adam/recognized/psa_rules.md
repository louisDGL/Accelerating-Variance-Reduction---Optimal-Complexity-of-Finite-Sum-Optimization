# The row method, rules R1 (25 December 2026, 17:05). Reference code: psa_ref.{c,py} in this folder

Problem: F(W) = (1/n) sum_i loss_i(W x_i) + (lam/2)|W|^2, loss_i softmax cross-entropy, start W = 0. K rows of d numbers; for K = 2 one row w is kept (W = (-w, w), p = 1/(1 + exp(-2 w.x))).
One "read" = n visits of rows. No constant is tuned per problem: every number below is fixed once and for all.

## State
- r_i: the last residual p - e_y of each row, kept in a table (start: 0). J = (1/n) sum_i r_i x_i': the mean of the last gradient of every row.
- L_i = h_i |x_i|_P^2: the curvature of the row at its last visit; h = 2p(1-p) for K = 2, tr(C^2)/tr(C) with C = diag(p) - pp' for K > 2 (p = r_i + e_y after the visit).
- A: average of the iterates, the point returned.   - A fixed metric P (point 1).   |x|_P^2 = x'Px;  for a K x d matrix |W|_{P^-1}^2 is the sum over its rows.

## 1. Metric: P = D (I - a u u') D, D^2 = diag(M)
M_c = 1/(s_c + 4 lam), s_c = second moment of column c over the m rows read so far, with 200 virtual rows at the mean second moment: s_c = (sum x_ic^2 + 200 mean_c s)/(m + 200); u = direction of the mean of the
scaled rows Dx; e = mean of (u.Dx)^2 and rest = mean of |Dx|^2 - (u.Dx)^2, both over the first 64 rows; a = 1 - min(1, rest'/(15 e)), rest' = rest + n lam / mean_c(1/M_c): the mean direction keeps 1/16 of the trace.
From 64 rows read in advance (charged), renewed when the number of rows read has doubled, last time at the end of the first pass with all the rows (no virtual rows); fixed from then on. W, J, A do not change when the metric does.

## 2. One block of b = 8 visits (rows i_1..i_b of a random order, own number of visits v_i, step eta, N visits in the pass)
a. drift and ridge, g = eta b n/N:  W <- argmin_Y (lam/2)|Y|^2 + |Y - (W - g J P)|^2_{P^-1} / (2g);  in the first pass J is left out of this step (it is accumulated all the same).
b. every row of the block at this same point: r_i+ = p(W x_i - beta s_i (r_i+ - r_i)) - e_y,  s_i = (eta/v_i)|x_i|_P^2  (one scalar equation for K = 2, a K-vector equation solved by a safeguarded Newton for K > 2).
c. W <- W - sum_i (eta/v_i)(r_i+ - r_i) x_i'P,   J <- J + (1/n) sum_i (r_i+ - r_i) x_i',   table r_i <- r_i+.   A row met twice in a block is treated once.
d. average: A <- A + q (W - A), 1 - q = product over the b visits of (1 - max(3/(t+3), 1/(0.3 n))), t = visits since the start.
beta = max(1, B_run): B_run <- half of itself + half of  sum |sum_i g_i|^2_P / sum sum_i |g_i|^2_P  over the blocks of the last chunk, g_i = (eta/v_i) x_i (r_i+ - r_i)' : the overlap of the rows of a block, measured.

## 3. Step
- First block(s), until the first chunk ends: eta = (1/4)/(h0 mean|x|_P^2), h0 = 1/2 (K = 2) or 1/K.
- First pass: eta = max over the chunk ends so far of |W|_{P^-1}  /  sqrt(sum over the rows read of |r_i+|^2 |x_i|_P^2)   ("distance over gradients"; the maximum starts again when the metric is renewed).
- Pass T = 2, 3, ...: eta = c_T / Lbar, Lbar = mean_i L_i at the start of the pass, c_T = (1/4)(c_1 + T - 1), c_1 = min(1, 4 eta_end Lbar) from the end of the first pass: the step grows in proportion to the number of passes.
- Always eta <= 1/sqrt(n mu Lbar), mu = lam / mean_c(1/M_c) (the accelerated step), Lbar = running mean of L in the first pass.
- Chunks: max(24, t/8) rows and at most n/20 in the first pass, n/20 afterwards (multiples of 8).

## 4. Visits in pass T >= 2
v_i = 1/(2T) + sqrt(1/(4T^2) + L_i/Lbar), kept between 1/2 and 50; number of visits in the pass floor(acc_i + v_i) - floor(acc_i), acc_i <- acc_i + v_i, acc_i starts uniform in (0,1); the visits are put in a random order.
First pass: every row once, in a random order.

## Why (counts made on paper; the agent "theory" writes the proofs)
- (a)-(c) with b = 1 is Point-SAGA (Defazio 2016) with a step of its own for each row; |W - W*|^2 + a_eta sum|g_i - g_i*|^2 decreases in expectation; the step may grow by 1/L per pass: error of the table O(1/T^2) without strong
  convexity; the growth stops at the accelerated step. Visits: rate of growth allowed equal for all rows (rule 4). beta: needed so that |sum g_i|^2 <= beta sum |g_i|^2 on average (parallel proximal steps).
- First pass: the balance of the two terms of the same quantity when the table is empty is |W* - W_0| / sqrt(sum |g_i*|^2): the step of point 3.

## Figures of the reference code (opened data, development; reads to 1e-2 / 1e-3 / 1e-6 divided by those of tuned Adam, geometric means; not reached = 200)
SMALL (32 problems, 3 seeds): .63 / .26 / .07, fewer reads than tuned Adam on 28 / 31 / 30.  BIG (17, 2 seeds, 9 reads at most): .56 / .37 / .06, 12 / 15 / 15.  One row at a time (b = 1) instead of 8: .98-1.00 of these.
Without: rule 4 (one visit each): x 1.17 / 2.35 / 11; the floor 1/2 (1 instead): 1.05 / 1.08 / 1.13; column scales: 1.01 / .98 / .96 but failure on badly scaled data; first pass with the constant step 1/(4 Lbar): BIG 1.38 / 1.15 / ~1.5.
