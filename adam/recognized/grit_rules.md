# Ramp ("grit" in the programs): the complete rules, version of 26 December 2026

Ramp minimizes a softmax regression with a ridge by looking at one row of the data, or a small block of rows, at a time. Nothing is tuned: every number below is the same for all problems.
It has two forms, and the sizes of the problem alone choose between them (Section 10):
- **RampSAGA**, Sections 0 to 9: a SAGA with implicit row steps whose step ramps up. One *linear* model of its loss per row, K numbers.
- **RampNewton**, Sections Q0 to Q9, for two classes, full rows and few columns (n >= d^2, d <= 100): one *quadratic* model per row, one small linear system per block, no step size at all.

This page is the definition; `grit_ref.py` and `grit_ref_quad.py` were written from it, not from the compiled codes; `grit.py` runs the compiled version; `test_grit.py` compares them.

# First part: RampSAGA

## 0. Overview
- **A table.** For every row the method keeps the last error that it made there: predicted probabilities minus the right answer. These stored errors give a gradient of the whole
  problem that becomes exact as the run goes on. This removes the noise that stops Adam and SGD at a certain precision.
- **An implicit step.** The gradient of a visited row is taken at the point *after* the step: one small equation per visit, and no step is too long for this row.
- **A growing step.** The first pass finds the step by itself: distance covered over gradients met. Afterwards it grows like the number of passes, up to a limit set by the ridge.
- **A fixed change of scale**, read from the data in the first pass: each column divided by its typical size, the mean direction of the rows shrunk.
- **Unequal visits, evenly spaced.** From the second pass on, rows whose loss is more curved are visited more often, flat ones less, each at nearly regular intervals.
- **An average.** The point returned is an average of the iterates of the last 0.3 pass.

## 1. Problem, notation, state
F(W) = (1/n) sum_i [log sum_k exp(w_k . x_i) - w_{y_i} . x_i] + (lam/2)|W|^2: n rows x_i of d numbers, labels y_i among K classes, lam > 0, W of size K x d, start W = 0.
p(z) = softmax of K scores; e_y = unit vector of the class y; the gradient of row i is r x_i' with r = p(W x_i) - e_{y_i}. P is a symmetric positive matrix, the metric;
|x|_P^2 = x'Px for a row, |W|_{P^-1}^2 = sum_k w_k' P^-1 w_k for a K x d matrix. h(p) = tr(C^2)/tr(C) with C = diag(p) - pp', a mean curvature of the loss (0 if p is a unit vector).
Kept during a run: W; J = (1/n) sum_i r_i x_i' (K x d); A, the average (K x d); for every row its last error r_i (K numbers), its curvature L_i, its counter u_i. All zero at the start but u_i.
For K = 2 the two rows of W, of J, of A and the two numbers of r_i are opposite at every moment: a program keeps one of each (p = 1/(1 + exp(-2 w.x)), h = 2p(1 - p)); the rules do not change.

## 2. The metric, METRIC(m): from the first m rows of the random order of the first pass
a_c = mean of x_ic and q_c = mean of x_ic^2 over these m rows; q = mean of the q_c over the columns.
s_c = (m q_c + 200 q)/(m + 200) if m < n (200 virtual rows at the mean value); s_c = q_c if m = n.          M_c = 1/(s_c + 4 lam).
e = sum_c M_c a_c^2 (energy of the mean row); rest = sum_c M_c q_c - e + n lam / mean_c(1/M_c);          b = max(0, 1 - rest/(15 e)), and b = 0 if e = 0.
P = diag(M) - (b/e) (Ma)(Ma)',   so that   P^-1 = diag(1/M) + b/((1 - b) e) aa'.   The mean direction then keeps at most 1/16 of the total energy.
A change of metric leaves W, J, A, r_i as they are. It multiplies every L_i, and the sum S of Section 4, by one number: l(new P)/l(old P), where l(P) = kap sum_c M_c q_c is
the mean of |x|_P^2 over the rows read so far, computed from the sums of squares of the columns (no second look at the rows): kap = sum |x|_P^2 / sum_c,i M_c x_ic^2 over the
64 rows of Section 4, which stay in memory (kap = 1 if they are all zero; the factor is 1 if l(old P) = 0).

## 3. One block of visits
A pass is a list of N visits, cut in blocks of B consecutive visits, B = 8 for two classes and 16 for more, themselves cut in groups of G = 8 (the last block and the last group may be shorter).
With b visits in the block, eta the step and beta the damping factor of the moment:
1. *Old gradients and ridge*, g = eta b n/N:   W <- W - g (J + lam W)(P^-1 + g lam I)^-1.   This is the minimizer Y of (lam/2)|Y|^2 + |Y - (W - g J P)|_{P^-1}^2 / (2g): a step along the
   stored gradients, then the implicit step of the ridge. In the first pass J is left out here (replaced by 0).
2. *The rows*, group after group; all the rows of a group see the same W. Row i has its own step: g_i = max(eta_i/2, eta_i - 0.6/L_i), eta_i = eta/v_i, with its v_i visits planned in this pass
   (Section 5) and its L_i before the visit (g_i = eta_i/2 if L_i = 0); in the first pass g_i = eta.
   Solve r = p(W x_i - beta g_i |x_i|_P^2 (r - r_i)) - e_{y_i} for r (one solution; for beta = 1 and one row it is the error of the row at the new W).
   Then for the whole group: W <- W - sum_i g_i (r - r_i) x_i'P,   J <- J + sum_i (r - r_i) x_i'/n,   L_i <- max(h(r + e_{y_i}) |x_i|_P^2, L_i/10),   r_i <- r.
   A row met again in the same group is skipped (the visit counts).
3. *Average*, after every 32 visits of a chunk (Sections 4, 5) and at its end:   A <- A + w (W - A), 1 - w = product over the visits made since the last average of
   1 - min(1, max(3/(t + 3), 1/(0.3 n))), t = 1, 2, ... the number of the visit since the start of the run.

*Damping.* Steps made side by side add up when the rows look alike. With Z_i = g_i (r - r_i) x_i' (K x d) and |Z|_P^2 = sum_k Z_k P Z_k', the overlap measured over a chunk is
ratio = [sum over its groups of |sum_i Z_i|_P^2] / [sum over its groups of sum_i |Z_i|_P^2], between 0 and G. At the end of each chunk R <- (R + ratio)/2 (R = 1 at the start; no change if
all the Z_i are zero), and beta = max(1, R) for the next one.

## 4. The first pass: every row once, in a random order (N = n)
- Before it, the first min(64, n) rows of this order are read (they are counted, and will be read again at their turn): P = METRIC(64).
- *Limit of the step*: lim(L) = 1/sqrt(n mu L), mu = lam min_c M_c. It holds in every pass.
- *First step*: eta = min(1/(2L), lim(L)), L = (1/K) x mean of |x|_P^2 over these rows (1/K is the curvature h at W = 0); eta = 0 if they are all zero.
- The pass is cut in chunks. After m rows the next one has min(max(24, floor(m/8)), max(1, floor(n/20))) rows, rounded up to a multiple of B, or what is left of the pass.
- *At the end of each chunk*, m rows read: (i) if m < n and m is at least twice the number of rows of the last METRIC: P = METRIC(m), L_i and S are converted, D starts again from 0;
  (ii) D <- max(D, |W|_{P^-1});   eta = min(D/sqrt(S), lim(mean of L_i over the rows read)),   S = sum over the rows read of |r_i|^2 |x_i|_P^2, added up at the visits.
  As long as W = 0 (only zero rows so far) eta is the first step computed with all the rows read.
- *At the end of the pass*: c = min(1, 3 eta mean_i L_i) with the eta just computed; then P = METRIC(n), fixed from now on, and the L_i are converted.

## 5. Pass T = 2, 3, ...
Lbar = mean of the L_i at the start of the pass;   eta = min((c + T - 1)/(3 Lbar), lim(Lbar)), constant during the pass (eta = 0 if Lbar = 0: all the rows are zero).
v_i = 1/(2T) + sqrt(1/(4T^2) + L_i/Lbar), kept between 1/4 and 50: the visits planned for row i. Its counter u_i in [0, 1), uniform at the start, carries the fractions from pass to pass:
row i is visited m_i = floor(u_i + v_i) times, its visit j = 1, ..., m_i at the time t = (j - u_i + (U - 1/2)/2)/v_i, U uniform in [0, 1) for each visit, reflected into the pass
[0, 1]: t <- |1 - |1 - |t|||; then u_i <- u_i + v_i - m_i. So a row comes back every 1/v_i pass, each visit moved by at most a quarter of this interval.
The N visits are made in the order of their times, in chunks of max(1, floor(n/20)) visits, rounded up to a multiple of B. A pass without any visit is skipped.

## 6. The point returned, what is counted, what must be set
- **The point returned** is A. It may be read at any moment; reading it changes nothing in the run.
- **Reads** = (visits + min(64, n))/n. The sums of x_ic and x_ic^2 are added up during the visits of the first pass; the data are looked at in no other way, rows not yet visited not at all.
- **The user sets nothing**: neither a step, nor a schedule, nor a batch, nor a number of passes. He gives X, y, lam, a seed, and stops when he likes.
- **Random numbers**, in this order: permutation of the rows, the n numbers u_i, then in each later pass one U per visit, row by row. Any good generator will do.
- **Free for a program**: precision of the arithmetic, tolerance of the row equation, how the products are formed, the order of the visits inside an interval of 8/N pass. A run that gives a number that is not finite is stopped and reported.

## 7. Rows given in sparse form (only the entries that are not zero are stored; nnz of them)
A visit must cost no more than the entries of its row. The same rules, with these replacements:
- blocks and groups of one visit, average at every visit (then R = beta = 1); the mean direction is left as it is: b = 0, kap = 1;
- M_c = (s_c + 4 lam)^-p with the p among 1, 3/4, 1/2, 1/4, 0 for which (sum_c M_c s_c)(sum_c |w_c|^2/M_c) is smallest, w_c = column c of W (of A in the METRIC at the end of the first pass);
  p = 1 as long as W = 0, and always if more than half of the entries are not zero. Then M_c is rounded to one of 16 values 2^(e + j h), j = 0, ..., 15 (a visit handles 16 scales, not d):
  e = log2 of the smallest M_c, rounded to a whole number; h = 1, or the smallest multiple of 1/8 that covers the range. Columns without entry so far are left out of these sums and of min_c M_c;
- the chunks of the first pass have at least d n/nnz rows (their entries pay for the work on all the columns at the end of a chunk), and a new METRIC waits for as many rows.

## 8. The constants (chosen = compared with other values on problems opened during the development, never on the fresh tasks)
| value | meaning | where it comes from |
|---|---|---|
| 1/3 | growth of the step per pass, in units of 1/Lbar | growth like 1/Lbar per pass: derived (error of the table); 1/3: chosen between 1/4 and 0.35 |
| lim | 1/sqrt(n mu Lbar) | derived: accelerated step of finite sums with strong convexity mu |
| D/sqrt(S); 1/2 | step of the first pass; very first step, in units of 1/(curvature at W = 0) | D/sqrt(S): derived, balance of distance and gradients when the table is empty, its factor 1 was not tuned; 1/2: chosen (1/4 and 1 tried) |
| 0.6; 1/2 | the own step is eta_i less 0.6/L_i, never less than half of eta_i | derived for a simpler case (rows drawn at random, the same share for all): with a cut r/L and a step that grows by s/L per pass, raised at every visit, a potential does not increase in mean if r + s <= 1 and the first step is long enough; here s = 1/3, r = 0.6. The programs raise the step at the end of a pass: with a cut nothing is proved for that (report/theory/r12_fitted.tex). 1/2: the value for short steps (second order for the row alone) |
| v_i | root of v^2 - v/T = L_i/Lbar | derived: the same allowed growth for all rows |
| 1/4, 50 | least and largest number of visits per pass | chosen (1/2 tried); 50 is a safety |
| 1/10 | largest fall of a curvature between two visits: a factor 10 | chosen on synthetic hard problems |
| 1/2 | part of the interval between two visits that is random | chosen (1/4 to 1 read the same within 3 %; a random order reads 3 to 10 % more on ordinary problems, the same on hard ones) |
| B = 8, 16; 32 | visits per block (old gradients, ridge); per average | chosen for speed: the same reads within 3 %; with two classes B = 16 lost 3 runs of 700 on hard problems |
| G = 8 | rows treated side by side | chosen for speed (eight numbers per instruction): one after the other costs more time than the few reads that it saves; 16 loses runs |
| R, beta | half of the last value, half of the last measure; at least 1 | the bound |sum Z|^2 <= beta sum |Z|^2 is what the step needs: derived; 1/2: not tuned |
| 0.3; 3 | length of the average, in passes; weight 3/(t + 3) at the start | chosen; 3/(t + 3) is a usual weight |
| 4 lam | ridge in the scale of a column | derived: the curvature of the loss is about 1/4 of the second moment |
| 1/16 | share of the energy left to the mean direction | chosen |
| 64; 200; 24, 1/8, 1/20 | rows read in advance; virtual rows of the first scales; chunks | chosen, the chunks not tuned |

## 9. Pseudo-code
```
order = random permutation; P = METRIC(64); W = A = J = 0; r_i = L_i = S = D = 0; last = 64; u_i uniform in (0,1)
eta = first step (Section 4)
for each chunk of the first pass (m = rows read at its end):
    for each block of B rows: BLOCK with J left out, g_i = eta, N = n                       (B = 8 if K = 2, else 16)
    R = (R + overlap of the chunk) / 2, beta = max(1, R)                                  (R = 1 at the start; same line in the later passes)
    if 2 last <= m < n: f = change of l(P) when P = METRIC(m); L_i, S multiplied by f; D = 0; last = m
    D = max(D, |W| in the norm of P^-1); eta = min(D / sqrt(S), lim(mean L_i over the rows read))
c = min(1, 3 eta mean L_i); P = METRIC(n), L_i converted
for T = 2, 3, ...:
    Lbar = mean L_i; eta = min((c + T - 1) / (3 Lbar), lim(Lbar))
    v_i = clip(1/(2T) + sqrt(1/(4 T^2) + L_i / Lbar), 1/4, 50); m_i = floor(u_i + v_i)
    times reflect((j - u_i + (U - 1/2)/2) / v_i), j = 1..m_i, U uniform in (0,1);   u_i += v_i - m_i
    for each block of B visits, in the order of the times: BLOCK, and R, beta at the end of a chunk as above
return A                                                                                       (at any moment)
BLOCK: g = eta b n / N;  W -= g (J + lam W) (P^-1 + g lam I)^-1                           (b visits; N visits in the pass)
       for each group of 8 rows of the block, for all its rows i at once (a row already met in the group is left out):
           g_i = max(eta/(2 v_i), eta/v_i - 0.6/L_i);   solve r = p(W x_i - beta g_i |x_i|_P^2 (r - r_i)) - e_{y_i};   Z_i = g_i (r - r_i) x_i'
           W -= sum Z_i P;  J += sum (r - r_i) x_i' / n;  L_i = max(h |x_i|_P^2, L_i / 10);  r_i = r
       every 32 visits and at the end of a chunk: A += w (W - A)
```

## 10. Which form runs
**RampNewton if K = 2, the rows are given in full (not in sparse form), n >= d^2 and d <= 100; RampSAGA in every other case.** d counts every column of the table, the column of ones included. Nothing else is looked at: neither the data nor the ridge.
Why the square: a row that enters the matrix of RampNewton costs d^2/2 products and each of its 15 to 55 factorizations d^3/6, against nine d for a visit; with n >= d^2 the matrix does not dominate. Why 100: beyond, the gain in reads no longer pays even for many rows (d = 174, n = 31,018: 1.1 to 1.4 times the time). Between 59 and 100 columns the tasks have no size with n >= d^2; on the two opened sets there (68 and 69 columns, 11,055 and 9,949 rows, ridge 1/n) RampNewton takes 0.96 and 1.15 times the time of RampSAGA (geometric mean of 1e-3 and 1e-6): neither a clear gain nor a clear loss.
Evidence: both forms timed on one fast core on tables with the public sizes of the 30 two-class tasks below 500 columns (nine tenths of the rows), drawn from up to five opened sets each (synthetic rows where no opened set is large or wide enough), 7 seeds. Time of RampNewton / time of RampSAGA, geometric means:

| sizes | tasks | ridge 1/n: to 1e-3, 1e-6 | ridge 0.01/n: to 1e-3, 1e-6 | runs |
|---|---|---|---|---|
| d <= 14 | 8 | 0.58, 0.36 | 0.57, 0.28 | RampNewton |
| d from 18 to 33, n >= d^2 | 8 | 0.84, 0.60 | 0.82, 0.52 | RampNewton |
| d from 37 to 57, n >= d^2 | 4 | 0.87, 0.65 | 0.75, 0.43 | RampNewton |
| n < d^2, d <= 100 | 7 | 1.36, 1.00 | 1.18, 0.63 | RampSAGA |
| d > 100 | 3 | 4.18, 4.06 | 3.23, 2.94 | RampSAGA |

The rule was chosen on the geometric mean of the times to 1e-3 and 1e-6; over the 30 sizes it gives 0.71 of the time of RampSAGA alone at the ridge 1/n, as much as the best choice made size by size with the same measurements (0.71). Other limits give 0.71 (n >= 0.5 d^2) to 0.76 (d <= 21, 30, 33, 41, 57; n >= 0.25, 2, 4 d^2).

# Second part: RampNewton

## Q0. Overview
- **A quadratic model per row**, made at the last point where the row was read. The weights w are always the minimizer of (sum of the models) + ridge: there is no step size.
- **A block of rows is read at one point.** For each row its old model is taken out, the point where the row would settle with its *true* loss is computed (one equation with one unknown), a new model is made there. Then w moves to the new minimizer: one linear system per block.
- **The curvature is bought only where it matters**: most rows of the first pass never enter the matrix; their slopes are exact all the same, so that the limit is the exact solution.

*What is known and what is added.* One row at a time, every row in the matrix and the whole ridge from the first row on, this is **Laplace propagation** (Smola, Vishwanathan, Eskin, "Laplace propagation", NIPS 2003, Algorithm 2) with one row per factor; the study runs it as a rival ("laplace").
Added here: blocks of rows with one linear system each; the ridge of the first pass that grows with the rows read; rows left out of the matrix by their leverage; leverages from seven random vectors; a factor kept while the matrix has hardly changed; the curvature of the chord after a long move; a returned point that is tested.

## Q1. Problem and notation
n rows x_i (d columns), t_i = +1 if the label is 1, -1 if it is 0; W = [-w ; w]: F(W) = (1/n) sum_i log(1 + exp(-2 A_i)) + lam |w|^2, A_i = t_i w.x_i the *score* of row i. Start w = 0.
f(z) = log(1 + exp(-2 z))/2, q(z) = 1/(1 + exp(2 z)), h(z) = 2 q(z)(1 - q(z)): f has the slope -q and the curvature h. mu = ridge in the units of a sum over rows: m lam after m rows of the first pass, n lam afterwards.

## Q2. State
Per row: its model, slope c + h A as a function of the score A, and z0, the point where it was made; cs and M, the model that is in the sums (slope cs + M A; M = 0 for a row left out of the matrix); its leverage s of the second pass.
In all: w; S = sum M_i x_i x_i'; g = sum t_i (cs_i + M_i A_i(w)) x_i + mu w (0 after an exact solve); the last factor of S + mu I; seven vectors b_1 .. b_7; e, what S has changed since this factor.

## Q3. Random numbers (seed = whole number)
Generator with state a: a <- a + 0xa0761d6478bd642f (mod 2^64); p = a (a xor 0xe7037ed1a0b428db) (128 bits); output (p >> 64) xor (p mod 2^64). Two sequences, first states seed 0x9E3779B97F4A7C15 + 1234567 (order) and + 7654321 (signs), mod 2^64.
Order, one for the whole run: idx = 0 .. n-1; for i = 0, 2, 4, ... while i + 1 < n: R = next number; swap idx[i] and idx[i + floor((R mod 2^32)(n - i)/2^32)]; then idx[i+1] and idx[i + 1 + floor((R >> 32)(n - i - 1)/2^32)]. Below, "row i" is the i-th row of this order.
Number of row i, fixed: u_i = floor((2654435769 i mod 2^32)/2^9)/2^23.   Signs: for j0 = 0, 8, 16, ... < d: R = next number; column j0 + k (k = 0 .. 7) of the vector v (v = 1 .. 7) is -1/sqrt(7) if bit 8k + v of R is set, else +1/sqrt(7).

## Q4. Blocks
First pass, m rows read: the next block has max(64, d, min(floor(m/4), floor(n/10))) rows, rounded up to a multiple of 8; it takes all the rest if m + b + floor(b/4) >= n. Later passes: 5 blocks of 8 ceil(ceil(n/8)/5) rows (the last one shorter), same order.

## Q5. Visit of a block: all its rows at the same w
(a) A = t w.x. Leverage s: first block |x|^2/mu with the new mu; rest of the first pass, and second pass with the vectors of the end of the first: sum over v of (b_v.x)^2; from the third pass on, the s of the second. If d <= 7, s = x'(S + mu I)^-1 x with the same factor instead.
(b) *The row's own model taken out.* First visit: r = 0, h0 = 0. Later: h0 = h, s <- min(s, 0.9/h0) (d <= 7: (1 - 1e-6)/h0), r = c + h0 A.   k = 1 - h0 s.
(c) *New point z*, meant to solve (z - A) k = s (r + q(z)): if |s (r + q(A))/(k + s h(A))| <= 0.3, z = A. Else lo = A + (s/k) r, hi = lo + s/k, start z = lo if lo >= 0, else min(0, hi); then z <- z + D cut to [lo, hi], D = (s (r + q(z)) - (z - A) k)/(k + s h(z)), until |D| <= 0.3 (this step included, 60 at most).
(d) *New model*: h = h(z); at a later visit, if |z0 - z| > 2, h = max(h(z), 2 (f(z0) - f(z) + q(z)(z0 - z))/(z0 - z)^2), the curvature with which the model has the right value at z0 too (the difference is first lowered by 1e-6 (|z0| + |z|) for its rounding error, and never below 0). c = -q(z) - h z; z0 <- z. Slope at the present score: r1 = c + h A.
(e) *Who pays for the matrix.* C = 10 in the first pass, 10 x 4^(T-1) in pass T; f = C s; top = max(h, 1/f). First visit: M = top if u < f h, else 0 (a row stays with probability p = min(1, C h s) and then counts h/p).
    Later, with the old values M0 and h0: if M0 > 0 and h0 > 1e-12, M = min(M0 h/h0, top), else as at the first visit; then M = M0 if |M - M0| <= 0.1 max(M, M0).
(f) *Sums*: g += t (r1 - cs - M0 A) x (first visit: cs = M0 = 0), S += (M - M0) x x', and in the later passes e += |M - M0| s; stored: c, h, z0, M, cs = r1 - M A. The slope of the row at the present score is exact whatever M: (e) does not move the limit.

## Q6. New weights: one linear system per block
First pass: g += (mu - old mu) w, factor of S + mu I. Later passes: a new factor only if e > 0.5 (then e = 0), else the last one, P, is used again. dw = P g; w <- w - dw; g <- g - (S + mu I) dw (0 when the factor is new).
After each factorization of the first pass: b_v = L^-T D^(-1/2) e_v, S + mu I = L D L', e_v the signs of a new draw. None later.

## Q7. The point returned (after every block; it does not act on the run)
The scores A of a block test the point before the visit: D = sum over the block of log 2 - log(1 + exp(-2 A)), E = sum of the squares of the same terms. First block: not passed, HD = HE = 0. Rest of the first pass: HD <- 0.75 HD + D, HE <- 0.75^2 HE + E, passed if HD > 3 sqrt(HE). Later passes: passed if D >= -3 sqrt(E).
Returned: [-w ; w] with the new w if passed, else 0.

## Q8. What is counted, what is free, the constants
A read = one row visited / n. The rows of the first block count twice: a program sums them before their visit, to see whether the columns need centring (below); no other row is read in advance. The products x x' of Q5 (f) are made during the visit of the row: arithmetic, not a read. Per visit 8 d products for A and s (d from the third pass on) and d for g; d^2/2 for a row whose M has changed (1.7 to 2.9 times per row in a run of ten passes); d^3/6 + 5 d^2 per factorization. Memory: the rows once more in the order of the visits, 8 numbers per row, three d x d arrays.
Free for a program: the arithmetic. The compiled one keeps rows, scores, models and factor in single precision, S, g and w in double, computes g - (S + mu I) dw in double and carries it to the next block, takes a double precision factor for the rest of the run once a pivot falls below 1e-5 of its diagonal entry, stores s at most 1e17,
and, when a column of the first block has mean^2 > 1e4 variance, stores the columns with mean^2 > 100 variance minus their mean and adds a column of ones.

| value | meaning | where it comes from |
|---|---|---|
| 64 (at least d); 1/4; 1/10; 5 | first block; growth; largest block of the first pass; blocks per later pass | chosen for speed: 5 instead of 10 blocks reads 0 to 4 % more and takes 3 to 15 % less time on small tables |
| 7 | random vectors for the leverages | chosen for speed (eight numbers per instruction, one is the solution); 4, 8, 16 tried: no run lost, reads at most 14 % apart |
| 10; 4 | C, and its growth per pass | chosen; growing C is needed: with C = 10 for ever the last phase is linear, and a run was lost at the small ridge |
| 0.1 | change of a row's curvature that is not made | chosen; with 0.3 one table cycles for ever |
| 0.5 | change of the matrix, trace of P dS, after which it is factored again | derived: below 1 a kept factor cannot overshoot |
| 0.3 | accuracy of the row equation, in scores | chosen; exact solution: the same reads within 3 % |
| 2 | move of a row's point, in scores, beyond which the curvature is that of the chord | without it 8 of 684 runs cycle for ever at the ridge 0.01/n, on cuts of one table with heavy tails; 2 and 3 lose none and cost nothing, 1 loses one run to 1e-6 |
| 0.9 | largest h s taken out | chosen: the leverages are estimates |
| 0.75; 3 | memory of the test of the point returned; standard errors | chosen on hostile problems |

## Q9. Pseudo-code
```
w = g = S = mu = m = e = 0; order, u_i (Q3)
while m < n:                                                            # first pass
    b = block (Q4); rows m .. m + b - 1; mu' = (m + b) lam; A = t w.x; s = |x|^2 / mu' if m = 0, else sum_v (b_v.x)^2
    z = points (Q5 c) with r = 0, k = 1; h = h(z); c = -q(z) - h z; r1 = c + h A; M = max(h, 1/(10 s)) where u < 10 s h, else 0; cs = r1 - M A
    g += sum t r1 x + (mu' - mu) w; S += sum M x x'; mu = mu'; m += b; factor S + mu I; w -= (S + mu I)^-1 g; g = 0; new b_v; return w or 0 (Q7)
C = 10
for T = 2, 3, ...:  C = 4 C
    for each of the 5 blocks, same order:
        A = t w.x; s = leverage of pass 2, at most 0.9/h; r = c + h A; k = 1 - h s; z = points (Q5 c); h' = h(z), or the chord from z0 if |z0 - z| > 2; c' = -q(z) - h' z; r1 = c' + h' A
        M' = min(M h'/h, max(h', 1/(C s))) where M > 0 and h > 1e-12, as in the first pass elsewhere; M' = M where |M' - M| <= 0.1 max(M, M')
        g += sum t (r1 - cs - M A) x; S += sum (M' - M) x x'; e += sum |M' - M| s; cs = r1 - M' A; c, h, M, z0 = c', h', M', z
        if e > 0.5: factor S + mu I; e = 0
        dw = (last factor)^-1 g; w -= dw; g -= (S + mu I) dw; return w or 0 (Q7)
```
