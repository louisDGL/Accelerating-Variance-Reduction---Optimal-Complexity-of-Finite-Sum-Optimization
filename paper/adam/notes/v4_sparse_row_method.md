# GRIT on sparse rows: one row at a time, at the cost of its non-zero entries

Note of the agent "sparsewide", 25 December 2026. Code: `adam/recognized/psa_sparse.{c,py}`, test: `adam/recognized/test_psa_sparse.py`.
No novelty is claimed. All figures are measured on development data (opened or made-up sets); Section 7 gives the status of each statement.

## 1. Overview

GRIT (GRowing-step Implicit Table method) visits one row, takes an implicit step on it, and keeps one residual per row in a table.
Three parts of a visit touch every column: the drift along the average gradient `J`, the ridge, and the running average `A` that
is returned. On sparse rows this would make a visit cost `d` instead of the number of non-zero entries of the row.

* **A visit costs only the non-zero entries of the row, exactly.** Between two visits of a column, `W` and `A` are fixed
  combinations of three stored numbers with a few coefficients common to all columns (Section 2, proved). No time stamp per column is
  needed. The compiled code gives the iterates of the dense definition to 1.3e-13 (100 small cases).
* **One rule must change for text: the scale of the columns.** The dense rule divides each column by its mean square. On word counts
  this is harmful: 1.3 / 1.6 / 2.7 times the reads to 1e-2 / 1e-3 / 1e-6 over 23 sparse cells, and 1e-6 is never reached on four of them. No scale at all costs 1.3 / 1.2 / 1.15 times the reads. The code
  chooses, without any extra read, a power between the two (Section 3).
* **Rows need not be normalized.** The implicit step and the visit rule deal with rows of very different lengths (Section 4).
* **Against tuned Adam, both compiled, on fourteen opened or made-up sparse sets** (nine of them also with a ridge a hundred times smaller; ten seeds): at relative gap 1e-2
  GRIT and Adam take the same time (geometric mean of the ratio .94 at ridge `1/n`, 1.06 at `0.01/n`), at 1e-3 GRIT takes about half the time or
  less (.47 and .36), and only GRIT reaches 1e-6 in the median run on every set. **At 1e-2 and the main ridge GRIT is slower than Adam** on rcv1, real-sim, w8a,
  mushrooms, connect4 and zf_c2, by factors 1.1 to 2.1, and still at 1e-3 on mushrooms (2.2) and connect4 (1.8), where Adam needs less than two passes.
* **Very wide full rows** (`d` from 716 to 2,000, `n` from 1,000 to 7,000) need nothing special, but the dense code: the sparse code is
  3 to 5 times slower there (Section 6).

## 2. Closed forms (proved)

Notation: `n` rows `x_i`, ridge `lam`, column scales `M = diag(m_c)`, table `r_i` (one residual per class), `J = (1/n) sum_i r_i x_i`,
`W` the iterate, `A` its running average. One visit of row `i`, with drift step `g`, own step `o` and average weight `q`:

    (a) W <- (W - g M J) / (1 + g lam M)                      drift and ridge, every column
    (b) r+ solves  r+ = p(x_i'W - o |x_i|_M^2 (r+ - r_i)) - e_y          one equation in the K scores
    (c) W <- W - o M x_i (r+ - r_i),   J <- J + x_i (r+ - r_i) / n,   r_i <- r+          columns of the row only
    (d) A <- (1 - q) A + q W                                  every column

**Statement 1 (proved below; checked numerically).** Store per column `U, J, B` (one number per class each) and, for each distinct value
`m` of the scales, scalars `P, C, E, F`, and one scalar `Q` for all. Keep

    W = P (U - C J),      A = Q (B + E U - F J).                                        (1)

Then (a) and (d) change the scalars only, and (c) changes `U, J, B` only in the columns of the row:

    (a)  C <- C + g m / P            (old P),       P <- P / (1 + g m lam)
    (c)  with h = (r+ - r_i)/n and f = o (r+ - r_i):   u = C h - f m / P;    B += (F h - E u) x,   U += u x,   J += h x
    (d)  Q' = Q (1 - q),   E <- E + q P / Q',   F <- F + q P C / Q',   Q <- Q'

*Proof.* (a) `P/(1+gm lam) (U - (C + gm/P) J) = (P(U - CJ) - gm J)/(1+gm lam)`. (c) `P((U+ux) - C(J+hx)) = W + P(u - Ch)x = W - f m x`,
and `A` keeps its value if and only if the change `b` of `B` satisfies `b + E u - F h = 0`. (d) `(1-q)A + qW = Q'(B + EU - FJ) + qP(U - CJ)
= Q'(B + (E + qP/Q')U - (F + qPC/Q')J)`. End of proof.

**Cost.** A visit reads `U, J` and writes `U, J, B` in the columns of the row: five numbers per class and per non-zero entry, for the exact
iterates and the exact average. `P` and `Q` decrease, so all columns are brought up to date (`U = W, B = A`, scalars reset) when one of
them falls below 1e-4: with the average window of 0.3 pass this happens about once in 2.8 passes, more often if the ridge makes `P` shrink faster, plus a few times at the start. In the
first pass the step is set again at the end of each chunk, which also reads all columns; a chunk therefore holds, on average, at least as many
non-zero entries as there are columns, so that this work stays a bounded share of the reading. Skipping that full update when only the norm of
`W` is needed was tried: no gain that could be measured.

**Memory beyond the data** (4-byte numbers, two classes | `K > 2`, `Kp` and `Kt` = `K` rounded up to full vectors): columns `8.25 d |
(3 Kp + 4.25) d`; rows at most `6.5 n | (Kt + 5.5) n` when a pass has `n` visits, plus two numbers per visit while the order of a pass is drawn. (Counted
in the code, not measured. Adam with its average: `4 d` for two classes, `4 K d` for `K` classes.)

**Published relatives.** SAG treats sparse rows by "just-in-time" updates: cumulative sums of the steps and the last time each variable
was touched (Schmidt, Le Roux, Bach, arXiv 1309.2388v2, Section 4.1 and Algorithm 2; pages 10 and 12 read as rendered pages, page 11 as extracted text).
SAGA refers to the same device and calls it possibly "a little intricate" (Defazio, Bach, Lacoste-Julien, arXiv 1407.0202v3, Section 4, page 6 read as rendered). What
differs here: no time stamp per variable, and the running average `A` is kept in closed form too.
Representing an iterate as a scalar times a vector plus a scalar times another is an old device; (1) is a direct extension.

## 3. The scale of the columns

Let `s_c` be the mean square of column `c`. The dense rule is `M_c = 1/(s_c + 4 lam)`. The sparse code uses

    M_c = (s_c + 4 lam)^(-p),   p in {0, 1/4, 1/2, 3/4, 1} with the smallest   (sum_c M_c s_c) (sum_c |a_c|^2 / M_c),            (2)

where `a` is the current point at the doublings of the first pass, and the average at its end. `p = 1` is used for the first 64 rows, and
throughout when more than half of the entries are non-zero (there the rule is the dense one). `M_c` is rounded to at most 16 values.

* The product (2) is the one of the usual bound "distance times length of the gradients" with a diagonal metric. Its minimum over all `M` is
  `(sum_c |a_c| sqrt(s_c))^2`, at `M_c = |a_c| / sqrt(s_c)` (proved: Cauchy-Schwarz). Rounding `M` to powers of two costs at most 1.125 on it
  (proved: Kantorovich). *That the smallest product gives the fewest reads is a rule of thumb, not a theorem*, and it fails in the case below.
* Learning `M_c = |a_c|/sqrt(s_c)` itself: no gain over the chosen power; removed.
* Powers chosen: 0 on rcv1, real-sim and the two-class presence sets; 1/4 on made-up word counts; 1/2 on real word counts; any on w8a,
  mushrooms, connect4 (no effect).

Reads with the choice, without scale, and with the dense scale (final rules, ten seeds, development sets, the 23 sparse cells of Section 5, geometric mean of
the ratio to the Adam tuned for reads, "not reached" counted as 200 reads):

| | 1e-2 | 1e-3 | 1e-6 |
|---|---|---|---|
| chosen power | .64 | .24 | .04 |
| no scale, p = 0 | .83 | .29 | .04 |
| dense scale, p = 1 | .85 | .38 | .10 |

With the dense scale no seed reaches 1e-6 on zf_long (both ridges), ng_c20 and zf_c10 (small ridge). The choice is not the best on every cell: on ng_c20, no scale reaches
1e-6 in 14 reads and the choice in 23 (at 1e-2 it is the reverse, 5.4 and 2.4).

**Where the choice fails.** Rows that mix many indicator columns with a few ordinary numeric columns in other units. The point `a` has hardly moved in
the columns that the present scale makes slow, so the product underestimates them and confirms the bad choice. Made-up sets (40 indicator variables of
10 levels, 5 numeric columns in units 0.1 to 1000; `n` = 10,000; ten seeds, final rules), reads to 1e-2 / 1e-3 / 1e-6:

| set | chosen power (default) | option `unit=.5` | p = 1 | p = 0 |
|---|---|---|---|---|
| K = 2, centred | 3.5 / 4.5 / 11 | 3 / 4 / 8.5 | 3.25 / 4.5 / 13 | never |
| K = 2, numeric columns with mean 3 | 8.5 / 11 / 42 | 3.25 / 4 / 8.5 | 4.5 / 6 / 13.5 | never |
| K = 4, centred | 6.75 / 9 / 28 | 3.5 / 4.5 / 9.5 | 3.5 / 6 / 15.5 | never |

On sx_table (12 columns, 70 % non-zero, mixed units) the chosen power needs 14.8 / 21.5 reads and misses 1e-6 in 5 of 10 seeds; this is why the dense scale is used when more than half of the entries are
non-zero (every seed then arrives there; over ten badly scaled problems the choice costs 1.17 / 1.15 / 1.31 times the reads of the dense scale).

Option `unit=.5`: columns that are non-zero in more than half of the rows get `1/(s_c + 4 lam)`, the others the chosen power. It is the setting to use for such tables. It is
not the default because it loses on long word counts, where the most frequent words are such columns (made-up set zf_long: 6.5 / 11.5 / 30.5 against 3 / 3.75 / 6; over the 23 sparse cells 1.05 / 1.08 / 1.18 times
the reads; ten seeds). Letting (2) choose between the two families does not work: it keeps the wrong one on all three sets above (tried with the rules of 18:30). Finding the right one without
the user's help is open.

## 4. What else was asked

* **Rows normalized to length one?** Not needed. On zf_long (lengths very unequal) the visit rule and the implicit step reach 1e-2 / 1e-3 / 1e-6 in 3.75 / 5.25 / 9.25 reads, against
  6 / 9.75 / 22 when every row is visited once per pass (earlier rules R1, six seeds). Over 13 cells, one visit per row costs 1.55 / 2.3 / 8 times the reads. Normalizing also changes the problem being solved.
* **Mean direction** (the dense rule treats the direction of the column means apart): left out, because the mean of the rows is not sparse. Loss on
  dense copies of six sets (R1, no scale, four seeds): about 20 % of the reads on two word-count sets, 8 % on one, little or nothing on the three others.
* **Blocks of eight rows:** the sparse code moves one row at a time (block of one), and averages after every visit. For `K > 2` the vector code works across the classes.
* **Fast solution of the row equation:** stops when the scores move by less than 0.3. Reads divided by those with the exact solution (ten seeds): 23 sparse
  cells 1.00 / 1.00 / 1.01, 32 small dense problems 1.00 / 1.01 / 1.00, ten badly scaled problems .99 / 1.01 / .99; one run in 650 lost (sx_off1e4, 1e-6), where the exact solution loses none.

**Against the dense reference** (the 32 small dense problems stored as sparse rows, six seeds, final rules; geometric mean of the ratio to tuned Adam in reads):

| | 1e-2 | 1e-3 | 1e-6 |
|---|---|---|---|
| dense reference (blocks of eight, mean direction) | .512 | .196 | .044 |
| the same without the mean direction | .581 | .223 | .054 |
| sparse code | .573 | .217 | .046 |
| sparse code, rules of 18:30 | .589 | .229 | .050 |

So the sparse code needs 1.12 / 1.11 / 1.05 times the reads of the dense reference, and about all of this comes from the mean direction left out (worst problem: codrna@500, 4.6 / 2.5 / 2.2 times).

## 5. Reads and seconds on sparse sets

Ten seeds, single precision, one core, medians; Adam is compiled too, runs in the same job, and has for each target the configuration that was fastest in
seconds in a tuning on these same cells. Reads count the 64 rows read in advance. The clock includes the preparation of both methods.
All sets are opened (development) sets: rcv1, real-sim, w8a, mushrooms, connect4; `ng_*` = 20 newsgroups (b: presence, c: counts, t: tf-idf; 2 or 20
classes); `zf_*` = made-up word counts. "-" = not reached by the median run. Adam reaches 1e-6 on mushrooms only (6 of 10 seeds); GRIT reaches 1e-6 in every run, on every set and at both ridges.

Main ridge `1/n` (reads and milliseconds to 1e-2 / 1e-3 / 1e-6 for GRIT, to 1e-2 / 1e-3 for Adam):

| set | reads, GRIT | reads, Adam | ms, GRIT | ms, Adam |
|---|---|---|---|---|
| rcv1 | 1.25 / 2 / 3.5 | 1.25 / 7.25 | 21 / 28.6 / 43.5 | 12.4 / 42.6 |
| realsim | 1 / 1.75 / 3.25 | 1.25 / 3.25 | 43.8 / 68.5 / 116 | 34.4 / 83.7 |
| ng_b2 | 2.75 / 3.5 / 6.25 | 5.63 / 24.5 (10 and 8 of 10 seeds) | 28.3 / 33.8 / 52.7 | 34 / 123 |
| ng_c2 | 3.13 / 5.13 / 9.75 | 13.5 / 57 | 26.5 / 36.6 / 64.1 | 54.4 / 247 |
| zf_c2 | 2.75 / 3.5 / 5.75 | 5.26 / 12.2 | 5.51 / 6.49 / 9.35 | 4.56 / 12.4 |
| zf_b2 | 3.25 / 4.25 / 7 | 5 / 17 | 4.13 / 4.94 / 7.22 | 4.12 / 16.5 |
| zf_long | 2.88 / 3.62 / 6 | 5.5 / 16.5 (9 and 6 of 10 seeds) | 6.35 / 7.37 / 10.6 | 6.8 / 19.6 |
| zf_c10 | 3.5 / 5 / 9 | 6.5 / 23 (9 and 10 of 10 seeds) | 14.4 / 18.7 / 29.8 | 14.3 / 50.1 |
| w8a | 1.5 / 2.5 / 5.25 | 2 / 5.75 | 4.86 / 7.89 / 15.5 | 4.33 / 12.2 |
| mushrooms | 0.5 / 1.25 / 2.75 | 0.5 / 1.5 | 0.257 / 0.736 / 1.38 | 0.135 / 0.336 |
| connect4 | 0.5 / 1.25 / 4 | 0.5 / 1.75 | 7.58 / 15.9 / 41.9 | 3.54 / 8.78 |
| ng_b20 | 2.13 / 3.5 / 7.5 | 8 / 25.5 | 39 / 58.1 / 110 | 67.9 / 229 |
| ng_c20 | 3 / 5.63 / 23 | 18 / - | 66.9 / 109 / 403 | 207 / - |
| ng_t2 | 2.75 / 5.38 / 8.5 | 14.3 / 52.5 | 16.5 / 25.9 / 39.1 | 34.1 / 140 |

Small ridge `0.01/n` (another job; the machines were not equally busy, and the first three lines of the table above ran on a busy one: compare inside a line only):

| set | reads, GRIT | reads, Adam | ms, GRIT | ms, Adam |
|---|---|---|---|---|
| rcv1 | 1.75 / 2.5 / 5 | 4.25 / 17.5 | 11 / 14.1 / 20.3 | 12.2 / 47.5 |
| realsim | 1.5 / 2.5 / 4.5 | 2.25 / 8 | 28.3 / 39.9 / 61.1 | 27.9 / 95.5 |
| ng_b2 | 4 / 5.25 / 9.5 | 6.52 / 26 | 22.3 / 27.3 / 43.4 | 18.7 / 104 |
| ng_c2 | 3.5 / 6.13 / 11.2 | 17.3 / - | 30.5 / 45.2 / 75.5 | 46.2 / - |
| zf_c2 | 3.75 / 5 / 8.5 | 5 / 18.5 (10 and 9 of 10 seeds) | 7.22 / 8.95 / 13.6 | 4.39 / 18.7 |
| zf_b2 | 5 / 6.5 / 11 | 6 / 19.8 | 6.29 / 7.68 / 11.8 | 5.2 / 20.3 |
| zf_long | 4.5 / 7.38 / 10 | 12.8 / 47.5 | 9.19 / 13 / 16.8 | 15.9 / 61.9 |
| zf_c10 | 5 / 6.75 / 13 | 5 / 34 | 19.6 / 25 / 43.2 | 11.6 / 75.5 |
| w8a | 1.5 / 2.5 / 9.5 | 2 / 5.88 | 5.24 / 8.53 / 28.3 | 4.51 / 12.6 |

Geometric mean of (milliseconds of GRIT / milliseconds of Adam), over the sets where both arrive: main ridge .94 at 1e-2 (14 sets), .47 at 1e-3 (13 sets); small ridge 1.06 (9 sets), .36 (8 sets, GRIT faster on each).
In reads, against the Adam tuned for reads and with "not reached" counted as 200, over the 23 lines of both tables: .64 / .24 / .04.
Whole run divided by the non-zero entries read, on a quiet machine: 1.5 to 4 ns for two classes, about 5 for 10 classes, 7 to 8 for 20; 5 for rows with a dozen entries (w8a).

What the last two changes of the rules bring here (own step `max(1/2, 1 - 1/y)`; visits evenly spaced), ten seeds, 23 cells, ratio of reads:

| | 1e-2 | 1e-3 | 1e-6 |
|---|---|---|---|
| random order instead of even spacing | 1.02 | 1.10 | 1.10 |
| random order and the earlier own step `(3+y)/(6+y)` | 1.03 | 1.09 | 1.12 |

Next to other methods on the same problems (three seeds, main ridge, figures of the earlier sparse study): dual coordinate descent reads 1.5 / 2.25 / 5.25 on rcv1 and
1.25 / 2.25 / 5.25 on real-sim, close to GRIT; on word counts it is much slower (zf_c2 6.25 / 16 / not reached). L-BFGS needs 10 / 12 / 19 on rcv1.

## 6. Very wide full rows

cc18_3573 is an opened image set (subsamples), gs2 and gs5 are made up (Gaussian, spectrum `1/j`), ngd2 and ngd20 are the 3,000 or 1,000 most frequent words of 20 newsgroups. Ten seeds, one core, same job. The dense codes
are those of the agents k2 and kn at 18:40 (rules R2; without the last two changes, which the sparse code has). Reads to 1e-2 / 1e-3 / 1e-6, then milliseconds; Adam: 1e-2 / 1e-3, it never reaches 1e-6.

| set | reads: GRIT sparse code | GRIT dense code | Adam | ms: GRIT sparse code | GRIT dense code | Adam |
|---|---|---|---|---|---|---|
| cc18_3573@1000, d 716, K 10 | 3 / 4.62 / 11.2 | 3.33 / 5.09 / 12.1 | 5.51 / 20.5 | 8.08 / 12.4 / 29.1 | 1.94 / 2.8 / 6.28 | 2.27 / 7.12 |
| cc18_3573@2000, d 716, K 10 | 2.75 / 4.5 / 10 | 3.57 / 5.3 / 12.1 | 7.26 / 23 | 15.4 / 24.1 / 53.2 | 4.06 / 5.75 / 12.3 | 4.5 / 15.3 |
| cc18_3573@7000, d 716, K 10 | 3.5 / 5.88 / 13.5 | 4.52 / 6.78 / 15.5 | 15 / 56 | 72 / 115 / 254 | 19.9 / 28 / 59.5 | 34.9 / 121 |
| gs2@1500, d 2000, K 2 | 7.25 / 9 / 16.5 | 7.05 / 9.55 / 18.5 | 7.26 / 16.2 (9 of 10 seeds at 1e-3) | 16.2 / 19.4 / 32.9 | 5.07 / 6.26 / 10.1 | 3.28 / 7.21 |
| gs5@1000, d 2000, K 5 | 6.75 / 9 / 16.5 | 6.61 / 9.1 / 18.1 | 5 / 12.5 | 28.9 / 37.8 / 67.4 | 6.59 / 8.39 / 15.4 | 3.28 / 9.72 |
| ngd2@3000, d 3000, K 2 | 4.75 / 6 / 9.5 | (sparse rows) | 4.76 / 22 | 2.04 / 2.44 / 3.58 | (sparse rows) | 1.54 / 6.88 |
| ngd20@2000, d 1000, K 20 | 4.5 / 6.12 / 12.5 | (sparse rows) | 12.5 / 37 | 4.37 / 5.71 / 10.7 | (sparse rows) | 5.61 / 17.4 |

Without a change of the rules, the dense code is faster than Adam at 1e-3 on the five full sets (ratio .23 to .87), and at 1e-2 on the three image sets only; on the made-up sets with `d > n` Adam is faster
at 1e-2 (1.5 and 2 times) and, tuned for reads, needs fewer reads there (5.75 on gs2, 4.26 on gs5, 4.38 on ngd2). The sparse code takes 3 to 5 times the time of the dense code on full rows.

## 7. Status and limits

* Proved: Statement 1; the minimum of (2) and the cost of rounding. Checked numerically: the code against its definition (double precision, exact row equation, 100 cases, `K` = 2, 3, 7, 20, more columns
  than rows, two ridges, units over six orders of magnitude): largest relative difference 1.3e-13 on `A` and `W`; number of visits exact; spacing of the visits. Measured on development data: everything else.
* The rule (2), its five powers and the threshold 1/2 were designed on the same sets as the tables. The figures are not a test on fresh data.
* Small gaps between timings (below about 10 %) mean nothing: the same job on another machine moved the geometric means by 10 to 20 %.
* At most 32 classes. First pass: 2 to 3 times the time of a later one on very wide sets.
* A mistake made on the way: one job compared options with an old copy of the engine that ignored them. It was discarded and repeated; unknown options are now errors.
