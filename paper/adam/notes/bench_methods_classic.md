# Benchmark baselines, group "classic": sag_ls, lsvrg, svrg_bb, lkatyusha

Written on 22 Dec 2026 (21:41-22:30 CET). Files: `adam/bench/methods/{sag_ls,lsvrg,svrg_bb,lkatyusha}.py`,
`adam/bench/tests/test_classic.py`. Results: `adam/results/bench/scaled/main/{phishing,pendigits}/<method>.json`
(command `python3 adam/bench/run.py tune --dataset D --method M`, through `adam/tools/cluster.py`, 16 workers).
Every source was opened through the arXiv API (titles, authors checked) and the algorithm boxes and parameter values
were read on pages rendered with `pdftoppm -r 110`; page numbers are those of the arXiv PDF.

## What was implemented (all: iid batches of `prob.b` = 128 from `core.batches`, every gradient counted)

**sag_ls** - Schmidt, Le Roux, Bach, *Minimizing finite sums with the stochastic average gradient*, Math. Program.
2017, arXiv:1309.2388v2. Algorithm 2 (p. 12): memory `y_i = 0` at the start (no fill pass), direction = sum of the
stored loss gradients divided by `m` = number of distinct samples seen, update `x <- (1 - alpha lam) x - (alpha/m) d`.
Step `alpha = 1/L` (Section 4.5, p. 13). Line search (Section 4.6, p. 13): double `L` until
`f(x - f'(x)/L) <= f(x) - ||f'(x)||^2/(2L)`; test only if `||f'||^2 > 1e-8`; start each iteration from
`L 2^(-1/n)`; search on the loss and add `lam`. Mini-batches (Section 4.7, p. 14): the condition is that of the batch
average. Default track = line search; tuned track = constant step `lr` (as the task prescribes), box centred on
`1/(0.5 mean ||x_i||^2 + lam)`.
Choices not fixed by the source: decay `2^(-b/n)` per iteration (halved per pass, as `2^(-1/n)` for b = 1);
`L0 = 0.5 mean ||x_i||^2` (the source gives no `L0`; the search corrects it within a few passes, see below). The loss
values of the test are read from the counted residuals (`l_i = -log1p(min_k R_ik)`, exact: the only negative entry of
a residual row is `p_{y_i} - 1`), so **each trial point is charged b gradients** although it is a forward pass only
(half the flops): one trial per update was measured (1.011 per update on phishing, 1.016 on pendigits), so the
default track pays about 2b per update. Non-uniform sampling (Sections 4.8 and 5.5, pp. 14-16 and 24) not
implemented: it needs per-sample constants with their own line searches, sampling in proportion to `L_i + c` and an
interpolated step (not simple).

**lsvrg** - Kovalev, Horvath, Richtarik, *Don't jump through hoops and remove those loops*, ALT 2020,
arXiv:1901.08689v2. Algorithm 1 (p. 4), with `w^{k+1} = x^k` (the point before the step) with probability `p`;
Theorem 3.5 (p. 5): `eta = 1/(6L)`, `p = 1/n`, the values of the experiments (p. 7). Minibatch reading: `p = b/n`,
default `eta = 1/(6 L_b)` with `L_b` the b-nice expected smoothness of Gower et al. 2019 (`saga.smoothness`, counted
power iteration; `L_b = max_i L_i` at b = 1). Tuned: `lr` only (box centred on `1/L_b` with the mean of the `L_i`).
Cost: 2b per step + n per reference update (3 passes per pass of batches on average). The pair `(lr, p)` was also
tuned (4 x 3 grid, 34 configurations with extension): worse on phishing (best final gap 3.8e-5 vs 3.3e-6, the
coarser lr grid misses the best step), better on pendigits (5.0e-5 vs 1.4e-4), 1e-6 reached on neither: not kept.

**svrg_bb** - Tan, Ma, Dai, Qian, *Barzilai-Borwein step size for stochastic gradient descent*, NeurIPS 2016,
arXiv:1605.04131v2. Algorithm 2 and eq. (3.2) (p. 6): epoch = full gradient at `x~_k`, `eta_k = (1/m) ||dx||^2 /
(dx^T dg)`, m inner SVRG steps, `x~_{k+1} = x_m` (option I). Remark 3.3 (p. 5): the 1/m is "because ... m unbiased
gradient estimators are added"; insensitivity to `eta_0`. Section 5.1 (p. 12): m = 2n. Minibatch: m = round(2n/b)
inner steps (2n samples), divisor = number of steps (Remark 3.3). Tuned: `eta_0` only (box centred on `1/L_mean`),
as the task prescribes. Default: `eta_0 = 1/L_mean` (our choice: the source gives no rule).
Finding (numerical, seed 10, phishing, default): the BB quotient grows as the slow directions dominate `dx`
(1.5 -> 365 over 15 epochs), `eta` reaches 2.1 and the gap jumps from 1.1e-4 to 0.20; then `eta` collapses (6.9e-3
at epoch 18) and the cycle repeats (a smaller one already at epochs 9-12). Stability needs `eta < 2/L_b`, i.e.
`m > L_b/(2h)` (h: curvature of the slow directions; heuristic), which does not shrink with b. The single-sample method of the paper (b = 1, m = 2n, same `eta_0`) blows up as well on phishing (gap
2.3e-3 at 60 passes, 1.68 at 70), so the instability belongs to the method at `lam = 1/n`, not to the minibatch
reading. Insensitivity to `eta_0` holds in the sense that no value helps: at m = 2n/b, `eta_0` in {1e-3, 1e-2,
0.1, 1} (seed 0) never reaches 1e-6 on either cell (phishing: 1e-3 in 35-55 passes; pendigits: not even 1e-3), and
the tuning scan is erratic in `eta_0`. Tried and not kept: tuning (m, `eta_0`) on the 4 x 3 grid (m centred on
2n/b): best final gaps 1.5e-4 (phishing, m = 345) and 4.2e-4 (pendigits, m = 278), no 1e-6 either.

**lkatyusha** - same paper as lsvrg. Algorithm 2 (p. 5): `x = th1 z + th2 w + (1 - th1 - th2) y`, `z+ = (eta sigma x
+ z - (eta/L) g)/(1 + eta sigma)`, `y+ = x + th1 (z+ - z)`, `w+ = y` (old y) with probability p, `eta = th2/((1 + th2)
th1)`, `sigma = mu/L`; Theorem 4.6 (p. 6): `th1 = min(sqrt(2 sigma n/3), 1/2)`, `th2 = 1/2`, `p = 1/n`. Minibatch:
`p = b/n`, `th1 = min(sqrt(2 sigma/(3p)), 1/2)` (the theorem with n = 1/p), `mu = lam`. Tuned on `L` (box centred on
`L_b` with the mean of the `L_i`), default `L = L_b` (counted). Recorded iterate: `y`.
Tried and not kept: tuning (L, mu) on the 4 x 3 grid with mu centred on lam (phishing: best final gap 5.6e-5 at
(0.908, 6.35 lam), no 1e-6; pendigits: 1e-6 in 90 passes on 4/5 seeds, worse than L alone). A single-seed scan on
phishing (seed 10) reached 1e-6 in 42 passes at (L, mu) = (0.59, 16 lam), outside that grid (79 at (2.4, 16 lam), none
at mu = lam, 4 lam or 64 lam): lam is only a lower bound of the strong convexity of F. This was found on held-out data,
so a mu-tuned variant would have to be declared from development data (MNIST, digits) before being benchmarked.

## Tests (`OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/bench/tests/test_classic.py`, 34 s, all pass)

- Counting: lsvrg and lkatyusha charge 0.983 x the expected `2b + pn` per update (n = 1000, b = 10, 2000 updates:
  the coin gave slightly fewer than p n updates); svrg_bb charges exactly `epochs n + 2b updates`.
- Theorems at b = 1 (synthetic n = 200, d = 10, K = 3, lam = 0.05, `L = max_i L_i`, mean of 8 seeds): L-SVRG,
  `E||x^k - x*||^2 <= max(1 - eta mu, 1 - p/2)^k Phi^0` (Lemma 3.4, Theorem 3.5): 3.1e-4 <= 0.11 (k = 500), 3.6e-12
  <= 2.6e-3 (2000), 1.3e-29 <= 1.4e-6 (5000). L-Katyusha, `E f(y^k) - f* <= th1 rate^k Psi^0` (Lemma 4.5, eq. (13)):
  3.7e-4 <= 0.96, 1.5e-8 <= 0.079, 0 <= 5.3e-4. Loose bounds: they catch a broken method, not a slow one.
- SAG line search: 300 accepted constants re-checked against the inequality of Section 4.6.
- Known behaviour (SAG, Section 4.5 and p. 22: step 1/L always converges, the line search does as well or better):
  the constant steps around 1/L_mean (0.0147 and 0.0588 in the phishing scan) converge, and the line search is faster
  (phishing: 1e-3 in 15 passes, gap 1e-5 at 100; the step 0.0147 ends its tuning runs at gap 1.3e-3, 0.0588 at
  1.2e-4). Accepted `L` (loss part, seed 10): phishing 34 -> 24 (pass 0) -> 4.3 (pass 5) -> 2.6-3.3 (passes 10-99);
  pendigits 8 -> 1.0 (pass 5) -> 0.40-0.74.

## Benchmark cells (scaled track, main lam, b = 128): median [min, max] passes over seeds 10-14 (reached/5)

| cell | tuned config (configs, extension) | 1e-3 | 1e-6 | 1e-9 | default |
|---|---|---|---|---|---|
| phishing sag_ls | lr 4.105 (28, 4) | 42 [20, 46] 5 | **72 [47, 76] 5** | 85 [67, 95] 5 | LS: 1e-3 15 [13, 16]; 1e-6 0/5 (gap 1e-5) |
| pendigits sag_ls | lr 17.45 (28, 4) | 15 [15, 17] 5 | **32 [29, 37] 5** | 48 [44, 49] 5 | LS: 1e-3 85 [81, 86]; 1e-6 0/5 |
| phishing lsvrg | lr 0.714 (24, 0) | 10 [8.9, 23] 5 | 0/5 (final 1.1e-6..5.4e-6) | 0/5 | 1/(6L_b) = 0.0106: 0/5 (gap 0.013) |
| pendigits lsvrg | lr 3.650 (24, 0) | 52 [48, 55] 5 | 0/5 (final 1.1e-4..1.6e-4) | 0/5 | 0.0290: 0/5 (gap 0.16) |
| phishing svrg_bb | eta0 1.221 (24, 0) | 2/5 (42, 49) | 0/5 (final 4.3e-4..0.074) | 0/5 | 1e-3 40 [39, 42] 5; 1e-6 0/5 |
| pendigits svrg_bb | eta0 0.3855 (24, 0) | 0/5 | 0/5 (final 8.8e-3..0.076) | 0/5 | 0/5 (gap 3.6e-3..0.033) |
| phishing lkatyusha | L 0.589 (24, 0) | 58 [54, 75.5] 5 | 0/5 (final 1.1e-4..3.1e-4) | 0/5 | L_b = 15.72: 0/5 |
| pendigits lkatyusha | L 0.1152 (24, 0) | 31.8 [24, 47.1] 5 | **79 [75, 90.6] 5** | 0/5 | L_b = 5.755: 0/5 |

Longer budgets, seed 10 (`run.py one ... --passes 300/400`): lsvrg reaches 1e-6 at 138 passes on phishing and 264 on
pendigits; lkatyusha (L 0.589) at 131.6 on phishing (1e-9 at 218); sag_ls default (line search) at 208 on phishing;
svrg_bb with (m, eta_0) = (345, 0.0074) not in 300 passes on phishing. Reference: tuned saga on phishing, 1e-6 in
48 [19, 49] passes (harness author).

## Status and what the orchestrator should know

- **sag_ls: faithful** (minibatch choices above). Meets the 1e-6 test with the tuned constant step on both cells. Its
  default (line search) does not reach 1e-6 in 100 passes on either cell; part of it is the charge of the trial
  evaluations (2b per update; a forward-only charge of b/2 would give 1.5b).
- **lsvrg: faithful**, theorem check passed; **fails the 1e-6 test within 100 passes** on both cells, reaches it at
  138 and 264 passes. Expected from its cost: about 3 gradients per sample-step against 1 for SAGA (tuned saga: 48
  passes on phishing, i.e. about 144 at three times the cost).
- **svrg_bb: faithful algorithm, method unstable on these cells**: fails 1e-6 on both, also at b = 1 (the paper's own
  setting, phishing); its tuned results vary widely across seeds. Not a caricature: the failure is the BB step
  overshooting; report it as "oscillates/diverges" rather than drop it. A safeguarded BB step would be a new method.
- **lkatyusha: faithful**, theorem check passed; meets the test on pendigits (79 passes), fails it on phishing within
  100 passes (131.6). With `mu = lam = 1/n` the theory-driven momentum is slow: the term `1/(1 + eta sigma)` of
  Lemma 4.5 gives a contraction per pass of batches of about `exp(-sqrt(1/(6 b L)))` since `n mu = 1` (derived;
  0.047 e-folds per pass at the tuned L of phishing). See above for mu: the harness grid on (L, mu) did not help.
- Core: nothing blocking. Wished: a forward-only primitive (batch loss values, charged b/2) for line searches; the
  loss is currently recovered from `residuals` at the full charge b.
- Protocol: these baselines were run on two held-out cells, as the task asked; the variants tried there and not kept
  are reported above; every kept SPEC is the one the task prescribed, except the minibatch readings and the defaults.
- Default rules not given by the sources and chosen here: `L0` of sag_ls, `eta_0` of svrg_bb (both claimed
  insensitive by their papers). Minibatch readings of `p`, `theta_1`, `L_b` in lsvrg/lkatyusha are not in the source
  (single-sample paper); the arbitrary-sampling extension (Qian, Qu, Richtarik 2019) was not opened (unverified).
