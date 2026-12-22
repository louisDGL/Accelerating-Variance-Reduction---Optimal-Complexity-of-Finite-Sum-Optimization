# Design note (designer "free"): curvature-sampled SAGA tables (CS-SAGA, CS-SAGA-Muon)

Status: NUMERICAL + DERIVED, unreviewed (22 Dec 2026, 19:57-21:20 CET). Every number below is printed by
`python3 adam/experiments/proto_free.py report` from `adam/results/proto_free.json` (written by `bench`, `screen`,
`timing`, `stats` of the same script; job logs and part files were deleted after the merge).

**Result in five lines.** Sampling the entries of a SAGA table with probability proportional to the softmax curvature
stored in the table (mixed half-and-half with uniform) lets the SAGA-Muon recipe of the paper run a faster cooldown:
on the MNIST benchmark of the paper it reaches 1e-6 in 15 passes (per seed 15-17) against 18 for the strongest baseline
(covariance-whitened Adam), 19 for covariance-metric SAGA, 21 for SAGA-Muon, 52 for SAGA (same protocol, 12-14
configurations each); on covtype (unnormalized features) the same sampling in the covariance metric (CS-SAGA) needs
6.5 passes against 8.5 for covariance-metric SAGA. The gain is in passes only: timed on MNIST with my numpy sampler, it is level with
SAGA-Muon in loop time and behind covariance-metric SAGA; it vanishes on the synthetic instances. Verdict: narrow.

## 1. Algorithm

Problem: ridge softmax regression F(W) = (1/n) sum_i CE(W x_i, y_i) + (lam/2)||W||_F^2, W in R^{K x d}.
Hyperparameters: lr (or lr_0 and cooldown q), metric damping delta (CS-SAGA only), mixing alpha = 0.5 (default, not
tuned), law refresh period m = round(n/(20 b)) updates (20 times per pass), batch b.

    set-up (CS-SAGA only): A = X^T X / n = V diag(h) V^T;  X <- X V   (work in the eigenbasis; M = diag(1/(h + delta)))
    table at W_0 = 0 (counts as pass 1): p_i = softmax(W_0 x_i), r_i = p_i - e_{y_i}, mean = (1/n) sum_i r_i x_i^T
    static factors: s_i = ||x_i|| ||x_i||_M (CS-SAGA) or ||x_i||^2 (CS-SAGA-Muon);  curvature c_i = 1 - ||p_i||^2
    a_i = s_i c_i
    for t = 0, 1, ...:
        if t mod m == 0:  q = (1 - alpha) a / sum(a) + alpha / n;  C = cumsum(q)        # law used until the next refresh
        draw j_1..j_b i.i.d. from q (inverse CDF on C)
        p_B = softmax(W x_B), r_B = p_B - e_y, dR_k = r_{j_k} - r_table[j_k]
        omega = mean + lam W + (1/b) sum_k dR_k x_{j_k}^T / (n q_{j_k})                # weights of the law sampled
        CS-SAGA:       W <- W - lr omega M                                             # constant step
        CS-SAGA-Muon:  W <- W - lr_0 q^(t b / n) polar(P omega)                        # paper's recipe, P = gauge
        for the distinct j in the batch: mean += dR_j x_j^T / n; r_table[j] = r_j; a_j = s_j (1 - ||p_j||^2)

Order: estimator with the old table, step, then table, mean and curvature of the refreshed entries.
Cost per update: SAGA's two b x d x K products, plus one more b x d x K product (the weighted and the unweighted sums
differ), O(b log n) for the draws, O(b log b) to remove duplicates, O(n/m) = O(20 b) amortized for the law; memory:
SAGA's n x K table plus 3 n floats (a, s, the cumulative law); CS-SAGA also stores X V (n x d). Measured loop time per
update on one core (one BLAS thread, MNIST, 4 passes x 3 repetitions, same node): SAGA 241 us, cov-SAGA 245, SAGA-Muon
341, IS-SAGA 378, CS-SAGA 382, CS-SAGA-Muon 483, cov-Adam 1240. Not counted in passes: A, its eigenbasis and X V
(set-up of the cov methods; 5.1 s including data loading on the node, not separated). CS-SAGA-Muon needs no set-up:
the polar step is equivariant under W -> W V, it ran in the eigenbasis only to share code.

Special cases: alpha = 1 gives SAGA with uniform sampling with replacement (cov-SAGA, SAGA-Muon); K = 2 gives a sampling
weight ||x_i||^2 phi''(z_i), the local smoothness of a logistic loss at the table point; delta -> infinity with lr/delta
fixed gives Euclidean SAGA with curvature sampling (IS-SAGA below).

## 2. Theory (statuses)

- T-a (proved, one line). The estimator is unbiased given the law actually sampled: E[dR_j x_j^T / (n q_j)] =
  (1/n) sum_j dR_j x_j^T, whatever q, so recomputing the law only every m updates costs nothing in bias.
- T-b (derived; the classical computation of importance sampling). At fixed W, in the norm of M, the estimator's
  covariance trace is (1/b)[(1/n^2) sum_i ||D_i||^2/q_i - ||mean_i D_i||^2] with D_i = (r_i(W) - r_table_i) x_i^T,
  minimized by q_i proportional to ||D_i||. Since S_i = diag(p_i) - p_i p_i^T is positive semidefinite with
  ||S_i||_2 <= tr S_i = c_i, ||D_i||_M <= ||x_i||_M sup_seg c_i ||(W - W_i) x_i||, so a_i is a proxy of the optimal law
  with the curvature read at the table point instead of along the segment (heuristic step).
- T-c (numerical, `stats`). Largest variance gain of the ideal law at the optimum, E[a^2]/E[a]^2 for a = ||x||^2 c:
  MNIST 3.13 (near-optimal point: cov-SAGA after 25 passes, gap 2.8e-8), digits 5.05, soft-axis 1.75, soft-cond 1.49,
  covtype 1.59 (exact minimizers); fraction of samples with c < 0.01: 27.1 %, 51.7 %, 0.5 %, 0.5 %, 0.3 %; training
  accuracy 93.3 %, 99.7 %, 65.5 %, 59.0 %, 75.6 %. The three other proxies give
  2.8-3.1 (MNIST), 4.8-4.9 (digits), 1.1-2.0 (soft-axis), 1.1-1.6 (soft-cond), 1.2-1.6 (covtype).
- T-d (derived). Fixed point: if the iterates and the table converge and every entry is refreshed infinitely often
  (guaranteed a.s. by q >= alpha/n), the limit is W* (constant step: omega -> grad F(W_inf) = 0). For the polar recipe
  the argument of Prop. comp (c) of the paper (a table estimator makes the minimizer the only fixed point) is unchanged
  by the sampling law (my reading, not rechecked line by line).
- T-e (heuristic, with a numerical control). Why the recipe tolerates a faster cooldown: the paper's schedule (Prop.
  schedule) and T4's Theorem adam (c) need the cooldown to be slower than the decay of the table's error; N2 measured a
  threshold q* below which the iterate freezes. Curvature sampling refreshes the entries that carry the error
  n q_i times per pass instead of once, so the error decays faster and q* moves down. Control: at the selected
  (lr_0, q) = (0.2, 0.65), alpha = 1 (uniform) freezes on all five MNIST seeds and on all five digits seeds, alpha = 0.5
  reaches 1e-6 in 15 and 15.5 passes. The shift of q* itself was not measured.
- Open: a linear rate for this adaptive law (Shen et al. 2016 analyze their own adaptive probabilities for SAGA and
  Qian-Qu-Richtarik fixed laws, abstracts only, see below); q* as a function of alpha and of the curvature spread.

Support from the notes of the study (all unreviewed): N3-5 of `n3_mnist.md` (numerical): the covariance metric carries
the gain of every table method in pixel coordinates (CS-SAGA keeps it; CS-SAGA-Muon reaches 15 passes without it);
`t4_finite_sums.tex` Prop. raw (author's "proved", under attack): per-sample quantities stored at the table points
converge with the table; the design reads another one, the curvature; N2's threshold q* and T4 Theorem adam (c)
(statuses above): the mechanism of T-e. The memory-rate item of the study (fraction e^-1 of stale entries per pass
under uniform sampling) is evaded only for the high-curvature entries, which is where the variance sits (heuristic).

## 3. Closest prior art (opened as abstracts through the SciSpace index; full texts NOT read: details unverified)

| Source | Same | Differs |
|---|---|---|
| Schmidt, Babanezhad, Ahmed et al., "Non-uniform stochastic average gradient method for training CRFs" (AISTATS 2015; arXiv 2015) | non-uniform sampling inside SAG/SAGA, rate of SAGA under non-uniform sampling | the abstract does not give the law; mine is the exact softmax curvature read off the table, combined with the polar recipe or the covariance metric |
| Vainsencher, Liu, Zhang, "Local smoothness in variance reduced optimization" (NeurIPS 2015) | sampling from data-dependent local smoothness near the optimum | SVRG and SDCA (no table), no polar step, no cooldown |
| Shen, Qian, Zhou, Mu, "Adaptive variance reducing for stochastic gradient descent" (IJCAI 2016) | adaptive probabilities recomputed during the run for SVRG and SAGA, periodic variant | the abstract does not give the law; no metric, no polar step |
| Qian, Qu, Richtarik, "SAGA with arbitrary sampling" (ICML 2019) | analysis of SAGA under any sampling law | fixed laws |
| El Hanchi, Stephens, "Stochastic reweighted gradient descent" (arXiv 2021) | importance sampling for finite sums | replaces the control variate by sampling |
| Horvath, Richtarik (ICML 2019); Liu, Wang, Li (ICPR 2021); "L-SVRG and L-Katyusha with adaptive sampling" (2022) | importance or adaptive sampling in VR or SGD methods | not table-curvature based (abstracts) |

Queries: SciSpace "variance-reduced finite-sum methods (SAGA, SAG) with importance sampling adapted from the stored
gradient table or local curvature"; "non-uniform stochastic average gradient with adaptive local Lipschitz estimates";
arXiv API (abs:"importance sampling" AND abs:SAGA; ti:"stochastic reweighted gradient"; "non-uniform" AND "stochastic
average gradient"; "adaptive importance sampling" AND "finite-sum"; "adaptive sampling" AND "variance reduction" AND
"finite sum"): all refused (HTTP 429), so no arXiv identifier is given here. Not found in the abstracts: sampling by
the curvature stored in a SAGA table combined with the polar (Muon) step, its effect on the cooldown threshold, or a
comparison with covariance-metric SAGA. Novelty is thin: adaptive non-uniform sampling in VR methods is published;
what is new here is the combination and the measured effect on the recipe.

## 4. Measurements (`bench`; all methods share the protocol)

Protocol. B1 = the paper's MNIST benchmark as in `n3_mnist.py` (pixels/255, lam = 1e-4, b = 128, W_0 = 0, the full
gradient of the table is pass 1, F_ref = 0.26721768066989693 from N3, target gap 1e-6). B2 = soft-cond (rotated
features) and its axis-aligned twin soft-axis of `n2_screen.py` (n = 200, d = 40, K = 8, kappa = 1e4; b = 16; target
relative squared distance 1e-6 to the exact minimizer). B3 = sklearn digits (pixels/16, lam = 1e-4, b = 16, target gap
1e-6) and LIBSVM covtype.binary (downloaded at the first attempt; 54 unnormalized features, K = 2; a fixed random
subsample of 50,000 rows, lam = 1e-4, b = 128, target gap 1e-6; run locally on two cores, data kept outside the
repository); references of the small problems and covtype by damped Newton with the exact Hessian (gradient norms
1e-13 or below; the digits and B2 runs used an L-BFGS-B start, same values to rounding). All methods in the eigenbasis of A
except std-SAGA and cov-Adam (pixel coordinates). Tuning (same for every method): a coarse scan (7 lr of ratio 4,
4 passes on MNIST, seed 0, per value of the second parameter), then 5 lr of ratio 2 x 2 values of the second parameter
(10 lr for one-parameter methods), edge extension by 2 lr (at most twice), sqrt(2) refinement (2): 12-14
configurations + 7 or 14 coarse runs per method. Second parameter: q in {0.65, 0.75} (MNIST) or {0.85, 0.95} (others)
for cooled methods; delta in {0.4, 1.6} (MNIST) or {0.1, 10} x mean eigenvalue of A (others; covtype: x median
eigenvalue, its spectrum spans 2e7 to 0) for metric methods; cov-Adam = N3's whitened Adam(0.9, 0.99), eps = 0, delta
fixed (1.6 on MNIST, N3's selection; 1 x mean, or median, eigenvalue elsewhere). Selection: MNIST median
gap after 16 passes over seeds {0, 1} (floored at 1e-11, ties by passes to 1e-6); others: median passes to the target
over the tuning seeds (misses penalized as in N2). Confirmation: seeds 10-14, budget 65 (MNIST), 150 (digits), 300
(B2) passes; checkpoints every half pass to 20 passes, then every pass. alpha = 0.5 for all IS methods was fixed after
a seed-0 screen on MNIST (`screen`: alpha in {0.1, 0.3, 0.5, 0.7} at lr 8, plus three unsaved runs): extra tuning of
my methods. Passes to 1e-6, median [per seed], selected configuration:

| method | MNIST | digits | soft-cond | soft-axis | covtype |
|---|---|---|---|---|---|
| SAGA | 52 [52 x5] lr 1.41 | 95 [93-95] | 91 [91 x5] | 126 [126 x5] | miss 5/5 |
| SAGA-Muon (paper's recipe) | 21 [21-22] (0.28, 0.75) | 35 [33-39] | 29 [28-44] | 28 [27-28] | miss 5/5 |
| cov-SAGA | 19 [19-20] (8, 1.6) | 63 [61-82] (delta edge) | 18.0 [16.5-19] | 20.0 [19.6-28] | 8.5 [8.5-9.5] |
| std-SAGA (standardized features) | 55 [55-56] | 91 [89-92] | 72 [72 x5] | 21 [21-28] | miss 5/5 |
| cov-Adam(0.9,0.99) (best of N3) | 18 [18-19] (0.0113, 0.75) | 39 [37-42] | 23 [21-24] | 20.0 [19.6-22] | 9.5 [9.5-10.5] |
| IS-SAGA (Euclidean, alpha 0.5) | 52 [52 x5] | 83 [74-126] | 65 [64-65] | 89 [89-90] | not run |
| **CS-SAGA** (cov metric, alpha 0.5) | **17** [16-17.5] (11.3, 1.6) | 36 [35-38] | 17.6 [17-18] | 23 [22-23] | **6.5** [6-7] |
| **CS-SAGA-Muon** (alpha 0.5) | **15** [15-17] (0.2, 0.65) | **15.5** [14.5-18.5] (0.2, 0.65) | 22 [22-24] | 22 [21-23] | miss 5/5 |

("miss 5/5": no confirmation seed reaches the target within the budget, 100 passes on covtype.)

MNIST at 1e-3 / 1e-4 (median passes): CS-SAGA-Muon 6.0 / 8.5, CS-SAGA 7.0 / 10.0, cov-Adam 8.0 / 11.5, cov-SAGA
9.0 / 12.0, SAGA-Muon 11.0 / 14.0, SAGA 14.5 / 26.0. Loop time to 1e-6 on MNIST ((passes - 1) n/b updates x time per
update): cov-SAGA 2.1 s, CS-SAGA 2.9 s, CS-SAGA-Muon 3.2 s, SAGA-Muon 3.2 s, SAGA 5.8 s, cov-Adam 9.9 s.

Controls (same selected lr and q or delta, confirmation seeds, alpha changed; not used for selection):
MNIST CS-SAGA-Muon: alpha 0.3 -> 17.5, 0.7 -> 16 [16 x5], 1.0 -> never (freezes); CS-SAGA: 0.3 -> 24, 0.7 -> 15
[14-15.5], 1.0 -> 24 [23-25]. Digits CS-SAGA-Muon: 0.3 and 0.7 miss 1e-6 on 2 and 3 seeds, 1.0 on all; CS-SAGA:
0.7 -> 35, 0.3 and 1.0 miss on 2 and 5 seeds. covtype CS-SAGA: 0.3 -> 7.0, 0.7 -> 7.0, 1.0 -> 8.5 [8-8.5]. soft-cond and soft-axis: alpha = 1 gives 22-25 for CS-SAGA-Muon and
18-23 for CS-SAGA, i.e. about the same as alpha = 0.5: there the gap to SAGA-Muon (29, 28) comes from the selected
configuration, not from the sampling.

Reading. (1) On MNIST and digits the sampling is what makes the selected configurations work (alpha = 1 freezes or
slows down), and there the curvature spread of T-c is large (3.1, 5.1) while it is small on the synthetic instances
(1.5-1.75), where no gain is seen. covtype breaks this simple story: its curvature spread is 1.59 (0.3 % of samples
with c < 0.01, training accuracy 75.6 %), yet CS-SAGA gains 2 passes over cov-SAGA (6.5 vs 8.5; alpha = 1 at the same
step: 8-8.5); there the law is driven by the norm factor ||x_i|| ||x_i||_M of unnormalized features (classical
Lipschitz-type sampling), not by the curvature; no ablation separating the two factors was run. (2) Against the
strongest baseline: MNIST 15 vs 18 passes (-17 %; per-seed ranges do not overlap), digits 15.5 vs 35 (SAGA-Muon; the cov
baselines sit at an edge of their delta grid there, so this margin is an upper bound), covtype 6.5 vs 8.5 (CS-SAGA vs
cov-SAGA, -24 %), synthetic instances 22 vs 18 and 22 vs 20 (worse). CS-SAGA-Muon has no metric and fails on covtype
like every Euclidean method. (3) In loop time with this implementation the pass gain is eaten by the sampler (+140 us
per update on MNIST): CS-SAGA-Muon ties SAGA-Muon and loses to cov-SAGA.

## 5. What failed (MNIST, seed 0, `screen`; gap after 20 passes; cov-SAGA (8, 1.6) for reference: 5.1e-7)

- XSAG, my first design: a SAG table whose stale entries are extrapolated in logit space with the table-averaged
  softmax curvature Sbar, est(W) = mean_g + Sbar (W A - mean_z) + lam W (mean_z = (1/n) sum_i z_i x_i^T of the stored
  logits; exact for least squares, O(K d) per update in the eigenbasis of A; W* is a fixed point: derived). It stalls:
  2.9e-3 to 3.0e-3 at 20 passes for lr 8 or 16 and delta 0.4 or 1.6 (diverges at lr 32); damped by 0.5 or 0.25:
  about 6e-4, 2.2e-3; curvature of the recent batches: 1.1e-2; the unbiased SAGA form (XSAGA): 3.4e-5; plain SAG in the
  cov metric diverges at lr 8 and stays at 1.2 at lr 4; the Euclidean XSAG diverges at lr 1. Heuristic reading: Sbar
  overstates the curvature of the 52 % of samples with c < 0.05, so the extrapolated model pins W to stale points. On
  least squares (S_i = I) the extrapolated table is the exact gradient, i.e. the method degenerates into full-batch
  descent once A is precomputed (n d^2 flops, d/K gradient passes): not a fair finite-sum benchmark, not run.
- Curvature sampling on Euclidean SAGA: no gain at 1e-6 on MNIST (52 vs 52; 1e-3 at 12.5 vs 14.5): the late phase is
  conditioning-limited. On the synthetic instances IS-SAGA beats SAGA (65 vs 91, 89 vs 126) only because it is stable
  at a step where uniform sampling is not (alpha = 1 misses 1e-6 at that step).
- Standardized features (SAGA in diag(X^T X/n) + delta): 55 passes on MNIST, no better than SAGA.
- My first damping grid for the small problems (1e-3, 1e-1 x mean eigenvalue) selected its upper edge on all three
  problems; it was replaced by (0.1, 10) x mean for every metric method and all small problems were rerun.

## 6. Risks and next steps

Risks: three real datasets (covtype subsampled), one lam and one b each; the covtype gain may come from the norm
factor rather than the curvature (no ablation); the gain is in passes, not in time (a compiled sampler, O(b log n),
was not written); alpha was fixed by a short screen and is not robust on digits (alpha = 0.3 or 0.7 fails on 2-3 seeds
at the selected configuration: the configuration sits near the freezing threshold); CS-SAGA-Muon selected the lower
edge of the MNIST q axis {0.65, 0.75}, which was not extended; IS draws with replacement while the baselines draw
without; full texts of the prior art not read, arXiv not reachable (429), so the novelty verdict is provisional.
Next: compiled or block-wise sampler and a loop-time comparison; sampling without replacement from q (systematic
sampling) to combine curvature weights with the permutation gain of finding M7; alpha and q tuned on a common grid;
covtype / a9a / w8a with unnormalized features; a proof of a linear rate for SAGA with an adaptive law bounded below
(Lyapunov function of the arbitrary-sampling analysis with time-varying weights) and of the shift of q*.
