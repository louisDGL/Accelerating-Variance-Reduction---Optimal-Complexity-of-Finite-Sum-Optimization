# Design panel: the two judges' outputs (verbatim)

Phase 3a of the Adam study, returned on 2026-12-22 at 21:42 CET. The texts below are the judges' own, unedited
(two independent agents, each given the four design notes and the four critics' reports). Every number in them is
**numerical and unreviewed beyond the critics** (development data, 5 reporting seeds and 2 tuning seeds unless
stated). The orchestrator's summary and decisions are in `paper/adam/process/STATUS.md` (section "Design panel")
and in the amendments of `paper/adam/process/BENCH_PROTOCOL.md`. Where the two judges' protocols differ from the
registered protocol, the registered protocol and its dated amendments prevail.

## Judge 1

### Summary

No design of the panel deserves to be called a new optimization algorithm with an important impact on the state of the art. All four designers and all four critics say "narrow" or "negative", and I agree. I read the brief, the status file, the existing benchmark protocol and the four notes; I reran nothing and edited nothing.

Ranking:
1. **matrix** (WP-SAGA-Muon): the largest reproduced gain, 14.5 passes against 18.0 on MNIST (19 %; 25 % with the cosine cooldown), on 10 seeds, also at b = 32 and 64, on letter and satimage. It loses by 60 % at b = 16 (30.5 against 19.0), ties the project's own permuted recipe on pendigits, and ties in loop time (2.57 s against 2.63 s).
2. **free** (CS-SAGA, constant step in the covariance metric): a smaller but steadier gain, 16 to 17 passes against 18 to 21 on MNIST at three batch sizes, kept to 1e-10. The scheme is that of Schmidt et al. (2015), and it loses in loop time (2.87 s against 2.07 s). Its polar variant is not retained: 0 of 15 seeds reach 1e-10.
3. **coord**: parity with a tuned cooldown within 1 to 2 passes on MNIST only, 5 passes behind covariance-metric SAGA, and no convergence with rotated features.
4. **stream**: the pre-registered test failed (+45 % and +208 %). It is the only design that uses the study's Adam theory.

Finalists: WP-SAGA-Muon with the geometric cooldown, and CS-SAGA with a constant step in the rank-32 sketch. I recommend one merge, written as exact pseudo-code: one algorithm, CS-WP-SAGA, with a linear and a polar mode and a shared sampler (half permutation, half curvature draws). That sampler is my proposal and has never been run, so it must pass a gate on development data before any held-out run; otherwise each mode keeps its original sampler.

Protocol: the existing paper/adam/process/BENCH_PROTOCOL.md stays binding. The main amendments I recommend:
- disclose that 7 of the 16 held-out sets were already run by the panel, and report the headline also on the 9 untouched ones;
- select by passes to target with all tuning seeds reaching it, on 4 tuning seeds, and report on 10 seeds with hit counts at 1e-6 and 1e-9;
- extend grid edges on every tuned axis, with cooldown grids up to 0.98;
- add the permuted recipe, rank-32 covariance SAGA, Schmidt et al.'s non-uniform SAGA, a gradient-norm law and whitened Adam as baselines;
- test b = 16 explicitly, and add a column of updates.

My forecast is that neither finalist meets the registered criteria in seconds or the 1.25 cap per dataset. The honest positive statement is in claims_allowed: gains of about 10 to 25 % in passes over tuned covariance-metric SAGA on dense ridge softmax at batch sizes of at least 32, each ingredient being published, and both finalists being table methods rather than Adam-type steps.

Files read (repository-relative): paper/adam/process/BRIEF.md, STATUS.md and BENCH_PROTOCOL.md in the same folder, paper/adam/notes/design_matrix.md and design_free.md in full, design_coord.md and design_stream.md in part, adam/bench/README.md.

### Ranking

- {"design": "matrix (WP-SAGA-Muon: polar step in a rank-32 feature-covariance metric, SAGA table, one permutation per pass, geometric cooldown)", "novelty": 2, "gain": 3, "theory": 3, "cost": 3, "comment": "Rank 1. Novelty 2: the step form is published (Mousse, arXiv:2603.09697, Alg. 1, read by the critic on rendered p. 5; FISMO), and the design is the project's own permuted recipe on whitened features; 8 arXiv queries found no table + polar step outside the project, so only the combination is new. Gain 3: 14.5 passes (geometric) and 13.5 (automatic) against 18.0 for covariance-metric SAGA tuned one step finer, i.e. 19 % and 25 %, reproduced on seeds 10-14 and 20-24, also at b = 32 and 64, on letter (7.5 against 9.5) and satimage (16.0 against 18.5); but 30.5 against 19.0 at b = 16 on the same data, a tie with the permuted recipe without metric on pendigits (9.5 = 9.5), 1 pass at lam = 1e-3, and losses on digits b = 4 and USPS. Theory 3: derived identity with the paper's recipe on whitened features, and a contraction factor per pass of 0.47 predicted against 0.51-0.52 measured for the stall of linear steps near 19 passes; no convergence theorem, and the dependence on b is open. Cost 3: 515 us per update (438 with the Gram-form polar) against 330 for rank-32 covariance SAGA, so loop time to 1e-6 is a tie at best (2.57 s against 2.63 s); three tuned parameters (lr_0, q, delta) and a cooldown that freezes."}
- {"design": "free (CS-SAGA: curvature-weighted sampling of the SAGA table in the covariance metric, constant step; the polar variant CS-SAGA-Muon is not retained)", "novelty": 2, "gain": 3, "theory": 2, "cost": 3, "comment": "Rank 2. Novelty 2: the 50/50 non-uniform SAGA scheme and its 1/(n p_j) estimator are Schmidt et al., arXiv:1504.04406, Sec. 5 and Prop. 1, and the weight psi'' ||x||^2 is Xu et al., arXiv:1607.00559 (both read by the critic on rendered pages); new is only the closed-form curvature read at the table point and the combination. Gain 3: smaller than matrix but without a large loss: CS-SAGA 17 passes against 18 (whitened Adam) and 19 (covariance-metric SAGA) on MNIST at b = 128, 16 against 18 and 20 at b = 32, 16.5 against 19 and 21 at b = 512, 28-29 against 34-36 to 1e-10, 35 against 39 and 64 on digits; no gain on digits at lam = 1e-3 (15 against 15.5) or on the synthetic instances (23 against 20 on the axis-aligned one), transient on covtype (7.0 against 8.5 at 1e-6, 16 against 15 at 1e-10). The polar variant's 15 against 18 comes from a cooldown that reaches 1e-10 on 0 of 15 MNIST seeds and misses 1e-6 on 4 of 20 digits seeds. Theory 2: unbiasedness is one line and the variance formula is classical; the published linear rate covers a fixed law only, and the ablation (curvature only 16.5, norm only 22, uniform 24 passes) is numerical. Cost 3: the numpy sampler adds about 140 us (+57 % of a SAGA update), so loop time to 1e-6 is 2.87 s against 2.07 s for covariance-metric SAGA; two tuned parameters, constant step, no schedule."}
- {"design": "coord (SAGA-Rprop-pass: Rprop's sign-agreement rule on the signs of the SAGA table mean driving one scalar step of table-fed Adam(0.7,0.7))", "novelty": 2, "gain": 1, "theory": 3, "cost": 4, "comment": "Rank 3. Novelty 2: controller, goal and direction are published (multiplicative hypergradient arXiv:1703.04782 eq. 8, SALeRA, SASA, SAG's line search, AdamSAGA); only the statistic is new (12 arXiv queries of the critic). Gain 1: 24 / 22 passes on MNIST against 19 / 18 for covariance-metric SAGA and 23 / 21 for the tuned cooldown of the same step once it is tuned by the same rule; it does not converge on rotated MNIST (gap 0.84 after 65 passes) and the digits claim fell (SAGA-Muon 2.6e-5 against 2.7e-4). Theory 3: degree-1 homogeneity proved on least squares and the integral-controller reading derived (set point f* = 0.792 for the factors (1.2, 0.5)), consistent with note T4, but ergodicity and the sign of the rate are open. Cost 4: 411 us per update against 323 for SAGA and no tuned parameter at run time, but the defaults are the best of 100 configurations screened on MNIST."}
- {"design": "stream (SkewCap: Adam fed a capped online skewness offset)", "novelty": 3, "gain": 1, "theory": 4, "cost": 2, "comment": "Rank 4. Novelty 3: the capped online third-moment offset was not found in 28 queries (13 arXiv + 2 SciSpace by the designer, 10 arXiv + 3 web by the critic), but the problem and better remedies are published (Kar arXiv:2609.37535 Sec. 7, Coupled Adam, AMSGrad, ADOPT). Gain 1: the pre-registered MNIST-Zipf test failed (+45 % and +208 % against the best baseline); the only surviving gain is -1.1 to -3.5 % at b = 256 on an isotropic synthetic model, and it turns into +5.9 to +9.7 % with rotated anisotropic features. Theory 4: the only design built on the study's Adam results (first-order law of T2, T5's rho = (1 - kappa/2)_+); with oracle moments the mean-field equilibrium stays in [0.866, 1.178] where Adam falls to 1.1e-16. Cost 2: 159 ns per coordinate against 35 for Adam (4.6 times, unfused) and 5 buffers against 2."}

### Finalists

No design can yet be called a new algorithm with an important impact on the state of the art. Two finalists go to the full benchmark as tests whose negative outcome is a result.

FINALIST 1 (from "matrix"): WP-SAGA-Muon, rank 32, geometric cooldown only.
- Evidence: 14.5 passes against 18.0 on MNIST at b = 128, a 19 % gain reproduced on 10 seeds.
- The automatic cosine cooldown is demoted to a development-data ablation: it fails in 9 of the designer's 10 settings and on satimage.
- Known risks: a 60 % loss at b = 16 (30.5 against 19.0), freezing cooldowns, and a tie in time (2.57 s against 2.63 s).

FINALIST 2 (from "free"): CS-SAGA, curvature-sampled SAGA in the covariance metric with a constant step, run in the rank-32 sketch of finalist 1 to cut its cost.
- Evidence: 16 to 17 passes against 18 to 21 on MNIST at b = 32, 128 and 512, kept to 1e-10 (28-29 against 34-36).
- Its worst measured case is +15 % (23 against 20 on the axis-aligned instance).
- Risks: the rank-32 form with curvature sampling has not been run, and loop time is behind (2.87 s against 2.07 s).

NOT CARRIED:
- CS-SAGA-Muon: its lead comes from a cooldown at the freezing edge (0 of 15 MNIST seeds reach 1e-10; 4 of 20 digits seeds miss 1e-6).
- coord: 5 passes behind covariance-metric SAGA, and it does not converge with rotated features.
- stream: its pre-registered test failed.

Both finalists are table methods in a feature-covariance metric, not Adam-type steps. The two Adam-derived designs (coord, stream) are the negative ones, and the report must say so.

MERGE: yes, one, as a hypothesis with a gate, not as an established algorithm. See merged_design. The two finalists are the two step modes (P and L) of one algorithm. Its shared stratified sampler (half permutation, half curvature draws) is my proposal and has never been run.

### Merged design (pseudo-code)

```text
CS-WP-SAGA (curvature-sampled, whitened SAGA table). Mode L is the linear step (finalist 2), mode P the polar step (finalist 1). The stratified sampler is untested: it is mine, written to combine the permutation of "matrix" with the curvature law of "free" under one unbiased estimator.

Problem: ridge softmax, W in R^{K x d}, W_0 = 0, rows x_i, labels y_i, batch b (even).

Constants, identical on every dataset:
- r = min(32, d); m = min(n, 4000); alpha = 1/2; T = max(1, round(n/(20 b))).

Tuned, two per mode:
- L: (lr, delta).
- P: (lr_0, q), with delta = 10 tr(A_s)/d. This rule is fitted on development data: MNIST selections were 1.0 to 1.6 where tr(A)/d is about 0.11 (computed from MNIST pixel statistics I recalled, to be verified); digits selected 10 times the mean eigenvalue.

Set-up (all counted):
S0. W = 0. R_i = softmax(W x_i) - e_{y_i} for all i (n gradients = pass 1). Gbar = R^T X / n.
S1. A_s = X_s^T X_s / m on m rows drawn uniformly without replacement. (V, h) = top-r eigenpairs of A_s: exact eigendecomposition if d <= 512, else randomized subspace iteration (oversampling 8, one power step).
S2. c_j = 1 - (delta/(h_j + delta))^(1/2).
    half(G) := (G - ((G V) * c) V^T) / delta^(1/2)      [= G M^(1/2), M = (V diag(h) V^T + delta I)^(-1)]
S3. Z = X V (n x r). nx_i = ||x_i||_2.
    nM_i = ((nx_i^2 - sum_j (h_j/(h_j + delta)) Z_ij^2) / delta)^(1/2)      [= ||x_i||_M]
    s_i = nx_i * nM_i.
S4. a_i = s_i (1 - ||R_i + e_{y_i}||^2). perm = fresh permutation of 1..n, pointer 0. t = 0.

Each update:
1. If t mod T == 0: p = a / sum(a) (uniform if sum(a) = 0); Q_i = alpha/n + (1 - alpha) p_i; C = cumsum(p). Q stays in force until the next refresh.
2. B_u = the next b/2 indices of perm (draw a fresh permutation when exhausted). B_c = b/2 i.i.d. draws from p by inverse CDF on C. B = (B_u, B_c), b draws with multiplicity.
3. For each distinct i in B: cur_i = softmax(W x_i) - e_{y_i}; D_i = cur_i - R_i. Charge: number of distinct indices.
4. omega = Gbar + lam W + (1/b) sum_{k=1..b} D_{j_k} x_{j_k}^T / (n Q_{j_k}). The table is not yet updated.
5. Mode L: W = W - lr * half(half(omega))      [= lr * omega M]
   Mode P: Z' = H^T half(omega), with H a fixed K x (K-1) orthonormal basis of the complement of the all-ones vector (the paper's gauge).
           G = Z' Z'^T = E diag(g) E^T; U = H E diag(g^(-1/2)) E^T Z'. Use an SVD of Z' instead when max(g)/min(g) > 1e12.
           lr_t = lr_0 q^(t b / n); W = W - lr_t * half(U).
6. For each distinct i in B: Gbar += D_i x_i^T / n; R_i = cur_i; a_i = s_i (1 - ||cur_i + e_{y_i}||^2).
7. t += 1.

Status of the estimator (derived by me, unreviewed): at a fixed law p and with B_u marginally uniform, step 4 is unbiased. Proof: E = (1/n) sum_i D_i x_i^T (1/(2n) + p_i/2)/Q_i = (1/n) sum_i D_i x_i^T. This is the balance-heuristic weight of a two-component mixture, and it needs the split b/2 : b/2 to match alpha = 1/2. Nothing is claimed conditionally on the past of a permutation.

Special cases:
- Mode P, alpha = 1, B = b consecutive permutation indices: WP-SAGA-Muon ("matrix").
- Mode L, r = d, B_u drawn i.i.d.: CS-SAGA ("free").
- Mode P, alpha = 1, no metric: the paper's recipe with permutations (M7).
- K = 2, mode P: a normalized step in the metric.

Gate, on development data only (MNIST at b = 32 and 128, digits at b = 16, three draws each of soft-cond and soft-axis), with the benchmark's tuning protocol, run before any held-out data:
- Mode P keeps the stratified sampler only if (i) it reaches the relative gaps 1e-6 and 1e-9 on all reporting seeds on MNIST and digits, and (ii) its median passes to 1e-6 are not above those of the pure-permutation form in both MNIST cells. Otherwise mode P runs with alpha = 1 and full permutation blocks.
- Mode L keeps it only if its passes are not above those of the i.i.d. sampler of "free" in the same cells. Otherwise it uses that sampler.
- The same runs check the delta rule of mode P and the rank-32 sketch in mode L against the dense metric.
- The frozen form, the gate numbers and a hash of the code are recorded as an amendment of paper/adam/process/BENCH_PROTOCOL.md before the first held-out run.
```

### Recommended protocol

Base: paper/adam/process/BENCH_PROTOCOL.md, written at 20:54 before the panel returned, stays binding. I recommend the amendments below; the orchestrator appends them dated. I edited nothing.

1. DATA AND INSTANCES
- Development: MNIST (pixels/255, lam = 1e-4), sklearn digits, the paper's synthetic instances with three draws each instead of one.
- Held-out: the 16 LIBSVM sets of the protocol, all present under adam/data/.
- Disclosure: seven held-out sets were already run by the panel: a9a (coord), usps (matrix), letter, pendigits, satimage (critic of matrix), covtype_bin as a 50,000-row subsample and so covtype (free).
- Report the headline twice: on all 16, and on the 9 untouched sets (w8a, ijcnn1, phishing, mushrooms, sensorless, shuttle, rcv1, realsim, news20). A claim must hold on both.

2. BATCH SIZES
- Main: b = 128.
- Sensitivity at b = 16, 32, 512 and 1024 on sets named now: mushrooms, w8a, sensorless, plus MNIST as a development control.
- b = 16 is the known failure of the polar finalist (30.5 against 19.0 passes). Any wording about batch size needs a ratio of at most 1.25 there.

3. REGULARIZATION
- As registered: lam = 1/n (main) and 1e-2/n.
- Added and labelled as added after the panel: lam = 10/n, close to the development setting (MNIST's 1e-4 is 6/n).
- Present evidence shrinks with lam: 1 pass of gain at 1e-3; at 1e-5 covariance-metric SAGA needs 73 passes. Expect "not reached" cells at 1/n within 100 passes; they are reported, not dropped.

4. FEATURES
- Scaled track (main) and raw track, as registered.

5. METRICS, for the targets 1e-3, 1e-6 (headline) and 1e-9 in relative gap
- Passes: every component gradient counts, including the table fill (1 pass), the sketch's products at the harness's charge, and the X V product of curvature sampling. The last needs a new counted primitive in adam/bench/core.py.
- Updates to target: a new column. The recorder already stores it.
- Loop seconds including all set-up: one core, one BLAS thread, all methods of a table on the same idle node, median of 3 repetitions. The Gram-form polar and the best available sampler are used for the candidates and stated.
- Extra memory in floats.
- Hit counts k/N at each target.

6. BASELINES
The 12 of the protocol, each from its source and checked by another agent. Additions asked by the critics:
(a) SAGA-Muon with one permutation per pass (M7): it tied the design on pendigits.
(b) Rank-32 covariance-metric SAGA with independent batches and with permutations: the fastest method measured (2.63 to 3.2 s), the one to beat in seconds.
(c) Non-uniform SAGA of Schmidt et al. (arXiv:1504.04406, Sec. 5), with fixed Lipschitz weights and with its adaptive L_i, in the Euclidean and in the covariance metric.
(d) A stored-gradient-norm law of the SRG type (arXiv:2103.12293): 16.5 to 17.5 passes in the critic's ablation.
(e) Whitened Adam(0.9, 0.99) with a cooldown: N3's best, 18 passes.
(f) Loopless Katyusha in the covariance metric, dense sets.
(g) Ablations of each candidate, one ingredient removed at a time: metric, polar step, permutation, curvature factor, norm factor.

7. TUNING, the same for every method and for the ablations
- 24 configurations per (dataset, lam, track, b), on the protocol's grids. At most two tuned parameters, boxes declared before the run, all other constants frozen.
- An edge selection extends the box once on EVERY tuned axis, counted and reported. The prototypes flagged only the step axis.
- Cooldown boxes reach q = 0.98 for a 100-pass budget: 0.85^100 freezes a baseline by construction.
- Selection rule: smallest median passes to 1e-6 among configurations that reach 1e-6 on ALL tuning seeds; if none, smallest median gap at the end of the budget. No rule based on the gap at a fixed early horizon: the 16-pass rule picked cooldowns that freeze.
- Tuning seeds 0 to 3 (four, up from two). Reporting seeds 10 to 19 (ten, up from five), disjoint, same batches for all methods of one sampling type. Reason: five-seed medians hid a 20 % failure rate (4 of 20 digits seeds).
- Default track as registered. The development screening of each candidate is disclosed as tuning: 100 configurations for coord, the alpha screen for free, four variants for matrix.

8. FAILURES
- A run that misses a target within 100 passes or diverges is censored at the budget. The cell reports median [min, max], k/10, and "div" where it applies.
- A dataset where the candidate has fewer hits than the best published method counts as a ratio above 1.25.
- A dataset where no method reaches the target is listed with final gaps and excluded from the geometric mean. The number of exclusions is stated next to the headline.
- Passes to 1e-9 with hit counts are always shown next to 1e-6, to expose freezing.

9. WIN CRITERIA (unchanged, Section 7 of the protocol)
- Geometric-mean ratio below 0.80 in passes and below 1.00 in seconds; no dataset above 1.25; the same conclusion at 1e-2/n; survival of an independent rerun.
- "No tuning" only through the default track.
- My forecast from the present numbers: the seconds criterion and the 1.25 cap are unlikely to be met by either finalist. A table that says "level with" or "better in passes on dense data at b of at least 32 only" is the expected outcome.

10. INTEGRITY
- Candidates frozen (constants, delta rule, gate outcome, code hash) in an amendment before the first held-out run.
- One harness; reruns of a sample of cells on another node (replays are not bit-exact across nodes: differences of 1 pass were seen).
- Compute only through adam/tools/cluster.py in the night window.

### Claims allowed

Each claim carries "numerical, unreviewed panel result, passes only" unless stated.

(1) "On the paper's MNIST ridge-softmax benchmark (lam = 1e-4, b = 128, start at 0), a polar step in a rank-32 feature-covariance metric, fed by a SAGA table with one permutation per pass and a tuned geometric cooldown, reaches an objective gap of 1e-6 in 14.5 passes (median of 5 seeds, two disjoint seed sets) against 18.0 for covariance-metric SAGA tuned on a finer grid with the same rule: 19 % fewer passes; to 1e-10, 29.5 against 34.5 (14 %). With the cosine-driven cooldown: 13.5 against 18.0 (25 %) and 23.0 against 34.5 (33 %), on this dataset only."

(2) "The same design needs 14.5 against 18.5 passes at b = 32, 13.5 to 14.5 against 19.5 at b = 64, 7.5 against 9.5 on letter and 16.0 against 18.5 on satimage (geometric cooldown). It ties the permuted SAGA-Muon recipe without metric on pendigits (9.5 = 9.5) and gains 1 pass at lam = 1e-3 (9.5 against 10.5). It loses at b = 16 on MNIST (30.5 against 19.0), on digits at b = 4 (51.0 against 43.5 for the paper's recipe) and on USPS under the 16-pass selection rule."

(3) "In loop time on one core the design does not win: at 1e-6, 2.57 s with a Gram-form polar factor (derived from measured times per update) against 2.63 s for rank-32 covariance-metric SAGA."

(4) "Sampling the SAGA table with the 50/50 non-uniform scheme of Schmidt et al. (2015) and the closed-form weight ||x_i|| ||x_i||_M (1 - ||p_i||^2) read off the table, in the covariance metric with a constant step, reaches 1e-6 on MNIST in 17 passes at b = 128, 16 at b = 32 and 16.5 at b = 512, against 19 to 21 for covariance-metric SAGA and 18 to 19 for whitened Adam, and 1e-10 in 28 to 29 passes against 36 and 34 to 35. On digits (lam = 1e-4): 35 to 36 against 64 and 39. There is no gain on digits at lam = 1e-3 (15 against 15.5) or on the two synthetic instances (17.6 against 18.0; 23 against 20), and only a transient one on a covtype subsample (7.0 against 8.5 at 1e-6, 16 against 15 at 1e-10). Loop time to 1e-6 on MNIST: 2.87 s against 2.07 s."

(5) "On MNIST the curvature factor carries that gain: curvature only 16.5 passes, norm only 22, both 17, uniform 24 (covariance metric, same step)."

(6) "Rprop's sign-agreement rule applied to the SAGA table mean matches a tuned geometric cooldown of table-fed Adam(0.7, 0.7) within 1 to 2 passes on MNIST in the pixel basis (24 / 22 against 23 / 21), with defaults fitted on MNIST. It is 5 passes behind covariance-metric SAGA (19 / 18) and does not converge with rotated features (gap 0.84 after 65 passes on rotated MNIST)."

(7) "A skewness offset capped at the event mass, derived from the study's first-order law, keeps the mean-field equilibrium of short-memory Adam on count noise within [0.866, 1.178] of the truth with oracle moments, where Adam falls to 1.1e-16. The online rule loses to tuned long-memory baselines on Zipf-subsampled MNIST by 45 % and 208 % (pre-registered) and to published remedies at the same beta2 on the unigram model."

(8) "No design of the panel beats tuned covariance-metric SAGA in loop time, and none was compared with SketchySAGA, Katyusha, SVRG with Barzilai-Borwein steps or SAG with line search."

(9) Novelty wording: "every ingredient is published; a SAGA table combined with a polar step in a feature-covariance metric was not found outside the project by the listed queries" (matrix), and "the scheme is that of Schmidt et al. with a closed-form weight" (free).

Honest positive statement: on dense ridge softmax at batch sizes of at least 32, two modifications of table methods in the feature-covariance metric each cut passes to 1e-6 by about 10 to 25 % against tuned covariance-metric SAGA on the datasets above; both are candidates for a pre-registered benchmark. The solid contribution of the study remains its mathematical results on Adam.

### Claims not allowed

(a) "A new optimization algorithm with an important impact on the state of the art" or "improves on the state of the art", for any design. The criteria of BENCH_PROTOCOL Section 7 are untested, and the published competitors (SketchySAGA/PROMISE, Katyusha, SVRG-BB, SAG with line search, Schmidt et al.'s non-uniform SAGA) were never run.

(b) "Faster" without "in passes", and any wall-clock gain: the measurements show a tie (matrix) or a loss (free: 2.87 s against 2.07 s).

(c) "Needs no tuning", "schedule-free" or "automatic":
- coord's defaults are the best of 100 configurations screened on MNIST;
- the cosine cooldown fails in 9 of 10 settings and on satimage.

(d) "Robust to the batch size" for the polar design (loss at b = 16), and "converges to rounding error" for CS-SAGA-Muon at its selected cooldown (0 of 15 seeds reach 1e-10).

(e) Any headline for CS-SAGA-Muon (15 against 18 passes) without its failure counts.

(f) "A novel step" (Mousse, FISMO) or "a novel sampling scheme" (Schmidt et al. 2015; Xu et al. 2016).

(g) "The Adam theory of the study led to the algorithm": both finalists are table methods in a covariance metric. The two Adam-derived designs are negative.

(h) Any convergence or rate theorem for a finalist: none is proved. The published rate of non-uniform SAGA covers a fixed law only, and nothing is claimed under permutations.

(i) Percentages against a weak baseline: SAGA-Muon at 30.0 passes under the matrix grid (use 21.0, or 18.5 to 19.0 with permutations), and covariance-metric SAGA at 18.5 (use 18.0).

(j) Statements withdrawn by the critics:
- coord's "lowest gap on digits" and any advantage at lam = 1e-5;
- stream's "-78 % against Adam with the same betas" (it is -32 %);
- stream's S2 gains beyond "-1.1 to -3.5 % at b = 256 on isotropic Gaussian features";
- "repairs short-memory Adam" as a contribution.

(k) "Held-out" for a9a, usps, letter, pendigits, satimage, covtype_bin or covtype: the panel already ran on them.

(l) Any extension to other losses, to deep networks or to minibatch training without a table: no measurement exists.

(m) Any statement about the merged algorithm CS-WP-SAGA: it has not been run.

## Judge 2

### Summary

Judge 2 verdict: no design of the panel deserves to be called a new optimization algorithm with an important impact on the state of the art. All measured gains are in passes only, on convex ridge softmax, depend on the regime, are not wall-clock gains at 1e-6, and come from combinations of published ingredients.

Ranking:
1. matrix (WP-SAGA-Muon). Largest gain that survives a finer-tuned baseline on new seeds: on MNIST b=128, 14.5 / 13.5 passes against 18.0 to reach 1e-6, and 29.5 / 23.0 against 34.5 to reach 1e-10; also b=32-64 and letter. It loses at b=16 (30.5 vs 19.0) and on digits b=4. It ties pendigits. It freezes on satimage below its 1e-6 win: median final gap 4.7e-7, which I read in the critic's log and the critic did not stress.
2. free (CS-SAGA). The robust but small part: 1-2.5 passes over whitened Adam at 1e-6 on MNIST, 28 vs 34 at 1e-10 at b=128, a loss at b=512 at 1e-10 (37 vs 35, read in the critic's batch log). Novelty is thin: Schmidt et al. 2015 plus the weight of Xu et al. 2016. The polar variant does not reach 1e-10.
3. stream (SkewCap). The best theory support, but a pre-registered failure on real data (+45 % and +208 %), and beaten by published remedies.
4. coord (SAGA-Rprop-pass). No gain anywhere, and it stalls on rotated MNIST.

Finalists:
- F1 = WP-SAGA-Muon with the geometric cooldown; the cosine cooldown is demoted.
- F2 = CS-SAGA in the same rank-32 metric.
- A merged one-algorithm form, WCS-SAGA, has two switches (step map and sampling order). Its systematic curvature-weighted order nests the permutation. Its new corner (polar + sys_q) is untested and enters only as a pre-registered arm with a replacement rule.

Protocol: the selection rule must require 1e-10 on all 5 tuning seeds, because the 16-pass gap rule selected freezing cooldowns in three designs. Other requirements:
- an equal budget of at most 48 configurations, with edge extension on every axis
- 20 fresh reporting seeds with common random numbers
- the missing published baselines: PROMISE/SketchySAGA, L-Katyusha in the metric, Schmidt's non-uniform SAGA, SRG, SVRN
- metrics in passes (set-up included), updates and wall-clock
- a pre-registered success criterion

Honest positive statement: in the study's table-fed finite-sum setting, the gains that survived come from (i) the polar step in a feature-whitened metric with a permutation per pass and (ii) curvature-weighted table sampling. These are 10-33 % fewer passes on MNIST and some LIBSVM sets, regime-dependent and not yet gains in time. This supports the SAGA-Muon line (the polar map pays once the conditioning is repaired) without justifying a state-of-the-art claim.

I verified the headline numbers from the critics' logs: cm-*.log through critic_matrix.py report, and /tmp/adam-study/critic-free/headline.log and batch.log. I reran nothing heavy and edited no file.

### Ranking

- {"design": "matrix: WP-SAGA-Muon (SAGA table + polar step in a damped rank-32 feature-covariance metric + fresh permutation per pass + geometric or cosine-driven cooldown)", "novelty": 3, "gain": 3, "theory": 3, "cost": 3, "comment": "Novelty: only the combination is new. The step half(polar(half(omega))) is Mousse's whitened polar step (arXiv:2603.09697, Alg. 1, critic read it on rendered p. 5) with factors taken from the features, and the design is exactly the paper's permuted SAGA-Muon recipe run on damped-whitened features. Gain: the largest of the panel, and it reproduces on new seeds 20-24. On MNIST at b=128 it needs 14.5 passes (geometric) and 13.5 (cosine) to reach 1e-6, against 18.0 for covariance-metric SAGA tuned on a finer grid (19 and 25 % fewer); to reach 1e-10 it needs 29.5 and 23.0 against 34.5. The gain also holds at b=32 (14.5 vs 18.5) and b=64 (14.5 vs 19.5) and on letter (7.5 vs 9.5). It reverses at b=16 (30.5 vs 19.0) and on digits at b=4 (51.0 vs 43.5). On pendigits it only ties the permuted recipe without metric (9.5 = 9.5). On satimage it wins at 1e-6 (16.0 vs 18.5) but freezes: median final gap 4.7e-7 after the budget (my reading of the critic's log cm-satimage). In wall-clock it gives nothing at 1e-6 (2.57 vs 2.63 s, derived). Theory: the whitening equivalence is derived, and the stall of linear steps is predicted quantitatively (gap factor 0.47 per pass, measured 0.51-0.52). The polar mechanism, the batch-size dependence and the cosine rule are heuristic or open: the cosine rule fails in 9 of 10 designer settings and on satimage, and there is no convergence theorem. Cost: 438-515 us per update against 330 us for rank-32 covariance SAGA (1.33-1.56x), plus a 0.035 s sketch. Three hyperparameters are tuned, and the geometric cooldown gets selected next to its freezing threshold."}
- {"design": "free: CS-SAGA / CS-SAGA-Muon (SAGA table sampled half uniformly, half by the softmax curvature stored in the table)", "novelty": 2, "gain": 2, "theory": 2, "cost": 3, "comment": "Novelty: Schmidt et al. 2015 (arXiv:1504.04406, Sec. 5 and Prop. 1) already have the 50/50 uniform/Lipschitz mix, the adaptive L_i and the same 1/(n p_j) estimator. Xu et al. 2016 already have the weight psi''||x||^2. A stored-gradient-norm law of the SRG type nearly matches it: 17.5 vs 17 passes in the metric. Gain: CS-SAGA in the covariance metric beats the best baseline, whitened table-fed Adam, by only 1-2.5 passes at 1e-6 on MNIST: 17 vs 18 at b=128, 16 vs 18 at b=32, 16.5 vs 19 at b=512. At 1e-10 it is 6 passes ahead at b=128 (28 vs 34) but loses at b=512 (37 vs 35, with lr and delta at grid edges; read in the critic's batch log). It ties SAGA-Muon on digits (35 vs 34). On covtype the gain is gone by 1e-10 (16 vs 15), and on the synthetic instances there is none. The polar variant CS-SAGA-Muon reaches 15 passes only with a cooldown that gets to 1e-10 on 0/15 seeds, and it misses 1e-6 on 4/20 digits seeds. Theory: unbiasedness given the sampled law is proved in one line, and the variance-optimal law is a classical result. The curvature proxy and the cooldown shift T-e are heuristic, and a linear rate under an adaptive law is open (Schmidt's Prop. 1 covers only a fixed p). Cost: the numpy sampler adds about 140 us per update (382 vs 245 us), so CS-SAGA takes 2.87 s to 1e-6 against 2.07 s for covariance-metric SAGA. It has one fixed extra parameter, alpha = 0.5; at 0.3 or 0.7 it fails on 2-3 digits seeds."}
- {"design": "stream: SkewCap (Adam fed g + a capped online skewness offset)", "novelty": 2, "gain": 1, "theory": 3, "cost": 2, "comment": "Novelty: the capped online third-moment offset was not found in print. Its purpose, and better remedies, are published: Kar arXiv:2609.37535 Sec. 7 (AMSGrad, Coupled Adam, SGD on the output bias), and ADOPT. Gain: with the baselines refined by 2^(1/4), the pre-registered S2 gain is -2.0 % at b=256 (t=-5.3) and -1.2 % at b=128 (not significant). It becomes a loss of +5.9 to +9.7 % with rotated anisotropic features, and of +45 % and +208 % on the pre-registered Zipf-subsampled MNIST. A Coupled-Adam-type rule beats it by 8.7 % on the unigram model at b=64. Theory: it follows directly from T2's first-order law and T5's limit p_eq/pi = (1-kappa/2)_+, and its oracle mean field stays within 0.866-1.178 for kappa up to 25, where Adam falls to 1e-16. But the only measured gains sit on weight coordinates that the theory does not cover: the intercept-only variant is 3 to 18 % worse than Adam. Cost: five buffers and 159 ns per coordinate against 35 for Adam (4.6x, unfused). The cap passes any error of the moment estimate one for one into p_eq: scaling the cap by 0.8 gives p_eq/pi = 0.804."}
- {"design": "coord: SAGA-Rprop-pass (Rprop's sign-agreement rule on the SAGA table mean drives one scalar step of table-fed Adam(0.7,0.7)); step-level SAGA-Rprop negative", "novelty": 2, "gain": 1, "theory": 2, "cost": 4, "comment": "Novelty: only the statistic is new (signs of the table mean, checked every quarter pass). The multiplicative, agreement-driven global step is Baydin et al.'s rule (arXiv:1703.04782, eq. 8) and SALeRA (arXiv:1709.01427, eq. 6), and the goal of a tune-free cooldown is SASA/SALSA's. Gain: none over the strongest baseline anywhere. MNIST: 24/22 passes against 19/18 for covariance-metric SAGA and 18 for permuted SAGA-Muon. a9a: 22.5 against 13.5 for plain SAGA. It does not converge on rotated MNIST (gap 0.84 after 65 passes) and reaches 1e-6 on 0/5 seeds of three rotated synthetic draws. Its parity with a tuned cooldown rests on 100 configurations screened on MNIST; a finer-tuned Adam-cool reaches 23/21. Theory: positive homogeneity (D1) is proved by inspection, but ergodicity and the sign of the rate are open. The design's own measurements show that sign agreement does not track progress: 0.61-0.74 along tuned SAGA, and held at f* = 0.79 while the gap rises on rotated MNIST. Cost: the cheapest design, 411 vs 323 us per update for SAGA, with no set-up and no extra gradient. Its silent stall and freeze modes rule it out as a default."}

### Finalists

No design deserves yet the name "new algorithm with an important impact on the state of the art". Two finalists go to the full benchmark as candidates, not as established methods.

F1: WP-SAGA-Muon with the GEOMETRIC cooldown (rank-32 sketched covariance metric, fresh permutation per pass, polar factor computed from the (K-1)x(K-1) Gram matrix inside the loop).
- The cosine-driven ("automatic") cooldown becomes a secondary arm only. It is the best on MNIST at b=64-128 (13.5 passes to 1e-6, 23.0 to 1e-10), but it fails in 9 of 10 designer settings and on satimage.

F2: CS-SAGA, i.e. curvature-weighted sampling (alpha = 0.5) with the LINEAR constant step, in the same rank-32 metric.
- Its constant step has no cooldown that can freeze, so it is the structurally robust candidate. At 1e-10 on MNIST b=128 it is level with F1 (28 vs 29.5).
- CS-SAGA-Muon is dropped as a headline: 0/15 seeds reach 1e-10 at its selected cooldown. It stays as a baseline.

Dropped:
- SAGA-Rprop-pass: no gain anywhere, and it stalls on rotated features.
- SkewCap: pre-registered failure on real data, and beaten by published remedies.
- Both are reported as negative results.

Merge: yes, as ONE algorithm with two switches (step map and sampling order); pseudo-code in merged_design.
- Why: the two finalists attack orthogonal bottlenecks. F1 removes the lam/delta slowdown of weak directions (predicted gap factor 0.47 per pass, measured 0.51-0.52). F2 targets the variance carried by unsaturated samples (curvature factor ablation on MNIST: 16.5 vs 22 passes for the norm-only law).
- The merged corner (polar step + curvature-weighted systematic order, which nests the permutation at alpha = 1) is UNTESTED. It enters the benchmark as a pre-registered third arm.
- It replaces F1 only if, in at least 2/3 of Tier-1 cells, its median passes to 1e-10 is no worse than both parents', and if it is never worse than 1.10x the better parent.
- Until then it may not be named in any claim.

### Merged design (pseudo-code)

```text
WCS-SAGA: whitened, curvature-sampled SAGA. Switches: STEP in {linear, polar}; ORDER in {perm, iid_q, sys_q}.
Corners:
- (polar, perm) = F1 (WP-SAGA-Muon).
- (linear, iid_q) = F2 (CS-SAGA, in the rank-32 metric instead of the dense one).
- (linear, perm) = rank-32 covariance SAGA with permutation, the strongest baseline.
- (polar, perm) with r = 0 = the paper's permuted SAGA-Muon recipe.
- (polar, sys_q) = the new merged candidate.
- sys_q with alpha = 1 is exactly perm.

Problem: F(W) = (1/n) sum_i CE(W x_i, y_i) + (lam/2) ||W||_F^2, W in R^{K x d}; residual r_i(W) = softmax(W x_i) - e_{y_i}.
Fixed: rank r = 32, sketch rows m = 4000, oversampling 8, one power step, alpha = 0.5, gauge projector P = I_K - 1 1^T / K.
Tuned: delta; STEP = linear: lr (constant); STEP = polar: lr_0 and q (geometric, per pass).

Set-up:
  W = 0;  R_i = r_i(0) for all i;  Gbar = R^T X / n                                  [counts as pass 1]
  X_s = m rows of X drawn uniformly;  (V, h) = top-r eigenpairs of X_s^T X_s / m (randomized subspace iteration)
  c_j = 1 - (delta / (h_j + delta))^(1/2),  j = 1..r
  half(G) := (G - ((G V) * c) V^T) / delta^(1/2)       # = G M^(1/2),  M = (V diag(h) V^T + delta I)^(-1)
  full(G) := half(half(G))                             # = G M
  z_i := ||half(x_i^T)||   (= ||x_i||_M)
  s_i := ||x_i|| z_i   if STEP = linear   (as measured for CS-SAGA)
         z_i^2         if STEP = polar    (whitened analogue of CS-SAGA-Muon's ||x_i||^2; untested)
  kap_i := 1 - ||R_i + e_{y_i}||^2                     # softmax curvature trace at the table point
  t := 0                                               # updates done
Law:  q_i = (1 - alpha) s_i kap_i / sum_k s_k kap_k + alpha / n;   C = cumsum(q)
Each pass:
  ORDER = perm:   J = fresh uniform permutation of 1..n;  w_i = 1
  ORDER = sys_q:  compute q, C;  u ~ U[0,1);  J = ( C^{-1}((k + u) / n) )_{k = 0..n-1};  shuffle J uniformly;
                  w_i = 1 / (n q_i)   (q frozen at the start of the pass)
  ORDER = iid_q:  each batch = b i.i.d. draws from q;  q, C recomputed every round(n / (20 b)) updates;
                  w_i = 1 / (n q_i)   (current q)
  cut J into consecutive batches B = (j_1, ..., j_b); for each batch:
    1. for distinct j in B:  cur_j = r_j(W)
    2. omega = Gbar + lam W + (1/b) sum_{k=1..b} w_{j_k} (cur_{j_k} - R_{j_k}) x_{j_k}^T        # old table
    3. STEP = linear:  W <- W - lr * full(omega)
       STEP = polar:   U = polar(P half(omega))        # Gram form: U = A (A^T A)^(-1/2) computed via the K x K Gram matrix A A^T
                       W <- W - lr_0 * q^(t b / n) * half(U)
    4. for distinct j in B:  Gbar <- Gbar + (cur_j - R_j) x_j^T / n;  R_j <- cur_j;  kap_j <- 1 - ||cur_j + e_{y_j}||^2
    5. t <- t + 1

Statuses:
- Unbiased given the sampled law for iid_q (proved, one line, as T-a). Not unbiased per step for perm or sys_q (as for permutations).
- The minimizer is the fixed point if every entry is refreshed infinitely often (q_i >= alpha/n guarantees it a.s. for iid_q; sys_q visits each entry at least every 1/alpha passes in expectation).
- No rate is known. Everything about the merged corner is open until measured.
```

### Recommended protocol

Pre-register before any run: commit protocol, grids, cells, seeds and success criterion to the branch. Problem class: ridge softmax / logistic regression. F* is computed by Newton-CG with the certificate gap <= ||grad F||^2 / (2 lam) <= 1e-13. W_0 = 0. Features as distributed, never standardized (the metric's job is part of the test).

DATA. Tier 1 (must run). Multiclass:
- MNIST (60000x784, pixels/255)
- MNIST rotated by 3 Haar rotations (stress test for coordinate methods)
- USPS, letter, pendigits, satimage, sensorless, covtype (multiclass, full), digits (pixels/16)
Binary:
- a9a, w8a, covtype_bin
- K=2 tests whether the polar gain needs K > 2: there the gauge polar step is a normalized step.
Synthetic: the paper's soft-cond, soft-axis, ls-cond, ls-axis, 3 draws each, at b = 1 and 16.
All LIBSVM files are already in adam/data.
Tier 2: ijcnn1, rcv1 (sparse, for time), lam in {1e-3, 1e-5} on every Tier-1 real set.

REGULARIZATION AND BATCH SIZE, fixed a priori, all cells reported:
- lam = 1e-4 everywhere; lam in {1e-3, 1e-5} on MNIST, letter, satimage and a9a in Tier 1.
- b in {16, 128} on every real set, plus b in {8, 32, 64, 256, 512} on MNIST to map the batch-size law. The known loss regimes (MNIST b=16, digits b=4) are kept in the main table.
- Budget: 100 passes; 200 at lam = 1e-5 and for digits/USPS.

METRICS. Objective gap at 1e-3, 1e-6 and 1e-10, plus relative squared distance to W* and ||grad F|| at the same checkpoints (every 0.25 pass up to 20 passes, then every 0.5), and final test accuracy (secondary). Each in three units:
(a) passes: component gradients / n, table fill = pass 1. Set-up is converted to pass-equivalents both in flops and in measured time; dense X^T X costs about d/(2K) passes in flops, the rank-32 sketch about 0.3 pass in time on MNIST.
(b) updates.
(c) wall-clock: single-thread loop time and total time including set-up, on one idle node type, OPENBLAS_CORETYPE fixed, median of 3 timing runs. Gram-form polar and a numba-compiled O(b log n) sampler for every sampling method.

BASELINES, every one with the same budget:
- SAGA (iid, perm)
- covariance-metric SAGA, dense and rank-32 (iid, perm)
- SAGA-Muon recipe (iid, perm)
- N3's whitened table-fed Adam(0.9, 0.99)
- CS-SAGA-Muon (Euclidean)
- Schmidt et al. 2015 non-uniform SAGA in the metric, with fixed Lipschitz weights L_i = ||x_i||_M^2/2 and with their adaptive L_i
- SRG-type stored-gradient-norm law in the metric
- PROMISE SketchySAGA and SketchyKatyusha with a Nystrom Hessian sketch
- L-Katyusha in the covariance metric
- SVRN or subsampled Newton-CG
- full-batch references (L-BFGS and Newton-CG on whitened features)
- heavy-ball rank-32 covariance SAGA (one cell)
- no-table control (Mousse-type minibatch whitened polar step with momentum and the same cooldown), MNIST b=128 only
Arms under test: F1, F2, the merged corner, and F1 with the cosine cooldown.

TUNING BUDGET, identical: at most 48 configurations per method and cell.
- Stage 1: a pre-registered log grid of 24 configurations on tuning seeds 0, 1. lr ratio 2. Every other parameter spans its admissible range: q in {0.3, 0.45, 0.6, 0.75, 0.85, 0.9, 0.95, 0.98}; delta and gamma by half-decades; alpha fixed at 0.5.
- Stage 2: extend EVERY axis whose best value sits at an edge (at most 8 configurations).
- Stage 3: refine lr by 2^(+-1/4) and the other axes by half steps (at most 8).
- Stage 4: rerun the best 8 configurations on tuning seeds 0-4.
- One-parameter methods get the same count through finer grids.
- Any earlier screening is charged to its method or frozen by the pre-registration: coord's 100 configurations, free's alpha screen, matrix's rank and m.

SELECTION RULE, per method and cell:
- Among configurations that reach 1e-10 on all 5 tuning seeds within the budget, take the smallest median passes to 1e-10 (ties broken by passes to 1e-6, then by loop time).
- If none qualifies: the most tuning seeds reaching 1e-10, then the lowest median final gap, flagged "fails tuning".
- All reported targets come from that single configuration. A per-target selection at 1e-6 goes to an appendix as a sensitivity table only.
- Why: the 16-pass gap rule picked freezing cooldowns for CS-SAGA-Muon, WP-SAGA-Muon (digits, USPS, satimage) and SAGA-Rprop.

SEEDS. Tuning seeds 0-4. Reporting: 20 fresh seeds (100-119), never used before, with common random numbers across methods (same permutation and uniform streams). 3 instance draws or rotations where relevant. 3 timing runs.

STATISTICS. Per cell:
- median, range and hit count k/20
- paired per-seed comparison against the cell's strongest baseline: Wilcoxon signed-rank with Holm correction across cells
- tie if the medians differ by at most 1 pass or p > 0.05
Across cells: win/tie/loss table, and Dolan-More performance profiles in passes and in total time. Every pooled ratio is printed next to the per-cell figure.

FAILURES:
- A missed target is reported as "not reached", with the final gap.
- Divergence (NaN, or a gap above the initial gap) is counted separately.
- A cell median is printed only if at least 11/20 seeds reach the target; otherwise "not reached (k/20)" with the median final gap.
- No seed, cell or data set is dropped after the fact.
- A method that fails tuning is still reported with its flagged configuration.

SUCCESS CRITERION for calling any arm a new method with impact. All three must hold:
- median passes to 1e-10 at most 0.85x the strongest baseline in at least 2/3 of Tier-1 real-data cells;
- no Tier-1 cell above 1.10x outside a regime declared in advance;
- total wall-clock to 1e-10 at most 1.0x the strongest baseline in at least half of the cells.
Otherwise the result is reported as a regime result in passes.

### Claims allowed

All numerical, unreviewed, 5 reporting seeds and 2 tuning seeds unless stated; to be quoted with that status.

(1) "On ridge softmax regression of MNIST (lam = 1e-4, b = 128), the SAGA-Muon recipe run in a damped rank-32 feature-covariance metric with a fresh permutation per pass and a geometric cooldown (WP-SAGA-Muon) reached an objective gap of 1e-6 in 14.5 passes and of 1e-10 in 29.5 passes, against 18.0 and 34.5 for covariance-metric SAGA tuned on a finer grid with the same selection rule (19 % and 14 % fewer passes; the same medians on five further seeds)."

(2) "With a cosine-driven cooldown the same design needed 13.5 and 23.0 passes on that benchmark (25 % and 33 % fewer), but this cooldown did not reach 1e-6 in 9 of the 10 other settings tried by its designer, nor on satimage."

(3) "The pass gain of WP-SAGA-Muon also appeared on MNIST at b = 32 (14.5 against 18.5) and b = 64 (14.5 against 19.5), and on letter at b = 32 (7.5 against 9.5). At lam = 1e-3 it was one pass (9.5 against 10.5). On pendigits it was absent (9.5, equal to the permuted recipe without metric). It reversed at b = 16 on MNIST (30.5 against 19.0) and at b = 4 on digits (51.0 against 43.5 for the paper's recipe)."

(4) "No design of the panel was faster than covariance-metric SAGA in single-thread loop time to a gap of 1e-6 on MNIST: WP-SAGA-Muon 2.57 s with a Gram-form polar factor against 2.63 s (derived from measured per-update times), CS-SAGA 2.87 s against 2.07 s."

(5) "Curvature-weighted sampling of the SAGA table (half uniform, half proportional to ||x_i|| ||x_i||_M (1 - ||p_i||^2), read from the stored softmax outputs: a variant of the non-uniform SAGA of Schmidt et al., 2015) reduced the passes of covariance-metric SAGA to 1e-6 on MNIST from 19 to 17 at b = 128, from 20 to 16 at b = 32 and from 21 to 16.5 at b = 512, and to 1e-10 from 36 to 28 at b = 128. Against whitened table-fed Adam, the strongest baseline there, its gain at 1e-6 was 1 to 2.5 passes, and to 1e-10 at b = 512 it lost (37 against 35)."

(6) "On MNIST, covariance-metric SAGA is limited by the directions whose data curvature lies below lam: the predicted gap factor per pass, exp(-2 (n/b) lr lam/delta) = 0.47, is close to the measured 0.51-0.52 (derived; numerical check). Polar steps give every singular direction the same length and do not pay this factor (heuristic)."

(7) "A sign-agreement control of the step on the SAGA table mean (Rprop's rule) gave no gain over tuned baselines: 24 / 22 passes against 19 / 18 for covariance-metric SAGA on MNIST, and no convergence on rotated MNIST (gap 0.84 after 65 passes)."

(8) "A capped online skewness offset fed to Adam (SkewCap) was 45 % (b = 32) and 208 % (b = 128) worse than the best tuned baseline on Zipf-subsampled MNIST (pre-registered). Its only gain was 1 to 3.5 % in excess loss on one synthetic family of well-specified softmax regressions at b = 256."

(9) Honest positive statement: "Within the table-fed finite-sum setting of this study, the gains that survived a fair comparison come from two ingredients: the polar step in a feature-whitened metric with a permutation per pass, and curvature-weighted sampling of the table. Both are gains in passes, of 10 to 33 % on MNIST and on some LIBSVM sets. Both depend on the regime (batch size, target precision), and neither is yet a gain in time."

### Claims not allowed

- "A new state-of-the-art optimizer", "an important impact on the state of the art", "outperforms state-of-the-art finite-sum methods". PROMISE/SketchySAGA, Katyusha in the metric, SVRN and L-BFGS on whitened features were not run; the evidence is one or two data sets per regime, 5 seeds, unreviewed.
- "Faster", "speeds up" or "x % faster" without "in passes" and the target. No wall-clock gain at 1e-6 was measured for any design.
- "Robust to the batch size", or any positive statement at b <= 16 for WP-SAGA-Muon (MNIST b=16: 30.5 vs 19.0; digits b=4), or at b >= 512 for the polar variants (CS-SAGA-Muon and SAGA-Muon miss 1e-6).
- "Converges linearly" or "converges to the minimizer" for any design at its selected settings. No theorem exists. CS-SAGA-Muon reaches 1e-10 on 0/15 MNIST seeds. WP-SAGA-Muon freezes at a median final gap of 4.7e-7 on satimage (critic's log).
- "Schedule-free", "tuning-free", "nothing tuned", "automatic cooldown" as a property. SAGA-Rprop-pass's defaults came from 100 configurations screened on MNIST; the cosine cooldown fails in 9 of 10 settings and on satimage.
- "New algorithm" for any single ingredient:
  - whitened polar step (Mousse arXiv:2603.09697, FISMO arXiv:2601.21750, MND-Muon)
  - non-uniform or adaptive SAGA sampling (Schmidt et al. arXiv:1504.04406; SRG arXiv:2103.12293; the weight of Xu et al. arXiv:1607.00559)
  - multiplicative agreement-driven step control (Baydin et al. arXiv:1703.04782; SALeRA arXiv:1709.01427)
  - additive skewness correction (Johnson 1978, unverified)
- SAGA-Rprop-pass: "lowest gap on digits" (an artifact of a q grid capped at 0.85), "equals the tuned cooldown with nothing tuned", any advantage at lam = 1e-5.
- SkewCap:
  - "repairs short-memory Adam" as a contribution (a Coupled-Adam-type rule and AMSGrad(0.9, 0.95) do better on S1)
  - "-78 % against Adam with the same betas" (-32 % after a finer step)
  - "its S2 gain is explained by the bias theory" (the intercept-only variant loses)
  - any rare-token, real-data, b <= 128, b >= 1024 or anisotropic-feature claim
- CS-SAGA: a covtype gain beyond 1e-6 (16 vs 15 passes at 1e-10); any gain on the synthetic instances or on digits at lam = 1e-3; "curvature sampling" credited on covtype, where the norm-only law gives 7.5 vs 7.0.
- Anything about the merged WCS-SAGA corner (untested).
- Any claim about nonconvex models, deep networks or language models.
- Any pooled ratio without the per-cell, one-run figure next to it.
- Any of the above numbers without the status "numerical, unreviewed".
