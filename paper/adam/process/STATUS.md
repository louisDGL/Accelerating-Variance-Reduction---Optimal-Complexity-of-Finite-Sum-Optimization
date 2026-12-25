# Adam study: status

Kept current by the orchestrator. The request, the notation, the working hypotheses H1-H11 and the rules common to all
agents are in `BRIEF.md` (same folder). Branch: `adam-generalization`.

## Questions for the user

1. **Machine names in four pushed commits (found 2026-12-22, 21:10).** One result file of a prototype
   (`adam/results/proto_coord.json`) carried, in a field "host", the names of nine workstations of the cluster, in
   the four commits of this branch made between 20:35 and 20:54 that day. No login and no path are involved. The
   tip of the branch is clean since the commit of 21:16, and the cause is fixed (pseudonyms, see the Log). The four
   commits are still in the pushed history: removing them means rewriting the branch and a forced push. This is
   not done unless you ask for it.

For information: the cluster limits jobs during teaching hours; the exact hours were not given, so the study assumes
that its jobs may run from 18:45 to 07:00. Say so if the real window differs.

## State (2026-12-22, 19:50 CET)

- **Resumed on 2026-12-22 at 19:06, at the user's request, inside the user's interactive session** (no detached
  orchestrator for now: the study advances only while that session stays open). The two stops of 2026-12-21 are
  explained: the cluster limits jobs during teaching hours. Since 2026-12-22 every compute job of the study runs
  between 18:45 and 07:00 only (`adam/tools/cluster.py` enforces it). Wave 1 was launched for the third time (eleven
  agents: the ten labels of the plan below and N3, MNIST softmax with table-fed coordinatewise steps; asked to return
  before 20:45), from the partial outputs listed below. Returned so far: L1, L2, L3, L4, N1 (see "Results of wave 1"); wave 1 is complete; still running: T5, T6 (new); T1, T2, T3, T4, N2, N3 and O1 are under attack; the design panel is running. Nothing is
  reviewed by an independent agent yet; the theory notes in progress tag their own statements, and those tags are
  claims of their authors until Phase 2 has attacked them.
- **Stopped from 2026-12-21 16:40 to the evening of 2026-12-22.** Wave 1, relaunched at 16:30, was interrupted again at 16:40:46: every process of the study
  on the host machine was terminated from outside, before any agent had returned. Nothing has been relaunched. The
  files written up to 16:41 are saved as they were (unreviewed, possibly incomplete): the literature notes
  `paper/adam/notes/lit_*.md`, the notes `t4_finite_sums.tex`, `n2_screening.md`, `o1_bounded_rules.tex`, the checks
  in `adam/checks/`, `adam/experiments/n2_screen.py` and `n3_mnist.py`, and the result files in `adam/results/`
  (among them `t2_mc.json`, from a compute job that finished at 16:41; the part file `n2_part_fb.json` and the raw
  screening output `n2_screen.json` stay local, outside the repository). The bullets below
  describe the state before that interruption.

- Scaffold in place: `adam/` (`lab/`, `checks/`, `experiments/`, `results/`, `tools/cluster.py`) and `paper/adam/`
  (`notes/preamble.tex`, `process/BRIEF.md`, this file).
- One scout has run (`adam/checks/scout_meanfield_1d.py`, Monte Carlo, dimension one, unreviewed; table in `BRIEF.md`,
  Section 4): the zero of Adam's stationary mean field follows a `1/b` law whose constant goes from the sign-descent
  constant of paper I at `beta2 = 0` to `(1-beta1)(1-beta2)/(2(1-beta1 beta2))` as `beta2 -> 1`.
- Two leads were added to the brief (H9: exact one-dimensional integral for the mean field; H10: for
  `beta1 = beta2` the mean field is the derivative of a convex potential). Derived on paper, not checked.
- **Wave 1 was interrupted at 15:43** (ten agents, launched at 15:30): every process of the study on the host
  machine was terminated from outside, the orchestrator and its watchdog included. At the user's request of 16:17 the
  orchestrator was restarted at 16:23.
- **Wave 1 was relaunched at 16:30** (ten new agents, same tasks, each told to read, check and complete the partial
  files of its predecessor; asked to return before 17:50; the host job of the orchestrator ends at 18:23). The
  interrupted agents could not be continued with their context (their transcripts belong to the previous session).
- What the partial literature notes already report (unreviewed; summarized in `BRIEF.md`, end of Section 4): the
  characterization of Adam's limit as a zero of its mean field is published for `eps > 0` (Dereich and coauthors,
  2024-2026), with a non-explicit bound `O((1-beta2)/M)` on the bias; the underestimation of rare tokens by adaptive
  methods is published for RMSProp with periodic arrivals (Kar, 2026); "AdamSAGA" is published as a heuristic
  (Batardiere and Kwon, 2023); the analogy Shampoo : Muon :: Adam : Signum is published. Still not found: an explicit
  leading term of the bias, `eps = 0`, lattice noise, a structure for `beta1 = beta2`, any analysis of table-fed Adam.
- Two notes of the orchestrator, unreviewed: `paper/adam/notes/o1_bounded_rules.tex` (a bounded update rule with
  finite memory is biased for some centred noise law, or blind: three-page proof) and the lead H11 of the brief
  (rare events with random arrivals: the equilibrium probability collapses faster than in the periodic case).
- Nothing is proved by a reviewed proof and no number is reviewed yet.

## Results of wave 1 (third launch, 2026-12-22)

Status of every entry until Phase 2: **unreviewed** (the author's own tags and checks only).

- **L4, literature on the matrix family and on the finite-sum state of the art**
  (`paper/adam/notes/lit_matrix_family_sota.md`, version 3; its citations were read on rendered pages by the agent or
  by two verifier sub-agents of its own; returned 19:28).
  - A bias law with two matrix moments and memory-dependent coefficients for whitened matrix steps (H6): **not found**
    in print (queries listed in the note). Closest: a decomposition of the mean step into a "coupling" covariance term
    that an independent preconditioner removes, without any formula in noise moments and assumed away at stationary
    points (Nayak et al., arXiv:2605.20756, Thm 1 and Assumption 1); a radius bound for the one-sided whitened step
    that degenerates at the optimum (Jiang, Xiao, arXiv:2609.36600, Thm 5.1).
  - A location law for a member of the family other than sign descent: **partially published**. Adam: a limit is a
    zero of the Adam vector field (arXiv:2511.04622, Cor. 1.10); the bound `c0/M (1 - beta2 ...)` with non-explicit
    constants is Thm 1.2 of arXiv:2511.06675 (the brief attributed it to the group of papers); RMSProp with periodic
    arrivals has an explicit fixed point (Kar, arXiv:2609.37535, Thm 4); a one-dimensional Muon with a regularised
    Newton-Schulz map has a mean field of exact order `M^(-3/2)` at the minimizer when the noise is skewed
    (arXiv:2608.04607, Prop. 6.13). No explicit law in the third cumulant or in the two matrix moments was found for
    any member.
  - Muon's bias law or its two-moment structure in a newer paper: **not found** (12 new queries on 22 December, newest
    entry of 20 December). The order `M^(-3/2)` above is attributed by the agent to the regularisation of the map
    (heuristic of the agent, not checked in the proofs of that paper), so it does not contradict the `1/b` law of
    paper I.
  - What a new finite-sum method must beat, ranked by the agent: (1) SAGA with a fixed preconditioner (the covariance
    metric of the project, not yet run on MNIST; SketchySAGA of the PROMISE paper, arXiv:2309.02014), "the method most
    likely to beat" the 23 passes of SAGA-Muon on MNIST; (2) SVRN (arXiv:2206.02702; its gain factor `log2(n/p)` is
    about 3 on MNIST softmax); (3) SLBFGS; (4) L-Katyusha, Point-SAGA, Catalyst; (5) full-batch references measured by
    the agent on MNIST softmax, one run each (numerical): passes to a gap of 1e-6: L-BFGS 304, Newton-CG 239,
    subsampled Newton-CG 177, against 58 (SAGA) and 23 (SAGA-Muon) in the paper.
  - Consequence for Phase 3: no gain may be claimed before SAGA with a fixed preconditioner has been tuned on the same
    benchmark with the same budget.

- **L3, literature on self-normalized sums** (`paper/adam/notes/lit_selfnormalized.md`, version 3; returned 19:34).
  - Tools located (read on rendered pages by the agent): Götze and Hipp (1978, Thm 3.6: one correction term for a
    fixed `C^1` function of a sum, error `o(n^(-1/2))`, no Cramér condition, lattice laws allowed), Barbour (1986,
    weighted sums, explicit error), Gerlovina and Hubbard (2021: formal expansion of the mean of Student's statistic,
    `-lambda_3/(2 sqrt n)` at first order).
  - Warning for every text of the study: Bloznelis and Putter (2002) prove that a non-lattice law is SUFFICIENT for
    the one-term expansion of the distribution function; the brief wrote "if and only if".
  - No exact formula for `E[m/sqrt(v)]` was found in print; the agent's closed forms are derived. Its assessment:
    H3 (law as `beta2 -> 1`, any batch size, lattice laws included) derived by the delta method with a remainder
    `O((1-beta2)^(3/2))`; H2 (constant `C = -T/(6J)`) derived, reproduces T2's table to about 1e-8; H4 (lattice noise
    at fixed `beta2`) has no published theorem, and the proof of Proposition "field" of paper II should carry over
    (the agent's reading, not a proof).
  - Not opened: Hall 1987, Hipp 1977, Johnson 1978, the book of Bhattacharya and Rao (so its Theorem 20.1, used
    through a quotation, is unverified).
- **N1, numerics of the mean field in dimension one** (`adam/lab/meanfield.py`, `adam/checks/n1_*.py`,
  `adam/results/n1_*.json`, `paper/adam/notes/n1_numerics.md`; returned 19:35). All numerical.
  - The exact evaluator of the mean field (lead H9) agrees with brute-force enumeration at finite memory (288 cases,
    largest difference 6.4e-14) and with Monte Carlo (66 comparisons, one at 3.0 standard errors that fresh seeds did
    not reproduce, the others below 2.5).
  - H2: `G* = C kappa_3/(sigma^2 b) + O(1/b^2)`, with `C` to six digits (0.109622 at `(beta1, beta2) = (0, 0.5)`);
    a lattice law converges to the same `C` for `beta2 >= 0.5`. H3: ratio to `c E[xi^3]/(2 E[xi^2])` equal to 0.99934
    and 1.00100 on two laws at `1 - beta2 = 1e-3`. H1: the actual iteration settles at the zero of the field in the
    six settings tried.
  - Rare events (H8, H11), with `lambda = b pi` and `kappa = (1-beta2)/lambda`: the equilibrium `p_eq/pi` depends on
    `lambda` alone to within 1 percent; the first-order law is within 10 percent for `kappa <= 1` to `1.6`; the
    periodic formula of Kar gives half the first-order bias of random arrivals; `p_eq/pi` is 1/2 at `kappa` = 1.0 to
    1.5 and then collapses faster than exponentially in `1/lambda` (H11's sum is right to 10 percent in the
    logarithm for `lambda <= 0.008` to `0.04`); with `eps > 0` the collapse stops at `p_eq/pi -> eps b S_eps`.
  - Correction to the brief: `beta2 = 0` with `beta1 > 0` is not the sign of the momentum (the direction is
    `m_t/|g_t|`), so `C(beta1, 0)` is not the constant of paper I unless `beta1 = 0`, where `C = 1/6` holds.
- **L1, literature on Adam's limit points** (`paper/adam/notes/lit_adam_limit.md`, version 3, 408 lines; returned
  19:40; load-bearing statements re-read by the agent on rendered pages, the others by two helper agents).
  - H1 (a limit is a zero of the mean field): published for `eps > 0`, `beta1^2 < beta2` (arXiv:2511.06675 Thm 3.2,
    arXiv:2511.04622 Cor. 1.10); the median end is published for sign methods. Not found: the interpolation from the
    median to the mean in `beta2`.
  - H2, H3: no explicit constant, no third cumulant, no factor `c` found; only the upper bound of arXiv:2511.06675
    (Thm 1.2; Lemma 2.7 with a constant proportional to `(1-beta2) eps^(-3)`) and numerical zeros against skewness.
  - H10 (`beta1 = beta2`): no potential found; "`v >= m^2` for all sequences if and only if `beta1 = beta2`" is
    published (arXiv:2609.35392, p. 3).
  - H8: partly published (Kar, periodic arrivals). `eps`: positive in every published limit theorem.
  - O1: the bounded case and the form of unbiased rules match Hoeffding (1977), of which the agent could read only
    the abstract; rule-by-rule counterexamples with skewed two-point laws are published (Koloskova et al.
    arXiv:2305.01588 Thm 3.1; Heilman, Mohanty arXiv:2607.03519 Thm 1.5 for Adam with every `beta1, beta2, eps >= 0`;
    others in the note). The general statement was not found. **O1 must be presented as a corollary of Hoeffding's
    theorem once that paper has been read.**
  - The reading of Adam's update as a Student variable exists for zero-mean Gaussian noise (Zhang, Ziyin,
    arXiv:2105.07222).
  - Scope of novelty proposed by the agent: explicit constants, the interpolation in `beta2`, `eps -> 0`, lattice
    noise, the potential at `beta1 = beta2`, rare events with random arrivals. For the algorithm: unbiased rules are
    unbounded and of the ADOPT or SGD type, so a new streaming rule must beat ADOPT.

- **L2, literature on variance reduction inside adaptive steps** (`paper/adam/notes/lit_vr_adaptive.md`, 380 lines;
  returned 19:43; every formula, figure reading and quotation of the draft re-read on rendered pages by two helper
  agents, corrections applied).
  - A SAGA or L-SVRG estimator feeding both `m` and `v`: **published as a heuristic** (AdamSAGA, RMSpropSAGA,
    arXiv:2307.12615: constant learning rate, no `eps`, no theory); with SVRG, `eps > 0` and a rate `alpha/t`: VRADAM
    (arXiv:2210.05607), whose experiments already tune a geometric decay of the rate per epoch, without analysis.
  - Linear rates: **partially published**, only for metrics bounded below (SVRAMD arXiv:2012.13760; Sadiev et al.
    arXiv:2206.00285; OSGM-SVRG), and none improves on unscaled SVRG in its bound.
  - Constant rate and `eps = 0`: for exact gradients, a 2-cycle of amplitude proportional to the rate is published
    (Bock and Weiss); nothing for a table.
  - `v` from raw per-sample gradients: published with L-SVRG and SARAH, power 1/2 of a truncated average (Sadiev et
    al.), and with STORM-type estimators.
  - **Not found**: a SAGA table whose second moment is built from the raw per-sample gradients stored at the table
    points; any analysis of table-fed Adam (the floor of order `lr^2`, scale invariance, a linear rate under a
    geometric cooldown, the rescaled Markov chain). For H7(i) the novelty is the analysis, not the algorithm.
  - Baselines to include, by threat: AdamSAGA and RMSpropSAGA; VRADAM with its geometric schedule; Scaled L-SVRG and
    SARAH of Sadiev et al., and SAGA in the same metric; VR-RMSProp of SVRAMD; OSGM-SVRG; AdaSVRG, AdaLVR, AdaSpider;
    one STORM-type method. Not checked: about 14 sources read as abstracts only.

- **T4, finite sums inside Adam** (`paper/adam/notes/t4_finite_sums.tex`, 12 pages, builds alone;
  `adam/checks/t4_metric_constants.py`; returned 19:47). **Under attack since 19:47** (proof audit, numerical attack,
  prior art, then repair and recheck); the statuses below are the author's.
  - Proved according to the author: no free lunch in the pair (l1, l-infinity) (a frozen diagonal metric never
    improves the worst-case condition number); table-fed Adam has a unique fixed point (`eps > 0` and `eps = 0`); a
    staleness bound in that pair; sign steps fed by the table converge linearly on a geometric schedule (certificate
    33 to 238 times slower than the polar one); for Adam's direction with `eps = 0`, `beta1^2 < beta2` and bounded
    ages, a floor at most `C eta^2` at a constant rate and a linear rate under a cooldown slower than the memory of
    `v` (`C` between 1e9 and 1e16: the mechanism, not the speed); on least squares the rescaled state is a
    time-homogeneous Markov chain; the second moment read off the table converges to the empirical Fisher diagonal,
    and the frozen method is SAGA in a fixed metric.
  - Open according to the author: `beta1^2 >= beta2`, `eps > 0` near the minimizer, a lower bound on the floor, the
    stationary law, the critical cooldown; the proof with a refreshed metric is derived only.
  - Numerical (author's script, 74 s on the cluster): on the six instances of the SAGA-to-Muon paper, whose features
    are rotated, diagonal metrics gain at most a factor 1.09 in condition number, the covariance metric 7.7 to 162
    (least squares) and 2.4 to 17.5 (softmax); on an axis-aligned twin: identity 7297, covariance 45, Fisher diagonal
    at power 1/2 345, at power 1 111; the floor of constant-rate AdamSAGA is 28.6 to 43.2 `eta^2`; with
    `(0.9, 0.99)` at `n = 40` the cooled method fails for `q <= 0.78` and holds at `q = 0.82` (the condition
    `q > beta2^(n/2) = 0.818`).
  - The author's recommendation: benchmark SAGA in the table's Fisher-diagonal metric at power 1 on problems with
    unnormalized features; use table-fed Adam only with permutation orders and a slow enough cooldown; no diagonal
    design helps on rotated features.

- **N2, screening of table-fed Adam-type steps on two instances of the SAGA-to-Muon paper**
  (`adam/experiments/n2_screen.py`, `adam/results/n2_screen.json`, `paper/adam/notes/n2_screening.md`; returned
  19:50). All numerical, one instance draw per loss, medians over 10 fresh seeds; **under review since 19:52**.
  - Passes to a relative squared distance of 1e-6 (softmax b=1 / least squares b=1 / softmax b=16 / least squares
    b=16): covariance-metric SAGA 18.1 / 16.4 / 18.1 / 15.1; the SAGA-Muon recipe 27.8 / 32.8 / 21.3 / 25.3; damped
    SAGA 27.5 / 32.1 / 32.2 / 52.0; the best Adam-type step fed by the table 29.9 / 58.8 / 45.2 / 75.7 (1.08 to 3.0
    times the recipe); SAGA 50.2 / 84.0 / 69.8 / 232.5. AdamSAGA at a constant rate reaches 1e-6 on no seed.
  - **Negative result (author's conclusion): on these instances, whose features are rotated, no table-fed Adam step
    beats the methods of the paper, and covariance-metric SAGA is the fastest method of the table.**
  - H7(i): at a constant rate the error level scales as `lr^2` (within 9 to 12 percent). New: above a threshold `q*`
    of the cooldown factor per pass the error follows the schedule down to rounding error; below it the iterate
    freezes; `q*` is 0.8 to 0.95 on these instances.
  - H7(ii): with the second moment built from raw per-sample gradients the method converges linearly at a constant
    rate when `beta2 > 0`.
  - On an axis-aligned control, diagonal table steps are level with covariance-metric SAGA and need 4 to 12 times
    fewer passes than SAGA.

- **T2, first-order law of Adam's bias** (`paper/adam/notes/t2_first_order_law.tex`, compiles;
  `adam/checks/t2_constants.py`, `t2_mc.py`; returned 19:56). **Under attack since 19:57** (proof audit by the session
  model, numerical attack, prior art, then repair and recheck); the statuses below are the author's.
  - Proved according to the author: the mean field is an exact one-dimensional integral for any `eps >= 0` and any
    i.i.d. noise law (lead H9); as `beta2 -> 1` at a fixed noise law with 16 moments, `eps = 0`, `beta1 <= beta2`
    (batch size one and lattice laws included), a zero exists and every zero in a bounded window lies within
    `K (1-beta2)^2` of `c kappa_3/(2 sigma^2)`, `c = (1-beta1)(1-beta2)/(1-beta1 beta2)`; the next term (24 moments)
    involves the fourth and fifth cumulants; `eps > 0` replaces `sigma^2` by `sigma (sigma + eps)` at first order.
  - Derived: for large batches `G* = C kappa_3/(sigma^2 b) + o(1/b)`, `C = -T/(6J)` with two explicit integrals.
  - Numerical: `C` = 4.938e-4 at `(0.9, 0.999)`, 4.450e-3 at `(0.9, 0.99)`, 1.546e-2 at `(0.9, 0.95)`, 1.168e-2 at
    `(0.95, 0.95)`; relative to signum with the same `beta1`: 0.042, 0.38, 1.32, 2.05 (Adam's bias exceeds that of
    signum for the short memories). Monte Carlo with 6.7e10 samples per case: six cases within 1.6 standard errors.
  - Hypothesis H2 of the brief is refuted at `beta2 = 0` for `beta1 > 0`.
  - A lead for the algorithm (heuristic): adding the first-order offset `c kappa_3/(2 sigma^2)` to `m` divides the
    mean-field bias by 12 to 115 when the cumulants are known; untested in optimization.

- **N3, ridge softmax on MNIST with table-fed coordinatewise steps** (`adam/experiments/n3_mnist.py`,
  `adam/results/n3_mnist.json`, `paper/adam/notes/n3_mnist.md`; returned 20:01). All numerical: one dataset, one
  regularization, batch 128, medians of 5 reporting seeds; **under review since 20:02**.
  - The harness reproduces the paper's runs (SAGA 58 passes and SAGA-Muon 23 passes to a gap of 1e-6; checkpoint gaps
    equal to a relative 2.5e-12).
  - Passes to 1e-6: Adam in whitened coordinates 18; covariance-metric SAGA 19; sign and polar steps in whitened
    coordinates 19 to 20; SAGA-Muon re-tuned 21; Adam with `beta1 = beta2` between 0.5 and 0.8 in pixel coordinates
    23 (stalls near 1e-9); Adam(0.9, 0.99) 26; Adam(0.9, 0.999) 32; SAGA in a diagonal metric of the table 37 to 41;
    SAGA 58. AdamSAGA at a constant rate stays above 5e-4; the raw-second-moment variant diverges.
  - Author's verdict: **in pixel coordinates no coordinatewise design beats SAGA-Muon; in whitened coordinates
    every map lands within two passes of covariance-metric SAGA: the whitening carries the gain, not the map.** The
    whitened steps cost 2.4 times the loop time of SAGA-Muon.
  - Caveats of the author: unequal tuning budgets (covariance-metric SAGA about 170 configurations and more, the
    others 30 to 50, SAGA 10), grids of ratio 2, groups added after seeing results. Not run: permutation orders.
  - Reading of the orchestrator (to be tested by the design panel): 18 to 21 passes is the memory rate of a table
    with independent batches (a fraction `e^-1` of stale entries per pass); the methods differ little once the
    conditioning is repaired, so a real gain must come from the sampling order or from the estimator.

- **T3, Adam's law under discrete (lattice) noise** (`paper/adam/notes/t3_discrete.tex`, 10 pages, compiles;
  `adam/checks/t3_lattice.py`; returned 20:07). **Under attack since 20:07** (proof audit by the session model, numerical
  attack, prior art, then repair and recheck); the statuses below are the author's.
  - Proved according to the author (dimension one, `eps = 0`, bounded samples, lattice laws included): for
    `0 < beta2 < 1` and `beta1 < sqrt(beta2)`, every zero of the mean field satisfies
    `b G* = C(beta1, beta2) kappa_3/sigma^2 + O(log^3 b / b)` (the proof does not use Theorem codim of paper II,
    which does not apply; it reuses three of its lemmas); with a memory of `k >= 2` lags the remainder is
    `b^(-(min(k,3)-1)/2)` up to logarithms; as `beta2 -> 1` at a fixed noise law every zero is
    `c E[xi^3]/(2 E[xi^2]) + O((1-beta2)^2)`, batch size one included; for `beta1 = 0` Adam's mean field is exactly
    that of sign descent on the noise plus an independent heavy-tailed term, so the constants cannot be uniform as
    `beta2 -> 0`; an exact duality `b <-> n - b` without replacement.
  - Exact numerics (samples in {-1, 2}): at `beta2 = 0` the zero locks onto the lattice (`b G*` = 0, +1, -1 by
    residue of `b` mod 3, as in paper II); at `beta2 = 0.5` the spread between residues is 6e-11 at `b` about 30000;
    at `beta2 = 0.01` it is 3.7 percent of `C`; half of the lock-in is lost at `b beta2 = 0.35`.
  - Not proved according to the author: `beta1^2 >= beta2`, a sharp remainder, uniformity in `b` of the law as
    `beta2 -> 1`, reshuffling, `eps > 0`.

- **T1, where Adam converges** (`paper/adam/notes/t1_convergence.tex`, 13 pages, compiles;
  `adam/checks/t1_monotone.py`, `adam/results/t1_monotone.json`; returned 20:09). **Under attack since 20:09** (proof audit
  by the session model, numerical attack, prior art, then repair and recheck); the statuses below are the author's.
  - Setting: additive noise (its law does not depend on the iterate), strongly convex smooth objective, decreasing
    steps.
  - Proved according to the author: for `beta1 = beta2` and any `eps >= 0` the mean step is the derivative of a
    convex potential (the mean of a weighted Euclidean norm of the gradient history), with a unique zero, and Adam
    converges almost surely to it for every centred square-integrable noise law, lattice laws included (Theorem A);
    with additive noise the mean flow is gradient-like for any field (`eps > 0`); for `beta1^2 < beta2` and `eps > 0`
    Adam converges almost surely to the zero of the field under a sign condition (Theorem B), and to a zero when
    there are finitely many, without any condition on the field and without assuming bounded iterates (Theorem C);
    a version at `eps = 0` for noise without atoms (Theorem D); for `eps = 0` and bounded noise the field overshoots
    1 at large gradients, hence is not monotone, when `beta2 < 1/2` and `beta1 > beta2(2-beta2)/(1-beta2+beta2^2)`
    (a region that meets `beta1^2 < beta2` only for `beta2 < 0.2168`).
  - Numerical: in 13,813 cases no non-monotone field for `beta1 <= beta2` (conjecture, open); several zeros occur
    only for `beta2 <= 1e-5`, where the limit then depends on the starting point (24 of 24 seeds in one example).
  - Not proved according to the author: `eps = 0` with atoms and `beta1 != beta2`; `beta1^2 >= beta2`;
    non-additive noise; rates. The author opened no published source.

### T5, rare events (`paper/adam/notes/t5_rare_events.tex`, 10 pages) — returned 2026-12-22, superseded by the reviewed entry below

Author's statuses, not yet reviewed. Model: one logit of a rare class of frequency pi, batch size b, lambda = b pi
occurrences per batch on average, epsilon = 0 unless stated, beta1^2 < beta2; p_eq is the probability at which Adam's
mean step vanishes, and kappa = (1 - beta2)/lambda.

- Proved (author): the mean field is a push down by quiet steps minus a push up by occurrences; it depends on lambda
  only as b grows (Poisson limit, explicit bound); in the limit lambda -> 0, beta2 -> 1 at fixed kappa, random
  arrivals give p_eq/pi = (1 - kappa/2)_+ (the identity behind it is proved, the limit is derived), against
  1 - kappa/4 for periodic arrivals (Kar): the factor two is the extra second moment that an occurring step sees.
- Proved (author): collapse threshold, E v^(-1/2) finite iff P(no occurrence in a batch) < sqrt(beta2) (kappa = 2 in
  the limit); two-sided bounds in the rare regime, with ln(p_eq/pi) = (l/(2 lambda)) ln(lambda S) + ln(sqrt(1-beta2)/
  lambda) + O(1), l = ln(1/beta2): the leading order of lead H11; the closed form of H11 is too high by a factor 2.4
  to 4.3 (derived constant, confirmed numerically to about 0.1 % at beta2 = 0.95).
- Proved (author): with epsilon > 0, p_eq/pi tends to b epsilon S_eps as lambda -> 0 (a floor).
- Remedies, ranked for this problem (author): normalizing each gradient by the second moment of the past before
  averaging (the ADOPT order) is exactly unbiased (proved); AMSGrad is unbiased once its maximum freezes (derived);
  beta2 -> 1 leaves a bias (1-beta2)/(2 lambda); a second moment delayed by one step keeps a fraction beta1 of the
  bias; an offset computed from the first-order law overshoots when the class is rare; beta1 = beta2 does not help;
  centring the second moment (AdaBelief style) has no rest point when the class is rare (derived, not simulated).
- Thresholds at b = 512, epsilon = 0, in units of 1 - beta2: the class is under-predicted by 10 % when its frequency
  per batch is 2.6 to 5.0, by 50 % at 0.67 to 0.99, by 90 % at 0.31 to 0.45.
- Checks: 13 zeros of N1 reproduced to 2e-4 with an independent evaluator; 12 direct simulations within 1.8 standard
  errors.

### T6, matrix family (`paper/adam/notes/t6_matrix_family.tex`) — returned 2026-12-22, superseded by the reviewed entry below

Author's statuses, not yet reviewed. Steps L^(-1/4) M R^(-1/4) (two-sided, Shampoo type) and L^(-1/2) M (one-sided),
with exponential memories beta1 on M and beta2 on L and R: they are to Muon's polar factor what Adam is to sign
descent. m x n matrices, per-sample noise z, batch size b.

- Derived (formal): first-order law G* = -(1/(6b)) J^(-1) T[K_3] + o(1/b). Proved: the direction is bounded when
  beta1^2 < beta2; the Gaussian quantities reduce lag by lag to expectations without the momentum buffer.
- Two-moment structure (structure proved, law derived): for isotropic covariance,
  G* = (a_1 E[z |z|_F^2] + a_2 E[z z^T z])/(sigma^2 b), with a_1, a_2 explicit in three Gaussian expectations; at
  beta1 = beta2 = 0 they equal paper I's constants (proved); the 1 x 1 case reproduces T2's constant within 2e-4.
- beta2 -> 1 (derived): a_2 ~ c (p/n + q/m) with c = (1-beta1)(1-beta2)/(1-beta1 beta2): c (m+n)/(4mn) two-sided,
  c/(2n) one-sided; a_1 = O(c (1-beta2)), negative, in closed form. **Verdict on H6: true**: the two-moment
  structure of paper I persists, only E[z z^T z] survives at leading order.
- Numerical: 54 zeros of the simulated mean field (2x2, 2x3, 3x5; b = 8 and 32); largest gap to the law 3.9 % at
  b = 8, within errors after extrapolation in 1/b. One noise law only.
- Consequences (derived): one-sided on the smaller Gram matrix has the smallest bias, then two-sided, then Adam; no
  admissible exponent cancels the bias. Proved: a preconditioner that excludes the current gradient has exactly zero
  bias when beta1 = 0, and for every beta1 if the momentum is applied after the whitening; with momentum before, the
  lag only multiplies the bias by beta1.

## Reviewed results

Each entry is written after the contradiction of a note has ended: the referees' findings were adjudicated by an
editor, the note was repaired, and a last agent rechecked the repaired note. The status words are those of the
last checker. "Proved" means that the proof was read line by line by an agent that did not write it; it does not mean
that a human has read it.

### O1, bounded update rules (`paper/adam/notes/o1_bounded_rules.tex`, 7 pages) — reviewed 2026-12-22

Review: proof audit (8 findings, all valid, all repaired), prior-art search, editor, last checker.

- **Theorem o1 (proved).** A rule that depends on the last k gradients, is sublinear in each of them, and has a zero
  mean field at the minimizer for every centred noise law, is blind: it takes no step on a noiseless problem
  (Corollary blind). So a bounded rule that does move without noise is biased for some noise law.
- **Novelty: small.** For bounded measurable rules the theorem is Theorem 2A of Hoeffding (1977, Ann. Statist. 5(2),
  p. 279), and the form of the unbiased rules is his Theorem 1A; both quotes were checked on the rendered page. What
  the note adds: the extension from bounded to sublinear rules, a self-contained proof, and the reading for update
  rules ("biased or blind"). The report must present it as a corollary of Hoeffding's theorem.
- **Proposition robust (proved, added by the editor).** For a rule bounded by B and a skewed two-point noise law, the
  mean field differs from the noiseless step by at most 2Bk/(1+t): near the minimizer the mean field keeps one sign,
  so it has no zero there. The statement about the limit of the iterates is proved only for sign descent without
  momentum (through paper I's convergence theorem); for k >= 2 it is open.
- **Corollary disp (proved, added).** At fixed variance sigma^2 the displacement of the rest point is at least
  sigma (s/(1+s))^(1/2) with s = ln(1 + psi0/B)/k, for some two-point law.
- **Remark matrix (proved, added).** Truncated whitened matrix steps are bounded by sum_j w_j u_j^(-1/2) in operator
  norm, and the polar factor by 1: the theorem covers truncated Shampoo-type steps and Muon.
- **Proposition rare (proved).** A bounded rule fed with gradients that equal q > 0 with probability 1 - lambda has a
  positive mean step when (1-lambda)^k > B/(psi0 + B): the frozen-probability form of the rare-class effect.
- **Remark scope (proved).** Laws with at most 2k atoms suffice; clipping is exactly unbiased for noise inside its
  threshold; classes of laws defined by prescribed moments do not help (this last point rests on Hoeffding's
  statement).
- **Heuristic.** What happens along the iterates in the rare-class reading (probability driven to zero, epsilon
  stopping the decrease, existence of a rest point for exponential memories).
- **Refuted and removed.** (a) "An unbiased rule is unbounded in the newest gradient and linear in each argument":
  counterexample y1/(1+y0^2)^(1/2). (b) "The iterates settle only where the mean field vanishes": false for
  discontinuous rules under finitely supported noise (paper II's example with b = 3 has E sign = -1/27 and median 0,
  and sign descent converges to the minimizer).
- **Open.** A bias bound at fixed variance and third cumulant; theorems on the iterates for k >= 2 and for truncated
  Adam.
- Left as is (wording): Hoeffding's number of constraints is written k, the letter of the memory length; the
  introduction credits papers I and II with clipped steps; "grow at least linearly" should read "not sublinear".

### N2, screening on the paper's instances (`paper/adam/notes/n2_screening.md`) — reviewed 2026-12-22

Review: one referee (7 findings, all valid; 60 stored runs reproduced exactly, 1000-pass and 300-pass-tuning reruns on
the cluster), editor, last checker; the checker's remaining points were applied afterwards (rounding, wording, one
caveat resolved). All statements are numerical, on one draw per instance.

- **Negative result confirmed (numerical, high confidence).** On the paper's two rotated instances (b = 1 and 16,
  10 fresh seeds, target 1e-6) no Adam-type step fed by the SAGA table beats covariance-metric SAGA, the SAGA-Muon
  recipe (exact polar factor) or B-SAGA. The best one needs 1.07 to 2.99 times the passes of the recipe; with a
  300-pass tuning horizon on the two least-squares cells, 1.79 and 3.13 times. The Newton-Schulz recipe of the paper,
  not run in N2, is faster still, so the verdict can only get stronger.
- **AdamSAGA at a constant learning rate** (as written in arXiv:2307.12615, eq. (2), checked on the rendered page)
  stays below 1e-6 on 0 of 10 seeds in every cell of the paper's instances.
- **H7 (i) (numerical, high).** With epsilon = 0 the constant-rate error level scales as lr^2: fitted exponents
  1.87 to 2.07 (b = 1 for all pairs, b = 16 for beta2 <= 0.99). No law for beta2 = 0.999 at b = 16 within 300 passes.
- **Cooldown threshold (numerical, medium).** Above a threshold q* of the cooldown factor per pass the error follows
  the schedule down to rounding error; below it the iterate freezes. The transition is about 0.02 wide at fixed lr_0,
  moves by 0 to 0.04 when lr_0 grows fourfold, and is seed-dependent at the edge. The phenomenon is already in the
  source paper for the polar recipe ((M5), (M7)); N2 measures it for Adam-type table steps.
- **H7 (ii) (numerical, medium).** With the second moment built from raw minibatch gradients and beta2 > 0, the method
  converges linearly at a constant, small enough learning rate, with a rate proportional to lr. The "unexplained
  stall" of the first version was a horizon effect (it converges when run to 1000 passes). With beta2 = 0 nothing
  converges.
- **Axis-aligned control (numerical, medium).** Diagonal table steps are level with covariance-metric SAGA (16 % fewer
  to 32 % more passes), need 1.2 to 1.8 times fewer passes than the exact-polar recipe and 4.3 to 12.1 times fewer
  than SAGA. The gain is diagonal preconditioning on coordinate-aligned conditioning, not the Adam dynamics: the fixed
  table metric does as well.
- Limits kept in the note: 36 selections were tuned with no tuning seed reaching the target within 60 passes; B-SAGA's
  damping sits at the edge of its grid in 4 cells (recipe against B-SAGA at least squares b = 1 not settled); the
  softmax cells were not retuned with 300 passes; costs are counted in passes only.

### N3, ridge softmax regression on MNIST (`paper/adam/notes/n3_mnist.md`) — reviewed 2026-12-22

Review: one referee (8 findings: 7 valid, 1 partly; harness read line by line, six stored runs rerun on another node
and identical at all 72 checkpoints, equal-budget retuning on the cluster), editor, last checker. All statements are
numerical: one dataset, lambda = 1e-4, b = 128, passes of component gradients to an objective gap of 1e-6, medians
over 5 seeds.

- **The harness is correct (high confidence)**: estimator, table, counting of passes, polar map, gauge projection,
  Adam ratio, diagonal metrics. It reproduces the paper's numbers exactly (SAGA 58, SAGA-Muon 23).
- **Ranking, confirmed under equal local budgets** (15 configurations per method on the same grid structure,
  7 seeds): Adam(0.9, 0.99) in whitened coordinates 18; covariance-metric SAGA 19; sign and polar steps in whitened
  coordinates 19; SAGA-Muon re-tuned 21; Adam(0.7, 0.7) in pixel coordinates 23; SAGA 58. Paired by seed, whitened
  Adam is 3 passes ahead of SAGA-Muon and 1 to 2 ahead of covariance-metric SAGA. Scope: the equal-budget grids are
  centred on the configurations found by the first, unequal tuning.
- **No coordinatewise step in pixel coordinates beats SAGA-Muon** (best 23 against 21).
- **The whitening carries the gain, not the map** (heuristic reading of the numbers above): once the features are
  whitened, every map reaches 1e-6 in 17 to 20 passes.
- **In time, no whitened method beats SAGA-Muon**: loop time to 1e-6 is 1.45 times SAGA-Muon's for covariance-metric
  SAGA and 2.35 to 2.8 times for the whitened Adam, sign and polar steps (one timing each, about 15 % uncertain),
  plus 0.67 s to compute the covariance. Adam(0.7, 0.7) in pixel coordinates is the cheapest per update (0.77 of
  SAGA-Muon) and reaches 1e-6 in about 4.4 s against 5.2 s (one timing, low confidence).
- **Refuted and removed**: "Adam(beta, beta) stalls near 1e-9". The level came from the cooldown selected for 1e-6;
  with a slower cooldown the same method reaches 1.5e-12 (one seed). No floor.
- **Diagonal metrics lag** (37 to 41 passes): real, not a bug; MNIST pixels are correlated (diagonal scaling lowers
  the condition number of the covariance from 3.8e5 to 1.2e4 only). Heuristic explanation.
- AdamSAGA at constant lr = 0.002 fluctuates at 4.3e-4 to 6.2e-4 (other rates not run to 65 passes). Adam with a raw
  second moment diverges as specified (the second moment is zero on pixels absent from the first batches).
- Full-batch L-BFGS is far behind every table method (gap 6.6e-3 after 65 evaluations).

### T4, finite sums inside Adam (`paper/adam/notes/t4_finite_sums.tex`, 16 pages) — reviewed 2026-12-22

Review: proof audit (11 findings), numerical attack (7), prior art (14 verdicts, 7 citation corrections), editor,
last checker. All 25 points valid and repaired; no statement tagged proved was refuted.

- **Proved (high confidence unless stated).** Exact constants of the two losses in the pair (l1, l-infinity);
  Corollary nfl (no free lunch: mu_inf = lambda, and a frozen diagonal metric never improves the worst-case
  per-sample condition number); Proposition fixed (table-fed Adam has a single fixed state, the minimizer, for
  eps > 0 and for eps = 0); Lemma stale (staleness bound of the table estimator in l1); Lemma dir (Adam's direction is
  bounded by B and a . m/sqrt(v) >= |a| - c Delta); Theorem adam (medium: with bias corrections, eps = 0,
  beta1^2 < beta2, ages bounded at every iteration: floor of the gap <= C eta^2 at a constant rate, and a linear rate
  along a slow enough geometric cooldown from a matched start; the constants C, 1e9 to 1e16, certify the mechanism,
  not the speed); the floor bound also holds without bias corrections (AdamSAGA as printed); Proposition scale
  (rescaled Markov chain on least squares); Proposition transient; Proposition raw (a, b), and (c) for a metric
  frozen at the start with Bach's table convention.
- **Novelty: transfers of published mechanisms.** Per item: partially published (Balles et al. for the sign
  geometry; Qin et al. for sign steps with variance reduction; Reddi et al. for the bound B; Zhang et al. for the
  eps = 0 descent inequality; Auger and Hansen for the rescaled chain; Sadiev et al. for scaled variance-reduced
  methods) or folklore. Not found in print: the floor O(eta^2) and the linear rate along a cooldown for an
  epsilon-free Adam step fed by a table; the empirical Fisher diagonal read off the table entries at O(Kd) cost.
- **Conditional or derived.** "The floor is exactly proportional to eta^2 in law" needs an attracting stationary law
  (open); the convergence of the refreshed table metric is derived; the linear rate without bias corrections is
  derived.
- **Withdrawn.** The design rule "cool down slower than the memory of v" as an accuracy recipe (refuted: faster
  cooldowns end far lower); it stays as a heuristic condition to remain on the schedule forever. The explanation of
  the falls of (0.9, 0.9) by unbounded ages (refuted by permutation runs).
- **Numerical (high).** Tested diagonal metrics gain at most 1.09 on rotated features (an optimized diagonal 1.14 to
  1.22), the covariance metric 7.7 to 162 on least squares; constant-rate floors of 36 to 42 eta^2 for Adam steps and
  91 for sign steps (48 chains; momentum with a second moment lowers the floor 2.1 to 2.6 times); on the
  axis-aligned twin the table metric beats tuned SAGA by many orders of magnitude, which is the known effect of
  feature scaling: nothing algorithmic until it beats SAGA on standardized features.
- **Open.** The critical cooldown, the stationary law, beta1^2 >= beta2, eps > 0 near the minimizer, the cause of the
  falls of (0.9, 0.9).

### T2, first-order law of Adam's rest point (`paper/adam/notes/t2_first_order_law.tex`, 16 pages) — reviewed 2026-12-22

Review: proof audit (9 findings), numerical attack (4), prior art (15 verdicts, 8 corrections), editor, last checker.
All 21 points valid (one partly) and repaired; no theorem was refuted. One dimension, i.i.d. noise xi with variance
sigma^2 and third cumulant kappa_3; d = 1 - beta2; c = (1-beta1)(1-beta2)/(1-beta1 beta2).

- **Theorem 4 (proved, high; strengthened by the editor, reread by the last checker).** If E xi^16 is finite,
  eps >= 0 and beta1 <= beta2, then for d small enough the mean field has the sign of G - Ghat for every real G
  outside |G - Ghat| <= K d^2, with Ghat = c kappa_3/(2 sigma (sigma + eps)); K depends on the noise law only. So a
  zero exists and every zero is within K d^2 of Ghat. Lattice laws, atoms and batch size one are included. Limits:
  asymptotic only (the threshold on d is not explicit), informative only when K d^2 is small against the leading term.
- **Theorem 7 (proved, high).** The next term, with kappa_4 and kappa_5 and no kappa_3^2 term, remainder O(d^3)
  (E xi^24 finite, eps = 0). Checked with computer algebra by the audit.
- **Corollary 8 (proved, new in the repair).** On the diagonal beta1 = beta2 (eps = 0) the mean field is
  nondecreasing, so its zeros form an interval of length at most 2 K d^2.
- **Proposition 2 (proved).** Exact one-dimensional integral for the mean field, valid for lattice laws; the device
  (moments of a ratio through a Laplace transform) is classical, its use as an exact evaluator of Adam's field is new.
- **Large-batch law (derived, high).** G* = C kappa_3/(sigma^2 b) + o(1/b) for non-lattice laws, C = -T/(6J) in
  closed integral form. Positive skewness moves the zero to the positive side, as in paper I. The remainder is not
  controlled (note T3 claims a proof for bounded noise).
- **Constants (numerical, high; recomputed independently).** C = 4.938e-4 at (0.9, 0.999), 4.450e-3 at (0.9, 0.99),
  1.546e-2 at (0.9, 0.95), 1.168e-2 at (0.95, 0.95): 0.042, 0.38, 1.32 and 2.05 times the constant of signum with the
  same beta1. Adam is less biased than signum when beta2 >= 0.99 and more biased at beta2 = 0.95.
- **Epsilon (derived).** C(e) ~ C(0)/(1+e) with e = eps sqrt(b)/sigma; numerically (1+e) C(e)/C(0) stays in
  [1, 1.017] for beta2 >= 0.99.
- **Rare events (numerical).** p_eq/pi = 1 - C/(b pi) is accurate to 10 % when b pi >= 1.25 (1-beta2) on the ten
  settings tested; the deficit is twice that of periodic arrivals (Kar).
- **Novelty.** Not found in print: the constant C(beta1, beta2), the law kappa_3/(sigma^2 b) for Adam, the leading
  term as beta2 -> 1 with momentum, the role of eps through e. Published or classical: the bound |m|/sqrt(v) <= B
  (Reddi et al.), the skewness bias of Student's statistic for equal weights (Gerlovina and Hubbard), a remainder
  bound of order (1-beta2)^2 for RMSprop with eps = 0 (Dereich and Jentzen, arXiv:2608.30382), periodic rare arrivals
  (Kar). The explicit constants are "not found by the referee's searches", which nobody reviewed.
- **Withdrawn.** "The law gives the leading constant of the published (1-beta2)/M bound" (at fixed eps > 0 the law
  predicts the smaller order 1/(eps M^(3/2))); the rare-event threshold 0.69 (1-beta2) (valid at beta1 = 0.9 only).
- **Heuristic.** The "oracle correction" of m by the leading term divides the bias by 12 to 115 at beta2 >= 0.99 for
  one law, by 1.6 only at (0, 0.9); untested as an algorithm. A classical analogue in statistics (Johnson 1978,
  modified t test) was located but not read.
- **Open.** The joint regime b -> infinity and beta2 -> 1; beta1 > beta2; explicit K; uniqueness of the zero off the
  diagonal; whether the iterates converge to the zero (H1, note T1).

### T3, discrete noise (`paper/adam/notes/t3_discrete.tex`, 15 pages) — reviewed 2026-12-22

Review: proof audit (8 findings), numerical attack (5), prior art (5 points), editor, last checker. All 18 points
valid (one partly) and repaired; no statement tagged proved was refuted, and the last checker lowered no status. One
dimension; bounded centred noise xi, lattice laws included; eps = 0; b = batch size; C(beta1, beta2) is the constant
of note T2; d = 1 - beta2.

- **Theorem A (proved, medium; conditional on three results of paper II).** For bounded noise, eps = 0,
  0 < beta2 < 1, 0 <= beta1 < sqrt(beta2), infinite memory and b >= b0, the mean field is continuous and has the
  sign of b G - C kappa_3/sigma^2 outside a window of half-width C_A sigma log^3(eb)/b. So every zero satisfies
  b G* = C kappa_3/sigma^2 + O(log^3 b / b). Reading: signum keeps a dependence on b modulo the lattice for ever
  (paper II); Adam with any beta2 > 0 recovers the smooth law of note T2, because the lags of v smooth the lattice.
  The three results of paper II (Lemma test, Lemma ball (i), Proposition sums) are quoted with their exact
  hypotheses and were compared with the source by the audit, the editor and the last checker; nobody re-proved them.
  The whole proof (main expansion, four cases, truncation) was re-derived by the last checker.
- **Constants of Theorem A.** Not explicit. A rough count (derived, medium; beta1 = 0, beta2 <= 1/2) gives
  C_A <= C beta2^-6 and b0 <= C beta2^-9 log^5(e/beta2). They cannot be uniform as beta2 -> 0 (proved, Remark
  nonunif, from the sign theorem of paper II).
- **Proposition finite (proved, medium; conditional likewise).** With the memory truncated at k >= 2 lags, the
  window is C sigma b^-((min(k,3)-1)/2) log^(k/2)(eb).
- **Exponents (numerical, high).** With k lags the part of b G* that depends on b modulo the lattice decays like
  b^-((k-1)/2): detrended local exponents 0.503, 1.000, 1.500 and 2.498 for k = 2, 3, 4, 6 at beta2 = 0.5. About 120
  zeros were recomputed by the attack with independent evaluators. With infinite memory the spread is below 1e-10
  from b = 3000 at beta2 = 0.5.
- **Theorem B (proved, high; restated in the repair).** For bounded noise (lattice laws and batch size one
  included), eps = 0, 0 <= beta1 <= beta2 and d small enough, the mean field has the sign of G - Ghat outside a
  window C_B sqrt(E xi^2) d^2, with Ghat = c E xi^3/(2 E xi^2). Same range and same conclusion as Theorem 4 of T2
  (which needs 16 moments and allows unbounded noise and eps >= 0); Theorem B adds only that the constants depend on
  sup|xi|/sqrt(E xi^2) alone. The first version's hypothesis excluded the diagonal beta1 = beta2 (finding A1). On
  the diagonal the last checker measured (G* - Ghat)/d^2 = 0.182 at 0.9 and 0.169 at 0.95 (two-point law, b = 1).
- **Proposition dither (proved, high; wording repaired).** For beta1 = 0 and each fixed G,
  sqrt(1-beta2) phi_b(G) = E sign(G + xi_0 + tau_G W), with W an independent Student variable (2 degrees of
  freedom, divided by sqrt 2). The law of tau_G depends on G: this is not sign descent on one noise law.
- **Small beta2 (numerical, medium; samples in {-1, 2}).** The lock-in of signum is lost once b beta2 passes
  (h/(2 pi sigma))^2 = 0.114, and nothing more: the spread of b G* relative to C is still 1.1 at b beta2 = 10 and
  0.25 at 90 (beta2 <= 3e-3), and 5.9 % at b = 30000 for beta2 = 0.01. The first-order law within 10 % needs b beta2
  of order 1e2 to 1e3 when beta2 <= 0.01. For beta2 >= 0.5 the residue-dependent part is below 1e-9 of C at
  b = 30000. The earlier sentence "lattice visible if and only if b beta2 is below (h/2 pi sigma)^2" was wrong and
  is withdrawn. The effect depends on the law: for samples in {-1, 99} with probability 0.01 on 99 the attack finds
  a range of 0.8 % of the predicted value at beta2 = 0.1 and 30 % at beta2 = 0.01 (b near 30000; not recomputed).
- **beta2 = 0 (numerical, high).** At beta1 = beta2 = 0 with samples in {-1, 2}, b G* = 0, +1, -1 for
  b = 0, 1, 2 modulo 3 (the lock-in of paper II).
- **Without replacement.** Proved: the duality b G*(n,b) = -(n-b) G*(n,n-b), and the field is odd at b = n/2.
  Derived: the factor (n-2b)/n, or (n-2b)/(n-2), carries over to Adam for independent batches; the numerics at
  n = 300 cannot tell the two forms apart. The agreement 0.08822 against 0.08829 of the first version was the most
  favourable residue class and is withdrawn as evidence (finding N2).
- **Open.** Outside beta1^2 < beta2 (numerically the law holds at (0.9, 0.5) and (0.5, 0.1)); reshuffled passes
  beyond n = 2b; a statement uniform in b and 1 - beta2; eps > 0 and unbounded noise in Theorem A; dimension above
  one; Adam's dynamics (only the mean field is studied).
- **Novelty (prior-art lens; second-hand, several sources read from abstracts only).** Not found in print: a
  first-order law of Adam's rest point at eps = 0 under lattice noise with an explicit constant (the core of
  Theorem A). Published: a bound of order (1-beta2) on the zero for eps > 0, without the constant (Dereich et al.,
  arXiv:2511.06675); precedents of the smoothing lemma (Götze and Hipp 1978, Barbour 1986); the equal-weight case
  of Theorem B is the skewness bias of Student's statistic. A paper must not claim "the first O(1/b) bound under
  lattice noise".
- **Applied after the final check (by the orchestrator).** The sentence "C_A or b0 must grow at least like a power
  of 1/beta2" is now marked as an extrapolation from four values of beta2; the reason given in verdict A4 of the
  review log was corrected (the referee had accounted for the logarithmic factor; the decision stands).
- **Still unreviewed.** The proofs of the three results of paper II; the heuristic lattice equation and its 168
  comparisons (recomputed by nobody); the rough count of constants for beta1 > 0; external sources not opened.

### T1, where Adam converges (`paper/adam/notes/t1_convergence.tex`, 18 pages) — reviewed 2026-12-22

Review: proof audit (7 findings), numerical attack (2), prior art (15 verdicts, 8 corrections), editor (one more
finding of its own), last checker. All 18 points valid (one partly) and repaired; no proof was found wrong (the audit
read every proof line by line, the last checker reread Lemmas lag, noise, nm and Theorems A to D). Setting: additive
i.i.d. centred square-integrable noise whose law does not depend on the iterate; F strongly convex with a Lipschitz
gradient; nonincreasing steps with sum eta = infinity and sum eta^(1+alpha) finite; Adam without bias correction.

- **Proposition pot (proved, high).** For beta1 = beta2 = beta and eps >= 0 the mean field is the derivative of a
  convex potential, E h_eps(nu(g 1 + X)), nu being the weighted Euclidean norm of the history. The zero is unique if
  beta > 0 or eps > 0. For eps = 0 it is minus the weighted geometric median of the noise history along the diagonal
  (for beta = 0: minus the medians, as in paper I). Not found in print for beta > 0 (the literature on spatial
  medians was searched by titles only).
- **Theorem A (proved, high).** For beta1 = beta2, any eps >= 0 and any noise law (lattice laws included), Adam
  converges almost surely to the point whose gradient coordinates minimize that potential. Boundedness of the
  iterates is proved. No regularity of Adam's map near small histories is needed: the proof uses only the
  subgradient inequality, and the convention 0/0 = 0 is the zero subgradient.
- **Proposition lyap (proved, high).** With eps > 0 the mean flow has a coercive Lyapunov function, Psi o grad F,
  for any field; under the sign condition (SC) a Bregman-type function decreases strictly.
- **Theorem B (proved, high).** beta1^2 < beta2, eps > 0, (SC): almost sure convergence to the unique zero, without
  assuming bounded iterates.
- **Theorem C (proved, high).** beta1^2 < beta2, eps > 0, Lipschitz Hessian, no condition on the field: the
  iterates are bounded, the mean step tends to zero, and the iterates converge to one zero when each coordinate
  field has finitely many zeros. With an interval of zeros only the distance to the zero set is controlled. Parts
  (a)-(b) follow the argument of Bertsekas and Tsitsiklis (2000).
- **Theorem D (proved, high).** eps = 0, beta1^2 < beta2, (SC), atomless noise with concentration function at most
  K r^gamma, gamma > 1/theta - 1, steps eta_0 (t + t0)^-theta: almost sure convergence.
- **Lemma sym and Corollary sym (proved; added by the editor, proof reread by the last checker).** For
  beta1 = 0 < beta2, eps >= 0 and symmetric noise the field is odd and positive on the positive half-line, so (SC)
  holds with zero at 0 and Adam converges almost surely to the minimizer of F (eps > 0; or eps = 0 with atomless
  noise). With momentum, 0 < beta1 < sqrt(beta2), eps > 0 and bounded symmetric noise, the same follows from
  Theorem B and Prop. 4.8 of arXiv:2511.06675 (medium: that proposition's proof was not checked).
- **Proposition over (proved, high).** For eps = 0 and bounded noise (|xi| <= R),
  |phi(G) - 1 + sigma^2 D/G^2| <= 23 R^3/G^3 for G >= 6R, with D = 1/2 + c - (3/2)(1-beta2)/(1+beta2). So the mean
  step exceeds 1 for large gradients, and the field is not monotone, when beta2 < 1/2 and beta1 is above an explicit
  threshold; that region meets beta1^2 < beta2 if and only if beta2 < 0.2168. For beta1 <= beta2,
  D >= beta2/(1+beta2) > 0.
- **Several zeros (numerical, high).** Example B (samples in {-1.1, -1, 3.37917} with probabilities 0.51, 0.25,
  0.24; beta2 = 1e-6, beta1 = 0.95e-3): zeros 1.002546, 1.013304, 1.066301 (root finder; four evaluators agree to
  1e-9 on the field). With small steps the start decides the limit (24 of 24 runs each way); with large steps every
  run ends at the third zero. Example B' (found by the attack, beta2 = 1e-4, beta1 = 0.0099): three zeros, which
  persist at eps = 1e-5 and 1e-4 (inside the scope of Theorem C) and merge into one at eps = 1e-3; no dynamics run.
  Redone targeted search inside beta1^2 < beta2: three zeros in 16 of 874 draws at beta2 = 1e-6, 4 of 885 at 1e-5,
  0 of 5344 at beta2 >= 1e-4; this search misses Example B', so no upper limit on beta2 is established (the
  attack's optimizer found none at beta2 = 3e-4, 1e-3, 1e-2, 0.1). All these beta2 are far below practical values.
- **Refuted or withdrawn.** "Three zeros only for beta2 <= 1e-5" (refuted by Example B'). "Boundedness is assumed
  in the literature and proved here" (refuted: arXiv:2603.18899 Cor. 2.7, arXiv:2407.21078 Thm 1.1). "The proof of
  paper I carries over line by line" (now: its Steps 2 to 6 carry over; Step 1 and the step condition are new). The
  first targeted search (its five-lag evaluator was invalid for beta2 >= 10^-2.5, its second evaluator was off near
  atoms for beta2 <= 1e-4, and its coded criterion was narrower than the stated one).
- **Conjecture (open, medium).** For eps = 0 and beta1 <= beta2 the mean field is nondecreasing for every centred
  law with finite variance. Support: no negative increment in 8758 cases of the random search (lattice laws with
  two to four atoms, on its grid), nor in the referees' own searches (1134 cases for the audit; 960 and 2114 cases
  for the attack, lattice laws with two to four atoms; only the 960 are stored, `adam/results/t1_attack.json`, key
  `mono`). Laws with more atoms or with densities were not tested. (Corrected on 2026-12-22, 23:00: an earlier
  version of this line said "2 to 6 atoms".)
- **Novelty.** Published: almost sure convergence of Adam to a zero of its field under additive noise for eps > 0
  and bounded data, with rates (arXiv:2407.21078 Thm 1.1: quadratic loss, large batch, no boundedness assumption;
  arXiv:2511.06675 Thm 2.10: strongly convex losses, large batch, bounded iterates assumed); a priori bounds
  (arXiv:2603.18899); the sign condition for bounded symmetric noise (arXiv:2511.06675 Prop. 4.8); the bound
  |m| <= S sqrt(v); for RMSprop with eps in [0, 1], a rate in expectation up to a neighbourhood of order (1-beta)^2
  (arXiv:2608.30382); the recommendation to tie beta1 = beta2 (Orvieto and Gower, arXiv:2505.21829, and others).
  Not found in the sources read: the convex potential and the diagonal geometric median for beta > 0; almost sure
  convergence at eps = 0 (Theorem A at eps = 0, Theorem D, Corollary sym at eps = 0); convergence for every batch
  size with two-moment noise and a general F (Theorems B, C); Proposition over; the several-zero examples. So what
  is new about beta1 = beta2 is the guarantee, not the recommendation.
- **Applied after the final check (by the orchestrator).** arXiv:2608.30382 added to the prior-art section, whose
  item "every statement at eps = 0" became "the almost sure convergence statements at eps = 0"; one wording on
  the range of the several-zero examples.
- **Still unreviewed.** The remark on initialization and bias correction (derived); Theorem C at eps = 0 (derived,
  low: no written proof); the random search of 13,813 cases (not rerun; 7 of its 55 cells recomputed by the
  attack); Barakat and Bianchi, Gadat and Gavra, Défossez et al. (not opened in the review of T1; the literature note
  `lit_adam_limit.md` records readings of Barakat and Bianchi, page 8, and of Défossez et al., page 5); Theorems B and D have
  numerical checks only in the referees' reports (dynamic runs within 1 to 1.6 standard errors).

### T5, rare events (`paper/adam/notes/t5_rare_events.tex`, 17 pages) — reviewed 2026-12-22

Review: proof audit (13 findings), numerical attack (5), prior art (17 verdicts, 7 corrections), editor, last
checker. All findings valid (two partly) and repaired; none of the statements tagged proved was found wrong. Model:
one logit of a softmax, the other logits frozen; gradient g = p - K/b with K the number of occurrences of the class
in a batch of size b, independent across steps; lambda = b pi occurrences per batch; eps = 0 unless stated;
kappa = (1-beta2)/lambda; rho = p_eq/pi, where p_eq is the zero of the mean field at frozen p.

- **What it says in plain terms (numerical, high; one logit, others frozen).** Adam under-predicts a rare class by
  10 % when the class appears fewer than 2.6 to 5.0 times (1-beta2) per batch (about 5(1-beta2)), by 50 % at 0.67 to
  0.99 times (1-beta2), by 90 % at 0.31 to 0.45 times (1-beta2) (b = 512). For beta2 = 0.999 the 10 % level is a
  frequency of about 1e-5 at b = 512. Consistent with 10 C of note T2 and with the order of magnitude of
  Proposition rare of O1.
- **The iteration follows the frozen-p zero (numerical, high; added by the audit and the attack).** One logistic
  logit, b = 512: the geometric mean of p/pi equals the mean-field zero within 0.92 to 1.08 at eta = 1e-3 for 11
  settings, from rho = 0.90 down to 1.9e-7 (0.99 to 1.04 for the seven settings with rho above 0.15). Relaxation
  time near the rest point about 1/(eta sqrt(lambda)). The arithmetic time average of p is above the zero by a factor
  1.00 to 1.5 for eta/lambda <= 0.5.
- **Lemma DU, Proposition poisson (proved, high).** phi = D - U with explicit ranges; Poisson limit at fixed lambda
  with an explicit error; corrections proportional to 1/b within 1.3 % for b >= 8 (numerical).
- **Scaling law (identity proved and known; limit derived, medium).** E(1+V)^(-1/2) = (1 - kappa/2) E V^(-1/2) for
  Poisson shot noise (a consequence of the perpetuity equation of the Dickman law: published), hence in the limit
  lambda -> 0, beta2 -> 1 at fixed kappa, rho = (1 - kappa/2)_+ for random arrivals, against 1 - kappa/4 + ... for
  the periodic arrivals of Kar (arXiv:2609.37535). The limit is approached slowly near kappa = 2 (error of order
  lambda^(1/kappa - 1/2), heuristic): nothing collapses at kappa = 2 for usable beta2 (rho = 0.12 to 0.18 there).
  For renewal arrivals with gap T (derived, high): rho = (kappa/2)/(E e^(kappa T/2) - 1); to first order
  1 - rho ~ (kappa/4)(1 + CV_T^2), which needs an exponential moment of T (hypothesis added by the last checker).
  The factor two between random and periodic arrivals is the inspection paradox.
- **Integrability threshold (proved, high).** E v^(-1/2) is finite at p = 0 if and only if P(K = 0) < sqrt(beta2).
- **Theorem rare and Lemma exist (proved, high).** Below the threshold, for lambda small a zero exists and every zero
  satisfies explicit two-sided bounds: ln rho = (l/(2 lambda_P)) ln(lambda S) + ln(sqrt(1-beta2)/lambda) + O(1),
  with l = ln(1/beta2), lambda_P = -ln P(K=0), for beta1 < sqrt(beta2): the class probability collapses faster
  than any power of lambda. The constant (derived, high; Poisson counts): confirmed to about 1e-4 by extrapolation
  at four new pairs by the attack; slow to reach at small beta2 (example (0.3, 0.1)). Uniqueness of the zero: open.
- **Epsilon (proved, high).** rho -> b eps S_eps as lambda -> 0 for eps > 0: a floor; its relevance is heuristic.
- **All logits trained (Proposition softmax: derived, high; numerical).** The rest point solves phi_i(p_i) = c for
  every class with sum p_i = 1. On a 249-class design (b = 16), c = 0.047 and the geometric means match within
  0.7 %: classes that the one-logit table puts 23 % below their frequency end 7 % above it, and classes beyond the
  threshold sit 3.2 times higher than the table. So the one-logit tables are the case c = 0 and do not describe a
  trained softmax unless the biased classes carry negligible mass. This supports (heuristic, not reproduced) the
  positive bias that Kar reports. One design only; no Zipf vocabulary.
- **Remedies (frozen-p formulas proved; iteration numerical).** Dividing each gradient by a second moment that does
  not contain it (the order of ADOPT, arXiv:2411.02853) is exactly unbiased at frozen p, and the delayed
  denominator m_t/sqrt(v_{t-1}) keeps a fraction beta1 of the bias (Proposition delayed, proved). In the iteration
  these rest points are reached only for eta << lambda rho: the ADOPT order over-predicts by about 0.5 eta/lambda in
  ln p and has excursions to p of order one for eta >= lambda (time average of p about 0.12 at eta = lambda,
  lambda = 0.01). AMSGrad is SGD with step eta/sqrt(running maximum of v): unbiased from a start near pi, and still
  18 times too high (ln(p/pi) = +2.9, a factor 17.6; corrected on 2026-12-22, 23:00, from "15") after 3e6 steps from p0 = 0.5. An eps-free centred second moment is worse than Adam; AdaBelief
  as published gives p/pi = 0.82 in one setting. An offset from the first-order law removes the bias in the
  frequent regime and overshoots in the rare one. **No remedy wins in every respect.** The first version's ranking
  (ADOPT order first) holds only as eta/lambda -> 0; Coupled Adam and SGD on the bias (both in Kar) are not analysed.
- **Novelty (prior-art lens; Kar read on rendered pages 3-5 and 7).** Published: periodic arrivals in closed form,
  the rule of thumb kappa > 1, the collapse for kappa >= 2 seen numerically, the remedies beta2 up, batch up,
  AMSGrad (Kar); random rare events and the wrong-signed step (Reddi et al.); the decorrelation idea (ADOPT,
  AdaShift); the Dickman identity; the inspection paradox. Not found in print: the super-exponential law of the rare
  regime with two-sided bounds and its constant; the exact criterion P(K=0) < sqrt(beta2); the scaling function
  (1 - kappa/2)_+ for random arrivals as a statement about Adam (its limit passage is derived, not proved); the eps
  floor b eps S_eps; the exact mean field of the delayed denominator; the softmax condition phi_i = c; the
  thresholds for random arrivals.
- **Applied after the final check (by the orchestrator).** Seven points of wording or rounding listed by the last
  checker (see the note's review log).
- **Still unreviewed.** The editor's additions were read by the last checker only (Lemma exist, the renewal
  scaling function, the clumped-count remark, Proposition softmax); the iteration was simulated at one batch size
  and at most three settings per rule; no weight decay, schedule, bias correction or shared parameters.

### T6, matrix family (`paper/adam/notes/t6_matrix_family.tex`, 14 pages) — reviewed 2026-12-22

Review: proof audit (9 findings), numerical attack (2), prior art (11 verdicts, 7 corrections), editor, last
checker. All findings valid (two partly) and repaired; no formula and no number of the first version failed beyond
its error bar. Setting: matrices m x n; per-sample noise z, batch size b; step D = L^(-p) M R^(-q) with M the
momentum buffer and L, R the exponential averages of g g^T and g^T g (pseudo-inverse powers); (p, q) = (1/4, 1/4)
is the two-sided rule "S" (Shampoo type), (1/2, 0) the one-sided rule "O"; G* is the zero of the mean field at a
frozen gradient; c = (1-beta1)(1-beta2)/(1-beta1 beta2).

- **What it says in plain terms (derived).** Whitened matrix steps with memory settle at a point displaced from the
  minimizer by a term of order 1/b which is a combination of two third moments of the noise, E[z |z|^2] and
  E[z z^T z]: the two-moment structure of paper I persists with memory. As beta2 -> 1 only E[z z^T z] survives, with
  coefficient c (p/n + q/m); E[z |z|^2] returns at relative order 1 - beta2 with a negative coefficient. Hypothesis
  H6 is true for isotropic covariance.
- **Proved (high).** Lemma bound: ||D||_op <= kappa^(1/2), kappa = sum_k w_k^2/u_k
  = (1-beta1)^2/((1-beta2)(1-beta1^2/beta2)), for p + q = 1/2 and beta1^2 < beta2 (now with the sharp constant;
  published for this family by Li, Dong and Lin, arXiv:2601.07326: nothing in it is new; largest ratio found in 2e4
  sequences 0.999995). Proposition red: the momentum buffer drops out of the Gaussian quantities lag by lag.
  Theorem two (a): the structure with two tensors for isotropic covariance and m, n >= 2 (the invariant-theory step
  is paper I's; checked by brute force and by exact quadrature); (c): at beta1 = beta2 = 0 the constants are paper
  I's divided by 6, exactly, with the same sign convention; (d): for m = n = 1 the formula is identically note T2's
  constant C(beta1, beta2) (was "numerical agreement", now proved by a Laplace transform). Proposition lag: a
  preconditioner built from past gradients only has exactly zero bias when beta1 = 0, and for every beta1 when the
  momentum is applied after the whitening, under an integrability hypothesis that fails in identified cases
  (beta2 = 0 for square matrices whose law has a density near the singular matrices; bounded discrete noise at small
  beta2). The mechanism is published (AdaShift, ADOPT, cross-fitting for Shampoo by Nayak et al., stochastic Newton
  methods); the proposition is not claimed as new.
- **Derived (formal: the Edgeworth remainder over infinitely many lags is not controlled).** First-order law
  G* = -(1/(6b)) J^(-1) T[K_3] + o(1/b); explicit coefficients a_1, a_2 in three Gaussian expectations; limit
  beta2 -> 1 with second-order coefficients (every coefficient reproduced to 1e-13 by the audit's exact Gaussian
  computation, which is outside the repository, and to 1.7e-13 by the note's own check); at fixed batch size,
  G* = c (p/n + q/m) E[z z^T z]/(sigma^2 b) + O(c (1-beta2)), the remainder being additive with a constant that
  depends on the noise law.
- **Numerical.** 54 simulated zeros for one law with a density (2x2, 2x3, 3x5; b = 8 and 32): gap to the first-order
  law at most 3.9 +- 0.3 % at b = 8 and 2.6 +- 2.6 % at b = 32. For a lattice law (attack referee) the law holds for
  2x2 and 2x3 at beta2 in {0.5, 0.9, 0.99}, with a finite-batch gap up to +6.2 +- 0.7 % at b = 8; for a rank-one
  two-point law (audit) the gap is 4 to 11 % at b = 8 and 1 to 2.4 % at b = 32. So "at most 3.9 % at b = 8" is a
  statement about one law. At b = 1 and beta2 = 0.99 the simulated zero lies 1 to 18 % of the leading term below
  it, depending on the law (remainder about 1 to 18 times 1 - beta2 over three discrete laws).
- **Restricted or withdrawn.** (1) "The one-sided rule on the side of the smaller Gram matrix minimizes the bias"
  holds for isotropic covariance only: in an anisotropic 2x4 example the larger side has 41 % less bias (formula
  ratio 0.593, simulated 0.586 +- 0.004, where the isotropic rule says 2). (2) "The bias goes from Muon's at
  beta2 = 0" is false for beta1 > 0 (the step at beta2 = 0 is then not the polar step) and is removed. (3) The
  factors against Muon with momentum 0.9 (the two-sided rule has 1.36 to 1.48 times its bias at (0.9, 0.9), and 3.5
  to 3.9 times less at (0.9, 0.99)) hold for laws with E[z |z|^2] = E[z z^T z]; over three 2x2 laws they range from
  0.95 to 3.58 and from 1.41 to 5.66: neither rule dominates. The comparison is between rest points and does not
  depend on the step size. (4) The remark "matrix form of H10" was inexact and is removed.
- **Rankings (derived; isotropic covariance and laws with equal moments only).** Bias (O) < (S) < Adam for m < n; no
  nonnegative exponent pair cancels the bias; p = q = 1/2 doubles the coefficient of (S). The novelty referee notes
  that the published empirical preference for two-sided rules and exponent 1/2 goes the other way: the first-order
  bias does not explain those rankings.
- **Lag (derived, simulated).** With the momentum applied before a lagged whitening the bias is multiplied by beta1
  (simulated 0.895 to 0.898 for beta1 = 0.9). Roots refreshed every f steps: factor (1 - beta1^f)/(f (1 - beta1))
  (heuristic).
- **Prior art (novelty referee, formulas read on rendered pages).** Not found in print: a law in terms of the third
  cumulant for where Shampoo-type or one-sided whitened steps with memory settle (first-order law, two-moment
  structure with memory, second-order coefficients). Published: the bound (Li, Dong, Lin); the leading term as a
  delta-method effect (mean shift of the multivariate t statistic, Wakaki, Yanagihara and Fujikoshi 2002, Thm A.2;
  its scalar case is the skewness bias of Student's statistic); the order (1-beta2)^2 of the excess loss for RMSprop
  (Dereich and Jentzen, arXiv:2608.30382); the lag mechanism. What is specific to the note in the leading term: the
  constant c (p/n + q/m) and the fact that only E[z z^T z] survives.
- **Algorithm suggestions (heuristic, tested on no training problem).** Whiten with the previous preconditioner and
  average afterwards (ADOPT's order with a matrix preconditioner: no bias, but an unbounded direction); take
  1 - beta2 much smaller than 1 - beta1; choose the side to whiten from the general-covariance formula on measured
  moments.
- **Applied after the final check (by the orchestrator).** Five points of wording or scope listed by the last
  checker (see the note's review log).
- **Still unreviewed or open.** The Edgeworth remainder, the uniqueness of the zero and the convergence of the
  iteration; a closed form for non-isotropic covariance; the rows of the simulation table share random numbers and
  were not rerun with independent seeds; the audit's exact check is not reproducible from the repository; sources
  never opened: the Loewner-Heinz inequality (needed only for exponent pairs other than the three main ones), Kano
  (1995), the full text of Fujikoshi (1997).

## Design panel (Phase 3a) — returned 2026-12-22, 21:42

Ten agents: four designers, each with a prototype measured against the strongest baselines; one critic per design,
who reran it; two judges. Every number below is **numerical, unreviewed beyond its critic, in passes, on development
data** (MNIST ridge softmax of the SAGA-to-Muon paper, lam = 1e-4, start at 0, target: objective gap 1e-6; medians
over 5 seeds) unless stated. The four critics' verdicts are all "narrow". Both judges: no design deserves to be
called a new algorithm with an important impact on the state of the art.

| Design | What it is | Verdict of its critic |
|---|---|---|
| matrix: WP-SAGA-Muon (`design_matrix.md`) | Polar step in a damped rank-32 feature-covariance metric, fed by a SAGA table, one fresh permutation per pass, geometric or cosine-driven cooldown | Narrow. 14.5 passes (geometric) and 13.5 (cosine-driven) against 18.0 for covariance-metric SAGA tuned on a finer grid, at b = 128: 19 % and 25 % fewer; reproduced on seeds 10-14 and 20-24. Holds at b = 32 and 64, on letter (7.5 against 9.5) and satimage (16.0 against 18.5, but it freezes at 4.7e-7). Loses at b = 16 (30.5 against 19.0), on digits at b = 4 (51.0 against 43.5) and on USPS; ties the permuted SAGA-Muon recipe on pendigits (9.5). Loop time: a tie (2.57 s against 2.63 s). The cosine-driven cooldown fails in 9 of the designer's 10 other settings. The step form is published (Mousse, arXiv:2603.09697; FISMO, arXiv:2601.21750). |
| free: CS-SAGA (`design_free.md`) | Curvature-weighted sampling of the table (half uniform, half proportional to a closed-form weight read from the stored softmax outputs), covariance metric, constant step | Narrow. 16 to 17 passes against 18 to 21 at b = 32, 128, 512; 28 to 29 against 34 to 36 to a gap of 1e-10. No gain on digits at lam = 1e-3 nor on the synthetic instances; a transient gain on a covtype subsample. Loop time behind (2.87 s against 2.07 s). The scheme is the non-uniform SAGA of Schmidt et al. (arXiv:1504.04406) with the weight of Xu et al. (arXiv:1607.00559). Its polar variant (15 passes) is dropped: at its selected cooldown 0 of 15 seeds reach 1e-10. |
| coord: SAGA-Rprop-pass (`design_coord.md`) | Rprop's sign-agreement rule on the table mean | Negative. Parity with a tuned cooldown on MNIST in the pixel basis only (24 / 22 passes), 5 passes behind covariance-metric SAGA, no convergence with rotated features (gap 0.84 after 65 passes). |
| stream: SkewCap (`design_stream.md`) | A capped skewness offset fed to Adam, derived from the study's first-order law | Negative. Its pre-registered test failed: 45 % (b = 32) and 208 % (b = 128) worse than the best tuned baseline on Zipf-subsampled MNIST. |

- **Finalists (both judges agree).** F1 = WP-SAGA-Muon with the geometric cooldown (rank 32); F2 = CS-SAGA with a
  constant step in the same rank-32 metric. Both are table methods in a feature-covariance metric, not Adam-type
  steps: the two designs derived from the Adam theory are the negative ones.
- **Merged design (untested when proposed).** One algorithm with two switches, step in {linear, polar} and order in
  {permutation, curvature-weighted draws, curvature-weighted systematic order or half permutation and half
  curvature draws}; the finalists and the strongest baselines are its corners. It enters the benchmark only through
  a gate on development data (next step).
- **What the judges allow to be said.** On dense ridge softmax at batch sizes of at least 32, two modifications of
  table methods in the feature-covariance metric each cut the passes to 1e-6 by about 10 to 25 % (one judge: 10 to
  33 %) against tuned covariance-metric SAGA on the datasets above; neither is a gain in time; every ingredient is
  published. Not allowed: "new algorithm with an important impact", "faster" without "in passes", "needs no
  tuning", "robust to the batch size", any rate or convergence theorem, "the Adam theory led to the algorithm".
- **Forecast of one judge.** Neither finalist is likely to meet the registered criteria in seconds or the cap of
  1.25 on the worst dataset.
- **Integrity finding.** Designers and critics ran seven of the sixteen datasets registered as held-out before they
  knew of the protocol (a9a; usps; letter, pendigits, satimage; covtype and a subsample of covtype_bin). See the
  amendments of `paper/adam/process/BENCH_PROTOCOL.md`.
- **Orchestrator's scouts (one seed, unreviewed), stage 5.** A weakly damped curvature (Newton-type) metric read in
  the table with leverage-score sampling diverges at steps of 0.0625 and above for dampings 1e-4 and 3e-4 (0.125 and
  above for 1e-3); its best cells reach only 2.6e-6 to 3.1e-6 after 20 passes; with uniform sampling it is worse.
  This lead is closed: negative.

## Plan

Each phase is one or two waves of agents (at most about ten at a time), followed by a commit. A result enters the
report only after a second agent, briefed to refute it, has failed to do so; its status (proved, derived, numerical,
heuristic, open, refuted) is recorded here.

**Phase 1: state of the art, formalization, first numerics (wave 1, ten agents).**

| Label | Task | Output |
|---|---|---|
| L1 | Literature: where Adam, RMSProp and sign-type steps with memory converge; bias and limit points; non-convergence and conditions on `beta2`; decorrelation fixes (delayed or independent second moment); stationary analyses; Adam as sign descent with variance adaptation; heavy-tailed class imbalance. Verdict on the novelty of H1-H3, H8. | `paper/adam/notes/lit_adam_limit.md` |
| L2 | Literature: variance reduction inside adaptive, sign and normalized steps (SVRG/SAGA with Adam or AdaGrad, momentum-based variance reduction, preconditioned SVRG/SAGA), linear rates, geometric step decay. Verdict on the novelty of H7 and of table-based Adam variants. | `paper/adam/notes/lit_vr_adaptive.md` |
| L3 | Literature: Edgeworth and Cornish-Fisher expansions for self-normalized sums and Student's statistic, lattice summands, expansions of smooth functionals without Cramér's condition, weighted sums. Tools for H2-H4, with exact statements. | `paper/adam/notes/lit_selfnormalized.md` |
| L4 | Literature: Muon, Shampoo, SOAP and whitening as one family; theory of Muon near optima published since the papers; the strongest published methods for strongly convex finite sums (what a new algorithm must beat, and on which benchmarks). | `paper/adam/notes/lit_matrix_family_sota.md` |
| T1 | Theory (session model): H1 and H5. Statement and proof that Adam with fixed `beta1, beta2` and decreasing steps converges to the zero of its mean field; monotonicity of the scalar mean field (prove it or find a counterexample); the chain `(m, v)`; `eps >= 0`. | `paper/adam/notes/t1_convergence.tex` |
| T2 | Theory: H2 and H3. The constant `C(beta1, beta2)` as an explicit Gaussian functional, its expansion as `beta2 -> 1` with a remainder, its limit at `beta2 = 0` (consistency with `b_eff` of paper I), a table of values; the law in `1 - beta2` at any batch size. | `paper/adam/notes/t2_first_order_law.tex` |
| T3 | Theory (session model): H4. Discrete noise: for `beta2` in `(0,1)` the `1/b` law for bounded lattice noise, with rates; failure at `beta2 = 0`; the crossover in `b beta2`. | `paper/adam/notes/t3_discrete.tex` |
| T4 | Theory: H7 and the transfer of the SAGA-to-Muon paper. Which statements hold for sign and Adam steps (no-free-lunch theorem, mirror-descent theorem, fixed point with a table, staleness bound, linear rate with bounded ages, scale-invariant Markov chain with `(m, v)`), with proofs, and what fails. | `paper/adam/notes/t4_finite_sums.tex` |
| N1 | Numerics: an accurate solver of the stationary mean field in dimension one (simulation with common random numbers; exact enumeration for lattice noise and short memories); tests of H2, H3, H4, H8 on the cluster. | `adam/lab/meanfield.py`, `adam/checks/`, `adam/results/` |
| N2 | Numerics: SAGA and L-SVRG estimators inside Adam-type steps on the instances of the SAGA-to-Muon paper (reusing `muon/lab`): table feeding `m` and `v`, `v` from raw gradients, frozen table-based diagonal metric, cooldown against constant steps; baselines SAGA, the SAGA-Muon recipe, Adam, the sign control. First screening on the cluster. | `adam/lab/vradam.py`, `adam/experiments/`, `adam/results/` |
| N3 | Numerics (added at the second launch): MNIST ridge softmax of the SAGA-to-Muon paper (same objective, `b = 128`, passes to a gap of 1e-6) with table-fed coordinatewise steps (sign, Adam with the table in `m` and `v`, raw `v`), against SAGA and the SAGA-Muon recipe, same tuning budget. | `adam/experiments/n3_mnist.py`, `adam/results/n3_mnist_*.json`, `paper/adam/notes/n3_mnist.md` |

**Phase 2: contradiction (wave 2).** One refuter per theory note (numerical attack and audit of the proof), one
novelty verifier per result claimed new (opens the sources, looks for closer prior art), one reviewer per numerics
script (bugs, statistics, fairness of comparisons). Notes are corrected or their claims downgraded.

**Phase 3: the algorithm (waves 3 and 4).** A panel of three independent designs (from the bias law: a normalization
whose mean field has no bias; from the finite-sum recipe: table, scale-invariant steps, schedule or automatic length;
from the matrix family H6: whitened matrix steps with memory), two judges, implementation, then a fair benchmark on
the cluster (protocol of Section 2.3 of the SAGA-to-Muon paper: same tuning budget for every method, tuning seeds
separate from confirmation seeds, step grids of ratio `2^(1/4)`; the paper's instances and MNIST softmax), and an
adversarial review of the protocol. A negative outcome is reported as such.

**Phase 4: the report.** `paper/adam/report_adam.tex` in the style of `paper/paper_saga_to_muon.tex`: overview first,
findings with status tags and hypotheses, limitations, where each number comes from; figures drawn by scripts of
`adam/experiments/`; two reviewers of the text against its sources and one verifier; final message for the user.

## Next step

1. Collect the last agents of wave 1 (T1, T3, N3) and the two explorations (T5, T6); launch the contradiction of
   each note as it returns (same pipeline as for T2, T4, N2, O1: independent referees, an editor who adjudicates and
   repairs the note, a final checker). Record the final status of every statement in a section "Reviewed results".
2. Phase 3a is finished (section "Design panel" above). Phase 3b, in order: (i) the harness and the published
   methods (running, `adam/bench/`); (ii) the amendments of the protocol, written before any candidate touches a
   held-out dataset; (iii) the two finalists and the merged design as plugins of the harness, with a gate on
   development data only; the frozen form is recorded as an amendment; (iv) the full benchmark on the cluster in
   the night window; (v) its adversarial review.
3. Phase 4: the report (state at 23:33 on 2026-12-22). Written and verified: the five findings sections on the
   mathematics (`sec_f1` to `sec_f5` with their appendix parts). Being written: the Methodology section and the
   process appendix. To write after the benchmark: the section on the algorithm (`sec_f6`), the introduction, the
   discussion, the abstract, the title. Then an assembly pass, with an independent check of every change:
   - the per-section limit of 2.5 pages made the verifiers leave out or move text; in the assembled report these
     are restored where a hypothesis or a scope is concerned: "a general strongly convex F with coupled
     coordinates" and the hypotheses of the published Theorem 2.10 in `sec_f1`; the gloss of "mean flow" in the
     caption of its figure; the cuts listed by the verifiers of `sec_f2` (Theorem B and the without-replacement
     sentence moved to the appendix, the sentence on Theorem "sign" of paper II, three numbers of the appendix),
     of `sec_f4` (its item F18) and of `sec_f5` (the displacement statement moved to the appendix, the Link
     paragraph); originals of `sec_f2` are under the verifier's scratch folder only;
   - notation of `sec_f5` against the common notation (phi_i for the table points, C and C+-, M and L); letters
     reused in `sec_f4` (n, q, K), defined locally;
   - the heading "Link with the three papers" of `sec_f3` (it discusses paper I and note O1 only), and the eleven
     settings of its iteration check, whose figures are recorded in this file only (no note, no stored file);
   - figures: fonts below 8 pt in `fig_f2`, heights between 1.3 and 2.2 in;
   - bibliography: the six keys cited by several sections now have one merged entry (`refs_00shared.bib`).

## Compute jobs

Submitted by the agents through `adam/tools/cluster.py` (job names `adam-<name>`; cap of the helper: 26 nodes; none
may run outside 18:45-07:00). At 19:30 on 2026-12-22: six jobs running (five of N3, one of T1).

## Log

- 2026-12-21 15:30. Scaffold, brief, plan; scout script saved. Orchestrator launched in a detached session.
- 2026-12-21 15:30. Wave 1 launched (L1-L4, T1-T4, N1, N2). Leads H9 and H10 added to the brief.
- 2026-12-21 15:43. Interrupted (all processes of the study terminated from outside); partial outputs saved.
- 2026-12-21 16:23. Orchestrator restarted at the user's request. 16:30: wave 1 relaunched on the partial files; prior art and lead H11 added to the brief.
- 2026-12-21 16:40. Interrupted a second time; outputs saved; nothing relaunched.
- 2026-12-22 19:06. Resumed in the interactive session (the cluster limits jobs during teaching hours: compute between 18:45 and 07:00 only). Wave 1 launched for the third time (eleven agents).
- 2026-12-22 19:28. L4 returned.
- 2026-12-22 19:34-19:40. L3, N1, L1 returned.
- 2026-12-22 19:38. Launched: T5 (theory of rare events with random arrivals, H8 and H11) and T6 (bias law of whitened matrix steps with memory, H6); contradiction of note O1 (proof audit and prior art, then repair and recheck).
- 2026-12-22 19:43. L2 returned: the four literature notes are in.
- 2026-12-22 19:47. T4 returned; contradiction of T4 launched (five agents).
- 2026-12-22 19:50. N2 returned (negative for table-fed Adam on rotated features); its review is launched.
- 2026-12-22 19:56. T2 returned; its contradiction is launched (five agents).
- 2026-12-22 19:57. Design panel launched (Phase 3a: four designers, four critics, two judges).
- 2026-12-22 20:01. N3 returned (MNIST); its review is launched.
- 2026-12-22 20:07. T3 returned (discrete noise); its contradiction is launched (five agents).
- 2026-12-22 20:09. T1 returned (convergence): wave 1 is complete. Contradiction of T1 launched (five agents).
- 2026-12-22 20:15. Contradiction of O1 ended: theorem proved, but for bounded rules it is Hoeffding (1977, Thm 2A); two false sentences removed; four statements added by the editor and checked. Public datasets for the benchmark fetched by `adam/tools/get_data.py` (13 LIBSVM sets, kept out of the repository).
- 2026-12-22 20:21. Review of N2 ended: negative verdict on table-fed Adam steps confirmed on the paper's instances; the "unexplained stall" was a horizon effect; ratios and scopes corrected.
- 2026-12-22 20:28. T5 returned (rare events with random arrivals: exact scaling law 1 - kappa/2, collapse threshold, remedies). Its contradiction is launched (five agents).
- 2026-12-22 20:35. Review of N3 ended: harness correct, ranking confirmed under equal local budgets (whitened Adam 18, covariance-metric SAGA 19, SAGA-Muon 21, SAGA 58); no whitened method beats SAGA-Muon in time; the "stall near 1e-9" was the cooldown.
- 2026-12-22 20:38. T6 returned (bias law of whitened matrix steps with memory; H6 true according to the author). Its contradiction is launched (five agents).
- 2026-12-22 20:48. Contradiction of T4 ended: nothing proved was refuted; the cooldown design rule is withdrawn; novelty rescoped to transfers of published mechanisms (two items not found in print).
- 2026-12-22 20:51. Contradiction of T2 ended: no theorem refuted; Theorem 4 strengthened (eps >= 0, whole line) and a monotonicity corollary added on the diagonal; the constant C and the law in kappa_3/(sigma^2 b) were not found in print; two claims withdrawn.
- 2026-12-22 20:54. Benchmark protocol written and committed before the design panel returns (`paper/adam/process/BENCH_PROTOCOL.md`): 16 held-out datasets (13 dense, 3 sparse text sets added to `adam/tools/get_data.py`), relative gap targets, costs in passes and seconds, equal tuning budgets, a default track, the list of published methods to beat, and what counts as a win.
- 2026-12-22 20:57. Phase 3b part 1 launched (workflow of 7 agents): one harness `adam/bench/` derived from the reviewed MNIST script, the published baselines implemented from their sources (SAG with line search, loopless SVRG and Katyusha, SVRG-BB, covariance-metric SAGA, AdamSAGA, the scaled method of Sadiev et al., SketchySAGA of the PROMISE suite, L-BFGS, Newton-CG, scikit-learn), then two independent checkers.
- 2026-12-22 20:57. Orchestrator's scout on MNIST (`adam/experiments/scout_order_metric.py`, one seed, unreviewed): a fresh permutation per pass does not help covariance-metric SAGA at a constant step (21 passes against 20) and saves 2 to 3 passes of 21 to 23 for the cooled normalized steps (SAGA-Muon recipe 18 against 21, table-fed Adam 21 against 23); a fixed cyclic order fails with the unbiased SAGA estimator; the covariance metric with a small damping is much worse than with delta = 1.6 because the softmax curvature weights p(1-p) are small and uneven at the solution (class means 0.006 to 0.025).
- 2026-12-22 21:11. Contradiction of T3 ended: no statement tagged proved was refuted; Theorem A (first-order law of Adam's rest point under lattice noise, eps = 0) stands, conditional on three results of paper II, and its core was not found in print; Theorem B restated for beta1 <= beta2; three over-statements on the visibility of the lattice and on sampling without replacement withdrawn.
- 2026-12-22 21:18. Contradiction of T1 ended: no proof found wrong (Proposition pot, Theorems A to D); a lemma and a corollary added for symmetric noise; the scope of the several-zero examples corrected (an example at beta2 = 1e-4 found by the attack; first targeted search invalid and redone); prior art rescoped (convergence for eps > 0 and bounded data is published; the potential at beta1 = beta2 and the eps = 0 convergence theorems were not found in print).
- 2026-12-22 21:18. Machine names: one result file committed in four earlier commits of this branch carried workstation names in a field "host". Since this commit every such field holds a pseudonym (`adam/tools/hostlabel.py`), the commit script checks every machine name known to the scheduler, and the harness and the prototype write pseudonyms. The earlier commits are unchanged (rewriting them needs a forced push, which is the user's decision).
- 2026-12-22 21:29. Contradiction of T5 ended: no proved statement wrong; the rare-regime law, the threshold and the scaling function stand; the remedies are rescoped (the unbiased order of ADOPT needs a step small against the class frequency; AMSGrad is slow from a far start); with all logits trained the rest point solves phi_i = c, which lifts every class (the one-logit tables are the case c = 0).
- 2026-12-22 21:29. Orchestrator's scout, stage 4 (MNIST, one seed, 20 passes, unreviewed; stage 2 did not finish within its time limit and is replaced by this lighter stage): a curvature metric read in the table (class blocks p(1-p) x x^T on 6000 samples, rebuilt at every pass) reaches 1e-6 in 18 passes with independent batches and 16 with a permutation per pass, against 20 for the covariance metric, and only at the largest damping and the smallest step of the grid (tau = 1e-2, step 0.0625); with tau = 1e-3 every step stalls or diverges; one shared block for all classes gives 20. So the exact curvature is not the lever on this problem: the noise in the weak directions is. The designs of the panel (low-rank metric, curvature sampling) go another way.
- 2026-12-22 21:34. Phase 4 part 1 launched (workflow of 8 agents): the findings sections of the final report whose notes are reviewed (convergence, first-order law and discrete noise, rare classes, finite sums), one author and one independent verifier per section. Scaffold of the report: `paper/adam/report_adam.tex`, `paper/adam/report/` (preamble, authors' guide, build script). The sections on matrix steps, on the algorithm and its benchmark, the introduction and the discussion come after the corresponding results.
- 2026-12-22 21:42. Design panel returned (ten agents): four designs, all judged "narrow" or negative by their critics; two finalists, both table methods in a feature-covariance metric (a polar step with a permutation per pass, 14.5 passes against 18.0 on MNIST; curvature-weighted sampling, 16 to 17 against 18 to 21); no gain in time; every ingredient published; the two designs derived from the Adam theory are negative. Seven of the sixteen held-out datasets were run during the design.
- 2026-12-22 21:46. Orchestrator's scout, stage 5 (27 runs, one seed, unreviewed): a weakly damped curvature metric with leverage-score sampling diverges or stays above 2.6e-6 after 20 passes on MNIST. Lead closed.
- 2026-12-22 21:55. Contradiction of T6 ended: no formula and no number refuted; the bound is published (credited); the rule "whiten on the side of the smaller Gram matrix" holds for isotropic covariance only (reversed in an anisotropic example); the comparison with Muon depends on the noise law; the zero-bias property of a lagged preconditioner is a published mechanism. All nine notes are now reviewed.
- 2026-12-22 22:05. Amendment 1 of the benchmark protocol, written before any candidate touches a held-out dataset: the seven datasets seen during the design are reported apart; four untouched datasets added (connect4, protein, seismic, codrna), headline on the 13 untouched datasets and on the 16 registered ones; roles and two denominators (published methods; published methods and study baselines); six baselines added at the judges' request; ten reporting seeds; conventions for failures; a charge for projections of the data; order of the runs under a nearly full cluster (2 usable nodes at 21:55, the others being loaded by other users). The judges' verbatim outputs are in `paper/adam/notes/panel_judges.md`.
- 2026-12-22 22:02. Phase 3b part 2 launched (workflow of 5 agents): the two finalists and the merged design as one engine of the harness with its method files, an independent audit of the engine, then the gate on development data (MNIST at b = 128 and 32, digits at b = 16); in parallel three more baselines from their sources (non-uniform SAGA, whitened table-fed Adam, Katyusha in the covariance metric) and their check.
- 2026-12-22 22:20. Phase 4: the findings section on whitened matrix steps (T6) is being written and verified (2 agents). Orchestrator's tool `adam/bench/drive.py` (plan of a stage, reference values, tuning of a list of methods inside one job); reference values of Stage A submitted.
- 2026-12-22 22:30. Launched (2 agents): the analysis tool of the benchmark, `adam/bench/headline.py`, written before any result exists (tables, the two denominators, the conventions for failures, the win criteria one by one, performance profiles), with constructed test cases and an independent checker. Reference values: Stage A done (11 new, all three targets reportable on every dataset); Stages B and C submitted.
- 2026-12-22 22:17. Reference values of Stage B: 12 of 13 certified for the three targets; sensorless at lam = 1e-2/n is not (L-BFGS stopped at its 2500 iterations and the Newton stage after two steps, gradient norm 2.5e-4, no reportable target): the reference solver must be strengthened for this cell before Stage B, or the cell is reported as excluded, as Section 3 of the protocol provides.

- 2026-12-22 22:47. Reference solver: the stop rule of the Newton stage ("two steps that do not halve the gradient norm") fired in the damped phase of sensorless at lam = 1e-2/n; it now also requires that the objective no longer decreases (`core.reference`, dated comment). After the change the cell is certified (certificate 2.2e-24, gradient norm 8.6e-16, 723 s), so all 26 cells of Stages A and B have a reference with the three targets reportable; references already certified are untouched. Stage C: 10 of 14 certified so far (covtype with seven classes still running).
- 2026-12-22 22:47. First cells of Stage A, for the two baselines validated against the reviewed MNIST script (SAGA and the SAGA-Muon recipe of paper S), ten reporting seeds, b = 128, lam = 1/n, scaled features; median passes to a relative gap of 1e-6, tuned track (hits out of 10): mushrooms 59.5 (10) against 18.5 (10); phishing 46.0 (10) against 32.0 (10); codrna 14.5 (10) against 12.0 (10); ijcnn1 10.0 (10) against 10.5 (10); shuttle: neither reaches 1e-6 within the 100 passes (1e-3 after 85.5 against 28.5 passes). These are two baselines among seventeen published ones; no candidate has touched a held-out dataset. The driver (`drive.py work`) works end to end.
- 2026-12-22 22:55. Benchmark build ended (seven agents). Checker of the sources: the 18 published methods were read against their sources on rendered pages, no wrong estimator and no uncharged gradient; three corrections (the line search of SAG was charged a full gradient per trial instead of a forward pass; the cooldown box of table-fed Adam was not the common one; one citation); SketchySAGA reproduces three of four figures of its paper in the paper's setting, and its published defaults fail on scaled a9a (to be stated next to the tables). Checker "smoke" (attack on the harness with 25 methods on phishing, pendigits, a9a, rcv1): counts, batch streams, seeds, timing accounting and the MNIST reproduction hold, no method goes below a reference value; five gaps left for a decision (a run that touches a target and leaves it counts as reaching it; the stall rule of tuning runs cuts noisy methods; a selected value can stay at an edge after the one extension; method files changed during runs; the registered benchmark costs 300 to 440 core-hours). Records: `paper/adam/notes/bench_check_sources.md`, `paper/adam/notes/bench_check_smoke.md`.
- 2026-12-22 22:55. Audit of the candidates' engine by an independent agent: no bug; an independent dense implementation of the specification agrees with the engine at every update (3.6e-15 on digits for the ten method files and 14 ablations, 2.0e-14 on MNIST); unbiasedness of the weighted estimators exact by enumeration; no repository file edited. Points left for the freeze: the search boxes of the engine's linear methods and of the covariance-metric SAGA differ; the permuted recipe was declared dense-only although it runs on sparse data.
- 2026-12-22 23:00. Orchestrator's decisions before the freeze, all in favour of the methods to beat (harness README, Section 12): the covariance-metric SAGA is tuned in two boxes (`cov_saga_box2`); loopless Katyusha is also run with its strong-convexity constant tuned (`lkatyusha_mu`); the permuted recipe runs on sparse data. The driver now records the SHA-256 of the code behind every cell (`drive.py stale` lists cells produced by another version) and splits the heavy datasets into parallel jobs. Raw result files are no longer versioned one by one: `adam/bench/bundle.py` packs them into one compressed file per dataset (`adam/results/bench_bundles/`), after a check for machine names.
- 2026-12-22 23:00. Analysis tool `adam/bench/headline.py` delivered with its checker's corrections (18 self-test cases; 29 constructed cases of the checker, with nine lenient paths closed: inconsistent roles, missing targets, seeds other than 10 to 19, rounding at a threshold, timing files in the wrong folder). Two stale timing files (written before Amendment 1) deleted at the checker's request. Twelve clarifications of the protocol are proposed; they go into Amendment 2.
- 2026-12-22 23:00. Report: the sections on convergence, on the first-order law and discrete noise, on rare classes and on finite sums are written and verified (four authors, four independent verifiers: 115 findings, about 100 corrections applied by the verifiers; each section builds alone, 2.5 pages plus 2 pages of appendix). Left for the assembly: five bibliography keys that differ between sections, terms defined in one section and used in another, figure fonts. Corrections made here after the verifiers' remarks: the support of the conjecture of T1 (laws with two to four atoms, 960 stored cases of the attack), the reading status of three sources, the AMSGrad factor of T5 (18, not 15), and one line in the review log of note T1 (the final checker did read the proof of the symmetric-noise lemma).
- 2026-12-22 23:00. Stage A, published methods: 128 of 235 cells done on ten seeds (mushrooms, phishing, codrna, shuttle, ijcnn1, seismic complete for 18 methods; protein, w8a, connect4, sensorless, rcv1 running; realsim, news20 and the MNIST control not started). No candidate, arm or engine-based method has been run by the driver.
- 2026-12-22 23:24. One more fairness decision, again in favour of the methods to beat (harness README, Section 12): the checker of the added baselines pointed out that the SVRG family is charged two gradients per sample and per update, although an implementation that stores the residuals of its reference point (n K numbers, the memory of the SAGA table) pays one. Three variants with stored residuals were added (`lsvrg_sr`, `lkatyusha_sr` as published methods, `lkatyusha_cov_sr` as study baseline); on digits their iterates equal those of the parent methods over the first 300 updates to 9e-16 in relative terms, and they make 561 updates where the parents make 336 for the same number of gradients. These three files, `cov_saga_box2` and `lkatyusha_mu` are mine: they are on the list of files to be read by a second agent in the review of the benchmark.
- 2026-12-22 23:24. Traceability: the stamps of the driver are now one file per cell (method file, engine, `core.py`, `run.py` by SHA-256), written only when the job ended normally with unchanged code; 160 stamps of the first format were converted. Ten pilot cells of 22:16 (SAGA and the SAGA-Muon recipe on mushrooms, phishing, codrna, shuttle, ijcnn1) had no stamp and predate an edit of the docstring of `saga.py`: they were set aside and rerun through the driver, on other nodes: the ten reruns select the same step sizes and give the same passes for each of the ten seeds; every stored number other than a time agrees (the only differences are the tuning scores, which the first format stored with four digits, and fields added since). Stage A, published methods (22 with the five added ones): 13 datasets and the MNIST control, 48 cells left at 23:23 (the stored-residual variants on six datasets, MNIST, news20); news20 goes last. Still no candidate, arm or engine-based method on a held-out dataset.
- 2026-12-22 23:28. Report: the section on whitened matrix steps (Finding 4) is written and verified (24 findings of the independent verifier, 18 corrected by them: six cases and not twelve at beta2 = 0.5, a sentence on non-isotropic covariance that contradicted a proposition, five hypotheses restored; two more corrected by the orchestrator: "nonnegative exponents" and the double status of the factors against Muon). Left for the assembly: the bibliography script must merge the reading notes of keys shared by several sections (it keeps the first file's entry). The five findings sections on the mathematics are now written and verified; the Methodology section and the process appendix are being written (one author, one independent verifier).
- 2026-12-22 23:39. Cluster: from about 23:28 no idle node was unloaded any more (about 150 workstations that Slurm reports idle carry programs of other users started outside Slurm, load 2 to 9 each; none is mine: checked on three nodes). The helper `adam/tools/cluster.py` now falls back, when no unloaded node exists, on an idle node that keeps the cores of the job plus two and its memory plus 8 GB free beyond its present load; the job still runs under `nice -n 19`, one job of mine per node, and I keep about ten jobs at a time. Consequence for the benchmark: the passes are unaffected; the seconds of the protocol (A2.9) need quiet nodes and will be measured only on unloaded nodes, or reported as not measured.
- 2026-12-22 23:39. Stage A, a finding on my own variants: on rcv1, realsim and MNIST loopless Katyusha is better with the published constant mu = lam than with mu tuned (28.9 against 53.1 median passes on rcv1; the 4 x 3 grid of a two-parameter method also resolves L more coarsely), so `lkatyusha_mu` and `lkatyusha_sr` are behind the published form there, and the stored-residual form was missing at mu = lam. Added before the freeze: `lkatyusha_sr1` (stored residuals, mu = lam, one tuned parameter; on digits its iterates equal the published form's over 300 updates to 9.3e-16). It is being run on the Stage A datasets. Three independent readers are examining the files I wrote myself (the fairness variants, the driver, the bundling tool) and the citations of two study baselines.
- 2026-12-22 23:56. Development gate returned (workflow of 5 agents, 1.2 M tokens; record `paper/adam/notes/finalists_gate.md`, raw files bundled in `adam/results/bench_bundles/gate.json.gz`; numerical, development data: MNIST and digits; not yet reviewed by another agent). By the rules written at 22:02 before its runs: the stratified sampler replaces the permutation in the polar form (10.0, 9.0, 11.0 median passes to 1e-6 on MNIST b = 128, MNIST b = 32, digits b = 16, against 13.0, 13.0, 28.0; both targets on ten seeds of ten) and the independent draws in the linear form (13.0, 13.0, 24.5 against 16.0, 15.5, 31.0); multiplier 10 of the damping rule kept; law `curv_x2` for the linear form (one checkpoint apart from the two others); primary candidate = `wcs_polar_strat`, secondary = `wcs_linear_strat`. I recomputed the deciding figures from the stored files with my own script: they agree. Caveats the gate found, all carried into Amendment 2: in a fourth cell it added (digits at b = 128, fewer features than the batch size) the polar form reaches 1e-6 (17.0 passes) but never 1e-9 at its selected configuration, and with that cell in the rule the linear form would be primary; re-tuned on MNIST in another box the primary also loses 1e-9; the strongest method to beat on these cells is a study baseline (`cov32_srg`: 15.0, 15.0, 25.0); a second tuning moves a median by up to one pass on MNIST and five on digits; the stratified sampler costs seconds per update. My decision: the rule stays as written before the numbers (the registered headline is at 1e-6); the secondary runs everywhere and is printed next to the primary, outside the headline.
- 2026-12-22 23:58. **Amendment 2 of the benchmark protocol appended** (`paper/adam/process/BENCH_PROTOCOL.md`, A2.0 to A2.12; A2.12 added at 00:07): the primary candidate and the four arms, their constants, boxes and default rules, the gate's rules word for word with the deciding numbers and the caveats, the tuning already spent on development data, the list of the 36 method files with roles and SHA-256 (23 published, 8 study baselines, 1 candidate, 4 arms), the decisions taken in favour of the methods to beat, the conventions of the headline, the rule for seconds. Order of events: 23:55:30 freeze edits of four method files (role of `wcs_polar_strat` = candidate; `wcs_linear_strat` with law `curv_x2`, `wp_saga_muon`, `cs_saga` = arms), verified to sit on the gate's final versions; 23:58 amendment appended; then this commit; only then the first job of a candidate on a held-out dataset. No file of an engine method was written under `adam/results/` in between.
- 2026-12-22 23:58. Independent reading of the five method files I wrote myself (`paper/adam/notes/bench_check_variants.md`, agent of workflow `adam-bench-own-files-review`; two other readers, of the citations and of the driver, still at work). Passed: the three stored-residual files compute their parents' iteration (largest relative difference 5.4e-16 on digits, 0 on MNIST), the two box files are bit-identical to their parents at equal constants, every gradient is charged. Findings and what I did: (V1) the box of `mu_mult` leaves out the published constant where it is best: `lkatyusha_sr1` added (23:36) and the false sentence corrected in the README; (V2, V3) SVRG-type loops stop when a refresh no longer fits (runs end at 99.0 to 100 passes) and their checkpoint can be one pass late: disclosed in A2.5, not changed; (V4) four files carry the role published without being printed forms: kept, disclosed, it only raises the bar; (V5) the amendment did not exist yet: written; (V6) stamps did not cover parent files: fixed, next line; (V7 to V10) minor, recorded in the reader's note.
- 2026-12-23 00:09. Driver `adam/bench/drive.py` corrected after V6: a stamp now holds the SHA-256 of the method files that a method file loads (`dep:` keys, found by parsing imports and file names; map printed by `freeze`); 139 earlier stamps completed by `backfill` after checking per cell that the loaded files were last modified before the cell began (0 refused); a cell without a stamp no longer counts as done, so six MNIST cells are rerun (three written by their builders before the driver existed, three during whose run `run.py` changed at 23:33); the earlier `run.py` (two inactive diagnostic lines fewer) is declared equivalent in the tool, so `stale` lists 6 cells instead of 276. New tool `adam/bench/gate_bundle.py` (bundle of the gate's 71 raw files). Hash of `drive.py` now in A2.12.
- 2026-12-23 00:09. Cluster: four of my jobs submitted within seconds at 23:49 had each received the same single candidate node and were queued on it one behind the other (the last would have started at 07:02); cancelled before starting and resubmitted elsewhere; `adam/tools/cluster.py` now treats the candidate nodes of my pending jobs as taken. Unloaded idle nodes are back (31 at 00:06). Stage A, published methods: complete for the 12 smaller held-out datasets, rcv1 and realsim (23 methods); MNIST control: `sketchysaga_ssn` reaches 1e-6 in 14.0 median passes (ten seeds of ten), the best published method there (covariance-metric SAGA 18.5); news20 running (slow: two methods per job).
- 2026-12-23 00:10. Amendment 2 committed and pushed (commit `6f3078d`, 00:09). First jobs of the candidate and of its four arms on held-out data submitted at 00:10:09, after that commit (Stage A: mushrooms, phishing, codrna, shuttle, ijcnn1, protein; one job per dataset, five methods each, the study baselines in separate jobs afterwards so that the candidate is never the method left out when a job runs short of time).
- 2026-12-23 00:20. The two other independent readers of my own files returned (workflow `adam-bench-own-files-review`, 3 agents, 0.67 M tokens; records `paper/adam/notes/bench_check_citations.md` and `bench_check_driver.md`). Citations: every arXiv number, author list and year is right, the Katyusha and SVRG formulas restated by the variants are the printed ones, the two study baselines do what their docstrings say (law, mixture, unbiased weights by exact enumeration, charges). Two findings of substance, both handled against the candidate: (F4) the analysis tool kept scikit-learn out of every denominator although the protocol registers it among the methods to beat and marks only its time comparison as indicative; (F2) `cov32_nus` takes Euclidean Lipschitz weights where the judges asked for those of the metric. Eight statements of provenance corrected in the README (Section 12b), the frozen files being left as they are. Driver: of five holes in the rule that decides which cells count, two were already closed at 00:05 (verified by the reader); three stay open (a stamp is not tied to its result; the content of a result is not checked; the driver ignores a redirected output folder). No stored held-out cell is wrong as far as the reader checked (hashes, back-filled stamps, reference values, every stamped version committed).
- 2026-12-23 00:18. `adam/bench/methods/cov32_nus_m2.py` added (study baseline: `cov32_nus` with the Lipschitz weights in the metric; checked equal to the engine's override on digits, same gap after 12 passes) AFTER the candidate's first held-out results, at the reader's request; it only enters the denominators with study baselines. First effect: on shuttle it reaches 1e-6 in 28.5 median passes where the best published method needs 75.0.
- 2026-12-23 00:21. Launched (4 agents, workflow `adam-bench-tools-hardening`): (1) a maintainer closes the open findings on `drive.py` and `bundle.py` (stamp tied to the result by a hash of its canonical JSON, content checks, refusal of a redirected output, reference value compared, track in claims), then an independent checker; (2) a maintainer makes scikit-learn's `sag` and `saga` methods to beat in passes (ten seeds, exact epochs to target on every dataset of Stages A and B, two additional denominators in `headline.py`, which will also count a cell only if the driver verifies it), then an independent checker who also reads `cov32_nus_m2.py`.
- 2026-12-23 00:25. **Amendment 3 of the protocol appended**, after the first held-out results of the candidate and stated as such: scikit-learn counted in passes in two additional denominators (a claim needs the thresholds against all four); `cov32_nus_m2`; what counts as a stored cell; the corrected statements of provenance; one cell of the gate whose default track is ignored. Every change goes against the candidate or changes no number.
- 2026-12-23 00:25. Stage A, first picture (numerical, ten seeds, lam = 1/n, b = 128, median passes to a relative gap of 1e-6; provisional until every cell is verified by the hardened driver and the timings exist). Candidate `wcs_polar_strat` against the best published method: mushrooms 8.5 against 18.5; phishing 19.0 against 17.0; codrna 12.0 against 4.5; shuttle 86.5 against 75.0; ijcnn1 10.0 against 5.5; seismic 16.0 against 10.0; connect4 10.5 against 10.0; protein and w8a: the candidate does not reach 1e-6 on any seed where a published method does on 7 and 6 seeds of ten (47.0 and 98.5 passes); sensorless: nothing reaches; MNIST (development control) 10.0 against 14.0. The registered claim of an improvement over the state of the art (no dataset above 1.25, geometric mean below 0.80) therefore FAILS at Stage A: the candidate is clearly ahead on one held-out dataset of ten dense ones, level within 15 % on three, behind on the others, and is not applicable to the three sparse ones. The secondary form (`wcs_linear_strat`) and the arm `cs_saga` are closer to the best methods on the low-dimensional datasets (codrna 9.0 and 5.5, ijcnn1 7.5 and 6.0) and behind on mushrooms (31.0, 34.5): no form dominates. Stage B (lam = 1e-2/n) started at 00:17: mushrooms and phishing complete (36 methods each in six minutes).
- 2026-12-23 08:57. **The foreground session ended during the night, at about 00:35** (no stop of mine; the two workflows then running stopped with it and left no result: the verification of the Methodology section, whose verifier had edited `sec_method.tex` and `app_process.tex` until 00:27, and the hardening of the benchmark tools with scikit-learn as a method to beat, whose two maintainers had installed nothing). The cluster jobs already submitted ran to their end by themselves; nothing was submitted after 00:33 and no job ran after the night window. State found at 08:57 (`drive.py plan`, `stale`): Stage A (lam = 1/n) complete for 12 of the 13 held-out datasets and for MNIST, 37 methods (22 on the sparse datasets); news20 has 4 of 22 cells: three methods given a whole job each (`adam`, `saga_muon`, `nus_saga`) did not finish their tuning in 89 to 99 minutes on sixteen cores, so news20 cannot be completed within two-hour jobs with the registered tuning and its cells will be reported as not run unless a later night allows it. Stage B (lam = 1e-2/n) complete for 9 of the 10 dense held-out datasets; connect4 has 13 of 37 cells, rcv1 8 of 21, realsim and news20 none. Timings: 5 of the 10 dense datasets at lam = 1/n (mushrooms, phishing, codrna, shuttle, ijcnn1; a timing job takes one to eight minutes). No stale cell (one stamp written by a job started before the driver's change was completed by `backfill`). The Methodology section still compiles after the interrupted verification; its verification has to be redone. New tool `adam/bench/timing_jobs.py` (submits the timing jobs and records the load of the node of each).
- 2026-12-23 09:15. Driver hardened by the orchestrator (README Section 13): a cell counts only if its stamp holds the hash of its result, its content names its cell with ten seeds, no override and the stall rule, and its reference value is the stored one; `backfill` completed all 807 stamps (none refused); stage A 453 and stage B 354 cells as before; `stale` lists nothing. Not yet read by an independent agent. bundle.py findings B1-B7 still open.
- 2026-12-23 09:24. **Second round opened at the user's request** (message of about 09:10: adapt the method until it is better on most of the datasets of the stage A table; use a workflow). Protocol Amendment 4 written before any second-round method exists: the registered verdict of `wcs_polar_strat` stands; the 13 held-out datasets and MNIST become development data; "better on a dataset" and "most" (8 of 14) are fixed; a claim beyond these datasets needs fresh datasets. Development in private copies (`adam/tools/dev_copy.sh`), no cluster job by day.
- 2026-12-23 09:28. Workflow `adam-second-round` launched (run `wf_95c66084-a3b`, 9 agents, asked for by the user): Diagnose (`diag_losses`, `diag_winners` with the exact-Newton reference of A4.6, `diag_literature`; return by 10:55), Design (`design_curvature`, `design_stepform`, `design_adam`, `design_sparse`; return by 15:15), Attack (`attack_rules`, `attack_robust`; return by 16:50). Each agent works in a private copy of the harness, at most 10 local processes in all, no cluster job. Notes: `paper/adam/notes/v2_<agent>.md`; code: `adam/dev2/<agent>/`. The figures to beat: `paper/adam/notes/v2_targets.md`. Commits `ec693e9` (driver) and `b134ba6` (Amendment 4) precede it.
- 2026-12-23 09:33. Three single agents run next to the workflow: the independent verifier of the methodology section (launched 09:00), the implementer of the scikit-learn denominators of Amendment 3 in `sklearn_ref.py` and `headline.py` (code and tests by day, the long runs tonight), and an independent checker of the hardened driver (record to come: `paper/adam/notes/bench_check_driver_fix.md`). Protocol A4.7 (fresh datasets fixed by a rule: skin_nonskin, svmguide1, madelon, gisette, poker, dna, segment, webspam) committed at `17f2019`. `bundle.py`: findings B3, B5, B7 closed (`96c43de`).
- 2026-12-23 11:00. **The foreground session ended at 09:39** (no stop of mine), eleven minutes after the launch of the second-round workflow, and took with it the workflow and the three single agents: no diagnosis, design or attack result exists (the notes `v2_diag_losses.md` and `v2_diag_literature.md` are empty outlines); the scikit-learn work had written nothing; the independent check of the hardened driver left no record; the verifier of the Methodology section had edited `app_process.tex` until 09:38 (wording shortened in the caption of the table, in three rows, in H7 and H9 and in the two last paragraphs), and these edits are unverified and the file was not rebuilt since. At the time the workflow allowed about ten local processes by day: this is too much for a shared workstation in the daytime, and heavy development runs belong in the night window of the cluster. Session resumed at 10:55; at 11:00 **the user asked to interrupt all computations**: nothing was running then (no local process, no cluster job, no agent), nothing was relaunched, and nothing will be until the user says to resume. State of the stored benchmark unchanged since 08:57.
- 2026-12-23 19:26. **Session resumed at about 19:10 at the user's request, with two instructions.** (1) Computations run only at the allowed times (nights 18:00 to 08:00, weekends, public holidays, closure days 25 Dec to 3 Jan), on the cluster and locally: new `adam/tools/compute_window.py` (calendar with a self-test of 18 cases), `adam/tools/calc.sh` (wrapper of every local computation), and `adam/tools/cluster.py` now takes its window from the calendar and gives every job a Slurm deadline ten minutes before the allowed time ends. Nothing was computed between 09:39 and 19:20. (2) The second-round method must be Adam with a changed recurrence, and the feedback loop is the comparison with the stored stage A table: **Amendment 5** (A5.1 the Adam-type family with its two honesty requirements, A5.2 the scoring tool `adam/tools/dev_score.py`, A5.3 the count of an exact Newton method, A5.4 the calendar), written before any second-round method exists. Starting points by the count of A4.3: `table_adam` 0 of 14, `wcs_polar_strat` 2 of 14. Private copies of the harness now live on the shared file system so that their driver can submit development jobs (`adam/tools/dev_copy.sh`).
- 2026-12-23 19:34. Workflow `adam-second-round-design` launched at 19:36 (run `wf_c8fb8c42-fcd`, 6 agents, asked for by the user for this goal; a first launch at 19:33 was stopped after two minutes to lower the local load, another person computing on this machine tonight). Four designers of Adam-type methods, one hypothesis each on Adam's recurrences: `design_adam_diag` (diagonal second moment: what feeds the two moments, schedules, sampling law), `design_adam_matrix` (matrix second moment, note T6), `design_adam_curv` (second moment fed by the model-label curvature, exponent, clipped step), `design_adam_sparse` (sparse data); return by 23:45. Two diagnosis agents next to them: `diag_winners` (why each winner wins, exact Newton by A5.3) and `diag_oracle` (how far each metric, step form and sampling law can go); return by 22:15. Each agent has one local process and a private copy of the harness whose driver submits development sweeps (jobs `adam-dev-<agent>-...`, at most 6 per agent, cap of the account 26); the objective of every designer is the count printed by `adam/tools/dev_score.py`. Next to the workflow, one independent checker of the hardened driver and of the calendar tools (record to come: `paper/adam/notes/bench_check_driver_fix.md`). Not relaunched tonight: the scikit-learn denominators (code and runs from 24 Dec, 18:00) and the verification of the Methodology section (24 Dec by day: it needs no computation).
- 2026-12-23 20:23. Independent check of the hardened driver, of the bundle tool and of the calendar tools returned (one agent, 355 k tokens, record `paper/adam/notes/bench_check_driver_fix.md`). **Calendar:** its own implementation agrees with `compute_window.py` on every one of 192,900 minutes over 134 days (both changes of clock of 2027, Easter, Ascension, holidays on weekends, 24 Dec to 12 Jan). **Four errors in the tools around it, all corrected at once and re-tested with the checker's cases** (after its record was written): a limit of 0 minutes meant no limit in `calc.sh` and in `cluster.py` (now refused); `calc.sh` sent one signal only (now a kill thirty seconds later; a detached child is still not covered, said in its header); the Slurm deadline was read in the time zone of the caller (now forced to the time of Paris, and computed after the wait for a free slot); without time-zone data the calendar fell back on the machine's clock (now it answers closed). By caution Whit Monday is no longer counted as a free day. The six private copies of the agents received the corrected tools at 20:23. **Driver:** every condition of the rule rejects what it should on real cells, no valid cell is lost (453 and 354 cells, 17 and 79 missing, none of the missing ones has a result file), old and new `plan` agree. Left open, to be closed before the headline: the analysis tool `headline.py` does not apply the driver's rule itself (P1; it is the task of the scikit-learn maintainer), the result hashes added by `backfill` rest on file dates (P2, disclosed), a result or stamp that is valid JSON but not an object stops `plan` (P3), `bundle.py pack` rewrites a bundle without an unreadable file (P4), four sentences of README Section 13 say more than the code (P5), `freeze` does not list the two new tools (P6), timing and scikit-learn files carry no stamp (P7), one message of `drive.py` still says "night window" (K7).
- 2026-12-23 20:29. Small findings of the independent check closed (harness README, Section 13b): `drive.py` (P3, P6, K7 and the sentence of its docstring on `headline.py`), `bundle.py` (P4: a folder with an unreadable file keeps its old bundle), four sentences of Section 13 corrected (P5). After the change: `plan` 17 missing cells at stage A and 79 at stage B, `stale` lists nothing at stage A, as before. The two empty outlines left by the interrupted diagnosis agents of the morning are removed. Open: P1 (the analysis tool does not apply the driver's rule by itself), P2 and P7 (disclosed), D12, D15, D16, B2, B4.
- 2026-12-23 22:31. **Three instructions of the user at about 22:20, and protocol Amendment 6 written before any effect of them:** use as many agents and as much of the cluster as the allowed times permit; other agents may study promising variants of Adam (not strictly Adam); one agent only measures and evaluates, to give the others a feedback loop. Amendment 6: three labels (`strict` = Adam-type by A5.1, `broad` = variant of Adam, `other`), the rules of A4.4 for all, a statement about Adam rests on `strict` methods only (A6.1); published variants of Adam and missing published methods are implemented as methods to beat and lower the targets, counted with their matrix passes (A6.2); the evaluator runs the registered procedure itself for every submitted file and its count replaces the author's (A6.3); every submission stays on the scoreboard and the rule that picks the final method is fixed now (A6.4); cap on simultaneous jobs 26 -> 72, plus 28 for the evaluator (A6.5; at 22:30 two idle nodes were unloaded and 129 kept ten spare cores). New tools: `adam/tools/eval_queue.py` (immutable submissions, claim, feedback), `adam/tools/scoreboard.py` (ranking, frontier per dataset, lowered targets), `dev_score.py` refactored (same output on `wcs_polar_strat` and `table_adam` as before, checked by diff; reads the lowered targets). State of the four designers at 22:20, **by their own notes, not yet measured by anyone else (development results)**: `adam_curv_psi` 10 of 14 (dense data only; fails on mnist; sensorless reached with 91.6 matrix passes), `tad_floor` 8 of 13 (diagonal), `table_adam_fisher` 8 of 14 (dense only; fails on shuttle, w8a, sensorless), `adam_visit` 8 of 14 (rcv1 6.5 and realsim 5.5 against 9.0 and 8.0; one fragile win on mushrooms). The four files as they stood at 22:28 are the first four submissions of the queue (their request notes say 22:45, my error about the clock; the field `submitted` holds the real time).
- 2026-12-23 22:40. Two workflows launched at the user's request of 22:20, next to the design workflow of 19:36 (still running, four designers until 23:45). **`adam-second-round-evaluate`** (run `wf_abd1f429-b41`): the evaluator of A6.3, as a chain of incarnations of about 75 minutes until the end of the allowed time (claims the submissions, runs the registered procedure in its own copy, publishes `paper/adam/notes/v2_scoreboard.md` and one feedback file per submission, measures the added baselines, first of them `newton_exact`, then stage B for the methods that reach 8), and an auditor (my addition: reads the best methods and the baselines that lower a target on six points: label, accounting with an independent recount, hyperparameters, determinism, reproduction, fragility; record `paper/adam/notes/v2_audit.md`). **`adam-second-round-explore`** (run `wf_10a2fae6-a28`): fourteen lineages in two rounds (until 01:00, then fresh agents with the scoreboard until 03:45): two integrators of the four designs (`merge_strict`, one strict Adam-type method for all 13 datasets; `merge_free`, without the label constraint), `cheapcurv` (cost of curvature in matrix passes), `sparse_lowrank`, `sampling`, `stepfree` (step laws without tuning, with Prodigy, DoG, Schedule-Free Adam as methods to beat), `zoo_precond` (AdaHessian, Sophia, Shampoo, SOAP), `zoo_momentum` (NAdam, AMSGrad, AdaBelief, Adan, ADOPT, AdEMAMix, Lion), `zoo_vr` (MARS, SVRG and STORM forms; which estimator inside Adam), `freecurv` (secant and Anderson: curvature at no matrix pass), `polar` (normalized steps in a curvature metric), `hybrid` (stochastic head, second-order tail; the floor per dataset), `accel`, `base_published` (missing published methods: SDCA, trust-region Newton, subsampled Newton, a reading of `newton_exact`). No agent computes on the session machine: every run goes through Slurm. Not launched yet: the continuation of the four Adam-type lineages (when their workflow returns), the endgame (finalists and attack, about 04:00).
- 2026-12-23 22:50. First measurements of the evaluator, twelve minutes after its launch (development results, its own runs of the registered procedure, lam = 1/n; table in `paper/adam/notes/v2_scoreboard.md`, which it rewrites at every cycle): the four designs give 10 (`adam_curv_psi`: the ten dense datasets but mnist; sensorless with a sum of 104.6, above the budget), 8 (`tad_floor`), 7 (`table_adam_fisher`) and 6 (`adam_visit`) datasets below the target, the targets being lowered meanwhile by `newton_exact` (protein 33, w8a 25) and by a subsampled Newton method of the lineage `base_published` (mushrooms 17.34, phishing 13.14); the authors' own figures are reproduced. A first submission of the integrator `merge_free` (`mf_merge1`, a rule that hands each dataset to one of the existing engines) stands at 13 of 13: it is a union of methods, not yet one algorithm, and nobody has read it against the rules. Tools: `dev_score.py` and `scoreboard.py` keep the stored targets in a cache (a call takes 0.4 s instead of ten seconds of one core; same output, checked by diff), and the scoreboard counts every submission of label `published` as an added baseline by itself. One shell loop of an agent that never ended (it waited for a program whose name its own command line contained) used a core of the session machine for seven minutes; stopped by its process id.
- 2026-12-23 22:56. The design workflow of 19:36 returned at 22:51 (6 agents, 1.6 M tokens, no error; the designers finished before their deadline). Records: `paper/adam/notes/v2_diag_winners.md`, `v2_diag_oracle.md`, `v2_design_adam_curv.md`, `v2_design_adam_matrix.md`, `v2_design_adam_diag.md`, `v2_design_adam_sparse.md`; code under `adam/dev2/`. The files measured by the evaluator are the designers' final ones (same content, checked). What the authors themselves say must be read with the counts (development results): `adam_curv_psi` is "not Adam in substance" (exponent near 1 on half of the datasets, `beta1 = 0` as fast, an exponent rule fitted on the ten datasets it is scored on and refuted on mnist, 104.6 passes + matrix passes on sensorless); `table_adam_fisher` is "as much a stochastic Newton method on a table estimator as an Adam" (exponent 1, about fifteen constants set on these datasets); `tad_floor` hides two step forms behind one tuned hyperparameter and its count at 1e-9 is 2; `adam_visit` keeps every recurrence of Adam with exponent 1/2 but has a first-passage win on mushrooms and loses its sparse-data gain at `lam = 1e-2/n`. Each designer scored several variants on the reporting seeds. Diagnosis in one line each: the winners win by a near-exact Newton metric where the per-sample curvature is even and by curvature-proportional sampling where it is heavy-tailed; an oracle Hessian metric with a normalized step on a geometric cooldown reaches the hard datasets in 13.5 to 24 passes, and no diagonal metric does. **Third workflow launched at 22:55, `adam-second-round-continue`** (run `wf_8444ebc9-455`, two rounds until 01:15 and 03:45): the four designs continued by fresh agents with the scoreboard (sparse data and mnist for the curvature form; shuttle, w8a, sensorless for the Fisher form; one step form and a tail for the diagonal form; the first-passage weakness and a written proposition on the visit weights for `adam_visit`), a third integrator `merge_simple` (the smallest algorithm, each removal measured), and `attack_robust` (fresh seeds 20 to 39, batch sizes 32 and 512, harsher readings, seconds, for the leading methods and for the published methods they beat). Twenty-two agents are at work.
- 2026-12-23 23:30 — **Detached session started at the user's request** (their message of about 23:00: the VSCode window may disconnect during the night). A copy of the orchestrating conversation, named `adam-nuit`, now runs outside VSCode, hosted by a fixed relay of five bounded cluster jobs (two hours at most each, each starting when the previous one ends, the last ending before the allowed time does; nothing resubmits itself and nothing restarts the next evening). One session owns the study at a time (a baton file): until about 01:15 the VSCode session keeps its three workflows and the detached session stands by, taking over only if it sees no write at all from the VSCode session for four minutes; at about 01:15, when the first round of the twenty lineages has returned, the VSCode session stops its workflows and hands the second round, the evaluator, the auditor and the endgame to the detached session, which launches the same briefs with the Agent tool (prompt files rebuilt from the workflow scripts), in legs that end before each hosting job does. The relay scripts were read by an independent reviewer before submission; its findings on the stop path, on the takeover signal and on the relay of messages were fixed first. `adam/tools/cluster.py` gained the option `--after` (start after another job of the account, for this relay only: the five hosting jobs are named and do not count against the cap). Scoreboard at 23:17 (development results, evaluator's runs, most methods not yet read by the auditor): three submissions count 13 of 13 at `lam = 1/n` (`ms_adam_one_v2`, `mf_merge3`, `zm_mf_adan`); whether they are one algorithm or a rule that hands each dataset to a different engine is the auditor's question, and no count is a result before that reading. 55 submissions so far.
- 2026-12-24 08:00. **End of the night of 23 December.** The foreground session stopped at 00:33 and the detached session that should have taken over reached the usage limit of its model in each of its five legs: it did nothing. What the night left: 82 submissions of 24 lineages (20 with the evaluator's feedback at that time), the notes `paper/adam/notes/v2_*.md` of all the lineages, their code under `adam/dev2/`. Only three lineages returned formally (`base_published`, `zoo_momentum`, `zoo_vr`). At 07:58 no job and no process of the study was left anywhere (checked on every machine used). Lesson: a detached session needs a second model to fall back on.
- 2026-12-24 18:43. **Resumed at the user's request, inside the allowed times.** The window is open without interruption until 4 January, 08:00. At most twelve machines at a time from now on (user's instruction of 18:46): `adam/tools/cluster.py` keeps one shared list of the machines in use for all agents, jobs of at most eight cores, short blocking runs first, then the evaluator's jobs, then the rest; option `--alone` for timings. Commit `d453bf2`.
- 2026-12-24 19:08. The fifteen submissions that were waiting are measured, together with the missing cells of the others (the orchestrator launched the runs in the evaluator's copy; same registered procedure). **Scoreboard: 54 methods ranked, 29 added published methods** (`paper/adam/notes/v2_scoreboard.md`). Two published dual coordinate methods (`bp_dcd_lr`, `bp_mbsdca`) lower three targets: mushrooms 13.18 to 5.5, rcv1 9.003 to 5.5, realsim 8 to 5.501. The methods that stood at 13 of 13 now stand at 10 of 13: twelve methods are tied at 10 and all lose the same three datasets (realsim by an exact tie at 5.501). Best geometric mean among them: `pol_mf3_fl` (broad) 0.526; best strict one: `acc_ms_gate` 0.577. All development results.
- 2026-12-24 19:10. Protocol Amendment 7, committed before the figures above were read and before any second-round method was run on the stage C datasets (commit `be14ce9`): dual coordinate methods count as methods to beat, a transfer check on the seven stage C datasets for the finalists as they stand, two more design questions, submissions closed on 25 December at 14:00. Submitted: stage C at `lam = 1/n` for the 32 published and baseline methods of the roster; stage B (`lam = 1e-2/n`) for the twelve finalists and the added published methods (tie-break of A6.4).
- 2026-12-24 19:12. Workflow `adam-third-wave` launched (run `wf_99b3255b-15d`, 11 agents): four designers (`sparse_dual`: the two sparse datasets; `smalln`: few updates per pass, on small instances cut from the development data; `thinned`: visiting less often the rows without curvature; `speed`: seconds, same iterates), two auditors (`audit_new`, `audit_pub`), two theorists each followed by an independent verifier (`t7_visit_table.tex`: the estimator; `t8_curvature_moment.tex`: the second moment with model labels), one reader of the literature (`v3_prior_art.md`). Return between 21:45 and 23:45. Next: choice by A6.4 on 25 December after 14:00, freeze amendment, official runs, fresh datasets, timings, report.
- 2026-12-24 19:24. Queue repaired. The helper `cluster.py` counted all jobs under one cap and gave each waiting job the machines that were free when it was submitted: the designers' jobs could not start, and most waiting jobs could use two of the twelve machines. Now the long series (official runs, evaluator) and the agents' jobs are counted apart (48 and 24), four of the twelve machines are closed to the series while the designers work, waiting jobs follow the changes of the pool, and no new job goes to a machine on which other people use more than ten cores (measured from inside a job: our jobs keep to their cores, the extra load comes from other accounts). Constructed tests in `adam/tools/tests/test_pool.py`. Twenty jobs of the series were stopped or put back in the queue for this (their finished cells are kept; the others are run again tonight).
- 2026-12-24 19:36. Protocol Amendment 8, before any fresh dataset is downloaded: the fresh list is corrected by its own rule (small NORB at 32 x 32 added, Gisette not counted because it is built from MNIST, run and printed apart), the count on the eight fresh datasets is fixed ("most" = at least 5 of 8), what was known of them is disclosed. The download tool refuses the nine files until the freeze is committed (lock tested on a throwaway repository). New tool `adam/tools/count.py`: the count of A4.3 on any stage; it reproduces the scoreboard on stage A.
- 2026-12-24 23:47. Three engines for the dense shape had been written separately from the same ingredients (`_ctadam`, `at_table2`, `al_1`). Compared at their defaults with the same driver and seeds on 16 development problems (lam = 1/n, cost to 1e-6): `_ctadam` is the best or tied on 7, below `at_table2` on 9 (one tie), below `al_1` on 11; `al_1` is faster on protein, sensorless and connect4. One engine is kept: `_ctadam`, rewritten as one Adam loop with interchangeable feeds (`ct_adam`, one hyperparameter kappa, default 1); with the feed "minibatch" it gives the iterates of `adam.py` exactly (400 updates, two problems, two seeds). Two changes against the ablated configuration: the radius of re-reading is the one of the theory note T9 (under verification), and V receives at least 1/(rows seen) in the first pass, because without it 4 seeds of 8 failed on w8a at the small ridge. Submitted to the evaluator; an independent audit is under way because the orchestrator wrote this engine and also runs the evaluator's tools. All figures are development results.
- 2026-12-24 23:48. Independent check of part A of note T9 returned (record `paper/adam/notes/v3_verify_t9a.md`, script `adam/checks/t9_verify_a.py`). The proved core stands (five lemmas, one theorem for any rows, the exponent one half, the constant 0.1934), with two scopes added (many unknowns; the best step is the zero of the mean factor of a pass). Corrected: the law for a table with a stored mean curvature (limit 1.834 instead of 1.594, best factor 0.391 instead of 0.479), the claim that the count of effective unknowns with squares errs on the safe side (refuted by two examples), a tag "proved" lowered for the exponents below one. Consequence for the report: part A is about a table of gradients; the engine also stores the curvature of every row, so the law in the square root of r must not be given as its rate.
- 2026-12-24 23:54. First official figures of `ct_adam` (development results, evaluator's registered procedure): at lam = 1/n better than the best published method on 12 of the 12 datasets measured (13 counted; sensorless is running), at gaps 1e-6 and 1e-9; at lam = 1e-2/n on 7 of the 9 measured so far (12 counted), mushrooms lost (4.37 against 4) and connect4 not countable because published cells lack. Several added published methods still lack cells on the larger datasets, so the targets are provisional. **Fault found in these runs**: on shuttle at the small ridge four seeds of ten stop at a gap near 1e-8. Cause: logarithms of probabilities below 1e-300 are cut, and a small curvature weight left in the table for such a pair of classes gives the predicted gradient a constant bias. Corrected in `ct_adam2` (weights below 1e-12 are set to zero); it will be submitted with the corrections of the independent audit.
- 2026-12-25 00:00. `ct_adam`, official figures complete at lam = 1/n: better than the best published method on **13 of 13** counted development datasets, at 1e-6 and at 1e-9 (sensorless, where no published method reaches, 9.5). At lam = 1e-2/n: 8 of the 11 measured (12 counted): mushrooms lost, connect4 and realsim not countable yet. Weak points: sensorless stops above 1e-9 on 7 seeds of 10 (the fault corrected in version 2: checked on seed 10), realsim 7 seeds of 10 with the tuned factor (three seeds do not converge, the default does on all ten).
- 2026-12-25 00:00. Part B of note T9 checked (record `v3_verify_t9b.md`): the proofs hold; one sentence refuted and corrected (for a repeated order the exponent of the error doubles every N + 1 updates, not every pass); a theorem on the method itself added (`thm:tol`: geometric convergence near the solution, after the first pass, for a small enough kappa); a second reader is at work. The default step is far outside its condition: the speed at the defaults is a numerical fact only, and the method must not be called superlinear.
- 2026-12-25 00:00. Audit of `ct_adam`, interim: charges equal to an independent recount on ten problems; estimator equal to a naive implementation (difference below 2e-16); the fault of version 1 confirmed and its correction too. Open: one seed of forty diverges on w8a at the small ridge; the diagonal shape does not converge on a dense problem with (K-1) d > 1024 (a third shape is being built); several sentences of the documentation were inaccurate (corrected in `_ct_adam3.py` and in the report: V is recomputed during the first pass, the radius is guaranteed for two classes only, the guard of the first pass now follows the scale of the features).
- 2026-12-25 01:04. **Version 10 of `ct_adam` submitted** (development results below, own driver, 4 to 10 seeds). What changed since version 1: the length of a step is measured with a tenth of the exact diagonal of the data (cures 5 divergences in 200 runs on w8a at the small ridge); a third shape for dense data with (K-1) d > 1024; once the table is filled, the largest changes of curvature are paid in full instead of a random draw. The last rule was compared with the draw, with four thresholds that mix the two, and with a rescaling of the second moment (no effect): at 1e-9 and lam = 1/n it lowers connect4 from 7.6 to 6.0, seismic 7.6 to 6.1, sensorless 11.6 to 10.3, protein 11.2 to 10.2; it is worse at lam = 1e-2/n on shuttle (5.5 to 6.7 at 1e-6) and on synthetic data with 26 classes (7.05 to 10.25, found by the auditor). A version 11 with three more rules for the third shape was tried and not kept. Submissions of this lineage in the evaluator's queue: 2 of the unified engine (versions 1 and 10); versions 2 to 9 and 11 were compared on the development driver only.
- 2026-12-25 01:04. Reports received: proofs appendix written (11 statements) and checked line by line by a second agent (`v3_verify_app_proofs.md`: all proofs right, one bound in a comment corrected); NIM measured as a published method on stages A, B, P and part of C (`v3_nim_baseline.md`: it lowers five targets per stage; its variant with b = 1 timed out on shuttle and was not run on the larger datasets); third shape (`v3_integ_highd.md`: never solved random features of seismic, unreliable on rows of very unequal lengths, 17 to 22 seconds per pass on mnist). Official count of version 1 at lam = 1e-2/n with the new baselines: 10 of 12 at 1e-6, 9 of 12 at 1e-9. Ablation of the final dense shape on nine datasets, ten seeds, 20 arms (`adam/results/ablation/`, `report/tab_ablation.tex`).
- 2026-12-25 01:10. **Version 10 audited: pass** (`v3_audit_ct_adam.md`): charges equal to an independent recount on 8 problems, estimator equal to a loop over the rows, label strict with a sentence that must be printed next to the name, 436 runs on real data without a failure. The dense and sparse shapes can be frozen; for the third shape one completed run at 6,000 x 5,000 is asked (submitted). Its transfer check (stage C) was submitted after this verdict. **Official figures so far** (development results, evaluator's registered procedure): at lam = 1/n better than the best published method on the 11 datasets measured of 13, at 1e-6 and at 1e-9 (connect4 at 1e-9, the only loss of version 1: 6.25 against 7.915); sensorless and mnist are running. At lam = 1e-2/n on 5 of the 6 measured of 12 at 1e-6 (mushrooms lost, 4.25 against 4) and 6 of 6 at 1e-9. The tables of the report are generated for version 10 and show these two datasets as not run until the runs end.
- 2026-12-25 01:10. Report: title, abstract, introduction, algorithm, results (with the ablation), discussion and proofs written; the sections on the algorithm and on the results read by two independent agents (`v3_verify_algo_sections.md`, `v3_verify_results_sections.md`), who corrected 14 inexact descriptions of the method (order of the refreshes, limits of a step, sampling of long rows, own-row step) and 9 scopes, among them a causal claim that no ablation arm tests. Missing: time subsection, fresh test, an ablation arm with squared gradients as the second moment, 21 published methods at lam = 1e-2/n on six datasets (six others submitted).
- 2026-12-25 01:12. Version 10, official figures: better than the best published method on the **12 datasets measured of 13** at lam = 1/n, at 1e-6 and at 1e-9 (mnist running); at lam = 1e-2/n on 7 of the 8 measured of 12 at 1e-6, 8 of 8 at 1e-9. Development results. The 21 published methods missing at lam = 1e-2/n are submitted on the twelve datasets.
- 2026-12-25 01:16. End of leg 1 of the detached session; all its agents have returned. Version 10 at lam = 1e-2/n: better on 8 of the 9 datasets measured of 12 at 1e-6 (mushrooms lost, 4.25 against 4), 9 of 9 at 1e-9; connect4 4.38 against 6.09 and 6.25 against 7.92. Running or waiting: mnist, sensorless, rcv1 and realsim at the small ridge, stage C, the published methods missing at the small ridge, three large synthetic runs. Next: read them, regenerate the report, freeze after 14:00.
- 2026-12-25 10:02. The detached session did not run between 01:28 and 09:58 (technical fault of the relay, repaired; the cluster jobs went on). **Version 10, official figures complete** (development results, evaluator's registered procedure): at lam = 1/n better than the best published method on **13 of 13** counted datasets at 1e-6 and on **13 of 13** at 1e-9 (mnist 6.75 against 14 and 8.87 against 22.5); at lam = 1e-2/n on 10 of 12 at 1e-6 (mushrooms lost, 4.25 against 4; realsim reaches on 7 seeds of 10 and published cells lack) and 10 of 12 at 1e-9 (rcv1 fails on ten seeds, realsim as above). Several added published methods still lack cells (`count.py` prints how many), so a target can still fall. **Transfer check of A7.4** (stage C, lam = 1/n, run after the method was fixed and audited): below every published figure present on the 7 datasets at both gaps; 5 of 7 can be counted (covtype and covtype_bin lack roster cells), and most added methods lack there. The audit's open point is closed: at 6,000 x 5,000 version 10 reaches 1e-6 at 14.5 and 19.4 passes (one seed each, two label strengths, 54 seconds per pass), and at 24,300 x 2,048 with 5 classes at 9.65. Ablation complete on ten dense datasets. `bp_dcd_me` used up the time of whole jobs at the small ridge (shuttle, sensorless) and is not run again there: to be disclosed. About 30 jobs submitted for the other missing published cells.
