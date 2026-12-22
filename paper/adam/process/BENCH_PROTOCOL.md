# Benchmark protocol of the Adam study (Phase 3b)

Written on 2026-12-22 at 20:54 CET by the orchestrator (time of the commit that introduced this file), **before** the design panel has returned and before any
candidate algorithm has been run on the held-out datasets. Its purpose is to fix in advance what "better than the state
of the art" will mean, so that it cannot be adjusted to the results. Any later change is appended to the section
"Amendments" at the end with its date and its reason; the text above that section is not edited.

## 1. Question

Does a candidate algorithm of the study minimize a regularized finite sum in fewer passes over the data, and in less
time, than the published methods, with the same tuning effort, on data it was not designed on? A negative answer is a
result and is reported as such.

## 2. Problem

Ridge multinomial logistic regression, as in the SAGA-to-Muon paper:
`F(W) = (1/n) sum_i [ logsumexp(W x_i) - (W x_i)_{y_i} ] + (lam/2) ||W||_F^2`, `W` in `R^{K x d}`, no intercept,
start `W_0 = 0`. Binary problems are run as `K = 2`.

- **Development data** (may be used freely to design and tune the candidates): MNIST in the paper's setting
  (pixels/255, `lam = 1e-4`, `b = 128`), the synthetic instances of the paper, and scikit-learn's small `digits` set.
- **Held-out data** (16 public datasets of the LIBSVM collection, fetched by `adam/tools/get_data.py`; no candidate
  may be tuned on them outside the protocol of Section 5):
  dense: a9a, w8a, ijcnn1, phishing, mushrooms, covtype_bin, covtype, sensorless, shuttle, letter, pendigits,
  satimage, usps; sparse text: rcv1, realsim, news20.
- **Regularization**: `lam = 1/n` (main), and `lam = 1e-2/n` (ill-conditioned, on the same datasets, second table).
- **Features**: main track "scaled": for dense datasets every feature is divided by its root mean square over the
  training set (constant-zero features dropped; no centering); sparse text datasets are used as distributed. This
  is the cheap preprocessing that any practitioner applies, and it removes the trivial advantage of scale-invariant
  methods. Second track "raw": dense datasets exactly as distributed (covtype and sensorless have feature scales
  spread over five to six orders of magnitude): a robustness test, reported separately.
- **Batch size**: `b = 128` (main). Sensitivity on three datasets: `b = 16` and `b = 1024`.

## 3. Reference value and targets

`F_ref` per (dataset, lam, track): the lowest value found by a long deterministic run (L-BFGS followed by Newton
steps with conjugate gradients, double precision), with the certificate `F - F_* <= ||grad F||^2/(2 lam)` stored next
to it. Targets are relative gaps `(F(W) - F_ref)/(F(0) - F_ref)` of `1e-3`, `1e-6` (headline, the paper's precision)
and `1e-9`. A target is reported for a dataset only if the certified error of `F_ref` is at least 100 times smaller
than the target times `F(0) - F_ref`. For MNIST the paper's absolute gap `1e-6` is reported as well.

## 4. Costs

- **Passes**: number of component gradients evaluated, divided by `n`. Everything counts: the full gradient that
  fills a table (1 pass), snapshot gradients, the second gradient of an SVRG-type step, Hessian-vector products (one
  product on one sample = one gradient). The objective evaluations made by the harness to record the gap do not
  count.
- **Second-order work** is reported in its own column and included in the time: building a covariance or a Hessian
  block on `s` samples is `s/n` "matrix passes" (each costs about `d/K` times a gradient pass in floating-point
  operations), factorizations are reported in seconds.
- **Time**: wall-clock seconds of the optimization loop including all setup (covariances, factorizations, sketches),
  excluding the harness's objective evaluations, on one core with single-threaded BLAS, all methods of a table on the
  same node; median of three repetitions for the selected configurations.
- **Memory**: extra floats stored beyond the data and one iterate (table `nK`, metric `d^2`, ...), reported.
- Budget: 100 passes. A run that does not reach a target within the budget counts as a failure for that target.

## 5. Tuning: equal budgets, two tracks

- **Tuned track.** Each method declares at most two tuned hyperparameters and their search box, before it is run on a
  held-out dataset; its other parameters are fixed constants, the same on all datasets. Every method gets the same
  number of tuning runs per (dataset, lam, track): 24 configurations (one hyperparameter: a ratio-4 scan of 8 values,
  then 16 values on a ratio-2^(1/4) grid around the best; two: a coarse 4 x 3 scan, then a 4 x 3 refinement around
  the best), on tuning seeds 0 and 1, early-stopped. Selection: the smallest median number of passes to the `1e-6`
  target; if no configuration reaches it, the smallest median gap at the end of the budget. The selected
  configuration is then run on five fresh seeds (10 to 14). If the selected value sits at an edge of its box, the box
  is extended once and the extension is counted and reported.
- **Default track (no tuning).** Each method is also run with one documented default rule, the same on all datasets
  (a constant, or a formula of cheap statistics of the data whose cost is counted). This track decides any claim of
  the form "needs no tuning". Published defaults are used for published methods where they exist.
- Reported per method and dataset: median [min, max] over the five seeds of the passes and seconds to each target,
  and the number of seeds that reach it.

## 6. Methods to beat

A candidate is compared with all of the following; each is implemented from its source, which is cited with the
page read, and is checked by an agent other than its author.

1. SAGA (minibatch; Defazio, Bach, Lacoste-Julien 2014). Default: the step `1/(3 L_b)` with the minibatch smoothness
   constant of Gower et al. (2019).
2. SAG with its line search (Schmidt, Le Roux, Bach 2017), the tuning-free reference of that family.
3. Loopless SVRG (Kovalev, Horvath, Richtarik 2020) and SVRG with Barzilai-Borwein steps (Tan et al. 2016).
4. Loopless Katyusha (accelerated), tuned.
5. The SAGA-Muon recipe of the paper (polar step on the table estimator, geometric cooldown).
6. SAGA in the feature-covariance metric (the paper's strongest baseline in passes), dense datasets only.
7. AdamSAGA as published (Adam fed by the SAGA estimator, constant learning rate), and the study's table-fed Adam
   with `beta1 = beta2` and a cooldown.
8. A scaled variance-reduced method with a diagonal Adam-type preconditioner (Sadiev et al., arXiv:2206.00285).
9. SketchySAGA of the PROMISE suite (Frangella et al., arXiv:2309.02014) with its subsampled-Newton and Nystrom
   preconditioners and its published defaults: the closest published competitor of any curvature-aware table method.
10. Full-batch references: L-BFGS (scipy) and Newton with conjugate gradients, in passes and in seconds.
11. scikit-learn's `LogisticRegression` (solvers `saga`, `sag`, `lbfgs`, `newton-cg`) on the same objective, in
    seconds and epochs, as the reference of what practitioners run (compiled code: time comparison indicative only).
12. Minibatch Adam and SGD with tuned schedules, for the `1e-3` target only (they do not reach `1e-6`).

## 7. What counts as a win

Fixed in advance:

- **Headline number**: over the 16 held-out datasets, main track, `lam = 1/n`, `b = 128`, target `1e-6`: the
  geometric mean of the ratio (passes of the candidate)/(passes of the best published method on that dataset), and
  the same ratio in seconds; with the number of datasets on which the candidate is the best, and the worst ratio.
- A claim of **improvement over the state of the art** requires all of: ratio in passes below 0.80 and ratio in
  seconds below 1.00 in geometric mean in the tuned track; no dataset with a ratio above 1.25 in passes; the same
  conclusion at `lam = 1e-2/n`; survival of an independent rerun by a reviewing agent.
- A claim of **no tuning** requires the default track: the candidate's default reaches `1e-6` within the budget on
  at least 15 of the 16 datasets and its geometric-mean ratio to the *tuned* best published method is below 1.25.
- Anything short of this is reported as what it is ("level with", "better on dense well-scaled data only", "worse").
- Performance profiles over (dataset, lam) pairs are drawn for passes and for seconds.

## 8. Integrity rules

- One harness for all methods (`adam/bench/`), derived from the reviewed `adam/experiments/n3_mnist.py`; it must
  reproduce that script's stored runs of SAGA and SAGA-Muon on MNIST checkpoint by checkpoint before anything else
  is run.
- Methods touch the data only through counted primitives of the harness.
- The seeds of tuning and of reporting are disjoint; the batches of a seed are the same for every method that
  samples independent batches of the same size.
- Every table of the report is printed by a command given next to it, from result files stored in `adam/results/`.
- The benchmark is reviewed by agents who did not write it: one reruns a sample of cells on another node, one reads
  each baseline against its source, one attacks the comparison (budget, edges of the grids, seeds, costs not
  counted).
- Compute: only through `adam/tools/cluster.py`, between 18:45 and 07:00.

## Amendments

### Amendment 1 — 2026-12-22, 22:05 CET

Written by the orchestrator after the design panel returned (21:42) and **before any candidate was run through the
harness on a dataset other than development data**. Sources: the reports of the four critics and the protocols
recommended by the two judges (`paper/adam/notes/panel_judges.md`, verbatim). Where a judge's recommendation
conflicts with the registered text, the registered text stands; what was not adopted is listed in A1.13 with the
reason. Nothing above this section is edited.

**A1.1 Seven registered datasets were seen during the design.** Designers and critics of the panel, who did not
know this protocol, ran prototypes on a9a (design "coord"), usps (design "matrix"), letter, pendigits and satimage
(critic of "matrix"), covtype and a 50,000-row subsample of covtype_bin (design "free" and its critic). These seven
are no longer called held-out: they form the group **"seen during design"** and are reported separately. Untouched
by any candidate: w8a, ijcnn1, phishing, mushrooms, sensorless, shuttle, rcv1, realsim, news20. Disclosure: the
agents who built the harness validated it with SAGA and SAGA-Muon (methods to beat, not candidates) on phishing,
pendigits, rcv1 and MNIST, and the orchestrator has seen those baseline numbers.

**A1.2 Four datasets are added, and the headline is computed on the untouched datasets.** Added from the same LIBSVM
collection, fetched at 21:39-21:40 and run by nobody before this amendment: connect4 (67,557 x 126, 3 classes),
protein (17,766 x 357, 3 classes), seismic (78,823 x 50, 3 classes), codrna (59,535 x 8, 2 classes). The
**held-out set** is now the 13 untouched datasets (the nine of A1.1 and these four). Every headline number of
Section 7 is reported twice: on the 13 held-out datasets (primary) and on the 16 registered ones (as registered).
A claim must hold on both. The "no tuning" rule of Section 7 reads: at least 12 of the 13 and at least 15 of the 16.

**A1.3 Roles, and two denominators.** Each method has a role: *published* (the methods of Section 6, as
registered, and non-uniform SAGA of A1.4), *study baseline* (variants assembled by the study from published
pieces, A1.4), *candidate* (one primary candidate, frozen by Amendment 2), *arm* (the secondary candidate and the
other corners of the merged design: same tables, outside the headline). The headline ratio of Section 7 is computed
against (i) the best published method per dataset, as registered, and (ii) the best of the published methods and
the study baselines. A claim of improvement requires the thresholds of Section 7 against both. Reason: several
study baselines are the candidate with one ingredient removed; a candidate that does not beat them has shown
nothing about that ingredient.

**A1.4 Methods added to the list to beat** (asked by the critics and the judges; each written from its source and
checked by another agent, as in Section 6): (a) the SAGA-Muon recipe with one fresh permutation per pass; (b) SAGA
in a rank-32 feature-covariance metric, with independent batches and with permutations; (c) the non-uniform SAGA
of Schmidt et al. (arXiv:1504.04406) with fixed Lipschitz weights, in the Euclidean geometry (published) and in
the rank-32 metric (study baseline); (d) a stored-gradient-norm sampling law in the rank-32 metric; (e) table-fed
Adam(0.9, 0.99) in whitened features with a cooldown (the best Adam-type method of note N3); (f) loopless Katyusha
in the feature-covariance metric. The same tuning budget applies to each.

**A1.5 Ten reporting seeds.** The selected configuration of every method runs on seeds 10 to 19 (ten, instead of
five). Reason: in the panel, medians over five seeds hid failure rates of 20 %. A method *reaches* a target on a
dataset when at least six of its ten seeds do; its passes (or seconds) to the target are the median over the ten
seeds with a failure counted as infinite, so the median is finite exactly when at least six seeds reach the target.
Tables print median [min, max] and k/10. The tuning seeds stay 0 and 1, as registered.

**A1.6 Selection and failures, made explicit.** (a) A configuration can be selected on passes only if both tuning
seeds reach 1e-6 (this is what the harness does; the registered sentence was silent). (b) All targets of a method
on a dataset come from its single selected configuration; the passes to 1e-9 and the number of seeds reaching it
are printed next to every 1e-6 figure, so that a cooldown that freezes just below 1e-6 is visible. (c) Every method
with a cooldown ratio declares the same box for it (centre 0.85, scanned through 1 - q with ratio 2, one counted
extension: values from 0.40 to 0.97 per pass). (d) Headline ratio with failures: if the candidate does not reach
1e-6 on a dataset where the best method to beat does, the ratio is recorded as "above 100/(passes of that method)",
enters the geometric mean at that lower bound (the mean is then printed as "at least"), and the dataset counts as
above 1.25. If the candidate reaches it and no method to beat does, the ratio enters at (its passes)/100 (the mean
is then "at most"). If neither does, the dataset is left out of the geometric mean and the number of such datasets
is printed next to it. (e) For the criterion "no dataset above 1.25", a dataset where the candidate reaches 1e-6 on
fewer seeds than the method to beat with the smallest median also counts as above 1.25. (f) A method that cannot be
run on a dataset (for instance a dense metric on sparse data) is treated on that dataset as not reaching any
target. No seed, dataset or method is dropped after the fact.

**A1.7 Costs.** (a) New counted primitive: the product of the data rows with r directions, `X[idx] V`, is charged
`len(idx) r/(2K)` gradients (r d multiplications per row against 2 K d for a component gradient; the accounting
already used by the harness for `X^T X v`). A sampling law that needs the norms of all rows in a metric pays this
once. (b) A column "updates to the target" is added to the tables (already recorded). (c) Unchanged: covariance
blocks are counted in matrix passes, in their own column, and in the seconds.

**A1.8 Batch-size sensitivity, named now.** Datasets: mushrooms, w8a, sensorless (all untouched), with MNIST as a
development control; batch sizes 16 and 1024, as registered. Known from the panel: the polar finalist loses at
b = 16 on MNIST (30.5 passes against 19.0). Any sentence about robustness to the batch size requires a ratio of at
most 1.25 at b = 16 on the three datasets.

**A1.9 Scope of the candidates on sparse data.** Both finalists use a feature-covariance metric, like the
registered baseline 6, and are implemented for dense data. On rcv1, realsim and news20 they are "not applicable",
which counts against them in every headline that contains these datasets (A1.6 f). A headline restricted to the
dense datasets is printed next to it and labelled as restricted.

**A1.10 Table mean.** The harness recomputes the mean of the gradient table from the table once per pass, which
costs 26 to 38 % of the loop time of every table method on MNIST for a drift measured at 1e-15 (harness README,
Section 7). It is recomputed every 10 passes instead, for every table method, candidates and baselines alike,
before any run of the benchmark. Passes are unaffected beyond rounding; seconds no longer carry this overhead,
which the methods without a table did not pay.

**A1.11 Order of the runs.** The cluster is shared and nearly full (2 to 6 usable nodes on the evening of 22
December), so the runs are ordered by what the registered criteria need first. Stage A: scaled track, lam = 1/n,
b = 128, the 13 held-out datasets and MNIST (development control, labelled as such), every method, then the timing
protocol of Section 4 for the selected configurations. Stage B: the same at lam = 1e-2/n. Stage C: the seven
datasets seen during design, both values of lam. Stage D: batch-size sensitivity (A1.8), the raw track, and a third
value lam = 10/n, close to the development setting and labelled as added after the panel (it plays no role in the
criteria). A stage that has not been run when the report is written is reported as not run, and no claim that
depends on it is made: in particular a claim of improvement needs Stages A and B and the independent rerun.

**A1.12 Freeze.** Amendment 2 will record, before the first run of a candidate on any dataset that is not
development data: which form is the primary candidate and which are arms, their constants, their declared search
boxes and default rules, the numbers of the development gate that decided, and the SHA-256 of the engine and of the
method files. The development screening is charged to the candidates as tuning in the report: the panel's
screenings (100 configurations for "coord", the screen of the mixing weight for "free", four variants for "matrix")
and the gate itself.

**A1.13 Recommended by a judge and not adopted, with the reason.** Unscaled features as the main track, a single
lam = 1e-4 on every dataset, selection on a gap of 1e-10, 48 configurations per method, 20 reporting seeds with
rank tests (judge 2): each would replace a registered choice after results had been seen; the registered track,
values of lam, selection target and budget stand, and A1.5 and A1.6 (b) answer the concern about freezing
cooldowns. Four tuning seeds instead of two (judge 1): the registered budget stands; unreliable selections are
exposed by the ten reporting seeds and by A1.6 (e). The win criteria of Section 7 are unchanged.
