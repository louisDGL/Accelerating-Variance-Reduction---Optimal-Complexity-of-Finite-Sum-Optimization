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

(none yet)
