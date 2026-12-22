# Full-batch baselines of the benchmark: lbfgs, newton_cg, newton_cg_sub, sklearn_ref

Written on 2026-12-22 (21:42-22:30 CET) by the agent "bench-fullbatch". Protocol: `paper/adam/process/BENCH_PROTOCOL.md`
(Section 6, items 10, 11). Files: `adam/bench/methods/{lbfgs,newton_cg,newton_cg_sub}.py`, `adam/bench/sklearn_ref.py`,
`adam/bench/tests/test_fullbatch.py`; results `adam/results/bench/scaled/main/{phishing,pendigits}/_sklearn_ref.json`.
Numbers: scaled track, lam = 1/n, relative gap, one process, one BLAS thread; *numerical* (deterministic: one run;
newton_cg_sub: seed 10, or seeds 10-14 where a range is given). Commands: `python3 adam/bench/tests/test_fullbatch.py
[--tune]` (checks 1-5, 1 min; `--tune`: harness tuning of newton_cg_sub, files in a temporary folder);
`python3 adam/bench/sklearn_ref.py check`; `python3 adam/bench/sklearn_ref.py run --datasets phishing,pendigits`.

## 1. A gap of the core, filled in my files: a counted value primitive

Line searches need F(W); the core has no primitive returning it, and the residuals cannot give it: R stores p - 1, so
-log1p(R_y) loses every probability below about 1e-16 (losses above 36.7 nats; my first version did this and failed
check 1 at |W| = 10). `newton_cg.full_value_residuals(prob, W)` plays the missing primitive: one product X W^T gives the
exact loss (arithmetic of `prob.objective`) and the residuals (of `prob.full_residuals`), charged n like
`full_residuals`; the only place where this family reads `prob._X`, `prob._y`. Check 1 (phishing, pendigits, |W| in
{0, 0.1, 1, 10}): value = `prob.objective` (relative difference 0.0), residuals identical, charge exactly n. Proposal
for the core: `prob.full_value_residuals(W)` (and an indexed version) charged like `residuals`.

## 2. lbfgs (faithful; tuned-track mechanism approximate)

- Source: scipy 1.9.3 `minimize(method="L-BFGS-B")`, no bounds. Read in the installed `scipy/optimize/_lbfgsb_py.py`:
  options, defaults (maxcor 10, maxls 20), the main loop (callback at task NEW_X), the references (Byrd, Lu, Nocedal
  1995; Zhu, Byrd, Lu, Nocedal 1997; Morales, Nocedal 2011: not on arXiv, not opened). The algorithm is scipy's
  Fortran code itself, not a reimplementation.
- Costs: one pass per function-gradient evaluation (Section 1 helper + `full_backproject`), line-search trials
  included; the recorder gets every accepted iterate (scipy callback). Memory: scipy workspace + nK residuals.
- Hyperparameters: none tuned; tuned track (cfg {}) m = 30, default track m = 10 (scipy's default).
- Deviations: (i) scipy's stopping tests disabled (ftol = gtol = 0): the harness stops at budget or target. (ii) "The
  tuned track tries the two memories" cannot be expressed in the harness (no discrete hyperparameter kind; a method
  cannot see F to choose): the tuned-table line of L-BFGS must be the better of the two stored tracks by passes to
  1e-6. L-BFGS ignores the seed, so this equals a selection on the tuning seeds (2 configurations, not 24).
- Test 2: through the counted primitives, lbfgs (m = 10) is bit-identical to scipy's L-BFGS-B on the harness's own
  `value_and_grad` over 25 iterations (largest |F difference| 0.0, phishing and pendigits), and the charged passes
  equal scipy's evaluation count at every iterate (27 and 28 evaluations at iteration 25).
- Passes to 1e-3 / 1e-6 / 1e-9 ("--": not within 100 passes):

  | dataset | m = 30 (tuned track) | m = 10 (default) |
  |---|---|---|
  | phishing | 15 / 37 / 45 | 16 / 45 / 62 |
  | pendigits | 47 / -- / -- (400-pass budget: 110, 178) | 60 / -- / -- (400: 154, 244) |
  | rcv1 (sparse) | 12 / 19 / 24 | 12 / 20 / 26 |

  Pendigits misses 1e-6 in 100 passes with both prescribed memories, not with larger ones (outside the specification,
  for the orchestrator): m = 50: 43 / 98 / --; m = 100: 43 / 76 / 98 (m = 5: 65 / -- / --; m = 20: 49 / -- / --);
  K d = 160 there, so m = 100 is near full BFGS. A tuned memory would make L-BFGS stronger. Tuned SAGA, phishing: 48.

## 3. newton_cg (faithful to the specified method; textbook source not opened)

- Algorithm: from W_0 = 0, CG on H p = -g with full-data Hessian-vector products (one pass each), stopped at
  ||H p + g|| <= eta ||g||, eta = min(0.5, sqrt(||g||)); Armijo backtracking from alpha = 1, halving, c1 = 1e-4, each
  trial value one pass (the accepted trial's residuals give the next gradient at no charge); at most 40 trials.
- Source: forcing sequence = the orchestrator's specification and the textbook rule (Nocedal-Wright, Algorithm 7.1:
  book, not opened, unverified); the same eta = min(0.5, sqrt(|g|)) is in scipy 1.9.3 `_minimize_newtoncg` (source
  read; l1 norm, Wolfe search). Full-gradient inexact Newton-CG with Armijo backtracking: "Newton"/"Newton-CG" of
  Bollapragada, Byrd, Nocedal, arXiv:1609.08502 (title, authors, 2016 checked through the arXiv API), Section 5,
  page 22 (rendered page read); no Armijo constants there: c1 = 1e-4 and halving are the usual values (unverified).
- No hyperparameter (tuned track = default track = the method); deterministic. Test 3: charged passes = 1 + sum
  over steps of (CG products + trials), exactly. All steps took alpha = 1; CG products per step: phishing 2, 2, 3, 5,
  7, 10, 13, 18, 19; pendigits 2, 1, 10, 1, 14, 18, 25. |g| falls only about 3-fold per step (long steps, |p| ~ |g|/lam:
  the quadratic regime is not reached in the budget; heuristic reading). Passes to 1e-3 / 1e-6 / 1e-9: phishing
  36 / 89 / --; pendigits 79 / -- / -- (400-pass budget: 154 / 209); rcv1 27 / 47 / 61 (pendigits: a property of the
  method in passes, each CG product costs a full pass).

## 4. newton_cg_sub (faithful to Bollapragada, Byrd, Nocedal 2018, Section 5)

- Source, rendered pages 22-23 (residual test (3.14): page 17) of arXiv:1609.08502: w_{k+1} = w_k + alpha_k p_k, p_k
  from CG on grad^2 R_{S_k}(w_k) p = -grad R(w_k), S_k redrawn every iteration with constant size, full gradient, Armijo
  backtracking, CG stopped at ||H_S p + g|| <= zeta ||g|| or j = maxcg, zeta = 0.01, maxcg = 10 ("common values in
  practice ... chosen beforehand and were not tuned"), |S| = 5, 10, 50 %. Their residual is printed "H p - grad R";
  for H p = -grad R it is H p + grad R (implemented).
- Costs: a product on s = round(frac n) rows is s/n pass (as their page 23 effective gradient evaluations), value and
  gradient as in newton_cg; subsamples `core.batches(prob, seed, s)`. Tuned (2): frac = |S|/n centred on the published
  middle value 0.1 (ratio 4: 0.0125 ... 0.8; above 1 clipped to 1 = full Hessian); maxcg centred on the published 10
  (ratio 2; rounded); zeta = 0.01 fixed. Default: zeta 0.01, maxcg 10, |S| = 10 % (middle published size; no single
  default in the paper).
- Test 3: charged passes = 1 + sum(CG products x s/n + trials) exactly at all steps (phishing 46, pendigits 49).
  Default, seed 10, to 1e-3 / 1e-6 / 1e-9: phishing 12.9 / 22.9 / 45.9; pendigits 23.0 / 82.0 / --; rcv1 23 / 41 / 66.
- Harness tuning (logic of `run.py tune`, files in a temporary folder only; seeds 10-14, median [min, max]):
  phishing: 24 configurations, no extension, selected (frac, maxcg) = (0.168, 12.6): 1e-6 in 30.8 [24.3, 36.5] (5/5),
  1e-9 in 47.6 [37.0, 55.7]; default: 1e-6 in 25.9 [22.9, 31.8] (5/5), 1e-9 in 47.8 [45.8, 58.8] (the two-seed
  selection is beaten by the default on the reporting seeds: seed spread exceeds the differences between neighbours).
  pendigits: 28 configurations (4 of extension on maxcg), selected (0.168, 20): 1e-3 21.6, 1e-6 43.5 [39.1, 53.2]
  (5/5), 1e-9 65.3 [60.9, 76.0] (5/5); default: 1e-6 79.0 (5/5), 1e-9 0/5. Rerun by `--tune`: identical numbers.
- Known behaviour (their Fig. 5.1, synthetic data): |S| = 5-10 % beats full Newton per effective gradient evaluation;
  same ordering here (1e-6: 23-26 vs 89 passes on phishing, 79-82 vs 154 on pendigits, 41 vs 47 on rcv1).

## 5. sklearn_ref (faithful: scikit-learn 1.6.1 itself)

- Objective: scikit-learn minimizes C sum_i loss_i + ||W||^2/2; with C = 1/(n lam) this is F/lam = n F at lam = 1/n.
  K = 2, two variants (read in the installed `sklearn/linear_model/_logistic.py`): `multi_class="multinomial"`
  (deprecated in 1.5, honoured in 1.6: 2 x d softmax, coef_ = row of class 1, W = [-coef_; coef_], C = 1/(n lam)), and
  the default binary loss on v = w_1 - w_0 (same objective with C = 2/(n lam), W = [-v/2; v/2]).
- Check (400 samples of scikit-learn's digits, K = 10 and 2, lam = 1/n, tol 1e-12) against a Newton-polished minimizer
  of F: newton-cg F difference 0, 0, -2.8e-17, relative distance 6.7e-14, 1.3e-13, 4.1e-11 (K = 10, K = 2 multinomial,
  binary); lbfgs within 1.1e-13 in F; documented objective / (n F) = 1.000000000000000 (multinomial), 2.0 (binary, as
  derived). Same minimizer.
- Sweeps: max_iter in (1, 2, 3, 5, 10, 20, 30, 50, 100, 200) with tol = 0; tol in (1e-2 ... 1e-10) with max_iter 10000;
  each fit from 0; seconds of fit(); sag/saga random_state 10; n_iter_ = epochs only for sag/saga (L-BFGS iterations,
  Newton iterations otherwise). First max_iter reaching 1e-6 (seconds):

  | dataset, loss | saga | sag | lbfgs | newton-cg |
  |---|---|---|---|---|
  | phishing, multinomial | 20 (0.85 s) | 50 (1.52 s) | 50 (0.30 s) | 10 (0.51 s) |
  | phishing, binary | 100 (3.66 s) | 100 (2.88 s) | 50 (0.16 s) | 10 (0.28 s) |
  | pendigits | 50 (1.03 s) | 30 (0.38 s) | 200 (0.91 s) | 10 (0.44 s) |

  Default tol = 1e-4: phishing (multinomial) saga 3.1e-9 (24 epochs), sag 5.0e-10 (58), lbfgs 3.4e-6 (34 iterations),
  newton-cg 4.8e-6 (8); pendigits saga 1.5e-8 (61), sag 7.8e-9 (38), lbfgs 1.5e-5 (106), newton-cg 7.5e-6 (9).
  Observation (one seed): scikit-learn's saga (one sample per step, its own step) reaches 1e-6 on phishing in at most
  20 epochs, against 48 passes for the harness's tuned minibatch SAGA (b = 128).

## 6. What the core lacks (reported, not edited)

1. A counted value primitive (Section 1); filled by `newton_cg.full_value_residuals` (reads `prob._X`, `prob._y`).
2. A discrete-choice hyperparameter kind (L-BFGS memory in {10, 30}); see Section 2 (ii).
3. `run.py tune` cannot write outside the repository (its last log line calls `relative_to(core.ROOT)`); the test
   redirects `core.RES` to a temporary folder and catches that ValueError once the file is written.
4. Deterministic methods run five identical seeds, newton_cg's default repeats its tuned track (compute only).
