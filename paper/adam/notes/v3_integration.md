# Integrator "one": the candidate `at_table2` (night of 24 to 25 December 2026)

All figures on stages A and P are **development results** (the constants were chosen on these data). "Cost" = passes + matrix passes to a
relative gap of 1e-6, b = 128, lambda = 1/n. "Fine" figures: interpolated between checkpoints every 1/8 pass (`work/grid.py`), default step, one run
per seed, median over the seeds and worst seed in brackets. "Registered" figures: `drive.py` (tuning seeds 0 and 1, reporting seeds 10 to 19, checkpoints every
half pass, every pass above eight), so up to half a pass or one pass higher. Statuses: proved / derived / numerical / heuristic / open / refuted.

## 0. Overview

**Asked.** One strict Adam-type method with one tuned hyperparameter and a default that works, better than the best published method on the 13
counted datasets of stage A and the six solvable problems of stage P, all seeds reaching.

**Result.** `at_table2` (engine `_at_engine6.py`): one table of past visits feeds both moments of Adam. Every row remembers its residual, its log-probabilities and
its curvature at its last visit. Two shapes of the second moment, chosen from sizes only: a D x D matrix when the data are dense and D = (K-1) d <= 1024, a diagonal
otherwise. The matrix shape no longer needs the first-order branch for large K > 2 (version 1 used `sd_lean` there): the same engine is used on shuttle,
sensorless, protein, seismic and connect4.

(FIGURES)

**What made the difference with version 1** (all numerical, Section 3): moves measured pair by pair of classes and weighted with the curvature of the pairs; a
second moment of the data from 16 d rows instead of 4 d, corrected for the features that it misses; a refresh of V as soon as a visited row brings more curvature than
one direction of V holds; payments of the curvature capped when n/D is large.

**What is not settled.** Section 7.

## 1. The algorithm (matrix shape)

    table: residual R_i, log-probabilities l_i, curvature u_i,ac = p_a p_c of every pair of classes, at the last visit of row i
    kept:  Gbar = mean R_i x_i^T,  H = mean C_i (x) x_i x_i^T,  c = mean (C_i l_i) x_i^T,  C_i = sum over pairs u_i,ac (e_a - e_c)(e_a - e_c)^T
    start: W = 0, m = 0; Sigma = second moment of the data from 16 d rows (exact diagonal for a feature that they miss)
    at every update t:
      batch = next rows of a fresh permutation of the pass + at most 0.3 b expired rows + psi b/4 rows drawn by curvature x |x_i|^2
      e_i = r_i(W) - R_i - theta C_i (l_i(W) - l_i)              (theta in [0, 1]: regression of the first difference on the second)
      g = Gbar + lam W + theta (H[W] - c) + (u/n) mean over the permutation rows of e_i x_i^T + (1/n) sum over the other rows of e_i x_i^T
          (u: rows not yet visited in this pass);  then R_i, l_i, Gbar, c follow
      20 times a pass, and at once if a row brings more curvature than tr(V)/D: the curvatures of the rows just visited follow (only the
          changes above 30 %; a sample of them if they are more than one per row), then V = beta2 V + (1 - beta2) H
      m = beta1 m + (1 - beta1) g
      S = (V + lam I)^-1 m / (1 - beta1^t);  eta = kappa min(1/2, 10 b/n)
      travel of the step = eta |S|, |S|^2 = mean over the pairs (weights: mean u_ac) of (S_a - S_c)^T Sigma (S_a - S_c)
      the step is shortened so that it travels at most (b/n) x harmonic mean of the radii ra_i;  W = W - eta S
      entry i expires when W has travelled more than ra_i = tau0 (1 + log(1/(2 kappa_i))) / ell_i since its visit
          (kappa_i = 1 - |p_i|^2;  ell_i: move of the row per unit of travel at its last visit, at least |x_i| / root mean square of |x|)
    first pass: V = H of the rows seen, scaled to n rows, shrunk towards Sigma (weight D/(D + rows seen), same trace); exponent 1 - 1/2/(1 + rows
      seen/(100 D)) instead of 1; ridge max(lam, 1/rows seen); eta at least 5/(t + 2D/b); a step may travel 4/t
    beta1 = beta2 = 1/2, tau0 = 0.7, kappa = 1

The diagonal shape is the diagonal shape of `sd_lean` (same iterates), its docstring and note `v3_sparse_dual.md` describe it.
