# Independent check of the citations and source claims of the orchestrator's files (KEY = citations)

Reviewer: an agent other than the author of the files, 22 to 23 Dec 2026 (around midnight; record written at 00:10).
Read only for the code: no file under `adam/bench/` was edited, no git command that changes anything was run, no
cluster job was submitted. Local runs only: one process at a time, one BLAS thread, `nice -n 19`, about 4 minutes of
computing in total, on digits only (MNIST was not run; its refresh period below is arithmetic). Every harness output
was redirected with `ADAM_BENCH_OUT` to the scratch folder `/tmp/adam-study/own-review-citations/` (scripts in
`scripts/`, logs in `out/`, rendered pages in `img/`). Stored results were read, never written. The papers were
downloaded from arxiv.org over https by a plain request, rendered with `pdftoppm -png -r 110` and read on the page
images, formulas included.

Status words: **read** = on a rendered page or in the code; **measured** = printed by a command given here;
**derived** = computed from stored files, not run.

Files checked, first 16 hex digits of their SHA-256 at the end of the review (the orchestrator edited files during
the review: `cs_saga.py` and `wp_saga_muon.py` changed at 23:55 and now have the role "arm"; README Section 12 was
extended at 23:57):

| file | SHA-256 (first 16) | file | SHA-256 (first 16) |
|---|---|---|---|
| `adam/bench/methods/cov32_nus.py` | c7cc2552a03080ae | `adam/bench/methods/lkatyusha_cov_sr.py` | f0efb9993c9a85ec |
| `adam/bench/methods/cov32_srg.py` | ea692d40064a028f | `adam/bench/methods/cov_saga_box2.py` | 0222eea679488e5e |
| `adam/bench/methods/_wcs.py` | 6007d2893b6647df | `adam/bench/methods/lkatyusha.py` | 6f4efcdb68587553 |
| `adam/bench/methods/cs_saga.py` | f0b95c404fb306d9 | `adam/bench/methods/lsvrg.py` | 20ad3f4c799511a4 |
| `adam/bench/methods/wp_saga_muon.py` | f5479d04d3a70f4d | `adam/bench/methods/cov_saga.py` | 634e52189e9adfcc |
| `adam/bench/methods/lkatyusha_mu.py` | d1edadc672ac7475 | `adam/bench/methods/lkatyusha_cov.py` | 1df8678be97e8268 |
| `adam/bench/methods/lsvrg_sr.py` | ca2afbfd87a61b4f | `adam/bench/sklearn_ref.py` | a683c6bc7e95208b |
| `adam/bench/methods/lkatyusha_sr.py` | 481dbb03cdb59913 | `adam/bench/headline.py` | 5e4d4933d7957f2b |
| `adam/bench/check_wcs.py` | 1fa47ff76a9fcccb | | |

## Verdict in six lines

1. **Part A.** Every arXiv number, author list, title and year cited matches page 1 of the PDF. The code of
   `cov32_nus` and `cov32_srg` does what the docstrings say: sampling law, half-uniform mixture, weights `1/(n q_i)`,
   refresh period and charges were measured, and the estimator is unbiased by exact enumeration (relative error
   3.2e-15).
2. Two Part A citation claims are loose. "Of the SRG type" shares only "a law built from stored gradient norms"
   with the paper (F1). "Half-Lipschitz ... in the rank-32 metric" uses the Euclidean constants `||x_i||^2`, not the
   metric constants `||x_i||_M^2/2` that the judges asked for. That may handicap a study baseline (F2).
3. **Part B.** The L-Katyusha and L-SVRG formulas that the variants restate are those printed (Algorithm 2 p. 5,
   Theorem 4.6 p. 6, Theorem 3.5 p. 5). The source says nothing about keeping the reference point's component
   gradients, so "not a form printed in the source" is right.
4. Four citation slips in Part B. "Experiments with these values (page 7)" is on page 8 (F9). "Delta = 2 lam" is
   not in the cited appendix (F13). "A practice of accelerated methods" has no source (F11). Amendment 2 is cited and
   does not exist; this is V5 of `bench_check_variants.md`, now cited in two more files (F10).
5. **Part C.** `sklearn_ref.py` solves the benchmark's objective: `C = 1/(n lam)`, multinomial loss, no intercept,
   the harness's scaled arrays, and scikit-learn's internal objective equals F to 1.1e-16. Its output cannot enter a
   denominator of `headline.py`. Two docstring errors: "plus the table fill" is wrong (F5), and "seconds to target"
   are upper bounds on a coarse grid (F7).
6. **Most consequential.** The registered protocol counts scikit-learn among the published methods (Section 6 item
   11, A1.3) and marks only its time comparison as indicative. Leaving it out of every denominator in passes is
   recorded nowhere and favours the candidate. On phishing, scikit-learn's saga needs about 11 epochs to 1e-6
   (derived) against 17.01 passes for the best published method in the tables (F4).

## Part A: `cov32_nus.py`, `cov32_srg.py` (engine `_wcs.py`, README Sections 9 and 11)

Papers cited. They come from the files: `cov32_nus.py` cites 1504.04406 and `cov32_srg.py` cites 2103.12293.
README Section 11 cites 1504.04406 (for `nus_saga`) and 1901.08689v2 (for `lkatyusha_cov`). README Section 9
(lines 304 to 428) and `_wcs.py` cite no paper. Docstring lines 2-3 of `cov32_nus.py` refer to `cs_saga.py`, which
cites 1504.04406 and 1607.00559. `wp_saga_muon.py`, the other engine file, cites 2603.09697. All five were read.

| claim | where it is made | where the source was read | verdict |
|---|---|---|---|
| arXiv:1504.04406 is Schmidt et al., Sec. 5 | `cov32_nus.py` l. 30; README l. 471 | p. 1 (v1, 16 Apr 2015): Schmidt, Babanezhad, Ahmed, Defazio, Clifton, Sarkar, "Non-Uniform Stochastic Average Gradient Method for Training Conditional Random Fields"; no venue printed | right. "AISTATS 2015" (README) is not printed on the arXiv PDF and was not checked (F16) |
| arXiv:2103.12293 is SRG | `cov32_srg.py` l. 30 | p. 1 (v1, 23 Mar 2021): El Hanchi, Stephens, "Stochastic Reweighted Gradient Descent"; the paper calls its method SRG | right |
| arXiv:1607.00559 (curvature weights, Xu et al.) | `cs_saga.py` l. 34-35 | p. 1 (v2, 5 Jul 2016): Xu, Yang, Roosta-Khorasani, Ré, Mahoney, "Sub-sampled Newton Methods with Non-uniform Sampling" | number and authors right; content: see the next table |
| arXiv:2603.09697 (Mousse, Alg. 1) | `wp_saga_muon.py` l. 32-33 | p. 1 (v2, 1 Apr 2026): Zhang, Xing, Huang, Lv, Zhou, Qiu, Guo, Chen, "Mousse: Rectifying the Geometry of Muon with Curvature-Aware Preconditioning" | number and authors right; content: see the next table |
| "the half-uniform, half-Lipschitz sampling of Schmidt et al. (Sec. 5)" | `cov32_nus.py` l. 29-32 | p. 6, Section 5, for **SAG**: "with probability 0.5 choose i uniformly and with probability 0.5 sample i with probability L_i/(sum_j L_j) (restricted to the examples we have previously seen)", with adaptive `L_i` (0.5 Lbar at the first choice, then 0.9 L_i) and step (1/2)(1/L + 1/Lbar). p. 7, Proposition 1 (Section 5.1), for **SAGA**: update `w - alpha[(grad f_j(w) - s_j)/(n p_j) + (1/n) sum_i s_i]`; (a) any law with `p_min > 0`, sampled entry replaced, step `n p_min/(4L + n mu)`; (b) `p_j = L_j / sum L_i` with a second, uniform sample replaced, step `1/(4 Lbar)`; "We were not able to show a faster rate using only one sample on each iteration" | right as a combination: the mixture of Section 5 (printed for SAG) with the estimator of Proposition 1 (a). Pages 6 and 7 are not given. My reading agrees with row 81 of `bench_check_sources.md` and with README l. 471-481 |
| "fixed Lipschitz-type weights": `q_i = (1/2)||x_i||^2/sum + (1/2)/n` | `cov32_nus.py` l. 1-3, 25 (`law lip_x2`) | p. 6: `L_i` = the Lipschitz constants of the components; `panel_judges.md` l. 150 and l. 375 ("fixed Lipschitz weights `L_i = ||x_i||_M^2/2`"); protocol A1.4 (c) ("fixed Lipschitz weights ... in the rank-32 metric") | the code matches the docstring. But `||x_i||^2` is the Lipschitz constant of a component (up to the factor 1/2, which cancels) in the Euclidean geometry, while the step is taken in the rank-32 metric. The metric constants the judges asked for are the engine's `lip_m2` (F2) |
| "a stored-gradient-norm law of the SRG type" | `cov32_srg.py` l. 29-31 | p. 3, Algorithm 1: the law is the minimizer of `sum_i ||g_i||^2 / p_i` over `{p : p_i >= eps_k}`, recomputed at every step; the step is plain importance-sampled SGD, `x_{k+1} = x_k - alpha_k grad f_{i_k}(x_k)/(n p_k^{i_k})` (fresh gradient, no control variate); the stored gradients only set the law and are refreshed with probability `eps_k/p_k^{i_k}`; p. 3 also says SRG needs O(n) memory against O(nd) for SAGA. p. 4, eq. (10): the clipped solution (`p_i` proportional to `a_i`, or `eps`). p. 7: the mixture of `p` proportional to `||g||` with the uniform law is considered and set aside ("does not give us any suboptimality guarantees"); Theorem 1 needs `eps_k <= 1/(2n)`. p. 8 and p. 17 (experiments): `f_i` includes `(mu/2)||x||^2`, batch 128 without replacement, `g_0 = 0`, `eps = 1/(2n)` | loose (F1). The file mixes the law half and half with the uniform law instead of clipping it (same floor `1/(2n)`); it refreshes the law every T updates instead of at every step; and it uses the law inside a **SAGA** estimator in the rank-32 metric, where `||stored gradient||` is not the variance-minimizing law (that would be the norm of `grad f_j(x) - s_j`). Only "a law built from the norms of stored gradients" is common. The file implements protocol A1.4 (d) as worded |
| "It is cs_saga.py with the curvature factor (weight) replaced by the squared norm of the row (the stored gradient norm)" | `cov32_nus.py` l. 2-3; `cov32_srg.py` l. 3 | `cs_saga.py` l. 27-28 against l. 25-26 of the two files | right: the fixed options differ only in `law` (`curv`, `lip_x2`, `gradnorm`) |
| "curvature weights (Xu et al.)" | `cs_saga.py` l. 34-35 | p. 11, Theorem 11: block norm squares `r_i = ||A_i||_F^2`; p. 15, GLMs: `A_i = sqrt(psi''(x_i^T w)) x_i^T`, hence the weight `psi'' ||x_i||^2`, for sub-sampling the **Hessian** of a Newton method | loose (F15). Xu et al.'s weight is curvature times `||x_i||^2`, the engine's `curv_x2`. `cs_saga`'s law `curv` is `kappa_i = 1 - ||p_i||^2` alone, used to sample gradients; `panel_judges.md` l. 269 says the same |
| "whitened polar step (Mousse, Alg. 1)" | `wp_saga_muon.py` l. 32-33 | p. 5, Algorithm 1: momentum; exponential moving averages of `G G^T` and `G^T G`, trace-normalized and damped; whitening on both sides with power -1/4; Newton-Schulz; un-whitening with the same factors; renormalization to `gamma U/||U||_F` | loose (F15): same structure (whiten, polar, un-whiten). The study's step uses the sketched data covariance on the feature side only, with exponent 1/2, no renormalization and no momentum |

What the code does, against the docstrings:

| claim | where it is made | how it was checked | verdict |
|---|---|---|---|
| `q_i = (1/2) a_i/sum(a) + (1/2)/n` with `a_i = ||x_i||^2` (nus) or `||R_i|| ||x_i||` (srg) | docstrings l. 1-3; `_wcs.py` l. 236-248, 303-324 | `scripts/enum_check.py`: n = 6, K = 3, laws `lip_x2`, `gradnorm`, `curv`, b = 1 to 4, law and q against the formulas | measured: equal to within 0 to 2.8e-17; `n min q = 0.5` |
| weights `1/(n q_i)`; the estimator is unbiased | docstrings; `_wcs.py` l. 250-256 (weights), 263-267 (draws), 375-378 (estimator) | the same script: exact enumeration over all ordered b-tuples of independent draws, expectation of `omega` against the exact gradient; chi-square of 10^6 inverse-CDF draws | measured: largest relative error 3.2e-15; chi-square 2.27 for 5 degrees of freedom |
| the law is recomputed every `T = max(1, round(n/(20 b)))` updates (`gradnorm`); `lip_x2` is fixed | `_wcs.py` l. 37, 221, 314-324; README l. 329 | `scripts/refresh_check.py`: n = 200, b = 2, T = 5 | measured: q recomputed at updates 0, 5, 10, 15, 20 and unchanged in between; each weight equals multiplicity/(n q in force). T = 6 on digits (b = 16), 23 on MNIST (b = 128, arithmetic) |
| costs: distinct rows charged once; the law costs no gradient (no projection for `lip_x2`, `gradnorm`) | README l. 331 | `scripts/accounting_check.py`: digits, b = 16, 2 passes, declared options | measured, both files: 112 updates, 3,581 gradients = 1,797 (table fill) + 1,784 (distinct rows) + 0 (projection); 1.0 matrix pass (sketch); memory 27,878 floats; final gaps 7.75e-2 (nus), 6.65e-2 (srg) |
| engine tests | README Sections 7 and 9 | `python3 adam/bench/check_wcs.py --tests T3` (47.6 s, log `out/t3.log`) | measured: PASS on T3, T3-control and T3-sys, 0 failures; reproduces the README figures. T3 does not cover `lip_x2`; T4 runs `cov32_nus` only with `_law = lip_m2, _rank = 8` (`check_wcs.py` l. 236) and does not run `cov32_srg` (F3). The enumeration above covers both declared laws |
| effect of the metric constants (judges' form) against the Euclidean ones (file) | F2 | `python3 adam/bench/run.py one --dataset digits --b 16 --method cov32_nus --cfg '{"lr": LR, "delta": 2.34596859566291[, "_law": "lip_m2"]}' --seed S --passes 30 --stop-gap 1e-6`, LR = 4 and 16, S = 10 and 11 | measured, untuned and mixed. At lr 16, the final gap after 30 passes is 1.07e-4 and 0.90e-4 with `lip_m2` against 3.10e-4 and 3.02e-4 with `lip_x2`, but 1e-3 is reached at 19.0 and 18.0 passes against 16.0 and 16.0 (`lip_m2` pays 1.6 passes for the projection). At lr 4, `lip_m2` is slightly behind (gaps 8.5e-4 and 7.9e-4 against 7.0e-4 and 7.2e-4) |

## Part B: the five variant files and their parents

Not redone: what `bench_check_sources.md` records (lsvrg against Algorithm 1 p. 4 and Theorem 3.5 p. 5; lkatyusha
against Algorithm 2 p. 5 and Theorem 4.6 p. 6; nus_saga against 1504.04406 pp. 6-7). Another reader checked the code
of the five files at 23:33 to 23:58 (`bench_check_variants.md`) without rereading the paper; its findings V1 to V10
are not repeated here.

| claim | where it is made | where the source was read | verdict |
|---|---|---|---|
| Algorithm 2: `x^k = theta_1 z^k + theta_2 w^k + (1 - theta_1 - theta_2) y^k`; `g^k = grad f_i(x^k) - grad f_i(w^k) + grad f(w^k)`; `z^{k+1} = (eta sigma x^k + z^k - (eta/L) g^k)/(1 + eta sigma)`; `y^{k+1} = x^k + theta_1 (z^{k+1} - z^k)`; `w^{k+1} = y^k` with probability p; `eta = theta_2/((1 + theta_2) theta_1)`, `sigma = mu/L` | `lkatyusha.py` l. 7-13; restated through `SPEC["source"]` by `lkatyusha_mu`, `lkatyusha_sr` (code l. 46-50, 55-57, 61-65) and `lkatyusha_cov_sr` | 1901.08689v2 p. 5, Algorithm 2 | right, symbol by symbol. The source's reference update takes `y^k`, the point before the step, as the code does |
| Theorem 4.6: `theta_1 = min(sqrt(2 sigma n/3), 1/2)`, `theta_2 = 1/2`, `p = 1/n` | `lkatyusha.py` l. 14 | p. 6 (Lemma 4.5 with `sigma = mu/L` and the same `eta`; Theorem 4.6) | right. The minibatch form `sqrt(2 sigma/(3p))` with `p = b/n` is the study's own and is stated as such (`lkatyusha.py` l. 17-20) |
| Theorem 3.5: `eta = 1/(6L)`, `p = 1/n` | `lsvrg.py` l. 8 | p. 5 | right |
| the published form takes `mu = lam` | `lkatyusha_mu.py` l. 4-5; `lkatyusha.py` l. 21, 26 | p. 7: `f_i(x) = log(1 + exp(-b_i a_i^T x)) + (mu/2)||x||^2`, so mu is the regularizer weight | right |
| "lam is only a lower bound of the strong convexity" | `lkatyusha.py` l. 25; `lkatyusha_mu.py` l. 5; `lkatyusha_sr.py` l. 6-7 | mathematics (the data term is convex); p. 2, Section 2: "even when an estimate is available, as is the case in regularized problems with an explicit strongly convex regularizer, the estimate can often be very loose" | right; p. 2 is the source's own remark and could be cited |
| tuning mu is "a practice of accelerated methods" | `lkatyusha_mu.py` l. 30 | not in 1901.08689v2 (pages 1 to 14); no other source is named | no source given (F11) |
| "experiments with these values (page 7)"; "Section 5 (page 7): the experiments use these values" | `lkatyusha.py` l. 14-15, 57; `lsvrg.py` l. 8, 52; restated by `lkatyusha_mu`, `lkatyusha_sr`, `lkatyusha_sr1`, `lsvrg_sr` through `SPEC["source"]` | p. 7 begins Section 5 (setting; L-Katyusha plotted at `y^k`; "n computations of grad f_i(x) equals one epoch"); Figure 3 (p. 7) compares five values of p. p. 8: "All parameters of the methods were chosen as suggested by theory. For L-SVRG and L-Katyusha they are chosen based on Theorems 3.5 and 4.6, respectively" | page slip: the sentence is on page 8 (F9) |
| the recorded iterate `y^k`; `f(y^k)` is in the Lyapunov function, eq. (13), page 5 | `lkatyusha.py` l. 27-28 | p. 5, eq. (13); p. 7 ("`||y^k - x*||^2` for L-Katyusha") | right |
| "not a form printed in the source" (the residuals of the reference point kept) | `lsvrg_sr.py` l. 10; `lkatyusha_sr.py` l. 9; `lkatyusha_cov_sr.py` (source string) | pp. 2, 4, 5: the estimator recomputes `grad f_i(w^k)`. p. 5: "the reference point w^k (at which a full gradient is computed)"; "L-SVRG calls the stochastic gradient oracle in expectation O(1 + pn) times in each iteration". p. 7: "we position our loopless methods for applications where the high memory requirements of SAGA prevent it to be applied". Text search of the 14 pages for "stor", "memory", "table": nothing on keeping `grad f_i(w^k)` | right. The stored-residual forms use the SAGA-sized memory that the source positions itself against (F12); README Section 12 states the n K floats |
| same iteration as the parent, b instead of 2b gradients per update | docstrings of `lsvrg_sr`, `lkatyusha_sr`, `lkatyusha_cov_sr`; `lkatyusha_mu`, `cov_saga_box2` ("same algorithm and code") | `scripts/variants_check.py`: digits, b = 16, seed 10, the first 300 updates, equal constants, counted primitives wrapped | measured, an independent replication of `bench_check_variants.md` Section 1. Largest relative difference of the iterates: 1.0e-17 (`lsvrg_sr`), 4.2e-16 (`lkatyusha_sr`, mu = 16 lam), 0 (`lkatyusha_mu`), 2.6e-16 (`lkatyusha_cov_sr`), 0 (`cov_saga_box2`). Residual rows 4,800 against 9,600, and 6 refreshes charged n each in both, so 15,582 against 20,382 gradients. `lkatyusha_mu` and `cov_saga_box2` charge exactly as their parents |
| "lkatyusha_cov would need 23.2 instead of 34.4 median passes" (checker of the added baselines) | `lkatyusha_cov_sr.py` l. 5-7; README l. 610-611 | every file of `paper/adam/notes/`; `paper/adam/process/STATUS.md` (entry of 23:24): no record by that checker | cannot be checked from the repository (F14). Consistent with the digits ratio 48.65/72.0 = 0.676 in `bench_check_variants.md` Section 6 |
| "there with delta = 2 lam" | `cov_saga.py` l. 39-40, restated by `cov_saga_box2.py` l. 32 | `paper/neurips/appendix_copied.tex` l. 328 only names "B-SAGA in the feature-covariance metric", with no damping; `muon/experiments/families.py` l. 84-91 (the paper's family): metric `(c_l Sigma_hat + lam I)^-1` with `c_l` on the grid 2^-4 to 2^3 | not in the cited source (F13). There `delta = lam/c_l` is tuned; 2 lam is one value of the grid |
| "Amendment 2 of the protocol" | `lkatyusha_mu.py` l. 9; README l. 588; `cs_saga.py` l. 13 and `wp_saga_muon.py` l. 12 (both changed at 23:55) | `paper/adam/process/BENCH_PROTOCOL.md` (last modified 22:03): only "### Amendment 1" (l. 126); A1.3 (l. 151) and A1.12 (l. 218) announce Amendment 2 | does not exist (F10 = V5 of `bench_check_variants.md`, now also in two arm files) |
| `cov_saga_box2`: box lr 4, delta 10 x mean eigenvalue, "the search box of the study's linear candidates" | `cov_saga_box2.py`; README l. 590-595 | `_wcs.py` l. 79 (`LR_LINEAR = 4.0`, `DELTA_MULT_CENTER = 10.0`) | right, by copy (see V7 of `bench_check_variants.md` for the arm that has since left it) |

## Part C: `adam/bench/sklearn_ref.py`

Sources: installed scikit-learn 1.6.1, `sklearn/linear_model/_logistic.py` and `sklearn/linear_model/_sag.py`, read in
the code. The compiled `sag_fast` module was not read.

| claim | where it is made | how it was checked | verdict |
|---|---|---|---|
| scikit-learn minimizes `C sum_i loss_i(W) + (1/2)||W||_F^2`; `C = 1/(n lam)` gives `F(W)/lam` | `sklearn_ref.py` l. 6-7, 57 | algebra. `_logistic.py` l. 363 (`sw_sum = n_samples`), l. 447 and 473 (lbfgs, newton-cg: `l2_reg_strength = 1.0 / (C * sw_sum)` = lam), l. 537 (sag, saga: `alpha = 1.0 / C`, divided by n inside `sag_solver`) | right. Measured (`scripts/internal_obj.py`, digits): scikit-learn's internal objective **equals F**, not F/lam (difference 0.0 multinomial, 1.1e-16 binary), so its tolerances act on F itself |
| K >= 3: multinomial loss, `coef_ = W`. K = 2, "multinomial": `W = [-coef_; coef_]`. K = 2, "binary": `C = 2/(n lam)`, `W = [-v/2; v/2]` | l. 8-13, 57-72 | `python3 adam/bench/sklearn_ref.py check` (3.9 s, log `out/sk_check.log`); `scripts/gauge_check.py` | measured: F at scikit-learn's solution minus F at the Newton-polished minimizer is at most 1.07e-13; objective ratio 1.000000000000000 (multinomial) and 2.0 (binary). The K = 2 multinomial iterates satisfy `w0 = -w1` to within 4.6e-15 for the four solvers at max_iter 1 to 10 |
| no intercept; the same scaled features | l. 59, 65 | code: `fit_intercept=False`, `prob._X`, `prob._y` (the harness's arrays) | right |
| "max_iter ... with tol = 0 (the iteration cap binds)" | l. 18 | stored `pendigits/_sklearn_ref.json`: newton-cg at max_iter 20 stops at n_iter 14. `scripts/skrun_probe.py`: newton-cg with tol = 0 ends on a line-search failure | not always (F7). The rows keep both max_iter and n_iter, so they are right |
| "one epoch = n component gradients, i.e. one pass, plus the table fill" | l. 21-22 | `_sag.py` l. 286, 292, 297: the gradient memory, its sum and the "seen" flags start at zero | wrong: there is no table fill, so one epoch is one pass (F5) |
| only sag/saga iterations are comparable with passes | l. 21-23 | `_logistic.py` l. 451-470 (lbfgs: n_iter counts L-BFGS iterations; up to `maxls = 50` line-search evaluations each are not counted), l. 475-484 (newton-cg: CG products not counted) | right |
| seconds and epochs "to each target" | l. 159-170 | code: the first value of `MAX_ITERS = [1, 2, 3, 5, 10, 20, 30, 50, 100, 200]` whose final gap is below the target; each fit restarts from 0 | upper bounds on a coarse grid (F7). Example: phishing saga reaches 1e-6 at max_iter 20 but not at 10 (gap 1.276e-6 at 10) |
| the output stays out of the method tables | l. 29-30 | `headline.py` l. 390 (`build_roster`) and l. 413 (the `Tree` loader) skip files whose name starts with "_"; `self.sklearn` (l. 453-455) is used only by `sklearn_block` (l. 931-959, called at l. 1015; it prints "INDICATIVE ONLY, never in a denominator") and by `status` (l. 1089); `run.py` l. 467 skips "_" files too | **confirmed: it cannot enter a denominator**. Against the registered protocol, see F4 |
| where results go | l. 181-184 | `scripts/skrun_probe.py` with `ADAM_BENCH_OUT` outside the repository | the file is written, then `ValueError` at l. 184 (`f.relative_to(core.ROOT)`) (F6) |

## Findings (most severe first)

**F4 (unfair-for, in favour of the candidate) `adam/bench/headline.py`, `adam/bench/sklearn_ref.py`: scikit-learn
is kept out of every denominator, while the registered protocol counts it as a published method.**
- Evidence. Protocol Section 6 opens with "A candidate is compared with all of the following". Item 11 is
  "scikit-learn's `LogisticRegression` (solvers saga, sag, lbfgs, newton-cg) on the same objective, in seconds and
  epochs, ... (compiled code: time comparison indicative only)". A1.3 defines *published* as "the methods of
  Section 6, as registered". `headline.py` l. 935 prints "never in a denominator". Its notes N1 to N10 (l. 109-151)
  say nothing about scikit-learn, although its docstring (l. 28-29) promises the reading least favourable to the
  candidate where the protocol is silent. No amendment records the exclusion.
- Size (derived from stored files). On phishing, a held-out dataset, the tuned table of
  `python3 adam/bench/headline.py table --group all` gives `sketchysaga_ssn` as the best published method at 1e-6,
  with 17.01 [14.01, 20.01] passes (10/10). Scikit-learn's saga (b = 1, one run) has gap 1.276e-6 after 10 epochs
  and 5.6e-9 after 20 (1.8e-4 after 5). Log-linear interpolation on either side of epoch 10 puts the crossing
  between 10.2 and 10.5 epochs, so 11 epochs. For sag and saga one epoch is exactly one pass (F5).
- Consequence. Read as registered, the phishing denominator (i) would be about 11 instead of 17.01, about 1.5 times
  smaller. That moves the candidate's phishing ratio by the same factor and a 13-dataset geometric mean by about 3 %.
  Only phishing and pendigits have a scikit-learn file, and pendigits has no published cell yet.
- Mitigations. Scikit-learn runs at b = 1 while the headline setting names b = 128. Its lbfgs and newton-cg
  iterations are not passes. It is a single run, not a median over ten seeds. These reasons may justify the
  exclusion, but they are not written anywhere.
- Proposed fix. Either (a) record the exclusion and its reasons in Amendment 2 and in a note of `headline.py`, and
  print each dataset's scikit-learn sag/saga epochs next to denominator (i); or (b) count sag/saga epochs in
  denominator (i), as the protocol is worded. Under (b), a sweep with max_iter = 1, 2, ..., 100 costs seconds in
  compiled code and would replace the bounds with exact counts. The orchestrator decides.

**F2 (unfair-against, possible) `adam/bench/methods/cov32_nus.py` l. 1-3, 25: the "Lipschitz" weights are the
Euclidean `||x_i||^2`, not the Lipschitz constants in the metric where the step is taken.**
- Evidence. Judges' recommended protocol, `panel_judges.md` l. 375: "Schmidt et al. 2015 non-uniform SAGA in the
  metric, with fixed Lipschitz weights `L_i = ||x_i||_M^2/2`". Protocol A1.4 (c): "fixed Lipschitz weights ... in
  the rank-32 metric". The engine offers that law (`lip_m2`, charged `n r/(2K)` gradients once, 1.6 passes at rank
  32 with K = 10). README Section 9 gives no reason for choosing `lip_x2`.
- What Schmidt et al. prove. Proposition 1 (a) gives the same guarantee for any law with `p_min > 0`; the advantage
  of Lipschitz sampling (b) needs the constants of the geometry in use (p. 7).
- Measured (digits, untuned, two seeds): see the last row of the Part A code table. At lr 16, `lip_m2` ends 30
  passes with a gap 3 times smaller, after paying 1.6 passes up front. At lr 4 it is slightly behind.
- Consequence. Study baseline (c) in the metric may be weaker than the form the judges asked for. It enters
  denominator (ii).
- Proposed fix. Add a file with `law lip_m2` as a second study baseline (the engine and T4 already run that law),
  or record why `lip_x2` was preferred. In the source string, give pages 6 (mixture, for SAG) and 7
  (Proposition 1 (a)).

**F1 (doc) `adam/bench/methods/cov32_srg.py` l. 29-31: "of the SRG type" overstates the link with arXiv:2103.12293.**
- Evidence: the Part A table, row "stored-gradient-norm law". SRG uses a clipped law that minimizes the variance of
  a plain importance-sampled SGD step (p. 3, eq. (10) p. 4), recomputed at every step. Its p. 7 considers the
  mixture with the uniform law and sets it aside for lack of guarantees. The file mixes half and half (floor
  `1/(2n)`, the same as SRG's `eps`), refreshes every T updates, and uses the law inside a SAGA estimator. With a
  control variate, `||s_j||` is not the variance-minimizing law.
- Consequence: a reader may take the baseline for SRG. The numbers are those of the protocol's A1.4 (d) wording.
- Proposed fix (README or Amendment 2, the file stays unedited): "a law built from the norms of the stored gradients
  (in the spirit of SRG, arXiv:2103.12293, which clips instead of mixing and takes plain importance-sampled SGD
  steps), used here in a SAGA estimator".

**F5 (doc) `adam/bench/sklearn_ref.py` l. 21-22: "one pass, plus the table fill" is wrong.**
- Evidence: `_sag.py` l. 286, 292 and 297 initialize the gradient memory, its sum and the seen flags to zero; there
  is no fill pass.
- Consequence: one epoch of sag/saga is exactly one pass. The docstring makes scikit-learn look more expensive in
  passes than it is, which matters for F4.
- Proposed fix: delete "plus the table fill" (in the README or Amendment 2, if the file must stay unedited).

**F7 (doc) `adam/bench/sklearn_ref.py` l. 17-23, 159-170: the stopping rules and the meaning of "to target" are not
stated.**
- (a) Newton-cg with `tol = 0` stops on a line-search failure before the cap (pendigits: n_iter 14 at max_iter 20),
  so "the iteration cap binds" is not always true.
- (b) Epochs and seconds "to target" are those of the first value of a coarse max_iter grid. They are upper bounds:
  phishing saga is 20 on the grid, about 11 by interpolation. The seconds include the epochs after the target.
- (c) The meaning of `tol` differs by solver. For lbfgs, `gtol` is a projected-gradient bound on F
  (`_logistic.py` l. 461); for newton-cg, a gradient bound; for sag/saga, a relative coefficient change in the
  compiled code, which was not read.
- (d) No section of `adam/bench/README.md` describes `sklearn_ref.py`. Its description lives in its docstring and
  in `paper/adam/notes/bench_methods_fullbatch.md` Section 5.
- Proposed fix: one README paragraph stating (a) to (d).

**F9 (doc) `lkatyusha.py` l. 14-15, 57 and `lsvrg.py` l. 8, 52, restated by `lkatyusha_mu`, `lkatyusha_sr`,
`lkatyusha_sr1`, `lsvrg_sr`: "experiments with these values (page 7)".**
- Evidence: Section 5 begins on page 7, but the sentence saying that the parameters follow Theorems 3.5 and 4.6 is
  on page 8 of 1901.08689v2 (read).
- Proposed fix: "pages 7-8" (README or Amendment 2).

**F13 (doc) `cov_saga.py` l. 39-40, restated by `cov_saga_box2.py` l. 32: "there with delta = 2 lam" is not in the
cited appendix.**
- Evidence: `appendix_copied.tex` l. 328 names the family without a damping. The paper's code tunes `c_l` in
  `(c_l Sigma_hat + lam I)^-1` over 2^-4 to 2^3 (`muon/experiments/families.py` l. 84-91), i.e. `delta = lam/c_l`
  tuned.
- Consequence: none on the numbers (cov_saga tunes delta). The provenance sentence is wrong.
- Proposed fix: cite `families.py` and say that delta was tuned there.

**F10 (doc) Amendment 2 is cited and does not exist.**
- This is V5 of `bench_check_variants.md`, confirmed. Since 23:55, `cs_saga.py` l. 13 and `wp_saga_muon.py` l. 12
  also justify their new role "arm" by "Amendment 2 of the protocol (22 Dec 2026)". `BENCH_PROTOCOL.md` was last
  modified at 22:03 and has only Amendment 1.
- Proposed fix: write Amendment 2 before the freeze, including F1, F2, F4, F5, F9, F11, F13.

**F11 (note) `lkatyusha_mu.py` l. 30: "a practice of accelerated methods, not a form printed in the source" has no
source.**
- The source's own remark on p. 2 ("the estimate can often be very loose", for an explicit regularizer) supports
  the premise that `lam` underestimates mu. It does not support the practice of tuning mu. V1 of
  `bench_check_variants.md` shows that the tuned box excludes the published value where it is best.
- Proposed fix: cite p. 2 for the premise and drop "a practice of accelerated methods", or name a source.

**F14 (note) `lkatyusha_cov_sr.py` l. 5-7 and README l. 610-611: the estimate "23.2 instead of 34.4" has no record
in the repository.**
- The "checker of the added baselines" has no file in `paper/adam/notes/`. The ratio 0.674 is consistent with the
  measured digits ratio 0.676 (`bench_check_variants.md` Section 6). V10 there covers the cfg keys that this file
  ignores.
- Proposed fix: store that checker's record, or cite the command that derives the figure.

**F12 (note) the three `_sr` files: "not a form printed in the source" is confirmed.**
- The source recomputes `grad f_i(w^k)`, counts O(1 + pn) oracle calls per iteration (p. 5), and positions the
  loopless methods for settings where "the high memory requirements of SAGA prevent it to be applied" (p. 7). The
  stored-residual forms give up exactly that memory advantage (n K floats).
- README Section 12 states the memory. Saying in the README that this regime lies outside the one the source
  targets would complete the disclosure.

**F3 (note) `adam/bench/check_wcs.py`: the engine's tests do not cover the declared laws of the two study
baselines.**
- T3 does not run `lip_x2`. T4 runs `cov32_nus` only with `_law = lip_m2, _rank = 8` (l. 236) and does not run
  `cov32_srg`.
- My exact enumeration (Part A) fills the gap for unbiasedness and the law. The README validation text should not
  be read as covering them.

**F15 (note, outside the two Part A files) `cs_saga.py` l. 34-35 and `wp_saga_muon.py` l. 32-33: the attributions
to Xu et al. and to Mousse are loose (Part A table).**
- Xu et al.'s weight is `psi'' ||x_i||^2`, for Hessian sampling. `cs_saga`'s `curv` drops `||x_i||^2`.
- Mousse whitens on both sides from gradient statistics, to the power -1/4, with renormalization and momentum.
- Both files are now arms (no denominator), so this matters for the paper's related-work sentences, not for the
  headline.

**F6 (note) `adam/bench/sklearn_ref.py` l. 184: `f.relative_to(core.ROOT)` raises `ValueError` when
`ADAM_BENCH_OUT` points outside the repository.**
- The file is already written at l. 183, so only redirected runs (reviewers') crash, and only after the result is
  stored.

**F16 (note) venues not checked.** "AISTATS 2015" (README l. 471) and "ALT 2020" (`lkatyusha.py` l. 5, 56; `lsvrg.py`
l. 4, 51) are not printed on the arXiv PDFs: 1504.04406v1 p. 1 prints no venue, and 1901.08689v2 p. 1 prints
"Preprint. Under review.". They were not checked against the proceedings.

## Not checked

- SRG pages other than 1, 3, 4, 7, 8 and 17, and the minibatch estimator of El Hanchi and Stephens (2020) to which p.
  17 refers. Mousse pages other than 1 and 5. FISMO (named in `panel_judges.md`, not in the files). 1504.04406
  pages 4, 5, 8 and 11, which README Section 11 cites. Xu et al. pages other than 1, 11 and 15.
- A full `sklearn_ref.py run` on digits; any run on MNIST or a held-out dataset (the phishing figure of F4 is
  derived from the stored rows, not rerun). The compiled `sag_fast` stopping rule.
- A tuned comparison of `lip_m2` against `lip_x2` (F2), or of the mixed law against SRG's clipped law (F1).
- `lkatyusha_sr1.py` (outside the list; covered by `bench_check_variants.md`). The 23.2-pass estimate (F14). The
  venues (F16).
- Files changed after the SHA-256 listed above.
