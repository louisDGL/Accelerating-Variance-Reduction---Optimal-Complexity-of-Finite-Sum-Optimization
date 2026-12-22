# Benchmark baselines read against their sources (checker "sources")

Written on 2026-12-22, 22:23-22:43 CET, by an agent who wrote none of the harness or of the methods. Protocol:
`paper/adam/process/BENCH_PROTOCOL.md` (with Amendment 1). Every number below is from my own runs unless it says
"author". Tests and commands: `adam/bench/tests/test_sources.py` (sub-commands `unit`, `scan`, `promise`, `extra`);
logs of the four cluster jobs: `adam/results/logs/bench-check-sources-{scan-phishing,scan-a9a,promise,extra}.log`.

## 1. Changes I made (every one, with its reason)

| # | File | Change | Reason |
|---|---|---|---|
| C1 | `adam/bench/methods/sag_ls.py` | A trial point of the line search is now a forward pass through `prob.project` (charged b/2) with the labels read from residuals already charged; it was a call of `prob.residuals` (charged b). A non-finite current loss now skips the test. | The source's test needs function values only (Section 4.6, page 13, rendered page read). Amendment A1.7 (a) charges `X[idx] V` with r directions `len(idx) r/(2K)`, i.e. b/2 for the K logits. The old charge made the published default pay 2b per update instead of 1.5b. The author had listed the missing primitive. |
| C2 | `adam/bench/tests/test_classic.py` | `test_sag_line_search` rewritten for C1: the accepted constant is rechecked with a loss recomputed from the data, and the charge is asserted (b per gradient call, b/2 per trial). | The old test spied on `prob.residuals`, which no longer sees the trials. |
| C3 | `adam/bench/methods/table_adam.py` | Search-box centre of the cooldown q: 0.75 -> 0.85. The default (0.016, 0.75) is unchanged. | Amendment A1.6 (c): every method with a cooldown declares the same box (centre 0.85). The file predates the amendment. |
| C4 | `adam/bench/methods/saga.py` | Docstring and `SPEC["source"]`: the step 1/(3L) is now cited with its page. No code change. | I read it: Defazio, Bach, Lacoste-Julien, arXiv:1407.0202, Section 2, rendered page 2 ("when this step size gamma = 1/(3L) is used, our algorithm automatically adapts to the level of strong convexity"). The author had marked it unverified. |
| C5 | `adam/bench/tests/test_sources.py` (new) | My tests and scans. | Task. |

Consequences: the stored cells `adam/results/bench/scaled/main/{phishing,pendigits}/sag_ls.json` have a stale
**default** track (tuned track unaffected: no line search there). After C1, seeds 10-12: phishing 1e-3 in 11.0-12.0
passes (author, old charge: 15 [13, 16]), final gap 4.4e-6 to 5.1e-6, 1e-6 still not reached; pendigits 1e-3 in
63.0-64.0 (author: 85 [81, 86]), 1.502 b charged per update (1.003 trials per update). No `table_adam` cell was
stored. I did not rerun any stored cell (`run.py tune` writes files that are not mine).

Tried and NOT applied (refuted by my own run): a scale-aware default damping for SketchySAGA,
rho = 1e-3 x mean ||x_i||^2 (the paper's code works on rows of unit norm, so the literal 1e-3 is small on the scaled
track). Default step, seeds 10-12, passes to 1e-3 / 1e-6, literal against scaled rho: pendigits SSN 13-16 against
42-47 to 1e-6; MNIST NySSN 67-68 against not reached (gap 2.9e-6); phishing SSN 19-23 against 28-30 (but 5.5-6.5
against 10-14 to 1e-3); a9a: neither reaches 1e-6 (final gaps 1e-3 to 2e-2 both). The literal published 1e-3 stays.

## 2. SketchySAGA (arXiv:2309.02014v3), the most important baseline

Read on rendered pages (my own download): p. 8 (eq. (1)-(2), SSN, lambda_P by powering), p. 11 ("We recommend
setting rho = 1e-3 and r = 10", b_H = floor(sqrt(n))), p. 17 (Algorithm 4; b_g = 256 "for medium" datasets;
u = ceil(n/b_g) for logistic regression; practical step max{1/(2(nu n + lambda_P)), 1/(3 lambda_P)}), p. 18 (the
same step for SketchySAGA; the regularization kept out of the table), p. 39 (Table 10). Section 6 (p. 33, located by
text search): nu = 1e-2/n_tr, defaults everywhere. Line by line against `sketchysaga_ssn.py`: table and average at
zero, the two independent Hessian batches, P at the current iterate, the order g -> average -> table -> step, the step
rule, the refresh once per pass, rho >= nu: all as printed. Not from my own reading: the row normalization, the
reshuffled batches and the Nystrom construction come from the text copy of the public code saved by the method's
author; I did not download the code myself.

- **K classes: fair (numerical for K = 2, argued for K > 2).** Test U3: on a K = 2 problem the harness method equals
  my direct implementation of the paper's binary Algorithm 4 (eq. (2), nu = lam/2, rho/2, same batches) to 2.8e-16
  and 4.4e-16 over 9 updates, in both factorization branches, and its lambda_P equals the dense binary value to
  4e-16. The author had derived this without testing it. For K > 2 the full coupled Kd x Kd Hessian is eq. (1)
  applied as written; nothing in the paper contradicts it and no weaker surrogate is used.
- **Defaults are those of the paper**, with three declared differences: b_g = 128 (protocol) instead of 256; in the
  binary parametrization the default damping is 5e-4, not 1e-3 (factor 2 above; inside the tuned box); NySSN
  computes lambda_P with a short ARPACK basis (ncv 6, tol 1e-2).
- **It reproduces the paper's numbers in the paper's setting.** Table 10 (p. 39: SketchySAGA-NySSN, epochs to an
  absolute gap 1e-4, nu = 1e-2/n). My runs: rows of unit norm, lam = 2 nu, rho = 2e-3, b = 256, defaults, seeds 10-12,
  epochs = stochastic gradients / n: a9a 15.4-15.5 (paper 15), w8a 27.8-29.7 (paper 28), mushrooms 17.0-18.7
  (paper 20), phishing 13.1-14.0 (paper 71: not reproduced, 5 times faster here; the paper's preprocessing of each
  dataset is not in the PDF). Counted passes of the protocol: a9a 17, w8a 30-32, mushrooms 20-22, phishing 15-16.
  SSN in the same setting: a9a 7.5-9.0, w8a 23-25, mushrooms 15-18, phishing 11-12 epochs.
  So "high accuracy without tuning on a9a-type problems" holds in the paper's setting (unit rows, absolute 1e-4).
- **On the benchmark's scaled a9a the defaults fail** (my runs, seeds 10-12: SSN 1e-3 in 46-65 passes, final gap
  3e-3 to 2e-2; NySSN 1e-3 in 13-16, final gap 2e-3 to 3e-2), as the author reported. This is the preprocessing, not
  the implementation (U3 and Table 10 above): dividing one-hot features by their root mean square gives rows of
  very unequal norm, outside the paper's setting. It must be stated next to the scaled-track table, and the
  raw-track a9a cell (author: 7.5-9 passes with defaults) shown beside it.
- Charging: 2 b_H gradients per refresh plus matrix passes for SSN (dense Hessian blocks, eigenvalue on dense
  blocks: no gradient charge, consistent with Section 4 of the protocol); (r + ARPACK products) b_H for NySSN
  (a9a: 17.0 counted passes for 15.5 epochs).

## 3. The other methods, line by line

Rendered pages read by me (my own downloads; title and authors of nine of the ten arXiv identifiers checked through the API, arXiv:1504.04406 on its first pages only):

| Method | Source page read | Verdict |
|---|---|---|
| `saga` | arXiv:1407.0202 p. 2 (algorithm box, 1/(3L)); arXiv:1901.09401 p. 6 (Prop. 3.8 (iv), eq. (24)) | Faithful. The author's correction of L_b (L = smoothness of the whole objective) is right. |
| `sag_ls` | arXiv:1309.2388v2 p. 12 (Algorithm 2), p. 13 (Sections 4.5, 4.6) | Faithful: x <- (1 - alpha lam) x - (alpha/m) d with the memory updated first, m = samples seen, decay 2^(-1/n), threshold 1e-8, lam added after the search. Charge fixed (C1). L0 is the author's choice. |
| `lsvrg` | arXiv:1901.08689v2 p. 4 (Algorithm 1), p. 5 (Theorem 3.5) | Faithful: reference = iterate before the step, eta = 1/(6L), p = 1/n. |
| `lkatyusha` | same, p. 5 (Algorithm 2), p. 6 (Theorem 4.6) | Faithful to the published form (mu = regularizer). See G1. |
| `svrg_bb` | arXiv:1605.04131v2 p. 6 (Algorithm 2, eq. (3.2)) | Faithful. Page 12 (m = 2n) and Remark 3.3 not re-read by me. |
| `scaled_lsvrg` | arXiv:2206.00285v2 p. 9 (Algorithm 2), p. 29 (Appendix C) | Approximate, as its author says. The printed step 5 is indeed reversed; H^2 is the mean of per-sample squared gradients, beta_t and max(alpha, |D|) as printed. Pages 13, 14, 18, 19 (batch, beta, grid, J_0) not re-read by me. |
| `adamsaga` | arXiv:2307.12615v2 p. 7 (eq. (2), beta1 = 0.9, beta2 = 0.999) | Faithful (no bias correction, as printed; eps added). Page 4 not re-read. |
| `adam`, `table_adam` | code read; Kingma and Ba not reopened by me | Standard Adam with bias correction. C3 for the box. |
| `newton_cg_sub` | arXiv:1609.08502 p. 22 (eq. (5.3), zeta = 0.01, max_cg = 10, Armijo, full gradient) | Faithful. |
| `nus_saga` (A1.4 c) | arXiv:1504.04406 p. 6 (Section 5: mixed law, step (1/2)(1/L + 1/Lbar), 0.5 Lbar then 0.9 L_i), p. 7 (Proposition 1) | Estimator and table update are Proposition 1 (a) with the mixed law, each distinct example charged once. Minibatch form, fixed softmax constants and the default step are the author's (declared). Its self-test passes here (uniform law = `saga.py` to 0.0; Monte-Carlo mean of the estimator within 2.1e-3). Pages 4, 5, 8 not re-read; no wide scan. |
| `newton_cg`, `lbfgs`, `sgd`, `cov_saga`, `saga_muon` | code read; no external page to compare (book not opened, scipy, study's own) | Every evaluation is charged (n per value, s per subsampled product). |

Direct access to the data outside the primitives (grep of `_X`, `_y` in the method files): only
`newton_cg.full_value_residuals`, charged n by hand (declared by its author).

Unit tests (`test_sources.py unit`, about 10 s locally, all pass):
- U1, unbiasedness: after two fixed updates, the mean of the third iterate over all 220 batches (n = 12, b = 3)
  equals the iterate obtained with the full batch, relative difference 4e-16 to 1.3e-15, for saga, cov_saga, lsvrg,
  svrg_bb, lkatyusha, sgd, sketchysaga_ssn, sketchysaga_nys; for saga the full-batch update equals W - lr grad F(W)
  to 9e-18.
- U2, identical samples: lsvrg and svrg_bb follow gradient descent to 6e-17 over 8 updates. (Not an invariant of
  SAGA: its table mixes iterates; measured 1.7e-3, as expected.)
- U3: see Section 2.

## 4. Search boxes: wider scan on phishing and on a9a

`test_sources.py scan`: scaled track, lam = 1/n, b = 128, tuning seeds 0-1 with the tuner's stop rules and score;
one hyperparameter: 20 values, centre x ratio^e, |e| <= 9.5 (box |e| <= 3.5); two: 10 x 7 values, |e1| <= 4.5,
|e2| <= 3 (box 1.5 and 1). Every method has at most two tuned hyperparameters (`run.load_method` asserts it).

- Best value inside the declared box on both datasets: saga, sag_ls, lsvrg, svrg_bb, lkatyusha, saga_muon,
  adamsaga, scaled_lsvrg, adam, sgd, newton_cg_sub; cov_saga and sketchysaga_ssn on phishing.
- In the one-sided extension: table_adam (phishing: q = 0.9375; a9a: lr = 5e-4; before C3), sketchysaga_nys on
  phishing (rho 0.256: 25.5 passes against 25.51 in the box, no gain).
- Outside the box and its extension, a9a only: sketchysaga_ssn, best at (step 0.71, rho 4.1): 95.5 passes on the
  tuning seeds; the author's stored tune, found by the extension and refinement at (0.46, 0.256), has 81 [74, 92] on
  the reporting seeds, so nothing better was found outside. cov_saga, coarse wide best at (lr 0.0625, delta 0.016)
  with gap 1.0e-6 (no target); a finer scan (`extra`) finds 72.5 passes at (lr 0.5, delta 4), inside the box
  between coarse points, and the tuner's own refinement point (lr 0.42, delta 4) gives 82.5: the tuner is within
  14 % of the best I found. sketchysaga_nys: flat axis (rho clipped at lam), same gap 1.3e-6 inside the box.

## 5. Findings not fixed

- **G1, lkatyusha is the published form but a weak "tuned" form.** With mu = lam it fails 1e-6 on both datasets
  (my coarse scan: best gap 8e-3 on phishing, 3.3e-4 on a9a). With mu scanned too (`extra`, tuning seeds): 1e-6 in
  65.4 passes on phishing (L = 0.54, mu = 64 lam) and 84 on a9a (L = 2.9, mu = 64 lam); mu = 16 lam gives gaps
  3.3e-6 and 4.8e-6. Tuning (L, mu) is within the two-hyperparameter rule, but the box (mu centre about 16-64 lam,
  L centre about L_b/64) would be chosen after looking at phishing and a9a: the orchestrator's decision. It would
  not change the best published method on these two cells (sketchysaga_ssn 17, cov_saga 21 on phishing, authors).
- **G2, scaled a9a and SketchySAGA defaults** (Section 2): to be stated next to the table.
- **G3, phishing in Table 10** (71 epochs in the paper, 13-14 here): unexplained.
- **G4, methods of Amendment A1.4 and candidates** (`saga_muon_rr`, `cov32_*`, `table_adam_white`,
  `lkatyusha_cov`, `cs_saga`, `wcs_*`, `wp_saga_muon`): not in the summaries given to me, not read. Only
  `nus_saga`, the one *published* method among them, was read against its source (Section 3).
- **G5**: `lsvrg.py` and `lkatyusha.py` load `saga.py` by path for L_b; a change there changes their defaults
  (reported by their author; no shared helper in the core).

## 6. Not checked

Seconds and the timing protocol; memory figures; `adam/bench/sklearn_ref.py`; Nocedal-Wright, the L-BFGS-B papers,
Robbins-Monro, Kingma-Ba (not opened by me); the public PROMISE code (second-hand text copy only); wide scans on
datasets other than phishing and a9a, on other seeds, at lam = 1e-2/n, on the raw track, or at b other than 128;
SketchySAGA for K > 2 against an independent implementation (only K = 2); sparse data for any method; the stored
result files (I reran no stored cell).

## 7. Ready for the benchmark?

Ready: saga, sag_ls (after C1; rerun its default track), lsvrg, svrg_bb (faithful; unstable at lam = 1/n, report
as such), lkatyusha (published form; see G1), saga_muon, cov_saga, adamsaga, table_adam (after C3), adam, sgd,
sketchysaga_ssn and sketchysaga_nys (with the statement G2), lbfgs, newton_cg, newton_cg_sub.
Ready with its label "approximate": scaled_lsvrg (Adam preconditioner of the analysis, alpha and beta fixed).
Ready as far as I read it (estimator and sampling law; no wide scan of its box): nus_saga.
Not cleared by me: the other A1.4 methods (G4) and `sklearn_ref.py`.
