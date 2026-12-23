# Second round, lineage stepfree: the step law without tuning (round 1 of the lineage)

Written on 23 Dec 2026 from 22:40, as the work went. Every figure on the stage A datasets is a **development
result** (protocol, Amendment 4, A4.2). Status labels: proved, derived, numerical, heuristic, open, refuted. Kinds
of figures: "one run", "tuning seeds" (seeds 0 and 1, design runs), "ten-seed median of the registered procedure"
(mine or the evaluator's: said each time). Files: `adam/dev2/stepfree/` (engines, method files, scripts, printed
outputs under `outputs/`). All runs were made in the private copy of the lineage, on the cluster.

## 0. Overview (state at 23:00, being completed)

**Published step laws without a tuned step, as methods to beat (submitted to the evaluator at 22:53, label
published).** `sf_prodigy` (Prodigy, Adam version), `sf_dog` (DoG), `sf_sfadam` (Schedule-Free AdamW); one engine
`_sf_pub.py`; formulas read on the rendered pages (Section 1). None uses a table: on these problems they are
minibatch methods, and the smoke runs (one run, seed 0, 6 passes) end at gaps of 4e-4 to 2e-2 on mushrooms and
1e-2 to 2e-2 on rcv1. The evaluator's cells will say whether any reaches 1e-6.

**The step law for table-fed Adam: what is established so far.**
1. (numerical, tuning seeds) A step normalized by the largest eigenvalue of the preconditioned batch Hessian,
   `eta_t = c / lam_t` (module `_sf_law.CurvatureLaw`, one charged Hessian-vector product on the batch every 8
   updates), does NOT make the step a universal number on `adam_visit`: the best `c` is 0.2 on mushrooms (0.4
   diverges), 0.2 to 0.4 on ijcnn1, 0.4 to 0.8 on connect4, 3.2 to 6.4 on seismic, 6.4 or more on codrna
   (Section 2.2). The curvature alone does not set the step of a table-fed Adam.
2. (numerical, one run per cell) The table gives the variance of the estimator at no charge
   (`_sf_law.batch_variance`), and at the tuned configurations of `adam_visit` the run sits in a regime where the
   single-step estimate is mostly noise: `sigma2 / |g|^2_P` is between 0.7 and 1.0 on eight of nine datasets, and
   `sigma2 / |mhat|^2_P` between 9 and 16 on six of them, where pure noise would give 19 = (1 + beta1)/(1 - beta1)
   (Section 2.3). Halving the tuned step lets this ratio fall over the passes; doubling it pins it near the noise
   value. mushrooms is the exception (ratio 0.1 at the tuned step; a doubled step diverges with the ratio still
   below 1).

(Sections below are filled as the results arrive.)
