# Benchmark baselines, group "adaptive" (cov_saga, adamsaga, table_adam, scaled_lsvrg, adam, sgd)

Written 22 Dec 2026 (21:41-22:10 CET) by the implementing agent. Protocol: `paper/adam/process/BENCH_PROTOCOL.md`.
Files: `adam/bench/methods/{cov_saga,adamsaga,table_adam,scaled_lsvrg,adam,sgd}.py`, test
`adam/bench/tests/test_adaptive.py`. No result file of the benchmark was written (the test runs the protocol's search
in memory and prints). Sources opened through the arXiv API (metadata) and read on pages rendered with
`pdftoppm -r 110` (PDFs under the temporary directory, not in the repository).

## Test commands and what they measure (status: numerical)

- `python3 adam/tools/cluster.py submit -c 16 -t 25 -n NAME -- python3 adam/bench/tests/test_adaptive.py --datasets D`
  (D = phishing, then pendigits; scaled track, main lam, b = 128): the 24-configuration search of `run.py tune`
  (same grids, edge extension, tuning seeds 0-1, early stop and score, run.py's own functions), then the selected
  configuration on seeds 10-14, full budget. Criterion: 1e-6 reached by >= 3 of 5 seeds (1e-3 for adam, sgd).
- `... test_adaptive.py --no-tuning --mnist`: n3 reproduction on MNIST (below). Each job took under 30 s on 16 cores.

Passes to the target, median [min, max] over seeds 10-14 (reached/5); `-` = not reached by any seed in 100 passes.

| method | phishing: selected | 1e-3 | 1e-6 | 1e-9 | pendigits: selected | 1e-3 | 1e-6 | 1e-9 |
|---|---|---|---|---|---|---|---|---|
| cov_saga | lr 4.757, delta 1.000 | 7.0 [6.5, 7.5] | 21.0 [14.0, 36.0] | 46.0 [32.0, 62.0] | lr 19.03, delta 0.397 | 7.0 [6.5, 8.0] | 18.0 [18.0, 20.0] | 33.0 [32.0, 35.0] |
| adamsaga | lr 0.001297 | 20.0 [20.0, 20.0] | - | - | lr 0.1396 | 10.0 [10.0, 11.0] | 30.0 [28.0, 32.0] | - |
| table_adam | lr 0.003364, q 0.921 | 7.5 [7.5, 7.5] | 53.0 [47.0, 56.0] | - | lr 0.05382, q 0.843 | 12.0 [11.0, 12.0] | 28.0 [27.0, 29.0] | 49.0 [48.0, 50.0] |
| scaled_lsvrg | eta 0.1001 | 15.4 [13.0, 15.4] (4/5) | - | - | eta 0.4341 | 99.3 (1/5) | - | - |
| adam | lr_0 0.02468 | 18.0 [12.0, 19.0] | n/a | n/a | lr_0 0.6640 | 53.0 [49.0, 62.0] | n/a | n/a |
| sgd | lr_0 0.8004 | 17.0 [9.0, 17.0] | n/a | n/a | lr_0 55.06 | - | n/a | n/a |

Configurations run (of which edge extension): phishing 24 (0), 24 (0), 28 (4), 24 (0), 24 (0), 28 (4); pendigits
34 (10), 28 (4), 28 (4), 24 (0), 28 (4), 28 (4), in the order of the table. No selected value sits at the end of
the values tried. Default track (5 seeds): table_adam (0.016, 0.75): phishing 1e-3 in 6.5 [6.0, 6.5], 1e-6 not
reached; pendigits no target. adam lr_0 = 1e-3: 1e-3 reached on neither dataset.

**Criterion of the task not met by three cells, none of them an implementation error as far as I could check:**
adamsaga on phishing (slow, not a plateau: seed 10 at the selected step has gap 9.2e-6 at 96 passes; no step of the
search reaches 1e-6 on both tuning seeds); scaled_lsvrg on both (below); sgd on pendigits (gap 1.85e-3 at 91 passes
with the selected lr_0; the schedule lr_0/(1 + t/t_0) is too slow there). For comparison, the harness's own `saga`
on pendigits, seed 10: lr = 0.3, 1, 3 give 1e-3 at -, 67, 23 passes and never 1e-6: pendigits (K = 10, d = 16, lam =
1/n) is hard for every Euclidean method; the methods that pass it there rescale coordinates (Adam-type) or use Sigma.

## (a) cov_saga: faithful (to the study's family)

Source: family `cov-SAGA` of `adam/experiments/n3_mnist.py` (`run()`, kind "cov", `cov_factor(delta, -1)`):
`W <- W - lr omega (Sigma + delta I)^-1`, `Sigma = X^T X / n`, omega the SAGA table estimator of `core.saga_run`.
Sigma through `prob.weighted_gram()` (1 matrix pass, charged), `eigh` inside the run (timed). Dense only. Memory
`nK + Kd + d^2`. Tuned: lr (centre 2 = inverse of the curvature bound 1/2 of the data term in the metric, a
dimensionless step) and delta (centre trace(Sigma)/d, free, = 1 on the scaled track). Default: None (no published
rule). Check: at n3's MNIST selection (8.192, 1.6) the passes to the paper's absolute gap 1e-6 on seeds 10-14 are
20, 19, 20, 19, 19 in the harness and in n3's stored runs (identical; harness default remean, 65-pass budget).

## (b) adamsaga: faithful to eq. (2), one stated guard

Source: Batardiere and Kwon, arXiv:2307.12615v2, Section IV, eq. (2) and "beta1 = 0.9, beta2 = 0.999 for Adam",
rendered page 7; experimental setting (minibatches 10 or 1, step scanned on the grid of the other methods, no ridge
term, no default step) page 4. Update `m = b1 m + (1-b1) g`, `G = b2 G + (1-b2) g^2`, `W -= eta m / (sqrt(G) + eps)`,
g = SAGA estimator, constant eta, no bias correction, no gauge projection (both as printed). Tuned: eta, centre 1e-3
(Adam's default step). Default: None (the source gives none). Deviations: (1) eq. (2) prints `G^{-1/2}` with no eps;
eps = 1e-8 of Kingma and Ba (Algorithm 1, page 2) is added as the guard where G = 0; (2) the SAGA estimator is the
harness's minibatch one (b = 128, exact gradient of the ridge term). n3's family "AdamSAGA" differs (bias corrections
and gauge projection): not comparable with this file.

## (c) table_adam: faithful (to the study's family)

Source: family `Adam(0.7,0.7)` of n3 (kind "adam", cooled): `S = gauge(lr_0 q^(t b/n) mhat/sqrt(vhat))`, beta1 =
beta2 = 0.7, eps = 0 (0/0 -> 0), bias corrections; arithmetic copied (`adam_ratio`). Tuned: lr_0, q, box centred on
n3's MNIST selection (0.016, 0.75) (as saga_muon is centred on the paper's selection; a constant: the step of a
sign-like method is a length per coordinate). Default: that selection. Check: at (0.016, 0.75) on MNIST the passes
to the absolute 1e-6 are 23 on all five seeds, as in n3's stored runs.

## (d) scaled_lsvrg: approximate (fixed alpha and beta where the paper tunes them; reasons below)

Source: Sadiev et al., arXiv:2206.00285v2: Algorithm 2 (page 9); Adam preconditioner (Appendix C, page 29):
`D_t^2 = beta_t D_{t-1}^2 + (1-beta_t) H_t^2`, `beta_t = (beta - beta^(t+1))/(1 - beta^(t+1))`, `H_t^2` = batch mean
of the squared per-sample gradients at w_t, `D_0^2` the same on `J_0` at w_0, `Dhat = max(alpha, |D|)`; step
`w <- w - eta v / Dhat`. Fixed: beta = 0.999 ("a good starting point in general", page 14); alpha = 1e-3 (middle of
the grid {1e-1, 1e-3, 1e-7} of Table 4, page 18); |i| = |J| = b (batch fixed to 128, page 13); |J_0| = 100 (page 19);
p = b/(n+b) (the p = 1/(n+1) of Corollaries 3-4, pages 9-10, at batch b). Costs: 1 pass at start (D_0 reuses its
rows), 2b per step for v, b for the independent preconditioner batch, n per snapshot refresh: about 4b per update
against b for SAGA. Tuned: eta, centre `D_typ/(3 L_b)` (preconditioner size at W_0 over the cheap L_b of saga.py).
Default: None (Theorems 3-4 give bounds with unknown constants; the paper scans eta on {2^-20, ..., 2^4}).
Deviations: (1) Algorithm 2 and the text of page 8 print "z_{t+1} = z_t with probability p, w_t with probability
1 - p", which with p = 1/(n+1) would take a full gradient at nearly every step: read as the usual loopless SVRG
(refresh with probability p, to w_t as in the box); (2) the paper's experiments use the Hutchinson preconditioner (eq.
(4)-(7), page 5), the Adam one is only defined for the analysis (Appendix C): this file implements what the protocol
names; (3) the paper tunes alpha and beta per dataset, here they are fixed (the task allows one tuned value; alpha is
the natural second one). Checks (seed 10, 100 passes, numerical): the L-SVRG part, with the preconditioner switched
off (alpha huge), reaches gaps 1.8e-5 (phishing, step 0.6) and 6.1e-3 (pendigits, step 1.2), against 1.35e-5 (eta =
0.1) and 5.5e-3 (eta = 0.2) with it: the scaled method is level with or slightly better than its unscaled version, as
the paper reports (page 13), on three steps each only. Its failure to reach 1e-6 is the cost per update: in 100 passes
it makes 2045 updates on phishing (SAGA 8550), and the tuned SAGA needs about 4100 updates (48 passes) there.

## (e) adam and sgd: faithful

adam: Kingma and Ba, arXiv:1412.6980v9, Algorithm 1 and its default settings, page 2 (bias corrections, eps 1e-8),
minibatch gradient of F on the common stream, step `lr_0/(1 + t/t_0)`, t_0 = n/b updates (protocol, item 12). Tuned:
lr_0, centre 1e-3. Default: lr_0 = 1e-3 (Adam's published default, as the start of the protocol's schedule; the
default does not reach 1e-3 in 100 passes on either test dataset). sgd: the same loop with `W -= lr_t g`; centre: the
cheap 1/(3 L_b) of saga.py; default None. Source of SGD not reopened (no formula of it is used beyond the update).
Both declare `SPEC["targets"] = [1e-3]`. No gauge projection, no variance reduction.

## What the core lacks (helpers written in my files instead; core.py and run.py untouched)

1. No tuning function that does not write the result file: the test duplicates the 30-line search loop of
   `run.py cmd_tune` with run.py's grid and score functions (a `tune(prob, mod, write=False)` would remove it).
2. No method-private random stream: scaled_lsvrg draws its snapshot coins and its batches J from
   `SeedSequence(seed).spawn(2)[1]` (the batch stream uses child 0), so it stays reproducible per seed.
3. No primitive for the batch mean of squared per-sample gradients with the ridge term: built from `backproject(R^2,
   squared=True)` and `backproject(R)` (`sq_grad_mean` in scaled_lsvrg.py), no extra charge.
4. No loop for SVRG-type methods (snapshot, two gradients per sample): written in scaled_lsvrg.py with `rec.room`.
5. `run.py` must be registered in `sys.modules` before a pool can pickle its `_work` when it is imported by path
   (done in the test).
