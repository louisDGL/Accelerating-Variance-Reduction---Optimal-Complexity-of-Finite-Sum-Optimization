# adam/bench: the benchmark harness of the Adam study

Protocol (binding): `paper/adam/process/BENCH_PROTOCOL.md`. This file is the reference of the interface as built.
Everything is run from the repository root with `python3` (3.9, numpy 1.22, scipy). `run.py` sets one BLAS thread
per process itself.

Files: `core.py` (problem, counted primitives, recorder, batches, SAGA loop, reference value), `run.py` (command
line: `ref`, `one`, `tune`, `time`, `report`, `check`), `methods/<name>.py` (one file per method).
Results: `adam/results/bench/ref/` (reference values) and `adam/results/bench/<track>/<lam>/<dataset>/<method>.json`.

## 1. Problem

`F(W) = (1/n) sum_i [logsumexp(W x_i) - (W x_i)_{y_i}] + (lam/2) ||W||_F^2`, `W` of shape `(K, d)`, `W_0 = 0`.

`core.load_problem(dataset, lam="main"|"ill", track="scaled"|"raw") -> Problem`

- `dataset`: `"mnist"` (paper's setting: pixels/255, `lam = 1e-4` whatever `lam`, no scaling whatever `track`) or a
  name of `adam/tools/get_data.py` (a9a, w8a, ijcnn1, phishing, mushrooms, covtype_bin, covtype, sensorless, shuttle,
  letter, pendigits, satimage, usps: dense; rcv1, realsim, news20: scipy CSR, never densified).
- `lam`: main = `1/n`, ill = `1e-2/n`. `track`: scaled = dense features divided by their root mean square, all-zero
  features dropped, no centering, sparse datasets unchanged; raw = as distributed.
- It needs the reference value of the cell (`run.py ref`, Section 6); `need_ref=False` skips it.

Attributes a method may read: `prob.name, track, lam_name, lam, n, d, K, b` (batch size of the cell: 128 in the main
tables; read it, do not hard-code 128), `sparse`, `fref, f0, cert, targets`. A method never reads `prob._X`, `prob._y`
and never calls `prob.objective`.

### Counted primitives (the only access to the data)

| call | returns | charge |
|---|---|---|
| `prob.residuals(W, idx)` | `softmax(X[idx] W^T) - onehot(y[idx])`, `(len(idx), K)` | `len(idx)` gradients |
| `prob.backproject(Rb, idx, squared=False)` | `Rb^T X[idx]`, dense `(K, d)` (`squared=True`: entrywise squared features) | none (second half of the same gradients) |
| `prob.full_residuals(W)` | `(n, K)` | `n` |
| `prob.full_backproject(R, squared=False)` | `R^T X`, `(K, d)` | none |
| `prob.hess_vec_residuals(W, V, idx=None, R=None)` | derivative of the residuals along `V`: `P o A - P (P . A)`, `A = X[idx] V^T` (`idx=None`: all rows; `R`: residuals already computed at the same `W` and rows, saves time) | `len(idx)` (or `n`) |
| `prob.probabilities(Rb, idx=None)` | `Rb + onehot(y[idx])` | none |
| `prob.weighted_gram(idx=None, w=None)` | `X[idx]^T diag(w) X[idx]`, `(d, d)`, dense datasets only | `len(idx)/n` matrix passes |
| `prob.gram_matvec(v, idx=None)` | `X[idx]^T (X[idx] v)`, `v` in `R^d` (power iterations) | `len(idx)/K` gradients |
| `prob.project(V, idx=None)` | `X[idx] V`, `V` of shape `(d, r)`, dense `(len(idx), r)`; dense and sparse data | `len(idx) r/(2K)` gradients (protocol, A1.7 a) |
| `prob.feature_stats()` | `(row squared norms (n,), column root mean squares (d,))` | none; not cached, its time counts |

Notes. A stochastic gradient of the data term on a batch is `prob.backproject(prob.residuals(W, idx), idx)/len(idx)`
(add `lam * W`); a Hessian-vector product is `prob.backproject(prob.hess_vec_residuals(W, V, idx), idx)/len(idx)
+ lam * V`. The block `X[idx]` of the last index array is cached, so `residuals` then `backproject` on the same
`idx` slices the data once. Passes = `prob.grads / n`; matrix passes = `prob.matrix`; a method does not write them.
Additions to the orchestrator's list: `squared=`, `probabilities`, `gram_matvec`, `idx=None` and `R=` (see Section 8).

### Recorder

Created by the harness, one per run. The method must
- call `rec.after_update(W)` after **every** update of its iterate (`W` is the `(K, d)` array; cheap between
  checkpoints), and leave its loop when `rec.stop` is True;
- call `rec.note_memory(extra_floats)` with the floats it stores beyond the data and one iterate;
- may call `rec.room(c)` (True if `c` more gradients fit in the budget) and `rec.passes()`.

Checkpoints: the relative gap `(F(W) - fref)/(f0 - fref)` at the first update with at least 1.5, 2, 2.5, ..., 8
passes, then at every whole pass up to the budget (100), and at the last iterate. Each checkpoint stores
`[passes, loop seconds, gap, matrix passes, updates]`; the clock runs from the creation of the recorder (setup of
the method included) and is stopped during the objective evaluations. `rec.stop` becomes True when the budget is
exhausted (`prob.grads >= 100 n`), when the run has diverged (gap not finite or above 10), or when a recorded gap
is at or below the smallest reportable target of the cell (tuning runs: the selection target `1e-6`, plus the stall
rule of `n3_mnist.py`: after 16 passes, best gap of the last 10 passes not 1 % below the best gap before).
"Passes to a target" is the passes of the first checkpoint, within the budget, whose gap is at or below the target:
its resolution is half a pass below 8 passes and one pass above.

### Batches, SAGA loop, steps

- `core.batches(prob, seed, b, order="iid"|"rr")`: endless iterator of index arrays. `"iid"` is exactly the stream of
  `n3_mnist.py`: `np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0]).choice(n, b, replace=False,
  shuffle=False)`; every method that samples independent batches of size `b` must use it (same batches for a seed).
  `"rr"`: a fresh permutation per pass cut into consecutive blocks (last block shorter if `b` does not divide `n`).
- `core.saga_run(prob, cfg, seed, rec, step, b=128, order="iid", remean=True) -> W`: the loop of `n3_mnist.py`. Table
  `R` of the `n x K` residuals filled at `W_0 = 0` (charged one pass), `mean = R^T X / n`, then at each update
  `omega = mean + lam W + (R_new - R_old)^T X_B/|B|`, `S = step(state, W, omega, t, info)`, table and mean updated,
  `W -= S`, `rec.after_update(W)`. `state` is a dict owned by the step (empty at `t = 0`), `t` the number of updates
  already made, `info = {"idx", "new", "old", "passes" (gradients/n before this update), "mean", "R" (read only),
  "b", "cfg", "prob", "rec"}`. The step must not modify `W`, `omega` may be overwritten. The mean is recomputed from the
  table every `round(n/b)` updates (`remean=False`: the incremental mean of `n3_mnist.py`, used by `check`). Memory
  noted: `nK + Kd`; a step that stores more calls `rec.note_memory` itself with the total.
- `core.gauge(S)` (in place: subtract the mean over the classes) and `core.polar_gauge(M)` (polar factor on the gauge
  subspace) as in `n3_mnist.py`.

## 2. Method files: `adam/bench/methods/<name>.py`

```python
SPEC = {
    "name": "<name>",                 # = file name
    "hypers": {                       # at most two tuned hyperparameters; the search box is centred on "center"
        "lr": {"center": 0.04, "kind": "log"},        # number, or function(prob) of cheap statistics
        "q": {"center": 0.85, "kind": "log1m"},       # values in (0, 1), scanned through 1 - q
    },                                # optional per hyperparameter: "ratio" (coarse ratio; default 4 log, 2 log1m)
    "fixed": {...},                   # the other constants, the same on all datasets (recorded in the result file)
    "default": function(prob) -> cfg, # the default rule (or None: no default track); its time and its counted
                                      # primitives are charged to every default run
    "source": "citation with the page read",
    "needs_dense": False,             # True: refused on the sparse datasets
    "targets": [1e-3],                # optional: restricts the targets (then selection on the smallest listed)
    "role": "candidate",              # optional, default "published": used by the headline ratio of `report`
}

def run(prob, cfg, seed, rec):        # cfg = {hyperparameter: value}; the return value is ignored
    ...
```

Order matters in `"hypers"`: with two hyperparameters the first gets 4 coarse values and the second 3.

### Worked example (complete file): heavy-ball SAGA

```python
"""SAGA with heavy-ball momentum (example of the README, not a method of the benchmark)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

SPEC = {
    "name": "example_momentum",
    "hypers": {"lr": {"center": lambda prob: 1.0 / (1.0 + prob.feature_stats()[0].mean()), "kind": "log"}},
    "fixed": {"beta": 0.9, "order": "iid"},
    "default": lambda prob: {"lr": 1.0 / (1.0 + prob.feature_stats()[0].mean())},
    "source": "Polyak 1964 (not opened: example only)",
    "needs_dense": False,
}


def step(state, W, omega, t, info):
    if t == 0:
        state["m"] = np.zeros_like(W)
        info["rec"].note_memory(info["prob"].n * info["prob"].K + 2 * W.size)   # table, mean, momentum
    m = state["m"]
    m *= SPEC["fixed"]["beta"]
    m += omega
    return info["cfg"]["lr"] * (1 - SPEC["fixed"]["beta"]) * m


def run(prob, cfg, seed, rec):
    return core.saga_run(prob, cfg, seed, rec, step, b=prob.b, order=SPEC["fixed"]["order"])
```

A method without a table writes its own loop on the primitives:

```python
def run(prob, cfg, seed, rec):                      # minibatch SGD with a constant step
    W = np.zeros((prob.K, prob.d))
    stream = core.batches(prob, seed, prob.b)
    while not rec.stop and rec.room(prob.b):
        idx = next(stream)
        g = prob.backproject(prob.residuals(W, idx), idx) / len(idx) + prob.lam * W
        W -= cfg["lr"] * g
        rec.after_update(W)
```

Methods present: `saga` (constant step; default `1/(3 L_b)`), `saga_muon` (polar step, cooldown `lr_0 q^passes`).

## 3. Commands

```
python3 adam/bench/run.py ref    --dataset D [--lam main|ill] [--track scaled|raw] [--max-seconds 1500]
python3 adam/bench/run.py one    --dataset D --method M --cfg '{"lr": 1.25}' --seed 10 [--passes 100] [--stop-gap 0]
python3 adam/bench/run.py one    --dataset D --method M --cfg default
python3 adam/bench/run.py tune   --dataset D --method M [--lam ..] [--track ..] [--b 128] [--workers N]
python3 adam/bench/run.py time   --dataset D [--lam ..] [--track ..] [--b 128] [--method M1,M2]
python3 adam/bench/run.py report [--lam main] [--track scaled] [--b 128]
python3 adam/bench/run.py check  [--what fd|n3|all] [--datasets pendigits,rcv1]
```

`tune` uses a pool of `len(os.sched_getaffinity(0))` workers: run it through the cluster helper, for example
`python3 adam/tools/cluster.py submit -c 24 -t 30 -n bench-phishing-saga -- python3 adam/bench/run.py tune --dataset
phishing --method saga`. `time` is one process (ask for `-c 2`). `one` and `check --what fd` are light.

## 4. Tuning as implemented (protocol, Section 5)

- Selection target: `1e-6` (or the smallest target of `SPEC["targets"]` for a method restricted to coarser targets).
- **One hyperparameter** (24 configurations): coarse scan of 8 values `center * 4^(k - 3.5)`, `k = 0..7` (ratio 4, box
  centred on the declared centre in log scale); then 16 values `best * 4^((j + 0.5)/8)`, `j = -8..7` (ratio `2^(1/4)`,
  no value run twice, ending just short of the coarse neighbours of the best).
- **Two hyperparameters** (24 configurations): coarse 4 x 3, first `center * r1^(-1.5, -0.5, 0.5, 1.5)`, second
  `center * r2^(-1, 0, 1)`; then 4 x 3 around the best coarse point, offsets `(-3/8, -1/8, 1/8, 3/8)` and
  `(-1/3, 0, 1/3)` coarse steps. `r = 4` for kind `log`, `2` for kind `log1m` (applied to `1 - value`).
- **Edge extension, once, counted**: if the best coarse point is at an end of the box, the coarse scan is continued
  beyond that end before the refinement (one hyperparameter: 4 more ratio-4 values; two: 2 more values of the first
  x 3, and/or 1 more value of the second x 4). The file stores `extension_configurations` and whether the selected
  value is still at the end of everything tried (`selected_at_edge_of_tried_values`); `report` prints both.
- Every configuration runs on the tuning seeds 0 and 1, early-stopped (target reached, or stalled, or diverged).
  Score: configurations whose two seeds reach the target, by the median (= mean of the two) passes to it, ties
  broken by the log-linearly interpolated crossing; otherwise by the median final gap (a diverged run counts as
  infinite). The selected configuration then runs on seeds 10 to 14 with the full budget, stopping at the smallest
  reportable target.
- **Default track**: `SPEC["default"](prob)` evaluated inside each of the five runs (its seconds and counted
  primitives are charged to the run).
- A method without tuned hyperparameter: its tuned track is the method as it is (five seeds, no tuning runs).

## 5. Result files

`adam/results/bench/<track>/<lam>/<dataset>/<method>.json` (`<method>__b<b>.json` when `b != 128`): the cell, the
method (`source`, `hypers` with the evaluated centres, `fixed`), `tuned` (`tuning`: every configuration with its
stage, score and per-seed outcome; `selected`; `runs`: the five reporting runs with their checkpoints; `summary`:
per target the median [min, max] passes and loop seconds and the seeds reaching it; a median is `null` when fewer
than three seeds reach the target), `default` (same), the node and the command. Checkpoints are rounded to 4
significant digits. `_timing.json` in the same folder: three repetitions of seed 10 in one process per method and
track. `report` prints, per dataset, one line per method and track, and the headline ratios of Section 7 of the
protocol for the methods whose `SPEC["role"]` is `"candidate"`.

## 6. Reference values

`run.py ref`: L-BFGS-B (scipy, the options of `n3_mnist.py`) from `W_0 = 0`, then Newton steps with conjugate
gradients (Hessian-vector products, relative residual `1e-2 min(1, sqrt|g|)`), accepted when `F` decreases
sufficiently or, at the rounding level of `F`, when the gradient norm decreases; stops when two successive steps do
not halve the gradient norm. Stored: `fref` = `F` at the iterate of smallest gradient norm, `cert = |grad F|^2/(2
lam)` (upper bound of `fref - min F` by strong convexity), `f0`, the seconds, and the iterate in a `.npz` next to
the JSON (not versioned: `adam/.gitignore`). A target `t` is reportable when `100 cert <= t (f0 - fref)`.

## 7. Validation (22 Dec 2026)

1. **Reproduction of `adam/experiments/n3_mnist.py`** (MNIST, seed 10, 65 passes, SAGA `lr = 1.25` and SAGA-Muon
   `(lr_0, q) = (0.04, 0.85)`; n3 stores `F - F_ref(n3)` with 6 significant digits, so the stored runs cannot test an
   agreement finer than 5e-6; the harness values are converted to the same quantity from the full-precision `F`).
   Command: `python3 adam/bench/run.py check --what n3` (through the cluster helper).
   - With the arithmetic of n3 (`remean=False`), on a 28-core node (the class of node of the stored runs): SAGA 72 of
     72 checkpoints identical to the 6 stored digits (largest relative difference 4.60e-06 = the rounding of the
     stored value; final gap 3.82323e-07 both); SAGA-Muon 72 of 72 identical (largest relative difference 4.88e-06,
     largest absolute difference below 1e-9: 4.1e-16; final gap 6.70852e-13 both).
   - Same process, same machine, `n3_mnist.run` against the harness (throwaway script, n3 imported only there): the
     objective values at the 72 checkpoints are **bit-identical** for SAGA and for SAGA-Muon (relative difference 0).
   - On a node of another processor class, SAGA still agrees at 72 of 72 checkpoints; SAGA-Muon agrees to the 6
     stored digits at the first 32 checkpoints (up to about 26 passes, gap about 1e-7) and then separates (final
     gap 1.0e-12 against 6.7e-13 stored): the polar step amplifies the rounding differences of another BLAS kernel.
     A bit-exact replay of a SAGA-Muon run therefore needs the same processor class. The passes to the paper's
     absolute gap 1e-6 are unchanged where they were compared (default (0.04, 0.85), seeds 10 to 14, on a third
     node and with the recomputed mean: 23 on every seed, as stored by n3).
   - With the table mean recomputed every pass (the default of the harness): SAGA 72 of 72 checkpoints identical to
     the stored digits; SAGA-Muon the first 32, then separation at the same level as above (final gap 6.68e-13
     against 6.71e-13 stored on the 28-core node). Cost of the recomputation: loop time 8.2 s -> 11.3 s (SAGA, +38 %)
     and 11.8 s -> 14.9 s (SAGA-Muon, +26 %). Measured drift of the incremental mean after 30,000 updates: 8.9e-16
     (SAGA) and 9.7e-16 (SAGA-Muon) in Frobenius norm, for a mean of norm 2.0e-3 (implied error of the gap below
     1e-26). See Section 8.
2. **Finite differences** (`python3 adam/bench/run.py check --what fd`, random `W` and direction `V`, step 1e-5,
   central differences). pendigits (dense, scaled): directional derivative of `F` against `<gradient, V>` from
   `residuals`/`backproject`: relative error 8.5e-10; `hess_vec_residuals` against differences of the gradient:
   2.7e-11 on 257 rows (charged 257), 2.4e-11 on all rows; `weighted_gram` 1.1e-13, squared backprojection 5.7e-13
   (absolute). rcv1 (sparse): 1.3e-08; 4.5e-09 (257 rows) and 3.9e-08 (all rows). Indexed and full primitives give
   the same gradient to the last bit on both.
3. **Reference values** (`run.py ref`, main `lam`, scaled track; certificate `|grad|^2/(2 lam)` computed from the
   floating-point gradient, i.e. at its rounding level):

   | dataset | `F_ref` | certificate | `F(0)` | seconds | L-BFGS iterations, Newton steps, CG products |
   |---|---|---|---|---|---|
   | mnist | 0.2672176806698593 | 7.7e-30 | 2.302585092994046 | 385.1 | 693, 4, 1613 |
   | phishing | 0.1421243382202096 | 3.4e-29 | 0.6931471805599453 | 3.0 | 81, 4, 196 |
   | pendigits | 0.2465720820394237 | 1.1e-29 | 2.302585092994046 | 5.4 | 355, 4, 628 |
   | rcv1 | 0.1570120336477978 | 1.0e-32 | 0.6931471805599453 | 1.8 | 32, 5, 182 |

   The L-BFGS stage on MNIST stops at 0.2672176806698969 (certificate 1.3e-11), the value used by n3; the Newton
   stage lowers it by 3.8e-14. The three targets are reportable on the four cells.
4. **One tuned cell end to end** (`python3 adam/tools/cluster.py submit -c 16 -t 20 -n bench-tune-phishing-saga --
   python3 adam/bench/run.py tune --dataset phishing --method saga`, 4 s on 16 workers): centre 0.009644, coarse best
   0.3086 (not at an edge, no extension), 24 configurations, selected `lr = 0.6731` (tuning seeds: 50.5 passes to
   1e-6); seeds 10 to 14: 1e-3 in 7.0 [6.5, 7.0] passes (5/5), 1e-6 in 48.0 [19.0, 49.0] passes (5/5), 1e-9 reached by
   1 seed of 5. Default `lr = 1/(3 L_b) = 0.02121` (`L_b = 15.72`, `L = 15.01`, `L_max = 106.96`, mean of the `L_i`
   34.00): 1e-3 in 89 passes (5/5), 1e-6 not reached. Rerun on another node: same numbers. Also stored: `saga_muon` on
   phishing (30 configurations, 6 of extension; selected (0.5382, 0.811): 1e-6 in 32.0 [31.0, 41.0] passes; default
   (0.04, 0.85): 45.0 [44.0, 46.0]) and both methods on MNIST (SAGA: selected `lr = 1.237`, 28 configurations, 1e-6
   in 54 passes and the paper's absolute 1e-6 in 59 [59, 59], against 58 to 59 in n3 with `lr = 1.25`; SAGA-Muon:
   selected (0.7611, 0.7), 34 configurations, 1e-6 in 20 passes, 1e-9 in 34 [34, 35]; default (0.04, 0.85): absolute
   1e-6 in 23 [23, 23]). Table: `python3 adam/bench/run.py report`.

## 8. Deviations from the orchestrator's specification, and limits

- **Changed by Amendment 1 of the protocol (22 Dec 2026, 22:05), by the orchestrator.** `run.SEEDS` is now seeds 10 to
  19 (ten reporting seeds; a median is `null` when fewer than six of the ten reach the target), and
  `core.REMEAN_PASSES = 10` (the table mean is recomputed every 10 passes). Where this file says "five seeds",
  "seeds 10 to 14" or "every pass" for the mean, read these values; results stored before the amendment (the
  validation cells of Section 7) were produced with five seeds and a recomputation at every pass.

- The default step of SAGA uses the constant of Gower et al. (2019, arXiv:1901.09401, Proposition 3.8 (iv), eq. (24),
  page 6): `L_b = n(b-1)/(b(n-1)) L + (n-b)/(b(n-1)) L_max` with `L` the smoothness constant of the **whole
  objective** (`lambda_max(X^T X)/(2n) + lam` here), not the mean of the `L_i` (the specification's `L_bar`, a looser
  upper bound). `L` is estimated by 10 power iterations on a fixed subsample of `min(n, 2048)` rows, charged through
  the added primitive `gram_matvec` (`2048 * 10 / (K n)` passes: 0.93 pass on phishing, 0.03 on covtype).
- Added primitives and arguments: `gram_matvec`, `probabilities`, `squared=` in the two backprojections, `idx=None`
  and `R=` in `hess_vec_residuals`, `idx=None`/`w=None` in `weighted_gram`; `rec.room`, `rec.passes`.
- `prob.b` carries the batch size of the cell (sensitivity runs: `--b 16`, `--b 1024`).
- `saga_run` returns the iterate and has the extra argument `remean`. The table mean is recomputed every
  `core.REMEAN_PASSES = 1` pass, as specified; on MNIST this costs 26 to 38 % of the loop time of every table method
  for a drift measured at 1e-15 (Section 7): the orchestrator may want to raise this constant (one line) before the
  timed runs. Passes are not affected beyond rounding.
- The first checkpoint of a run is `[passes already charged by the default rule (0 otherwise), ..., gap 1]`; n3
  put it at "pass 1".
- Machine names are never written: result files carry the pseudonym of `adam/tools/hostlabel.py` (added to
  `run.py` by the orchestrator's tooling).
- Hyperparameter kind `log1m` and the optional keys `ratio`, `role` in `SPEC`.
- Extra command `check`.
- Limits: one result file per (track, lam, dataset, method), i.e. several hundred small files for the full
  benchmark (the account is close to its file quota: a merge step may be needed); the certificate of `F_ref` is
  computed in floating point; gaps below about 1e-13 are rounding noise of `F`; passes-to-target has the resolution of the checkpoints; the loop seconds stored by `tune` are measured in
  a pool (indicative), the seconds of the protocol are those of `time`; `report` prints the tables as text (no
  performance profiles yet); the recomputation of the table mean once per pass is not charged in passes but its
  time is counted.

## 9. Candidates of the study (engine `_wcs.py`)

Added on 22 Dec 2026 after the design panel (`paper/adam/notes/panel_judges.md`; protocol, Amendment 1). Everything
in this section is **numerical, on development data only** (MNIST in the paper's setting, scikit-learn digits); no
candidate has been run on another dataset.

**Development dataset `digits`.** `core.load_problem("digits")`: scikit-learn `load_digits` (1797 x 64, 10 classes),
pixels/16, `lam = 1e-4` whatever `lam`, no scaling whatever `track` (special-cased like `mnist`; reference file
`adam/results/bench/ref/digits.json`). `python3 adam/bench/run.py ref --dataset digits`: `F_ref =
0.08963573116540338`, certificate 5.3e-30, `F(0) = 2.302585092994046`, 1.3 s (260 L-BFGS iterations, 4 Newton steps,
520 CG products); the three targets are reportable.

**Engine.** `adam/bench/methods/_wcs.py` (no `SPEC`: not a method file), function `run_wcs(prob, cfg, seed, rec,
opts)`: a SAGA table `R` (filled at `W_0 = 0`, one pass) with its mean `Gbar` (recomputed every
`core.REMEAN_PASSES` passes, as `core.saga_run`), and at each update, for `b` draws `j_1..j_b` with weights `w`,
`omega = Gbar + lam W + (1/b) sum_k w_{j_k} (cur_{j_k} - R_{j_k}) x_{j_k}^T` (old table), the step, then the table,
`Gbar` and the sampling weights are updated for the distinct indices (residuals are requested, and charged, for the
distinct indices only). Options (fixed per method file; full description in the docstring of the engine):

| option | values |
|---|---|
| `step` | `linear`: `W <- W - lr omega M`; `polar`: `W <- W - lr q^(t b/n) half(U)`, `U` the polar factor of `half(omega)` on the gauge subspace |
| `rank`, `sketch_rows` | `M = (V diag(h) V^T + delta I)^-1`, `(V, h)` the top `min(rank, d)` eigenpairs of the covariance of `min(n, sketch_rows = 4000)` rows drawn without replacement (`prob.weighted_gram`: `m'/n` matrix passes; `numpy.linalg.eigh` when `d <= 1024`, else randomized subspace iteration, oversampling 8, one power step); `0`: no metric; `"full"`: `r = d`, all rows (comparison only) |
| `delta`, `delta_mult` | `"tuned"` (`cfg["delta"]`) or `"rule"`: `delta = delta_mult * trace(A_s)/d`, `delta_mult = 10` |
| `polar` | `"gram"` (factor from the `(K-1) x (K-1)` Gram matrix; `core.polar_gauge` when its condition number exceeds `1e8`) or `"svd"` (`core.polar_gauge` always) |
| `order` | `iid`, `perm` (the streams `core.batches(..., "iid" / "rr")`, `w = 1`); `iid_q` (`b` independent draws from `q_i = (1 - alpha) a_i/sum(a) + alpha/n`, recomputed every `max(1, round(n/(20 b)))` updates); `sys_q` (systematic sampling of `q` per pass, shuffled; a permutation when `q` is uniform); `strat` (half of the batch from a running permutation, half by independent draws from `a/sum(a)`); weights `1/(n q_i)` with the law in force |
| `alpha` | 1/2 (`iid_q`, `sys_q`; `strat` uses the split of the batch) |
| `law` | `curv` (`kappa_i = 1 - ||R_i + e_{y_i}||^2`), `curv_x2`, `curv_xm`, `curv_m2`, `lip_x2`, `lip_m2`, `gradnorm` (`||R_i|| ||x_i||`); the laws with `||x_i||_M` pay `prob.project` once (`n r/(2K)` gradients) |

A cfg key starting with an underscore overrides a fixed option for an ablation (`{"_law": "curv_x2"}`,
`{"_delta_mult": 2.5}`, `{"_rank": "full"}`, `{"_polar": "svd"}`, `{"_sketch_rows": 500}`, ...); it is recorded with
the cfg and is never used in the benchmark itself. A whole tuned cell of an ablation (development gate,
`paper/adam/notes/finalists_gate.md`): `ADAM_BENCH_OUT=<folder> python3 adam/bench/run.py tune ... --override
'{"_law": "curv_x2"}'` adds the keys to every run of the cell and stores them in the field `override`; it is refused
without `ADAM_BENCH_OUT`, so that an ablation never lands among the cells of the benchmark.
`cfg["remean"]` as in the other table methods. The uniform orders
use the common batch stream of the harness; the sketch rows and the non-uniform orders use
`np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[1])` (same sketch for every method of the engine).
`_wcs.LAST` holds the diagnostics of the last run of the process (the `delta` used, rank, sketch rows, projection
charge).

**Method files** (thin `SPEC` + `run`; all `"needs_dense": True`, `"default": None` until the development gate
proposes default rules):

| file | role | fixed options | tuned (centre of the box) |
|---|---|---|---|
| `wp_saga_muon` | candidate | polar, perm, rank 32, delta rule | `lr` (0.08), `q` (0.85, `log1m`) |
| `cs_saga` | candidate | linear, iid_q, law curv, rank 32 | `lr` (4), `delta` (10 x mean eigenvalue) |
| `wcs_polar_sysq` | arm | polar, sys_q, law curv, rank 32, delta rule | `lr` (0.08), `q` (0.85) |
| `wcs_polar_strat` | arm | polar, strat, law curv, rank 32, delta rule | `lr` (0.08), `q` (0.85) |
| `wcs_linear_strat` | arm | linear, strat, law curv, rank 32 | `lr` (4), `delta` (10 x mean eigenvalue) |
| `cov32_saga` | study-baseline | linear, iid, rank 32 | `lr` (4), `delta` (10 x mean eigenvalue) |
| `cov32_saga_rr` | study-baseline | linear, perm, rank 32 | `lr` (4), `delta` (10 x mean eigenvalue) |
| `saga_muon_rr` | study-baseline | polar, perm, rank 0 | `lr` (0.04), `q` (0.85): the box of `saga_muon` |
| `cov32_nus` | study-baseline | linear, iid_q, law lip_x2, rank 32 | `lr` (4), `delta` (10 x mean eigenvalue) |
| `cov32_srg` | study-baseline | linear, iid_q, law gradnorm, rank 32 | `lr` (4), `delta` (10 x mean eigenvalue) |

The centres were chosen on development data: 0.08 and (8.0, 1.0) are the MNIST selections of the design note
`paper/adam/notes/design_matrix.md` (mean eigenvalue of MNIST: 0.112, so `delta = 1.0` is 8.9 times it). The box of
the linear methods of the engine is therefore not the box of `cov_saga` (centre `(2, 1 x mean eigenvalue)`): to be
harmonized or disclosed before the freeze. `report` prints the role of every method and gives the headline ratio of
a candidate against two denominators (protocol, A1.3): the published methods, and the published methods with the
study baselines (every role other than `candidate` and `arm`); arms are in no denominator.

**Checks.** `OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/bench/check_wcs.py [--tests T1,T2,T3,T4,T5,T6]` (one
line PASS or FAIL per test, non-zero exit status on a failure; a few minutes on one core). Outcome of the
complete run of 22 Dec 2026 (one cluster job, `python3 adam/tools/cluster.py submit -c 2 -t 12 -n wcs-check-all --
python3 adam/bench/check_wcs.py`): 9 lines PASS, 0 failure.

- **T1** `saga_muon_rr` against `saga_muon.step` run by `core.saga_run` with order `"rr"` (MNIST, `b = 128`,
  `(lr, q) = (0.04, 0.85)`, seed 10, 6 passes, 11 checkpoints, 2344 updates, final gap 6.74e-3): same passes and
  updates at every checkpoint; largest relative difference of the gaps 0 with `{"_polar": "svd"}` and 8.2e-15 with
  the Gram form of the method as declared (4.0e-15 on another node).
- **T2** engine (linear, iid, rank `"full"`) against `cov_saga` (digits, `b = 16`, `lr = 1`, `delta = 2.346`, seed
  10, 6 passes, 11 checkpoints, final gap 4.85e-2): largest relative difference of the gaps 0; one matrix pass
  both. **T2-rsi** (added): the randomized subspace iteration, forced on the digits sketch at rank 8, against
  `eigh`: relative error 1.9e-9 on the largest eigenvalue, at most 9.6e-3 on the eight, every Ritz value below the
  exact one.
- **T3** unbiasedness at a frozen table and iterate (digits, `b = 16`, `alpha = 1/2`, table filled at one random
  point, iterate at another, 640 entries of the data part of `omega`): average over 20,000 batches (`sys_q`: over
  177 whole passes of the per-pass mean, 20,001 batches) against the exact value. `iid_q` and `strat`, laws `curv`
  and `gradnorm`: 100 % of the raw entries within 4 standard errors and 99.8 to 100 % of the entries after a
  fixed random rotation of the feature side (largest |z| 4.03), Frobenius error over Frobenius norm of the
  standard errors 0.99, 0.96 (`iid_q`) and 0.59, 0.54 (`strat`: the standard errors assume independent batches and
  are conservative for the permutation half). `sys_q`: 98.4 % of the raw entries within 4 standard errors for both
  laws, 100 % of the rotated entries (the criterion used for `sys_q`), Frobenius ratios 0.44 and 0.60. With the law's weights moved at random after every batch (`iid_q`, `sys_q`, law `curv`):
  100 %, ratios 0.62 and 0.90. **The test of the specification is ill-posed for the raw entries under `sys_q`**:
  pixel 56 of digits is non-zero in a single row, whose `n q_i` is 1.0082 (law `curv`) and 1.0004 (`gradnorm`);
  that row is drawn exactly once in each of the 177 passes (a second draw has probability 0.8 % and 0.04 % per
  pass), so the per-pass estimator of the 10 entries of that pixel is constant, its empirical standard error is
  rounding (1e-21) and the ratio error/standard error is meaningless (10 of the 640 entries; their error is 0.8 %
  and 0.04 % of the exact value, what an unbiased estimator gives when the rare second draw has not occurred). The rotated entries mix all the pixels and are tested instead;
  **T3-sys** (added, deterministic) checks the counts themselves: over 2000 regularly spaced offsets `u`, every row
  is drawn `floor(n q_i)` or `ceil(n q_i)` times, `n` draws per pass, and the mean count is `n q_i` within 4.9e-4
  (bound of the midpoint rule: 1/2000). **T3-control** (added): the same test rejects the estimator with the
  weights replaced by 1 (51 % of the rotated entries within 4 standard errors, Frobenius ratio 9.6).
- **T4** accounting (digits, `b = 16`, 3 passes, seed 10, nine variants of seven method files): `prob.grads = n + sum
  of the distinct indices requested + n r/(2K)` exactly in every case (projection charge 2875.2 gradients for
  `_law = curv_xm` at rank 32 and 718.8 for `lip_m2` at rank 8, 0 otherwise), every call of `prob.residuals` on
  distinct indices, `prob.matrix = m'/n` (1 with all the 1797 rows, 0.278242 with `_sketch_rows = 500`, 0 at
  rank 0). Mean charge per update 15.89 to 15.98 gradients for 16 draws.
- **T5** loop seconds on MNIST (`b = 128`, seed 10, 4 passes, one run per method, one BLAS thread, table mean
  recomputed every 10 passes; **indicative, not the timings of the protocol**; first figure: node-be6fc4, Intel
  Core i7-14700K, 1-minute load 1.4; in brackets: node-b33c77, Intel Xeon w3-2435, load 4.6). Seconds per pass
  between passes 2 and 4 (set-up excluded): saga 0.204 (0.335), cov_saga 0.624 (1.053), saga_muon 0.300 (0.498),
  wp_saga_muon 0.314 (0.533), cs_saga 0.331 (0.565), wcs_polar_sysq 0.391 (0.665), wcs_polar_strat 0.410 (0.695),
  wcs_linear_strat 0.327 (0.559), cov32_saga 0.243 (0.407), cov32_saga_rr 0.237 (0.389), saga_muon_rr 0.237
  (0.396), cov32_nus 0.323 (0.547), cov32_srg 0.327 (0.557). Total loop seconds for the 4 passes with the set-up, on
  the first node: saga 0.78, cov_saga 4.46 (dense covariance: one matrix pass), saga_muon 1.07, the ten new methods
  0.88 to 1.70 (sketch: 0.067 matrix pass).
- **T6** `python3 adam/bench/run.py one --dataset mnist --method NAME --cfg ... --seed 10 --passes 3` exits with
  status 0 for the ten files; relative gap after 3 passes (one seed, configurations of T5, not tuned): wp_saga_muon
  0.148, cs_saga 0.0137, wcs_polar_sysq 0.125, wcs_polar_strat 0.0249, wcs_linear_strat 0.0182, cov32_saga 0.0650,
  cov32_saga_rr 0.180, saga_muon_rr 0.156, cov32_nus 0.0640, cov32_srg 0.00922. These figures only show that the
  files run: they compare nothing.

Deviations from the specification of the engine: the linear step applies `M` in one product (`G M`, equal to
`half(half(G))` up to rounding); when `r = d` the metric is stored as dense `d x d` matrices; the Gram-form polar
factor falls back on the SVD above a condition number of `1e8` of the Gram matrix (the judges' pseudo-code: `1e12`);
`strat` with an odd `b` uses the mixture weights of the actual split (`b - b//2` permutation indices, `b//2`
draws), and a permutation that ends inside a batch is completed by the start of a fresh one; `sys_q` with a uniform
law draws the permutation directly; the weighted orders compute the weighted estimator and the unweighted table
update in one backprojection of `2K` rows (with the sampler and the refresh of the law, `cs_saga` costs 0.09 s per
pass more than `cov32_saga` on MNIST in T5, first node: 704 against 518 microseconds per update).

## 10. Changes made by the independent checker "smoke" (22 Dec 2026, 22:25 to 23:05)

Reasons and measurements: `paper/adam/notes/bench_check_smoke.md`. None of these changes alters the arithmetic of a
run; result files gain fields, none is removed.

- `ADAM_BENCH_OUT=<directory>` redirects the result files of `tune`, `time` and `report` (checks and tests that
  must not touch the stored cells); the reference values are always read from `adam/results/bench/ref/`.
- `prob.feature_stats()` no longer reads the cache of the squared features: before, only the first run of a process
  paid for it (the repetitions 2 and 3 of `time`, and every pool worker of `tune` when a search-box centre had
  called it before the fork, did not), against the rule "its time counts".
- The matrix passes spent by a default rule are kept (`Recorder(setup_matrix=)`); they were reset to zero.
- Summaries carry `left_after` (seeds that reach a target at a checkpoint and are later a factor 10 above it, or
  diverged) and `updates_median` (A1.7 b). "Passes to a target" is still the FIRST checkpoint at or below it, as
  before; `report` prints `left m` next to a cell, `upd` (median updates to 1e-6) and `div k/10` (diverged runs).
- The tuned block carries `configurations_reaching_target` and `configurations_diverged`, and `tune` warns when
  every configuration diverged (the selection is then arbitrary).
- Runs carry `final_gap_full`; the selection by final gap uses it (with the 4 stored digits, configurations closer
  than that tied and the first value of the grid won).
- Configurations are made JSON-ready (`run.plain`): a default rule returning a numpy integer made `tune` fail when
  writing its file, after all the runs.
- `tune --no-stall` (diagnostic only, stored as `stall_rule_in_tuning: false`): tuning runs without the stall rule.
- The headline of `report` follows Amendment 1: dataset groups (13 held-out, 16 registered, held-out dense only;
  mnist and digits are never in a headline), failures entered as bounds (A1.6 d), "fewer seeds" (A1.6 e), a
  candidate without a file treated as failing (A1.6 f), and seconds compared like with like (timed with timed,
  otherwise pool with pool). It was tested on synthetic entries only: no candidate cell exists yet.

## 11. Baselines added after the design panel (22 Dec 2026, 22:05 to 22:50)

Three methods to beat asked by the judges (`paper/adam/notes/panel_judges.md`, "Recommended protocol"; protocol,
A1.4 c, e, f). Every number below is **numerical, development data** (MNIST in the paper's setting, `b = 128`,
relative gaps, tuning seeds 0 and 1, reporting seeds 10 to 19, median [min, max] of the passes and seeds reaching
the target), one tuned cell per method, not reviewed by another agent. Each file carries its self-test (synthetic
data, a few seconds on one core): `OPENBLAS_NUM_THREADS=1 nice -n 19 python3 adam/bench/methods/<name>.py`.

| file | role | tuned (centre of the box) | default |
|---|---|---|---|
| `nus_saga` | published | `lr` (minibatch form of the source's step with the mean of the `L_i`: 0.02268 on MNIST) | the same form with the smoothness constant of the whole objective (counted power iteration of `saga.smoothness`) |
| `table_adam_white` | study-baseline | `lr` (0.0128), `q` (0.85, `log1m`: the common cooldown box of A1.6 c) | N3's selection `(0.0128, 0.75)` |
| `lkatyusha_cov` | study-baseline | `L` (0.5) | none |

### `nus_saga`: SAGA with non-uniform sampling

Source: Schmidt, Babanezhad, Ahmed, Defazio, Clifton, Sarkar, AISTATS 2015, arXiv:1504.04406, read on the rendered
pages 4, 5, 6, 7, 8 and 11 of the arXiv PDF (Proposition 1 again at 220 dpi). What it prints: Section 5 (page 6,
for SAG) the law "with probability 0.5 choose i uniformly and with probability 0.5 sample i with probability
`L_i / sum_j L_j` (restricted to the examples we have previously seen)", the step `(1/2)(1/L + 1/Lbar)` (`L` the
largest and `Lbar` the mean of the `L_i`) and the adaptive `L_i` (0.5 `Lbar` at the first choice, 0.9 `L_i` at each
later one, line search of Algorithm 2, page 5); Proposition 1 (page 7, for SAGA) the estimator
`(grad f_j(w) - s_j)/(n p_j) + (1/n) sum_i s_i` with (a) the sampled entry replaced and the step
`n p_min/(4 L + n mu)` for any law, (b) `p_j` proportional to `L_j`, a second uniform sample replaced and the step
`1/(4 Lbar)`; page 8: SAGA variants of the SAG algorithms were tested and "gave very similar performance". **No
step is printed for the SAGA variant with the mixed law, and the paper says that no faster rate was shown with one
sample per iteration.**

Implemented: the estimator of Proposition 1 (a) with the mixed law of Section 5. Adaptations (ours): `b`
independent draws per update with replacement, the distinct indices evaluated and charged once (127.9 gradients
per update on average for 128 draws on MNIST), a repeated draw entering with its multiplicity; fixed constants
`L_i = ||x_i||^2/2 + lam` (softmax; free, from `prob.feature_stats`); regularizer exact and table filled by one
charged pass at `W_0`, as `core.saga_run` (so the restriction to seen examples is void); constant tuned step.
Default step (ours, unreviewed derivation in the docstring): `1/[(1/b)/alpha_5 + (1 - 1/b) L_F]` with
`alpha_5 = (1/2)(1/L + 1/Lbar)` the printed step and `L_F` the smoothness constant of the whole objective; it is the
printed step for `b = 1` (`1/alpha_5 = max_i L_i/(n p_i)` for the mixed law, checked by the self-test). Options
through the cfg: `"law": "uniform"` (test) and `"lipschitz": "adaptive"`: the adaptive `L_i` of Section 5 with the
line search of Algorithm 2 per chosen example, the non-uniform half restricted to the examples already chosen, the
law refreshed after every update. The trial losses are obtained in closed form from the residual row and
`||x_i||^2` (the direction is the example's own gradient), without access to the data, and are **not charged**,
whereas the source counts them as evaluations (page 8): this favours the variant. Not implemented: the adaptive
step of Section 5, the line-search skipping of Section 5.2, the two-sample scheme of Proposition 1 (b), and the
method in a covariance metric (`cov32_nus` of Section 9 is the study's rank-32 version).

Tests. Self-test (synthetic, `n = 300`, `b = 8`): uniform law against `saga.py`, 30 passes: iterates identical
(difference 0); mixed law: gap below 1e-6 with fixed and adaptive constants, 7.88 gradients charged per update for
8 draws; mean of the estimator over 40,000 batches against the exact gradient: relative error 2.1e-3, chi-square of
400,000 draws against the law 313.7 for 299 degrees of freedom; line search: the accepted constants satisfy
Algorithm 2, their halves do not, largest accepted constant 1.14 times `||x_i||^2/2`. MNIST, uniform law against
`saga` (`lr = 1.237`, seed 10, 8 passes, 3281 updates, 15 checkpoints): iterates and objective values identical
(difference 0). `run.py one ... --seed 10 --passes 5`: gap 7.8e-3 (`lr = 0.7258`), 4.4e-2 (default).
Tuned cell (`python3 adam/tools/cluster.py submit -c 16 -t 25 -n bench-tune-mnist-nus_saga -- python3
adam/bench/run.py tune --dataset mnist --method nus_saga`): coarse best 0.7258, interior (0.1814: gap 3.3e-4;
2.903: gap 8.8e-2), no extension, 24 configurations, selected `lr = 1.331` (tuning seeds: 50.0 passes); the next
value of the fine grid, 1.583, does not reach 1e-6 (gap 7.3e-3): the optimum is at the stability limit, inside the
box. Seeds 10 to 19: 1e-3 in 11.0 [11.0, 12.0] passes (10/10), 1e-6 in 50.0 [50.0, 50.0] (10/10), 1e-9 in 98.5
[98.0, 99.0] (10/10). Default `lr = 0.05211`: 1e-3 not reached within 100 passes (0/10). For comparison, the stored
MNIST cell of `saga` (`lr = 1.237`; seeds 10 to 14 only, an earlier state of the harness: Section 7): 1e-6 in 54.0
[54.0, 54.0] passes (5/5), 1e-9 not reached (0/5); the two cells do not have the same seeds. Adaptive variant, one run, not tuned (seed 10,
`lr = 1.331`, 12 passes): gap 2.3e-3 at 11 passes and 3.9e-3 at 12, against 8.1e-4 and 6.3e-4 for the fixed
constants on the same seed.

### `table_adam_white`: N3's whitened table-fed Adam(0.9, 0.99)

Source: family `cov-Adam(0.9,0.99)` of `adam/experiments/n3_mnist.py` (kind `cadam`) and
`paper/adam/notes/n3_mnist.md`: `S = lr_0 q^(t b/n) gauge(adam_ratio(omega Mh)) Mh`, `Mh = (Sigma + delta I)^(-1/2)`,
`eps = 0`, bias corrections; `Sigma` through `prob.weighted_gram` (one matrix pass, charged), eigendecomposition
inside the run. Adaptation: N3 ran three hyperparameters; here `lr_0` and `q` are tuned and
`delta = 14.3 trace(Sigma)/d` (N3's 1.6 on MNIST, where `trace(Sigma)/d = 0.11200`; the rule gives 1.6016 there;
calibrated on development data; `cfg["delta"]` overrides it). The `q` box is centred on 0.85 (A1.6 c), not on N3's
0.75.

Tests. Self-test (synthetic): the port against a transcription of N3's loop on raw arrays, 1400 updates: iterates
identical (difference 0), one matrix pass charged, step in the gauge subspace. Replay of N3's stored runs
(`python3 adam/tools/cluster.py submit -c 2 -t 20 -n bench-n3-replay-table_adam_white -- python3
adam/bench/methods/table_adam_white.py --n3`; MNIST, N3's selection `(0.0128, 0.75, 1.6)`, 65 passes, 30,000
updates, seeds 10 and 11): with N3's arithmetic (`remean=False`) 72 of 72 checkpoints identical to the 6 stored
digits on both seeds (largest relative difference 4.4e-6 and 3.4e-6, the rounding of the stored values); passes to
the absolute gap 1e-6: 19.0 (seed 10) and 18.0 (seed 11), as stored. With the table mean recomputed (harness
default, every 10 passes): 63 of 72 on both seeds, the same passes to 1e-6, first difference at pass 39 (seed 10)
and 41 (seed 11), and the same largest relative difference over the checkpoints whose stored gap is above 1e-9. `run.py one ... --seed 10 --passes 5` at
`(0.0128, 0.75)`: gap 3.1e-3.
Tuned cell (`... -n bench-tune-mnist-table_adam_white -- python3 adam/bench/run.py tune --dataset mnist --method
table_adam_white`): coarse best `(0.0256, 0.7)`, at the lower end of the `q` axis: extension by 4 configurations at
`q = 0.4` (none reaches 1e-6), 28 configurations, selected `(0.0256, 0.7)` (tuning seeds: 17.0 passes), interior of
the values tried (refinement, four values of `lr_0` from 0.0152 to 0.0431: 18 to 22 passes at `q = 0.762`, 17 to
19 at `q = 0.7`, 1e-6 not reached at `q = 0.622`). Seeds 10 to 19: 1e-3 in 7.0 [7.0, 7.0] passes
(10/10), 1e-6 in 17.0 [17.0, 18.0] (10/10), 1e-9 in 28.0 [27.0, 31.0] (10/10), one matrix pass each. Default
`(0.0128, 0.75)`: 1e-6 in 17.0 [17.0, 18.0] (10/10), 1e-9 in 29.0 [29.0, 29.0] (10/10).

### `lkatyusha_cov`: loopless Katyusha in the feature-covariance metric

Source: `lkatyusha.py` and Kovalev, Horvath, Richtarik, arXiv:1901.08689v2, Algorithm 2 (page 5) and Theorem 4.6
(page 6), re-read on the rendered pages. Adaptation (ours, derivation in the docstring): with `W = U P`,
`P = (Sigma + delta I)^(-1/2)`, L-Katyusha on `U` is Algorithm 2 with the single change
`z <- (eta sigma x + z - (eta/L) g M)/(1 + eta sigma)`, `M = (Sigma + delta I)^-1`. Tuned: `L` (as `lkatyusha.py`),
box centred on 1/2 (the largest curvature of the data term in the metric). Fixed rules: `delta = 14.3
trace(Sigma)/d` (as above) and `mu = lam/(lambda_min(Sigma) + delta)`, the curvature of the regularizer in the
direction the data see least. **This `mu` is not a certified strong-convexity constant in the metric**; the
certified one, `lam/(lambda_max(Sigma) + delta)`, is the option `cfg["mu_rule"] = "certified"`. Dense data only; no
default rule.

Tests. Self-test (synthetic): identity metric with `delta = 0` against `lkatyusha.py` at the same `L`, 60 passes,
956 updates: iterates identical (difference 0), same gradients charged; scalar metric (`Sigma = I`, `delta = 3`,
`L/4`): identical; covariance metric against L-Katyusha written on the preconditioned variables, 507 updates, both
rules for `mu`: largest difference 6.1e-16. `run.py one ... --cfg '{"L": 0.0625}' --seed 10 --passes 5`: gap 7.4e-2
after 5 passes, **not monotone** (8.1e-2 at 2 passes, 1.3e-1 at 4.8 passes): the recorded point `y^k` of an
accelerated method oscillates.
Tuned cell (`... -n bench-tune-mnist-lkatyusha_cov-regmu -- python3 adam/bench/run.py tune --dataset mnist --method
lkatyusha_cov`; `delta = 1.6016`, `mu = lam/delta = 6.24e-5`, the smallest eigenvalue of `Sigma` being 0 on MNIST):
coarse best 0.0625, interior (0.01562: gap 2.7e-3; 0.25: 70.6 passes), no extension, 24 configurations, selected
`L = 0.04053` (tuning seeds: 30.8 passes; neighbours 0.03408: 31.5, 0.04819: 31.2). Seeds 10 to 19: 1e-3 in 16.5
[12.0, 24.0] passes (10/10), 1e-6 in 34.4 [31.1, 43.0] (10/10), 1e-9 in 58.9 [48.9, 64.6] (10/10), one matrix
pass each.
Why this rule for `mu`: the same cell was first run with the certified constant `mu = lam/(lambda_max(Sigma) +
delta)` (about 2.5e-6 with the top eigenvalue 38.1 reported by note N3; job `bench-tune-mnist-lkatyusha_cov`, log
kept, result file overwritten by the cell above): 24 configurations, no extension, selected `L = 0.04053` as well
(tuning seeds: 49.0 passes); seeds 10 to 19: 1e-3 in 24.5 [18.0, 44.0] passes (10/10), 1e-6 in 54.0 [48.0, 73.0]
(10/10), 1e-9 in 87.0 [81.0, 92.0] (7/10). The rule of the file therefore needs 34.4 against 54.0 median passes to
1e-6 on this cell, in passes, on development data, each rule with its own 24 configurations. The rule was chosen
after seeing these two cells and a ratio-2 scan of `L` on the tuning seeds (log `bench-lkcov-mu-probe`): it is a
choice fitted on MNIST, to be disclosed with the method, and it has been run on no other dataset.

Limits of this section: one dataset, one batch size; the loop seconds stored by `tune` are measured in a pool and
are not quoted; `delta = 14.3 trace(Sigma)/d` here against `10 trace(A_s)/d` for the engine of Section 9 (two
rules for the same damping, both fitted on MNIST); the adaptive variant of `nus_saga` has no method file of its own
(a tuned cell needs a three-line wrapper) and costs about 2.4 times the seconds per pass of the fixed variant in
the one local run made (shared machine, indicative); none of the three files had been read by a second agent when this section was written (since then the checker of the added baselines has read the three against their sources and found them faithful: see Section 12 and `paper/adam/process/STATUS.md`).

## 12. Fairness decisions of the orchestrator before the freeze (22 Dec 2026, 22:50 to 23:59)

Five changes, all in favour of the methods to beat, decided from the reports of the independent checkers (sources
of the baselines; engine of the candidates; added baselines) and before any candidate or arm ran on a dataset other
than MNIST and digits. They are recorded in Amendment 2 of `paper/adam/process/BENCH_PROTOCOL.md`.

- **`cov_saga_box2`** (role published, dense only): the algorithm and the code of `cov_saga.py`, tuned in the search
  box of the study's linear candidates (`lr` centred on 4, `delta` on 10 x mean eigenvalue) instead of its own
  (2, 1 x mean eigenvalue). The audit of the engine found that the two boxes differ and that the candidates' centre
  was chosen on development data. The covariance-metric SAGA therefore gets both boxes (48 tuning configurations
  against 24 for a candidate) and each file counts as a method to beat. Check (digits, b = 16, `lr` 1, `delta` 2.346,
  seed 10, 4 passes): gaps identical to `cov_saga` at every checkpoint (0.09968, 0.08234, 0.07207 at passes 3, 3.5, 4).
- **`lkatyusha_mu`** (role published): the algorithm and the code of `lkatyusha.py` with `mu = mu_mult * lam` tuned
  next to `L` (`mu_mult` centred on 16: coarse values 4, 16, 64). The checker of the baselines found the published
  form (`mu = lam`) unable to reach 1e-6 within 100 passes on phishing and a9a, while `mu = 64 lam` reaches it. The
  box of `mu_mult` was chosen after these scans, one of them on a held-out dataset: a choice in the baseline's
  favour. Check (digits, b = 16, `L` 0.5, seed 10, 6 passes): with `mu_mult` 1 the gaps equal those of `lkatyusha`
  (0.04016, 0.03703 at passes 5.5 and 6).
- **`saga_muon_rr`** now has `needs_dense: False`: at rank 0 the engine uses only the residual and back-projection
  primitives (audit of the engine: sparse copy of digits against the dense run, relative difference of the final
  iterate 1.0e-14), so the permuted recipe is among the methods to beat on rcv1, realsim and news20 as well.

- **`lsvrg_sr`, `lkatyusha_sr`** (role published) and **`lkatyusha_cov_sr`** (study baseline): the SVRG family with
  the residuals of the reference point kept (n K floats, the memory of a SAGA table) instead of recomputed at every
  update, so that an update is charged b gradients instead of 2b. The registered cost model charges "the second
  gradient of an SVRG-type step" and the published forms follow it; the checker of the added baselines pointed out
  that for a linear model this second gradient can be read in a table (that checker's estimate for `lkatyusha_cov` on MNIST:
  23.2 instead of 34.4 median passes to 1e-6, derived from stored iterates). Both forms are run and each counts as a
  method to beat. `lkatyusha_sr` also tunes `mu` (as `lkatyusha_mu`). Check (digits, b = 16, seed 10, 12 passes, the
  parent and the variant at the same constants): the iterates agree over the first 300 updates to a relative
  difference of 8.2e-16 (`lsvrg`), 8.6e-16 (`lkatyusha` with `mu = 16 lam`) and 5.0e-16 (`lkatyusha_cov`), and the
  variant makes 561 updates where the parent makes 336 (21,555 and 21,534 gradients charged). These three files were
  written by the orchestrator; they are to be read by a second agent in the review of the benchmark, like
  `cov_saga_box2` and `lkatyusha_mu`.

- **`lkatyusha_sr1`** (role published; added at 23:36 after the first results of Stage A and the report of the
  independent reader of these files, `paper/adam/notes/bench_check_variants.md`, finding V1): the stored-residual
  form of loopless Katyusha at the published constant `mu = lam`, one tuned parameter (`L`), default track as
  `lkatyusha.py`. Reason: the box of `mu_mult` in `lkatyusha_mu` and `lkatyusha_sr` (coarse values 4, 16, 64; the
  value 1 is run only at the four coarse values of `L`) does not contain the published form where it is the best
  one. On rcv1, realsim and MNIST the two tuned forms are behind the published form (median passes to 1e-6:
  `lkatyusha` 28.9, 27.1, 62.2; `lkatyusha_mu` 53.1, 53.5, not reached; `lkatyusha_sr` 35.6, 35.8, 69.2;
  `lkatyusha_sr1` 19.1, 18.2, 41.5). **Correction:** the docstring of `lkatyusha_sr.py` calls the tuned form "the
  strongest form of the accelerated baseline that the study could assemble"; this is false on these three
  datasets (the file is not edited, so that its stored cells keep their stamp). The accelerated baseline is the best
  of its four files on each dataset. Check (digits, b = 16, `L` 0.5, seed 10): iterates equal to those of
  `lkatyusha` over the first 300 updates to 9.3e-16, 561 updates against 336 for the same gradients.

What the independent reader of the five files found (22 Dec 2026, 23:33 to 23:58; record
`paper/adam/notes/bench_check_variants.md`): the three `_sr` files compute the iteration of their parents (largest
relative difference of the iterates 5.4e-16 on digits over six refreshes, zero on MNIST over two), `lkatyusha_mu` and
`cov_saga_box2` are bit-identical to their parents at equal constants, every gradient is charged and the memory is
right. Disclosed with the tables, not changed:
- an update of a stored-residual form costs b + b gradients on average (the refresh has probability b/n) against
  2b + b for the published form: the gain is a factor 3/2 in gradients per update, not 2;
- the loopless SVRG-type loops, parents and variants alike, end the run when a refresh no longer fits in the budget:
  their runs stop between 99.0 and 100 passes (three stored seeds end 3 to 13 % above the 1e-6 target with 0.5 to
  0.7 pass unused);
- the pass of a refresh is charged between two updates, so the checkpoint that records a target can be up to one
  pass later for these forms than for a table method;
- `lkatyusha_mu`, `lsvrg_sr`, `lkatyusha_sr` and `lkatyusha_sr1` carry the role "published" although they are not
  forms printed in their source (the registered cost model charges the second gradient of an SVRG-type step): the
  denominator "best published method" therefore contains four unregistered forms, which can only raise the bar for
  the candidate; the tables mark them as variants of the study;
- the best of several files of one family enters the denominators (four files for Katyusha, two for the
  covariance-metric SAGA, two for loopless SVRG), each with its own 24 to 34 configurations: the minimum of several
  noisy medians favours the methods to beat.

Not changed, disclosed: the rule for `mu` in `lkatyusha_cov` (fitted on MNIST by its author, in the baseline's
favour); the two damping rules (14.3 x mean eigenvalue in `table_adam_white` and `lkatyusha_cov`, a box centred on
10 x mean eigenvalue in the engine); the default step of `nus_saga` (its author's derivation: the source prints no
step for SAGA with the mixed law); the shared random stream of the sketch and of the non-uniform sampler in the engine
(extra noise in ablations of the metric only).

Traceability: `adam/bench/drive.py work` records, next to each result, the SHA-256 of the method file, of its engine,
of `core.py` and of `run.py`, one stamp file per cell (`adam/results/bench/_stamps/<track>/<lam>/<dataset>/<method>.json`,
written only when the job ended normally with unchanged code; the stamps travel in the bundles of
`adam/results/bench_bundles/`); `drive.py stale --stage S` lists the cells produced by another version of the code
than the present one, and those without a stamp.

## 12b. Corrections from the reader of the citations (23 Dec 2026, 00:24)

An agent other than the authors read the sources of two study baselines, the formulas restated by the variants of
Section 12 and the scikit-learn reference on rendered pages (record: `paper/adam/notes/bench_check_citations.md`,
findings F1 to F16). The method files are frozen with their cells, so the corrections are made here and not in the
docstrings.

- `cov32_srg`: its docstring says "a stored-gradient-norm law of the SRG type (arXiv:2103.12293)". What is common
  with SRG is a sampling law built from the norms of stored gradients. SRG (Algorithm 1, page 3 of the paper)
  clips its law instead of mixing it half and half with the uniform one, recomputes it at every step, and takes
  plain importance-sampled gradient steps without a control variate. The file uses the law inside a SAGA estimator
  in the rank-32 metric, where this law is not the variance-minimizing one. Read "in the spirit of SRG".
- `cov32_nus`: the weights are the Euclidean squared norms of the rows although the step is taken in the rank-32
  metric. `cov32_nus_m2` (added on 23 Dec at 00:18, after the first held-out results of the candidate) is the same
  file with the norms in the metric (law `lip_m2` of the engine, projection charged). Both are study baselines.
- `lkatyusha`, `lsvrg` and the files that restate them: "the experiments use these values (page 7)" is on pages 7
  and 8 of arXiv:1901.08689. The venue "ALT 2020" quoted in these files, and "AISTATS 2015" quoted in Section 11 of
  this README for arXiv:1504.04406, were not checked against the proceedings.
- `lkatyusha_mu`: "a practice of accelerated methods" in its source string has no source and is withdrawn. What the
  source supports (its page 2) is that lam is a lower bound of the strong convexity constant.
- `cov_saga` (restated by `cov_saga_box2`): "there with delta = 2 lam" is not in the cited appendix; in the script
  the string points to, delta was tuned.
- `lkatyusha_cov_sr` and Section 12: the figure "23.2 instead of 34.4 median passes" is the estimate of the checker
  of the added baselines, whose record was not stored; the measured figures are those of the benchmark tables.
- `lsvrg_sr`, `lkatyusha_sr`, `lkatyusha_cov_sr`: "not a form printed in the source" is confirmed by the reader. The
  stored-residual forms use the memory of a SAGA table, the regime the source positions itself against.
- `cs_saga`, `wp_saga_muon` (arms): the attributions to Xu et al. (curvature weights) and to Mousse (whitened polar
  step) are to be read as "in the spirit of"; the report states the differences.
- `check_wcs.py`: test T3 does not cover the law `lip_x2`, and T4 runs `cov32_nus` only with `lip_m2` at rank 8 and
  never `cov32_srg`; for these two files the checks are those of the reader's record (law, mixture, unbiased weights
  by exact enumeration, refresh period, charges).
- scikit-learn: see Section 14 (one epoch of `sag`/`saga` is exactly one pass: scikit-learn does no table-fill pass,
  contrary to an earlier sentence of the docstring of `sklearn_ref.py`).

## 13. Hardening of the driver after its review (23 Dec 2026, 09:10 to 09:25)

Written by the orchestrator, in answer to the open findings of the reader of `drive.py` (record:
`paper/adam/notes/bench_check_driver.md`, findings D4 to D14). Status: implemented and tested by its author on a copy of
the result tree (cases below); not yet read by an independent agent.

**When a cell counts** (function `problems` of `drive.py`; `done` is "no problem"; `plan`, `work`, `submit` and `stale`
all use it). All of the following must hold:

1. the result file exists and is readable JSON;
2. its content names the cell of its path (`dataset`, `lam_name`, `track`, `b`, `method`);
3. it carries the reporting seeds 10 to 19, `override == {}` and `stall_rule_in_tuning == true`;
4. a stamp exists, and its hashes of the method file, of the method files this one loads and of the engine equal the
   present ones;
5. the stamp holds the SHA-256 of the canonical JSON text of this result (keys sorted, no spaces), so a result
   changed or replaced after its stamp does not count; the hash is unchanged by the bundles, which keep the JSON and
   not the bytes;
6. the result's reference value `fref` equals the one stored now under `adam/results/bench/ref/`.

`core.py` and `run.py` are not in the rule: `stale` lists the cells produced by another version of them for a decision
by hand, and must list nothing before a headline is computed. `stale` also lists every result file whose method file
does not exist.

**Transition.** The 807 stamps written before this change had no hash of their result. `drive.py backfill` added it
where the result file was last modified no later than five seconds after the end of the minute recorded in the stamp
(the stamp is written right after the run): all 807 qualified, none was refused. After the transition: stage A 453
cells, stage B 354 cells, the same counts as before it; `stale` lists nothing for either stage.

**Other changes.** `work`, `submit` and `refs` refuse to run when `ADAM_BENCH_OUT` is set. `work` goes on after a
failure of one method and exits non-zero when a method failed or timed out. `submit` rejects an unknown role, skips a
dataset whose reference file is unreadable, stops when `squeue` fails (an empty answer would free every claim), writes
the track into claims and job names, and gives `work` the minutes that `cluster.py` will really grant. `freeze` also
prints the hashes of `sklearn_ref.py`, `bundle.py`, `timing_jobs.py`, `cluster.py`, `hostlabel.py` and one hash of the
reference values. The four wrong statements of the module docstring are corrected.

**Cases run on the copy** (one cell, each change then undone): one value of the result changed; override set; five
seeds; another dataset named inside; stall rule off; another `fref`; reference file removed; stamp removed; stamp
without the hash; a result newer than its stamp given to `backfill` (refused). Each gives the expected reason. The same
result written with another indentation still counts.

**Limits that remain.** The data files are not pinned (a change of the data would show through the reference value).
`run.py`, frozen, does not write its result atomically. On `bundle.py` (09:40): `pack` now exits non-zero when a folder
is refused or a file is unreadable, names the old bundle left on disk, and packs nothing when the scheduler gives
fewer than 50 machine names (findings B3, B5, B7); B1 and B6 are documented in its docstring; B2, B4 and the
findings D15, D16 on the driver are open.

## 13b. After the independent check of Section 13 (23 Dec 2026, 20:40)

One agent that had not written these tools checked the driver, the bundle tool and the calendar tools
(`paper/adam/notes/bench_check_driver_fix.md`). What follows corrects Section 13 and says what changed afterwards.

**Sentences of Section 13 that said more than the code.** (1) "writes the track into claims and job names": the track
is written into every claim, and into the job name only when it is not `scaled`. (2) "the minutes that `cluster.py`
will really grant": the minutes are computed once per call of `submit`; a later job of the same batch may be cut
shorter by `cluster.py`, whose message goes to the log of the call. (3) "a change of the data would show through the
reference value": only if the reference value were computed again, and `refs` computes the missing ones only; the
data files are simply not pinned. (4) "B1 and B6 are documented in its docstring": the docstring says that a restored
file has the same JSON but not the same bytes and that removed files stay in an old bundle; it does not say that
file dates are lost by a round trip, nor that `unpack --force` overwrites files newer than the bundle. Both hold.

**Changes of 20:40.** `drive.py`: a result or a stamp that is valid JSON but not an object is now "unreadable result"
or "no stamp" instead of an exception that stopped `plan` and `stale`; the message of `submit` no longer speaks of a
night window; `freeze` also lists `compute_window.py`, `calc.sh`, `dev_copy.sh`, `dev_score.py`; the module docstring
no longer says that `headline.py` applies the rule. `bundle.py`: a folder with an unreadable result or stamp file is
not packed at all and keeps its old bundle (before, its bundle was rewritten without that file).

**Still open.** `headline.py` reads no stamp: the guarantee rests on the procedure "`stale` lists nothing before a
headline is computed" until the analysis tool calls `drive.problems` itself. The hashes that `backfill` added to the
807 earlier stamps rest on file dates (a result rewritten within its stamp's minute, or copied with its date kept,
would have been accepted); on the real tree every result was last modified within the minute of its stamp, and the
stamps written since hold a hash computed right after the run. The timing files and the scikit-learn files carry no
stamp. D12 (worker processes left by a timeout of `work`), D15, D16, B2 and B4 were not re-tested.
