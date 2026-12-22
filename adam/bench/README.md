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
  "b", "cfg", "prob"}`. The step must not modify `W`, `omega` may be overwritten. The mean is recomputed from the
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
    def step_with_rec(state, W, omega, t, info):
        info["rec"] = rec
        return step(state, W, omega, t, info)
    return core.saga_run(prob, cfg, seed, rec, step_with_rec, b=prob.b, order=SPEC["fixed"]["order"])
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

## 7. Validation

See the section "Validation numbers" at the end of this file (filled from the output of `run.py check` and of the
commands quoted there).

## 8. Deviations from the orchestrator's specification, and limits

- The default step of SAGA uses the constant of Gower et al. (2019, arXiv:1901.09401, Proposition 3.8 (iv), eq. (24),
  page 6): `L_b = n(b-1)/(b(n-1)) L + (n-b)/(b(n-1)) L_max` with `L` the smoothness constant of the **whole
  objective** (`lambda_max(X^T X)/(2n) + lam` here), not the mean of the `L_i` (the specification's `L_bar`, a looser
  upper bound). `L` is estimated by 10 power iterations on a fixed subsample of `min(n, 2048)` rows, charged through
  the added primitive `gram_matvec` (`2048 * 10 / (K n)` passes: 0.93 pass on phishing, 0.03 on covtype).
- Added primitives and arguments: `gram_matvec`, `probabilities`, `squared=` in the two backprojections, `idx=None`
  and `R=` in `hess_vec_residuals`, `idx=None`/`w=None` in `weighted_gram`; `rec.room`, `rec.passes`.
- `prob.b` carries the batch size of the cell (sensitivity runs: `--b 16`, `--b 1024`).
- `saga_run` returns the iterate and has the extra argument `remean`.
- Hyperparameter kind `log1m` and the optional keys `ratio`, `role` in `SPEC`.
- Extra command `check`.
- Limits: passes-to-target has the resolution of the checkpoints; the loop seconds stored by `tune` are measured in
  a pool (indicative), the seconds of the protocol are those of `time`; `report` prints the tables as text (no
  performance profiles yet); the recomputation of the table mean once per pass is not charged in passes but its
  time is counted.
