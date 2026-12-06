"""Benchmark Euclidean and polar variance-reduced methods on ridge softmax MNIST.

Use the convex MNIST objective from Johnson and Zhang (2013), Figure 2.
Periodic SVRG uses their last-iterate snapshot (Option I), in minibatches.

Run from the project root with one BLAS thread and an MNIST NPZ archive:
  python muon/experiments/exp_SVRG_mnist.py --data /path/to/mnist.npz
Requires NumPy, SciPy (reference solve), and Matplotlib (figures).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from hashlib import file_digest
from itertools import product
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg.blas import dgemm
from scipy.optimize import minimize

MUON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MUON.parent))
from muon.lab.problems import SoftmaxProblem
from muon.lab.vrmuon import VRMuon

LAMBDA = 1e-4
TARGETS = (1e-3, 1e-4)
METHODS = {
    "SVRG": ("periodic", False),
    "L-SVRG": ("loopless", False),
    "SAGA": ("saga", False),
    "L-SVRG–Muon": ("loopless", True),
    "SAGA–Muon": ("saga", True),
}
COLORS = dict(zip(METHODS, ("#555a64", "#bd592a", "#2468a2", "#ac3791", "#08795d")))


@dataclass(frozen=True)
class StepRule:
    rate: float
    decay: float = 1.0


def scores(X, W):
    # Transposed views pass the row-major arrays to BLAS without copying the data.
    return dgemm(1.0, W.T, X.T, trans_a=True).T


def feature_product(residuals, X, scale=1.0):
    return dgemm(scale, X.T, residuals.T, trans_b=True).T


def objective(prob, W):
    return float(prob._loss_rows(scores(prob.X, W)).mean() + 0.5 * prob.lam * np.vdot(W, W))


def reference(prob, cache, key):
    def value_and_grad(flat):
        W = flat.reshape(prob.K, prob.d)
        logits = scores(prob.X, W)
        offset = logits.max(axis=1)
        resid = np.exp(logits - offset[:, None])
        normalizer = resid.sum(axis=1)
        rows = np.arange(prob.n)
        loss = (np.log(normalizer) + offset - logits[rows, prob.y]).mean()
        resid /= normalizer[:, None]
        resid[rows, prob.y] -= 1.0
        value = loss + 0.5 * prob.lam * np.vdot(flat, flat)
        gradient = feature_product(resid, prob.X, 1 / prob.n) + prob.lam * W
        return value, gradient.ravel()

    if cache is not None and cache.exists():
        with np.load(cache) as cached:
            if cached["key"].item() != key:
                raise ValueError("The reference cache belongs to another dataset or objective")
            W = cached["W"]
            iterations = int(cached["iterations"])
    else:
        solution = minimize(
            value_and_grad, np.zeros(prob.K * prob.d), method="L-BFGS-B", jac=True,
            options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 2500, "maxcor": 12},
        )
        W = prob.remove_gauge(solution.x.reshape(prob.K, prob.d))
        iterations = solution.nit
        if cache is not None:
            np.savez(cache, key=key, W=W, iterations=iterations)
    value, gradient = value_and_grad(W.ravel())
    grad_norm = float(np.linalg.norm(gradient))
    bound = grad_norm**2 / (2 * prob.lam)
    if bound > min(TARGETS) / 1000:
        raise RuntimeError(f"Reference gap certificate too large: {bound:g}")
    return float(value), {"objective": float(value), "iterations": iterations,
                          "gradient_frobenius": grad_norm, "gap_upper_bound": bound}


def run(prob, method, rule, batch, seed, passes, f_ref, *, trace=True):
    estimator, polar = METHODS[method]
    n, X = prob.n, prob.X
    period = round(n / batch)
    draw_seed, refresh_seed = np.random.SeedSequence(seed).spawn(2)
    draw = np.random.default_rng(draw_seed)
    coin = np.random.default_rng(refresh_seed)

    def full_residuals(W):
        return prob._residual_rows(scores(X, W))

    # Time live optimization, including setup, full refreshes and polar updates.
    started = perf_counter()
    W = np.zeros((prob.K, prob.d))
    if polar:
        update = VRMuon(prob, estimator="sgd", batch=batch, placement="joint", length="const",
                        lr=rule.rate, schedule="geometric", lr_decay=rule.decay)
        map_state = update.init_state(W)

    residuals = full_residuals(W)
    mean = feature_product(residuals, X, 1 / n)
    if estimator == "saga":
        table = residuals
    else:
        snapshot = W.copy()
    del residuals

    grads, steps, refreshes = n, 0, 0
    elapsed = perf_counter() - started
    state_bytes = W.nbytes + mean.nbytes + (table.nbytes if estimator == "saga" else snapshot.nbytes)
    if polar:
        state_bytes += update.basis.nbytes
    points = []
    if trace:
        points.append([steps, grads, elapsed, objective(prob, W) - f_ref])
    checkpoint = grads + n // 2

    started = perf_counter()
    while True:
        refresh = ((steps > 0 and steps % period == 0) if estimator == "periodic"
                   else estimator == "loopless" and coin.random() < batch / n)
        next_cost = batch if estimator == "saga" else 2 * batch + n * refresh
        if grads + next_cost > passes * n:
            break
        if estimator == "periodic" and refresh:
            snapshot = W
            mean = feature_product(full_residuals(snapshot), X, 1 / n)
        indices = draw.choice(n, batch, replace=False, shuffle=False)
        Xb = X[indices]
        current = prob._residual_rows(scores(Xb, W), indices)
        previous = (table[indices] if estimator == "saga"
                    else prob._residual_rows(scores(Xb, snapshot), indices))
        delta = feature_product(current - previous, Xb)
        base = mean + prob.lam * W
        direction = delta / batch
        if polar:
            displacement, _ = update.step(W, base, direction, map_state, steps)
        else:
            displacement = rule.rate * (base + direction)

        if estimator == "saga":
            mean += delta / n
            table[indices] = current
        if estimator == "loopless" and refresh:
            # The loopless coin refreshes to the pre-update iterate, independently of the minibatch.
            snapshot = W
            mean = feature_product(full_residuals(snapshot), X, 1 / n)
        W = W - displacement
        steps += 1
        grads += next_cost
        refreshes += int(refresh)

        if trace and grads >= checkpoint:
            elapsed += perf_counter() - started
            points.append([steps, grads, elapsed, objective(prob, W) - f_ref])
            while grads >= checkpoint:
                checkpoint += n // 2 if checkpoint < 8 * n else n
            started = perf_counter()
    elapsed += perf_counter() - started
    if not points or points[-1][0] != steps:
        points.append([steps, grads, elapsed, objective(prob, W) - f_ref])
    return {"seed": seed, "points": points, "steps": steps, "grads": grads, "elapsed": elapsed,
            "snapshot_refreshes": refreshes, "persistent_bytes": state_bytes}


def first_hit(run_result, target):
    return next((row for row in run_result["points"] if row[3] <= target), None)


def summarize(runs):
    med = np.median([r["points"][-1] for r in runs], axis=0)
    hits = {}
    for target in TARGETS:
        found = [row for r in runs if (row := first_hit(r, target)) is not None]
        hits[str(target)] = {"count": len(found), "median_among_hits": (
            np.median(found, axis=0).tolist() if found else None
        )}
    return {"final_checkpoint_median": med.tolist(), "targets": hits}


def experiment(args):
    with args.data.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
    with np.load(args.data) as data:
        y = data["y_train"]
        X = data["x_train"].reshape(len(y), -1).astype(np.float64)
    X /= 255.0
    if (X.shape, y.shape, int(y.min()), int(y.max())) != ((60000, 784), (60000,), 0, 9):
        raise ValueError("Expected the full standard training split of MNIST")
    prob = SoftmaxProblem(X, y, K=10, lam=LAMBDA, name="MNIST")
    print("Solving the full-data reference objective", flush=True)
    f_ref, ref = reference(prob, args.reference_cache, f"{checksum}/{LAMBDA}/no-intercept-v1")
    print(f"Reference F={f_ref:.12f}, certificate={ref['gap_upper_bound']:.3g}", flush=True)

    euclidean = [StepRule(rate) for rate in (0.025, 0.10, 0.25, 0.50, 0.85, 1.25, 2.0, 3.0, 5.0)]
    polar = [StepRule(rate, decay) for rate, decay in product((0.01, 0.04, 0.12), (0.65, 0.85, 0.95))]
    tuning_seeds, seeds = (0, 1), (10, 11, 12, 13, 14)
    selected, tuning, confirmed = {}, {}, {}
    for method, (_, is_polar) in METHODS.items():
        candidates = []
        for rule in polar if is_polar else euclidean:
            gaps = [run(prob, method, rule, args.batch, seed, args.tune_passes, f_ref,
                        trace=False)["points"][-1][3]
                    for seed in tuning_seeds]
            score = float(np.median(gaps))
            candidates.append({"rule": asdict(rule), "gaps": gaps, "score": score})
            print(f"Tune {method:<12} {rule.rate:>5g} q={rule.decay:g}: {score:.4g}", flush=True)
        best = min(candidates, key=lambda c: c["score"])
        selected[method] = StepRule(**best["rule"])
        tuning[method] = candidates

    for method, rule in selected.items():
        confirmed[method] = [run(prob, method, rule, args.batch, seed, args.passes, f_ref) for seed in seeds]
        print(f"Confirm {method}: {summarize(confirmed[method])}", flush=True)

    memory = {method: {"persistent_bytes": runs[0]["persistent_bytes"]} for method, runs in confirmed.items()}

    return {
        "problem": {"data": "MNIST train", "sha256": checksum, "n": prob.n, "d": prob.d,
                    "classes": prob.K, "lambda": prob.lam, "intercept": False, "dtype": str(X.dtype),
                    "pixels_divisor": 255, "dataset_bytes": X.nbytes + y.astype(np.int64).nbytes},
        "protocol": {"batch": args.batch, "tuning_passes": args.tune_passes, "passes": args.passes,
                     "tuning_seeds": tuning_seeds, "confirmation_seeds": seeds,
                     "periodic_inner_steps": round(prob.n / args.batch),
                     "loopless_refresh_probability": args.batch / prob.n,
                     "checkpoint_columns": ["steps", "component_gradients", "seconds", "F_minus_F_ref"],
                     "platform": platform.platform(),
                     "processor": platform.processor(), "numpy": np.__version__, "scipy": scipy.__version__},
        "reference": ref, "tuning": tuning, "selected": {k: asdict(v) for k, v in selected.items()},
        "confirmed": confirmed, "summaries": {k: summarize(v) for k, v in confirmed.items()},
        "memory": memory,
    }


def plot_results(data, output_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#26313e", "text.color": "#26313e",
        "xtick.color": "#26313e", "ytick.color": "#26313e",
    })
    n = data["problem"]["n"]
    batch = data["protocol"]["batch"]
    passes = data["protocol"]["passes"]
    seeds = len(data["protocol"]["confirmation_seeds"])
    floor = 1e-15
    reference_bound = data["reference"]["gap_upper_bound"]

    def curve(ax, name, runs, linestyle):
        # Median and quartiles over the seeds, against gradient evaluations (column 1), in passes.
        trajectories = [np.asarray(r["points"]) for r in runs]
        low_x = max(t[0, 1] for t in trajectories)
        high_x = min(t[-1, 1] for t in trajectories)
        x = np.linspace(low_x, high_x, 480)
        y = np.stack([np.interp(x, t[:, 1], np.log10(np.maximum(t[:, 3], floor)))
                      for t in trajectories])
        low, middle, high = 10.0 ** np.quantile(y, [0.25, 0.5, 0.75], axis=0)
        ax.fill_between(x / n, low, high, color=COLORS[name], alpha=0.13, linewidth=0)
        ax.plot(x / n, middle, color=COLORS[name], label=name, linewidth=2, linestyle=linestyle)

    fig, ax = plt.subplots(figsize=(9.0, 6.4))
    fig.subplots_adjust(left=0.12, right=0.97, top=0.75, bottom=0.17)
    fig.text(0.12, 0.94, "Convergence on MNIST", fontsize=20, weight="bold")
    fig.text(0.12, 0.895, f"Ridge softmax  ·  batch of {batch} images  ·  "
             f"{seeds} seeds  ·  budget of {passes} gradient passes", fontsize=11)
    styles = {"SVRG": "--", "L-SVRG": ":"}
    for name, runs in data["confirmed"].items():
        curve(ax, name, runs, styles.get(name, "-"))
    ax.set(xlabel="Gradient passes (1 = 60,000 evaluations)",
           ylabel=r"Optimality gap, $F(W)-F_{\rm ref}$")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=13))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(color="#e1e6ec", linewidth=0.7, which="major")
    ax.set_axisbelow(True)
    notes = "Curves · median. Shaded bands · interquartile range. Each curve stops at the last point shared by the five seeds."
    if ax.get_ylim()[0] < reference_bound:
        ax.axhline(reference_bound, color="#89939d", linewidth=1, linestyle=(0, (3, 3)))
        notes += "\nGrey horizontal line · error bound of the reference value."
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.11, 0.87), ncols=3,
               frameon=False, columnspacing=2.0)
    fig.text(0.12, 0.025, notes, fontsize=9, linespacing=1.6)
    fig.savefig(output_dir / "SVRG_mnist_convergence.png", dpi=210, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    fig.subplots_adjust(left=0.22, right=0.95, bottom=0.17, top=0.72)
    fig.text(0.22, 0.92, "Optimizer memory on MNIST", fontsize=20, weight="bold")
    fig.text(0.22, 0.85, "State kept between two steps (images and labels not counted)",
             fontsize=11)
    names = list(reversed(METHODS))
    levels = np.arange(len(names))
    values = [data["memory"][name]["persistent_bytes"] / (1024**2) for name in names]
    ax.barh(levels, values, color=[COLORS[name] for name in names], height=0.58)
    for level, value in zip(levels, values):
        ax.text(value + max(values) * 0.025, level, f"{value:.2f}", va="center")
    ax.set(xlabel="Memory (MiB)", xlim=(0, max(values) * 1.22))
    ax.set_yticks(levels, names)
    ax.xaxis.grid(color="#e1e6ec")
    ax.set_axisbelow(True)
    fig.text(0.22, 0.04, "Iterate, snapshot or SAGA table, mean gradient and (Muon) gauge basis.", fontsize=9)
    fig.savefig(output_dir / "SVRG_mnist_memory.png", dpi=210, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--tune-passes", type=int, default=16)
    parser.add_argument("--passes", type=int, default=65)
    parser.add_argument("--reference-cache", type=Path)
    parser.add_argument("--results", type=Path, default=MUON / "results" / "SVRG_mnist.json")
    parser.add_argument("--figure-dir", type=Path, default=MUON / "figures")
    parser.add_argument("--plot-only", action="store_true", help="Use the existing results JSON")
    args = parser.parse_args()
    if args.plot_only:
        data = json.loads(args.results.read_text(encoding="utf-8"))
    else:
        if args.data is None:
            parser.error("--data is required for running the benchmark")
        if not (1 < args.batch <= 60000 and 1 < args.tune_passes <= args.passes):
            parser.error("require 1 < batch <= 60000 and 1 < tune-passes <= passes")
        data = experiment(args)
        args.results.parent.mkdir(parents=True, exist_ok=True)
        args.results.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.figure_dir.mkdir(parents=True, exist_ok=True)
    plot_results(data, args.figure_dir)


if __name__ == "__main__":
    main()
