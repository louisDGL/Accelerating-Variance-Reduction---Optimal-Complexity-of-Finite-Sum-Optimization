"""Figure 5 of the paper paper/paper_saga_to_muon.tex (file name figP5_mnist): Euclidean and polar variance-reduced
methods on ridge softmax regression on MNIST (experiment exp_SVRG_mnist). One panel: optimality gap F(W) - F_ref
(median over five confirmation seeds, interquartile band) against component-gradient evaluations, in passes over the
n = 60,000 images (the budget all methods share: 65 passes). The numbers of updates and the times quoted in the text
are printed by print_all.

Each curve stops at the last point shared by the five seeds. The grey line is the certified error bound of the
reference value F_ref (||grad F(W_ref)||_F^2 / (2 lambda)); gaps below it are not resolved.

The script reads muon/results/SVRG_mnist.json (written by `python muon/experiments/exp_SVRG_mnist.py --data
mnist.npz`) and prints every number quoted in the text of the paper.

Run:    python paper/scripts/make_figP5_mnist.py
Output: paper/figures/figP5_mnist.png and .pdf
"""
from __future__ import annotations

import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))                 # paper/scripts -> project root
RESULTS = os.path.join(ROOT, "muon", "results", "SVRG_mnist.json")
FIGURES = os.path.join(ROOT, "paper", "figures")
NAME = "figP5_mnist"
FLOOR = 1e-15
# (key in the results, label in the paper, colour slot, line style)
SERIES = (
    ("SVRG", "SVRG", "MUTED", (0, (4.0, 1.8))),
    ("L-SVRG", "L-SVRG", "ORANGE", (0, (1.0, 1.4))),
    ("SAGA", "SAGA", "BLUE", "-"),
    ("L-SVRG–Muon", "L-SVRG-Muon", "MAGENTA", "-"),
    ("SAGA–Muon", "SAGA-Muon", "GREEN", "-"),
)


def load():
    with open(RESULTS, encoding="utf-8") as f:
        return json.load(f)


def median_curve(runs, n_grid=480):
    """Median and quartiles over the seeds of log10 of the gap, interpolated on a common grid of gradient
    evaluations (column 1 of the recorded points)."""
    traj = [np.asarray(r["points"], dtype=float) for r in runs]
    lo_x, hi_x = max(t[0, 1] for t in traj), min(t[-1, 1] for t in traj)
    x = np.linspace(lo_x, hi_x, n_grid)
    y = np.stack([np.interp(x, t[:, 1], np.log10(np.maximum(t[:, 3], FLOOR))) for t in traj])
    q1, med, q3 = 10.0 ** np.quantile(y, [0.25, 0.5, 0.75], axis=0)
    return x, q1, med, q3


def first_hit(run, target):
    return next((p for p in run["points"] if p[3] <= target), None)


def print_all(data):
    n, b = data["problem"]["n"], data["protocol"]["batch"]
    ref = data["reference"]["gap_upper_bound"]
    m = data["protocol"]["periodic_inner_steps"]
    print(f"n = {n}, b = {b}, lambda = {data['problem']['lambda']}, passes = {data['protocol']['passes']}, "
          f"inner steps of SVRG m = {m}, reference bound = {ref:.3g}")
    print(f"cost of an update in gradients: SAGA {b}; SVRG 2b + n/m = {2 * b + n / m:.1f} on average")
    for key, label, *_ in SERIES:
        runs = data["confirmed"][key]
        rule = data["selected"][key]
        steps = np.median([r["steps"] for r in runs])
        secs = np.median([r["elapsed"] for r in runs])
        final = np.median([r["points"][-1][3] for r in runs])
        line = (f"{label:<12} rule {rule}  updates {steps:.0f}  refreshes "
                f"{np.median([r['snapshot_refreshes'] for r in runs]):.0f}  seconds {secs:.2f}  "
                f"us/update {secs / steps * 1e6:.0f}  final gap {final:.2g}")
        for target in (1e-3, 1e-4, 1e-6, ref):
            hits = [h for r in runs if (h := first_hit(r, target)) is not None]
            name = "ref" if target == ref else f"{target:g}"
            line += (f"\n      to {name}: {len(hits)}/5 seeds" if len(hits) < len(runs) else
                     f"\n      to {name}: passes {np.median([h[1] for h in hits]) / n:.1f}, "
                     f"updates {np.median([h[0] for h in hits]):.0f}, seconds {np.median([h[2] for h in hits]):.2f}")
        print(line)
    for key, mem in data["memory"].items():
        print(f"memory {key:<12} state kept between updates {mem['persistent_bytes'] / 2**20:.2f} MiB")
    print(f"images and labels {data['problem']['dataset_bytes'] / 2**20:.0f} MiB")


# ----------------------------------------------------------------------------------------------------------------------
# figure (style of the main project: experiments/plotstyle.py)
# ----------------------------------------------------------------------------------------------------------------------
def _plotstyle():
    sys.modules.setdefault("common", types.SimpleNamespace(FIGURES=FIGURES))   # plotstyle only needs common.FIGURES
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import plotstyle as ps
    ps.setup()
    return ps


def _colour(ps, slot):
    return {"ORANGE": ps.ORANGE, "BLUE": ps.BLUE, "GREEN": ps.GREEN, "MAGENTA": ps.MAGENTA,
            "MUTED": ps.INK["secondary"]}[slot]


def panel(ax, data, ps):
    n = data["problem"]["n"]
    for key, label, slot, ls in SERIES:
        x, q1, med, q3 = median_curve(data["confirmed"][key])
        col = _colour(ps, slot)
        ax.fill_between(x / n, q1, q3, color=col, alpha=0.12, linewidth=0)
        ax.plot(x / n, med, color=col, ls=ls, lw=1.5, label=label)
    ax.axhline(data["reference"]["gap_upper_bound"], color=ps.INK["muted"], lw=0.8, ls=(0, (2.0, 2.0)), zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(3e-13, 5)
    ax.set_yticks([1e0, 1e-3, 1e-6, 1e-9, 1e-12])
    ax.minorticks_off()
    ax.set_xlim(left=0)
    ax.set_xlabel("gradient passes (1 pass = 60,000 evaluations)")
    ax.set_ylabel(r"$F(W)-F_{\mathrm{ref}}$")


def main():
    data = load()
    print_all(data)
    ps = _plotstyle()
    fig = ps.figure(width=4.4, height=3.0)
    ax = fig.subplots()
    panel(ax, data, ps)
    ax.annotate("reference error bound", (1, data["reference"]["gap_upper_bound"]), xytext=(0, 3),
                     textcoords="offset points", fontsize=ps.SMALL, color=ps.INK["secondary"])
    handles, labels = ax.get_legend_handles_labels()
    ps.legend_below(fig, handles, labels, ncol=3, handlelength=2.4)
    ps.savefig(fig, NAME)


if __name__ == "__main__":
    main()
