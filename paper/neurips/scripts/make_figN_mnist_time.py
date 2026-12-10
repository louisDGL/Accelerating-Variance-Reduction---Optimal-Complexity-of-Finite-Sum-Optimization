"""Figure fig:time of the NeurIPS paper (file name figN_mnist_time): MNIST optimality gap against wall-clock seconds
(one thread). One panel, 3.2 in wide: median over the five confirmation seeds with interquartile band, the five methods,
colours, line styles and reference-bound line of paper/scripts/make_figP5_mnist.py (whose median_curve is used, on the
seconds column, index 2 of each point, instead of the gradient column 1).

Data: muon/results/SVRG_mnist.json, confirmed.<method>[*].points with columns [steps, component_gradients, seconds,
F_minus_F_ref]; reference.gap_upper_bound. Each curve stops at the last time shared by the five seeds. The paper script
is imported only for its constants and median_curve (it has no side effect at import).
Every plotted number is printed (median gap at fixed times, final time).

Run:    python paper/neurips/scripts/make_figN_mnist_time.py
Output: paper/neurips/figures/figN_mnist_time.png and .pdf
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
FIGURES = os.path.join(ROOT, "paper", "neurips", "figures")
NAME = "figN_mnist_time"

_spec = importlib.util.spec_from_file_location("make_figP5_mnist", os.path.join(ROOT, "paper", "scripts", "make_figP5_mnist.py"))
P5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P5)


def time_curve(runs, n_grid=480):
    """median_curve of figP5 on the seconds column: P5.median_curve reads column 1, so the points are re-ordered to
    put the seconds in that slot."""
    swapped = [{"points": [[p[0], p[2], p[1], p[3]] for p in r["points"]]} for r in runs]
    return P5.median_curve(swapped, n_grid)


def _plotstyle():
    sys.modules["common"] = types.SimpleNamespace(FIGURES=FIGURES)
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import plotstyle as ps
    ps.setup()
    return ps


def main():
    data = P5.load()
    ref = data["reference"]["gap_upper_bound"]
    ps = _plotstyle()
    curves = {}
    print(f"reference bound {ref:.3g}; median gap (q1, q3) at given seconds; end = last shared time")
    for key, label, slot, ls in P5.SERIES:
        x, q1, med, q3 = time_curve(data["confirmed"][key])
        curves[key] = (x, q1, med, q3)
        line = f"{label:<12} seconds {x[0]:.2f} to {x[-1]:.2f}; "
        for t in (5, 10, 20, 40):
            if t <= x[-1]:
                i = int(np.argmin(abs(x - t)))
                line += f"t={t}: {med[i]:.3g} ({q1[i]:.2g}, {q3[i]:.2g})  "
        line += f"end: {med[-1]:.3g} ({q1[-1]:.2g}, {q3[-1]:.2g})"
        print(line)
    fig = ps.figure(width=3.09, height=2.5)
    ax = fig.subplots()
    for key, label, slot, ls in P5.SERIES:
        x, q1, med, q3 = curves[key]
        col = P5._colour(ps, slot)
        ax.fill_between(x, q1, q3, color=col, alpha=0.12, linewidth=0)
        ax.plot(x, med, color=col, ls=ls, lw=1.4, label=label)
    ax.axhline(ref, color=ps.INK["muted"], lw=0.8, ls=(0, (2.0, 2.0)), zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(3e-13, 5)
    ax.set_yticks([1e0, 1e-3, 1e-6, 1e-9, 1e-12])
    ax.minorticks_off()
    ax.set_xlim(left=0)
    ax.set_xlabel("wall-clock time (s, one thread)")
    ax.set_ylabel(r"$F(W)-F_{\mathrm{ref}}$")
    ax.annotate("reference error bound", (0, ref), xytext=(3, -2), textcoords="offset points",
                ha="left", va="top", fontsize=ps.SMALL, color=ps.INK["secondary"])
    h, lab = ax.get_legend_handles_labels()
    ps.legend_below(fig, h, lab, ncol=3, handlelength=2.0, columnspacing=0.8, handletextpad=0.4)
    ps.savefig(fig, NAME)


if __name__ == "__main__":
    main()
