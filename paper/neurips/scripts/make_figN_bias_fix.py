"""Figure fig:bias of the NeurIPS paper (file name figN_bias_fix): the bias of Muon-type steps on a minibatch and what a
variance-reduced estimator changes. One row of three panels, full width (5.5 in).

  (a) bias law on real data   excess loss of the limit point against the effective batch size b_eff, ridge
                              multi-output least squares on sklearn's digits (n = 1797, K x d = 4 x 16, lambda = 1e-3),
                              polar steps on the minibatch gradient with decreasing steps (no table), without momentum
                              and with momentum 0.9, against the prediction <g_*, H^-1 g_*> / (2 b_eff^2) (no fitted
                              constant). Same axes and series as slides/new_figures/figM2_bias_law.
  (b) batch one, least squares  distance to W_LS and to W_LAD against iterations (batch size 1) for polar steps on the
                              minibatch gradient and on the SAGA estimator (n = 2000, K = 2, d = 3, skewed residuals).
  (c) b x offset              batch size b times the nuclear norm of the gradient at the limit point: zero of the mean
                              field, minibatch runs, SAGA estimator.
Colours (convention of figP4_recipe): ORANGE = the SAGA table inside the polar step, MUTED grey = polar steps without a
table (minibatch gradient), black dashed = predictions; blue (Euclidean SAGA) does not appear.

Data: results/bias_law/figure_data/fig_digits.json (keys pred_excess_coef, rows[beta, b_eff, excess]) and
fig_digits_largeb.json (key state[b, all.loss_ratio]) for (a); muon/theory_checks/paper_figures_data.json, keys
noise_trace (checkpoints, mb_to_ls, mb_to_lad, saga_to_ls) and noise_offsets (rows[b, root_mean, run, saga]) for (b), (c).
The data functions of make_figM2_bias_law.py are COPIED (that script sets text.usetex=True at import, and no LaTeX is
installed); the plotting of (b), (c) is a recut of _noise_panel_trace/_noise_panel_offsets of make_paper_figures.py.
Every plotted number is printed.

Run:    python paper/neurips/scripts/make_figN_bias_fix.py
Output: paper/neurips/figures/figN_bias_fix.png and .pdf
"""
from __future__ import annotations

import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))           # paper/neurips/scripts -> project root
FIGURES = os.path.join(ROOT, "paper", "neurips", "figures")
DATA = os.path.join(ROOT, "results", "bias_law", "figure_data")
CACHE = os.path.join(ROOT, "muon", "theory_checks", "paper_figures_data.json")
NAME = "figN_bias_fix"
WIDTH = 5.36                                                              # saved (tight) figure: 5.5 in


def data_a():
    """Copied from make_figM2_bias_law.main: (x0, y0) no momentum, (x9, y9) momentum 0.9, pE prediction coefficient."""
    D = json.load(open(os.path.join(DATA, "fig_digits.json")))
    L = json.load(open(os.path.join(DATA, "fig_digits_largeb.json")))
    pE = D["pred_excess_coef"]
    r0 = [x for x in D["rows"] if x["beta"] == 0.0]
    r9 = [x for x in D["rows"] if x["beta"] == 0.9]
    sta = sorted([r for r in L["state"] if r["b"] > 512], key=lambda r: r["b"])
    x0 = [x["b_eff"] for x in r0] + [r["b"] for r in sta]
    y0 = [x["excess"] for x in r0] + [r["all"]["loss_ratio"] * pE / r["b"] ** 2 for r in sta]
    x9 = [x["b_eff"] for x in r9]
    y9 = [x["excess"] for x in r9]
    return x0, y0, x9, y9, pE


def data_bc():
    with open(CACHE, encoding="utf-8") as f:
        d = json.load(f)
    return d["noise_trace"], d["noise_offsets"]["rows"]


def _plotstyle():
    sys.modules["common"] = types.SimpleNamespace(FIGURES=FIGURES)      # plotstyle only needs common.FIGURES
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import plotstyle as ps
    ps.setup()
    return ps


def print_all(x0, y0, x9, y9, pE, tr, rows):
    print(f"(a) pred_excess_coef = {pE:.6e}; prediction = coef / b_eff^2")
    for tag, xs, ys in (("no momentum", x0, y0), ("momentum 0.9", x9, y9)):
        for x, y in zip(xs, ys):
            print(f"  {tag:12s} b_eff {x:8.1f}  excess {y:.3e}  predicted {pE / x ** 2:.3e}  ratio {y / (pE / x ** 2):.2f}")
    c = tr["checkpoints"]
    print(f"(b) {len(c)} checkpoints; iteration, minibatch to LS, minibatch to LAD, SAGA to LS")
    for i, t in enumerate(c):
        print(f"  {t:9.0f}  {tr['mb_to_ls'][i]:.4g}  {tr['mb_to_lad'][i]:.4g}  {tr['saga_to_ls'][i]:.4g}")
    print("(c) b, b x root_mean, b x run, b x saga")
    for r in rows:
        print(f"  b = {int(r['b']):3d}  {r['b'] * r['root_mean']:.4f}  {r['b'] * r['run']:.4f}  {r['b'] * r['saga']:.4g}")


def panel_a(ax, x0, y0, x9, y9, pE, ps):
    INK = ps.INK
    xx = np.array([3.0, 5e4])
    ax.plot(xx, pE / xx ** 2, color=INK["primary"], ls=(0, (4, 2)), lw=1.2, zorder=1, label="prediction (no fit)")
    ax.plot(x0, y0, color=INK["muted"], lw=1.4, marker="o", ms=4.5, mec=INK["surface"], mew=0.6, zorder=3,
            label="no momentum")
    ax.plot(x9, y9, color=INK["muted"], lw=1.0, marker="s", ms=4.0, mfc=INK["surface"], mec=INK["muted"], mew=1.0, zorder=4,
            label="momentum 0.9")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(3, 5e4)
    ax.set_ylim(1e-14, 1)
    ax.set_yticks([1e-1, 1e-4, 1e-7, 1e-10, 1e-13])
    ax.set_xticks([1e1, 1e2, 1e3, 1e4])
    ax.minorticks_off()
    ax.set_xlabel(r"effective batch size $b_{\mathrm{eff}}$")
    ax.set_ylabel("excess loss")
    ax.set_title("(a) Bias law", loc="left")
    h, lab = ax.get_legend_handles_labels()
    order = [1, 2, 0]
    ps.legend(ax, handles=[h[i] for i in order], labels=[lab[i] for i in order], loc="lower left", handlelength=1.8,
              handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3)


def panel_b(ax, tr, ps):
    INK = ps.INK
    c = np.array(tr["checkpoints"])
    ax.plot(c, tr["mb_to_ls"], color=INK["muted"], marker="o", ms=2.8, lw=1.4, label="minibatch, to LS")
    ax.plot(c, tr["mb_to_lad"], color=INK["muted"], marker="o", ms=2.8, lw=1.4, ls=(0, (4, 2)), mfc=INK["surface"],
            label="minibatch, to LAD")
    ax.plot(c, tr["saga_to_ls"], color=ps.ORANGE, marker="s", ms=2.8, lw=1.4, label="SAGA, to LS")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("iteration (batch size 1)")
    ax.set_ylabel("distance to solution")
    ax.set_title("(b) Batch one", loc="left")
    ax.set_ylim(1e-8, 40.0)
    ax.set_yticks([1e0, 1e-2, 1e-4, 1e-6, 1e-8])
    ax.minorticks_off()
    ps.legend(ax, loc="lower left", handlelength=1.8, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3)


def panel_c(ax, rows, ps):
    INK = ps.INK
    b = np.array([r["b"] for r in rows], dtype=float)
    ax.plot(b, [r["b"] * r["root_mean"] for r in rows], color=INK["primary"], ls=(0, (4, 2)), lw=1.2, label="mean-field zero")
    ax.plot(b, [r["b"] * r["run"] for r in rows], color=INK["muted"], marker="o", ms=4.0, ls="", mec=INK["surface"],
            mew=0.6, label="minibatch runs")
    ax.plot(b, [r["b"] * r["saga"] for r in rows], color=ps.ORANGE, marker="s", ms=4.0, ls="", mec=INK["surface"],
            mew=0.6, label="SAGA estimator", clip_on=False, zorder=5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(b); ax.set_xticklabels([f"{int(x)}" for x in b])
    ax.minorticks_off()
    ax.set_ylim(0.0, 0.36)
    ax.set_xlabel("batch size b")
    ax.set_ylabel(r"$b\,\|\nabla F\|_*$ at limit")
    ax.set_title("(c) b × offset", loc="left")
    ps.legend(ax, loc="lower right", bbox_to_anchor=(1.0, 0.07), handlelength=1.2, handletextpad=0.4, borderpad=0.2,
              labelspacing=0.25)


def main():
    x0, y0, x9, y9, pE = data_a()
    tr, rows = data_bc()
    print_all(x0, y0, x9, y9, pE, tr, rows)
    ps = _plotstyle()
    fig = ps.figure(width=WIDTH, height=2.2)
    fig.get_layout_engine().set(w_pad=0.03, wspace=0.03)
    gs = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.9))
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    panel_a(axes[0], x0, y0, x9, y9, pE, ps)
    panel_b(axes[1], tr, ps)
    panel_c(axes[2], rows, ps)
    ps.savefig(fig, NAME)


if __name__ == "__main__":
    main()
