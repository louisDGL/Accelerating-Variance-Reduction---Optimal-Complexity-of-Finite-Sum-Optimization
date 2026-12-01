"""Main-talk graph 2 of 4 (slide 5): the predicted size of Muon's bias against runs on real data.

Data: panel (b) of figures/bias_law/fig_digits (experiments/bias_law/paper_figures/figC2_plot.py), read from the saved
figure data, nothing recomputed:
    results/bias_law/figure_data/fig_digits.json         runs of digits_sim.py, b <= 512, beta = 0 and beta = 0.9
    results/bias_law/figure_data/fig_digits_largeb.json  large-batch runs of digits_state.py, beta = 0, b > 512
Instance: ridge multi-output least squares on sklearn's digits (n = 1797, K x d = 4 x 16, lambda = 1e-3); Muon-type
polar steps on the minibatch gradient with decreasing steps (no table); y = excess loss of the limit point.
Prediction (dashed, no fitted constant): F(W_inf) - F_* = <g_*, H^{-1} g_*> / (2 b_eff^2), with g_* computed from the
second and third moments of the per-sample gradients at W_* and H the Hessian at W_*.

What the data say (printed below): within a factor 1.4 for b_eff >= 1800 (1.11-1.15 for b >= 2048), and 2-5 times
above the prediction for b_eff between 64 and 512: the law is a leading-order (large-batch) statement.

Run:    python slides/new_figures/scripts/make_figM2_bias_law.py
Output: slides/new_figures/figM2_bias_law.{pdf,png}
"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import main_style as ms  # noqa: E402
import numpy as np  # noqa: E402

plt = ms.setup()
DATA = os.path.join(ms.ROOT, "results", "bias_law", "figure_data")


def main():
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

    fig, ax = plt.subplots(figsize=(2.55, 1.8), layout="constrained")
    xx = np.array([3.0, 5e4])
    ax.plot(xx, pE / xx ** 2, color=ms.INK, ls=(0, (5, 3)), lw=1.6, zorder=1)
    ax.plot(x0, y0, color=ms.NO_TABLE, lw=1.4, marker="o", ms=6.0, mfc=ms.NO_TABLE, mec="white", mew=0.8, zorder=3,
            label="no momentum")
    ax.plot(x9, y9, color=ms.INK, lw=1.2, marker="s", ms=5.5, mfc="white", mec=ms.INK, mew=1.3, zorder=4,
            label="momentum 0.9")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(3, 5e4)
    ax.set_ylim(1e-10, 1)
    ax.set_yticks([1e-1, 1e-4, 1e-7, 1e-10])
    ax.set_xticks([1e1, 1e2, 1e3, 1e4])
    ax.minorticks_off()
    ax.tick_params(labelsize=10)
    ax.set_xlabel(r"effective batch size $b_{\mathrm{eff}}$", fontsize=11)
    ax.set_ylabel("excess loss", fontsize=11)
    # legend in the empty lower-left corner: the marker says which series is which (dots: no momentum, squares:
    # Muon's momentum 0.9); the two series collapse on b_eff, which is the point of drawing both
    ax.legend(loc="lower left", fontsize=9, handlelength=1.6, handletextpad=0.4, labelspacing=0.25, borderaxespad=0.3)
    ax.text(250, 4e-2, "prediction", ha="left", va="center", fontsize=11)
    ax.annotate("", xy=(4.2e3, 9.5e-8), xytext=(1.2e3, 2e-2),
                arrowprops=dict(arrowstyle="-", color=ms.INK, lw=0.8))
    ms.save(fig, "figM2_bias_law")
    for x, y in zip(x0 + x9, y0 + y9):
        print(f"b_eff {x:8.1f}  excess {y:.3e}  predicted {pE / x ** 2:.3e}  ratio {y / (pE / x ** 2):.2f}")


if __name__ == "__main__":
    main()
