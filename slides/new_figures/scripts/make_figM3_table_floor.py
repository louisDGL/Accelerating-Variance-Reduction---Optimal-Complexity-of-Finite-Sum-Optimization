"""Main-talk graph 3 of 4 (slide 9): with a SAGA table, Muon's cooldown reaches rounding precision; without one it
stalls at 8-15 % of the initial squared distance.

Data: panel (a) of Figure 4 of the paper (paper/scripts/make_figP4_recipe.py, whose loader data_a is imported
unchanged): experiment M9, part C, least squares (`ls-cond`: n = 200, K x d = 8 x 40, kappa = 1e4), batch one,
300 passes, median over five seeds of ||W_t - W_*||_F^2 / ||W_*||_F^2 (W_0 = 0, so this is the fraction of the
initial squared distance). The cooldowns lr_t = lr_0 q^(t b / n) are NOT the same, and the runs without a table were not tuned on their own (they
use the point tuned for ns5 + Nesterov with the table):
    SAGA table + exact polar factor, no momentum            q = 0.8,  lr_0 = 0.3
    SAGA table + ns5 + Nesterov 0.9 (Muon's map), eps 1e-7  q = 0.8,  lr_0 = 0.1
    no table: minibatch gradient, ns5 + Nesterov 0.9        q = 0.75, lr_0 = 0.3   (the schedule selected for Muon)
    no table: MARS-M (variance reduction by momentum)       q = 0.75, lr_0 = 0.3
The run of ns5 with eps = 1e-30 (also in Figure 4(a), it reaches about 4e-30) is not drawn; the talk mentions it.

Run:    python slides/new_figures/scripts/make_figM3_table_floor.py
Output: slides/new_figures/figM3_table_floor.{pdf,png}
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import main_style as ms  # noqa: E402

sys.path.insert(0, os.path.join(ms.ROOT, "paper", "scripts"))
import make_figP4_recipe as p4  # noqa: E402
import numpy as np  # noqa: E402

plt = ms.setup()

DRAW = {   # legend label of make_figP4_recipe.A_SERIES -> (colour, line style, z-order)
    "exact polar factor": (ms.OURS, "-", 5),
    "Muon's recipe (ns5)": (ms.OURS, (0, (5, 2.2)), 4),
    "minibatch gradient": (ms.NO_TABLE, "-", 3),
    "MARS-M": (ms.NO_TABLE, (0, (5, 2.2)), 2),
}


def main():
    A = {s["legend"]: s for s in p4.data_a(p4.load("M9_summary.json"))}
    fig, ax = plt.subplots(figsize=(5.6, 2.25), layout="constrained")
    for name, (c, ls, z) in DRAW.items():
        s = A[name]
        ax.plot(s["passes"], s["median"], color=c, ls=ls, zorder=z, lw=2.4 if ls == "-" else 2.2)
    ax.set_yscale("log")
    ax.set_xlim(0, 300)
    ax.set_ylim(1e-35, 10)
    ax.set_yticks([1, 1e-10, 1e-20, 1e-30])
    ax.minorticks_off()
    ax.set_xlabel("passes over the dataset")
    ax.set_ylabel("relative squared distance\nto the optimum", linespacing=1.1)
    # direct labels, at the right end of each curve
    nt = [float(np.median(A[k]["final"])) for k in ("minibatch gradient", "MARS-M")]
    ax.text(298, 3.0, r"Muon, no table: \textbf{8--15\,\%} remains", ha="right", va="bottom", color=ms.INK)
    ax.text(298, 1e-17 * 3, r"SAGA table + Newton--Schulz: $\mathbf{\approx 10^{-18}}$", ha="right", va="bottom",
            color=ms.INK)
    ax.text(298, 1e-29 / 6, r"SAGA table + exact polar: $\mathbf{\approx 10^{-29}}$", ha="right", va="top",
            color=ms.INK)
    ms.save(fig, "figM3_table_floor")
    for k, s in A.items():
        print(f"{k:28s} final per seed: {', '.join(f'{v:.2g}' for v in s['final'])}; median curve end "
              f"{s['median'][-1]:.2g}")
    print(f"no table, median of final values: minibatch {nt[0]:.3f}, MARS-M {nt[1]:.3f}")


if __name__ == "__main__":
    main()
