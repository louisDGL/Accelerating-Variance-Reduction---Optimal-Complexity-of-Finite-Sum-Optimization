"""Plot the first two principal components of the Figure 1 inputs.

Run from the project root:
    python slides/new_figures/scripts/make_fig_data_alpha.py
"""
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "vrlab"))

from problems import make_logistic


def main():
    fig, axes = plt.subplots(1, 3, figsize=(3.48, 1.39), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.27, top=0.82, wspace=0.13)
    for ax, alpha in zip(axes, (0, 1, 2)):
        problem = make_logistic(n=1000, d=50, kappa=1e4, alpha=alpha, seed=0)
        centered = problem.X - problem.X.mean(axis=0)
        _, _, vectors = np.linalg.svd(centered, full_matrices=False)
        scores = centered @ vectors[:2].T
        scores /= scores[:, 0].std()
        ax.scatter(*scores.T, s=1.1, alpha=0.32, linewidths=0, color="#5e5e5e")
        ax.set(title=rf"$\alpha={alpha}$", xlim=(-4, 4), ylim=(-4, 4),
               xticks=(-3, 0, 3), yticks=(-3, 0, 3), aspect="equal")
        ax.title.set_fontsize(8)
        ax.tick_params(labelsize=6.5, length=2, pad=1.5, colors="#5e5e5e")
        ax.set_axisbelow(True)
        ax.grid(color="#e6e6e6", linewidth=0.45)
        for spine in ax.spines.values():
            spine.set_color("#b3b3b3")
            spine.set_linewidth(0.5)
    fig.supylabel("PC 2", x=0.015, fontsize=7.5)
    fig.supxlabel("PC 1", y=0.055, fontsize=7.5)
    fig.savefig(HERE.parent / "fig_data_alpha.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
