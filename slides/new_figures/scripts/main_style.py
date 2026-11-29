"""Style of the four graphs of the redesigned main talk (slides/new_figures/figM*).

One colour per optimizer family, the same on every slide (colour only where the difference matters):
    NO_TABLE  grey    estimators without variance reduction: SGD, Muon on the minibatch gradient, MARS-M
    SAGA      blue    Euclidean SAGA (and B-SAGA), the baseline
    OURS      orange  a SAGA table fed to Muon's polar step (solid: exact polar factor, dashed: Newton-Schulz ns5)
    INK       black   text, axes, theoretical predictions (dashed)

Text is set by LaTeX in Computer Modern Sans, as in the beamer slides, so that the figures match the slide fonts.
The figures are drawn at the size at which the slides include them (width= the figure's natural width), so a font
size here is the font size on the slide (body text of the slides: 11 pt).

Run the scripts from the project root:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python slides/new_figures/scripts/make_figM1_saga_vs_sgd.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.abspath(os.path.join(HERE, ".."))

INK = "#111111"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
NO_TABLE = "#8c8c8c"
SAGA = "#2166ac"
OURS = "#d95f02"

FONT = 12          # pt on the slide
SMALL = 11


def setup():
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath,amssymb}\renewcommand{\familydefault}{\sfdefault}",
        "font.family": "sans-serif",
        "font.size": FONT,
        "axes.labelsize": FONT,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "lines.linewidth": 2.4,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "legend.frameon": False,
        "pdf.fonttype": 42,
    })
    return plt


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=250)
    print(f"saved slides/new_figures/{name}.{{pdf,png}}")
