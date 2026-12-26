"""Figure "the method in one picture" of Section 3 (fig_method.pdf): how Adam and RampSAGA use the rows of the data. A drawing: no data file; the lengths of the bars and the curves come from the formulas below.

    python3 make_fig_method.py        (writes fig_method.pdf next to it)

(a) Adam: weight beta^k of the gradient met k visits ago in the running mean m (beta = 0.7 in the drawing), slope at the start of the step, step that shrinks.
(b) RampSAGA: weight 1/n of the last residual of each row in the mean gradient J, slope at the end of the row's own (implicit) step, step that grows up to the limit set by the ridge."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

NAME = "RampSAGA"                                                       # printed name of the method (macro \RampL of the report)
HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, SOFT, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "text.color": INK, "pdf.fonttype": 42})
W, H = 65.0, 32.5                                                       # tenths of an inch
fig = plt.figure(figsize=(W / 10, H / 10)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
text = lambda x, y, s, **k: ax.text(x, y, s, **{"ha": "center", "va": "center", "fontsize": 8, **k})


def arrow(a, b, color=INK, lw=1.1, rad=0.0, **k):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=8, lw=lw, color=color, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", **k))


def box(x, y, w, h, s, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc="white", ec=color, lw=1.2)); text(x + w / 2, y + h / 2, s, fontsize=9)


def cells(x0, y0, names, weights, color, mark=None, top=5.0):
    """One square per visit or per row, and above it a bar: the weight of its gradient in the mean."""
    for i, (s, v) in enumerate(zip(names, weights)):
        x = x0 + 2.6 * i; here = i == mark
        ax.add_patch(Rectangle((x, y0), 2.2, 2.2, fc=color if here else "white", ec=color if here else MUTED, lw=0.8)); text(x + 1.1, y0 + 1.05, s, color="white" if here else INK, fontsize=8)
        ax.add_patch(Rectangle((x + 0.35, y0 + 2.7), 1.5, top * v, fc=color, ec="none"))


def slope(x0, y0, end, color):
    """The loss of one row along its step: start w0 = 1.6, length 1.45, slope of w^2/2 at the start (explicit) or at the end (implicit)."""
    sx, sy = 3.0, 3.1; f = lambda w: w * w / 2; X = lambda w: x0 + sx * (w + 1.75); Y = lambda v: y0 + sy * v
    w = np.linspace(-1.6, 1.9, 100); ax.plot(X(w), Y(f(w)), color=MUTED, lw=1.0)
    g, w0 = 1.45, 1.6; w1 = w0 / (1 + g) if end else w0 * (1 - g); at = w1 if end else w0
    t = np.array([at - (1.0 if end else 0.62), at + (1.05 if end else 0.28)]); ax.plot(X(t), Y(f(at) + at * (t - at)), color=color, lw=1.8)
    ax.plot(X(w0), Y(f(w0)), "o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=5); ax.plot(X(w1), Y(f(w1)), "o", ms=5, mfc=INK, mec=INK, zorder=5)
    arrow((X(w0), y0 - 1.0), (X(w1), y0 - 1.0), lw=1.0)
    for v in (w0, w1): ax.plot([X(v)] * 2, [y0 - 1.0, Y(f(v)) - 0.45], color=MUTED, lw=0.5, zorder=1)
    text(X(w0) + 0.2, y0 - 2.1, "start", fontsize=7, color=MUTED); text(X(w1), y0 - 2.1, "end", fontsize=7, color=MUTED)


def length(x0, y0, grows, color):
    ax.plot([x0, x0, x0 + 10.5], [y0 + 6.3, y0, y0], color=MUTED, lw=0.7); s = np.linspace(0, 1, 200)
    v = np.minimum(0.14 + 1.25 * s, 0.86) if grows else 0.9 / (1 + 6 * s)
    ax.plot(x0 + 0.3 + 9.7 * s, y0 + 6.2 * v, color=color, lw=1.8); text(x0 + 5.2, y0 - 1.1, "passes", fontsize=7, color=MUTED); text(x0 - 0.9, y0 + 3.2, "step", fontsize=7, color=MUTED, rotation=90)


for x0, title in ((0.6, "(a) Adam: an average over time"), (34.1, f"(b) {NAME}: an average over the rows")): ax.text(x0, H - 1.6, title, fontsize=9, weight="bold", va="center")
ax.plot([32.5, 32.5], [0.8, H - 0.6], color=SOFT, lw=0.8)

# memory: the stream of Adam, the table of RampSAGA
Y0 = 19.6
cells(0.8, Y0, "52715382", 0.7 ** np.arange(7, -1, -1), ORANGE, mark=7)
arrow((0.8, Y0 - 1.0), (21.4, Y0 - 1.0), MUTED, 0.8); text(11, Y0 - 2.1, "rows met, in the order of time", fontsize=7.5, color=MUTED)
text(8.2, Y0 + 8.3, "weight of a gradient:\nfades with its age", fontsize=7.5)
box(26.2, Y0 - 0.6, 4.6, 3.6, "$W$", INK); arrow((22.0, Y0 + 1.2), (26.0, Y0 + 1.2), ORANGE, 1.6); text(24.0, Y0 + 2.5, "$m$", fontsize=9)
cells(34.3, Y0, "12345678", np.full(8, 0.42), BLUE, mark=4)
text(44.6, Y0 + 7.3, "table with one entry $R_i$ per row:\nweight $1/n$, whatever its age", fontsize=7.5)
box(59.7, Y0 - 0.6, 4.6, 3.6, "$W$", INK); arrow((55.5, Y0 + 1.2), (59.5, Y0 + 1.2), BLUE, 1.6); text(57.5, Y0 + 2.5, "$J$", fontsize=9)
low = Y0 - 2.4; ax.plot([45.8, 45.8, 62.0, 62.0], [Y0 - 1.0, low, low, Y0 - 1.6], color=INK, lw=1.0, solid_joinstyle="miter")
arrow((45.8, low), (45.8, Y0 - 0.2), lw=1.0); arrow((62.0, low), (62.0, Y0 - 0.8), lw=1.0)
text(49.6, low - 1.2, "a visited row corrects its own entry and moves $W$", fontsize=7.5)

# slope and length of the step
for x0, end, color, a, b in ((0.8, False, ORANGE, "slope taken at the start", "step must shrink"), (34.3, True, BLUE, "slope taken at the end", "step grows to a limit")):
    text(x0 + 6.4, 12.9, a, fontsize=8); slope(x0, 4.6, end, color); text(x0 + 22.6, 12.9, b, fontsize=8); length(x0 + 17.4, 3.5, end, color)
fig.savefig(os.path.join(HERE, "fig_method.pdf"), metadata={"CreationDate": None})
