"""Slide 5: panel (a) of the paper's Figure 2 alone (certified and local constants of SAGA in three fixed metrics).

The data, the checks against muon/results/digest.md and the drawing function are those of the paper's script
(paper/scripts/make_figP2_geometry.py, imported unchanged). Differences, all in this script: one panel drawn at the
width of the slide, without the "(a)" title (the slide caption says what is plotted), and the colours of the talk
(main_style.py) instead of the paper's: identity = Euclidean SAGA in the talk's blue, one-shot polar metric in the
talk's orange (polar geometry), covariance metric (a Euclidean preconditioner) in a lighter blue of the same family.
The paper's figure is not touched.

Run from the project root:
    python slides/new_figures/scripts/make_figP2a_constants.py
Output: slides/new_figures/figP2a_constants.{png,pdf}
"""
import importlib.util
import os
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.abspath(os.path.join(HERE, ".."))                       # slides/new_figures
NAME = "figP2a_constants"

sys.modules["common"] = types.SimpleNamespace(FIGURES=OUT)              # plotstyle saves to common.FIGURES
sys.path.insert(0, HERE)
import main_style as ms  # noqa: E402  (talk colours; importing it does not switch on usetex)
from matplotlib.colors import to_hex  # noqa: E402

COVARIANCE_BLUE = "#4393c3"     # lighter blue, same family as the talk's Euclidean SAGA blue (ms.SAGA = #2166ac)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P2 = _load(os.path.join(ROOT, "paper", "scripts", "make_figP2_geometry.py"), "make_figP2_geometry")


def recolour(ax, leg, ps):
    """Paper palette -> talk palette, on the data and on the three metric entries of the legend (the two marker
    entries, global and local, stay neutral)."""
    new = {to_hex(ps.INK["secondary"]): ms.SAGA, to_hex(ps.ORANGE): ms.OURS, to_hex(ps.BLUE): COVARIANCE_BLUE}
    for line in ax.lines:
        for get, put in ((line.get_color, line.set_color), (line.get_markeredgecolor, line.set_markeredgecolor),
                         (line.get_markerfacecolor, line.set_markerfacecolor)):
            c = to_hex(get())
            if c in new:
                put(new[c])
    metric_handles = leg.legend_handles[:len(P2.ANCHORS)]
    for h in metric_handles:
        h.set_color(new[to_hex(h.get_color())])
    print("colours: " + ", ".join(f"{lab} {to_hex(h.get_color())}" for (_, lab, _), h in zip(P2.ANCHORS,
                                                                                              metric_handles)))


def main():
    A = P2.data_a(P2.R2.load("M7_summary"))
    worst = P2.print_a(A)
    if worst < 1.0 - 1e-9:
        raise SystemExit("a fixed metric beats the Euclidean certified constant on softmax: check the data")
    if not P2.check_a(A):
        raise SystemExit("the figure is not drawn: the numbers above disagree with the digest")
    ps = P2.R2._plotstyle()
    fig = ps.figure(width=5.6, height=2.35)
    ax = fig.add_subplot()
    title, leg, drawn = P2.panel_constants(ax, A, ps)
    title.set_text("")
    recolour(ax, leg, ps)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    lb, ab = leg.get_window_extent(rend), ax.bbox
    hit = P2.R2._inside(ax, lb, drawn, pad=2.0 * fig.dpi / 72.0)
    out = lb.x0 < ab.x0 - 1 or lb.x1 > ab.x1 + 1 or lb.y0 < ab.y0 - 1 or lb.y1 > ab.y1 + 1
    print("layout check (legend inside the axes and away from the data): "
          + ("ok" if not (hit or out) else f"legend on {hit} data points" if hit else "legend leaves the axes"))
    ps.savefig(fig, NAME)


if __name__ == "__main__":
    main()
