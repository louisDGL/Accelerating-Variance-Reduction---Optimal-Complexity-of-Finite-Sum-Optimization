"""Curves of a method next to tuned Adam and Ramp, one panel per task, in a PNG or PDF file (needs matplotlib)."""
import math
from pathlib import Path

INK, SOFT, HAIR, PAPER = "#191919", "#666666", "#e4e4e4", "#ffffff"
SERIES = (("mine", "#257de0"), ("tuned Adam", "#f47230"), ("Ramp", "#00b894"))          # a colour belongs to a method, whatever is drawn
FLOOR = 1e-9


def _drawn(c):
    """The points to draw: at most 1, the gap of the start, and nothing after the end of the runs (1e-9)."""
    out = {}
    for x in sorted(c):
        if c[x] > 0 and math.isfinite(c[x]):
            out[x] = min(1.0, max(c[x], FLOOR))
            if c[x] <= 1.01 * FLOOR:
                break
    return out


def curves(label, panels, path, subtitle=""):
    """panels: [(title, {"mine": {passes: gap}, "tuned Adam": ..., "Ramp": ...})]."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise ValueError("a picture needs matplotlib, which is not installed here")
    panels = [(t, {k: _drawn(c) for k, c in curve.items() if c}) for t, curve in panels]
    k = len(panels)
    cols = min(4, k)
    lines = math.ceil(k / cols)
    width, height = (6.4, 4.4) if k == 1 else (3.0 * cols + 0.5, 2.5 * lines + 1.1)
    fig, axes = plt.subplots(lines, cols, figsize=(width, height), sharex=True, sharey=True, squeeze=False, facecolor=PAPER)
    seen = []
    for ax, (title, curve) in zip(axes.flat, panels):
        ax.set(xscale="log", yscale="log", xlim=(0.22, 115), ylim=(FLOOR / 1.6, 2.5))
        ax.set_facecolor(PAPER)
        ax.grid(True, color=HAIR, linewidth=0.75)
        ax.set_axisbelow(True)
        ax.minorticks_off()
        ax.set_xticks([0.25, 1, 4, 20, 100], ["0.25", "1", "4", "20", "100"])
        ax.set_yticks([1, 1e-2, 1e-4, 1e-6, 1e-8])
        ax.tick_params(length=0, labelsize=8.5, colors=SOFT)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=9.5, color=INK, loc="left")
        for i, (name, colour) in enumerate(SERIES):
            if c := curve.get(name):
                x = sorted(c)
                ax.plot(x, [c[u] for u in x], color=colour, linewidth=2, solid_capstyle="round", solid_joinstyle="round", zorder=5 - i)
                ax.plot(x[-1:], [c[x[-1]]], "o", color=colour, markersize=7, markeredgecolor=PAPER, markeredgewidth=1.5, zorder=8 - i)
                if name not in seen:
                    seen.append(name)
    for ax in list(axes.flat)[k:]:
        ax.set_visible(False)
    names = {"mine": label, "tuned Adam": "Adam, tuned on each task", "Ramp": "Ramp"}
    keys = [plt.Line2D([], [], color=c, linewidth=2, marker="o", markersize=6, markeredgecolor=PAPER, label=names[n]) for n, c in SERIES if n in seen]
    top = 1 - 0.62 / height
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.02, 1.0), ncols=len(keys), frameon=False, fontsize=9.5, labelcolor=INK, handlelength=1.6)
    fig.text(0.035, 1 - 0.47 / height, subtitle or "Gap to the minimum (1 at the start), by number of passes. Median of the seeds.", fontsize=8.5, color=SOFT, va="center")
    fig.supxlabel("passes over the data", fontsize=9, color=SOFT, y=0.02 if k == 1 else 0.01)
    fig.tight_layout(rect=(0.01, 0, 1, top))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=PAPER)
    plt.close(fig)
    print(f"curves drawn in {path}")


def title(task, z):
    name = z.get("title", task)
    return (name if len(name) <= 18 else name[:17] + "\u2026") + (f"  (n {z['n']:,}, {z['d']} x {z['K']})" if z else "")


def of_record(record, path, tasks=None):
    """The panels of a scored method: the tasks asked for, or up to twelve of the set, from its best to its worst ratio at 1e-3."""
    import judge
    B, lam = judge.opponents(), record["lam"]
    if not tasks:
        rows = sorted((r for r in judge.against(record, "adam", 1e-3)["rows"]), key=judge._charged)
        tasks = [r["problem"] for r in rows]
        if len(tasks) > 12:
            tasks = [tasks[round(i * (len(tasks) - 1) / 11)] for i in range(12)]
    panels = []
    for t in tasks:
        if t not in record["tasks"]:
            raise ValueError(f"{t} is not in this record: {', '.join(list(record['tasks'])[:8])}, ...")
        z = B.get(t, {})
        c = {"mine": record["tasks"][t].get("curve", []), "tuned Adam": z.get(lam, {}).get("curve", {}).get("adam", []), "Ramp": z.get(lam, {}).get("curve", {}).get("ramp", [])}
        panels.append((title(t, z), {k: dict(map(tuple, v)) for k, v in c.items()}))
    curves(record["label"], panels, path, "Gap to the minimum (1 at the start), by number of passes. Median of the seeds. From the best task to the worst, by the ratio to Adam at 1e-3." if len(panels) > 1 else "")
