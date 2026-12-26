"""Figure "why the step may grow" of Section 3 (fig_growing.pdf) and the numbers of its caption. Reads fig_growing.json next to it, written by data_growing.py (whose header says what is run).    python3 make_fig_growing.py
Median over ten seeds, bands: least and largest value. RampSAGA: blue; best constant step, chosen in hindsight: violet; tuned Adam: orange (the colours of adam/recognized/figures.py)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAME = "RampSAGA"                                                       # printed name of the method (macro \RampL of the report)
HERE = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(os.path.join(HERE, "fig_growing.json"))); M, S = D["ridges"]["1"], D["ridges"]["0.01"]
INK, MUTED, GRID, BLUE, VIOLET, ORANGE, LIGHT = "#191919", "#666666", "#e7e7e7", "#257de0", "#6a4ce2", "#f47230", "#84b9f3"
DASH, DOTS, CHAIN = (0, (5, 2)), (0, (1, 1.2)), (0, (6, 1.5, 1, 1.5))
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "font.family": "serif", "mathtext.fontset": "cm", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(6.5, 2.75), gridspec_kw={"width_ratios": [0.85, 0.95, 1.35]}); LAST = 14


def line(a, x, o, color, first=0, last=None, scale=1.0, **k):
    y, lo, hi = (np.array(o[s], float)[first:last] * scale for s in ("median", "low", "high")); x = np.array(x, float)[first:last]
    a.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0); return a.plot(x, y, color=color, **k)[0]


# (a) the step in units of the inverse of the mean curvature, passes 2, 3, ...
T = np.arange(2, LAST + 1); step = lambda o: {k: v[:len(T)] for k, v in o["unit_step"].items()}; n = lambda o: min(len(T), len(o["unit_step"]["median"]))
h = [line(ax, T[:n(o)], step(o), c, lw=w, ls=ls) for o, c, w, ls in ((S["ramp"], LIGHT, 1.5, DASH), (M["ramp"], BLUE, 1.7, "-"), (M["const_cut"], VIOLET, 1.5, CHAIN))]
ax.legend(h, ["ridge $10^{-2}/n$", "ridge $1/n$", "best constant,\nridge $1/n$"], loc="upper left", frameon=False, handlelength=1.9, borderaxespad=0.1, labelspacing=0.35)
ax.set_xlim(1, LAST); ax.set_ylim(0, 6.6); ax.set_yticks([0, 1, 2, 3, 4]); ax.set_xticks([2, 6, 10, 14]); ax.set_xlabel("pass $T$"); ax.set_ylabel(r"step $\eta\times$ mean curvature"); ax.set_title("(a) the step", loc="left", weight="bold")

# (b) the error of the table at the end of a pass, and what enters the next one: step times this error; both divided by their first value (end of pass 1)
for o, c, ls in ((S["ramp"], LIGHT, DASH), (M["ramp"], BLUE, "-")):
    e, v = o["error"], o["enters"]; m = min(LAST, len(e["median"])); x = np.arange(1, m + 1); line(bx, x, {k: w[:m] for k, w in e.items()}, c, scale=1 / e["median"][0], lw=1.0, ls=ls, marker="o", ms=2.6, mfc="white", mew=0.8)
    m = min(LAST, len(v["median"])); x = np.arange(1, m + 1); line(bx, x, {k: w[:m] for k, w in v.items()}, c, scale=1 / v["median"][0], lw=1.7, ls=ls)
bx.legend([plt.Line2D([], [], color=INK, lw=1.7), plt.Line2D([], [], color=INK, lw=1.0, marker="o", ms=2.6, mfc="white", mew=0.8)], ["step $\\times$ error", "error of the table"], loc="lower left", frameon=False, handlelength=1.9, borderaxespad=0.1, labelspacing=0.35)
bx.set_yscale("log"); bx.minorticks_off(); bx.set_ylim(1e-4, 1.3); bx.set_xlim(1, LAST); bx.set_xticks([2, 6, 10, 14]); bx.set_xlabel("passes made"); bx.set_ylabel("relative to the end of pass 1"); bx.set_title("(b) the table", loc="left", weight="bold")

# (c) the gap against the reads
for k, c, ls in (("adam_0.001", ORANGE, DASH), ("adam_1e-06", ORANGE, DOTS), ("const_cut", VIOLET, CHAIN), ("ramp", BLUE, "-")): line(cx, M[k]["reads"], M[k], c, lw=1.7 if k == "ramp" else 1.5, ls=ls)
cx.set_xscale("log"); cx.set_yscale("log"); cx.set_xlim(0.25, 100); cx.set_ylim(1e-7, 20); cx.set_xticks([0.3, 1, 3, 10, 30, 100]); cx.set_xticklabels(["0.3", "1", "3", "10", "30", "100"]); cx.minorticks_off(); cx.set_yticks([1, 1e-2, 1e-4, 1e-6])
cx.set_xlabel("reads of the data (passes)"); cx.set_ylabel("relative gap"); cx.set_title("(c) the gap", loc="left", weight="bold")
B = {k: M[k]["cfg"]["b"] for k in ("adam_0.001", "adam_1e-06")}; assert B["adam_1e-06"] == M["n"]              # the batches that the tuning chose
for x, y, w, side in ((2.0, 5.0, "Adam tuned for $10^{-6}$\n(batch: all the rows)", "left"), (6.6, 2.6e-5, f"Adam tuned\nfor $10^{{-3}}$\n(batch: {B['adam_0.001']})", "left"), (8.8, 8e-7, NAME, "left"), (4.6, 1.1e-6, "best\nconstant\nstep", "right")): cx.text(x, y, w, fontsize=7.5, ha=side, va="center")
fig.tight_layout(w_pad=1.2)
fig.savefig(os.path.join(HERE, "fig_growing.pdf"), metadata={"CreationDate": None})

med = lambda o, t: np.median([v if v is not None else np.inf for v in o["hits"][t]]); span = lambda o, t: "%g to %g" % (min(v or np.inf for v in o["hits"][t]), max(v or np.inf for v in o["hits"][t]))
print(D["problem"], "n", M["n"], "d", M["d"], "K", M["K"])
for r, O in D["ridges"].items():
    for k in [k for k in O if k == "ramp" or k.startswith(("const", "adam"))]: print(f"ridge {r}/n {k:12s} c {O[k].get('c')}: reads " + ", ".join(f"{t}: {med(O[k], t):.3g} ({span(O[k], t)})" for t in ("0.01", "0.001", "1e-06")))
    for k, s in O["sweep"].items(): print(f"   {k}: " + "  ".join(f"c {c}: {v}" for c, v in s.items()))
    for k, s in O["sweep"].items(): print(f"   {k}, best constant for each gap: " + ", ".join(f"{t}: " + "%.4g (c %s)" % min((v[i], c) for c, v in s.items() if v[i] is not None) for i, t in enumerate(("0.01", "0.001", "1e-06"))))
    o = O["ramp"]; e, v = (np.array(o[k]["median"]) for k in ("error", "enters")); j = 12       # the step of pass 14 meets the table of the end of pass 13; the first one, of pass 2, that of the end of pass 1
    print(f"   from pass 2 to pass 14: step x curvature multiplied by {o['unit_step']['median'][j] / o['unit_step']['median'][0]:.3g}, the step itself by {v[j] / v[0] * e[0] / e[j]:.3g}, table error divided by {e[0] / e[j]:.4g}, their product divided by {v[0] / v[j]:.3g}")
    print("   step x curvature, passes 2...:", np.round(o["unit_step"]["median"], 2).tolist()); print("   table error / first:", np.round(np.array(o["error"]["median"]) / o["error"]["median"][0], 4).tolist()); print("   step x table error / first:", np.round(np.array(o["enters"]["median"]) / o["enters"]["median"][0], 4).tolist())
