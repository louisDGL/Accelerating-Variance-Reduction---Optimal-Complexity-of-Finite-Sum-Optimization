"""Figure "in the mean the table is a momentum" of Section 4 (fig_momentum.pdf) and the numbers of its caption. Reads fig_momentum.json next to it, written by data_momentum.py (whose header gives the problem and the
equations). Statements: propositions go2-mean, go2-lim, theorem go2-last of report/theory/r14_ode.tex.    python3 make_fig_momentum.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); D = json.load(open(os.path.join(HERE, "fig_momentum.json")))
INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
SHADE = {0.03: "#0e3d7e", 0.2: "#257de0", 1.0: "#84b9f3"}; MARK = {0.03: "o", 0.2: "s", 1.0: "^"}
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "font.family": "serif", "mathtext.fontset": "cm", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.55), gridspec_kw={"width_ratios": [1.25, 1.0]})

# (a) the paths
t, fine = np.array(D["times"]), np.array(D["fine"]); ax.axhline(0, color=MUTED, lw=0.6)
for m in D["modes"]:
    q = m["q"]; c = SHADE[q]; k = slice(0, None, 4) if q == 0.03 else slice(0, None, 2)
    if q == 0.03: ax.fill_between(t, m["low"], m["high"], color=c, alpha=0.15, lw=0, zorder=1)           # single runs: 10 to 90 %
    ax.plot(fine, m["frozen"], color=MUTED, lw=1.0, ls=(0, (4, 2)), zorder=2); ax.plot(fine, m["limit"], color=c, lw=1.5, zorder=3)
    ax.plot(t[k], np.array(m["mean"])[k], ls="none", marker=MARK[q], ms=4.2, mfc="white", mec=c, mew=1.0, zorder=4)
ax.set_xlim(0, 40); ax.set_ylim(-0.38, 1.42); ax.set_yticks([0, 0.5, 1]); ax.set_xlabel("passes $T$"); ax.set_ylabel("mean error $e(T)/e(0)$"); ax.set_title("(a) the mean of many runs", loc="left", weight="bold")
fig.tight_layout(w_pad=2.0)

# (b) the exponents
E = D["exponent"]; T1, T2 = E["times"][-2:]; P = sorted(E["points"], key=lambda p: p["c"]); c = np.array([p["c"] for p in P]); ex = lambda k: np.array([-np.log(p[k][-1] / p[k][-2]) / np.log(T2 / T1) for p in P]); law = lambda c: np.minimum(2, (1 + 1 / c) / 2)
x = np.linspace(0.113, 1.06, 800); bx.plot(x, law(x), color=BLUE, lw=1.5); bx.plot(c, ex("value"), ls="none", marker="o", ms=4.2, mfc="white", mec=BLUE, mew=1.0, zorder=4); bx.plot(c, ex("frozen"), color=MUTED, lw=1.0, ls=(0, (4, 2)))
bx.set_xscale("log"); bx.minorticks_off(); bx.set_xlim(0.113, 1.06); bx.set_ylim(0.8, 2.25); bx.set_yticks([1, 1.5, 2]); bx.set_xticks([1 / 8, 1 / 4, 1 / 3, 1 / 2, 1]); bx.set_xticklabels(["1/8", "1/4", "1/3", "1/2", "1"]); bx.set_xlabel("growth $c$ of the step per pass"); bx.set_ylabel("exponent of the decay")
bx.set_title("(b) how fast, against the growth", loc="left", weight="bold")
for q, x, y in ((1.0, 4.0, -0.3), (0.2, 10.0, -0.3), (0.03, 25.7, -0.3)): ax.text(x, y, f"$q={q:g}$", fontsize=7.5, ha="center", va="center")
h = [plt.Line2D([], [], color=SHADE[0.2], lw=1.5, marker="s", ms=4.2, mfc="white", mew=1.0), plt.Line2D([], [], color=MUTED, lw=1.0, ls=(0, (4, 2)))]
ax.legend(h, [f"table: {D['runs']:,} runs (marks)\nand the limiting equation (line)", "table frozen at zero"], loc="upper right", bbox_to_anchor=(1.0, 1.0), frameon=False, handlelength=2.2, borderaxespad=0.0, labelspacing=0.4)
for v, s, side in ((1 / 4, "$r=3$", "right"), (1 / 3, "$r=2$", "left")): bx.plot([v, v], [0.8, 2.2], color=MUTED, lw=0.6, zorder=1); bx.text(v * (0.985 if side == "right" else 1.015), 2.13, s, fontsize=7.5, ha=side, va="center")
bx.text(0.43, 1.8, "with the table", fontsize=7.5, ha="left", va="center"); bx.text(0.35, 0.91, "table frozen at zero", fontsize=7.5, color=MUTED, ha="left", va="center")
fig.savefig(os.path.join(HERE, "fig_momentum.pdf"), metadata={"CreationDate": None})

print("runs", D["runs"], "rows", D["n"], "slope", D["slope"])
for m in D["modes"]:
    lim = np.interp(t, fine, m["limit"]); low = int(np.argmin(m["limit"])); z = np.array(m["limit"]); s = np.flatnonzero(z < 0)
    print(f"q {m['q']}: |mean - limit| at most {np.abs(np.array(m['mean']) - lim).max():.4f}, standard error at most {max(m['error']):.4f}; limit crosses 0 at T = {fine[s[0]] if len(s) else None}, least {z[low]:.3f} at {fine[low]}; at T = 20: table {np.interp(20, fine, z):.3f}, frozen "
          f"{np.interp(20, fine, m['frozen']):.3f}; at 40: {z[-1]:.4f}, {m['frozen'][-1]:.4f}; frozen runs - frozen limit {np.abs(np.array(m['frozen_mean']) - np.interp(t, fine, m['frozen'])).max():.4f}; 10-90 % of single runs at 20: {np.interp(20, t, m['low']):.2f} {np.interp(20, t, m['high']):.2f}")
print(f"exponents between {T1} and {T2} passes:"); [print(f"  c {a:.3f} r {1 / a - 1:.2f}: {b:.3f}, law {l:.3f}; frozen table {z:.3f}") for a, b, l, z in zip(c, ex("value"), law(c), ex("frozen"))]
