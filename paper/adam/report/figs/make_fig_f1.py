"""Figure of Finding 1 of the report of the Adam study (section sec_f1.tex): Example B, a noise law for which Adam's
mean field has three zeros, and where Adam's runs end according to their start.

Reads adam/results/t1_monotone.json only (written by adam/checks/t1_monotone.py; note
paper/adam/notes/t1_convergence.tex, subsection "Several zeros") and writes fig_f1.pdf next to this script.

  panel (a)  the mean field phi(G) of Example B on the interval spanned by the four stored check points. The file
             stores the field at these four points and its three zeros, not a curve: the curve is recomputed here
             from the stored law with the five-lag enumeration of the note (243 histories per point, lags >= 5
             replaced by their means), and the script checks it against the seven stored values and against a
             six-lag enumeration. The stored values are drawn as markers.
  panel (b)  for each step schedule and each start, the range over 24 seeds of the end point of Adam (mean of the
             last tenth of the iterates), as stored under review/adam_runs_refined, with the stored counts.

Run from anywhere (about two seconds on one core):  python3 paper/adam/report/figs/make_fig_f1.py
It prints every number quoted in the text from this figure.
"""
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
INK, GREY, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"


def phi_enum(Gs, atoms, probs, b1, b2, K):
    """E[m / sqrt(v)] at frozen gradient G (eps = 0): exact enumeration of the K newest lags of a finitely supported
    noise, older lags replaced by their means (same formula as phi_enum of adam/checks/t1_monotone.py)."""
    idx = np.array(list(itertools.product(range(len(atoms)), repeat=K))).T
    xi, p = atoms[idx], np.prod(probs[idx], axis=0)
    wk = (1 - b1) * b1 ** np.arange(K)
    uk = (1 - b2) * b2 ** np.arange(K)
    s2 = float((probs * atoms ** 2).sum())
    out = np.empty(len(Gs))
    for i, G in enumerate(Gs):
        g = G + xi
        m = (wk[:, None] * g).sum(0) + b1 ** K * G
        v = (uk[:, None] * g * g).sum(0) + b2 ** K * (G * G + s2)
        out[i] = float((p * m / np.sqrt(v)).sum())
    return out


def main():
    res = json.loads((ROOT / "adam" / "results" / "t1_monotone.json").read_text())
    ex = next(e for e in res["examples"] if e["name"].startswith("B:"))
    rev = res["review"]
    atoms, probs, b1, b2 = np.array(ex["atoms"]), np.array(ex["probs"]), ex["b1"], ex["b2"]
    zeros = rev["refined_zeros"]["B"]["zeros"]
    zs = [z[0] for z in zeros]
    pts = ex["between_zeros"]

    print("== Example B (stored law) ==")
    print(f"  atoms {np.round(atoms, 5).tolist()}  probabilities {probs.tolist()}  mean {float((probs * atoms).sum()):.1e}")
    print(f"  beta1 = {b1:g}  beta2 = {b2:g}  beta1^2/beta2 = {ex['b1sq_over_b2']:.4f}  eps = 0")
    print("  zeros (review, root finder, evaluator L): " + ", ".join(f"{z:.6f} ({k})" for z, k in zeros))
    print(f"  largest |L - E| over the three zeros: {rev['refined_zeros']['B']['max_L_minus_E']:.1e}")
    print("  zeros with eps = 1e-5 (review, evaluator E): "
          + ", ".join(f"{z:.6f}" for z, _ in rev["refined_zeros"]["B"]["zeros_eps"])
          + f"  (largest shift {rev['refined_zeros']['B']['max_shift_eps']:.2e})")
    print("  stored field values between the zeros:")
    for q in pts:
        print(f"    phi({q['G']:.6f}) = {q['laplace']:+.6f} (L)  {q['enum']:+.6f} (E, K=5)  "
              f"{q['mc']:+.6f} +- {q['mc_se']:.6f} (M)")
    for q in pts[1:3]:
        print(f"    Monte Carlo at {q['G']:.6f}: {abs(q['mc']) / q['mc_se']:.1f} standard errors from zero")

    # panel (a): the curve, recomputed and checked against the stored values
    lo, hi = pts[0]["G"], pts[-1]["G"]
    G = np.unique(np.concatenate([np.linspace(lo, hi, 500), 1.0 + np.geomspace(2e-5, 6e-3, 160),
                                  1.0 - np.geomspace(2e-5, 2.8e-3, 60)]))
    f5 = phi_enum(G, atoms, probs, b1, b2, 5)
    f6 = phi_enum(G, atoms, probs, b1, b2, 6)
    at_pts = phi_enum(np.array([q["G"] for q in pts]), atoms, probs, b1, b2, 5)
    d_enum = max(abs(a - q["enum"]) for a, q in zip(at_pts, pts))
    d_lap = max(abs(a - q["laplace"]) for a, q in zip(at_pts, pts))
    at_zeros = np.abs(phi_enum(np.array(zs), atoms, probs, b1, b2, 5)).max()
    nsign = int((np.sign(f5[1:]) != np.sign(f5[:-1])).sum())
    print("== panel (a): curve recomputed in this script (five-lag enumeration), checks ==")
    print(f"  {len(G)} points of [{lo:.6f}, {hi:.6f}]; sign changes of the curve: {nsign}")
    print(f"  largest difference with the stored values at the four points: {d_enum:.1e} (stored E), {d_lap:.1e} (stored L)")
    print(f"  largest |phi| at the three stored zeros: {at_zeros:.1e}")
    print(f"  largest difference between five and six lags on the curve: {np.abs(f5 - f6).max():.1e}")
    inner = (G > zs[0]) & (G < zs[2])
    print(f"  between the first and the third zero: max {f5[inner].max():+.6f} at G = {G[inner][f5[inner].argmax()]:.4f}, "
          f"min {f5[inner].min():+.6f} at G = {G[inner][f5[inner].argmin()]:.4f}")
    assert d_enum < 1e-9 and d_lap < 1e-6 and at_zeros < 1e-6 and nsign == 3

    # panel (b): the stored runs
    runs = [r for r in rev["adam_runs_refined"] if r["example"] == "B"]
    print("== panel (b): Adam on F(w) = w^2/2 (stored review runs; end point = mean of the last tenth of the iterates) ==")
    for r in runs:
        j = int(np.argmax(r["counts"]))
        print(f"  {r['schedule']:5s} steps (first step {r['first_step']:.3g}), eps = {r['eps']:g}, start {r['w0']:+.3f}, "
              f"T = {r['T']:.0e}, seeds {r['seed_offset']}..{r['seed_offset'] + r['seeds'] - 1}: counts at the three zeros "
              f"{r['counts']}; end points in [{r['tail_min']:.6f}, {r['tail_max']:.6f}]; largest distance to zero "
              f"{zs[j]:.6f}: {r['max_dist'][j]:.2e}")
    for sched in ("small", "large"):
        for eps in sorted({r["eps"] for r in runs}):
            sel = [r for r in runs if r["schedule"] == sched and r["eps"] == eps]
            worst = [max(x for x in r["max_dist"] if x is not None) for r in sel]
            print(f"  {sched} steps, eps = {eps:g}: largest distance per start "
                  + ", ".join(f"{w:.2e}" for w in worst))

    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "axes.linewidth": 0.6, "font.family": "serif",
                         "mathtext.fontset": "cm", "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": GREY})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.4), gridspec_kw=dict(width_ratios=[1.0, 1.0]))

    # (a)
    ylim = 0.0125
    ax.axhline(0.0, color=GREY, lw=0.6)
    ax.plot(G, f5, color=INK, lw=1.3, zorder=3)
    place = {"first": ((1.0075, -0.0100), "left"), "middle": ((1.0195, 0.0030), "left"), "third": ((1.0705, -0.0042), "left")}
    for (z, kind), name in zip(zeros, ("first", "middle", "third")):
        ax.plot([z], [0.0], marker="o", ms=5.5, mfc=INK if kind == "up" else "white", mec=INK, mew=1.0, ls="none",
                zorder=5)
        xy, ha = place[name]
        ax.annotate(f"{name} zero\n{z:.6f}", (z, 0.0), xytext=xy, ha=ha, va="center", fontsize=8, linespacing=1.05,
                    arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5, shrinkA=1, shrinkB=3))
    mid = [q for q in pts if abs(q["laplace"]) < ylim]
    ax.plot([q["G"] for q in mid], [q["laplace"] for q in mid], marker="D", ms=4.5, mfc="white", mec=INK, mew=1.0,
            ls="none", zorder=6)
    for q in mid:
        up = q["laplace"] > 0
        ax.annotate(f"{q['laplace']:+.6f}".replace("-", "\u2212"), (q["G"], q["laplace"]),
                    xytext=(5, 4) if up else (0, -6), textcoords="offset points", ha="left" if up else "center",
                    va="bottom" if up else "top", fontsize=8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-ylim, ylim)
    ax.set_yticks([-0.01, -0.005, 0.0, 0.005, 0.01])
    ax.set_xlabel("frozen gradient $G$")
    ax.set_ylabel(r"mean step $\phi(G)$", labelpad=2)
    ax.set_title("(a) mean field of Example B: three zeros", fontsize=8.5, loc="left", pad=11)

    # (b)
    rows = [("small", "left"), ("small", "right"), ("large", "left"), ("large", "right")]
    style = {0.0: dict(color=BLUE, marker="o", mfc=BLUE, ls="-", dy=0.16, label=r"$\varepsilon=0$"),
             1e-5: dict(color=ORANGE, marker="s", mfc="white", ls="--", dy=-0.16, label=r"$\varepsilon=10^{-5}$")}
    for (z, kind), name in zip(zeros, ("first", "middle", "third")):
        bx.axvline(z, color=GREY, lw=0.7, ls="-" if kind == "up" else ":", zorder=1)
        ha, dx = {"first": ("right", -0.0008), "middle": ("left", 0.0008), "third": ("center", 0.0)}[name]
        bx.text(z + dx, 3.62, name, ha=ha, va="bottom", fontsize=8, color=INK)
    labels = []
    for i, (sched, start) in enumerate(rows):
        y = 3 - i
        for eps, st in style.items():
            r = next(q for q in runs if q["schedule"] == sched and q["start"] == start and q["eps"] == eps)
            c = 0.5 * (r["tail_min"] + r["tail_max"])
            bx.plot([r["tail_min"], r["tail_max"]], [y + st["dy"]] * 2, color=st["color"], lw=2.0, ls="-",
                    solid_capstyle="butt", zorder=3)
            bx.plot([c], [y + st["dy"]], marker=st["marker"], ms=5.0, mfc=st["mfc"], mec=st["color"], mew=1.1,
                    ls="none", zorder=4, label=st["label"] if i == 0 else None)
            assert max(r["counts"]) == r["seeds"] == 24
        r0 = next(q for q in runs if q["schedule"] == sched and q["start"] == start and q["eps"] == 0.0)
        where = ("first", "middle", "third")[int(np.argmax(r0["counts"]))]
        bx.text(1.0320, y, f"24 of 24 at the {where} zero", ha="center", va="center", fontsize=8, color=INK,
                bbox=dict(fc="white", ec="none", pad=1.0), zorder=2)
        labels.append(f"{sched} steps,\nstart ${r0['w0']:+.3f}$".replace("+", ""))
    bx.set_yticks([3, 2, 1, 0])
    bx.set_yticklabels(labels, linespacing=1.05)
    bx.tick_params(axis="y", length=0)
    bx.set_ylim(-0.95, 4.05)
    bx.set_xlim(0.9935, 1.0715)
    bx.set_xticks([1.00, 1.02, 1.04, 1.06])
    bx.set_xlabel("end point of the run (range over 24 seeds)")
    bx.legend(loc="lower center", ncol=2, frameon=False, handletextpad=0.3, columnspacing=1.2,
              bbox_to_anchor=(0.5, -0.03), borderaxespad=0.0)
    bx.set_title("(b) end points of Adam's runs", fontsize=8.5, loc="left", pad=11)

    fig.subplots_adjust(left=0.118, right=0.992, bottom=0.165, top=0.86, wspace=0.46)
    out = HERE / "fig_f1.pdf"
    fig.savefig(out, metadata={"Creator": None, "Producer": None, "CreationDate": None, "Title": "fig_f1"})
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
