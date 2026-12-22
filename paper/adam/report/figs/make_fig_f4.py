"""Figure of Finding 4 of the report of the Adam study (paper/adam/report/sec_f4.tex).

Reads stored result files only (arithmetic on them and one closed formula; a few seconds on one core):
  adam/results/t6_matrix.json   note T6: Gaussian constants (kind gauss) and simulated zeros (kind sim)
  adam/results/t6_attack.json   attack referee of note T6: lattice law at batch size one (section sim)
Writes paper/adam/report/figs/fig_f4.pdf and prints every number that the section quotes from the figure.
It never writes to adam/results/.

  python3 paper/adam/report/figs/make_fig_f4.py          (from the repository root, or from anywhere)

Conventions of note T6: the rest point is G* = (a1 E[z |z|_F^2] + a2 E[z z^T z]) / (sigma^2 b) + o(1/b);
rule S is L^(-1/4) M R^(-1/4), rule O is L^(-1/2) M; at beta1 = beta2 = 0 both are the polar factor.

Panel (a): for the 27 configurations of the note's simulation table (3 sizes; polar, and S, O at four pairs
(beta1, beta2)), the coefficient a2 fitted on the simulated zero at b = 8 and at b = 32, and the extrapolation
(4 a2(32) - a2(8))/3 that removes a correction in 1/b, each divided by the Gaussian constant a2 of the first-order
law, minus one, in percent. Error bars: one standard error (independent groups of chains; the standard error of
the Gaussian constant is added in quadrature, as in the report of adam/checks/t6_matrix.py).
Panel (b): size 2 x 3, beta1 = 0: a2 and -a1 divided by the limit c (p/n + q/m), against 1 - beta2.
Filled and open large symbols: Gaussian constants (chain Monte Carlo of the note). Curves: second-order formula
of the note (function second_order of adam/checks/t6_matrix.py, copied below). Small symbols with error bars:
coefficients fitted by the attack referee on zeros simulated at batch size one for a lattice law.
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
_T6 = json.loads((ROOT / "adam" / "results" / "t6_matrix.json").read_text())
T6, CLOSED = _T6["records"], _T6["closed"]
ATT = json.loads((ROOT / "adam" / "results" / "t6_attack.json").read_text())

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE = "#257de0", "#f47230"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "font.family": "serif", "mathtext.fontset": "cm",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})

SIZES = [(2, 2), (2, 3), (3, 5)]
PAIRS = [(0.0, 0.5), (0.0, 0.9), (0.9, 0.9), (0.9, 0.99)]


def key(kind, m, n, rule, b1, b2, b=None):
    return "|".join(str(x) for x in (kind, m, n, rule, b1, b2)) + ("" if b is None else "|b%d" % b)


def cmix(b1, b2):
    return (1 - b1) * (1 - b2) / (1 - b1 * b2)


def exps(rule):
    return (0.25, 0.25) if rule == "S" else (0.5, 0.0)


def lead(rule, m, n, b1, b2):
    """Leading coefficient c (p/n + q/m) of a2 as beta2 -> 1."""
    p, q = exps(rule)
    return cmix(b1, b2) * (p / n + q / m)


def second_order(rule, m, n, b1, b2):
    """(a1, a2) from the second-order formula of note T6 (relative order 1 - beta2 included); same expression as
    the function second_order of adam/checks/t6_matrix.py."""
    p, q = exps(rule)
    c = cmix(b1, b2)
    s2 = (1 - b2) / (1 + b2)
    d2 = (1 - b1) * (1 - b2) ** 2 / (1 - b1 * b2 ** 2)
    jn = (1 - c * (p * (m + 1) / n + q * (n + 1) / m)
          + s2 * (p * (p + 1) * (m + 1) / (2 * n) + q * (q + 1) * (n + 1) / (2 * m) + 2 * p * q / (m * n)))
    A2 = (c * (p / n + q / m)
          - d2 * (p * (p + 1) * (m + 2) / n ** 2 + q * (q + 1) * (n + 2) / m ** 2 + p * q * (m + n + 4) / (m * n))
          + c * s2 * (p * (p + 1) * (p + 2) * (2 * m + 3) / (6 * n ** 2)
                      + q * (q + 1) * (q + 2) * (2 * n + 3) / (6 * m ** 2)
                      + p * (p + 1) * q * (n * (m + 1) + 4) / (2 * n ** 2 * m)
                      + p * q * (q + 1) * (m * (n + 1) + 4) / (2 * n * m ** 2)))
    A1 = (-d2 * (p * (p + 1) / n ** 2 + q * (q + 1) / m ** 2 + 2 * p * q / (m * n))
          + c * s2 * (p * (p + 1) * (p + 2) / (6 * n ** 2) + q * (q + 1) * (q + 2) / (6 * m ** 2)))
    return A1 / jn, A2 / jn


# ----------------------------------------------------------------------------------------------- panel (a)
def panel_a(ax):
    print("== panel (a): a2 fitted on the simulated zero, divided by the Gaussian constant a2 of the law, minus 1 (%)")
    print("   design: z = (e - 1) Q + (N - <N,Q> Q), e ~ Exp(1), N standard Gaussian (density, covariance I);")
    print("   error = one standard error (independent groups of chains), law's standard error added in quadrature")
    x, ticks, labels, bounds = 0, [], [], []
    rows, groups = [], set()
    for (m, n) in SIZES:
        start = x
        confs = [("S", 0.0, 0.0)] + [(r, b1, b2) for (b1, b2) in PAIRS for r in ("S", "O")]
        for (rule, b1, b2) in confs:
            g = T6[key("gauss", m, n, rule, b1, b2)]
            r8, r32 = T6[key("sim", m, n, rule, b1, b2, 8)], T6[key("sim", m, n, rule, b1, b2, 32)]
            groups.update((r8["groups"], r32["groups"]))
            d = {}
            for b, r in ((8, r8), (32, r32)):
                d[b] = (100 * (r["a2"] / g["a2"] - 1), 100 * math.hypot(r["a2_se"], g["a2_se"]) / g["a2"])
            ex = (4 * r32["a2"] - r8["a2"]) / 3
            exse = math.hypot(math.hypot(4 * r32["a2_se"], r8["a2_se"]) / 3, g["a2_se"])
            d["x"] = (100 * (ex / g["a2"] - 1), 100 * exse / g["a2"])
            ex1 = (4 * r32["a1"] - r8["a1"]) / 3            # same extrapolation for a1 (not drawn)
            ex1se = math.hypot(math.hypot(4 * r32["a1_se"], r8["a1_se"]) / 3, g["a1_se"])
            d["x1"] = ((ex1 - g["a1"]) / ex1se, 100 * (ex1 - g["a1"]) / g["a2"])
            name = "polar" if (b1, b2) == (0.0, 0.0) else f"{rule} ({b1:g},{b2:g})"
            print(f"  {m}x{n} {name:13s}: b=8 {d[8][0]:+.2f} +- {d[8][1]:.2f}   b=32 {d[32][0]:+.2f} +- {d[32][1]:.2f}"
                  f"   extrapolated {d['x'][0]:+.2f} +- {d['x'][1]:.2f}   ({d['x'][0] / d['x'][1]:+.2f} se)")
            rows.append((m, n, rule, b1, b2, d))
            ticks.append(x)
            labels.append("polar" if (b1, b2) == (0.0, 0.0) else f"{rule} {b1:g},{b2:g}".replace("0.", "."))
            x += 1
        bounds.append((start, x - 1, f"${m}\\times{n}$"))
        x += 0.8
    style = {8: dict(marker="o", color=BLUE, mfc=BLUE, label="$b=8$"),
             32: dict(marker="s", color=ORANGE, mfc="white", label="$b=32$"),
             "x": dict(marker="D", color=INK, mfc=INK, label="extrapolated in $1/b$")}
    for kk, off in ((8, -0.22), (32, 0.0), ("x", 0.22)):
        ys = [r[5][kk][0] for r in rows]
        es = [r[5][kk][1] for r in rows]
        ax.errorbar(np.array(ticks) + off, ys, yerr=es, ls="none", ms=2.6, mew=0.7, elinewidth=0.7, capsize=0,
                    zorder=3, **style[kk])
    ax.axhline(0, color=MUTED, lw=0.7, ls=":", zorder=1)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=90, fontsize=8)
    ax.tick_params(axis="x", length=2, pad=1.5)
    ax.set_xlim(-0.8, ticks[-1] + 0.8)
    ax.set_ylim(-5.6, 4.1)
    for (a, b, name) in bounds:
        ax.text((a + b) / 2, 3.9, name, ha="center", va="top", fontsize=8)
    for (a, b, _) in bounds[:-1]:
        ax.axvline(b + 0.9, color=GRID, lw=0.8, zorder=0)
    ax.set_ylabel(r"$a_2^{\rm sim}/a_2^{\rm law}-1$  (%)")
    ax.set_title("(a) simulated rest point against the first-order law", loc="left")
    ax.legend(loc="lower left", frameon=False, ncol=3, handletextpad=0.2, columnspacing=0.9,
              borderaxespad=0.15)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    # summaries quoted in the text
    for b in (8, 32):
        vals = [(r[5][b][0], r[5][b][1], r) for r in rows]
        lo = min(vals, key=lambda t: t[0])
        hi = max(vals, key=lambda t: t[0])
        print(f"   b = {b}: a2 sim/law - 1 from {lo[0]:+.2f} +- {lo[1]:.2f} % ({lo[2][0]}x{lo[2][1]} {lo[2][2]} "
              f"({lo[2][3]:g},{lo[2][4]:g})) to {hi[0]:+.2f} +- {hi[1]:.2f} % ({hi[2][0]}x{hi[2][1]} {hi[2][2]} "
              f"({hi[2][3]:g},{hi[2][4]:g}))")
    neg = [r for r in rows if r[4] > 0 and r[5][32][0] < 0]
    print(f"   b = 32, rows with beta2 > 0: a2 below the law in {len(neg)} of {sum(1 for r in rows if r[4] > 0)}")
    zs = [r[5]["x"][0] / r[5]["x"][1] for r in rows]
    worst = max(rows, key=lambda r: abs(r[5]["x"][0]))
    print(f"   extrapolation (a2 only, {len(rows)} configurations): largest |difference| {max(abs(z) for z in zs):.2f} se;"
          f" largest |difference| {abs(worst[5]['x'][0]):.2f} % of a2 ({worst[0]}x{worst[1]} {worst[2]} "
          f"({worst[3]:g},{worst[4]:g})); mean squared normalized difference {np.mean(np.square(zs)):.2f}")
    z54 = zs + [r[5]["x1"][0] for r in rows]
    p54 = [abs(r[5]["x"][0]) for r in rows] + [abs(r[5]["x1"][1]) for r in rows]
    print(f"   extrapolation (a1 and a2, {len(z54)} numbers): mean squared normalized difference "
          f"{np.mean(np.square(z54)):.2f}; largest |difference| {max(abs(z) for z in z54):.2f} se; "
          f"largest |difference| {max(p54):.2f} % of a2")
    print(f"   groups of chains per zero: {sorted(groups)}; {len(rows)} configurations x 2 batch sizes = "
          f"{2 * len(rows)} zeros")


# ----------------------------------------------------------------------------------------------- panel (b)
def panel_b(ax):
    m, n, b1 = 2, 3, 0.0
    print("== panel (b): 2x3, beta1 = 0: a2 and -a1 divided by c (p/n + q/m)")
    col = {"S": BLUE, "O": ORANGE}
    mk = {"S": "o", "O": "s"}
    dl = np.logspace(0, -3.15, 200)
    for rule in ("S", "O"):
        p, q = exps(rule)
        print(f"  rule {rule}: p/n + q/m = {p / n + q / m:.5f}")
        # second-order formula
        f = np.array([second_order(rule, m, n, b1, 1 - d) for d in dl[dl <= 0.5]])
        ld = np.array([lead(rule, m, n, b1, 1 - d) for d in dl[dl <= 0.5]])
        ax.plot(dl[dl <= 0.5], f[:, 1] / ld, color=col[rule], lw=0.9, ls="-", zorder=2)
        ax.plot(dl[dl <= 0.5], -f[:, 0] / ld, color=col[rule], lw=0.9, ls="--", zorder=2)
        # Gaussian constants of the note
        for b2 in (0.0, 0.5, 0.9, 0.99):
            g = T6[key("gauss", m, n, "S" if b2 == 0.0 else rule, b1, b2)]
            L = lead(rule, m, n, b1, b2)
            f1, f2 = second_order(rule, m, n, b1, b2)
            ax.plot([1 - b2], [g["a2"] / L], marker=mk[rule], color=col[rule], mfc=col[rule], ms=4.2, mew=0.8,
                    ls="none", zorder=4)
            ax.plot([1 - b2], [-g["a1"] / L], marker=mk[rule], color=col[rule], mfc="white", ms=4.2, mew=0.8,
                    ls="none", zorder=4)
            extra = "" if b2 == 0.0 else (f"   formula: a2/lead = {f2 / L:.4f}, -a1/lead = {-f1 / L:.4f}"
                                          f"   (a2 chain/formula - 1 = {100 * (g['a2'] / f2 - 1):+.2f} %)")
            print(f"    Gaussian constants, 1 - beta2 = {1 - b2:g}: a2/lead = {g['a2'] / L:.4f} +- "
                  f"{g['a2_se'] / L:.4f}, -a1/lead = {-g['a1'] / L:.4f} +- {g['a1_se'] / L:.4f}" + extra)
        # attack referee: lattice law, batch size one
        for b2s in ("0.9", "0.99", "0.999"):
            r = ATT["sim"][f"b1|disc|2x3|{rule}|0|{b2s}"]
            L = lead(rule, m, n, b1, float(b2s))
            y2, e2 = r["a"][1] / L, r["se"][1] / L
            y1, e1 = -r["a"][0] / L, r["se"][0] / L
            xx = (1 - float(b2s)) * (1.13 if rule == "S" else 0.885)   # small horizontal offset, for legibility
            ax.errorbar([xx], [y2], yerr=[e2], marker="x", color=col[rule], ms=3.6, mew=0.9, elinewidth=0.7,
                        ls="none", zorder=5)
            ax.errorbar([xx], [y1], yerr=[e1], marker="+", color=col[rule], ms=4.4, mew=0.9, elinewidth=0.7,
                        ls="none", zorder=5)
            print(f"    lattice law, b = 1, 1 - beta2 = {1 - float(b2s):g}: a2/lead = {y2:.4f} +- {e2:.4f}, "
                  f"a1/lead = {-y1:.4f} +- {e1:.4f}")
    ax.axhline(1, color=MUTED, lw=0.7, ls=":", zorder=1)
    ax.axhline(0, color=MUTED, lw=0.7, ls=":", zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(1.6, 0.0006)
    ax.set_ylim(-0.06, 1.12)
    ax.set_xlabel(r"$1-\beta_2$   (longer memory $\rightarrow$)", labelpad=1)
    ax.set_ylabel(r"coefficient / $c\,(p/n+q/m)$")
    ax.set_title(r"(b) $2\times3$, $\beta_1=0$: only $a_2$ survives", loc="left")
    ax.text(0.0009, 0.93, r"$a_2$", ha="right", va="top", fontsize=8.5)
    ax.text(0.0009, 0.07, r"$-a_1$", ha="right", va="bottom", fontsize=8.5)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", color=BLUE, mfc=BLUE, ms=4, ls="none", label="(S), large-$b$ constant"),
          Line2D([], [], marker="s", color=ORANGE, mfc=ORANGE, ms=4, ls="none", label="(O), large-$b$ constant"),
          Line2D([], [], color=INK, lw=0.9, ls="-", label="2nd-order formula"),
          Line2D([], [], marker="x", color=INK, ms=3.6, ls="none", label="lattice law, $b=1$ (fit)")]
    ax.legend(handles=hs, loc="center", bbox_to_anchor=(0.655, 0.50), frameon=False, handletextpad=0.3, handlelength=1.4,
              labelspacing=0.25, borderaxespad=0.1)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------ numbers of the text and of the appendix
def fmt(x, se):
    """value(error on the last digits), two significant digits of the error (format of note T6)."""
    e = int(math.floor(math.log10(se))) - 1
    d = max(0, -e)
    return f"{x:.{d}f}({int(round(se / 10 ** e))})"


def sig(x, k=4):
    return f"{x:.{k}g}"


def text_numbers():
    print("== table of the appendix (5 of the 33 Gaussian rows of note T6): j, a1, a2 | c (p/n + q/m) | a1, a2 of the"
          " second-order formula")
    rows = [(2, 3, "S", 0.0, 0.0), (2, 3, "S", 0.0, 0.9), (2, 3, "S", 0.9, 0.99), (2, 3, "O", 0.9, 0.99),
            (3, 5, "S", 0.9, 0.99)]
    for (m, n, rule, b1, b2) in rows:
        g = T6[key("gauss", m, n, rule, b1, b2)]
        line = (f"  {m}x{n} {'polar' if b2 == 0 else rule:5s} ({b1:g},{b2:g}): j = {fmt(g['j'], g['j_se'])}  "
                f"a1 = {fmt(g['a1'], g['a1_se'])}  a2 = {fmt(g['a2'], g['a2_se'])}  groups {g['groups']}")
        if b2 > 0:
            f1, f2 = second_order(rule, m, n, b1, b2)
            line += f"  | lead = {sig(lead(rule, m, n, b1, b2))} | 2nd order: a1 = {sig(f1)}, a2 = {sig(f2)}"
        print(line)
    for nm in ("2x2", "2x3", "3x5"):
        cl = CLOSED["paper1_" + nm]
        print(f"  paper I's closed form / 6 at (0,0), {nm}: a1 = {cl['a1']:.6f}, a2 = {cl['a2']:.6f}"
              f" (q exact: {cl['q_exact']})")
    print("== coefficient a1 + a2 at (0.9, 0.99), 2x3 (laws with equal moments), and 1/c")
    gS, gO = T6[key("gauss", 2, 3, "S", 0.9, 0.99)], T6[key("gauss", 2, 3, "O", 0.9, 0.99)]
    cl = CLOSED["paper1_2x3"]
    rho = (1 - 0.9 ** 2) / (1 + 0.9 + 0.9 ** 2)
    print(f"  (S) {gS['a1'] + gS['a2']:.5f}   (O) {gO['a1'] + gO['a2']:.5f}   Muon with momentum 0.9: "
          f"{rho * (cl['a1'] + cl['a2']):.5f}   (Adam's C(0.9, 0.99) = 0.00445 is copied from note T2)")
    c = cmix(0.9, 0.99)
    kap = (1 - 0.9) ** 2 / ((1 - 0.99) * (1 - 0.9 ** 2 / 0.99))
    print(f"  c(0.9, 0.99) = {c:.6f}, 1/c = {1 / c:.1f}; kappa^(1/2) = {math.sqrt(kap):.2f}")
    print("== batch size one, beta2 = 0.99 and 0.999, 2x3, beta1 = 0 (deficit 1 - r of the simulated zero, in % of the"
          " leading term)")
    for law in ("iso:S", "iso:OL", "iso:OR"):
        r = T6[key("b1", 2, 3, law, 0.0, 0.99, 1)]
        print(f"  editor, rank-one two-point law, {law}: r = {r['ratio']:.3f} +- {r['ratio_se']:.3f}"
              f"  (deficit {100 * (1 - r['ratio']):.1f} %; groups {r['groups']})")
    for k2 in ("b1|rank1|2x3|S|0|0.99", "b1|rank1|2x3|O|0|0.99", "b1|rank1|2x3|S|0|0.999",
               "b1|disc|2x3|S|0|0.99", "b1|disc|2x3|O|0|0.99"):
        r = ATT["sim"][k2]
        _, _, _, rule, _, b2s = k2.split("|")
        L = lead(rule, 2, 3, 0.0, float(b2s))
        v = r["a"][0] if "rank1" in k2 else r["a"][1]
        e = r["se"][0] if "rank1" in k2 else r["se"][1]
        print(f"  attack referee, {k2}: ratio to the leading term = {v / L:.4f} +- {e / L:.4f}"
              f"  (deficit {100 * (1 - v / L):.2f} +- {100 * e / L:.2f} %)")
    print("== anisotropic 2x4 counterexample (b = 1, (0, 0.99)): norms of the formula and of the simulated zero")
    d = {}
    for law in ("aniso:OL", "aniso:OR", "aniso:S"):
        r = T6[key("b1", 2, 4, law, 0.0, 0.99, 1)]
        d[law] = r
        print(f"  {law}: formula {r['pred_norm']:.4e}  simulated {r['zero_norm']:.4e} +- {r['zero_norm_se']:.1e}"
              f"  r = {r['ratio']:.3f} +- {r['ratio_se']:.3f}")
    a, b = d["aniso:OR"], d["aniso:OL"]
    rs = a["zero_norm"] / b["zero_norm"]
    rse = rs * math.hypot(a["zero_norm_se"] / a["zero_norm"], b["zero_norm_se"] / b["zero_norm"])
    print(f"  right-sided / left-sided: formula {a['pred_norm'] / b['pred_norm']:.3f}, simulated {rs:.3f} +- {rse:.3f}"
          f" (isotropic rule: n/m = 2); the larger side has {100 * (1 - a['pred_norm'] / b['pred_norm']):.0f} % less"
          f" bias by the formula, {100 * (1 - rs):.0f} % in the simulation")
    print("== lagged preconditioner, 2x3, b = 8 (note's law): a2 of the lagged rule / a2 of the usual rule")
    for (rule, b1, b2) in (("S", 0.0, 0.9), ("O", 0.0, 0.9), ("S", 0.9, 0.9), ("S", 0.9, 0.99), ("O", 0.9, 0.9),
                           ("O", 0.9, 0.99)):
        lg, sm = T6[key("lag", 2, 3, rule, b1, b2, 8)], T6[key("sim", 2, 3, rule, b1, b2, 8)]
        rt = lg["a2"] / sm["a2"]
        rte = math.hypot(lg["a2_se"] / sm["a2"], lg["a2"] * sm["a2_se"] / sm["a2"] ** 2)
        print(f"  {rule} ({b1:g},{b2:g}): {rt:.4f} +- {rte:.4f}   (leading-order prediction: beta1 = {b1:g})")
    print(f"  attack referee (lattice law, b = 1): {ATT['lag']['ratio|0.9'][0]:.4f} +- {ATT['lag']['ratio|0.9'][1]:.4f}"
          f" at (0.9,0.9), {ATT['lag']['ratio|0.99'][0]:.4f} +- {ATT['lag']['ratio|0.99'][1]:.4f} at (0.9,0.99)")


def main():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.12), gridspec_kw=dict(width_ratios=[1.62, 1.0]))
    panel_a(ax)
    panel_b(bx)
    text_numbers()
    fig.subplots_adjust(left=0.075, right=0.992, bottom=0.315, top=0.9, wspace=0.24)
    out = HERE / "fig_f4.pdf"
    fig.savefig(out, metadata={"Creator": None, "Producer": None, "CreationDate": None, "Author": None,
                               "Title": "fig_f4"})
    print("wrote paper/adam/report/figs/fig_f4.pdf")


if __name__ == "__main__":
    main()
