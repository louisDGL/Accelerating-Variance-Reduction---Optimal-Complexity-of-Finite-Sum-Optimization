"""Figure of Finding 2 of the report of the Adam study (paper/adam/report/sec_f2.tex).

Reads stored result files only (no computation beyond arithmetic on them; a few seconds on one core):
  adam/results/t3_lattice.json   exact zeros b G* of Adam's mean field for the lattice law {-1, 2} (note T3)
  adam/results/t2_constants.json constants C(beta1, beta2) of the large-batch law (note T2)
Writes paper/adam/report/figs/fig_f2.pdf and prints every number that the section quotes from the figure,
from its table of constants and from the table of the appendix.

  python3 paper/adam/report/figs/make_fig_f2.py          (from the repository root, or from anywhere)

Panel (a): spread of b G* over three consecutive batch sizes (the three residues of b modulo 3), divided by the
smooth prediction C kappa_3/sigma^2, against b. The spread is "detrended" as in note T3: it is the spread of
b (b G* - C) over the three residues, divided by the middle batch size b + 1 (same definition as the mode
"review" of adam/checks/t3_lattice.py), which removes the variation of the regular 1/b term.
Panel (b): C(beta1, beta2) divided by the constant of sign descent with the same momentum,
S(beta1) = (1 - beta1^2) / (6 (1 + beta1 + beta1^2)) (paper I), against beta2.
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
T3 = json.loads((ROOT / "adam" / "results" / "t3_lattice.json").read_text())
T2 = json.loads((ROOT / "adam" / "results" / "t2_constants.json").read_text())

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
TOL = 1e-11  # tolerance of the bisection on b G* in adam/checks/t3_lattice.py

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "font.family": "serif", "mathtext.fontset": "cm",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42,
})


# ----------------------------------------------------------------------------------------------- panel (a)
def zeros(tag, b1, b2, lags):
    """{b: (b G*, C)} for one design of the lattice file (one zero per row; checked)."""
    out = {}
    for r in T3["rows"]:
        if r["tag"] == tag and r["beta1"] == b1 and r["beta2"] == b2 and r["lags"] == lags:
            assert len(r["zeros"]) == 1
            out[r["b"]] = (r["zeros"][0], r["C_gauss"])
    return out


def spreads(s):
    """[(b, raw spread, detrended spread, deviations of the three residues, C)] for b, b+1, b+2."""
    bs, res = sorted(s), []
    for i in range(0, len(bs), 3):
        tri = bs[i:i + 3]
        assert tri[1] == tri[0] + 1 and tri[2] == tri[0] + 2
        dev = [s[b][0] - s[b][1] for b in tri]
        det = [b * (s[b][0] - s[b][1]) for b in tri]
        res.append((tri[0], max(dev) - min(dev), (max(det) - min(det)) / tri[1], dev, s[tri[0]][1]))
    return res


def local_exponents(sp):
    return [-(math.log(sp[i][2]) - math.log(sp[i - 1][2])) / (math.log(sp[i][0]) - math.log(sp[i - 1][0]))
            for i in range(1, len(sp))]


print("== Panel (a): lattice law, samples in {-1, 2} with probabilities 2/3, 1/3 (sigma^2 = 2, kappa_3 = 2, span 3)")
print("   " + T3["noise"])
sd = T3["sign_descent"]
by_res = {res: sorted({r["bG"] for r in sd if r["residue"] == res}) for res in (0, 1, 2)}
print(f"sign descent (beta1 = beta2 = 0): b G* by residue of b modulo 3 = {by_res}, "
      f"for b from {min(r['b'] for r in sd)} to {max(r['b'] for r in sd)}; all unique: {all(r['unique'] for r in sd)}")
C00 = T2["table"]["0.0,0.0"]["C"]
sd_b = sorted({r["b"] for r in sd if r["residue"] == 0})
sd_rel = [2.0 / C00 for _ in sd_b]
print(f"   spread 2, i.e. {2.0 / C00:.1f} times the smooth prediction C(0,0) = {C00:.6f}")

designs = [
    ("k2", "trunc", 0.0, 0.5, 2), ("k3", "trunc", 0.0, 0.5, 3), ("k4", "trunc", 0.0, 0.5, 4),
    ("k6", "trunc", 0.0, 0.5, 6), ("inf05", "main", 0.0, 0.5, None), ("inf001", "main", 0.0, 0.01, None),
    ("inf01", "main", 0.0, 0.1, None), ("inf003", "cross", 0.0, 0.03, None), ("k2m", "trunc", 0.5, 0.5, 2), ("k3m", "trunc", 0.5, 0.5, 3),
    ("k4m", "trunc", 0.5, 0.5, 4), ("k6m", "trunc", 0.5, 0.5, 6),
]
SP = {}
for name, tag, b1, b2, lags in designs:
    sp = spreads(zeros(tag, b1, b2, lags))
    SP[name] = sp
    ex = local_exponents(sp)
    mem = "infinite memory" if lags is None else f"{lags} lags"
    print(f"(beta1, beta2) = ({b1}, {b2}), {mem}: C = {sp[0][4]:.6f}")
    print("   b                    : " + "  ".join(f"{x[0]:>9d}" for x in sp))
    print("   detrended spread     : " + "  ".join(f"{x[2]:9.3e}" for x in sp))
    print("   relative to C        : " + "  ".join(f"{x[2] / x[4]:9.3e}" for x in sp))
    print("   b x detrended spread : " + "  ".join(f"{x[0] * x[2]:9.3g}" for x in sp))
    print("   local exponent       : " + " " * 11 + "  ".join(f"{e:9.3f}" for e in ex))
    last = sp[-1]
    print(f"   b G* - C at b = {last[0]}, {last[0] + 1}, {last[0] + 2}: " + ", ".join(f"{x:+.3e}" for x in last[3])
          + f"; largest deviation / C = {max(abs(x) for x in last[3]) / last[4]:.3e}; raw spread / C = {last[1] / last[4]:.3e}")
print("exponents between b = 9999 and 30000 (detrended), beta1 = 0:   k = 2, 3, 4, 6: "
      + ", ".join(f"{local_exponents(SP[k])[-1]:.3f}" for k in ("k2", "k3", "k4", "k6")))
print("exponents between b = 9999 and 30000 (detrended), beta1 = 0.5: k = 2, 3, 4, 6: "
      + ", ".join(f"{local_exponents(SP[k])[-1]:.3f}" for k in ("k2m", "k3m", "k4m", "k6m")))
i3000 = [x[0] for x in SP["inf05"]].index(3000)
print("largest b x detrended spread over the grid of b, beta2 = 0.5, 0.1, 0.03, 0.01: "
      + ", ".join(f"{max(x[0] * x[2] for x in SP[k]):.3g} (b = {max(SP[k], key=lambda x: x[0] * x[2])[0]})"
                  for k in ("inf05", "inf01", "inf003", "inf001")))
print(f"infinite memory, beta2 = 0.5: detrended spread at b = 3000: {SP['inf05'][i3000][2]:.2e} "
      f"(tolerance of the bisection {TOL:.0e}); b (b G* - C) at b = 30000: {30000 * SP['inf05'][-1][3][0]:.4f}")

fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.5, 2.2))
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.18, top=0.905, wspace=0.27)

axa.plot(sd_b, sd_rel, color=MUTED, ls=(0, (1, 1.2)), lw=1.4, marker="x", ms=4, mew=1.0,
         label=r"sign descent")
# short labels (k = number of lags kept in the memory, k = infinity: Adam), so that the legend stays below the
# curve of beta2 = 0.5 with infinite memory, which crosses the lower left of the panel diagonally
series_a = [
    ("inf001", INK, "-", "D", r"$\beta_2=0.01$, $k=\infty$"),
    ("k2", ORANGE, (0, (5, 1.5)), "s", r"$\beta_2=0.5$, $k=2$"),
    ("k3", AQUA, (0, (3, 1, 1, 1)), "^", r"$\beta_2=0.5$, $k=3$"),
    ("inf05", BLUE, "-", "o", r"$\beta_2=0.5$, $k=\infty$"),
]
for name, col, ls, mk, lab in series_a:
    pts = [(x[0], x[2] / x[4]) for x in SP[name] if x[2] > TOL]
    axa.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=1.3, marker=mk, ms=3.6,
             mfc="white" if name.startswith("k") else col, mec=col, mew=0.9, label=lab)
axa.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (1, 2)))
# slopes of the two truncated memories (local exponents printed above), written below their lines
axa.text(5e3, 0.011, r"$\propto b^{-1/2}$", fontsize=7.5, color=INK, ha="left", va="bottom")
axa.text(5e3, 1.0e-4, r"$\propto b^{-1}$", fontsize=7.5, color=INK, ha="left", va="bottom")
axa.set_xscale("log")
axa.set_yscale("log")
axa.set_xlim(7, 4.2e4)
axa.set_ylim(1e-10, 40)
axa.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
axa.set_xlabel(r"batch size $b$ (each point: $b$, $b+1$, $b+2$)")
axa.set_ylabel(r"spread of $b\,G_\ast$ / prediction")
axa.set_title("(a) lattice noise: dependence on $b$ modulo 3", loc="left", pad=3)
axa.grid(True, which="major", color=GRID, lw=0.5)
axa.minorticks_off()
axa.legend(loc="lower left", frameon=False, handlelength=2.2, borderaxespad=0.3, labelspacing=0.25)

# ----------------------------------------------------------------------------------------------- panel (b)
print("\n== Panel (b) and tables: C(beta1, beta2), relative quadrature error below 1e-12")
tab = T2["table"]
print("max relative quadrature error over the table: "
      f"{max(v['relerr'] for v in tab.values() if 'relerr' in v):.1e}")
B2 = [0.1, 0.5, 0.9, 0.95, 0.99, 0.999]
B1 = [0.0, 0.5, 0.9, 0.95]
print("beta1 \\ beta2      " + "  ".join(f"{b2:>10}" for b2 in B2))
for b1 in B1:
    S = (1 - b1 ** 2) / (6 * (1 + b1 + b1 ** 2))
    assert abs(S - tab[f"{b1},0.5"]["sign_const"]) < 1e-15
    print(f"C,   beta1 = {b1:<5}" + "  ".join(f"{tab[f'{b1},{b2}']['C']:10.6g}" for b2 in B2) + f"   S = {S:.6g}")
    print(f"C/S, beta1 = {b1:<5}" + "  ".join(f"{tab[f'{b1},{b2}']['ratio_sign']:10.4g}" for b2 in B2)
          + "   outside beta1^2 < beta2: " + ", ".join(str(b2) for b2 in B2 if b1 ** 2 >= b2))
print("diagonal beta1 = beta2: " + "; ".join(
    f"{b}: C = {tab[f'{b},{b}']['C']:.6g}, C/S = {tab[f'{b},{b}']['ratio_sign']:.4g}" for b in (0.5, 0.9, 0.95, 0.99, 0.999)))
print("the four usual settings:")
for key in ("0.9,0.999", "0.9,0.99", "0.9,0.95", "0.95,0.95"):
    v = tab[key]
    print(f"   ({key}): C = {v['C']:.5e}, c/2 = {v['c_over_2']:.5e}, C/(c/2) = {v['ratio_c2']:.5f}, "
          f"C/S = {v['ratio_sign']:.4f}, S = {v['sign_const']:.6g}, (C/S)^2 = {v['ratio_sign'] ** 2:.4f}")
print("epsilon: range of (1+e) C(e)/C(0) over the grid of e, and L_inf/C(0):")
for b1, b2 in ((0.9, 0.999), (0.9, 0.99), (0.9, 0.95), (0.0, 0.9)):
    rows = [r for r in T2["eps"] if r["b1"] == b1 and r["b2"] == b2]
    rr = [(1 + r["e"]) * r["C_over_C0"] for r in rows]
    c01 = [r["C_over_C0"] for r in rows if r["e"] == 0.1][0]
    print(f"   ({b1}, {b2}): e in {sorted(r['e'] for r in rows)}: [{min(rr):.4f}, {max(rr):.4f}]; "
          f"C(0.1)/C(0) = {c01:.5f}; L_inf/C(0) = {rows[0]['Linf'] / rows[0]['C']:.4f}")
print("fixed batch, Exp(1)-1, b = 1: relative error of the first and second order laws:")
for r in T2["fixed_b"]:
    print(f"   (beta1, 1-beta2) = ({r['b1']}, {1 - r['b2']:.0e}): exact zero {r['zero_exact']:.6g}, "
          f"first {100 * r['rel_err_first']:+.2f} %, second {100 * r['rel_err_second']:+.3f} %")
print("oracle correction (heuristic; Exp(1)-1, b = 1): Adam's zero over the corrected zero:")
for r in T2["oracle_correction"] + T2["review"]["oracle"]:
    print(f"   ({r['b1']}, {r['b2']}): {r['zero_adam']:.3e} against {r['zero_corrected']:.3e}, factor {abs(1 / r['ratio']):.1f}")

styles_b = [
    (0.0, INK, "-", "o"), (0.5, BLUE, (0, (5, 1.5)), "s"), (0.9, ORANGE, (0, (3, 1, 1, 1)), "^"),
    (0.95, VIOLET, (0, (1, 1)), "D"),
]
for b1, col, ls, mk in styles_b:
    b2s = ([0.0] if b1 == 0.0 else []) + B2
    xs = [1 - b2 for b2 in b2s]
    ys = [tab[f"{b1},{b2}"]["ratio_sign"] for b2 in b2s]
    axb.plot(xs, ys, color=col, ls=ls, lw=1.3, label=rf"$\beta_1={b1:g}$")
    for b2, x, y in zip(b2s, xs, ys):
        covered = b1 ** 2 < b2 or (b1 == 0.0 and b2 == 0.0)   # hypothesis of Theorem A of note T3 (or sign descent)
        axb.plot([x], [y], marker=mk, ms=3.8, mfc=col if covered else "white", mec=col, mew=0.9, ls="none")
axb.axhline(1.0, color=MUTED, lw=0.6, ls=(0, (1, 2)))
axb.text(8.5e-4, 1.12, "sign descent, same $\\beta_1$", fontsize=6.5, color=MUTED, ha="right", va="bottom")
for (b1, b2), (dx, dy, ha) in {(0.9, 0.999): (1.0, 0.62, "center"), (0.9, 0.99): (1.0, 0.62, "center"),
                               (0.9, 0.95): (1.32, 0.80, "right"), (0.95, 0.95): (1.0, 1.25, "center")}.items():
    v = tab[f"{b1},{b2}"]["ratio_sign"]
    axb.annotate(f"{v:.2g}" if v < 1 else f"{v:.2f}", xy=(1 - b2, v), xytext=((1 - b2) * dx, v * dy), fontsize=7, color=INK, ha=ha,
                 va="center")
axb.set_xscale("log")
axb.set_yscale("log")
axb.set_xlim(1.25, 7e-4)
axb.set_ylim(2e-3, 5)
axb.set_xticks([1.0, 0.9, 0.5, 0.1, 0.05, 0.01, 0.001])
axb.set_xticklabels(["0", "", "0.5", "0.9", "0.95", "0.99", "0.999"])
axb.minorticks_off()
axb.set_xlabel(r"$\beta_2$ (scale: $\log(1-\beta_2)$)")
axb.set_ylabel(r"$C(\beta_1,\beta_2)\,/\,S(\beta_1)$")
axb.set_title("(b) Adam's constant relative to sign descent", loc="left", pad=3)
axb.grid(True, which="major", color=GRID, lw=0.5)
axb.legend(loc="lower left", frameon=False, handlelength=2.6, borderaxespad=0.3, labelspacing=0.25)

out = HERE / "fig_f2.pdf"
fig.savefig(out, metadata={"Creator": None, "Producer": None, "CreationDate": None, "Title": "Finding 2"})
print(f"\nwrote {out.relative_to(ROOT)}")
