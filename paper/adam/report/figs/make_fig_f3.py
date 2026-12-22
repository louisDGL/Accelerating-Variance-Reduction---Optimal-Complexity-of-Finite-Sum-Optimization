"""Figure of Finding 3 of the report of the Adam study (rare classes) and the numbers quoted in its text.

Reads adam/results/t5_rare.json only (the stored results of adam/checks/t5_rare.py, note T5); no simulation and no
root finding here: the two closed-form scaling functions are evaluated directly. Runs in a few seconds on one core.

    python3 paper/adam/report/figs/make_fig_f3.py        (writes paper/adam/report/figs/fig_f3.pdf)

Notation of the report: nu = mean number of occurrences of the class per batch (the note writes lambda),
kappa = (1 - beta2)/nu, rho = p_eq/pi (zero of the frozen-p mean field over the class frequency).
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
RES = ROOT / "adam" / "results" / "t5_rare.json"
OUT = HERE / "fig_f3.pdf"

# one hue, light to dark with beta2 (ordered quantity); markers differ too, so the series survive greyscale
SHADE = {0.95: "#9ecae1", 0.99: "#4292c6", 0.999: "#08519c", 0.9999: "#08306b"}
MARK = {0.95: "o", 0.99: "s", 0.999: "^", 0.9999: "D"}
INK, MUTED = "#222222", "#777777"


def rho_rand(k):
    return np.maximum(1.0 - k / 2.0, 0.0)


def rho_per(k):
    return k / (2.0 * np.expm1(k / 2.0))


def main():
    d = json.loads(RES.read_text())
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5, "legend.fontsize": 7.2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6, "lines.linewidth": 1.3,
        "font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.5, 2.45), gridspec_kw={"width_ratios": [1.0, 1.0]})

    # ---------------- panel (a): rho against kappa, exact zeros and the two scaling functions
    kk = np.linspace(1e-6, 3.2, 400)
    ax.plot(kk, rho_rand(kk), color=INK, lw=1.4)
    ax.plot(kk, rho_per(kk), color=MUTED, lw=1.3, ls="--")
    ax.text(0.06, 0.16, "random arrivals,\nlimit $(1-\\kappa/2)_+$", fontsize=7.4, color=INK, va="center")
    ax.text(2.02, 0.615, "periodic arrivals", fontsize=7.4, color=INK, rotation=-13, va="bottom")
    # Poisson counts, beta1 = 0 (parts D and N of the script of the note)
    pts = {}
    for r in d["D_scaling"]["finite_b2"]:
        if r["b1"] == 0.0 and abs(r["kappa"] - 0.5) < 1e-9:
            pts.setdefault(r["b2"], []).append((r["kappa"], r["rho"]))
    for r in d["N_referee_checks"]["near_kappa_2"]:
        for b2, rho in zip((0.99, 0.999, 0.9999), r["rho"]):
            pts.setdefault(b2, []).append((r["kappa"], rho))
    for b2 in sorted(pts):
        xy = np.array(sorted(pts[b2]))
        ax.plot(xy[:, 0], xy[:, 1], ls="none", marker=MARK[b2], ms=4.6, mfc=SHADE[b2], mec="white", mew=0.5,
                label=rf"$\beta_2={b2:g}$", zorder=4)
    # binomial counts, b = 512, beta1 = 0.9 (part G: the table of the note)
    for row in d["G_table"]["table"]:
        if row["b1"] != 0.9:
            continue
        b2 = row["b2"]
        xy = np.array([((1 - b2) / lam, rho) for lam, rho in zip(row["lams"], row["rho_eps0"])
                       if 0.04 < (1 - b2) / lam <= 3.2])
        ax.plot(xy[:, 0], xy[:, 1], ls="none", marker=MARK[b2], ms=4.6, mfc="white", mec=SHADE[b2], mew=1.0,
                label=(rf"$\beta_2={b2:g}$" if b2 not in pts else None), zorder=3)
    ax.set_xlim(0, 3.2)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(r"$\kappa=(1-\beta_2)/\nu$")
    ax.set_ylabel(r"$\rho=p_{\rm eq}/\pi$")
    ax.set_title("(a) under-prediction against $\\kappa$", loc="left")
    ax.grid(True, color="#dddddd", lw=0.4)
    ax.set_axisbelow(True)
    hd, lb = ax.get_legend_handles_labels()
    order = sorted(range(len(lb)), key=lambda i: lb[i])
    ax.legend([hd[i] for i in order], [lb[i] for i in order], loc="upper right", frameon=False, ncol=2,
              handlelength=1.0, handletextpad=0.3, columnspacing=0.9, borderaxespad=0.1, labelspacing=0.3)
    ax.text(2.12, 0.30, "filled: $\\beta_1=0$, Poisson\nopen: $\\beta_1=0.9$, $b=512$",
            fontsize=7.2, color=INK, va="center")

    # ---------------- panel (b): the rare regime, -ln rho on a logarithmic scale, with the proved bounds
    series = [(0.9, 0.95), (0.9, 0.99)]
    style = {(0.9, 0.95): ("o", SHADE[0.95], True), (0.9, 0.99): ("s", SHADE[0.999], True)}
    for b1, b2 in series:
        rows = sorted((r for r in d["C_rare"] if r["b1"] == b1 and r["b2"] == b2), key=lambda r: -r["lam"])
        kap = np.array([(1 - b2) / r["lam"] for r in rows])
        y = np.array([-r["ln_rho"] for r in rows])
        lo = np.array([-math.log(r["upper"]) for r in rows])   # upper bound on rho = lower curve of -ln rho
        hi = np.array([-math.log(r["lower"]) for r in rows])
        lead = np.array([-math.log(r["limit"]) for r in rows])
        mk, col, filled = style[(b1, b2)]
        bx.fill_between(kap, np.maximum(lo, 0.1), hi, color=col, alpha=0.30, lw=0)
        bx.plot(kap, lead, color=col, lw=1.0, ls=":")
        bx.plot(kap, y, ls="none", marker=mk, ms=4.6, mfc=col if filled else "white", mec="white" if filled else col,
                mew=0.5 if filled else 1.0, label=rf"$(\beta_1,\beta_2)=({b1:g},{b2:g})$", zorder=4)
    kb = np.geomspace(1.8, 120, 200)
    bx.plot(kb, -np.log(rho_per(kb)), color=MUTED, lw=1.3, ls="--")
    bx.text(6.5, 0.95, "periodic arrivals", fontsize=7.4, color=INK, rotation=29, va="bottom")
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlim(1.8, 120)
    bx.set_ylim(0.4, 600)
    bx.set_xlabel(r"$\kappa=(1-\beta_2)/\nu$")
    bx.set_ylabel(r"$-\ln\rho$")
    bx.set_title("(b) rare regime: collapse of $\\rho$", loc="left")
    bx.grid(True, color="#dddddd", lw=0.4)
    bx.set_axisbelow(True)
    bx.legend(loc="lower right", frameon=False, handlelength=1.8, borderaxespad=0.1, labelspacing=0.25)
    bx.text(0.03, 0.97, "markers: exact zeros (Poisson counts)\nband: proved two-sided bounds\n"
            "dotted: leading law with its constant", transform=bx.transAxes, fontsize=7.2, color=INK, va="top")

    fig.tight_layout(pad=0.3, w_pad=1.2)
    fig.savefig(OUT, metadata={"Creator": "make_fig_f3.py", "Producer": "matplotlib", "Author": "",
                               "Title": "Finding 3", "CreationDate": None})
    plt.close(fig)

    # ---------------- numbers quoted in the text
    print("== thresholds (b = 512, eps = 0): nu below which rho < 0.9, 0.5, 0.1; in brackets nu/(1-beta2)")
    mult = {"0.9": [], "0.5": [], "0.1": []}
    for t in d["G_table"]["thresholds"]:
        print(f"  ({t['b1']:g},{t['b2']:g}):  " + "   ".join(
            f"{t[k]:.4g} ({t['mult_' + k]:.3f})" for k in ("0.9", "0.5", "0.1")))
        for k in mult:
            mult[k].append(t["mult_" + k])
    for k in mult:
        print(f"  level rho<{k}: nu/(1-beta2) from {min(mult[k]):.3f} to {max(mult[k]):.3f}")
    t999 = d["G_table"]["thresholds"][0]
    print(f"  beta2=0.999, b=512: 10% at nu={t999['0.9']:.4g} (one batch in {1 / t999['0.9']:.0f}; "
          f"pi={t999['0.9'] / 512:.2e}); 50% at nu={t999['0.5']:.3g} (one in {1 / t999['0.5']:.0f}); "
          f"90% at nu={t999['0.1']:.3g} (one in {1 / t999['0.1']:.0f})")
    print("  scaling-limit thresholds (random; periodic), kappa: " + "; ".join(
        f"rho={k}: {v['kappa_rand']:.3f}; {v['kappa_per']:.3f}" for k, v in d["D_scaling"]["thresholds"].items()))

    print("== panel (a): exact zeros near the limit (Poisson counts, beta1 = 0; beta2 = 0.99, 0.999, 0.9999)")
    for r in d["N_referee_checks"]["near_kappa_2"]:
        print(f"  kappa={r['kappa']:g}: rho = " + ", ".join(f"{x:.4f}" for x in r["rho"])
              + f"   limit {max(1 - r['kappa'] / 2, 0):.3f}   periodic {float(rho_per(r['kappa'])):.4f}")
    print("  beta1 = 0.9, Poisson, kappa = 1: " + ", ".join(
        f"{r['rho']:.4f}" for r in d["D_scaling"]["finite_b2"] if r["b1"] == 0.9 and abs(r["kappa"] - 1) < 1e-9))
    print(f"  periodic formula at kappa = 2: {float(rho_per(2.0)):.3f}")

    print("== panel (b): rare regime (Poisson counts), 32 exact zeros of part C")
    rows = d["C_rare"]
    print(f"  all inside the proved bounds: {all(r['inside'] for r in rows)} ({len(rows)} points)")
    for name, sel in (("theta >= 2.5", [r for r in rows if r["theta"] >= 2.5]),
                      ("theta < 2.5", [r for r in rows if r["theta"] < 2.5])):
        lo = [r["lower"] / r["rho"] for r in sel]
        up = [r["upper"] / r["rho"] for r in sel]
        print(f"  {name} ({len(sel)} points): lower/exact {min(lo):.4f} to {max(lo):.2f}; "
              f"upper/exact {min(up):.2f} to {max(up):.2f}")
    for b1, b2 in ((0.0, 0.95), (0.9, 0.95), (0.95, 0.95), (0.0, 0.99), (0.9, 0.99)):
        sel = sorted((r for r in rows if r["b1"] == b1 and r["b2"] == b2), key=lambda r: -r["lam"])
        cst = next(c for c in d["C_constants"] if c["b1"] == b1 and c["b2"] == b2)
        print(f"  ({b1:g},{b2:g}): K_inf={cst['K_inf']:.4f} (1/K_inf={1 / cst['K_inf']:.3f}); "
              "leading law / exact at theta = "
              + ", ".join(f"{r['theta']:.1f}: {r['limit'] / r['rho']:.3f}" for r in sel if r["theta"] > 2))
    deep = min(rows, key=lambda r: r["ln_rho"])
    print(f"  deepest zero: ({deep['b1']:g},{deep['b2']:g}), nu={deep['lam']:g}: ln rho = {deep['ln_rho']:.1f}")
    g = {(t["b1"], t["b2"]): t for t in d["G_table"]["table"]}
    for key, lam in (((0.9, 0.95), 0.01), ((0.9, 0.95), 0.001), ((0.9, 0.99), 0.001), ((0.9, 0.99), 0.002)):
        i = g[key]["lams"].index(lam)
        print(f"  b=512, {key}, nu={lam:g}: rho = {g[key]['rho_eps0'][i]:.3g} (eps=0), "
              f"{g[key]['rho_eps1e8'][i]:.3g} (eps=1e-8)")
    print("  eps floor b*eps*S_eps (b=512, eps=1e-8): " + ", ".join(
        f"{k.split('_')[1]},{k.split('_')[2]}: {v:.2e}" for k, v in d["K_quoted"].items() if k.startswith("floor_")))

    print("== iteration of one logit (b=512, (0.9,0.95), nu=0.01, eps=0, start p=pi, 8 chains)")
    m = d["M_iteration"]
    print(f"  frozen-p zeros: Adam ln rho = {math.log(m['zero_adam']):.3f} ({m['zero_adam']:.3g}); "
          f"delayed {math.log(m['zero_delayed']):.3f} ({m['zero_delayed']:.4f})")
    pi = m["setting"]["lam"] / m["setting"]["b"]
    for r in m["rows"]:
        if r["rule"] in ("adam", "adopt_order", "delayed", "amsgrad"):
            print(f"  {r['rule']:12s} eta={r['eta']:g}: mean ln(p/pi) = {r['mean_ln']:+.3f} +- {r['se_ln']:.3f}; "
                  f"mean p/pi = {r['mean_ratio']:.4g}; mean p = {r['mean_ratio'] * pi:.3g}")
    fs = m["far_start"]
    for r in fs["rows"]:
        print(f"  far start p0=0.5, (0.9,0.99), nu=0.005, eta=1e-3, {r['rule']}: ln(p/pi) = "
              + ", ".join(f"{x:+.2f}" for x in r["ln_ratio"][-3:]) + f" at steps {r['steps'][-3:]}"
              + (f" (factor {math.exp(r['ln_ratio'][-1]):.1f} at the end)" if r["rule"] == "amsgrad" else ""))
    print(f"  Adam's frozen-p zero in that setting: ln rho = {fs['zero_adam_ln']:.3f}")

    print("== softmax with all logits trained (249 classes, b=16, (0.9,0.99), eta=1e-3, 3 chains)")
    run = d["O_softmax"]["runs"][0]
    print(f"  drift = {run['drift']:.5f} +- {run['drift_se']:.5f}")
    for gr in run["groups"]:
        print(f"  n={gr['n']}, pi={gr['pi']:g}, kappa={gr['kappa']:.4g}: arithmetic {gr['arith_mean']:.4f}, "
              f"geometric {gr['geo_mean']:.4f}, one-logit zero {gr['one_logit_zero']:.4f}, "
              f"zero of phi - drift {gr['zero_phi_minus_c']:.4f} "
              f"(geometric / predicted - 1 = {100 * (gr['geo_mean'] / gr['zero_phi_minus_c'] - 1):+.2f} %; "
              f"geometric / one-logit = {gr['geo_mean'] / gr['one_logit_zero']:.2f})")

    print("== remedies at frozen p (parts F of the note)")
    dl = [r for r in d["F_remedies"]["delayed"] if (1 - r["b2"]) / r["lam"] <= 1 + 1e-9]
    print(f"  delayed denominator, (1-rho_del)/(1-rho_Adam) for kappa <= 1 ({len(dl)} rows, beta1 = 0.9): "
          f"{min(r['ratio_bias'] for r in dl):.3f} to {max(r['ratio_bias'] for r in dl):.3f}")
    for r in d["F_remedies"]["delayed"]:
        if r["lam"] == 0.001 and r["b2"] in (0.95, 0.99):
            print(f"  delayed denominator, ({r['b1']:g},{r['b2']:g}), nu=0.001: rho_del = {r['rho_delayed']:.4f} "
                  f"(Adam {r['rho_adam']:.2g})")
    for r in d["F_remedies"]["offset"]:
        if r["lam"] == 0.01 and r["b2"] == 0.95:
            print(f"  offset, ({r['b1']:g},{r['b2']:g}), nu=0.01: rho = {r['rho_offset']:.3f} (C/nu = {r['C'] / 0.01:.3f})")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
