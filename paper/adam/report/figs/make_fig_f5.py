#!/usr/bin/env python3
"""Figure and numbers of Finding 5 of the report of the Adam study (finite sums: what a table of gradients changes).

Reads stored result files only (no optimization is run; a few seconds on one core):
  adam/results/n3_mnist.json   ridge softmax regression on MNIST (note N3): Table "tab:f5" and the figure
  adam/results/n2_screen.json  screening on the instances of paper S (note N2): Table "tab:f5-n2" of the appendix
  adam/results/t4_attack.json  constant-rate floors of table-fed Adam (note T4, attack referee's script)
Writes paper/adam/report/figs/fig_f5.pdf and prints every number that the section quotes from these files.

  python3 paper/adam/report/figs/make_fig_f5.py            (from the repository root)
"""
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RES = ROOT / "adam" / "results"

# rows of the MNIST table: label in the result file, name printed in the report
ROWS = [
    ("SAGA", "SAGA, constant step"),
    ("SAGA-Muon [paper rule]", "SAGA-Muon, rule of paper S"),
    ("SAGA-Muon", "SAGA-Muon, re-tuned"),
    ("Adam(0.7,0.7)", "Adam(0.7,0.7), pixel coordinates"),
    ("diagG-SAGA-p0.5", "SAGA, diagonal table metric (best diagonal)"),
    ("cov-SAGA", "SAGA, whitened"),
    ("cov-sign", "sign step, whitened"),
    ("cov-Muon", "polar step, whitened (16-pass selection)"),
    ("cov-Muon [oracle]", "polar step, whitened (selected at 65 passes)"),
    ("cov-Adam(0.9,0.99)", "Adam(0.9,0.99), whitened"),
    ("cov-Adam(0.9,0.99) d=0.4", "Adam(0.9,0.99), whitened, damping 0.4 (post hoc)"),
    ("AdamSAGA", "AdamSAGA, constant rate"),
]
# curves of the figure: label, legend, colour (fixed order of a validated categorical palette), dashes, marker
CURVES = [
    ("SAGA", "SAGA", "#257de0", (None, None), "o"),
    ("SAGA-Muon", "SAGA-Muon (re-tuned)", "#f47230", (5, 1.5), "s"),
    ("Adam(0.7,0.7)", "Adam(0.7,0.7), pixels", "#00b894", (1.2, 1.2), "^"),
    ("cov-Adam(0.9,0.99)", "Adam(0.9,0.99), whitened", "#f2a600", (6, 1.5, 1.2, 1.5), "D"),
]
TARGET = 1e-6
FLOOR = 3e-12  # plotting floor: gaps below the certified error of the reference are not resolved


def fmt_cfg(cfg):
    names = {"lr": "lr", "q": "q", "delta": "delta"}
    return ", ".join(f"{names[k]}={cfg[k]:.4g}" for k in ("lr", "q", "delta") if k in cfg)


def mnist(d):
    S = d["summary"]
    n, b = 60000, d["protocol"]["batch"]
    cert = d["reference"]["gap_upper_bound"]
    setup = d["setup_cost"]["sigma_seconds"] + d["setup_cost"]["eigh_seconds"]
    print("== N3, MNIST (adam/results/n3_mnist.json)")
    print(f"batch {b}, lambda {d['protocol']['lambda']}, budget {d['protocol']['passes']} passes, confirmation seeds "
          f"{d['protocol']['confirmation_seeds']}, tuning seeds {d['protocol']['tuning_seeds']} "
          f"({d['protocol']['tuning_passes']} passes)")
    print(f"certified error of the reference: {cert:.3g}; covariance {d['setup_cost']['sigma_seconds']:.2f} s + "
          f"eigendecomposition {d['setup_cost']['eigh_seconds']:.2f} s = setup {setup:.2f} s (whitened methods only)")
    ref = S["SAGA-Muon"]["seconds_to_1e-6_merge_node"]
    print(f"{'method':50s} {'parameters':32s} {'passes: median [min, max] (seeds)':34s} {'us/upd':>7s} "
          f"{'seconds':>8s} {'/SAGA-Muon':>10s} {'final gap':>10s}")
    for lab, name in ROWS:
        s = S[lab]
        p = s["passes_to_1e-06"]
        us = 1e6 * s["seconds_per_update_merge_node"]
        if p["reached"]:
            per = [x for x in p["per_seed"] if x is not None]
            passes = f"{round(p['median'])} [{round(min(per))}, {round(max(per))}] ({p['reached']}/5)"
            sec = s["seconds_to_1e-6_merge_node"]
            # the stored seconds are (median passes - 1) * n/b updates * seconds per update (the first pass fills the table)
            assert abs(sec - (p["median"] - 1) * n / b * s["seconds_per_update_merge_node"]) < 2e-2 * sec
            secs, ratio = f"{sec:8.1f}", f"{sec / ref:10.2f}"
        else:
            passes, secs, ratio = f"not reached (0/5)", f"{'-':>8s}", f"{'-':>10s}"
        print(f"{name:50s} {fmt_cfg(s['cfg']):32s} {passes:34s} {us:7.0f} {secs} {ratio} {s['final_gap_median']:10.2g}")
    a, m = S["Adam(0.7,0.7)"], S["SAGA-Muon"]
    print(f"time per update, Adam(0.7,0.7) in pixel coordinates over SAGA-Muon: "
          f"{a['seconds_per_update_merge_node'] / m['seconds_per_update_merge_node']:.2f}")
    print("paired by seed, passes to 1e-6 (seeds as stored):")
    for x, y in (("cov-Adam(0.9,0.99)", "SAGA-Muon"), ("cov-Adam(0.9,0.99)", "cov-SAGA"), ("Adam(0.7,0.7)", "SAGA-Muon"),
                 ("cov-SAGA", "SAGA-Muon")):
        px = dict(zip(S[x]["seeds"], S[x]["passes_to_1e-06"]["per_seed"]))
        py = dict(zip(S[y]["seeds"], S[y]["passes_to_1e-06"]["per_seed"]))
        print(f"  {x} minus {y}: {[round(px[k] - py[k]) for k in sorted(px)]}")
    fg = S["AdamSAGA"]["final_gap_range"]
    print(f"AdamSAGA at lr = {S['AdamSAGA']['cfg']['lr']}: final gap median {S['AdamSAGA']['final_gap_median']:.2g}, "
          f"range {fg[0]:.2g} to {fg[1]:.2g}")
    lb = d["reference"]["lbfgs"]["best_so_far"]
    print(f"full-batch L-BFGS, best gap after 65 evaluations: {lb[64]:.2g}")
    return setup, cert


def curve(d, lab):
    """Median, minimum and maximum over the stored seeds of the gap at each checkpoint; passes and updates."""
    runs = d["confirm"][lab]["runs"]
    pts = [r["points"] for r in runs]
    assert len({len(p) for p in pts}) == 1 and len({tuple(q[0] for q in p) for p in pts}) == 1
    steps = [q[0] for q in pts[0]]
    passes = [q[1] for q in pts[0]]
    gaps = [[max(p[i][3], FLOOR) for p in pts] for i in range(len(steps))]
    return steps, passes, [statistics.median(g) for g in gaps], [min(g) for g in gaps], [max(g) for g in gaps]


def figure(d, setup, cert):
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.15), sharey=True)
    S = d["summary"]
    for lab, name, col, dash, mk in CURVES:
        steps, passes, med, lo, hi = curve(d, lab)
        t = S[lab]["seconds_per_update_merge_node"]
        secs = [s * t + (setup if lab.startswith("cov-") else 0.0) for s in steps]
        for ax, x in ((axes[0], passes), (axes[1], secs)):
            ax.fill_between(x, lo, hi, color=col, alpha=0.18, linewidth=0)
            line, = ax.plot(x, med, color=col, linewidth=1.5, marker=mk, markersize=3.6, markevery=(4, 9),
                            markeredgecolor="white", markeredgewidth=0.5, label=name)
            if dash[0] is not None:
                line.set_dashes(dash)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_ylim(FLOOR, 4.0)
        ax.axhline(TARGET, color="0.35", linewidth=0.7, linestyle=(0, (1, 2)))
        ax.axhline(cert, color="0.35", linewidth=0.7, linestyle=(0, (1, 2)))
        ax.grid(True, which="major", color="0.9", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_xlim(1, 65)
    axes[0].set_xlabel("passes over the data")
    axes[0].set_ylabel(r"gap $F(W)-F_{\mathrm{ref}}$")
    axes[0].text(64, TARGET * 1.6, r"target $10^{-6}$", ha="right", va="bottom", fontsize=7, color="0.25")
    axes[0].text(64, cert * 1.6, "certified error of the reference", ha="right", va="bottom", fontsize=7,
                 color="0.25")
    axes[0].set_title("(a) per pass", fontsize=8.5, loc="left")
    axes[1].set_xlim(0, 30)
    axes[1].set_xlabel("seconds (updates x time per update)")
    axes[1].set_title("(b) per second, one thread", fontsize=8.5, loc="left")
    axes[1].legend(loc="upper right", frameon=False, handlelength=3.2)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    out = HERE / "fig_f5.pdf"
    fig.savefig(out, metadata={"Creator": None, "Producer": None, "CreationDate": None, "Author": None,
                               "Title": "Finding 5: MNIST, gap against passes and seconds"})
    print(f"\nfigure written: paper/adam/report/figs/{out.name} (curves: {', '.join(c[0] for c in CURVES)}; median and "
          f"range over the five stored seeds; plotting floor {FLOOR:g})")


def num(x):
    return float("inf") if x in ("inf", None) else float(x)


def screening(d):
    print("\n== N2, screening on the two rotated instances of paper S (adam/results/n2_screen.json, key fine)")
    conf = d["fine"]["confirm"]
    recipe, cov, adamsaga = "SAGA-Muon recipe (polar, vr_muon)", "cov-metric SAGA", "AdamSAGA"
    ratios = []
    for cell in ("soft-cond|b=1", "ls-cond|b=1", "soft-cond|b=16", "ls-cond|b=16"):
        rows = {}
        for fam, runs in conf[cell].items():
            p = sorted(num(r["passes_to"]) for r in runs)
            med = (p[len(p) // 2 - 1] + p[len(p) // 2]) / 2 if len(p) % 2 == 0 else p[len(p) // 2]
            stay = sum(num(r.get("passes_stay_1e-6")) < float("inf") for r in runs)
            rows[fam] = (med, sum(x < float("inf") for x in p), stay, len(p), {r["seed"]: num(r["passes_to"]) for r in runs})
        adam = {f: v for f, v in rows.items() if f.startswith(("adam-vr", "adam-rawv", "table-metric"))
                and "b=(0,0) eps=0" not in f}
        best = min(adam, key=lambda f: adam[f][0])
        r = rows[best][0] / rows[recipe][0]
        ratios.append(r)
        s20 = rows[best][4][20] / rows[recipe][4][20]
        print(f"{cell}: cov-metric SAGA {rows[cov][0]:.1f} ({rows[cov][1]}/{rows[cov][3]}); recipe {rows[recipe][0]:.1f} "
              f"({rows[recipe][1]}/{rows[recipe][3]}); B-SAGA {rows['B-SAGA'][0]:.1f}; SAGA {rows['SAGA'][0]:.1f}; "
              f"sign control {rows['adam-vr b=(0,0) eps=0'][0]:.1f} ({rows['adam-vr b=(0,0) eps=0'][1]}/10)")
        print(f"    best Adam-type step other than the sign control: {best} {rows[best][0]:.1f} "
              f"({rows[best][1]}/{rows[best][3]}); ratio to the recipe {r:.3f} (medians of 10 seeds); "
              f"seed 20 alone: {rows[best][4][20]:.1f} against {rows[recipe][4][20]:.1f}, ratio {s20:.2f}; "
              f"ratio to cov-metric SAGA {rows[best][0] / rows[cov][0]:.2f}")
        raw = {f: v for f, v in rows.items() if f.startswith("adam-rawv")}
        braw = min(raw, key=lambda f: raw[f][0])
        tm = rows["table-metric p=0.5 pass"]
        print(f"    best step with a raw second moment: {braw} {raw[braw][0]:.1f} ({raw[braw][1]}/{raw[braw][3]}); "
              f"diagonal table metric: {tm[0]:.1f} ({tm[1]}/{tm[3]})")
        for fam in rows:
            if fam.startswith(adamsaga):
                print(f"    {fam}: first passage below 1e-6 on {rows[fam][1]}/10 seeds, stays below on {rows[fam][2]}/10")
    print(f"range of the ratio over the four cells: {min(ratios):.3f} to {max(ratios):.3f}")


def floors(d):
    print("\n== T4, constant-rate floors of table-fed Adam, 48 chains (adam/results/t4_attack.json, key B)")
    for key, v in d["B"].items():
        print(f"  (beta1, beta2, eta) = {key}: pooled median of dist^2/eta^2 {v['pooled_median']:.1f} "
              f"[{v['median_ci95'][0]:.1f}, {v['median_ci95'][1]:.1f}]; one run (chain 0) {v['one_run_median_chain0']:.0f}")
    B = d["B"]
    for eta in ("0.01", "0.001"):
        s = B[f"0.0,0.0,eta={eta}"]["pooled_median"]
        print(f"  eta = {eta}: sign floor over Adam floors: {s / B[f'0.9,0.9,eta={eta}']['pooled_median']:.2f} (0.9, 0.9), "
              f"{s / B[f'0.9,0.99,eta={eta}']['pooled_median']:.2f} (0.9, 0.99)")
    print(f"  certified floor constants on the same instance: {d['F']['floor_C_0.9,0.9_bound']:.2g} for (0.9, 0.9), "
          f"{d['F']['floor_C_0.9,0.99_bound']:.2g} for (0.9, 0.99)")
    print(f"  bound B of Adam's direction: " + ", ".join(f"{k}: {v['B_limit']:.2f}" for k, v in d["A"].items()
                                                         if k in ("0.9,0.999", "0.9,0.99", "0.9,0.9")))


def main():
    n3 = json.loads((RES / "n3_mnist.json").read_text())
    setup, cert = mnist(n3)
    figure(n3, setup, cert)
    screening(json.loads((RES / "n2_screen.json").read_text()))
    floors(json.loads((RES / "t4_attack.json").read_text()))


if __name__ == "__main__":
    main()
