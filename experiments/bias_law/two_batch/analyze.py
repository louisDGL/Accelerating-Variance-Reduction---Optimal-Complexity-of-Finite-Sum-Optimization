"""Two-batch study: every number and figure of the report, from the result files.

Reads results/bias_law/two_batch/{phaseA_*.json, phaseB_zeros.json, phaseB_runs.npz, phaseB_runs_meta.json,
phaseC_cooldown.json}; writes
    results/bias_law/two_batch/report_numbers.json           every derived number, with its provenance
    theory/bias_law/notes/two_batch_correction_numbers.tex   the same as LaTeX macros and the two tables
    figures/bias_law/fig_twobatch_bias.{pdf,png}             the figure of the report
No number of the report is typed by hand. Usage: python3 analyze.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(ROOT, "results", "bias_law", "two_batch")
NOTES = os.path.join(ROOT, "theory", "bias_law", "notes")
sys.path.insert(0, os.path.join(ROOT, "experiments", "bias_law", "paper_figures"))
from common import style, OI, save  # noqa: E402  (plot style of the bias-law figures)

SQ2 = float(np.sqrt(2.0))
NUM = {}            # name -> (latex string, provenance)


def put(name, tex, src):
    assert name.isalpha(), name
    NUM[name] = (tex, src)


def sci(x, digits=1):
    """LaTeX for a number in scientific notation, e.g. 2.3\\cdot10^{-4}."""
    if x == 0 or not np.isfinite(x):
        return "0" if x == 0 else r"\infty"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10.0 ** e
    if round(abs(m), digits) >= 10.0:
        m, e = m / 10.0, e + 1
    return f"{m:.{digits}f}\\cdot10^{{{e}}}"


def pm(x, se, digits=None):
    """value +- s.e. with the digits set by the s.e."""
    if digits is None:
        digits = max(0, int(-np.floor(np.log10(se))) + 1) if se > 0 else 4
    return f"{x:.{digits}f}\\pm{se:.{digits}f}"


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


# ----------------------------------------------------------------------------------------------------------------------
# Phase A: zeros of the mean fields, additive noise
# ----------------------------------------------------------------------------------------------------------------------
def phase_a():
    out = {}
    a11 = load("phaseA_1x1.json")
    if a11:
        rows = a11["rows"]
        big = rows[-1]
        put("AoneNaive", f"{big['naive_over_plain']:.4f}", f"phaseA_1x1.json, b={big['b']}")
        put("AonePlainConst", f"{big['b'] * big['plain']:.4f}", f"phaseA_1x1.json, b={big['b']}: b x zero")
        put("AoneCorrConst", sci(abs(big['b'] ** 2 * big['corr'])), f"phaseA_1x1.json, b={big['b']}: b^2 x |zero|")
        r4 = [r for r in rows if r["b"] == 4][0]
        put("AoneCorrAtFour", sci(abs(r4["corr"])), "phaseA_1x1.json, b=4, |zero|")
        put("AonePlainAtFour", sci(abs(r4["plain"])), "phaseA_1x1.json, b=4")
        sl = np.polyfit(np.log([r["b"] for r in rows if r["b"] >= 64]),
                        np.log([abs(r["corr"]) for r in rows if r["b"] >= 64]), 1)[0]
        put("AoneCorrSlope", f"{sl:.2f}", "phaseA_1x1.json, log-log slope of |zero| over b >= 64")
        out["1x1"] = rows
    for size in ("1x3", "2x3"):
        a = load(f"phaseA_{size}.json")
        if not a:
            continue
        tag = "Athree" if size == "1x3" else "Atwo"
        sc = np.sqrt(a["K"] * a["d"])
        S = a["summary"]
        out[size] = (S, sc)
        put(tag + "Pairs", sci(a["S_pairs_per_replication"] * a["reps"], 0), f"phaseA_{size}.json: S x reps")
        last = S[-1]
        put(tag + "PlainConst", pm(last["b"] * sc * last["plain"], last["b"] * sc * last["plain_se"]),
            f"phaseA_{size}.json, b={last['b']}: b |G_b|_*")
        fits = {(f["key"], f["bmin"], f["bmax"]): f for f in a["fits"]}
        f = fits[("plain", 4, S[-1]["b"])]
        put(tag + "PlainSlope", pm(f["slope"], f["boot_se"]), f"phaseA_{size}.json fit plain b>=4")
        for b in (1, 2, 4, 8, 16, 32):
            r = [x for x in S if x["b"] == b]
            if not r:
                continue
            r = r[0]
            w = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "Thirtytwo"}[b]
            put(tag + "Corr" + w, f"({sci(sc * r['corr'])})\\pm{sci(sc * r['corr_se'])}", f"phaseA_{size}.json b={b}: zero of the corrected field, nuclear norm, signed")
            # equal-cost comparison: corrected (2b gradients) against Muon at batch 2b
            ratio = abs(r["corr"]) / r["plain2"]
            ratio_hi = (abs(r["corr"]) + 2 * r["corr_se"]) / r["plain2"]
            put(tag + "RatioHi" + w, f"{100 * ratio_hi:.1f}", f"phaseA_{size}.json b={b}: (|corr| + 2 s.e.) / plain(2b), percent")
            put(tag + "Ratio" + w, f"{100 * ratio:.1f}", f"phaseA_{size}.json b={b}: |corr| / plain(2b), percent")
            put(tag + "Naive" + w, pm(r["naive_over_plain"], r["naive_over_plain_se"]), f"phaseA_{size}.json b={b}")
            put(tag + "SlopeRatio" + w, f"{r['slope_2b'] / r['slope_b']:.3f}", f"phaseA_{size}.json b={b}: slope of Phi_2b / slope of Phi_b at 0")
        # weighted fit of the corrected zero over the batch sizes where it is resolved (|zero| > 2 s.e.)
        ok = [r for r in S if abs(r["corr"]) > 2 * r["corr_se"]]
        put(tag + "Resolved", ", ".join(str(r["b"]) for r in ok) if ok else "none", f"phaseA_{size}.json: b with |corr| > 2 s.e.")
        for key in (("corr", 1, 16), ("corr", 2, 32)):
            f = fits.get(key)
            if f and f["slope"] == f["slope"] and f["boot_se"]:
                put(tag + "CorrSlope" + ("A" if key[1] == 1 else "B"), pm(f["slope"], f["boot_se"], 1),
                    f"phaseA_{size}.json fit corr over b in [{key[1]}, {key[2]}], bootstrap s.e. ({f['boot_valid']}/{f['n_boot']} valid)")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Phase B: the finite sum of the paper's Figure 3
# ----------------------------------------------------------------------------------------------------------------------
def nuc(M):
    return float(np.linalg.svd(M, compute_uv=False).sum())


def pooled_bias(tail, W_ls, Sig):
    """Nuclear norm of grad F at the mean over the chains of the tail averages, with a delete-one jackknife s.e."""
    C = tail.shape[0]
    tot = tail.sum(0)
    est = nuc((tot / C - W_ls) @ Sig)
    loo = np.array([nuc(((tot - tail[i]) / (C - 1) - W_ls) @ Sig) for i in range(C)])
    return est, float(np.sqrt((C - 1) / C * ((loo - loo.mean()) ** 2).sum()))


def phase_b():
    zeros = load("phaseB_zeros.json")
    meta = load("phaseB_runs_meta.json")
    path = os.path.join(RES, "phaseB_runs.npz")
    out = {"zeros": None, "runs": None}
    if zeros:
        Z = {row["b"]: row for row in zeros["summary"]}
        out["zeros"] = Z
        put("BzeroExactOne", f"{zeros['exact_b1']['gnorm_W_lad']:.4f}", "phaseB_zeros.json: |grad F(W_LAD)|_* (exact zero of Muon at b = 1)")
        put("BzeroPairs", sci(zeros["S_pairs"] * zeros["reps"], 0), "phaseB_zeros.json: S x reps")
        for b, row in Z.items():
            w = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "Thirtytwo", 64: "Sixtyfour"}[b]
            for k, kk in (("muon_b", "Mb"), ("muon_2b", "Mtwob"), ("corrected", "Corr"), ("naive", "Naive")):
                put(f"Bzero{kk}{w}", f"{sci(row[k]['gnorm_mean'])}", f"phaseB_zeros.json b={b} {k}: mean over replications of |grad F(zero)|_* (s.e. {row[k]['gnorm_se']:.1e})")
            put(f"BzeroGain{w}", f"{row['muon_2b']['gnorm_mean'] / row['corrected']['gnorm_mean']:.1f}",
                f"phaseB_zeros.json b={b}: muon_2b / corrected")
            put(f"BzeroGainb{w}", f"{row['muon_b']['gnorm_mean'] / row['corrected']['gnorm_mean']:.1f}",
                f"phaseB_zeros.json b={b}: muon_b / corrected")
    if meta and os.path.exists(path):
        D = np.load(path)
        W_ls, Sig = D["W_LS"], D["SIG"]
        cps = meta["checkpoints"]
        runs = {}
        for r in meta["runs"]:
            key = f"{r['method']}__b{r['b']}"
            tail, last = D[key + "__tail"], D[key + "__last"]             # (checkpoints, chains, K, d)
            rec = {"chains": r["chains"], "bias": [], "bias_se": [], "tail_dist": [], "tail_dist_se": [],
                   "last_dist": [], "last_dist_se": []}
            for j in range(len(cps)):
                e, se = pooled_bias(tail[j], W_ls, Sig)
                rec["bias"].append(e); rec["bias_se"].append(se)
                dt = np.linalg.norm(tail[j] - W_ls, axis=(1, 2)); dl = np.linalg.norm(last[j] - W_ls, axis=(1, 2))
                rec["tail_dist"].append(float(dt.mean())); rec["tail_dist_se"].append(float(dt.std(ddof=1) / np.sqrt(len(dt))))
                rec["last_dist"].append(float(np.median(dl))); rec["last_dist_se"].append(float(dl.std(ddof=1) / np.sqrt(len(dl))))
            runs[(r["method"], r["b"])] = rec
        out["runs"] = runs
        out["cps"] = cps
        put("BT", f"{meta['T']}", "phaseB_runs_meta.json"); put("Bchains", f"{meta['chains']}", "phaseB_runs_meta.json")
        put("BchainsSaga", f"{meta['chains_saga']}", "phaseB_runs_meta.json")
        put("BlastLength", sci(meta["length_at_checkpoints"][-1]), "phaseB_runs_meta.json: eta_T")
    return out


def table_b(B, b):
    """LaTeX rows of the comparison at batch size b (decaying lengths, instance of Figure 3)."""
    runs, Z = B["runs"], B["zeros"]
    rows = []
    spec = [("muon_b", f"Muon, batch $b$", "muon_b"), ("muon_2b", f"Muon, batch $2b$", "muon_2b"),
            ("R1", r"two-batch R1", "corrected"), ("R2", r"two-batch R2", "corrected"),
            ("saga_muon_fixed", r"SAGA+Muon, same lengths", None), ("saga_muon_nuc", r"SAGA+Muon, nuclear-scaled", None),
            ("saga_euclid", r"SAGA (Euclidean)", None)]
    cost = {"muon_b": ("$b$", "1", "--"), "muon_2b": ("$2b$", "1", "--"), "R1": ("$2b$", "2", "--"),
            "R2": ("$2b$", "3", "--"), "saga_muon_fixed": ("$b$", "1", "$n\\times K$"),
            "saga_muon_nuc": ("$b$", "1", "$n\\times K$"), "saga_euclid": ("$b$", "0", "$n\\times K$")}
    for m, label, zk in spec:
        if (m, b) not in runs:
            continue
        r = runs[(m, b)]
        zero = sci(Z[b][zk]["gnorm_mean"]) if (Z and zk and b in Z) else ("0" if zk is None else "n/a")
        g, p, mem = cost[m]
        rows.append(f"{label} & {g} & {p} & {mem} & ${zero}$ & $({sci(r['bias'][-1])})\\pm{sci(r['bias_se'][-1])}$ & "
                    f"${sci(r['tail_dist'][-1])}$ & ${sci(r['last_dist'][-1])}$ \\\\")
    return "\n".join(rows)


# ----------------------------------------------------------------------------------------------------------------------
# Phase C: geometric cooldown on the deck's benchmark
# ----------------------------------------------------------------------------------------------------------------------
def phase_c():
    c = load("phaseC_cooldown.json")
    if not c:
        return None
    S = {(r["method"], r["b"]): r for r in c["summary"]}
    put("Cpasses", str(c["passes"]), "phaseC_cooldown.json"); put("Cseeds", str(len(c["seeds"])), "phaseC_cooldown.json")
    return S, c


def table_c(Cres):
    S, c = Cres
    labels = [("muon_b", "Muon, batch $b$"), ("muon_2b", "Muon, batch $2b$"), ("R1", "two-batch R1"), ("R2", "two-batch R2"),
              ("saga_muon", "SAGA+Muon"), ("saga_euclid", "SAGA (Euclidean)")]
    bs = sorted({k[1] for k in S})
    rows = []
    for m, label in labels:
        cells = []
        for b in bs:
            best = S[(m, b)]["best"]
            where = (f"c={best['lr0']:g}" if m == "saga_euclid" else f"q={best['q']:g},\\,\\eta_0={best['lr0']:g}")
            cells.append(f"${sci(best['median'])}$ & $[{sci(best['min'])},\\,{sci(best['max'])}]$ & ${where}$")
        rows.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows), bs


# ----------------------------------------------------------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------------------------------------------------------
def figure(A, B, Cres):
    plt = style()
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25))
    # (a) additive noise: zeros of the mean fields
    ax = axes[0]
    if "1x1" in A:
        rows = [r for r in A["1x1"] if r["b"] <= 256]
        bs = np.array([r["b"] for r in rows])
        ax.loglog(bs, [abs(r["plain"]) for r in rows], "-", color="0.55", lw=0.8)
        ax.loglog(bs, [abs(r["corr"]) for r in rows], "--", color="0.55", lw=0.8)
        ax.text(bs[-1] * 0.9, abs(rows[-1]["plain"]) * 1.5, r"$1\times1$, exact", color="0.4", fontsize=6, ha="right")
    if "2x3" in A:
        S, sc = A["2x3"]
        bs = np.array([r["b"] for r in S])
        ax.errorbar(bs, [sc * r["plain"] for r in S], yerr=[2 * sc * r["plain_se"] for r in S], fmt="o-", color=OI["blue"],
                    label=r"Muon($b$): $\Phi_b$")
        ax.errorbar(bs, [sc * r["plain2"] for r in S], yerr=[2 * sc * r["plain2_se"] for r in S], fmt="s-", color=OI["green"],
                    label=r"Muon($2b$): $\Phi_{2b}$")
        ax.errorbar(bs, [sc * abs(r["naive"]) for r in S], yerr=[2 * sc * r["naive_se"] for r in S], fmt="^-", color=OI["orange"],
                    label=r"weight 2")
        res = [r for r in S if abs(r["corr"]) > 2 * r["corr_se"]]
        unres = [r for r in S if abs(r["corr"]) <= 2 * r["corr_se"]]
        ax.errorbar([r["b"] for r in res], [sc * abs(r["corr"]) for r in res], yerr=[2 * sc * r["corr_se"] for r in res],
                    fmt="D-", color=OI["verm"], label=r"weight $\sqrt{2}$ (ours)")
        ax.plot([r["b"] for r in unres], [sc * (abs(r["corr"]) + 2 * r["corr_se"]) for r in unres], "v", color=OI["verm"],
                mfc="none", ms=3.5)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel(r"batch size $b$"); ax.set_ylabel(r"$\|$zero of the mean field$\|_*$")
    ax.set_title(r"(a) i.i.d. skewed noise, $2\times3$", loc="left")
    ax.legend(loc="lower left", handlelength=1.6, borderaxespad=0.2)
    # (b) the finite sum of Figure 3: zeros (lines) and runs (markers)
    ax = axes[1]
    if B["zeros"]:
        Z = B["zeros"]
        bs = sorted(b for b in Z if b <= 32)
        for k, col in (("muon_b", OI["blue"]), ("muon_2b", OI["green"]), ("corrected", OI["verm"])):
            ax.loglog(bs, [Z[b][k]["gnorm_mean"] for b in bs], "-", color=col, lw=0.9)
    if B["runs"]:
        R = B["runs"]
        for m, col, mk, lab in (("muon_b", OI["blue"], "o", r"Muon($b$)"), ("muon_2b", OI["green"], "s", r"Muon($2b$)"),
                                ("R1", OI["verm"], "D", "two-batch R1"), ("R2", OI["pink"], "x", "two-batch R2"),
                                ("saga_muon_fixed", "k", "+", "SAGA+Muon")):
            bs = sorted(b for (mm, b) in R if mm == m)
            ax.errorbar(bs, [R[(m, b)]["bias"][-1] for b in bs], yerr=[2 * R[(m, b)]["bias_se"][-1] for b in bs], fmt=mk,
                        color=col, label=lab, mfc="none" if mk in "Dso" else col, ms=4, lw=0.7)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel(r"batch size $b$"); ax.set_ylabel(r"$\|\nabla F\|_*$ at the limit")
    ax.set_title(r"(b) finite sum, decaying steps", loc="left")
    ax.legend(loc="lower left", handlelength=1.0, borderaxespad=0.2, ncol=1)
    # (c) geometric cooldown: final precision
    ax = axes[2]
    if Cres:
        S, c = Cres
        bs = sorted({k[1] for k in S})
        labels = [("muon_b", "Muon\n($b$)"), ("muon_2b", "Muon\n($2b$)"), ("R1", "R1"), ("R2", "R2"),
                  ("saga_muon", "SAGA\n+Muon"), ("saga_euclid", "SAGA")]
        width = 0.8 / len(bs)
        for i, b in enumerate(bs):
            med = [S[(m, b)]["best"]["median"] for m, _ in labels]
            lo = [S[(m, b)]["best"]["min"] for m, _ in labels]; hi = [S[(m, b)]["best"]["max"] for m, _ in labels]
            x = np.arange(len(labels)) + (i - (len(bs) - 1) / 2) * width
            ax.bar(x, med, width=width * 0.9, color=[OI["blue"], OI["orange"]][i % 2], label=f"$b={b}$", bottom=1e-32)
            ax.errorbar(x, med, yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)], fmt="none", ecolor="k", lw=0.6)
        ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels([l for _, l in labels], fontsize=6)
        ax.set_yscale("log"); ax.set_ylim(1e-32, 5)
        ax.set_ylabel(r"final $\|W-W_*\|_F^2/\|W_0-W_*\|_F^2$")
        ax.legend(loc="upper right", handlelength=1.0)
    ax.set_title(r"(c) geometric cooldown, $8\times40$", loc="left")
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig_twobatch_bias")
    plt.close(fig)


def main():
    A = phase_a()
    B = phase_b()
    Cres = phase_c()
    tex = ["% Generated by experiments/bias_law/two_batch/analyze.py from results/bias_law/two_batch/. Do not edit."]
    if B["runs"]:
        for b, w in ((2, "Two"), (8, "Eight"), (32, "Thirtytwo")):
            tex.append(f"\\newcommand{{\\tbTableB{w}}}{{%\n{table_b(B, b)}\n}}")
        R = B["runs"]
        for (m, b), rec in R.items():
            w = {1: "One", 2: "Two", 4: "Four", 8: "Eight", 16: "Sixteen", 32: "Thirtytwo"}[b]
            mm = {"muon_b": "Mb", "muon_2b": "Mtwob", "R1": "Rone", "R2": "Rtwo", "naive": "Naive", "saga_muon_fixed": "SagaMuon",
                  "saga_muon_nuc": "SagaNuc", "saga_euclid": "Saga"}[m]
            put(f"Brun{mm}{w}", f"({sci(rec['bias'][-1])})\\pm{sci(rec['bias_se'][-1])}", f"phaseB_runs.npz {m} b={b}: pooled |grad F|_* at T, jackknife s.e.")
            put(f"Blast{mm}{w}", sci(rec["last_dist"][-1]), f"phaseB_runs.npz {m} b={b}: median over chains of |W_T - W_LS|_F")
            put(f"Btail{mm}{w}", sci(rec["tail_dist"][-1]), f"phaseB_runs.npz {m} b={b}: mean over chains of |tail average - W_LS|_F")
    if Cres:
        rows, bs = table_c(Cres)
        tex.append(f"\\newcommand{{\\tbTableC}}{{%\n{rows}\n}}")
        put("CbatchA", str(bs[0]), "phaseC"); put("CbatchB", str(bs[-1]), "phaseC")
        S, c = Cres
        for (m, b), r in S.items():
            w = {8: "Eight", 16: "Sixteen", 4: "Four", 1: "One", 32: "Thirtytwo"}[b]
            mm = {"muon_b": "Mb", "muon_2b": "Mtwob", "R1": "Rone", "R2": "Rtwo", "saga_muon": "SagaMuon", "saga_euclid": "Saga"}[m]
            put(f"Cbest{mm}{w}", sci(r["best"]["median"]), f"phaseC_cooldown.json {m} b={b}: best median over the grid, at {r['best']['q']}, {r['best']['lr0']}")
    figure(A, B, Cres)
    for name in sorted(NUM):
        tex.append(f"\\newcommand{{\\tb{name}}}{{{NUM[name][0]}}}")
    os.makedirs(NOTES, exist_ok=True)
    with open(os.path.join(NOTES, "two_batch_correction_numbers.tex"), "w") as fh:
        fh.write("\n".join(tex) + "\n")
    with open(os.path.join(RES, "report_numbers.json"), "w") as fh:
        json.dump({k: {"tex": v[0], "source": v[1]} for k, v in sorted(NUM.items())}, fh, indent=1)
    print(f"{len(NUM)} numbers written; figure saved")
    for k in sorted(NUM):
        print(f"  {k:28s} {NUM[k][0]:40s} <- {NUM[k][1]}")


if __name__ == "__main__":
    main()
