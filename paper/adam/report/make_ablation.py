"""Writes report/tab_ablation.tex from the JSON files of the ablation (adam/dev2/integration/prototypes/ablation.py).
  python3 paper/adam/report/make_ablation.py [DIR]          DIR: default adam/results/ablation (one file <lam>_<dataset>.json per dataset)
Each cell: median over the ten seeds of the cost (passes + matrix passes) at a gap of 1e-6, divided by the cost of the reference; the last column is the
geometric mean of the ratios at 1e-9. A dash: fewer than six seeds of ten reach the target."""
import json, math, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "adam" / "results" / "ablation"
ORDER = ["mushrooms", "phishing", "codrna", "ijcnn1", "shuttle", "w8a", "seismic", "connect4", "protein", "sensorless"]
NAMES = {
    "table: no prediction (theta = 0)": r"no prediction of the stored residual ($\theta=0$)",
    "table: whole correction (weight 1, SAGA)": r"whole correction on the batch (weight $1$, as SAGA)",
    "table: correction b/n (SAG, NIM)": r"correction weighted $b/n$ (as SAG and NIM)",
    "table: no row read again": r"no row read again",
    "table: no long row read again": r"no long row drawn more often",
    "table: same radius for every row": r"the same radius for every row",
    "table: radius from the length only": r"move of a row estimated from its length only",
    "V: square root kept": r"square root kept after the first pass",
    "V: every change paid": r"every change of curvature paid",
    "averages: beta1 = 0": r"$\beta_1=0$ (no average of the gradient)",
    "averages: beta1 = 0.9": r"$\beta_1=0.9$",
    "averages: beta2 = 0": r"$\beta_2=0$ (no average of the curvature)",
    "averages: beta2 = 0.9": r"$\beta_2=0.9$",
    "averages: both 0": r"$\beta_1=\beta_2=0$",
    "first pass: exponent 1 at once": r"no square root in the first pass",
    "first pass: no guard on V": r"no extra ridge in the first pass",
    "first pass: no prior": r"no prior on the curvature",
    "first pass: ordinary steps": r"no longer steps in the first pass",
    "first pass: no limit on the move": r"no limit on the first moves",
}
GROUP = {"table": "Table", "V": "Second moment", "averages": "Averages over time", "first pass": "First pass"}


def med(runs, k):
    c = sorted(math.inf if r[k] is None else r[k] for r in runs)
    return statistics.median(c) if sum(x < math.inf for x in c) * 10 >= 6 * len(c) else math.inf


def main():
    J = {f.stem.split("_", 1)[1]: json.loads(f.read_text()) for f in sorted(DIR.glob("main_*.json"))}
    data = [d for d in ORDER if d in J]
    if not data:
        sys.exit("make_ablation: no file in " + str(DIR))
    ref = {d: (med(J[d]["arms"]["reference"], 1), med(J[d]["arms"]["reference"], 2)) for d in data}
    L = [r"\begin{table}[h]\centering\footnotesize\setlength{\tabcolsep}{2.2pt}",
         r"\caption{Ablation at $\lambda=1/n$ and $\kappa=1$, ten seeds (development data). First row: cost of \algo{} at $10^{-6}$, in passes. Other rows: one part is changed, and the "
         r"cost is divided by that of the first row; a dash means that fewer than six seeds reach the target within the budget of " + f"{J[data[0]]['budget']:g}" + r" passes. Last columns: geometric means over the "
         r"datasets where the target is reached, at $10^{-6}$ and at $10^{-9}$, with the number of failures in brackets.}\label{tab:ablation}",
         r"\begin{tabular}{l" + "r" * len(data) + "rr}\\toprule", " & " + " & ".join(r"\rotatebox{60}{" + d + "}" for d in data) + r" & $10^{-6}$ & $10^{-9}$\\\midrule",
         r"\algo{} (passes) & " + " & ".join(f"{ref[d][0]:.2f}" for d in data) + r" & & \\"]
    last = None
    for a, name in NAMES.items():
        g = a.split(":")[0]
        if g != last:
            L.append(r"\addlinespace[2pt]\multicolumn{" + str(len(data) + 3) + r"}{l}{\emph{" + GROUP[g] + r"}}\\"); last = g
        out, means = [], []
        for k in (1, 2):
            r = [med(J[d]["arms"][a], k) / ref[d][k - 1] for d in data]
            ok = [x for x in r if x < math.inf]
            means.append((f"{math.exp(sum(map(math.log, ok)) / len(ok)):.2f}" if ok else "--") + (f" ({len(r) - len(ok)})" if len(ok) < len(r) else ""))
            if k == 1:
                out = [f"{x:.2f}" if x < math.inf else "--" for x in r]
        L.append(name + " & " + " & ".join(out + means) + r"\\")
    L += [r"\bottomrule\end{tabular}\end{table}", ""]
    (Path(__file__).parent / "tab_ablation.tex").write_text("\n".join(L))
    print("tab_ablation.tex:", len(data), "datasets", "| errors:", {d: list(J[d]["errors"]) for d in data if J[d]["errors"]})


if __name__ == "__main__":
    main()
