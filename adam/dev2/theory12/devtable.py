"""Table of note T10, part (c): the sampling count of the development sets next to the measured reads. Reads the outputs of devcount.py and
firstpass_engine.py (already on disk); a few seconds."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ADAM = {"ijcnn1": 1.0, "codrna": 1.25, "w8a": 5.0, "protein": 6.0, "shuttle": 6.75, "digits": 18.0}     # tuned Adam, passes to 1e-3 (figures given to this note)
ORDER = ["codrna", "ijcnn1", "shuttle", "phishing", "mushrooms", "seismic", "connect4", "w8a", "sensorless", "protein", "digits"]


def crossing(xs, ys, target):
    """First x at which the curve (log-log interpolation) goes below the target; None if it does not."""
    for k in range(len(xs)):
        if ys[k] <= target:
            if k == 0:
                return xs[0]
            a = (np.log(target) - np.log(ys[k - 1])) / (np.log(ys[k]) - np.log(ys[k - 1]))
            return float(np.exp(np.log(xs[k - 1]) + a * (np.log(xs[k]) - np.log(xs[k - 1]))))
    return None


count = {(r["dataset"], r["lam"]): r for r in map(json.loads, open(os.path.join(HERE, "out", "devcount.jsonl")))}
runs = {}
for r in map(json.loads, open(os.path.join(HERE, "out", "firstpass_engine.jsonl"))):
    runs.setdefault((r["dataset"], r["lam"]), []).append(r)

for eps in (1e-3, 1e-2):
    print("Target: relative gap %g.  f = (T/2n)/(eps' + T/2n), eps' = %g (F(0) - F*): the share of the rows that the minimizer of the rows read needs in the quadratic model" % (eps, eps))
    print("(in the Gaussian linear model: that any method needs). 'measured': the same share read off the measured gaps of minimizers of random subsamples (mean over 2 to 8 draws,")
    print("fractions 0.02 to 0.7; '>0.7': not reached at 0.7). ct_adam12: median over seeds 0-3 of the first checkpoint (every 0.05 pass) at or below the target, rows read + matrix passes")
    print("(and rows alone). Adam: tuned per task, passes, figures given to this note.")
    print("%-11s %-5s %7s %5s %7s %7s %9s %8s %8s %9s %12s %7s" % ("dataset", "ridge", "n", "D", "T", "Deff", "eps'", "f (T)", "f (D)", "measured", "ct_adam12", "Adam"))
    for ds in ORDER:
        for lam in ("main", "ill"):
            c = count.get((ds, lam))
            if c is None:
                continue
            n, D, T, scale = c["n"], c["D"], c["T"], c["scale"]
            e = eps * scale
            f_T, f_D = (T / (2 * n)) / (e + T / (2 * n)), (D / (2 * n)) / (e + D / (2 * n))
            fs = [s["f"] for s in c["sub"]]
            gm = [float(np.mean(s["gaps"])) for s in c["sub"]]
            m = crossing(fs, gm, eps)
            rr = runs.get((ds, lam), [])
            tot = [next((p[0] + p[3] for p in r["points"] if p[2] <= eps), np.inf) for r in rr]
            row = [next((p[0] for p in r["points"] if p[2] <= eps), np.inf) for r in rr]
            ct = "%.2f (%.2f)" % (np.median(tot), np.median(row)) if rr else "-"
            ad = "%.2f" % ADAM[ds] if (ds in ADAM and lam == "main" and eps == 1e-3) else "-"
            print("%-11s %-5s %7d %5d %7.1f %7.1f %9.2e %8.3f %8.3f %9s %12s %7s" % (ds, lam, n, D, T, c["Deff"], e, f_T, f_D, (">0.7" if m is None else "%.2f" % m), ct, ad))
    print()

print("Gap of ct_adam12 by rows read in the first pass against the gap of the minimizer of the rows read (formula (T/2)(1/N - 1/n), relative), ridge 1/n, median of seeds 0-3:")
print("%-11s" % "dataset" + "".join("  s=%.2f: ct / formula" % s for s in (0.1, 0.25, 0.5, 0.75)) + "   end of pass: ct")
for ds in ORDER:
    c, rr = count.get((ds, "main")), runs.get((ds, "main"), [])
    if c is None or not rr:
        continue
    line = "%-11s" % ds
    for s in (0.1, 0.25, 0.5, 0.75):
        g = np.median([next((p[2] for p in r["points"] if p[0] >= s - 1e-9), np.nan) for r in rr])
        line += "   %8.1e / %8.1e " % (g, 0.5 * c["T"] * (1 / (s * c["n"]) - 1 / c["n"]) / c["scale"])
    line += "   %8.1e" % np.median([next((p[2] for p in r["points"] if p[0] >= 1 - 1e-9), np.nan) for r in rr])
    print(line)
