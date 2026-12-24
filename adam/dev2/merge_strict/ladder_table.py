"""The ablation ladder as a text table (reads result cells only; a few seconds).
    python3 work/ladder_table.py <root of the evaluator's copy>
Rungs 1 to 4 and the diagonal cells of rung 6: ten-seed cells of the registered procedure in THIS private copy.
Rungs 5 and 6 on the matrix datasets: the evaluator's cells of adam_curv_psi and cc_curv_edge (same code path as the
merged method in the matrix shape; checked on design seeds). Figure: median over the ten reporting seeds of passes +
matrix passes to a relative gap of 1e-6 (a seed that does not reach counts as infinite), then seeds reaching."""
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EV = sys.argv[1] if len(sys.argv) > 1 else None
DS = ["mushrooms", "phishing", "codrna", "shuttle", "ijcnn1", "protein", "w8a", "seismic", "connect4", "sensorless",
      "rcv1", "realsim", "mnist"]
DIAG = {"rcv1", "realsim", "mnist"}
TARGET = {}
if EV:
    try:
        sb = json.load(open(os.path.join(os.path.dirname(EV), "_eval", "scoreboard_main.json")))
    except Exception:
        sb = None


def cell(root, d, m, gap=1e-6):
    f = os.path.join(root, "adam", "results", "bench", "scaled", "main", d, m + ".json")
    if not os.path.exists(f):
        return None
    j = json.load(open(f))
    runs = (j.get("tuned") or {}).get("runs") or []
    if not runs:
        return None
    vals = []
    for r in runs:
        v = float("inf")
        for c in r["points"]:
            if c[2] <= gap:
                v = c[0] + c[3]
                break
        vals.append(v)
    k = sum(v < float("inf") for v in vals)
    med = statistics.median(vals)
    lr = (j["tuned"].get("selected") or {}).get("lr")
    return med, k, len(vals), lr


def show(c):
    if c is None:
        return "not run"
    med, k, n, lr = c
    if k < 6:
        return "fail %d/%d" % (k, n)
    s = "%.4g" % med
    if k < n:
        s += " (%d/%d)" % (k, n)
    return s


rows = [("1 ms_l1_table", lambda d: cell(HERE, d, "ms_l1_table")),
        ("2 ms_l2_tablestat", lambda d: cell(HERE, d, "ms_adam_one_v2") if d in DIAG else cell(HERE, d, "ms_l2_tablestat")),
        ("3 ms_l3_matrix_half", lambda d: cell(HERE, d, "ms_adam_one_v2") if d in DIAG else cell(HERE, d, "ms_l3_matrix_half")),
        ("4 ms_l4_psi", lambda d: cell(HERE, d, "ms_adam_one_v2") if d in DIAG else cell(HERE, d, "ms_l4_psi")),
        ("5 (adam_curv_psi, evaluator)", lambda d: cell(HERE, d, "ms_adam_one_v2") if d in DIAG else (cell(EV, d, "adam_curv_psi") if EV else None)),
        ("6 ms_adam_one_v2 (cc_curv_edge, evaluator)", lambda d: cell(HERE, d, "ms_adam_one_v2") if d in DIAG else (cell(EV, d, "cc_curv_edge") if EV else None)),
        ("6 ms_adam_one_v2, evaluator's own cells", lambda d: cell(EV, d, "ms_adam_one_v2") if EV else None)]
print("| rung | " + " | ".join(DS) + " |")
print("|---|" + "---|" * len(DS))
for name, fn in rows:
    print("| " + name + " | " + " | ".join(show(fn(d)) for d in DS) + " |")
print()
print("selected lr:")
for name, fn in rows[:4]:
    print("  " + name + ": " + ", ".join("%s %s" % (d, ("%.3g" % fn(d)[3]) if fn(d) and fn(d)[3] else "-") for d in DS))
