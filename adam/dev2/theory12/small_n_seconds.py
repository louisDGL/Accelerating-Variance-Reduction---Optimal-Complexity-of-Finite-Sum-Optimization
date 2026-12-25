"""Note T10, small n: reads and seconds of ct_adam12 when the batch is given by the option `b` of the engine (its rule gives 128 for all these problems).
One process, one thread; the seconds mean something only on a machine that nobody else loads (the clock is the one of the benchmark: it stops while F is evaluated).
Problems: the small digits set of the development sets (opened data) and five random softmax problems (ridge 1/n).
Output: out/small_n_seconds.jsonl next to this file, one line per (problem, batch, seed) with the points [passes, seconds, gap, matrix passes, updates].
Usage: python3 small_n_seconds.py [--seeds 8] [--only NAME]     then     python3 small_n_seconds.py --table"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# the benchmark code: adam/bench when this file is in adam/dev2/theory12 of the repository, ../adam/bench when it is in the work folder of a copy
BENCH = next(p for p in (os.path.join(os.path.dirname(os.path.dirname(HERE)), "bench"), os.path.join(os.path.dirname(HERE), "adam", "bench")) if os.path.isdir(p))
sys.path.insert(0, BENCH)
sys.path.insert(0, os.path.join(BENCH, "methods"))
sys.path.insert(0, HERE)
import core  # noqa: E402
import ct_adam12  # noqa: E402
from devcount import newton, softmax  # noqa: E402

BATCHES = (16, 32, 64, 128, 250)
SYNTHETIC = {"syn-n500-D20": (500, 10, 3), "syn-n1000-D20": (1000, 10, 3), "syn-n2000-D20": (2000, 10, 3), "syn-n1000-D200": (1000, 100, 3), "syn-n1000-D200-K11": (1000, 20, 11)}
NAMES = ["digits"] + list(SYNTHETIC)
GRID = [0.05 * i for i in range(1, 401)]
TARGETS = (1e-3, 1e-6)
DST = os.path.join(HERE, "out", "small_n_seconds.jsonl")


def problem(name):
    if name == "digits":
        return core.load_problem("digits", lam="main")
    n, d, K = SYNTHETIC[name]
    rng = np.random.default_rng(4)                              # the first data draw of engine_checks.py f2
    X = rng.standard_normal((n, d))
    W0 = rng.standard_normal((K, d)) * 2.0 / np.sqrt(d)
    y = (softmax(X @ W0.T).cumsum(1) < rng.random(n)[:, None]).sum(1).clip(0, K - 1)
    y[:K] = np.arange(K)
    prob = core.Problem("synthetic", np.ascontiguousarray(X), y, 1.0 / n)
    Ws, _ = newton(prob._X, prob._y, prob.K, prob.lam)
    prob.set_reference(prob.objective(Ws), 1e-15)
    return prob


def one(prob, b, seed):
    rec = core.Recorder(prob, budget=20, stop_gap=TARGETS[-1])
    rec._grid = [c * prob.n for c in GRID]
    ct_adam12.run(prob, {"kappa": 1.0, "b": b}, seed, rec)
    rec.finish()
    return rec.status, rec.points


def table():
    runs = [json.loads(l) for l in open(DST)]
    print("Reads (passes of row gradients + matrix passes) and seconds of ct_adam12 to reach a relative gap 1e-3 and 1e-6, by batch (option `b`; the rule gives 128).")
    print("Medians over the seeds; checkpoints every 0.05 pass; one process, one thread, on a machine with no other load; the clock stops while F is evaluated.")
    for name in NAMES:
        mine = [r for r in runs if r["problem"] == name]
        if not mine:
            continue
        print("  %s: n = %d, D = %d, K = %d, %d seeds" % (name, mine[0]["n"], mine[0]["D"], mine[0]["K"], len({r["seed"] for r in mine})))
        ref = None
        for b in BATCHES:
            rows = []
            for r in mine:
                if r["b"] != b:
                    continue
                row = []
                for tg in TARGETS:
                    p = next((p for p in r["points"] if p[2] <= tg), None)
                    row += [p[0] + p[3], p[1], p[4]] if p else [np.inf, np.inf, np.inf]
                rows.append(row)
            med = np.median(np.array(rows), 0)
            if b == 128:
                ref = med
            print("     b = %3d:   to 1e-3: %5.2f reads, %7.4f s, %4.0f updates;   to 1e-6: %5.2f reads, %7.4f s, %4.0f updates;   runs that did not reach 1e-6: %d"
                  % (b, med[0], med[1], med[2], med[3], med[4], med[5], sum(1 for x in rows if not np.isfinite(x[3]))))
        for b in BATCHES:
            rows = np.array([[next((p[1] for p in r["points"] if p[2] <= tg), np.inf) for tg in TARGETS] for r in mine if r["b"] == b])
            med = np.median(rows, 0)
            print("     b = %3d over b = 128, seconds: %.2f (1e-3), %.2f (1e-6)" % (b, med[0] / ref[1], med[1] / ref[4]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        table()
        sys.exit(0)
    names = [x for x in NAMES if not a.only or x in a.only.split(",")]
    os.makedirs(os.path.dirname(DST), exist_ok=True)
    one(problem("syn-n500-D20"), 128, 0)                           # warm-up, not recorded
    with open(DST, "w") as fh:
        for name in names:
            prob = problem(name)
            for seed in range(a.seeds):
                for b in BATCHES:                                   # the batches are interleaved, so that a drift of the machine touches them all alike
                    status, points = one(prob, b, seed)
                    fh.write(json.dumps({"problem": name, "n": prob.n, "D": (prob.K - 1) * prob.d, "K": prob.K, "b": b, "seed": seed, "status": status, "points": points}) + "\n")
                    fh.flush()
            print(name, "done", flush=True)
