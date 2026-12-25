#!/usr/bin/env python3
"""Driver of the rest of the stress test (same tasks as stress_run.py, other lists).  python3 work/stress_run2.py K/M LIST CAP
LIST: harsh = second set, everything, kappa 1, 1/2 and 2, b = 128; adamx = the 40 problems, cooled Adam with a wider grid (8 values of lr0
x 7 of q); kappa = the 40 problems, kappa 1/2 and 2; b32 = problems with fewer than 2,000 rows, everything, b = 32 ; b512 = 6 problems, b = 512;
long = kappa 1 again on the seven cells of the first set that the limit on the seconds had cut, with a longer limit."""
import itertools, json, os, sys
import multiprocessing as mp
import stress_sets2 as S2
import stress_run as R
R.S = S2
R.core._get_data = lambda: S2
GRID = [{"lr": l, "q": q} for l in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0) for q in (0.45, 0.6, 0.75, 0.85, 0.93, 0.97, 1.0)]
SMALL = ("st_mc500x20", "st_mc500x100", "st_mc1000k5", "st_oh_1k", "st_logn1k", "st_sep5", "st_tiny", "st_codrna1k", "st_w8a1k", "sx_n300", "st_sens1k", "st_digits", "sx_w_few", "sx_w_sep", "st_mc_wide")
LONG = [("st_mc_k46", "ill"), ("st_mc_wide", "main"), ("st_mc_wide", "ill"), ("st_mc_k20", "main"), ("st_mc_k20", "ill"), ("st_mnist3k", "main"), ("st_mnist3k", "ill")]
SLOW = ("st_mc_k46", "st_mc_k20", "st_mc_k26", "st_mnist3k", "st_mc_wide", "st_counts")


def task(a):
    if a[3] != "adamx":
        return R.task(a)
    name, lam, b, _, _ = a
    prob = R.problem(name, lam, b)
    tr = [R.one(prob, "adam_cool", c, s) for c in GRID for s in R.TUNE]
    out = {"problem": name, "lam": lam, "b": b, "what": "adam", "arg": "wide grid", "tuning": [R.small(r) for r in tr], "wall": 0}
    for t in ("1e-3", "1e-6"):
        c = R.pick(tr, t); out["cfg" + t] = c; out["runs" + t] = [R.one(prob, "adam_cool", c, s) for s in R.SEEDS]
    return out


def main():
    (k, m), what, R.CAP = map(int, sys.argv[1].split("/")), sys.argv[2], float(sys.argv[3])
    b = {"b32": 32, "b512": 512}.get(what, 128)
    first = [s for s in S2.A.SETS if s not in SLOW]
    names = {"harsh": list(S2.SETS2), "adamx": first + list(SLOW), "kappa": first + list(SLOW), "b32": SMALL,
             "long": (), "b512": ("st_mc1000k5", "st_oh_5k", "st_logn", "st_connect3k", "st_seisbin", "st_mc_imb")}[what]
    cells = [(s, l) for s in names for l in R.core.LAMS][k::m]
    if what == "long":
        cells = LONG
    pool = mp.get_context("fork").Pool(len(os.sched_getaffinity(0)), maxtasksperchild=40)
    f = open(os.path.join(R.HERE, "out", f"{what}_{k}of{m}.jsonl"), "a")
    def go(T):
        for r in pool.imap_unordered(task, T):
            f.write(json.dumps(r) + "\n"); f.flush(); print(r["problem"], r["lam"], r["b"], r["what"], r["arg"], r["wall"], r.get("error", ""), flush=True)
    if what in ("harsh", "b32"):
        go([(s, l, b, "ref", None) for s, l in cells])
    kap = {"harsh": (1.0, 0.5, 2.0), "b32": (1.0, 0.5, 2.0), "long": (), "b512": (1.0,), "kappa": (0.5, 2.0), "adamx": (), "long": (1.0,)}[what]
    T = [(s, l, b, "ct", (q, sd)) for q in kap for s, l in cells for sd in R.SEEDS]
    X = [(s, l, b, "adamx", None) for s, l in cells] if what not in ("kappa", "long") else []
    if what in ("harsh", "b32", "b512"):
        X += [(s, l, b, w, None) for s, l in cells for w in ("saga",) + (("lbfgs",) if what == "harsh" else ())]
    if what == "long":
        T = T[k::m]
    n1 = len(T) if what == "long" else 0 if what == "kappa" else len(cells) * len(R.SEEDS)          # kappa = 1 first, then the others
    go(T[:n1] + X + T[n1:])


if __name__ == "__main__":
    main()
