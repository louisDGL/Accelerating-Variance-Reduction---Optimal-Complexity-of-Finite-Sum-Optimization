"""The growing step against a constant one on ALL the opened subsamples (30 sets of 500 to 4,000 rows, adam/dev2/recognized/subsamples_ref.json), kept in fig_growing_sets.json next to it: the numbers of the last sentences of cap_growing.tex.
Same programs as data_growing.py, imported from there: "ramp" is RampSAGA unchanged; "cut" is the same program with the constant step c / (mean curvature at the end of the first pass) from pass 2 on. Medians of the reads at
the gaps 1e-3 and 1e-6 over the seeds; a run stops at 1e-6 or after BUDGET passes. The best constant is chosen on the same seeds, for each set and each gap (this favours the constant).
  python3 data_growing_sets.py --repo REPOSITORY [--procs 8] [--ridges 1,0.01] [--part k/m --out FILE]        python3 data_growing_sets.py --merge FILES        python3 data_growing_sets.py --table        (the summary, from the stored file)"""
import argparse, json, os, sys, time
from multiprocessing import get_context
import numpy as np
import data_growing as D

HERE = os.path.dirname(os.path.abspath(__file__)); FILE = os.path.join(HERE, "fig_growing_sets.json")
BUDGET, POWERS, SEEDS, GAPS = {"1": 60, "0.01": 80}, {"1": range(-4, 8), "0.01": range(-3, 15)}, list(range(10, 15)), (1e-3, 1e-6)
mean = lambda x: float(np.exp(np.log(x).mean())); val = lambda v: np.array([[np.inf if x is None else x for x in r] for r in v])


def table(out):
    for ridge, S in out["ridges"].items():
        names, C = sorted(S), out["constants"][ridge]
        for i, t in enumerate(GAPS):
            G = np.array([val([S[s]["ramp"]])[0][i] for s in names]); A = np.array([val(S[s]["const"])[:, i] for s in names]); best = A.min(1); both = np.isfinite(G) & np.isfinite(best); r = G[both] / best[both]; at = [C[j] for j in A.argmin(1)[both]]
            print(f"ridge {ridge}/n, gap {t:g}: {len(names)} sets; growth arrives on {np.isfinite(G).sum()}, the best constant of the set on {np.isfinite(best).sum()}; reads of the growth / best constant of the set: geometric mean {mean(r):.3f}, range {r.min():.2f} to {r.max():.2f}, "
                  f"growth as good or better (1 %) on {(r <= 1.01).sum()} of {len(r)}; best constants from {min(at):.3g} to {max(at):.3g}, at an end of the grid ({C[0]:.3g}, {C[-1]:.3g}) on {sum(x in (C[0], C[-1]) for x in at)}")
            for j, c in enumerate(C):
                f = np.isfinite(A[:, j]) & np.isfinite(G); q = np.where(f, A[:, j], 1) / np.where(f, G, 1); print(f"     the constant {c:6.3g} for all: arrives on {np.isfinite(A[:, j]).sum()}; its reads / those of the growth: " + (f"geometric mean {mean(q[f]):.3f}, range {q[f].min():.2f} to {q[f].max():.2f}" if f.any() else "-"))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--repo"); a.add_argument("--procs", type=int, default=8); a.add_argument("--ridges", default="1,0.01"); a.add_argument("--part", default="0/1", help="k/m: every m-th set, for several jobs; the files are put together with --merge"); a.add_argument("--powers", help="first,last: a part of the constants 2^(k/2) only"); a.add_argument("--merge", nargs="*"); a.add_argument("--table", action="store_true"); a.add_argument("--out", default=FILE); a = a.parse_args()
    if a.merge:
        out = json.load(open(a.merge[0]))
        for f in a.merge[1:]:
            o = json.load(open(f)); assert o["seeds"] == out["seeds"] and o["budget"] == out["budget"]
            for r, S in o["ridges"].items():
                if r in out["ridges"] and o["constants"][r] != out["constants"][r]:                       # other constants for the same sets
                    assert set(S) == set(out["ridges"][r]) and all(S[x]["ramp"] == out["ridges"][r][x]["ramp"] for x in S); out["constants"][r] = out["constants"][r] + o["constants"][r]; [out["ridges"][r][x]["const"].extend(S[x]["const"]) for x in S]
                else: out["constants"][r] = o["constants"][r]; out["ridges"].setdefault(r, {}).update(S)
        json.dump(out, open(a.out, "w")); table(out); sys.exit()
    if a.table: table(json.load(open(FILE))); sys.exit()
    D.G["mods"] = D.setup(a.repo); D.G["grid"] = [0.25 * i for i in range(1, 33)] + [8 + 0.5 * i for i in range(1, 25)] + list(range(21, 101)); t0 = time.time()
    names = sorted(k.split("__")[0] for k in json.load(open(os.path.join(a.repo, "adam", "dev2", "recognized", "subsamples_ref.json")))); k, m = map(int, a.part.split("/")); names = names[k::m]; out = {"seeds": SEEDS, "budget": BUDGET, "gaps": GAPS, "constants": {}, "ridges": {}}
    hit = lambda r, t: next((q for q, v in r["curve"] if v <= t), np.inf); med = lambda R: [(lambda x: x if np.isfinite(x) else None)(float(np.median([hit(r, t) for r in R]))) for t in GAPS]
    for ridge in a.ridges.split(","):
        lo, hi = map(int, a.powers.split(",")) if a.powers else (POWERS[ridge][0], POWERS[ridge][-1]); C = out["constants"][ridge] = [2 ** (k / 2) for k in range(lo, hi + 1)]; S = out["ridges"][ridge] = {}
        for s in names:
            D.setup_problem(s, float(ridge)); jobs = [("ramp", x, None, BUDGET[ridge], 9e-7) for x in SEEDS] + [("cut", x, c, BUDGET[ridge], 9e-7) for c in C[::-1] for x in SEEDS]
            with get_context("fork").Pool(a.procs) as pool: R = pool.map(D.one, jobs, chunksize=1)
            S[s] = {"ramp": med([r for r in R if r["kind"] == "ramp"]), "const": [med([r for r in R if r["c"] == c]) for c in C]}; print(s, ridge, S[s]["ramp"], round(time.time() - t0), flush=True)
            json.dump(out, open(a.out, "w"))
    table(out)
