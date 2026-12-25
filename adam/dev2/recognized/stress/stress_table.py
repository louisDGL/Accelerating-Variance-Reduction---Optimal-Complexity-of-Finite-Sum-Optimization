#!/usr/bin/env python3
"""Tables of the stress test from work/out/*.jsonl.
  python3 work/stress_table.py [B]          one line per problem at batch size B (default 128), then the comparisons
Passes of ct_adam10 are COUNTED passes: gradient passes + matrix passes (protocol, Amendments 4 and 8); "arith" = gradient passes + (d/K) x
matrix passes, the arithmetic equivalent given by Section 4 of the protocol. Medians over seeds 10 to 15; a run that misses a target counts
as infinite ('miss'). Adam: the wide grid when it was run, else the first grid. Checkpoints start at 1.5 passes, every 0.5 pass up to 8, then
every pass."""
import collections, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import stress_sets2 as S
INF = float("inf")
D, ref, bad = collections.defaultdict(dict), {}, []
for f in sorted(glob.glob(os.path.join(HERE, "out", "*.jsonl"))):
    for line in open(f):
        r = json.loads(line); c = (r["problem"], r["lam"], r["b"])
        if f.endswith("harsh_0of3.jsonl") and c[:2] == ("sx_w_scales", "ill"): continue       # run against an invalid reference value, made again (ref_newton.py)
        if "error" in r: bad.append((c, r["what"], r["arg"], r["error"])); continue
        if r["what"] == "ref": ref[c[:2]] = r
        elif r["what"] == "ct":                              # a run made again with a longer limit on the seconds replaces the cut one
            h, q = D[c].setdefault("ct%g" % r["arg"][0], {}), r["run"]
            if q["seed"] not in h or q["updates"] > h[q["seed"]]["updates"]: h[q["seed"]] = q
        elif r["what"] == "adam" and "adam" in D[c] and r["arg"] != "wide grid" and D[c]["adam"]["arg"] == "wide grid": pass
        else: D[c][r["what"]] = r


def med(v): return float(np.median(v)) if len(v) else float("nan")
def s(x, f="%.1f"): return "-" if x != x else "miss" if np.isinf(x) else f % x
def reach(rs, t): return sum(r["to"][t] is not None for r in rs)


class Cell:
    def __init__(self, c):
        self.c, q = c, D[c]
        r = ref.get(c[:2]) or ref.get((c[0], "main")) or ref.get((c[0], "ill"), {})
        self.n, self.d, self.K = r.get("n", 0), r.get("d", 0), r.get("K", 1)
        self.ct = {k: [q[k][i] for i in sorted(q[k])] for k in ("ct1", "ct0.5", "ct2") if k in q}
        self.first = {w: q[w] for w in ("adam", "saga") if w in q}
        l = q.get("lbfgs") or D.get((c[0], c[1], 128), {}).get("lbfgs")
        self.lb = l["runs"] if l else []

    def get(self, m, t, what):
        """median over seeds; what: count (gradient + matrix passes), grads, arith, sec"""
        if m == "lbfgs": rs = self.lb
        elif m.startswith("ct"): rs = self.ct.get(m, [])
        else: rs = self.first[m]["runs" + t] if m in self.first else []
        def val(r):
            p = r["to"][t]
            if not p: return INF
            return {"count": p[0] + p[2], "grads": p[0], "arith": p[0] + p[2] * self.d / self.K, "sec": p[1]}[what]
        v = [val(r) for r in rs]
        return (min(v) if v else float("nan")) if m == "lbfgs" else med(v)

    def seeds(self, m, t):
        rs = self.ct.get(m, []) if m.startswith("ct") else self.first[m]["runs" + t] if m in self.first else []
        return f"{reach(rs, t)}/{len(rs)}" if rs else "-"


def cells(b):
    o = list(S.SETS)
    return [Cell(c) for c in sorted((c for c in D if c[2] == b and "ct1" in D[c]), key=lambda c: (c[1] != "main", o.index(c[0])))]


def main():
    b = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    C = cells(b); G = lambda c, m, w="count", f="%.1f": f"{s(c.get(m, '1e-3', w), f)} / {s(c.get(m, '1e-6', w), f)}"
    print("| problem | lam | n | d | K | D | ct seeds at 1e-6 (kappa 1; 1/2; 2) | ct counted passes 1e-3 / 1e-6 | gradient passes alone | arith | kappa 1/2; 2: counted, 1e-6 | Adam (seeds at 1e-3; 1e-6) | SAGA (seeds) | L-BFGS | seconds to 1e-3 / 1e-6: ct | Adam | SAGA | L-BFGS |")
    print("|" + "---|" * 18)
    for c in C:
        print(f"| {c.c[0][3:]} | {c.c[1]} | {c.n} | {c.d} | {c.K} | {(c.K-1)*c.d} | {c.seeds('ct1','1e-6')}; {c.seeds('ct0.5','1e-6')}; {c.seeds('ct2','1e-6')} | {G(c,'ct1')} | {G(c,'ct1','grads')} | {G(c,'ct1','arith','%.0f')} | "
              f"{s(c.get('ct0.5','1e-6','count'))}; {s(c.get('ct2','1e-6','count'))} | {G(c,'adam')} ({c.seeds('adam','1e-3')}; {c.seeds('adam','1e-6')}) | {G(c,'saga')} ({c.seeds('saga','1e-6')}) | {G(c,'lbfgs')} | "
              + " | ".join(G(c, m, "sec", "%.2g") for m in ("ct1", "adam", "saga", "lbfgs")) + " |")
    print("\nRegimes:"); [print(f"  {c.c[0][3:]}: {S.SETS[c.c[0]][2]}") for c in C if c.c[1] == "main"]
    print("\nCOMPARISONS (cells = problem x lam;", len(C), "cells). ct_adam10 with kappa = 1 against each method: fewer / equal / more, missing for both")
    for t in ("1e-3", "1e-6"):
        for w in ("count", "grads", "arith", "sec"):
            for m in ("adam", "saga", "lbfgs"):
                P = [(c, c.get("ct1", t, w), c.get(m, t, "sec" if w == "sec" else "grads")) for c in C]; P = [p for p in P if p[1] == p[1] and p[2] == p[2]]
                win = [p for p in P if p[1] < p[2]]; lose = [p for p in P if p[1] > p[2]]; both = [p for p in P if np.isfinite(p[1]) and np.isfinite(p[2])]
                gm = np.exp(np.mean([np.log(p[2] / p[1]) for p in both])) if both else float("nan")
                miss = sum(np.isinf(p[2]) for p in P)
                print(f"  {t} {w:5s} vs {m:5s}: {len(win)} / {len(P)-len(win)-len(lose)} / {len(lose)}; {m} misses on {miss}; geometric mean of ({m} / ct) where both arrive ({len(both)} cells) {gm:.2f}"
                      + ("; lost: " + ", ".join(f"{p[0].c[0][3:]}-{p[0].c[1]} {p[1]:.3g} vs {p[2]:.3g}" for p in lose) if w in ("count", "grads") or len(lose) < 13 else ""))
    print("\nruns of ct_adam10 that miss 1e-6: problem lam kappa: seed, status, last gap, best gap, passes, updates, seconds")
    for c in C:
        for k, rs in c.ct.items():
            m = [x for x in rs if not x["to"]["1e-6"]]
            if m: print("  ", *c.c[:2], k, "; ".join(f"{x['seed']} {x['status']} {x['last']:.1e} {x['best']:.1e} {x['passes']:.0f}p {x['updates']}u {x['seconds']:.0f}s" for x in m))
    print("\nct_adam10, largest over the cells: gap rises above 1 in a run:", [(c.c[:2], k, round(max(p[1] for r in rs for p in r["points"][1:]), 2)) for c in C for k, rs in c.ct.items() if max(p[1] for r in rs for p in r["points"][1:]) > 1])
    E = [(c.c[0][3:], c.c[1], t, c.first["adam"]["cfg" + t], c.first["adam"]["arg"]) for c in C if "adam" in c.first for t in ("1e-3",) ]
    edge = lambda e: e[3]["lr"] in ((1e-3, 3.0) if e[4] else (1e-3, 1.0)) or e[3]["q"] in ((0.45,) if e[4] else (0.6, 0.97))
    print("\nAdam, selection for 1e-3 at an edge of its grid:", [e for e in E if edge(e)])
    print("targets not reportable:", [(k, v["reportable_targets"], v["cert_relative"]) for k, v in ref.items() if 1e-6 not in v["reportable_targets"]])
    print("errors:", [e for e in bad])


if __name__ == "__main__":
    main()
