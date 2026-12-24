"""Frozen sn_table3 on subsamples never used for its design: 4,000 rows of ANOTHER permutation (seed 54321) of the counted
datasets. Every method: rate (or box point) of smallest mean fine figure on seeds 0,1, then seeds 2 to 7. python3 work/fresh_sub.py name,name"""
import sys, json, os, numpy as np
sys.path.insert(0, "work"); import scr, run, core
from collections import defaultdict
from multiprocessing import Pool
from hold import best
M = 4000; METH = ["sn_table3", "acc_ms_gate", "am_fisher4", "pol_mf3_fl", "bp_ssn_bns_c20", "newton_exact"]
if __name__ == "__main__":
    for name in sys.argv[1].split(","):
        q = core.load_problem(name, need_ref=False); X, y = q._X, q._y
        idx = np.random.default_rng(54321).permutation(len(y))[:M]
        A = np.array(X[idx]); rms = np.sqrt((A * A).mean(axis=0)); A = np.ascontiguousarray(A[:, rms > 0] / rms[rms > 0])
        pr = core.Problem(f"{name}{M}b", A, np.unique(y[idx], return_inverse=True)[1], 1.0 / M)
        r = core.reference(pr, max_seconds=200, log=lambda *a: None); pr.set_reference(r["fref"], r["cert"])
        k = f"{name}{M}b"; scr.PR.clear(); scr.PR[k] = pr
        with Pool(len(os.sched_getaffinity(0))) as p:          # forked: the workers inherit the problem
            pts = {}
            T = [(k, m, c, s, 1e-6) for m in METH for sp in [run.load_method(m).SPEC] for c in (scr.grid(sp, pr, 8) if sp["hypers"] else [{}]) for s in (0, 1)]
            R = defaultdict(list)
            for x in p.imap(scr.work, T, chunksize=1): R[x[1]].append(x)
            pts = {m: json.loads(best(v)) for m, v in R.items()}
            T = [(k, m, c, s, 1e-6) for m, c in pts.items() for s in range(2, 8)]
            out = defaultdict(list)
            for x in p.imap(scr.work, T, chunksize=1): out[x[1]].append(x)
            for x in p.imap(scr.work, [(k, "sn_table3", {"lr": 0.25}, s, 1e-6) for s in range(2, 8)], chunksize=1): out["sn_table3 default"].append(x)
        print("##", k, "cert %.0e" % r["cert"], " | ".join(f"{m} {np.median([z[5] for z in v]):.2f} [{min(z[5] for z in v):.1f}, {max(z[5] for z in v):.1f}] {sum(np.isfinite(z[5]) for z in v)}/6" for m, v in sorted(out.items(), key=lambda z: np.median([w[5] for w in z[1]]))), flush=True)
