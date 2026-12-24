"""Seeds not used for any choice: lr (or grid point) of smallest mean fine figure on seeds 0,1 (8 points, ratio 2, or the 4 x 3
box; earlier runs base1.json, base2.json for the others, run here for sn_table2), then seeds 4 to 9 at that point.
python3 work/hold.py inst1,inst2,...   prints the median over the seeds of the fine figure (registered-grid figure; runs that reach 1e-6)."""
import sys, json, os, numpy as np
sys.path.insert(0, "work"); import scr, run
from collections import defaultdict
from multiprocessing import Pool
MINE = "sn_table2"
OTH = ["acc_ms_gate", "am_fisher4", "pol_mf3_fl", "mf_merge5", "ms_adam_one_v2", "bp_ssn_bns_c20", "sketchysaga_ssn", "newton_exact", "bp_dcd_lr"]
def best(rs):
    by = defaultdict(list)
    for r in rs: by[r[2]].append((r[5], min(r[7])))
    return min(by, key=lambda c: (np.mean([x[0] for x in by[c]]), np.mean([x[1] for x in by[c]])))
if __name__ == "__main__":
    ins = sys.argv[1].split(","); base = [r for f in ("base1", "base2") for r in json.load(open(f"work/{f}.json")) if r[0] in ins]
    with Pool(len(os.sched_getaffinity(0))) as p:
        for k in ins:
            pr = scr.getp(k); sp = run.load_method(MINE).SPEC
            mine = p.map(scr.work, [(k, MINE, c, s, 1e-6) for c in scr.grid(sp, pr, 8) for s in (0, 1)], chunksize=1)
            pts = {MINE: best(mine)}
            for m in OTH:
                rs = [r for r in base if r[0] == k and r[1] == m]
                if rs and any(np.isfinite(r[5]) for r in rs) : pts[m] = best(rs)
            scr.PR.clear()
            T = [(k, m, json.loads(c), s, 1e-6) for m, c in pts.items() for s in ((4,) if m == "newton_exact" else range(4, 10))]
            out = defaultdict(list)
            for r in p.imap(scr.work, T, chunksize=1): out[r[1]].append(r)
            T = [(k, MINE, sp["default"](pr), s, 1e-6) for s in range(4, 10)]
            for r in p.imap(scr.work, T, chunksize=1): out[MINE + " default"].append(r)
            print("##", k, " ".join(f"{m} {np.median([r[5] for r in v]):.2f} ({np.median([r[4] for r in v]):.2f}; {sum(np.isfinite(r[5]) for r in v)}/{len(v)})" +
                  (" lr=%.2g" % json.loads(v[0][2])["lr"] if m[:3] == "sn_" else "") + " |" for m, v in sorted(out.items(), key=lambda x: np.median([r[5] for r in x[1]]))), flush=True)
