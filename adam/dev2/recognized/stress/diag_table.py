import json, glob, collections, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); A = {}
for f in sorted(glob.glob(H + '/out/diag*.json')):
    for l in open(f):
        r = json.loads(l); k = (r['problem'], r['lam'], r['arm']); A.setdefault(k, {}); o = A[k].get(r['seed'])
        if not o or r['points'][-1][3] >= o['points'][-1][3]: A[k][r['seed']] = r
print("| problem | lam | constant changed | seeds at 1e-6 | diverged | cut by the limit on seconds | gradient passes to 1e-6, runs that arrive | matrix passes | last gaps of the others |"); print("|" + "---|" * 9)
for k in sorted(A):
    R = list(A[k].values()); ok = [r for r in R if r['status'].startswith('stopped')]; no = [r for r in R if r not in ok]
    print(f"| {k[0][3:]} | {k[1]} | {k[2]} | {len(ok)}/{len(R)} | {sum('div' in r['status'] for r in R)} | {sum('cap' in r['status'] for r in R)} | " + (f"{min(r['points'][-1][0] for r in ok):.0f} to {max(r['points'][-1][0] for r in ok):.0f}" if ok else "-") + " | " + (f"{np.median([r['matrix'] for r in ok]):.0f}" if ok else "-") + " | " + ", ".join("%.0e" % r['points'][-1][1] for r in no) + " |")
