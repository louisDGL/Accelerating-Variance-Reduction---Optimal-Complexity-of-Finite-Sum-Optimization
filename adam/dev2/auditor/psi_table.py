"""psi = 1 - (mean |x|^2)^2 / mean |x|^4 of the row norms, the exponent p = 1 - psi/2 of adam_curv_psi, the shape
its rule selects and the number of importance draws, per dataset (auditor, 23 Dec 2026: an independent print of the
table of paper/adam/notes/v2_design_adam_curv.md, Section 5). Uses prob.feature_stats only.

  python3 adam/tools/cluster.py run -c 4 -t 9 -n auditor-q -- python3 <this file> [--datasets a,b]
"""
import argparse
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.join(os.getcwd(), "adam", "bench"))
import core  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", default="codrna,phishing,mnist,protein,ijcnn1,connect4,seismic,mushrooms,shuttle,w8a,"
                                      "sensorless")
args = ap.parse_args()
print("dataset n d K psi p=1-psi/2 (K-1)d shape b_imp")
for ds in args.datasets.split(","):
    prob = core.load_problem(ds, "main", "scaled", need_ref=False)
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2
    D = (prob.K - 1) * prob.d
    print(f"{ds} {prob.n} {prob.d} {prob.K} {psi:.4f} {1 - psi / 2:.4f} {D} {'full' if D <= 512 else 'kron'} "
          f"{int(round(128 * 0.5 * psi))}", flush=True)
