"""Per dataset: the statistics from which adam_curv_psi sets its rules (psi, exponent, importance share, shape, rows).
Usage (root of the private copy): bash adam/tools/calc.sh -t 5 python3 work/facts.py dataset [dataset ...]"""
import os, sys
for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(here, "..", "adam", "bench")))
sys.path.insert(0, os.path.join(sys.path[0], "methods"))
import core
for ds in sys.argv[1:]:
    prob = core.load_problem(ds)
    n, d, K, b = prob.n, prob.d, prob.K, prob.b
    r2 = prob.feature_stats()[0]
    m1, m2 = float(r2.mean()), float((r2 * r2).mean())
    psi = 1.0 - m1 * m1 / m2
    D = (K - 1) * d
    shape = "full" if D <= 512 else "kron"
    s = int(min(n, max(1024, round(8.0 * (D if shape == "full" else d)))))
    grams = K * (K - 1) // 2 if shape == "full" else 1
    print(f"{ds:<10s} n {n:6d} d {d:4d} K {K:2d} lam {prob.lam:.3e} psi {psi:.3f} exponent {1 - psi / 2:.3f} "
          f"b_imp {int(round(b * 0.5 * psi)):3d} shape {shape} (K-1)d {D:5d} rows {s:5d} Grams/refresh {grams:2d} "
          f"matrix passes/refresh {grams * s / n:.3f} burn-in {min(32, n // (4 * b))} updates/pass {n / b:.0f} "
          f"default lr {0.03 * 2 ** psi:.4f}")
