"""Phase A, two complements for 2 x 3 noise with i.i.d. entries Exp(1) - 1 (exact Gamma batch means, nested pairs).

(1) Noise of the step. At G = 0 (the stationary point), second moment E|O|_F^2 and covariance trace
    E|O - E O|_F^2 of the directions Muon(b), Muon(2b), R1, R2: what the correction costs in step noise.
    The asymptotic variance of a stochastic approximation is proportional to (covariance of the step) / slope^2;
    the slope of the corrected field is that of Muon(b), sqrt(2) times smaller than that of Muon(2b).
(2) Sign of the corrected field away from its zero. For G = (r / sqrt(b)) U with U of unit Frobenius norm (the two
    all-ones directions and random ones), the radial component <field(G), U>: positive means that a step moves G
    towards 0. Reported: the minimum over the directions, for each b and r, for the corrected field and for Muon(2b).

Usage: python3 phaseA_extra.py     Output: results/bias_law/two_batch/phaseA_extra.json
"""
import json
import os
import time

import numpy as np

from tb_lib import ROOT, SQ2, polar2

OUT = os.path.join(ROOT, "results", "bias_law", "two_batch")
K, D = 2, 3


def pair(rng, b, S):
    N1 = rng.gamma(b, 1.0, size=(S, K, D)) / b - 1.0
    N2 = rng.gamma(b, 1.0, size=(S, K, D)) / b - 1.0
    return N1, N2


def main():
    t0 = time.time()
    res = {"size": "2x3", "noise": "i.i.d. entries Exp(1) - 1, exact batch means, nested pairs", "step_noise": [],
           "radial": []}
    # (1) step noise at G = 0
    S = 1_000_000
    for b in (2, 8, 32):
        rng = np.random.default_rng([20261209, 11, b])
        N1, N2 = pair(rng, b, S)
        P1, P2, Pm = polar2(N1), polar2(N2), polar2(0.5 * (N1 + N2))
        dirs = {"muon_b": P1, "muon_2b": Pm, "R1": SQ2 * Pm - P1, "R2": SQ2 * Pm - 0.5 * (P1 + P2)}
        row = {"b": b, "S": S}
        for k, O in dirs.items():
            second = float((O * O).sum((1, 2)).mean())
            mean = O.mean(0)
            row[k] = {"second_moment": second, "cov_trace": second - float((mean * mean).sum()),
                      "max_op_norm": float(np.linalg.svd(O[:20000], compute_uv=False)[:, 0].max())}
        # variance of the limit per unit step, relative to Muon(2b): cov / slope^2, slopes sqrt(b) J and sqrt(2b) J
        ref = row["muon_2b"]["cov_trace"] / 2.0
        for k in ("muon_b", "R1", "R2"):
            row[k]["asymptotic_variance_over_muon_2b"] = row[k]["cov_trace"] / 1.0 / ref
        row["muon_2b"]["asymptotic_variance_over_muon_2b"] = 1.0
        res["step_noise"].append(row)
        print(f"b={b:2d}: " + "  ".join(f"{k}: E|O|^2={row[k]['second_moment']:.3f} cov={row[k]['cov_trace']:.3f} "
              f"var/var(Muon 2b)={row[k]['asymptotic_variance_over_muon_2b']:.2f}" for k in dirs), flush=True)
    # (2) radial component of the fields
    S = 400_000
    rng_dir = np.random.default_rng([20261209, 12])
    U = [np.ones((K, D)) / np.sqrt(K * D), -np.ones((K, D)) / np.sqrt(K * D)]
    for _ in range(22):
        M = rng_dir.standard_normal((K, D))
        U.append(M / np.linalg.norm(M))
    for b in (1, 4, 16):
        rng = np.random.default_rng([20261209, 13, b])
        N1, N2 = pair(rng, b, S)
        Nm = 0.5 * (N1 + N2)
        for r in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            rad_c, rad_m = [], []
            for u in U:
                G = (r / np.sqrt(b)) * u
                Pm = polar2(G + Nm).mean(0)
                Pb = 0.5 * (polar2(G + N1).mean(0) + polar2(G + N2).mean(0))
                rad_c.append(float(((SQ2 * Pm - Pb) * u).sum()))
                rad_m.append(float((Pm * u).sum()))
            row = {"b": b, "r": r, "S": S, "directions": len(U), "corrected_min": min(rad_c), "corrected_max": max(rad_c),
                   "muon_2b_min": min(rad_m), "muon_2b_max": max(rad_m), "mc_se": float(2.5 / np.sqrt(S))}
            res["radial"].append(row)
            print(f"b={b:2d} r={r:5.2f}: corrected radial in [{min(rad_c):+.4f}, {max(rad_c):+.4f}]   "
                  f"Muon(2b) in [{min(rad_m):+.4f}, {max(rad_m):+.4f}]", flush=True)
    res["seconds"] = time.time() - t0
    with open(os.path.join(OUT, "phaseA_extra.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"written phaseA_extra.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
