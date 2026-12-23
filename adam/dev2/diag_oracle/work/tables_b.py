"""Markdown tables of diagnosis (b) and (d) from work/metrics/<dataset>.json (written by oracle_lib.py)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DS = sys.argv[1].split(",") if len(sys.argv) > 1 else [
    "protein", "w8a", "sensorless", "shuttle", "seismic", "phishing", "codrna", "ijcnn1", "connect4", "mushrooms"]
ORDER = ["eye", "adam_sqrt", "adam_v", "hdiag", "cov32", "covfull", "kron", "h0", "href", "lr32d", "lr64d", "lr32rho"]


def g(x):
    return f"{x:.3g}"


print("| dataset | quantity | " + " | ".join(ORDER) + " |")
print("|---|---|" + "---|" * len(ORDER))
for ds in DS:
    f = os.path.join(HERE, "metrics", ds + ".json")
    if not os.path.exists(f):
        continue
    info = json.load(open(f))
    m = info["metrics"]
    rows = [("kappa", lambda r: g(r["kappa"])),
            ("GD iters to 1e-6", lambda r: str(r.get("gd_iters_1e-06", "-"))),
            ("L_i max/median", lambda r: g(r["Li_max_over_median"])),
            ("L_i mean/median", lambda r: g(r["Li_mean_over_median"])),
            ("L_max (L = 1)", lambda r: g(r["Li_max"])),
            ("(b kappa + kappa_max)/n", lambda r: g(r["proxy_(b*kappa+kappa_max)/n"]))]
    for lab, fn in rows:
        print(f"| {ds} | {lab} | " + " | ".join(fn(m[k]) if k in m else "-" for k in ORDER) + " |")
print()
print("| dataset | n | d | K | lam | min class freq | p_max > 0.99 | mean tr C_i / tr C(0) | lambda_min(H_ref)/lam | "
      "lambda_max H(0) / lambda_max H_ref | features < 1 % non-zero | |W_ref|_F |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for ds in DS:
    f = os.path.join(HERE, "metrics", ds + ".json")
    if not os.path.exists(f):
        continue
    i = json.load(open(f))
    s = i["saturation"]
    print(f"| {ds} | {i['n']} | {i['d']} | {i['K']} | {i['lam']:.2e} | {i['class_freq_min']:.2g} | "
          f"{s['frac_pmax_gt_0.99']:.2f} | {s['mean_trC_over_W0']:.3g} | {i['H_ref_eig_min_over_lam']:.3g} | "
          f"{i['H0_eig_max'] / i['H_ref_eig_max']:.3g} | {i.get('features_with_lt_1pct_nonzero', '-')} | "
          f"{i['W_ref_fro']:.3g} |")
