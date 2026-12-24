"""Summary table of the step-form ablation (tuning seeds 0 and 1): per dataset and family of configurations, the best
score of its grid: mean over the two seeds of passes + matrix passes to 1e-6 when both reach, "-" otherwise.
  python3 work/summary.py [tag]     (reads work/abl/<dataset><tag>.jsonl only)"""
import json, os, sys
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = ["mushrooms", "phishing", "codrna", "ijcnn1", "w8a", "seismic", "connect4", "protein", "shuttle", "sensorless"]
tag = sys.argv[1] if len(sys.argv) > 1 else ""
if tag == "_m3":
    FAM = [("clip (= mf_merge3)", ["m3clip"]), ("norm, rule beta1", ["m3norm"]), ("polar_sig, rule beta1", ["m3k"]),
           ("polar_sig, beta1 0.9", ["m3b9"]), ("rule + floor 0.02", ["m3fl2"]), ("rule + floor 0.05", ["m3fl5"]),
           ("0.9 + floor 0.02", ["m3fl2b9"])]
else:
    FAM = [("linear p=1", ["lin", "lin_lo"]), ("clip p=1", ["clip", "clip_lo"]), ("clip p=psi", ["psi_clip", "psi_clip_lo"]),
           ("clip p=psi kron", ["kron_psi_clip"]),
           ("ratio", ["ratio", "psi_ratio"]), ("norm p=1 b1=.9", ["norm_sig", "norm_sig_x"]),
           ("norm p=1 b1=0", ["norm_sig_b0", "norm_sig_b0_x", "1_norm_b0_w"]),
           ("norm p=psi b1=0", ["psi_norm_b0", "p_norm_b0_w"]), ("norm, norm of V", ["norm_nu", "norm_nu_lo"]),
           ("polar", ["polar", "polar_lo", "psi_polar", "half_polar"]),
           ("polar kron", ["kron_polar", "kron_polar_lo", "kron_psi_polar", "kron_psi_polar_lo", "kron_half_polar", "kron_half_polar_lo"]),
           ("norm kron p=psi", ["kron_psi_norm", "kp_norm_b0"]),
           ("polar_sig kron2 b1=0", ["f_b0"]), ("b1=.5", ["f_b5"]), ("b1=.7", ["f_b7"]), ("b1=.9", ["f_b9"]),
           ("sign-adapted", ["hyper", "psi_hyper", "hyperlin"])]
print("| dataset | " + " | ".join(f for f, _ in FAM) + " |")
print("|---|" + "---|" * len(FAM))
for ds in DS:
    path = os.path.join(ROOT, "work", "abl", ds + tag + ".jsonl")
    runs = defaultdict(dict)
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            runs[(r["group"], json.dumps(r["cfg"], sort_keys=True))][r["seed"]] = r["total"]
    cells = []
    for f, groups in FAM:
        best, seen = None, False
        for (g, c), by in runs.items():
            if g in groups:
                seen = True
                if len(by) == 2 and None not in by.values():
                    v = sum(by.values()) / 2
                    best = v if best is None or v < best else best
        cells.append("n.r." if not seen else ("-" if best is None else f"{best:.1f}"))
    print(f"| {ds} | " + " | ".join(cells) + " |")
