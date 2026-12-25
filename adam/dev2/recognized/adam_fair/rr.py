"""Effect of the order of the rows and of AMSGrad: median over the ten reporting seeds of the smallest recorded gap within 100 passes, and seeds reaching 1e-6."""
import json, os, statistics as st, sys
lam = sys.argv[1]; ms = "adam_exp adam_exp_rr adam_cos adam_cos_rr adam_inv amsgrad_exp".split()
print("| dataset | " + " | ".join(ms) + " |\n|" + "---|" * (len(ms) + 1))
for d in "mushrooms phishing codrna shuttle ijcnn1 protein w8a seismic connect4 sensorless rcv1 realsim mnist".split():
    row = [d]
    for m in ms:
        f = f"adam/results/bench/scaled/{lam}/{d}/{m}.json"
        if not os.path.exists(f): row.append("nm"); continue
        j = json.load(open(f))["tuned"]; s = j["summary"]["1e-06"]
        row.append(f"{st.median(min(q[2] for q in r['points']) for r in j['runs']):.1e} ({s['reached']}/10" + (f", {s['passes_median']:.3g} passes" if s["passes_median"] else "") + ")")
    print("| " + " | ".join(row) + " |")
