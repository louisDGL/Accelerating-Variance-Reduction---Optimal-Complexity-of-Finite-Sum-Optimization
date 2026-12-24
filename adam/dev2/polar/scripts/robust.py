"""Robustness probe (development): the configuration that a grid of work/abl.py selects at 1e-6 on the tuning seeds
0 and 1, run on eight seeds used for nothing else (2 to 9) down to 1e-9 with a budget of 60 passes.
  python3 work/robust.py <dataset> <method> <tag> <variant> [<variant> ...]
variant = <group>[+key=value...]: the best configuration of <group> in work/abl/<dataset><tag>.jsonl, with the extra
cfg overrides. Prints per variant: seeds reaching 1e-6 and 1e-9 of 8, medians of passes + matrix passes (inf for a
seed that does not reach). Pool sized by the affinity."""
import json, math, os, sys, multiprocessing as mp
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
import core, run as runmod
G = {}

def best_cfg(ds, tag, group):
    runs = defaultdict(dict)
    for line in open(os.path.join(ROOT, "work", "abl", ds + tag + ".jsonl")):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r["group"] == group:
            runs[json.dumps(r["cfg"], sort_keys=True)][r["seed"]] = r["total"]
    ok = [(sum(v.values()) / 2, k) for k, v in runs.items() if len(v) == 2 and None not in v.values()]
    return json.loads(min(ok)[1]) if ok else None

def work(task):
    name, cfg, seed = task
    r = runmod.execute(G["prob"], runmod.load_method(G["method"]), cfg, seed, budget=60, stop_gap=1e-9, stall=False)
    out = {}
    for tgt in (1e-6, 1e-9):
        out[tgt] = next((p[0] + p[3] for p in r["points"] if isinstance(p[2], (int, float)) and p[2] <= tgt), math.inf)
    return name, seed, out, float(r["points"][-1][2]) if isinstance(r["points"][-1][2], (int, float)) else math.inf

def main():
    ds, method, tag = sys.argv[1:4]
    prob = core.load_problem(ds, "main", "scaled"); prob.b = 128
    G["prob"], G["method"] = prob, method
    tasks, cfgs = [], {}
    for var in sys.argv[4:]:
        parts = var.split("+")
        cfg = best_cfg(ds, tag, parts[0])
        if cfg is None:
            print(f"{ds} {var}: no configuration of the grid reaches on both tuning seeds"); continue
        for kv in parts[1:]:
            k, v = kv.split("=")
            cfg[k] = float(v)
        cfgs[var] = cfg
        tasks += [(var, cfg, s) for s in range(2, 10)]
    res = defaultdict(list)
    with mp.get_context("fork").Pool(len(os.sched_getaffinity(0))) as pool:
        for name, seed, out, fg in pool.imap_unordered(work, tasks, chunksize=1):
            res[name].append((seed, out, fg))
    for var, rows in res.items():
        line = f"{ds:10s} {var:34s}"
        for tgt in (1e-6, 1e-9):
            v = sorted(o[tgt] for _, o, _ in rows)
            med = 0.5 * (v[3] + v[4])
            line += f" | {tgt:g}: {sum(math.isfinite(x) for x in v)}/8, median {med:.4g}, max {v[-1]:.4g}"
        line += f" | worst final gap {max(fg for _, _, fg in rows):.2g} | {cfgs[var]}"
        print(line, flush=True)

if __name__ == "__main__":
    main()
