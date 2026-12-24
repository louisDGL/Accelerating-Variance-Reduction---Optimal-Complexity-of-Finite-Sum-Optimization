"""Design runs of the lineage freecurv (seeds below 10 only). Usage (on the cluster, from the root of the copy):
  python3 work/explore.py SPECFILE [--passes 40] [--seeds 0,1]
SPECFILE: one job per line, "dataset method {json cfg}" (cfg "default" allowed). Prints one line per run:
passes to 1e-3 / 1e-6 (+ matrix passes at that checkpoint), final gap, passes, loop seconds."""
import json
import os
import sys
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "adam", "bench"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import core  # noqa: E402
import run as R  # noqa: E402

ARGS = sys.argv[1:]
PASSES = float(ARGS[ARGS.index("--passes") + 1]) if "--passes" in ARGS else 40.0
SEEDS = [int(s) for s in (ARGS[ARGS.index("--seeds") + 1] if "--seeds" in ARGS else "0,1").split(",")]
STOP = float(ARGS[ARGS.index("--stop") + 1]) if "--stop" in ARGS else 1e-6
LAM = ARGS[ARGS.index("--lam") + 1] if "--lam" in ARGS else "main"


def work(job):
    ds, method, cfg, seed, tag = job
    try:
        prob = core.load_problem(ds, lam=LAM)
        prob.b = 128
        mod = R.load_method(method)
        r = R.execute(prob, mod, cfg, seed, budget=PASSES, stop_gap=STOP)
        pts = r["_rec"].points

        def to(t):
            for p in pts:
                if p[2] <= t:
                    return p[0], p[3]
            return None, None
        p3, _ = to(1e-3)
        p6, m6 = to(1e-6)
        extra = ""
        try:
            import importlib
            eng = sys.modules.get("_fc_sec")
            if eng is not None and eng.LAST:
                extra = " " + json.dumps({k: v for k, v in eng.LAST.items() if k in ("jumps", "fast", "undone", "ksec")})
        except Exception:
            pass
        st = "DIV" if r["status"].startswith("div") else ""
        return (tag, f"s{seed}: 1e-3 {'-' if p3 is None else '%.1f' % p3:>4} 1e-6 "
                f"{'-' if p6 is None else ('%.1f' % p6 if not m6 else '%.1f+%.1f' % (p6, m6)):>5} "
                f"fin {pts[-1][2]:.1e}@{pts[-1][0]:.0f} {float(r['seconds']):.1f}s {st}{extra}")
    except Exception as e:  # a bug must be seen, not hidden
        return (tag, f"s{seed}: ERROR {type(e).__name__}: {e}")


if __name__ == "__main__":
    jobs = []
    for k, line in enumerate(open(ARGS[0])):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        ds, method, cfg = line.split(None, 2)
        cfg = None if cfg == "default" else json.loads(cfg)
        for s in SEEDS:
            jobs.append((ds, method, cfg, s, (k, s)))
    heads = {}
    for ds, method, cfg, s, tag in jobs:
        c = json.dumps(cfg) if cfg is not None else "default"
        for junk in ('"cmax": 30.0, ', '"start": 2.0, ', '"start": 2.0', '"mem": 6, ', '"reg": 0.001, '):
            c = c.replace(junk, "")
        heads[tag[0]] = f"{ds:<10} {method:<12} {c}"
    with Pool(len(os.sched_getaffinity(0))) as pool:
        out = {}
        for tag, text in pool.imap_unordered(work, jobs):
            out.setdefault(tag[0], {})[tag[1]] = text
            if len(out[tag[0]]) == len(SEEDS):
                print(heads[tag[0]] + " | " + " | ".join(out[tag[0]][s] for s in SEEDS), flush=True)
