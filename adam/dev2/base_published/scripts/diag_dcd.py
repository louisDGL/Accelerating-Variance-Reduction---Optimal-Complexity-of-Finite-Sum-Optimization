"""Diagnostics of bp_dcd_lr (lineage base_published): one run per (dataset, seed), prints the checkpoints and the
engine's LAST record (epochs, inner Newton steps, eps' schedule, margin fallbacks)."""
import json, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adam", "bench"))
import core, run  # noqa: E402
STOP = float(sys.argv[4]) if len(sys.argv) > 4 else 1e-9
CFG = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}


def one(job):
    ds, seed, meth = job
    prob = core.load_problem(ds, os.environ.get("LAM", "main"), "scaled")
    prob.b = 128
    mod = run.load_method(meth)
    eng = sys.modules.get("_bp_dcd")
    t0 = time.time()
    r = run.execute(prob, mod, CFG, seed, budget=100, stop_gap=STOP)
    pts = r["points"]
    engm = {"bp_dcd_me": "_bp_dcd_me", "bp_dcd_lr": "_bp_dcd", "bp_dss_ncg": "_bp_dss", "bp_tron": "_bp_tron", "bp_msdca_dev": "_bp_msdca"}.get(meth, "_none")
    last = dict(sys.modules[engm].LAST) if engm in sys.modules else {}
    hit6 = next((p for p in pts if p[2] <= 1e-6), None)
    return {"ds": ds, "seed": seed, "wall": round(time.time() - t0, 1), "hit6": hit6,
            "pts": [[round(p[0], 2), p[2]] for p in pts if p[0] in (1.5, 2, 3, 4, 5, 6, 8) or abs(p[0] - round(p[0])) < 1e-3 and int(round(p[0])) % 5 == 0],
            "last": {k: (v[:60] if isinstance(v, list) else v) for k, v in last.items()}}


if __name__ == "__main__":
    dss = sys.argv[1].split(","); seeds = [int(s) for s in sys.argv[2].split(",")]
    meth = sys.argv[3] if len(sys.argv) > 3 else "bp_dcd_lr"
    jobs = [(d, s, meth) for d in dss for s in seeds]
    with Pool(min(len(jobs), len(os.sched_getaffinity(0)))) as pool:
        for out in pool.imap_unordered(one, jobs):
            print(json.dumps(out), flush=True)
