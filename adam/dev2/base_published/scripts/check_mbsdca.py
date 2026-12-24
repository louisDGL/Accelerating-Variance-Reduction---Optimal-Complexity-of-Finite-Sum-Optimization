"""Check of bp_mbsdca (lineage base_published): estimate of n sigma^2 and beta_ESO with its charge, then runs on the
default track (cfg None: beta_ESO charged) and at fixed beta values, seed 0, main track, passes to 1e-6."""
import json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adam", "bench"))
import core, run  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "adam", "bench", "methods"))
import _bp_mbsdca  # noqa: E402


def one(job):
    ds, cfg = job
    prob = core.load_problem(ds, os.environ.get("LAM", "main"), "scaled")
    prob.b = 128
    out = {"ds": ds, "cfg": cfg}
    if cfg == "est":
        prob.grads = 0
        ns2 = _bp_mbsdca.nsigma2_estimate(prob)
        out.update({"nsigma2_est": ns2, "charged_passes": prob.grads / prob.n,
                    "beta_eso": 1.0 + 127 * (ns2 - 1.0) / max(1, prob.n - 1)})
        return out
    mod = run.load_method("bp_mbsdca")
    r = run.execute(prob, mod, None if cfg == "default" else cfg, 0, budget=100, stop_gap=1e-9)
    pts = r["points"]
    hit = next((p for p in pts if p[2] <= 1e-6), None)
    out.update({"status": r["status"], "hit6": hit, "final": pts[-1], "beta": _bp_mbsdca.LAST.get("beta"),
                "fallbacks": _bp_mbsdca.LAST.get("fallbacks"), "cfg_used": r["cfg"]})
    return out


if __name__ == "__main__":
    dss = sys.argv[1].split(",")
    cfgs = ["est", "default", {"beta": 1.5}, {"beta": 2.0}]
    jobs = [(d, c) for d in dss for c in cfgs]
    with Pool(min(len(jobs), len(os.sched_getaffinity(0)))) as pool:
        for o in pool.imap_unordered(one, jobs):
            print(json.dumps(o), flush=True)
