"""One run per value, seed 0, 100 passes without stopping: zm_adopt_clip at lr_0 = lr_adam * {1/16, 1/4, 1, 4, 16}."""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2 as c  # noqa: E402
import floors  # noqa: E402


def one(job):
    ds, lr = job
    prob = c.core.load_problem(ds)
    prob.b = 128
    mod = c.load("zm_adopt_clip")
    rec = c.core.Recorder(prob, budget=100, stop_gap=0.0)
    with np.errstate(all="ignore"):
        mod.run(prob, {"lr": lr}, 0, rec)
    rec.finish()
    hit = [p[0] for p in rec.points if p[2] <= 1e-3]
    return job, rec.points[-1][0], rec.points[-1][2], (hit[0] if hit else None)


if __name__ == "__main__":
    jobs = [(ds, floors.LR_ADAM[ds] * f) for ds in sys.argv[1].split(",") for f in floors.FACT]
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:
        for job, ps, last, p3 in ex.map(one, jobs):
            print(f"CLIP {job[0]:<10} lr {job[1]:.4g}: gap at {ps:.1f} passes {last:.3e}, passes to 1e-3 {p3}", flush=True)
