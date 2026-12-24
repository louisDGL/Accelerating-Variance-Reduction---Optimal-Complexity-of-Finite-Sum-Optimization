"""Point 6: synthetic problems (random features, labels from a softmax model of three strengths) of the sizes of the brief. One process per case."""
from common import *
import json, time, resource, subprocess
core.checkpoint_grid = fine
CASES = [(3000, 3, 2, "gauss"), (3000, 4, 2, "heavy"), (245000, 3, 2, "gauss"), (245000, 4, 2, "heavy"), (25000, 10, 10, "gauss"), (25000, 10, 10, "heavy"), (2000, 500, 2, "gauss"),
         (2000, 180, 3, "binary"), (2300, 19, 7, "gauss"), (350000, 254, 2, "gauss"), (24300, 2048, 5, "gauss"), (6000, 5000, 2, "gauss")]


def case(i, s):
    n, d, K, kind = CASES[i]; t = time.time(); p = synth(n, d, K, 0, kind, scale=s); r = core.reference(p, 200 if n * d > 1e7 else 60, log=lambda *a: None); p.set_reference(r["fref"], r["cert"]); tr = time.time() - t
    m0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6; out = []
    for seed in ((20, 21, 22, 23, 24) if n * d < 1e7 else (20, 21)):
        rec = core.Recorder(p, budget=30, stop_gap=1e-7); ct_adam.run(p, {"kappa": 1.0}, seed, rec); rec.finish(); q = rec.points; h = next((x for x in q if x[2] <= 1e-6), None)
        out.append((round(h[0] + h[3], 2) if h else None, rec.elapsed / q[-1][0], rec.status if not h else "", q[-1][2], rec.memory, eng.LAST.get("shortened")))
    print(f"{n} x {d} K {p.K} {kind} signal {s}: {type(eng.feed(p, 0, rec)).__name__}; passes + matrix to 1e-6 {[o[0] for o in out]} {set(o[2] for o in out)} last gap {max(o[3] for o in out):.0e}; {np.median([o[1] for o in out]):.2f} s per pass; "
          f"declared memory {out[0][4] * 8 / 1e9:.3f} GB, data {n * d * 8 / 1e9:.3f} GB, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB (before the runs {m0:.2f}); cert/scale {r['cert'] / (p.f0 - p.fref):.0e}; reference {tr:.0f} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2: case(int(sys.argv[1]), float(sys.argv[2]))
    else:
        jobs = [(i, s) for i in range(len(CASES)) for s in (0.0, 1.0, 4.0)]; jobs.sort(key=lambda j: -CASES[j[0]][0] * CASES[j[0]][1]); run = []
        N = max(1, len(os.sched_getaffinity(0)) - 2)
        while jobs or run:
            run = [q for q in run if q.poll() is None]
            if jobs and len(run) < N: i, s = jobs.pop(0); run.append(subprocess.Popen([sys.executable, __file__, str(i), str(s)]))
            else: time.sleep(0.2)
