#!/usr/bin/env python3
"""Tests of the harness (python3 harness/tests/test_harness.py [NAME ...], or pytest): the counts, the agreement with the final test, methods that cheat, crashes, the guard, the networks."""
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("HARNESS_RESULTS", tempfile.mkdtemp(prefix="harness_"))
import engine              # noqa: E402
import checks              # noqa: E402
import judge               # noqa: E402
import lab                 # noqa: E402
import nets                # noqa: E402
import numpy as np         # noqa: E402

DENSE, SPARSE, TWO = "made:n=300,d=12,K=4,cond=1e2", "made:n=300,d=30,K=3,cond=1e2,sparse=1", "made:n=300,d=8,K=2,cond=1e2"


def method(body, head="import numpy as np\nKNOBS = {}\n"):
    """A method file with this body of run."""
    f = Path(tempfile.mkdtemp(prefix="harness_")) / "cheat.py"
    f.write_text('"""test"""\n' + head + "\n\ndef run(prob, knobs, seed, rec):\n" + "\n".join("    " + x for x in body.split("\n")) + "\n")
    return engine.Method(f)


def test_gradient_and_charges():
    for task in (DENSE, SPARSE, TWO):
        p = engine.load(task)
        o, r, n = engine.Door(p), np.random.default_rng(0), p.n
        w, v, idx, other = r.standard_normal((p.K, p.d)), r.standard_normal((p.K, p.d)), r.choice(n, 17, replace=False), r.choice(n, 9, replace=False)
        value, g = p.value_and_grad(w)
        assert np.allclose(o.grad(w), g, atol=1e-12) and p.grads == n and p.other == 0
        a, b = o.loss_grad(w)
        assert abs(a - value) < 1e-12 and np.allclose(b, g, atol=1e-12) and p.grads == 2 * n and p.other == 0
        assert abs(o.loss(w) - value) < 1e-12 and p.grads == 3 * n
        g1 = o.grad(w, idx)
        assert p.grads == 3 * n + 17 and np.allclose(o.loss_grad(w, idx)[1], g1, atol=1e-12) and p.grads == 3 * n + 34
        e = 1e-6
        assert abs((o.loss(w + e * v, idx) - o.loss(w - e * v, idx)) / (2 * e) - np.vdot(g1, v)) < 1e-6
        H = (o.grad(w + e * v, idx) - o.grad(w - e * v, idx)) / (2 * e)
        assert np.allclose(o.hvp(w, v, idx), H, atol=1e-6)
        before = p.grads, p.other
        o.residuals(w, idx)
        o.rows(idx)                                             # the rows that were just read: free
        assert (p.grads, p.other) == (before[0] + 17, before[1])
        o.rows(other)                                           # others: charged
        assert abs(p.other - before[1] - 9 / n) < 1e-12
        (R, A), = o.factors(w, idx)
        assert np.allclose(np.asarray(A.T @ R).T / 17 + p.lam * w, g1, atol=1e-12)


def test_agrees_with_the_final_test():
    """L-BFGS and default Adam cost here what the final test stored, to the digit."""
    for task in ("cc18_11", "cc18_53"):
        r = engine.run_one(engine.find("lbfgs"), engine.load(task), 10)
        for g in engine.GAPS:
            assert judge.number(engine.cost(r, g), 4) == judge.number(judge.stored(task, "lbfgs:default", g), 4), (task, g)
    task, m = "cc18_53", engine.find("adam", {"lr": 1e-3})
    p = engine.load(task)
    runs = [engine.run_one(m, p, s) for s in range(10, 20)]
    for g in engine.GAPS:
        mine, theirs = judge.middle(engine.cost(r, g) for r in runs), judge.stored(task, "adam_default", g)
        assert judge.number(mine, 3) == judge.number(theirs, 3), (g, mine, theirs)


def test_no_access_to_the_answer():
    for name in ("_X", "_y", "fref", "objective", "value_and_grad", "grads", "f0", "X_test"):
        m = method(f"w = prob.start(seed)\nx = prob.{name}\nrec(w)")
        r = engine.run_one(m, engine.load(DENSE), 0)
        assert r["status"] == "error" and "no access" in r["error"] and "line" in r["error"], (name, r)
        assert checks.scan(m) or name == "grads"
    r = engine.run_one(method("w = prob.start(seed)\nprob.grads = 0"), engine.load(DENSE), 0)
    assert r["status"] == "error"                               # nothing can be written there either
    r = engine.run_one(method("w = prob.start(seed)\nx = rec.points"), engine.load(DENSE), 0)
    assert r["status"] == "error"


GD = "w = prob.start(seed)\nfor idx in prob.batches(seed):\n    w -= 0.1 * prob.grad(w, idx)\n    if rec(w):\n        return"


def test_checks_catch_mistakes():
    good = method(GD)
    assert not checks.quick(good) and not checks.replay(good)
    unseeded = method("w = prob.start(seed)\nwhile not rec.stop:\n    idx = np.random.choice(prob.n, 32, replace=False)\n    w -= 0.1 * prob.grad(w, idx)\n    rec(w)")
    assert checks.same(unseeded)
    replays = method("w = prob.start(seed)\nkeep = []\nfor idx in prob.batches(seed, 32):\n    g = prob.grad(w, idx)\n    keep.append((prob.rows(idx), prob.labels(idx)))\n    w -= 0.1 * g\n"
                     "    X, y = keep[len(keep) // 2]\n    w -= 1e-3 * (X @ w.T).T @ X / len(y)\n    if rec(w):\n        return")
    assert checks.replay(replays)
    assert checks.scan(method("w = prob.start(seed)\nx = rec._r._p\nrec(w)"))


def test_status_of_bad_runs():
    p = engine.load(DENSE)
    assert engine.run_one(method(GD.replace("0.1", "1e4")), p, 0)["status"] in ("diverged", "complete")
    assert engine.run_one(method("w = prob.start(seed)\nrec(w)"), p, 0)["status"] == "gave up"
    t = time.time()
    r = engine.run_one(method("w = prob.start(seed)\nwhile True:\n    w = w + 0"), p, 0, limit=0.1)            # never calls the recorder
    assert r["status"] == "limit of time" and time.time() - t < 8
    r = engine.run_one(method(GD), engine.load("made:n=2000,d=12,K=4,cond=1e2"), 0, budget=1e5, limit=0.2)
    assert r["status"] == "limit of time" and len(r["points"]) > 3
    r = engine.run_one(method("w = prob.start(seed)\nu = np.ones(3)\nw += u @ np.ones(4)"), p, 0)
    assert r["status"] == "error" and "line 9" in r["error"]


def test_a_killed_process_loses_one_task_only():
    m = method("import os\nif prob.d == 12:\n    os._exit(9)\n" + GD)
    out = engine.evaluate(m, [DENSE, TWO], (0, 1), workers=2, pace=False, limit=5.0)
    assert all("killed" in r["error"] for r in out[DENSE]["runs"]) and all(r["status"] == "complete" for r in out[TWO]["runs"]) and len(out[TWO]["runs"]) == 2


def test_same_result_in_parallel():
    m = method(GD)
    a = engine.evaluate(m, [DENSE, TWO], (0, 1, 2), workers=4, pace=False)
    b = {t: [engine.run_one(m, engine.load(t), s) for s in (0, 1, 2)] for t in (DENSE, TWO)}
    for t in b:
        assert [[q[0], q[2]] for r in a[t]["runs"] for q in r["points"]] == [[q[0], q[2]] for r in b[t] for q in r["points"]]


def test_ratio_and_words():
    row = lambda a, b: {"a": a, "b": b, "problem": "x", "family": "x", "x": 0}                    # noqa: E731
    assert abs(judge.ratio([row(1, 2), row(1, 4), row(9, 9)]) - 0.5) < 1e-12
    r = judge.ratio([row(math.inf, 10), row(math.inf, 20), row(5, 10)])
    assert r.more and abs(r - 5) < 1e-9 and str(r) == ">5"
    r = judge.ratio([row(10, math.inf)])
    assert r.less and abs(r - 0.1) < 1e-12
    r = judge.ratio([row(math.inf, math.inf)])
    assert r == 1 and str(r) == "neither"


def test_sets():
    S, B = judge.sets(), judge.opponents()
    assert set(S["quick"]) <= set(S["dev"]) and not set(S["dev"]) & set(S["guard"]) and not set(S["large"]) & (set(S["dev"]) | set(S["guard"]))
    assert not {B[t]["family"] for t in S["dev"]} & {B[t]["family"] for t in S["guard"]}
    assert len({B[t]["family"] for t in S["guard"]}) == len(S["guard"]) == 20


def test_level_of_the_guard():
    assert sum(2 ** (k - 1) * lab.guard_level(k) for k in range(1, 60)) <= 0.05 * (1 + 1e-12)
    assert lab.guard_level(1) == 0.025


def test_records():
    m = method(GD)
    r = lab.measure(m, "quick", tasks=["cc18_11", "cc18_53"], seeds=(0, 1), workers=2)
    q, = [x for x in lab.records("quick", "main") if x["sha"] == m.sha]
    assert q["tasks"] == r["tasks"] and q["source"] == m.source and "raw" not in q
    s = judge.against(q, "adam", 1e-3)
    assert s["n"] == 2 and s["win"] + s["loss"] + s["tie"] == 2 and "won" in judge.words(s)
    assert engine.Method(m.path).sha == m.sha
    short = json.loads(lab.summary(q))
    assert short["tasks"] == 2 and short["against"]["adam"]["0.001"]["won"] == s["win"]
    f, = (lab.RESULTS / "quick-main").glob("*.jsonl.gz")
    before = len(list(lab.records("quick", "main")))
    f.write_bytes(f.read_bytes() + b"half a record")                                    # a job cut while it writes: the records before it stay
    assert len(list(lab.records("quick", "main"))) == before >= 1


def test_picture():
    import picture
    out = Path(tempfile.mkdtemp(prefix="harness_")) / "x.png"
    line = {0.25: 2.0, 1: 0.5, 4: 1e-3, 20: 1e-10, 100: 1e-10}
    assert picture._drawn(line) == {0.25: 1.0, 1: 0.5, 4: 1e-3, 20: 1e-9}
    picture.curves("mine", [("a", {"mine": line, "tuned Adam": {1: 0.9, 100: 0.1}}), ("b", {"mine": line})], out)
    assert out.stat().st_size > 5000


def test_networks():
    for t in nets.TASKS:
        p = engine.load(t)
        o, r = engine.Door(p), np.random.default_rng(1)
        idx = np.arange(40)
        w = o.start(3) + 0.02 * r.standard_normal(p.size)
        p.reset()
        value, g = o.loss_grad(w, idx)
        assert p.grads == 40
        for _ in range(3):
            v = r.standard_normal(p.size)
            v /= np.linalg.norm(v)
            fd = (o.loss(w + 1e-5 * v, idx) - o.loss(w - 1e-5 * v, idx)) / 2e-5
            assert abs(fd - g @ v) < 1e-5 * (abs(fd) + 1e-3), t
        dense = [m for m in o.matrices(g - p.lam * w) if m.shape != (8, 32)]           # the positions of net:pen are a matrix that acts on no row
        F = o.factors(w, idx)[::-1]
        assert len(F) == len(dense) and all(np.allclose(G.T @ A / 40, m, atol=1e-12) for (G, A), m in zip(F, dense)), t


def main():
    names = sys.argv[1:] or [k for k in globals() if k.startswith("test_")]
    bad = 0
    for k in names:
        t = time.time()
        try:
            globals()[k]()
            print(f"ok    {k} ({time.time() - t:.1f} s)", flush=True)
        except AssertionError as e:
            bad += 1
            import traceback
            line = traceback.extract_tb(e.__traceback__)[-1]
            print(f"WRONG {k}, line {line.lineno}: {line.line[:150]} {str(e)[:300]}", flush=True)
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
