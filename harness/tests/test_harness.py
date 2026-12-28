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
os.environ["HARNESS_RESULTS"] = tempfile.mkdtemp(prefix="harness_")          # never the records of the user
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
        o.residuals(w, other)                                   # rows, then their evaluation: paid once
        assert p.grads == before[0] + 26 and abs(p.other - before[1]) < 1e-12
        (R, A), = o.factors(w, idx)
        assert np.allclose(np.asarray(A.T @ R).T / 17 + p.lam * w, g1, atol=1e-12)


def test_rows_know_their_products():
    """Rows evaluated again at another point are charged again, however the product is written; the way back and the norms are not."""
    for task in (DENSE, SPARSE, TWO):
        p = engine.load(task)
        o, r, n, K = engine.Door(p), np.random.default_rng(0), p.n, p.K
        w, idx, dense = r.standard_normal((K, p.d)), r.choice(n, 20, replace=False), not p.sparse
        true = p._X[idx] if dense else p._X[idx].toarray()

        def spent(f):
            before = p.other + p.matrix + p.grads / n
            got = f()
            return got, round((p.other + p.matrix + p.grads / n - before) * n, 6)
        X, paid = spent(lambda: o.rows(idx))
        assert paid == 20
        Z, paid = spent(lambda: X @ w.T)
        assert paid == 0 and np.allclose(Z, true @ w.T, atol=1e-12) and type(Z) is np.ndarray                     # covered by the price of the rows
        for f, price in ((lambda: X @ w.T, 20), (lambda: (w @ X.T).T, 20), (lambda: X[:5] @ w.T, 5), (lambda: np.asarray(X.T @ Z), 0), (lambda: Z.T @ X, 0), (lambda: X @ X.T, 20),
                         *(((lambda: np.dot(X, w.T), 20), (lambda: X.dot(w.T), 20), (lambda: np.einsum("nd,kd->nk", X, w), 20), (lambda: (X[:, None, :] * w).sum(-1), 20), (lambda: (X * X).sum(1), 0),
                            (lambda: np.linalg.norm(X, axis=1), 0), (lambda: X.mean(0), 0), (lambda: (X * w[0]) @ w.T, 20), (lambda: np.concatenate([X, X[:3]]) @ w.T, 23)) if dense else
                           ((lambda: X.toarray() @ w.T, 20), (lambda: X.multiply(w[0]) @ w.T, 20), (lambda: X.power(2) @ w.T, 0))), (lambda: (X * X if dense else X.multiply(X)) @ w[0], 0)):
            got, paid = spent(f)
            assert paid == price, (task, price, paid)
        assert spent(lambda: X @ w[0])[1] == (20 if K == 2 else 0)                                               # one column decides between two classes
        if dense:
            _other_ways(o, p, idx, w, spent)
        assert spent(lambda: o.residuals(w, idx))[1] == 20 and spent(lambda: o.rows(idx) @ w.T)[1] == 20         # in memory, but already evaluated
        assert spent(lambda: o.backproject(np.zeros((9, K)), np.arange(9)))[1] == 9 and spent(lambda: o.backproject(np.zeros((9, K)), np.arange(9)))[1] == 0
        assert spent(lambda: o.charge(12))[1] == 12


def _other_ways(o, p, idx, w, spent):
    """The ways of writing an evaluation, a matrix pass or the way back that methods use, each on a new block whose free evaluation is spent."""
    K, d, r = p.K, p.d, np.random.default_rng(1)
    v, R, one, two = r.standard_normal(d), r.standard_normal((20, K)), np.ones((20, 1)), K == 2
    loop, once = (40 if two else 20), (20 if two else 0)                     # with two classes one column is an evaluation: a loop over the two is two of them
    ways = {"classes one by one": (loop, lambda X: [X @ w[k] for k in range(K)]), "classes one by one, sums": (loop, lambda X: [(X * w[k]).sum(1) for k in range(K)]),
            "classes one by one, np.sum": (loop, lambda X: [np.sum(X * w[k], axis=1) for k in range(K)]), "classes, then blocks": (loop, lambda X: [X[i:i + 5] @ w[k] for k in range(K) for i in range(0, 20, 5)]),
            "np.array_split": (20, lambda X: [B @ w.T for B in np.array_split(X, 4)]), "np.split": (20, lambda X: [B @ w.T for B in np.split(X, 4)]),
            "a column of ones": (20, lambda X: np.hstack([X, one]) @ np.hstack([w, w[:, :1]]).T), "np.c_": (20, lambda X: np.c_[X, one] @ np.hstack([w, w[:, :1]]).T),
            "np.append": (20, lambda X: np.append(X, one, axis=1) @ np.hstack([w, w[:, :1]]).T), "np.stack": (20, lambda X: np.stack([x for x in X]) @ w.T), "np.vstack": (23, lambda X: np.vstack([X, X[:3]]) @ w.T),
            "row by row": (20, lambda X: [w @ x for x in X]), "np.dot by row": (20, lambda X: [np.dot(w, x) for x in X]),
            "solve": (20, lambda X: w @ np.linalg.solve(2 * np.eye(d), X.T)), "scaled": (20, lambda X: (X / (1 + abs(v))) @ w.T), "centred": (20, lambda X: (X - X.mean(0)) @ w.T), "some columns": (20, lambda X: X[:, 1:] @ w[:, 1:].T),
            "float32": (20, lambda X: X.astype(np.float32) @ w.T), "two points": (40, lambda X: X @ np.vstack([w, w + 1]).T), "tensordot": (20, lambda X: np.tensordot(X, w, axes=(1, 1))), "inner": (20, lambda X: np.inner(X, w)),
            "svd": (20, lambda X: np.linalg.svd(X, full_matrices=False)), "qr": (20, np.linalg.qr), "lstsq": (20, lambda X: np.linalg.lstsq(X, R, rcond=None)), "cov": (20, lambda X: np.cov(X, rowvar=False)),
            "X'DX, einsum": (20, lambda X: np.einsum("ni,n,nj->ij", X, R[:, 0], X)), "X'DX": (20, lambda X: X.T @ (R[:, :1] * X)),
            "outer": (0, lambda X: sum(np.outer(R[i], X[i]) for i in range(20))), "way back": (0, lambda X: (R[:, :, None] * X[:, None, :]).sum(0)), "way back, einsum": (0, lambda X: np.einsum("nd,nk->kd", X, R)),
            "way back, then the weights": (0, lambda X: (R.T @ X) @ w.T), "means": (0, lambda X: (X.mean(0), np.mean(X, axis=0), X.std(0), np.max(X, axis=0), X.sum(1))), "norms": (0, lambda X: ((X ** 2).sum(1), np.einsum("nd,nd->n", X, X), np.linalg.norm(X))),
            "along": (0, lambda X: o.along(X, v)), "one direction": (once, lambda X: X @ v), "one direction, sums": (once, lambda X: (X * v).sum(1)), "one direction by row": (once, lambda X: [x @ v for x in X]),
            "one direction, vdot": (once, lambda X: [np.vdot(x, v) for x in X]), "own class": (once, lambda X: np.einsum("nd,nd->n", X, np.repeat(w[:1], 20, 0)))}
    for name, (price, f) in ways.items():
        o.rows(idx[:3])                                                       # another block in between: the next one is new
        X = o.rows(idx)
        X @ w.T
        _, paid = spent(lambda: f(X))
        assert paid == price, (name, K, price, paid)
    for update in (lambda W, X: W - 0.1 * np.outer(R[0], X[0]), lambda W, X: W - 0.1 * R[0][:, None] * X[0], lambda W, X: W - X[:K] * 0.1 if K <= 20 else W):          # weights to which rows were added are weights
        o.rows(idx[:3])
        X = o.rows(idx)
        W = update(w, X)
        assert spent(lambda: X @ W.T)[1] == 0 and spent(lambda: X @ W.T)[1] == 20


def test_what_is_lent_cannot_be_changed():
    p = engine.load(TWO)
    o = engine.Door(p)
    y = p._y.copy()
    for f in (lambda: o.labels().__setitem__(0, 1), lambda: o.labels(np.arange(5)).__setitem__(0, 1), lambda: o.rows(np.arange(5)).__setitem__(0, 1.0), lambda: o.rows().__setitem__(0, 1.0), lambda: o.rows(np.arange(5)).__imul__(2)):
        try:
            f()
            assert False
        except ValueError as e:
            assert "read-only" in str(e)
    assert (p._y == y).all()
    for bad in (np.arange(8).reshape(2, 4), [0.5], slice(3)):
        try:
            o.rows(bad)
            assert False
        except ValueError as e:
            assert "one-dimensional" in str(e)
    mask = np.zeros(p.n, bool)
    mask[:10] = True
    p.reset()
    assert o.residuals(o.start(), mask).shape == (10, 2) and p.grads == 10


def test_matrix_methods_agree_with_the_final_test():
    """Exact Newton costs what the final test stored, for every seed of a process: the matrix passes of a run do not add to those of the next."""
    for task in ("cc18_10093", "cc18_10101"):
        p, m = engine.load(task), engine.find("newton_exact")
        for seed in (10, 11, 12):
            r = engine.run_one(m, p, seed)
            for g in engine.GAPS:
                assert engine.cost(r, g) == judge.stored(task, "newton_exact", g), (task, seed, g)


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
    assert not checks.quick(good) and not checks.unseen(good)
    unseeded = method("w = prob.start(seed)\nwhile not rec.stop:\n    idx = np.random.choice(prob.n, 32, replace=False)\n    w -= 0.1 * prob.grad(w, idx)\n    rec(w)")
    assert checks.same(unseeded)
    local = GD.replace("    w -= 0.1 * prob.grad(w, idx)\n", "    X, y = prob.rows(idx), prob.labels(idx)\n    for _ in range(5):\n        Z = X @ w.T\n        P = np.exp(Z - Z.max(1, keepdims=True))\n"
                       "        P /= P.sum(1, keepdims=True)\n        P[np.arange(len(y)), y] -= 1\n        w = w - 0.1 * (P.T @ X / len(y) + prob.lam * w)\n")
    seen, blind = method(local), method(local.replace("prob.rows(idx)", "np.asarray(prob.rows(idx))"))
    assert not checks.unseen(seen) and checks.unseen(blind) and not checks.unseen(method(local.replace("prob.rows(idx)", "np.asarray(prob.rows(idx))") + "\n    prob.charge(4 * len(idx))"))
    a, b = (engine.run_one(m, engine.load(DENSE), 0, 40.0) for m in (seen, blind))                      # five steps on the same rows: five reads when they are seen
    assert abs(a["points"][-1][3] - b["points"][-1][3] / 5) <= 1, (a["points"][-1], b["points"][-1])
    assert checks.scan(method("w = prob.start(seed)\nx = rec._r._p\nrec(w)"))


def test_status_of_bad_runs():
    p = engine.load(DENSE)
    assert engine.run_one(method(GD.replace("0.1", "1e4")), p, 0)["status"] in ("diverged", "complete")
    assert engine.run_one(method("w = prob.start(seed)\nrec(w)"), p, 0)["status"] == "gave up"
    t = time.time()
    r = engine.run_one(method("w = prob.start(seed)\nrec(w)\nwhile True:\n    w = w + 0"), p, 0, limit=0.1)     # does not come back to the recorder
    assert r["status"] == "limit of time" and time.time() - t < 8
    r = engine.run_one(method(GD), engine.load("made:n=2000,d=12,K=4,cond=1e2"), 0, budget=1e5, limit=0.2)
    assert r["status"] == "limit of time" and len(r["points"]) > 3
    r = engine.run_one(method("w = prob.start(seed)\nu = np.ones(3)\nw += u @ np.ones(4)"), p, 0)
    assert r["status"] == "error" and "line 9" in r["error"]


def test_hopeless_methods_are_stopped_early():
    silent, deaf, none = (method("w = prob.start(seed)\n" + x) for x in ("while True:\n    w = w + 0", "for idx in prob.batches(seed):\n    w -= 0.1 * prob.grad(w, idx)\n    rec(w)", "return"))
    t = time.time()
    for m, word in ((silent, "not called"), (deaf, "goes on"), (none, "without calling")):
        got = engine.evaluate(m, [DENSE, TWO, SPARSE], (0, 1, 2), workers=2, pace=False, limit=0.5)
        assert all(word in r["error"] for x in got.values() for r in x["runs"]) and all(len(x["runs"]) == 3 for x in got.values()), (word, got)
        try:
            checks.quick(m)
            assert m is not none and False, word
        except ValueError as e:
            assert word in str(e)
    assert time.time() - t < 60, time.time() - t


def test_every_reading_moves_the_budget():
    """Rows read directly count for the grid and the budget as gradients do."""
    m = method("w = prob.start(seed)\ny = prob.labels()\nfor idx in prob.batches(seed, 30):\n    X = prob.rows(idx)\n    P = np.exp(X @ w.T)\n    P /= P.sum(1, keepdims=True)\n"
               "    P[np.arange(30), y[idx]] -= 1\n    w -= 0.1 * (P.T @ X / 30 + prob.lam * w)\n    if rec(w):\n        return")
    p = engine.load(DENSE)
    a, b = engine.run_one(m, p, 0, 20.0), engine.run_one(method(GD.replace("prob.batches(seed)", "prob.batches(seed, 30)")), p, 0, 20.0)
    assert a["status"] == b["status"] == "complete" and len(a["points"]) == len(b["points"])
    assert np.allclose([[q[0], q[2]] for q in a["points"]], [[q[0], q[2]] for q in b["points"]], rtol=1e-9)


def test_diverging_methods():
    """Gaps that are not numbers are a divergence, not two different runs, nor rows used again."""
    m = method("w = prob.start(seed)\nfor idx in prob.batches(seed):\n    w -= 0.1 * prob.grad(w, idx)\n    if rec.passes() > 1:\n        w = w * np.nan\n    if rec(w):\n        return")
    r = engine.run_one(m, engine.load(DENSE), 0)
    assert r["status"] == "diverged" and not checks.same(m) and not checks.unseen(m)
    d = judge.digest({"cc18_11": {"runs": [r], "adam_pass": None}})
    assert judge.state(d["cc18_11"]) == "diverged"


def test_names_and_numbers():
    import why
    for f, word in ((lambda: engine.load("cc18_110000"), "close names"), (lambda: engine.find("adamm"), "adam"), (lambda: engine.find("adam", {"lr": "abc"}), "must be a number"),
                    (lambda: engine.find("adam", {"rate": 1}), "no setting"), (lambda: why.named(judge.sets()["guard"][0]), "guard"), (lambda: why.named(judge.opponents()[judge.sets()["guard"][0]]["title"]), "guard")):
        try:
            f()
            assert False, word
        except (FileNotFoundError, ValueError) as e:
            assert word in str(e), (word, e)
    t = judge.sets()["dev"][0]
    assert why.named(judge.opponents()[t]["title"]) == t


def test_a_frozen_run_is_told_from_noise():
    import why
    head = "import numpy as np\nKNOBS = {}\n"
    for body, still in ((GD.replace("0.1 *", "0.1 * 0.5 ** (rec.passes() / 0.5) *"), True), (GD, False), (GD.replace("0.1 *", "0.1 / (1 + rec.passes()) *"), False)):
        m, p = method(body, head), engine.load("made:n=300,d=8,K=3,cond=1e2")
        runs = [engine.run_one(m, p, s, keep=np.array) for s in range(5)]
        assert (why.frozen(runs, why._made(p.name)) is not None) == still, body


def test_plain_ramp_is_ramp():
    """methods/ramp_plain.py gives the iterates of the slow reference program of the study."""
    import grit_ref
    m = engine.find("ramp_plain")
    for task in ("made:n=300,d=12,K=4,cond=1e2", "made:n=300,d=8,K=2,cond=1e4", "made:n=300,d=30,K=3,cond=1e3,sparse=1"):
        p, got = engine.load(task), []

        def rec(w):
            got.append(w.copy())
            return len(got) >= 110
        rec.note_memory = rec.log = lambda *a, **k: None
        m.module.run(engine.Door(p), m.settings(p), 10, rec)
        theirs = grit_ref.steps(p._X if isinstance(p._X, np.ndarray) else p._X.toarray(), p._y, p.K, p.lam, grit_ref.stream(10), None)
        far = max(np.abs(A - a).max() / (np.abs(A).max() + 1e-300) for a, (_, A) in zip(got, theirs))
        assert far < 1e-9, (task, far)
        r = engine.run_one(m, p, 10, 3.0)                           # and pays one read per visit, nothing more: B rows between two updates
        B, q = 8 if p.K == 2 else 16, r["points"][-1]
        assert abs(q[0] * p.n - q[3] * B) <= 3 * B + 64, (task, q)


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


def test_questions_to_the_guard():
    """Two questions about the same version are two records; the level goes on falling."""
    base = {"label": "x", "sha": "0123abcd", "method": "x", "knobs": {}, "set": "guard", "lam": "main", "tasks": {}, "why": "", "date": "2000-01-01", "answer": "no", "against": "ramp"}
    before = len(list(lab.records("guard", "main")))
    for k, gap in enumerate((1e-3, 1e-6), 1):
        lab.store(dict(base, question=before + k, gap=gap))
    assert len(list(lab.records("guard", "main"))) == before + 2


def test_ratio_and_words():
    row = lambda a, b: {"a": a, "b": b, "problem": "x", "family": "x", "x": 0}                    # noqa: E731
    assert abs(judge.ratio([row(1, 2), row(1, 4), row(9, 9)]) - 0.5) < 1e-12
    r = judge.ratio([row(math.inf, 10), row(math.inf, 20), row(5, 10)])
    assert r.more and abs(r - 5) < 1e-9 and str(r) == ">5"
    r = judge.ratio([row(10, math.inf)])
    assert r.less and abs(r - 0.1) < 1e-12
    r = judge.ratio([row(math.inf, math.inf)])
    assert r == 1 and str(r) == "neither"
    n = math.inf
    x = [row(n, 50), row(n, 40), row(n, 20), row(8, 4), row(3, 2)]                    # the task in the middle arrives, but the ratios of the missing ones are only bounds
    r = judge.ratio(x)
    assert r.more and not r.less and abs(r - 2) < 1e-12 and str(r) == ">2"
    assert not judge.ratio([row(n, 2), row(n, 3), *x[3:], row(2, 2), row(1, 2), row(1, 2)]).more           # here they are above the middle whatever they are
    r = judge.ratio([row(n, 50), row(20, n)])
    assert r.more and r.less and str(r).startswith("~")
    r = judge.ratio([row(n, 50), row(n, n), row(n, n)])
    assert r.never and str(r) == "never" and "arrives on none" in judge.words({"win": 0, "loss": 1, "tie": 2, "n": 3, "a_arrives": 0, "b_arrives": 1, "ratio": r})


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


def _one(k):
    import io
    import contextlib
    import traceback
    t, out = time.time(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            globals()[k]()
        return f"ok    {k} ({time.time() - t:.1f} s)"
    except BaseException as e:                                   # noqa: BLE001
        line = [x for x in traceback.extract_tb(e.__traceback__) if x.filename == __file__][-1]
        return f"WRONG {k}, line {line.lineno}: {line.line[:150]} {type(e).__name__} {str(e)[:300]}"


def main():
    from concurrent.futures import ProcessPoolExecutor as Pool
    names, bad = sys.argv[1:] or [k for k in globals() if k.startswith("test_")], 0
    with Pool(min(len(names), max(2, engine.free_cores() // 2))) as pool:
        for said in pool.map(_one, names):
            bad += said.startswith("WRONG")
            print(said, flush=True)
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
