#!/usr/bin/env python3
"""Tests of problems.py, libsvm.py and suite.py on opened data and on small synthetic problems (about one minute).
  bash adam/tools/calc.sh -t 2 python3 adam/recognized/test_driver.py [NAME ...]"""
import problems

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import core


def synthetic(n=600, d=12, K=3, sparse=False, decades=5, lam=None, seed=0):
    """Badly scaled features over `decades` orders of magnitude, labels drawn from a softmax model."""
    g = np.random.default_rng(seed)
    X = g.standard_normal((n, d))
    if sparse:
        X *= g.random((n, d)) < 0.2
    y = (X @ g.standard_normal((d, K)) + g.gumbel(size=(n, K))).argmax(axis=1)
    X = X * 10 ** np.linspace(-decades / 2, decades / 2, d)
    return core.Problem("synthetic", sp.csr_matrix(X) if sparse else X, y, lam or 1e-2 / n)


def raises(fn, *a):
    try:
        fn(*a)
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    raise AssertionError("no error")


def test_lock():
    """Every access to a fresh problem is refused (as long as the method is not frozen)."""
    if problems.get_data.frozen_problem() is None:
        return "the method is frozen: nothing to test"
    fresh = problems.names(status="fresh")
    assert {"lib_" + k for k in problems.get_data.FRESH} <= set(fresh)
    for name in fresh:
        for fn in (problems.fetch, problems.load, problems.heldout, problems.data, problems.describe, problems.make_ref):
            assert "refused" in raises(fn, name), (name, fn)
        assert not (problems.DATA / f"{name}.npz").exists()
    for name in ("lib_svmguide1", "lib_dna"):
        assert "refused" in raises(problems.registry()[name][0].build, name)
    return f"{len(fresh)} fresh problems refused by six functions"


def test_storage():
    """_pack and _unpack give the same numbers back, bit for bit."""
    g = np.random.default_rng(0)
    codes = g.integers(0, 40, (3000, 7)) / 3.0
    mixed = np.column_stack([codes, g.standard_normal((3000, 3)), g.integers(0, 900, 3000) / 7.0])
    cases = {"float32": np.round(mixed * 4) / 4, "mixed": mixed, "codes": codes, "sparse": sp.csr_matrix(codes * (codes > 9))}
    for k, X in cases.items():
        f = Path(tempfile.mkdtemp()) / "x.npz"
        np.savez_compressed(f, **problems._pack("X", X))
        with np.load(f) as z:
            back, none = problems._unpack(z, "X"), problems._unpack(z, "Xtest")
        assert none is None
        a, b = (X.toarray(), back.toarray()) if k == "sparse" else (X, back)
        assert a.dtype == b.dtype and np.array_equal(a, b), k
        f.unlink()
        f.parent.rmdir()
    return ", ".join(cases)


def test_newton():
    """The full Newton method from W = 0: certificate, and the same value by Cholesky and by conjugate gradients."""
    out = []
    for kw in ({}, {"K": 2}, {"sparse": True}, {"decades": 6, "K": 5, "d": 20}, {"n": 60, "d": 100, "decades": 3}):
        p, F = synthetic(**kw), []
        for limit in (5000, 0):
            problems.DENSE_NEWTON_MAX, keep = limit, problems.DENSE_NEWTON_MAX
            r = problems.full_newton(p, np.zeros((p.K, p.d)), max_seconds=20, log=lambda s: None)
            problems.DENSE_NEWTON_MAX = keep
            p.set_reference(r["fref"], r["cert"])
            F.append((r["fref"], r["cert"] / (p.f0 - r["fref"]), r["newton_steps"]))
            assert limit == 0 or 1e-9 in p.targets, (kw, F)
        c = core.reference(p, max_seconds=20, log=lambda s: None)
        out.append(f"{kw}: relative certificates Cholesky {F[0][1]:.1e} ({F[0][2]} steps), CG {F[1][1]:.1e} ({F[1][2]} steps), "
                   f"core.reference {c['cert'] / (p.f0 - F[0][0]):.1e}; differences of value {F[1][0] - F[0][0]:.1e}, "
                   f"{c['fref'] - F[0][0]:.1e}")
    return "\n    " + "\n    ".join(out)


def test_reference():
    """The full Newton method from W = 0 finds the stored value of the harness on opened data, dense and sparse."""
    out = []
    for name, limit in (("lib_phishing", 5000), ("lib_shuttle", 5000), ("lib_rcv1", 5000)):
        p = problems.load(name, need_ref=False)
        r = problems.full_newton(p, np.zeros((p.K, p.d)), max_seconds=40, log=lambda s: None)
        old = json.loads(core.ref_path(name[4:], "main", "scaled").read_text())
        assert abs(r["fref"] - old["fref"]) < 1e-13 * p.f0, (name, r["fref"], old["fref"])
        out.append(f"{name} {r['fref'] - old['fref']:.1e} in {r['newton_steps']} steps, {r['seconds']:.1f} s")
    return "; ".join(out)


def test_same_problem():
    """lib_<name> is the problem of core.load_problem, bit for bit."""
    for name in ("mushrooms", "protein", "rcv1"):
        for lam in ("main", "ill"):
            a, b = problems.load("lib_" + name, lam, need_ref=False), core.load_problem(name, lam)
            D = a._X != b._X
            assert a.lam == b.lam and a.f0 == b.f0 and np.array_equal(a._y, b._y) and (D.nnz if a.sparse else D.any()) == 0
    return "mushrooms, protein, rcv1"


def test_same_run():
    """With the grid of the harness, the patched recorder and method loader give the runs of the harness, number for number."""
    import suite
    keep = core.checkpoint_grid, core.Recorder, suite.harness.execute
    n = 0
    for name in ("lib_phishing", "lib_mushrooms"):
        for m in ("ct_adam10", "saga", "adam", "lbfgs"):
            runs = []
            for patched in (False, True):
                core.checkpoint_grid, core.Recorder, suite.harness.execute = keep
                if patched:
                    suite.patch("bench")
                p, mod = problems.load(name), suite.load_method(m)
                r = suite.harness.execute(p, mod, None, 10)
                runs.append([[q[0]] + q[2:5] for q in r["points"]] + [r["status"], r["cfg"]])
            assert runs[0] == runs[1], (name, m)
            n += 1
    core.checkpoint_grid, core.Recorder, suite.harness.execute = keep
    return f"{n} runs equal"


def test_counters():
    """Other reads and multiplications, against hand counts."""
    import suite
    p = problems.load("lib_phishing")
    n, d, K, b = p.n, p.d, p.K, 128
    p.__class__ = suite.CountingProblem
    p.reset()
    W, idx, R = np.zeros((K, d)), np.arange(b), np.ones((n, K))
    steps = [(lambda: p.full_backproject(p.full_residuals(W)), 0, 2 * n * d * K), (lambda: p.full_backproject(R), 1, n * d * K),
             (lambda: p.backproject(p.residuals(W, idx), idx), 0, 2 * b * d * K), (p.feature_stats, 1, n * d),
             (lambda: p.weighted_gram(idx), 0, b * d * d), (lambda: p.gram_matvec(np.ones(d)), 1 - 1 / K, 2 * n * d),
             (lambda: p.project(np.ones((d, 2 * K))), 0, 2 * n * d * K), (lambda: p.project(np.ones(d), idx), 0, b * d),
             (lambda: p.project(np.ones(d), idx + 1), (1 - 0.5 / K) * b / n, b * d),
             (lambda: p.full_backproject(p.hess_vec_residuals(W, W)), 0, 3 * n * d * K)]
    for i, (f, other, mults) in enumerate(steps):
        p.other = p.mults = 0.0                                      # the pairing of the gradients goes on from step to step
        f()
        assert abs(p.other - other) < 1e-12 and p.mults == mults, (i, p.other, p.mults, mults)
    suite.patch("fine")
    try:
        r = suite.execute(p, suite.load_method("saga"), None, 10)
        q = r["points"][-1]
        # default rule of saga: feature_stats (one read) and ten products with one sample of 2,048 rows, read once; then the mean recomputed every ten passes
        means = q[4] // (round(n / b) * core.REMEAN_PASSES)
        assert abs(q[5] - (1 + 2048 / n * (1 - 1 / K) + means)) < 0.01, (q, means)
        assert abs((q[6] - p.fref) / (p.f0 - p.fref) - q[2]) < 1e-3 * q[2], q
        for m in ("lbfgs", "newton_cg", "bp_tron", "newton_exact"):   # full gradients only: nothing besides
            mod = suite.load_method(m)
            last = suite.execute(p, mod, {} if mod.SPEC.get("default") is None else None, 10)["points"][-1]
            assert last[5] == 0, (m, last)
        p.suite = "promise"
        assert suite.execute(p, suite.load_method("saga"), None, 10)["points"][-1][0] > 199
    finally:
        core.checkpoint_grid, core.Recorder, suite.harness.execute = suite.GRIDS["bench"], suite.Recorder.__mro__[1], suite._execute
    return f"ten uses of the primitives; SAGA reads the data {q[0]:.0f} times for its gradients and {q[5]:.2f} times besides; budget by suite"


def test_merge():
    """Parts are merged without loss or repetition; a truncated line is ignored; an error does not hide a result."""
    import suite
    old, suite.RES = suite.RES, Path(tempfile.mkdtemp())
    line = {"problem": "p", "lam_name": "main", "method": "m", "track": "tuned"}
    d = suite.RES / "s"
    suite.append(d / "m__part1.jsonl", [dict(line, summary=1)])
    with open(d / "m__part1.jsonl", "a") as h:
        h.write('{"problem": "q", "lam_na')
    suite.append(d / "m__part1.jsonl", [dict(line, problem="r", summary=2)])
    suite.append(d / "m__part2-ill.jsonl", [dict(line, lam_name="ill", summary=3), dict(line, error="x")])
    for gz in (False, False, True, True):
        L = suite.read_lines("s")
        assert len(L) == 3 and L["p", "main", "m", "tuned"]["summary"] == 1, L
        suite.cmd_merge(suite.argparse.Namespace(suite="s", force=True, gzip=gz))
        assert [f.name for f in d.iterdir()] == ["m.jsonl" + gz * ".gz"]
        if gz:
            suite.append(d / "m__part3.jsonl", [dict(line, summary=1)])
            suite.cmd_merge(suite.argparse.Namespace(suite="s", force=True, gzip=True))
    assert len(suite.read_lines("s")) == 3
    (d / "m.jsonl.gz").unlink()
    d.rmdir()
    suite.RES.rmdir()
    suite.RES = old
    return "three lines kept"


def test_suite():
    """Grid, time limits, errors, restart."""
    import suite
    g = suite.fine_grid(100)
    assert len(g) == 140 and g[:6] == [0.05, 0.1, 0.15, 0.2, 0.25, 0.5] and g[35:37] == [8, 8.5] and g[59:61] == [20, 21] and g[-1] == 100
    assert set(core.__dict__["checkpoint_grid"](100)) - set(g) == set(), "the grid contains the one of the harness"
    keep = suite.RUN_SECONDS, suite.HARD_SECONDS, core.checkpoint_grid, core.Recorder, suite.harness.execute
    suite.patch("fine")
    p = problems.load("lib_mushrooms")
    p.X_test, p.y_test = p._X[:500], p._y[:500]
    m = suite.load_method("saga")
    r = suite.execute(p, m, None, 10)
    assert len(r["held"]) == len(r["points"]) - 1 and r["held"][-1][2] <= r["held"][0][2]
    assert "held" not in suite.execute(p, m, None, 0)
    suite.RUN_SECONDS = 0.02
    r = suite.execute(p, m, None, 10)
    assert r["status"] == "stopped: time limit" and len(r["points"]) > 1, r["status"]
    suite.RUN_SECONDS, suite.HARD_SECONDS = 300, 0.3

    def sleeper(prob, cfg, seed, rec):
        while True:
            pass
    m.run = suite.guarded(sleeper)
    assert suite.execute(p, m, None, 10)["status"] == "stopped: time limit"
    suite.HARD_SECONDS = keep[1]
    a, b = suite.load_method("ct_adam10"), suite.load_method("bp_dcd_me")
    assert "_ct_adam10.py" in a.SHA and "_ct_adam10.py" not in b.SHA and "_bp_dcd_me.py" in b.SHA, (a.SHA, b.SHA)
    suite.RUN_SECONDS, suite.HARD_SECONDS, core.checkpoint_grid, core.Recorder, suite.harness.execute = keep
    # through the command line functions: one good cell, one unknown method, one fresh problem; then nothing left to do
    suite.RES = Path(tempfile.mkdtemp())
    base = dict(plan=None, job=None, methods_dir=None, minutes=None, part=None, suite=None, status=None, lam="main", grid="fine",
                workers=2, tracks="default", retry=None)
    ns = suite.argparse.Namespace(**base, names="lib_mushrooms,lib_dna", methods="lbfgs,nothing")
    first = suite.cmd_run(ns)
    L = suite.read_lines("libsvm")
    if problems.get_data.frozen_problem():
        assert first == 3 and "refused" in L["lib_dna", "main", "lbfgs", "default"]["error"], (first, list(L))
    assert "no method" in L["lib_mushrooms", "main", "nothing", "default"]["error"]
    assert L["lib_mushrooms", "main", "lbfgs", "default"]["summary"]["1e-06"]["reached"] == 10
    size = sum(f.stat().st_size for f in (suite.RES / "libsvm").iterdir())
    assert suite.cmd_run(ns) == 0 and size == sum(f.stat().st_size for f in (suite.RES / "libsvm").iterdir())
    for f in (suite.RES / "libsvm").iterdir():
        assert str(Path.home()) not in f.read_text()
        f.unlink()
    (suite.RES / "libsvm").rmdir()
    suite.RES.rmdir()
    return "grid, held-out figures, two time limits, isolation of the helpers, errors, restart"


if __name__ == "__main__":
    tests = {k[5:]: v for k, v in list(globals().items()) if k.startswith("test_")}
    for k in sys.argv[1:] or tests:
        print(f"{k}: ok, {tests[k]()}", flush=True)
