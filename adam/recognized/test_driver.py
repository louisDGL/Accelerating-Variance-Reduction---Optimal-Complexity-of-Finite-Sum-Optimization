#!/usr/bin/env python3
"""Tests of problems.py, libsvm.py, suite.py and sizes.py on opened data and on small synthetic problems (about three minutes; they need the programs of the two registered methods and of
their references: grit.py, grit_ref.py, ct_adam12c.py in this folder, ct_adam12r.py in adam/bench/methods).
  bash adam/tools/calc.sh -t 5 python3 adam/recognized/test_driver.py [NAME ...]"""
import problems

import contextlib
import json
import platform
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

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


@contextlib.contextmanager
def patched(grid="fine"):
    """The harness with the grid, the recorder and the loop of suite.py, put back afterwards."""
    import suite
    keep = core.checkpoint_grid, core.Recorder, suite.harness.execute, suite.limit_of, suite.HARD, core.BUDGET
    suite.patch(grid)
    try:
        yield suite
    finally:
        core.checkpoint_grid, core.Recorder, suite.harness.execute, suite.limit_of, suite.HARD, core.BUDGET = keep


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
        for m in ("ct_adam12", "saga", "adam", "lbfgs"):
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
    suite.append(d / "_job-a-001.jsonl", [dict(line, summary=1)])
    with open(d / "_job-a-001.jsonl", "a") as h:
        h.write('{"problem": "q", "lam_na')
    suite.append(d / "_job-a-001.jsonl", [dict(line, problem="r", summary=2)])
    suite.append(d / "_job-a-002.jsonl", [dict(line, lam_name="ill", summary=3), dict(line, error="x")])
    for gz in (False, False, True, True):
        L = suite.read_lines("s")
        assert len(L) == 3 and L["p", "main", "m", "tuned", None]["summary"] == 1, L
        suite.cmd_merge(suite.argparse.Namespace(suite="s", force=True, gzip=gz))
        assert [f.name for f in d.iterdir()] == ["m.jsonl" + gz * ".gz"]
        if gz:
            suite.append(d / "_job-a-003.jsonl", [dict(line, summary=1)])
            suite.cmd_merge(suite.argparse.Namespace(suite="s", force=True, gzip=True))
    assert len(suite.read_lines("s")) == 3
    (d / "m.jsonl.gz").unlink()
    d.rmdir()
    suite.RES.rmdir()
    suite.RES = old
    return "three lines kept"


def test_registered():
    """The two registered methods and their reference programs, from the name to the reader: the program of this folder, all its files in the hashes; ten seeds that arrive; reads, other
    looks, arithmetic and memory from the code of the method; the reference on three seeds; stats.py finds the ratio of their reads. The code is compiled once, before the processes start.
    The two programs draw different random numbers, and to 1e-2 they need half a read or one read: the medians over the three seeds must agree within 1.6, a seed alone within 3 only. The check with the
    same random numbers, to rounding, is in test_grit.py and test_ct12.py."""
    import stats
    out = []
    with patched() as suite, tempfile.TemporaryDirectory() as folder:
        assert [m + ":default" for m in suite.REGISTERED] == list(stats.REGISTERED) and {a + ":default": b + ":default" for a, b in suite.REFERENCE.items()} == stats.REFERENCE
        for m in suite.REGISTERED:
            mod = suite.load_method(m)
            assert Path(mod.__file__) == suite.METHOD_FILES[m] and mod.SPEC["name"] == m and not mod.SPEC["hypers"] and mod.SPEC["default"] is not None, (m, mod.__file__, mod.SPEC)
            assert {Path(s).name for s in (mod.__file__, *getattr(mod, "SOURCES", ()))} <= set(mod.SHA), (m, mod.SHA)
            assert all(callable(getattr(mod, f, None)) for f in ("run", "timing_entry", "work", "memory")), m
            assert suite.load_method(m) is mod, "loaded once"
            suite.build(mod)
        with mock.patch.object(subprocess, "run", side_effect=RuntimeError("compiled again, or another program started")):      # in the processes of the pools too
            for name in ("cc18_28", "cc18_14952"):                                  # ten classes, two classes
                p = problems.load(name)
                for m in suite.REGISTERED:
                    own, ref = (suite.run_cell(p, x, ("default",), "fine", [], 1, seeds=s)[0] for x, s in ((m, None), (suite.REFERENCE[m], suite.REFERENCE_SEEDS)))
                    assert "error" not in own and "error" not in ref, (own.get("error"), ref.get("error"))
                    assert "seeds" not in own and [r["seed"] for r in own["runs"]] == list(range(10, 20)) and ref["seeds"] == [r["seed"] for r in ref["runs"]] == [10, 11, 12]
                    assert own["summary"]["1e-06"]["reached"] == 10 and ref["summary"]["1e-06"]["reached"] == 3, (name, m, own["summary"], ref["summary"])
                    mod, at = suite.load_method(m), own["point_columns"].index
                    for r in own["runs"]:
                        q = r["points"]
                        assert all(len(x) == len(own["point_columns"]) for x in q) and all(a[at("arithmetic")] < b[at("arithmetic")] for a, b in zip(q[1:], q[2:])), (name, m, q[:3])
                        assert all(x[at("other_reads")] == 0 for x in q), "the method reads the rows itself: nothing for the counters of the harness"
                        if own["arithmetic"] == "formula":
                            want = [suite.harness.sig(mod.work(p.n, p.d, p.K, x[0] + x[at("matrix_passes")], None)) for x in q]
                            assert [x[-1] for x in q] == want and r["memory_floats"] == int(mod.memory(p.n, p.d, p.K, None) / 8)
                        else:
                            assert own["arithmetic"] == "counted" and all(x[-1] == x[at("primitive_multiplications")] for x in q) and r["memory_floats"] > 0
                    text = json.dumps([own, ref])
                    assert str(Path.home()) not in text and platform.node().split(".")[0] not in text
                    suite.append(Path(folder) / "cc18" / f"{m}.jsonl", [own]); suite.append(Path(folder) / "cc18" / f"{suite.REFERENCE[m]}.jsonl", [ref])
                    v = stats.implementation(stats.read_results(folder), m + ":default", [name])      # [problem, gap, seeds, ratio of the reads]
                    mid = {t: float(np.median([x[3] for x in v if x[2] == t])) for t in sorted({x[2] for x in v}, reverse=True)}
                    assert len(v) >= 3 and all(1 / 1.6 < r < 1.6 for r in mid.values()) and all(1 / 3 < x[3] < 3 for x in v), (name, m, mid, v)
                    out.append(f"{name} {m}: reads {', '.join(str(own['summary'][t]['passes_median']) for t in ('0.01', '0.001', '1e-06') if t in own['summary'])}; over the reference, medians {', '.join(f'{r:.2f} at {t:g}' for t, r in mid.items())}, seeds {min(x[3] for x in v):.2f} to {max(x[3] for x in v):.2f}")
    return "\n    " + "\n    ".join(out)


def test_variant():
    """grit_ramp, grit held to its first form (described only): not applicable where grit runs them itself, else ten seeds with the configuration {"engine": "ramp"}, counted as grit is: the same
    runs as long as grit.py has one form only. laplace, a published rival in the code of grit.py: in the list exactly when grit.py has it (with a stand-in here before), refused above 300 unknowns."""
    import sizes
    with patched() as suite:
        p = problems.load("cc18_14952")
        with mock.patch.object(sizes, "grit_engine", lambda *a: "ramp"):
            r = suite.run_cell(p, "grit_ramp", ("default",), "fine", [], 1)[0]
            assert r["error"].startswith("not applicable") and r["method"] == "grit_ramp", r
        mod = suite.load_method("grit_ramp")
        assert mod is not suite.load_method("grit") and mod.SPEC["default"](p) == {"engine": "ramp"} and suite.load_method("grit").SPEC["default"](p) == {}
        two = hasattr(mod, "engine") and any(mod.engine(p.n, d, 2) != "ramp" for d in range(2, 200))
        with mock.patch.object(sizes, "grit_engine", lambda *a: "quad"):
            r = suite.run_cell(p, "grit_ramp", ("default",), "fine", [], 1)[0]
        own = suite.run_cell(p, "grit", ("default",), "fine", [], 1)[0]
        assert "error" not in r and r["cfg"] == {"engine": "ramp"} and r["arithmetic"] == own["arithmetic"] == "counted" and [x["seed"] for x in r["runs"]] == list(range(10, 20)), (r.get("error"), r.get("cfg"))
        assert two or [x["passes"] for x in r["runs"]] == [x["passes"] for x in own["runs"]], "the same program"
        there = "laplace" in sizes.grit_forms()
        assert ("laplace" in suite.VARIANT, "laplace" in suite.OWN, "laplace" in suite.METHOD_FILES) == (there,) * 3, "one switch: ENGINES of grit.py"
        with mock.patch.dict(suite.VARIANT, laplace=("grit", {"engine": "laplace"})), mock.patch.dict(suite.METHOD_FILES, laplace=suite.METHOD_FILES["grit"]), mock.patch.dict(suite.LOADED), \
                mock.patch.object(suite, "OWN", tuple(dict.fromkeys((*suite.OWN, "laplace")))):
            lp = suite.load_method("laplace")
            lp.ENGINES.setdefault("laplace", lp.ENGINES["ramp"])
            x = suite.run_cell(p, "laplace", ("default",), "fine", [], 1)[0]
            assert "error" not in x and (x["cfg"], x["role"], x["arithmetic"], len(x["runs"])) == ({"engine": "laplace"}, "published", "counted", 10), (x.get("error"), x.get("cfg"), x.get("role"))
            with mock.patch.object(sizes, "LAPLACE", (p.K - 1) * p.d - 1):
                no = suite.run_cell(p, "laplace", ("default",), "fine", [], 1)[0]
            assert no["error"] == f"not applicable: arithmetic (K-1)^2 d^2 per row, run up to (K-1) d = {(p.K - 1) * p.d - 1}" and "runs" not in no, no
            assert suite.estimate("cc18_14952", "main", "laplace") < 60 and abs(sizes.pass_seconds(10000, 300, 2, method="laplace") - 2.702) < 1e-9
    return (f"{'two forms' if two else 'one form'} in grit.py; reads to 1e-6: {r['summary']['1e-06']['passes_median']} (grit: {own['summary']['1e-06']['passes_median']}); laplace "
            + (f"there, {x['summary']['1e-06']['passes_median']}" if there else "not there yet, tried with a stand-in"))


def test_rules():
    """A default rule needs no reportable gap of 1e-6, a tuned method does; a gap above 10 after two passes ends a published run and never a run of ours; ours is cut by the limit of time."""
    with patched() as suite:
        p = problems.load("lib_mushrooms")
        fref, cert = p.fref, p.cert
        p.set_reference(fref, 1e-5 * (p.f0 - fref))
        assert max(p.targets) > 1e-6 and 1e-6 not in p.targets, p.targets
        a, b = suite.run_cell(p, "saga", ("default",), "fine", [], 1)[0], suite.run_cell(p, "saga", ("tuned",), "fine", [], 1)[0]
        assert "error" not in a and set(a["summary"]) == {f"{t:g}" for t in p.targets} and "not reportable" in b["error"], (a.get("error"), a.get("summary"), b)
        p.set_reference(fref, cert)
        far = np.zeros((p.K, p.d)); far[0] = 1e3 * p._X.mean(axis=0)                            # a point with a relative gap far above 10
        assert (p.objective(far) - fref) / (p.f0 - fref) > 100

        def walk(prob, cfg, seed, rec):                                                         # half a pass at a time; far away after 1.5 and after 3.5 passes
            for k in range(1, 13):
                prob.grads += prob.n // 2 + 1
                rec.after_update(far if k in (3, 7) else np.zeros_like(far))
                if rec.stop:
                    return
        ends = {}
        for name, role in (("a published method", "published"), ("grit", "other"), ("ct_adam12", "candidate")):
            mod = types.SimpleNamespace(SPEC={"name": name, "role": role, "hypers": {}, "default": lambda prob: {}}, run=walk, ASKED=name)
            suite.arithmetic_of, keep = (lambda *a: None), suite.arithmetic_of
            r = suite.execute(p, mod, None, 10)
            suite.arithmetic_of = keep
            ends[name] = (r["status"], round(r["points"][-1][0], 1))
        assert ends["a published method"] == ("diverged", 3.5) and ends["grit"] == ends["ct_adam12"] == ("complete", 6.0), ends
        suite.limit_of, suite.HARD = (lambda prob: 1e-4), 1e6                                   # cut at the first checkpoint after the limit, not by the alarm
        for m in suite.REGISTERED:
            r = suite.execute(p, suite.load_method(m), None, 10)
            assert r["status"] == "stopped: time limit" and len(r["points"]) > 1, (m, r["status"], len(r["points"]))
    return "smallest gap, excursions, limit of time"


def by_the_rules(n, d, K, reads, nnz):
    """(multiplications, bytes) of the first form of grit counted from the text of its rules (R2), without its code. A visit: the scores of the row, its equation (40 multiplications per class kept: softmax, two to
    three rounds of Newton), its effect on the iterate and on the mean of the table (one number per class kept and column each; k = 1 class kept for two classes, else K). Once per block of visits
    (8 rows, 16 for more than two classes): old gradients, ridge and average of the iterates, 5 k d. First pass: squares of the columns, scales and lengths of the rows, 3 d per row. Sparse rows: the old
    gradients and the ridge are applied to a column when a row uses it again. Memory, in single precision: the table, 65 bytes per row, five arrays of the size of the iterate, the scales, the data."""
    k = 1 if K == 2 else K
    work = (reads * (3.0 * k * n * d + n * k * (40 + 5.0 * d / (8 if K == 2 else 16))) + min(1.0, reads) * 3.0 * n * d if nnz is None else
            reads * k * (5.0 * nnz + 40 * n) + d * (k * (50.0 + 2.5 * reads) + 160.0))
    return work, 4.0 * n * k + 65.0 * n + 4.0 * (5 * k * d + 4 * d) + 4.0 * (n * ((d + 7) // 8 * 8) if nnz is None else nnz) + 3e4


def test_sizes():
    """sizes.py against the programs, on the public sizes of all the problems: the formulas of ct_adam12c.py that are copied there; the multiplications and the memory that grit.py announces for
    its first form against a count from its rules, within a factor of two on suite A and of three elsewhere (sparse rows, very few columns); the tasks with the long limit, those that need a machine alone,
    the processes of a cell."""
    import sizes
    import stats
    import suite
    mat = suite.load_method("ct_adam12")
    known = {p: z for p in problems.names() if (z := suite.public_sizes(p))}
    gap, wrong = [], []
    close = lambda a, b: abs(a - b) <= 1e-9 * abs(b)  # noqa: E731
    for p, (n, d, K, b, nnz) in known.items():
        for reads in (1.0, 5.0, 20.0):
            wrong += [] if close(sum(sizes.matrix_work(n, d, K, reads, nnz)), mat.work(n, d, K, reads, nnz)) else [(p, "work", reads)]
            gap += [("work", by_the_rules(n, d, K, reads, nnz)[0] / sizes.grit_work(n, d, K, reads, nnz), p)] if sizes.grit_engine(n, d, K, nnz) == "ramp" else []
            assert sizes.pass_seconds(n, d, K, b, nnz, "grit_ramp") > 0 and sizes.pass_seconds(n, d, K, b, nnz, "grit") > 0
        wrong += [] if close(sizes.matrix_memory(n, d, K, nnz), mat.memory(n, d, K, nnz)) else [(p, "memory")]
        wrong += [] if close(sizes.pass_seconds(n, d, K, b, nnz, "ct_adam12"), mat.pass_seconds(n, d, K, nnz)) else [(p, "seconds")]
        gap += [("memory", by_the_rules(n, d, K, 1.0, nnz)[1] / sizes.grit_memory(n, d, K, nnz), p)] if sizes.grit_engine(n, d, K, nnz) == "ramp" else []
        for lam in problems.meta(p)["lams"]:
            for m in (*suite.REGISTERED, *suite.REFERENCE.values(), "saga"):
                k = suite.processes(p, lam, m, None, 8)
                assert 1 <= k <= 8 and suite.wall(p, lam, m, suite.TRACKS, None, 8) > 0 and (k == 1 or not m.startswith("ct_adam12") or not sizes.alone(d, K, nnz is not None)), (p, m, k)
    assert not wrong, f"{len(wrong)} figures of sizes.py differ from ct_adam12c.py (its formulas have changed: copy them again): {wrong[:4]}"
    ends = {k: (min(x[1] for x in gap if x[0] == k), max(x[1] for x in gap if x[0] == k)) for k in ("work", "memory")}
    assert all(1 / f <= g <= f for _, g, p in gap for f in (2 if p.startswith("cc18") else 3,)), ("grit.py does not announce what its rules cost", ends, sorted(gap, key=lambda x: x[1])[:3], sorted(gap, key=lambda x: -x[1])[:3])
    A = [p for p in known if problems.meta(p)["suite"] == "cc18" and problems.meta(p)["status"] == "fresh"]
    other = [p for p in A if sizes.grit_engine(*known[p][:3], known[p][4]) != "ramp"]
    slow = [p for p in A if sizes.run_limit(*known[p]) > sizes.RUN_SECONDS]
    assert len(A) == stats.PRIMARY_N and 2 <= len(slow) <= 6 and {"cc18_" + t for t in stats.FORFEIT["ct_adam12"]} <= set(slow) and sorted(p[5:] for p in A if sizes.alone(known[p][1], known[p][2])) == sorted(stats.FORFEIT["ct_adam12"]), (len(A), slow)
    return f"{len(known)} problems; count from the rules over grit.py: work {ends['work'][0]:.2f} to {ends['work'][1]:.2f}, memory {ends['memory'][0]:.2f} to {ends['memory'][1]:.2f}; long limit: {', '.join(slow)}; tasks of suite A for the second form of grit: {len(other)}"


def test_suite():
    """Grid, time limits, errors, restart."""
    import suite
    g = suite.fine_grid(100)
    assert len(g) == 140 and g[:6] == [0.05, 0.1, 0.15, 0.2, 0.25, 0.5] and g[35:37] == [8, 8.5] and g[59:61] == [20, 21] and g[-1] == 100
    assert set(core.__dict__["checkpoint_grid"](100)) - set(g) == set(), "the grid contains the one of the harness"
    keep = suite.limit_of, suite.HARD, core.checkpoint_grid, core.Recorder, suite.harness.execute
    suite.patch("fine")
    p = problems.load("lib_mushrooms")
    p.X_test, p.y_test = p._X[:500], p._y[:500]
    m = suite.load_method("saga")
    r = suite.execute(p, m, None, 10)
    assert len(r["held"]) == len(r["points"]) - 1 and r["held"][-1][2] <= r["held"][0][2]
    assert "held" not in suite.execute(p, m, None, 0)
    suite.limit_of = lambda p: 0.02
    r = suite.execute(p, m, None, 10)
    assert r["status"] == "stopped: time limit" and len(r["points"]) > 1, r["status"]
    suite.limit_of, suite.HARD = (lambda p: 300.0), 0.001

    def sleeper(prob, cfg, seed, rec):
        while True:
            pass
    m.run = suite.guarded(sleeper)
    assert suite.execute(p, m, None, 10)["status"] == "stopped: time limit"
    suite.HARD = keep[1]
    a, b = suite.load_method("ct_adam12"), suite.load_method("bp_dcd_me")      # a file of another method is never in the hashes, a file of the method always
    assert {"ct_adam12c.py", "ct12.c", "ct12.py"} <= set(a.SHA) and not set(a.SHA) & set(b.SHA) and "_bp_dcd_me.py" in b.SHA and "_bp_dcd_me.py" not in a.SHA, (a.SHA, b.SHA)
    suite.limit_of, suite.HARD, core.checkpoint_grid, core.Recorder, suite.harness.execute = keep
    # through the command line functions: one good cell, one unknown method, one fresh problem; then nothing left to do
    suite.RES = Path(tempfile.mkdtemp())
    base = dict(methods_dir=None, minutes=None, part=None, suite=None, status=None, lam="main", grid="fine",
                workers=2, tracks="default", retry=None)
    ns = suite.argparse.Namespace(**base, names="lib_mushrooms,lib_dna", methods="lbfgs,nothing")
    first = suite.cmd_run(ns)
    L = suite.read_lines("libsvm")
    if problems.get_data.frozen_problem():
        assert first == 3 and "refused" in L["lib_dna", "main", "lbfgs", "default", None]["error"], (first, list(L))
    assert "no method" in L["lib_mushrooms", "main", "nothing", "default", None]["error"]
    assert L["lib_mushrooms", "main", "lbfgs", "default", None]["summary"]["1e-06"]["reached"] == 10
    size = sum(f.stat().st_size for f in (suite.RES / "libsvm").iterdir())
    assert suite.cmd_run(ns) == 0 and size == sum(f.stat().st_size for f in (suite.RES / "libsvm").iterdir())
    for f in (suite.RES / "libsvm").iterdir():
        assert str(Path.home()) not in f.read_text()
        f.unlink()
    (suite.RES / "libsvm").rmdir()
    suite.RES.rmdir()
    return "grid, held-out figures, two time limits, isolation of the helpers, errors, restart"


if __name__ == "__main__":
    import suite
    tests = {k[5:]: v for k, v in list(globals().items()) if k.startswith("test_")}
    first = core.checkpoint_grid, core.Recorder, suite.harness.execute, core.BUDGET
    for k in sys.argv[1:] or tests:
        core.checkpoint_grid, core.Recorder, suite.harness.execute, core.BUDGET = first      # a test may leave the harness patched: the order must not matter
        print(f"{k}: ok, {tests[k]()}", flush=True)
