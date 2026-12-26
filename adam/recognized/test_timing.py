#!/usr/bin/env python3
"""Tests of timing.py on opened datasets only.  python3 adam/recognized/test_timing.py          (under two minutes, one core)
  python3 adam/recognized/test_timing.py items                       only the plan made from result files (a second)
  python3 adam/recognized/test_timing.py plan DATASETS OUT.json      the plan of the test jobs: ct_adam12 in numpy, the Adam configurations timed in
        table 2 of adam/dev2/recognized/adam_fair.md (every variant; those on permutations also compiled), saga and lbfgs; configurations read from its two files of batch 128"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing as T

FAIR = T.ROOT / "adam" / "dev2" / "recognized" / "adam_fair"
PROTO = T.ROOT / "adam" / "dev2" / "integration" / "prototypes"


def plan(datasets):
    old = [json.loads((FAIR / f).read_text())["cells"] for f in ("timing_b128.json", "timing_b128_rr.json")]
    out = []
    for d in datasets:
        entries, seen = [{"stack": "numpy", "label": T.NUMPY_OURS, "method": T.NUMPY_OURS, "cfg": None}], {"ct_adam12", "ct_adam10"}
        for cells in old:
            for m, e in cells.get(d, {}).items():
                if m not in seen:
                    seen.add(m)
                    entries.append({"stack": "numpy", "label": m, "method": m, "cfg": e["cfg"]})
                    if m in ("adam_exp_rr", "adam_cos_rr"):          # the same schedule in the compiled version (its own permutations)
                        c = e["cfg"]
                        cfg = {"lr": c["lr"], "sched": m[5:8], "a": c["q"] if "q" in c else min(100.0, c["T"]), "b": 128}
                        entries.append({"stack": "compiled", "label": m, "name": "adam_star", "entry": T.COMPILED["adam_star"], "cfg": cfg})
        out.append({"problem": d, "lam": "main", "library": True, "entries": entries})
    return out


def entry_example(prob, cfg, seed, targets, repeats=3):
    """What a compiled or a PyTorch version must look like (here: gradient descent in numpy). repeats: timed runs inside one call; timing.py asks every code for one and repeats the calls itself."""
    import time
    assert repeats == 1
    W, pts, s = np.zeros((prob.K, prob.d)), [[0.0, 0.0, 1.0]], 0.0
    for k in range(1, 21):
        t0 = time.perf_counter()
        W -= cfg["lr"] * prob.value_and_grad(W)[1]
        s += time.perf_counter() - t0
        pts.append([k, s, (prob.objective(W) - prob.fref) / (prob.f0 - prob.fref)])
        if pts[-1][2] <= min(targets):
            break
    return pts


def does_not_apply(prob, cfg, seed, targets, budget=100, seconds=None):
    return []


def test_items():
    """The plan made from result files (invented lines on opened problems): one of suite A, where the rivals are needed, one of another suite."""
    import rivals
    import suite
    for P, needed in (("cc18_28", True), ("lib_mushrooms", False)):
        with tempfile.TemporaryDirectory() as d:
            suite.RES, where = Path(d), Path(d) / T.load(P).suite
            where.mkdir()
            cfg = {"lr": 0.1, "sched": "exp", "a": 0.9, "b": 32}
            base = {"problem": P, "lam_name": "main", "track": "tuned"}
            lines = [dict(base, method="saga", cfg={"lr": 1.0})] + [
                dict(base, method="adam_star", cfg=dict(cfg, lr=0.1 if t > 1e-4 else 0.2), choice={"target": t, "unit": u}, runs=[{"points": [[250.0 if t < 1e-4 else 7.0, 1.0, t]]}])
                for t in (1e-2, 1e-3, 1e-6) for u in ("passes", "seconds")]
            rival = {"alg": "saga", "order": "passes", "b": 8, "step": 4.0, "c2": 1.0, "metric": 0, "single": 0, "out": 1}
            lines += [dict(base, method="pub_saga", cfg=dict(rival, single=int(u == "seconds")), choice={"target": t, "unit": u}, runs=[{"points": [[7.0, 1.0, t]]}])
                      for t in (1e-2, 1e-3, 1e-6) for u in ("passes", "seconds")] + [dict(base, method="pub_point_saga", choice={"target": 1e-2, "unit": "seconds"}, error="not applicable: 14 GB")]
            (where / "x.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            items, left, slow = {}, {}, T.is_slow
            for kind, how in (("main", slow), ("published1", slow), ("slow", lambda name: True), ("published0", lambda name: True)):
                T.is_slow = how
                items[kind], left[kind] = T.make_item(P, "main", "main" if kind == "slow" else kind, ("pub_saga", "saga", "absent") if kind == "published1" else ())
            T.is_slow = slow
            name = lambda k: [(x["stack"], x["label"]) for x in items[k]["entries"] if x["label"] not in ("laplace", "grit_ramp")]      # Laplace propagation, the first form alone: where grit.py has them
            labels, own, rest = ["adam_star@0.01,0.001", "adam_star@1e-06"], [("compiled", k) for k in T.STANDARD], [m for m in rivals.MAIN if m not in ("pub_saga", "pub_point_saga")] if needed else []
            first, arms = [("compiled", "grit"), ("compiled", "ct_adam12")], (["adam_metric"] if needed else []) + ["adam_one", "adam_default"]
            assert name("main") == first + [("numpy", "ct_adam12r")] + [("compiled", m) for m in labels] + [("numpy", m) for m in labels] + own + [("compiled", "pub_saga@0.01,0.001,1e-06")], name("main")
            assert [x["budget"] for x in items["main"]["entries"] if x.get("name") == "adam_star"] == [100, 250, 100, 250], "Adam's longer runs keep their length"
            assert all(x["cfg"]["single"] == 1 for x in items["main"]["entries"] if x.get("name") == "pub_saga"), "the choice for the seconds"
            assert left["main"] == arms + rest and left["published0"] == rest, (left["main"], left["published0"])      # a rival that does not apply is not missing
            assert name("slow") == first + [("compiled", m) for m in labels] and not items["slow"]["library"] and left["slow"] == arms
            assert name("published0") == first[:1] + own + [("compiled", "pub_saga@0.01,0.001,1e-06")] and items["published0"]["library"]
            assert name("published1") == first[:1] + [("compiled", "pub_saga@0.01,0.001,1e-06"), ("numpy", "saga"), ("numpy", "ct_adam12r")] and left["published1"] == ["absent"] and not items["published1"]["library"]
            sys.argv = ["timing.py", "plan", P, "--plan", str(Path(d) / "p.json")]
            T.main()
            assert json.loads((Path(d) / "p.json").read_text())[0] == items["main"]
    assert T.REGISTERED == getattr(suite, "REGISTERED", T.REGISTERED), "suite.py and timing.py name the same methods"
    print("plan of the entries: ok", flush=True)


def tests():
    # 1. the grid of the README
    g = T.fine_grid(100)
    assert "Haswell" in " ".join(T.machine().get("blas", ["Haswell"])), T.machine()
    assert g[0] == 0.05 and 8.0 in g and 8.5 in g and 20.0 in g and 21 in g and 20.5 not in g and g[-1] == 100 and g == sorted(set(g))
    # 2. fresh problems are refused, whatever the door
    import get_data
    if get_data.frozen_problem():
        import problems
        doors = [x for x in ("madelon", "lib_madelon", "cc18_3", "promise_madelon") if x == "madelon" or x in problems.names()]
        for name in doors + problems.names(status="fresh")[:3]:
            try:
                T.load(name)
            except RuntimeError:
                continue
            raise AssertionError(f"{name} was not refused")
        print("lock: refused", doors)
    # 3. scikit-learn reaches our reference value, two classes and three or more, every solver
    for d in ("phishing", "satimage" if "--multi" in sys.argv else "digits"):
        p = T.load(d)
        for s in T.LIB_SOLVERS[p.K == 2]:
            sec, gap, it = T.library_fit(p, s, 1000 if s not in ("sag", "saga") else 60)
            print(f"{d} {s}: gap {gap:.1e} after {it} iterations, {sec:.2f} s", flush=True)
            assert gap < 1e-6 or s in ("sag", "saga")
            assert gap > -1e-12
    # 4. the bisection gives the first limit that reaches the target
    p = T.load("phishing")
    curve, first, why = T.library_curve(p, "lbfgs", [1e-2, 1e-3, 1e-6])
    for t, m in first.items():
        assert T.library_fit(p, "lbfgs", m)[1] <= t < T.library_fit(p, "lbfgs", m - 1)[1], (t, m)
    print("lbfgs on phishing: first limits", first, "from", len(curve), "fits;", why, flush=True)
    curve, first, _ = T.library_curve(p, "saga", [1e-2, 1e-3])
    for t, m in first.items():
        assert T.library_fit(p, "saga", m)[1] <= t < (T.library_fit(p, "saga", m - 1)[1] if m > 1 else 1.0), (t, m)
    print("saga on phishing: first epochs", first, flush=True)
    # 5. one problem from end to end, with a plugged entry, a targeted configuration, an absolute target; then export
    T.METHOD_DIRS = [PROTO, FAIR] + T.METHOD_DIRS
    T.LIB_TOTAL = T.LIB_NEXT = T.LIB_LONG = 1.0
    T.SEEDS, T.QUICK, T.LONG = T.SEEDS[:3], 20.0, 60.0
    item = plan(["mushrooms"])[0]
    item["entries"] = item["entries"][:2] + [
        {"stack": "compiled", "label": "gd", "entry": "adam/recognized/test_timing.py:entry_example", "cfg": {"lr": 0.01}},
        {"stack": "numpy", "label": "adam@0.001", "method": "adam", "name": "adam_star", "cfg": item["entries"][1]["cfg"], "targets": [1e-3]}] + [
        {"stack": "compiled", "label": m, "entry": T.COMPILED[m], "cfg": None, "name": m} for m in T.REGISTERED] + [
        {"stack": "compiled", "label": "pub_saga@0.01", "entry": T.COMPILED["rivals"], "name": "pub_saga", "track": "tuned", "targets": ["0.01"], "cfg": {"alg": "saga", "order": "passes", "b": 8, "step": 8.0, "out": 1}},
        {"stack": "compiled", "label": "own_lbfgs", "entry": T.COMPILED["solvers"], "name": "own_lbfgs", "track": "default", "cfg": {"method": "lbfgs", "repeats": 1}, "budget": 1000},
        {"stack": "compiled", "label": "nothing", "entry": "adam/recognized/test_timing.py:does_not_apply", "cfg": {}}]
    r = T.time_problem(item, {**T.machine(), "core": None})
    by = {e["label"]: e for e in r["entries"]}
    assert T.time_problem(dict(item, library=False, entries=item["entries"][-4:]), {**T.machine(), "core": None}, seconds=61.0)["seeds"] == 1, "a line ends before its job"
    assert r["left_out"] == {"nothing": "does not apply"} and "nothing" not in by and r["seeds"] == 3 and r["limit"] == min(300, round(T.LINE_SECONDS / len(item["entries"]), 1))
    assert set(by["grit"]["to"]) == {"0.01", "0.001", "1e-06"} and list(by["pub_saga@0.01"]["to"]) == ["0.01"] and by["own_lbfgs"]["to"]["1e-06"]["reached"] == 3
    assert {"ct_adam12c.py", "ct12.c", "_ct_adam12r.py", "rows.c", "solvers.c", "grit.py"} <= set(r["sha"]), sorted(r["sha"])
    assert list(by["adam@0.001"]["to"]) == ["0.001"] and set(by["ct_adam12"]["to"]) == set(by["ct_adam12r"]["to"]) == {"0.01", "0.001", "1e-06"}
    assert all(len(v["each"]) == 3 for e in r["entries"] for v in e.get("to", {}).values())
    assert not any(x["status"].startswith("NOT") for e in r["entries"] for x in e.get("runs", []))
    assert min(by["ct_adam12"]["reps"]) >= 3 and min(by["ct_adam12r"]["reps"]) >= 3 and by["gd"]["reps"] == [1, 1, 1]
    for label, name in ((T.NUMPY_OURS, T.NUMPY_OURS), ("ct_adam12", "ct_adam12c")):                                    # numpy, compiled
        one = T.harness.execute(T.fresh(T.load("mushrooms")), T.module(T.method_file(name)), None, 10, stop_gap=1e-6)
        p1 = by[label]["runs"][0]["points"][-1]                            # same run, whatever the caches and the checkpoints
        q = one["_rec"].points[-1]
        q = q[0] + (q[3] if label == "ct_adam12" else 0)                   # the compiled code counts every read of the rows, the numpy entry its gradients only
        assert abs(q - p1[0]) < 1e-3 and abs(one["final_gap_full"] / p1[2] - 1) < 1e-3, (label, q, one["final_gap_full"], p1)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "a.jsonl"
        f.write_text(json.dumps(r) + "\n" + json.dumps(dict(r, disturbed=True)) + "\n")
        assert not T.read([f])[("mushrooms", "main", "main")]["disturbed"] or r["disturbed"]
        sys.argv = ["timing.py", "export", str(f), "--to", str(Path(d) / "timing.jsonl")]
        T.main()
        lines = [json.loads(l) for l in open(Path(d) / "timing.jsonl")]
        assert {l["method"] for l in lines} >= {"ct_adam12r", "ct_adam12_compiled", "grit_compiled", "pub_saga_compiled", "own_lbfgs_compiled", "adam_star", "gd_compiled", "sklearn_lbfgs", "sklearn_liblinear"}
        assert {l["method"]: l["track"] for l in lines if l["method"] in ("grit_compiled", "pub_saga_compiled", "own_lbfgs_compiled")} == {"grit_compiled": "default", "pub_saga_compiled": "tuned", "own_lbfgs_compiled": "default"}
        assert [l["choice"] for l in lines if l["method"] == "pub_saga_compiled"] == [{"target": 1e-2, "unit": "seconds"}] and all("choice" not in l for l in lines if l["method"] == "own_lbfgs_compiled")
        assert [l["choice"]["target"] for l in lines if l["method"] == "adam_star"] == [1e-3]
        assert [(l["method"], l["track"], l["error"][:14]) for l in lines if "error" in l] == [("nothing_compiled", "default", "not applicable")], "an entry without any point is said in the exported lines"
        for c in ("table", "compare"):
            sys.argv = ["timing.py", c, str(f)] + ([str(f)] if c == "compare" else [])
            T.main()
    two = T.serve_all([{"name": "a", "targets": [1e-2]}, {"name": "a", "targets": ["0.001", "1e-06"]}, {"name": "b"}],
                      {"0.01": 1e-2, "0.001": 1e-3, "1e-06": 1e-6, "abs:0.0001": 2e-3})
    assert two[1]["targets"] == ["0.001", "1e-06", "abs:0.0001"] and "targets" not in two[2]
    two = T.serve_all([{"name": "a", "stack": k, "targets": [1e-3]} for k in ("numpy", "compiled")], {"0.001": 1e-3, "abs:0.0001": 2e-3})
    assert all(e["targets"] == ["0.001", "abs:0.0001"] for e in two), "each stack serves every target"
    test_items()
    # 6. the parts share the problems without loss
    P = [{"problem": f"p{i}", "weight": w} for i, w in enumerate((9, 1, 5, 5, 2, 7, 3))]
    parts = [T.part_of(P, f"{k}/3") for k in (1, 2, 3)]
    assert sorted(x["problem"] for q in parts for x in q) == sorted(x["problem"] for x in P)
    print("parts:", [sum(x["weight"] for x in q) for q in parts], "\nall tests passed")


if __name__ == "__main__":
    if sys.argv[1:2] == ["plan"]:
        Path(sys.argv[3]).write_text(json.dumps(plan(sys.argv[2].split(",")), indent=1))
    elif sys.argv[1:2] == ["items"]:
        test_items()
    else:
        tests()
