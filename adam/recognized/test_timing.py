#!/usr/bin/env python3
"""Tests of timing.py on opened datasets only.  python3 adam/recognized/test_timing.py          (under two minutes, one core)
  python3 adam/recognized/test_timing.py plan DATASETS OUT.json      the plan of the test jobs: ct_adam12, the Adam configurations timed in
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
        entries, seen = [{"stack": "numpy", "label": "ct_adam12", "method": "ct_adam12", "cfg": None}], {"ct_adam12", "ct_adam10"}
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


def entry_example(prob, cfg, seed, targets):
    """What a compiled or a PyTorch version must look like (here: gradient descent in numpy)."""
    import time
    W, pts, s = np.zeros((prob.K, prob.d)), [[0.0, 0.0, 1.0]], 0.0
    for k in range(1, 21):
        t0 = time.perf_counter()
        W -= cfg["lr"] * prob.value_and_grad(W)[1]
        s += time.perf_counter() - t0
        pts.append([k, s, (prob.objective(W) - prob.fref) / (prob.f0 - prob.fref)])
        if pts[-1][2] <= min(targets):
            break
    return pts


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
        {"stack": "numpy", "label": "adam@0.001", "method": "adam", "name": "adam_star", "cfg": item["entries"][1]["cfg"], "targets": [1e-3]}]
    r = T.time_problem(item, {**T.machine(), "core": None})
    by = {e["label"]: e for e in r["entries"]}
    assert list(by["adam@0.001"]["to"]) == ["0.001"] and set(by["ct_adam12"]["to"]) == {"0.01", "0.001", "1e-06"}
    assert all(len(v["each"]) == 3 for e in r["entries"] for v in e.get("to", {}).values())
    assert not any(x["status"].startswith("NOT") for e in r["entries"] for x in e.get("runs", []))
    assert min(by["ct_adam12"]["reps"]) >= 3 and by["gd"]["reps"] == [1, 1, 1]
    core_seed = T.harness.execute(T.fresh(T.load("mushrooms")), T.module(T.method_file("ct_adam12")), None, 10, stop_gap=1e-6)
    p1 = by["ct_adam12"]["runs"][0]["points"][-1]                          # same run, whatever the caches and the checkpoints
    assert abs(core_seed["passes"] - p1[0]) < 1e-3 and abs(core_seed["final_gap_full"] / p1[2] - 1) < 1e-3, (core_seed["final_gap_full"], p1)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "a.jsonl"
        f.write_text(json.dumps(r) + "\n" + json.dumps(dict(r, disturbed=True)) + "\n")
        assert not T.read([f])[("mushrooms", "main", "main")]["disturbed"] or r["disturbed"]
        sys.argv = ["timing.py", "export", str(f), "--to", str(Path(d) / "timing.jsonl")]
        T.main()
        lines = [json.loads(l) for l in open(Path(d) / "timing.jsonl")]
        assert {l["method"] for l in lines} >= {"ct_adam12", "adam_star", "gd_compiled", "sklearn_lbfgs", "sklearn_liblinear"}
        assert [l["choice"]["target"] for l in lines if l["method"] == "adam_star"] == [1e-3]
        for c in ("table", "compare"):
            sys.argv = ["timing.py", c, str(f)] + ([str(f)] if c == "compare" else [])
            T.main()
    two = T.serve_all([{"name": "a", "targets": [1e-2]}, {"name": "a", "targets": ["0.001", "1e-06"]}, {"name": "b"}],
                      {"0.01": 1e-2, "0.001": 1e-3, "1e-06": 1e-6, "abs:0.0001": 2e-3})
    assert two[1]["targets"] == ["0.001", "1e-06", "abs:0.0001"] and "targets" not in two[2]
    two = T.serve_all([{"name": "a", "stack": k, "targets": [1e-3]} for k in ("numpy", "compiled")], {"0.001": 1e-3, "abs:0.0001": 2e-3})
    assert all(e["targets"] == ["0.001", "abs:0.0001"] for e in two), "each stack serves every target"
    # the plan made from result files (invented lines on an opened suite)
    with tempfile.TemporaryDirectory() as d:
        import suite
        suite.RES = Path(d)
        (Path(d) / "libsvm").mkdir()
        cfg = {"lr": 0.1, "sched": "exp", "a": 0.9, "b": 32}
        lines = [{"problem": "lib_mushrooms", "lam_name": "main", "method": "saga", "track": "tuned", "cfg": {"lr": 1.0}}] + [
            {"problem": "lib_mushrooms", "lam_name": "main", "method": "adam_star", "track": "tuned", "cfg": dict(cfg, lr=0.1 if t > 1e-4 else 0.2),
             "choice": {"target": t, "unit": u}, "runs": [{"points": [[250.0 if t < 1e-4 else 7.0, 1.0, t]]}]} for t in (1e-2, 1e-3, 1e-6) for u in ("passes", "seconds")]
        (Path(d) / "libsvm" / "x.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        items = {}
        for kind in ("main", "published"):
            sys.argv = ["timing.py", "plan", "lib_mushrooms", "--kind", kind, "--methods", "saga,absent", "--plan", str(Path(d) / "p.json")]
            T.main()
            items[kind] = json.loads((Path(d) / "p.json").read_text())[0]
        e, labels = items["main"]["entries"], ["adam_star@0.01,0.001", "adam_star@1e-06"]
        assert [(x["stack"], x["label"]) for x in e if x["label"] != "ct_adam12"] == [(s, m) for m in labels for s in ("compiled", "numpy")], e
        assert [x["budget"] for x in e if x["label"] != "ct_adam12"] == [100, 100, 250, 250], "Adam's longer runs keep their length"
        assert ("numpy", "ct_adam12") in [(x["stack"], x["label"]) for x in e]
        assert [x["label"] for x in items["published"]["entries"]] == ["ct_adam12"] * (len(items["published"]["entries"]) - 1) + ["saga"] and not items["published"]["library"]
    # 6. the parts share the problems without loss
    P = [{"problem": f"p{i}", "weight": w} for i, w in enumerate((9, 1, 5, 5, 2, 7, 3))]
    parts = [T.part_of(P, f"{k}/3") for k in (1, 2, 3)]
    assert sorted(x["problem"] for q in parts for x in q) == sorted(x["problem"] for x in P)
    print("parts:", [sum(x["weight"] for x in q) for q in parts], "\nall tests passed")


if __name__ == "__main__":
    if sys.argv[1:2] == ["plan"]:
        Path(sys.argv[3]).write_text(json.dumps(plan(sys.argv[2].split(",")), indent=1))
    else:
        tests()
