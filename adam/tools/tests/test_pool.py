# Unit tests of the pool, the lane and the caps of cluster.py on constructed node lists: no job is submitted or changed.
# Run from the repository root: python3 adam/tools/tests/test_pool.py
import os, sys, json, tempfile
os.environ["ADAM_DEV_BASE"] = tempfile.mkdtemp()
sys.path.insert(0, "adam/tools")
import cluster as c
calls = []; jobs = []
c.my_jobs = lambda: jobs
c.sh = lambda cmd: calls.append(cmd) or ""
def n(name, cpus=28, others=0, own=0, series=0, up=True, free=40000):
    return dict(name=name, cpus=cpus, load=others + own, free_mb=free, state="idle", up=up, own=own, series=series,
                others=others, spare=max(0, cpus - own - others), ok=False)
A = [n(f"a{i:02d}") for i in range(20)] + [n(f"b{i:02d}", cpus=16) for i in range(10)]
p1 = c.pool(A); f1 = c.fast_machines()
assert len(p1) == 12 and all(x[0] == "a" for x in p1) and len(f1) == c.FAST and set(f1) <= set(p1)
jobs = [["1", "adam-bench-C-x-0", "PENDING", "0:00", "1:00", "8", ""], ["2", "adam-dev-thinned-A-x-0", "PENDING", "0:00", "1:00", "8", ""],
        ["3", "adam-dev-evaluator-B-x-0", "PENDING", "0:00", "1:00", "8", ""], ["4", "adam-orch-1", "PENDING", "0:00", "1:00", "1", ""]]
def allowed(jid):
    line = [x for x in calls if f"JobId={jid} " in x][-1]
    ex = set(line.split("ExcNodeList=")[1].strip("'").split(","))
    return {x["name"] for x in cur} - ex
cur = [dict(x) for x in A]; ix = {x["name"]: x for x in cur}
ix[p1[0]].update(others=25, spare=3); ix[p1[1]].update(up=False); ix[p1[2]].update(others=16, own=8, series=8, spare=4)
ix[p1[5]].update(others=9, own=16, series=16, spare=3)
p2 = c.pool(cur); f2 = c.fast_machines(); d = json.load(open(c.POOL_FILE))
assert len(p2) == 12 and p1[0] not in p2 and p1[1] not in p2 and p1[2] in p2 and p1[5] in p2
assert d["busy"] == [p1[2]] and p1[2] not in f2 and len(f2) == 4 and set(f2) <= set(p2)
assert allowed(1) == set(p2) - {p1[2]} - set(f2) == allowed(3), (allowed(1), p2, f2)
assert allowed(2) == set(p2) - {p1[2]} == allowed(4)
calls.clear(); c.pool(cur); assert not calls                      # nothing changed: nothing is touched
ix[p1[2]].update(others=5, spare=15); c.pool(cur); assert json.load(open(c.POOL_FILE))["busy"] == [p1[2]] and not calls
ix[p1[2]].update(others=2, spare=18); c.pool(cur); assert json.load(open(c.POOL_FILE))["busy"] == [] and allowed(1) == set(p2) - set(f2)
c.pool(cur, lane=0); assert c.fast_machines() == [] and allowed(1) == set(p2)
c.pool(cur, lane=2); assert len(c.fast_machines()) == 2 and allowed(1) == set(p2) - set(c.fast_machines())
c.pool(cur, lane=2, prefer=[p2[7], p2[8]]); assert c.fast_machines() == [p2[7], p2[8]]
c.pool(cur); assert len(c.fast_machines()) == 2                   # the size of the lane is kept
C = [n(f"a{i:02d}", own=8, series=8) for i in range(14)]           # more machines held than allowed: nothing is added
p3 = c.pool(C); assert len(p3) == 14 and not (set(p3) - {x["name"] for x in C})
E = [n("a00", others=14), n("a01", others=12, own=8, series=8)] + [n(f"a{i:02d}") for i in range(2, 9)]
os.remove(c.POOL_FILE); json.dump({"machines": ["a00", "a01"]}, open(c.POOL_FILE, "w")); p5 = c.pool(E)
assert "a00" not in p5 and "a01" in p5 and len(p5) == 8, p5         # loaded and without our jobs: it leaves at once
D = [n(f"a{i:02d}", others=20) for i in range(5)] + [n(f"b{i:02d}", cpus=16) for i in range(4)]
os.remove(c.POOL_FILE); p4 = c.pool(D); assert sorted(p4) == ["b00", "b01", "b02", "b03"], p4
before = open(c.POOL_FILE).read(); c.pool([]); c.pool([], lane=3); assert open(c.POOL_FILE).read() == before   # sinfo silent: kept
# caps: the two groups are counted apart, the relay never counts
c.minutes_left = lambda now=None: 500
assert c.is_series("bench-C-x") and c.is_series("adam-dev-evaluator-A-y-1") and not c.is_series("dev-speed-A") and not c.is_series(None)
assert len(c.counted_jobs("bench-x")) == 2 and len(c.counted_jobs("probe")) == 1
assert c.cap("bench-x") == 48 and c.cap("dev-thinned-A") == 24 and c.cap("x", short=True) == 32
c.minutes_left = lambda now=None: 0
assert c.cap("bench-x") == 0 and c.cap("x", short=True) == 0
print("pool, lane and caps: all constructed cases pass")
