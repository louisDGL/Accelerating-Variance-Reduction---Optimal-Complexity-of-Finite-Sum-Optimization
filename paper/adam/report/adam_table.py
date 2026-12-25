"""python3 paper/adam/report/adam_table.py EVALUATOR_ROOT : tuned Adam, the best published variant of Adam and CT-Adam, passes to 1e-3
(stored results only, medians over ten seeds; Adam is measured at 1e-3 in the registered protocol)."""
import math, os, sys
sys.path.insert(0, "adam/bench")
import headline as H
VAR = "zm_adabelief zm_adan zm_adan2 zm_ademamix zm_adopt zm_adopt_clip zm_amsgrad zm_nadam zp_adahessian sf_sfadam zv_vradam zv_vradam_sr zv_mars".split()
SETS = "mushrooms phishing codrna shuttle ijcnn1 protein w8a seismic connect4 sensorless rcv1 realsim mnist".split()
for lam in ("main", "ill"):
    A, E = (H.Tree(r + "/adam/results/bench", "scaled", lam, 128).cells for r in (".", os.path.expanduser(sys.argv[1])))
    def med(C, d, m):
        c = C.get((d, m))
        if c is None or not c.get("tuned"): return None
        t = c["tuned"].get("0.001")
        return None if t is None else (t["med"] if t["reach"] else math.inf)
    r, print_ = [], lambda x: "lacks" if x is None else "fails" if x == math.inf else "%.2f" % x
    print(f"# lam {lam}, gap 1e-3: dataset | tuned Adam | best variant | CT-Adam | ratio to the better of the two")
    for d in SETS:
        a, c = med(A, d, "adam"), med(E, d, "ct_adam10")
        v = [(x, m) for m in VAR if (x := med(E, d, m)) is not None]
        b = min(v) if v else (None, "")
        q = min([x for x in (a, b[0]) if x is not None], default=None)
        if c and q and q < math.inf: r.append(c / q)
        print(d, "|", print_(a), "|", print_(b[0]), b[1] if b[0] != math.inf else "", f"({len(v)} run) |", print_(c), "|", "%.2f" % (c / q) if c and q and q < math.inf else "-")
    if r: print("better on", sum(x < 1 for x in r), "of", len(r), "where Adam or a variant reaches; geometric mean %.2f" % math.exp(sum(map(math.log, r)) / len(r)))
