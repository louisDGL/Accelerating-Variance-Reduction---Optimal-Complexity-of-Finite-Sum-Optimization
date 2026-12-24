
import sys, os, json
sys.path.insert(0, "work"); import scr, inst, core, run
import multiprocessing as mp
def f(a):
    k, c = a; pr = scr.getp(k); mod = run.load_method("sn_tay"); tr = []
    rec = scr.Rec(pr, 1e-6, budget=int(os.environ.get("BUD", 25)))
    c2 = dict(c); c2["_trace"] = tr
    mod.run(pr, c2, 0, rec); rec.finish()
    out = [f"== {k} {json.dumps(c)} final {rec.points[-1][:4]}", "t passes gap theta |N|S |step|S err2/act2 maxdlogit wmean trH"]
    st = max(1, len(tr) // 45)
    for r in tr[::st]: out.append(f"{r[0]:5d} {r[1]:6.2f} {r[2]/(pr.f0-pr.fref):9.2e} {r[3]:5.2f} {r[4]:8.3g} {r[5]:6.3f} {r[6]/max(r[7],1e-300):8.3f} {r[8]:7.2f} {r[9]:8.3g} {r[10]:8.3g}")
    return "\n".join(out)
if __name__ == "__main__":
    T = [(k, json.loads(c)) for k in sys.argv[1].split(",") for c in sys.argv[2:]]
    with mp.Pool(4) as p:
        for r in p.imap(f, T): print(r, flush=True)
