"""cheapstop_sched: Ramp's proved stop (stopclock engine: grits.c + look.c, the report's certificate, unchanged) with another schedule of looks.
The proof is the same (a look reads every row at A and passes only if F(A) - D(table) <= tol (F(0) - D(table))); only WHEN the looks are tried changes.
  rule "rate":    after a failed look, the next look is placed where the measured rate predicts the bound will pass: the rate (decades per pass) is taken
                  from the engine's free first term |J + lam A|^2 / (2 lam), read at every quarter pass (no read of the rows), over the last pass, instead of
                  the default 1 decade per pass that stopclock uses before its second look.
  rule "quarter": a look at every quarter pass once the first term allows it; a failed look usually stops after max(64, n/32) rows (look.c's give-up).
  rule "old":     stopclock's own schedule (rate from the last two looks, 1 decade per pass before), for use with `give`.
  give: a look is abandoned as soon as the rows read so far estimate bound / limit > give (look.c uses 1.25; near misses between 1 and 1.25 then read
        every row). Done by calling look.c with tol * give / 1.25 and rescaling its answer; the pass test (all rows read, bound <= limit) is unchanged.
Returns the same as stopclock's grit.fit. Needs the stopclock engine folder (exploration copy), found under ~/adam-study-v2/explore/stopclock/eng."""
import importlib.util, os, time, ctypes as C
import numpy as np

_SC = os.path.join(os.path.expanduser("~"), "adam-study-v2", "explore", "stopclock", "eng", "grit.py")
_spec = importlib.util.spec_from_file_location("grit_stop_cs", _SC); G = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(G)


def fit(X, y, lam=None, seed=0, passes=300, tol=1e-3, rule="rate", give=1.25):
    X = X.tocsr(); y = np.asarray(y, np.int64)
    q = G._Data(X, y, lam); W = [np.zeros((q.K, q.d))]; ahead = G.ENGINES["ramp"]["ahead"](q.n, q.d, None)
    look = {"certified": None, "looks": 0, "looked": 0.0, "next": q.n, "span": np.log(max(q.K, 2)), "look_s": 0.0, "last": (0, 0.0)}; hist = {}
    q.table, q.room = np.empty(q.n if q.K == 2 else (q.n, q.K)), tol * np.log(max(q.K, 2))
    def tell(t, sec, A):
        W[0] = A; f1 = G.LAST["first term"]; hist[t] = f1
        if not np.isfinite(A).all(): return True
        if t >= look["next"] and f1 <= tol * look["span"]:
            c_ = time.perf_counter(); part, far, span = G._look(q, A, f1, tol * give / 1.25); far *= give / 1.25; look["look_s"] += time.perf_counter() - c_; look["looks"] += 1; look["looked"] += part
            if far <= 1: look["certified"] = float(far * tol); return True
            look["span"] = max(span, 1e-3 * np.log(q.K))
            if rule == "quarter": look["next"] = t + q.n // 4
            elif rule == "old":
                u, last = look["last"]; rate = 1.0 if not u else np.log10(last / far) * q.n / (t - u) if last > far else 0.1
                look["next"] = t + q.n * max(0.25, min(2.0, np.log10(max(far, 1.0)) / rate)); look["last"] = (t, far)
            else:
                old = [u for u in hist if u <= t - q.n + q.n // 8]; u = max(old) if old else None
                rate = np.log10(hist[u] / f1) * q.n / (t - u) if u is not None and hist[u] > f1 > 0 else 1.0
                look["next"] = t + q.n * max(0.25, min(2.0, np.log10(max(far, 1.0)) / max(rate, 0.1)))
        return (t + ahead) / q.n + look["looked"] >= passes
    L_ = G.lib(False, "ramp"); L_.grit_stop_take.restype = C.c_double; L_.grit_stop_take(); L_.grit_look_take.restype = C.c_double; L_.grit_look_take()
    G.call(q, {"engine": "ramp"}, seed, np.unique(np.maximum(1, np.ceil(np.arange(1, 4 * passes + 1) / 4 * q.n)).astype(np.int64)), tell); look.pop("next"); look.pop("span"); look.pop("last")
    look["table_s"] = L_.grit_stop_take(); look["look_c_s"] = L_.grit_look_take(); look["stop_c_s"] = G.LAST.get("seconds", 0.0) + look["table_s"] + look["look_c_s"]
    return W[0], dict(G.LAST, **look, reads=(G.LAST.get("visits", 0) + ahead) / q.n + look["looked"])
