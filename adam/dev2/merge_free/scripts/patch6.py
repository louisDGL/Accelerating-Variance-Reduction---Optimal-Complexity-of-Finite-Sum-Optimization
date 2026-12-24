"""Builds _mf_engine6.py from _mf_engine4.py. Two changes, each an exact string replacement that must match once:
(1) matrix branch: option xg (default 0.0 = off; taken from zm_mf_xg of the lineage zoo_momentum): the first moment
    is fed with the extrapolated estimator g_t + xg (g_t - g_{t-1});
(2) diagonal branch: the table statistic Q is a running sum of differences of non-negative terms; rounding can
    leave it slightly negative, and a negative second moment gives NaN under the square root. It is clipped at 0
    where it enters the second moment (seen by the lineage merge_strict on realsim at lam ill)."""
s = open("adam/bench/methods/_mf_engine4.py").read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old)
    s = s.replace(old, new)


rep('"""Fourth engine of the lineage merge_free:',
    '''"""Sixth engine of the lineage merge_free: the fourth one (_mf_engine4.py, submission 1223-231758) with (1) the
option xg of the matrix branch (extrapolated estimator in the first moment, g_t + xg (g_t - g_{t-1}); 0 = off;
idea and derivation: zm_mf_xg of the lineage zoo_momentum, NAdam with constant mu rewritten inside Adam's first
recurrence) and (2) the table statistic of the diagonal branch clipped at 0 where it enters the second moment
(rounding of a running sum of differences). Built by scripts/patch6.py. Docstring of the fourth engine follows.
Fourth engine of the lineage merge_free:''')
rep('"live_floor": False, "clip_rel": 0.0, "clip_rel_beta": 0.99,',
    '"live_floor": False, "clip_rel": 0.0, "clip_rel_beta": 0.99, "xg": 0.0,')
rep('''        # ---- first moment
        t1 = t + 1
        m *= b1
        m += (1 - b1) * g
''', '''        # ---- first moment
        t1 = t + 1
        m *= b1
        if xg > 0:                                     # extrapolated estimator g + xg (g - g_prev); g_prev = g at t = 0
            if g_prev is None:
                g_prev = g.copy()
            m += (1 - b1) * (g + xg * (g - g_prev))
            g_prev[...] = g
        else:
            m += (1 - b1) * g
''')
rep('''    crel, cbeta = float(o["clip_rel"]), float(o["clip_rel_beta"])
''', '''    crel, cbeta = float(o["clip_rel"]), float(o["clip_rel_beta"])
    xg, g_prev = float(o["xg"]), None
''')
rep('''            S = Q * (n / n_seen)
''', '''            S = np.maximum(Q, 0.0) * (n / n_seen)      # Q >= 0 in exact arithmetic; rounding may leave -1e-20
''')
open("adam/bench/methods/_mf_engine6.py", "w").write(s)
print("written", len(s.splitlines()), "lines")
