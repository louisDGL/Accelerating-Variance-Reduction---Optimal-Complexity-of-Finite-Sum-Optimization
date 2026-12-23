"""Builds _mf_engine2.py from _mf_engine.py: adds the shape "blocks" (one d x d matrix per class) to the matrix
branch. Exact string replacements; each must match once."""
p = "adam/bench/methods/_mf_engine2.py"
s = open("adam/bench/methods/_mf_engine.py").read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old)
    s = s.replace(old, new)


rep('o["shape"] not in ("diag", "full", "kron", "auto")', 'o["shape"] not in ("diag", "full", "kron", "blocks", "auto")')
rep('''    """V in the gauge basis Q (K x (K-1)): shape "full" ((K-1) d square) or "kron" (A (x) B)."""''',
    '''    """V in the gauge basis Q (K x (K-1)): shape "full" ((K-1) d square) or "kron" (A (x) B); or, shape "blocks",
    in the natural basis: one d x d matrix per class, V_c = sum_i w_i p_ic (1 - p_ic) x_i x_i^T, the diagonal
    blocks of the model-label second moment (the off-diagonal blocks -p_ia p_ic x_i x_i^T are dropped); K weighted
    Gram matrices per refresh; the step is projected on the gauge subspace."""''')
rep('''        if shape == "full":
            D = self.K1 * self.d
            self.V = np.zeros((D, D))
            self.op = None
        else:
            self.A, self.B = np.zeros((self.K1, self.K1)), np.zeros((self.d, self.d))''',
    '''        if shape == "full":
            D = self.K1 * self.d
            self.V = np.zeros((D, D))
            self.op = None
        elif shape == "blocks":
            self.V = np.zeros((prob.K, self.d, self.d))
            self.op = None
        else:
            self.A, self.B = np.zeros((self.K1, self.K1)), np.zeros((self.d, self.d))''')
rep('''        if self.shape == "full":
            return 2 * self.V.size + self.d * self.d
        return''', '''        if self.shape in ("full", "blocks"):
            return 2 * self.V.size + self.d * self.d
        return''')
rep('''        b2 = self.beta2
        if self.shape == "full":
            self.V *= b2''', '''        b2 = self.beta2
        if self.shape in ("full", "blocks"):
            self.V *= b2''')
rep('''            self.V0 = S.reshape(K1 * d, K1 * d).copy()
            self._average(S.reshape(K1 * d, K1 * d))
        else:
            self._average(None, np.eye(K1) / K, self.Sigma.copy())''',
    '''            self.V0 = S.reshape(K1 * d, K1 * d).copy()
            self._average(S.reshape(K1 * d, K1 * d))
        elif self.shape == "blocks":                   # p_ic (1 - p_ic) = (1/K)(1 - 1/K) for every row and class
            self._average(np.tile(((1.0 / K) * (1.0 - 1.0 / K)) * self.Sigma, (K, 1, 1)))
        else:
            self._average(None, np.eye(K1) / K, self.Sigma.copy())''')
rep('''            self._average(S.reshape(K1 * d, K1 * d))
        else:
            Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ''',
    '''            self._average(S.reshape(K1 * d, K1 * d))
        elif self.shape == "blocks":
            S = np.empty((prob.K, d, d))
            for c in range(prob.K):
                S[c] = prob.weighted_gram(idx, w * P[:, c] * (1.0 - P[:, c]))   # len(idx)/n matrix passes, charged
            self._average(S)
        else:
            Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ''')
rep('''            h, E = np.linalg.eigh(Vd)
            h = np.maximum(h, 0.0)
            self.op = (E * (h + self.delta) ** -self.p) @ E.T
        else:''', '''            h, E = np.linalg.eigh(Vd)
            h = np.maximum(h, 0.0)
            self.op = (E * (h + self.delta) ** -self.p) @ E.T
        elif self.shape == "blocks":
            Kc, d = self.prob.K, self.d
            if self.op is None:
                self.op = np.empty((Kc, d, d))
            di = np.arange(d)
            for c in range(Kc):
                Vd = self.V[c] * corr
                if self.floor is not None:             # blind coordinates of the sample: the table's diagonal
                    Vd[di, di] = np.maximum(Vd[di, di], self.floor[c])
                h, E = np.linalg.eigh(Vd)
                h = np.maximum(h, 0.0)
                self.op[c] = (E * (h + self.delta) ** -self.p) @ E.T
        else:''')
rep('''        Mr = self.Q.T @ M
        if self.shape == "full":''', '''        if self.shape == "blocks":
            N = np.einsum("cij,cj->ci", self.op, M)
            N -= N.mean(axis=0, keepdims=True)         # the gauge subspace
            return N, math.sqrt(max(float(np.vdot(N, N)), 0.0))
        Mr = self.Q.T @ M
        if self.shape == "full":''')
rep('''    matrix = shape in ("full", "kron")''', '''    matrix = shape in ("full", "kron", "blocks")''')
rep('''        if shape == "full":                            # c_ia = [Q^T (diag(p_i) - p_i p_i^T) Q]_aa; 1/K at W_0
            Cd = np.full((n, K - 1), 1.0 / K)
            Dg = np.tile(colms / K, (K - 1, 1))
            mem += n * (K - 1) + (K - 1) * d
        else:''', '''        if shape == "full":                            # c_ia = [Q^T (diag(p_i) - p_i p_i^T) Q]_aa; 1/K at W_0
            Cd = np.full((n, K - 1), 1.0 / K)
            Dg = np.tile(colms / K, (K - 1, 1))
            mem += n * (K - 1) + (K - 1) * d
        elif shape == "blocks":                        # c_ic = p_ic (1 - p_ic); (1/K)(1 - 1/K) at W_0
            Cd = np.full((n, K), (1.0 / K) * (1.0 - 1.0 / K))
            Dg = np.tile(colms * ((1.0 / K) * (1.0 - 1.0 / K)), (K, 1))
            mem += n * K + K * d
        else:''')
rep('''        if shape == "full":
            PQ = Pr @ Qb
            cn = Pr @ (Qb * Qb) - PQ * PQ
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        else:''', '''        if shape == "full":
            PQ = Pr @ Qb
            cn = Pr @ (Qb * Qb) - PQ * PQ
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        elif shape == "blocks":
            cn = Pr * (1.0 - Pr)
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        else:''')
rep('''            if shape == "full":
                mom.floor = dfl * Dg
            else:''', '''            if shape in ("full", "blocks"):
                mom.floor = dfl * Dg
            else:''')
# ---- cost-aware refresh clock
rep('"law_metric": "euclid", "law_rank": 8, "law_rank_rule": False,\n}',
    '"law_metric": "euclid", "law_rank": 8, "law_rank_rule": False,\n    "refresh_cost": 0.0,\n}')
rep("""    cap = max(1, int(round(float(o["refresh_cap"]) * period)))
""", """    cap = max(1, int(round(float(o["refresh_cap"]) * period)))
    if matrix and float(o["refresh_cost"]) > 0:
        # cost-aware clock: two refreshes are never closer than refresh_cost times the cost of one refresh, counted
        # in passes (a refresh costs grams * s_rows / n matrix passes), once the geometric start is over: the matrix
        # passes then grow at most 1/refresh_cost times as fast as the gradient passes
        grams = K * (K - 1) // 2 if shape == "full" else (K if shape == "blocks" else 1)
        cap = max(cap, int(round(float(o["refresh_cost"]) * (grams * s_rows / n) * period)))
""")
# ---- header of the second engine
rep('"""Engine of the lineage merge_free (second round of the Adam study; not a method file: no SPEC). Development code',
    '"""Second engine of the lineage merge_free (second round of the Adam study; not a method file: no SPEC). It is\n'
    '_mf_engine.py (submission 1223-224321) with two additions to the matrix branch, both switches that are off by\n'
    'default: the COST-AWARE REFRESH CLOCK (option refresh_cost) and the shape "blocks" (tried, not selected).\n'
    'Development code')
rep("""Dispatcher: run_mf(prob, cfg, seed, rec, opts) at the end of the file.""",
    """Additions of this second engine (matrix branch):
  refresh_cost  c > 0: two refreshes of V are never closer than c times the cost of one refresh counted in passes
                (a refresh costs grams * rows / n matrix passes; grams = K (K-1)/2 for "full", 1 for "kron", K for
                "blocks"), i.e. the cap on the distance between refreshes is max(refresh_cap, c * cost) passes. Past
                the geometric start the matrix passes then grow at most 1/c times as fast as the gradient passes.
                0: the cap refresh_cap alone (the first engine).
  shape "blocks" one d x d matrix per class in the natural basis, V_c = sum_i w_i p_ic (1 - p_ic) x_i x_i^T (the
                class-diagonal blocks of the model-label second moment; K weighted Gram matrices per refresh), the
                step projected on the gauge subspace. Reached only through cfg["_mf_shape"] = "blocks" (ablations).

Dispatcher: run_mf(prob, cfg, seed, rec, opts) at the end of the file.""")
rep('"_mf_engine (matrix): ', '"_mf_engine2 (matrix): ', count=s.count('"_mf_engine (matrix): '))
open(p, "w").write(s)
print("ok", len(s.splitlines()))
