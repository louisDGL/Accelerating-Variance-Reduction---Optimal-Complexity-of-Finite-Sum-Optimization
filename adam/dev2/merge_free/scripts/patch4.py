"""Builds _mf_engine4.py from _mf_engine3.py: the LIVE FLOOR of the matrix shapes (option live_floor).
Exact string replacements; each must match once."""
s = open("adam/bench/methods/_mf_engine3.py").read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old)
    s = s.replace(old, new)


rep('"pairs": 0, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,',
    '"pairs": 0, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,\n    "live_floor": False,')
# the diagonal of the floored V_hat at the last factorization
rep('''            h, E = np.linalg.eigh(Vd)
            h = np.maximum(h, 0.0)
            self.op = (E * (h + self.delta) ** -self.p) @ E.T
        elif self.shape == "blocks":''', '''            self.vref = Vd[di].copy()                  # diagonal used by this factorization (live floor)
            h, E = np.linalg.eigh(Vd)
            h = np.maximum(h, 0.0)
            self.op = (E * (h + self.delta) ** -self.p) @ E.T
        elif self.shape == "blocks":''')
rep('''            h, Eb = np.linalg.eigh(Bd)
            h = np.maximum(h, 0.0)
            self.Ea, self.Eb = Ea, Eb''', '''            self.vref = Bd[di].copy()                  # diagonal used by this factorization (live floor)
            self.amean = max(float(a.mean()), 1e-300)
            h, Eb = np.linalg.eigh(Bd)
            h = np.maximum(h, 0.0)
            self.Ea, self.Eb = Ea, Eb''')
rep('''    def apply(self, M):
        """(N, nu): N = (V_hat + delta I)^(-p) M on the gauge subspace (K x d), nu^2 = <M, (V_hat + delta I)^-1 M>."""''',
    '''    def live_scale(self, live):
        """LIVE FLOOR. The factorization in use was made at the last refresh with the diagonal vref (the sampled
        diagonal raised to the floor of that moment). `live` is the floor NOW (diag_floor times the exact diagonal
        of the curvature at the table points, which follows every row written). Where it has grown above vref the
        curvature of that coordinate is larger than the factorization knows, and the step would overshoot there:
        returns c with c^2 = ((vref + delta) / (max(vref, live) + delta))^p <= 1, one number per coordinate of the
        gauge-reduced matrix ("full") or per feature ("kron"); the step is then C P C m_hat with C = diag(c), which
        stays symmetric positive. Where the floor has not grown, c = 1 and nothing changes."""
        if self.shape == "full":
            c2 = (self.vref + self.delta) / (np.maximum(self.vref, live.ravel()) + self.delta)
            return (c2 ** (0.5 * self.p)).reshape(self.K1, self.d)
        c2 = (self.amean * self.vref + self.delta) / (self.amean * np.maximum(self.vref, live.ravel()) + self.delta)
        return (c2 ** (0.5 * self.p))[None, :]

    def apply(self, M, live=None):
        """(N, nu): N = (V_hat + delta I)^(-p) M on the gauge subspace (K x d), nu^2 = <M, (V_hat + delta I)^-1 M>.
        live (matrix shapes "full" and "kron"): the present floor, see live_scale."""''')
rep('''        Mr = self.Q.T @ M
        if self.shape == "full":
            Nr = (self.op @ Mr.ravel()).reshape(Mr.shape)
        else:
            Nr = self.Ea @ ((self.Ea.T @ Mr @ self.Eb) * self.den) @ self.Eb.T
''', '''        Mr = self.Q.T @ M
        c = self.live_scale(live) if live is not None else None
        if c is not None:
            Mr = Mr * c
        if self.shape == "full":
            Nr = (self.op @ Mr.ravel()).reshape(Mr.shape)
        else:
            Nr = self.Ea @ ((self.Ea.T @ Mr @ self.Eb) * self.den) @ self.Eb.T
        if c is not None:
            Nr = Nr * c
''')
rep('''            N, nu = mom.apply(mh)
''', '''            live = None
            if o["live_floor"] and dfl > 0 and shape in ("full", "kron") and not in_burn:
                live = dfl * Dg if shape == "full" else dfl * Dg / max(float(kap.mean()), 1e-300)
            N, nu = mom.apply(mh, live)
''')
# ---- clipping radius relative to the running mean of the step lengths (option clip_rel)
rep('"live_floor": False,', '"live_floor": False, "clip_rel": 0.0, "clip_rel_beta": 0.99,')
rep("""    t, pos = 0, 0                                      # pos: rows of the current permutation already visited
""", """    t, pos = 0, 0                                      # pos: rows of the current permutation already visited
    crel, cbeta = float(o["clip_rel"]), float(o["clip_rel_beta"])
    len_ema, len_k = 0.0, 0                            # running mean of the lengths of the steps taken (clip_rel)
""")
rep("""                ln = mom.sigma_norm(N) if o["clip_norm"] == "sigma" else nu
                if eta * ln > rho:                     # the length of the step actually taken
                    eta = rho / ln
                    diag["clipped"] += 1
""", """                ln = mom.sigma_norm(N) if o["clip_norm"] == "sigma" else nu
                if crel > 0 and len_k > 0 and not in_burn:
                    # RELATIVE RADIUS: a step is not allowed to be longer than clip_rel times the running mean
                    # (memory clip_rel_beta, bias-corrected) of the lengths of the steps taken so far: a scalar
                    # first moment of the step length used as a trust radius against the bursts of the estimator
                    rho = min(rho, crel * len_ema / (1.0 - cbeta ** len_k))
                if eta * ln > rho:                     # the length of the step actually taken
                    eta = rho / ln
                    diag["clipped"] += 1
                if crel > 0 and not in_burn:
                    len_ema = cbeta * len_ema + (1.0 - cbeta) * eta * ln
                    len_k += 1
""")
rep("_mf_engine3 (matrix): ", "_mf_engine4 (matrix): ", count=s.count("_mf_engine3 (matrix): "))
rep('"""Third engine of the lineage merge_free', '"""Fourth engine of the lineage merge_free: the third one (_mf_engine3.py, submission 1223-225911) with ONE\naddition to the matrix branch, the LIVE FLOOR (option live_floor, off by default; MatrixMoment.live_scale).\nThird engine of the lineage merge_free')
open("adam/bench/methods/_mf_engine4.py", "w").write(s)
print("ok", len(s.splitlines()))
