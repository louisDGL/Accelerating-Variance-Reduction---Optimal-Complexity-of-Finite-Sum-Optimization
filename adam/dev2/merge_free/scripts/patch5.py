"""Builds _mf_engine5.py from _mf_engine4.py: a DETERMINISTIC FINISH of the matrix shapes (option polish_after).
Exact string replacements; each must match once."""
s = open("adam/bench/methods/_mf_engine4.py").read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old)
    s = s.replace(old, new)


rep('"live_floor": False, "clip_rel": 0.0, "clip_rel_beta": 0.99,',
    '"live_floor": False, "clip_rel": 0.0, "clip_rel_beta": 0.99,\n    "polish_after": 0.0, "polish_rows": 0.25, "polish_c1": 1e-4,')
# exponent-one operator of the matrix moment
rep('''            self.op = (E * (h + self.delta) ** -self.p) @ E.T
        elif self.shape == "blocks":''', '''            self.op = (E * (h + self.delta) ** -self.p) @ E.T
            self.E1, self.h1 = E, h                    # for the exponent-one step of the deterministic finish
        elif self.shape == "blocks":''')
rep('''            self.Ea, self.Eb = Ea, Eb
            self.den = (np.outer(a, h) + self.delta) ** -self.p
''', '''            self.Ea, self.Eb = Ea, Eb
            self.den = (np.outer(a, h) + self.delta) ** -self.p
            self.den1 = 1.0 / (np.outer(a, h) + self.delta)

    def apply_newton(self, M):
        """(V_hat + delta I)^(-1) M on the gauge subspace: the exponent-one (Newton-type) step of the deterministic
        finish, from the factorization in use (shapes "full" and "kron")."""
        Mr = self.Q.T @ M
        if self.shape == "full":
            Nr = (self.E1 @ ((self.E1.T @ Mr.ravel()) / (self.h1 + self.delta))).reshape(Mr.shape)
        else:
            Nr = self.Ea @ ((self.Ea.T @ Mr @ self.Eb) * self.den1) @ self.Eb.T
        return self.Q @ Nr
''')
# the finishing phase, entered at the top of the loop
rep('''    while not rec.stop and rec.room(b):
        in_burn = t < burn
        # ---- second moment, matrix shapes: fed on a geometric schedule (before the batch of this update)
''', '''    polish_after = float(o["polish_after"])
    while not rec.stop and rec.room(b):
        in_burn = t < burn
        if (polish_after > 0 and matrix and table and shape in ("full", "kron") and not in_burn
                and prob.grads >= polish_after * n):
            break                                      # the deterministic finish below takes over
        # ---- second moment, matrix shapes: fed on a geometric schedule (before the batch of this update)
''')
rep('''    diag["updates"] = t
    if matrix:
        diag["delta"] = mom.delta
''', '''    if (polish_after > 0 and matrix and table and shape in ("full", "kron") and not rec.stop
            and prob.grads >= polish_after * n):
        # ---- DETERMINISTIC FINISH (leaves Adam's recurrences: no first moment, exact gradients). From here on
        # every iteration is: the residuals of ALL the rows at W (one pass, charged; they are the table, exactly);
        # one more term of the second-moment recurrence from polish_rows * n rows drawn by the same law, with the
        # exact probabilities (no extra gradient; the Gram matrices are charged); the step W - t (V_hat + lam I)^-1
        # grad F(W), t = 1 halved until the Armijo test F(W - t N) <= F(W) - c1 t <grad, N> holds (each trial is
        # one pass, charged; the residuals of the accepted trial are the next table). F is computed from the
        # residuals: F = -(1/n) sum_i log p_{i, y_i} + (lam/2) |W|^2 with p = prob.probabilities(R).
        def objective(Rf, Wf):
            Pf = prob.probabilities(Rf)
            py = np.einsum("ij,ij->i", Pf, Pf - Rf)    # p_{i, y_i}: Pf - Rf is the one-hot label
            with np.errstate(divide="ignore"):
                return float(-np.log(py).mean() + 0.5 * lam * np.vdot(Wf, Wf)), Pf

        c1 = float(o["polish_c1"])
        s_pol = int(min(n, max(s_rows, round(float(o["polish_rows"]) * n))))
        Rf = prob.full_residuals(W) if rec.room(n) else None     # one pass, charged
        if Rf is not None:
            Fc, Pf = objective(Rf, W)
        while Rf is not None and not rec.stop and rec.room(n):
            G = prob.full_backproject(Rf) / n + lam * W
            kap[...] = np.maximum(1.0 - np.einsum("ij,ij->i", Pf, Pf), 0.0)
            if dfl > 0:                                # the exact diagonal of the curvature at W (no charge)
                if shape == "full":
                    PQ = Pf @ Qb
                    Cd[...] = Pf @ (Qb * Qb) - PQ * PQ
                    Dg[...] = prob.full_backproject(Cd, squared=True) / n
                else:
                    Dg[...] = prob.full_backproject(kap[:, None], squared=True)[0] / n
            a = (kap + float(o["law_lip"]) * kap.mean()) * rows2
            sa = float(a.sum())
            qlaw = np.full(n, 1.0 / n) if not sa > 0 else 0.5 / n + a * (0.5 / sa)
            C = np.cumsum(qlaw)
            draws = np.minimum(np.searchsorted(C, rng.random(s_pol) * C[-1], side="right"), n - 1)
            rows, cnt = np.unique(draws, return_counts=True)
            set_floor()
            mom.feed(rows, Pf[rows], cnt / (s_pol * n * qlaw[rows]))     # Gram matrices, charged
            diag["refreshes"] += 1
            N = mom.apply_newton(G)
            slope = float(np.vdot(G, N))
            tstep, ok = 1.0, False
            while rec.room(n):
                Wt = W - tstep * N
                Rt = prob.full_residuals(Wt)           # one pass, charged
                Ft, Pt = objective(Rt, Wt)
                if np.isfinite(Ft) and Ft <= Fc - c1 * tstep * slope:
                    ok = True
                    break
                tstep *= 0.5
                if tstep < 1e-6:
                    break
            if not ok:
                break
            W[...] = Wt
            Rf, Fc, Pf = Rt, Ft, Pt
            t += 1
            diag["polish_steps"] = diag.get("polish_steps", 0) + 1
            rec.after_update(W)
    diag["updates"] = t
    if matrix:
        diag["delta"] = mom.delta
''')
rep("_mf_engine4 (matrix): ", "_mf_engine5 (matrix): ", count=s.count("_mf_engine4 (matrix): "))
rep('"""Fourth engine of the lineage merge_free', '"""Fifth engine of the lineage merge_free: the fourth one with ONE addition to the matrix branch, the\nDETERMINISTIC FINISH (option polish_after, off by default; see the comment in run_curv).\nFourth engine of the lineage merge_free')
open("adam/bench/methods/_mf_engine5.py", "w").write(s)
print("ok", len(s.splitlines()))
