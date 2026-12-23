"""Builds adam/bench/methods/_cc_curv.py from the engine _curv.py of the lineage design_adam_curv (work/_curv_orig.py,
the file of its submission) by exact textual replacements. Reads and writes files only."""
import os
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "_curv_orig.py")).read()
n_rep = 0


def rep(old, new, count=1):
    global src, n_rep
    assert src.count(old) == count, (src.count(old), old[:80])
    src = src.replace(old, new)
    n_rep += 1


rep('''"""Engine of the second-round candidate `adam_curv` and of its ablation ladder: Adam whose second moment is fed by
curvature. It is not a method file (no SPEC). Development code (protocol, Amendments 4 and 5): nothing here is a
published algorithm as a whole.
''', '''"""Engine of the lineage `cheapcurv` (second round): the engine `_curv.py` of the lineage design_adam_curv (Adam
whose second moment is fed by curvature) with a cheaper curvature feed. It is not a method file (no SPEC).
Development code (protocol, Amendments 4 to 6). Everything below the next paragraph is the docstring of `_curv.py`,
whose code is unchanged when the four new switches keep their default values (checked numerically: same iterates).

NEW SWITCHES OF THIS FILE (the cost of the second moment; all charges are those of prob.weighted_gram and
prob.residuals, nothing is charged by hand):

  pairs      0: the sampled term S is built as in `_curv.py` (shape "full": K (K-1)/2 weighted Gram matrices on all
             the curvature rows; shape "blocks": K of them). m > 0: the EDGE FORM. For one row,
                 diag(p) - p p^T = sum over the pairs of classes a < c of p_a p_c (e_a - e_c)(e_a - e_c)^T
             (exact: a weighted graph Laplacian on the classes; proved in two lines, see `edge_terms`), so the
             curvature of the row is a sum of K (K-1)/2 positive terms of total weight (1 - |p|^2)/2. For every
             curvature row at most m pairs are kept in expectation: the pair (a, c) of row i is kept with
             probability pi = min(1, u/theta_i), u = p_ia p_ic, theta_i = (sum of the u of the row)/m, and enters
             with the weight u/pi = max(u, theta_i) (thresholded sampling: unbiased, every kept weight is positive,
             so the sampled term stays positive semi-definite and keeps the gauge null space; a pair that carries
             more than 1/m of the row is always kept, with its exact weight). The Gram matrix of the pair (a, c) is
             computed on the rows that kept it only: the charge of a refresh is (number of kept (row, pair)
             items)/n matrix passes, at most m s/n in expectation instead of K (K-1)/2 * s/n. K = 2 has one pair:
             the edge form is then the form of `_curv.py`.
  shape      new value "blocks": V is K matrices of size d x d, block k the exponential average of
             sum_i w_i p_ik (1 - p_ik) x_i x_i^T (the class-diagonal blocks of the curvature; the choice of the
             lineage design_adam_matrix, engine `_amat.py`, option cls "blocks"). The step of row k is
             (blk_mult * V_hat_k + lam I)^(-p) m_hat_k, then the gauge projection; blk_mult = 2 because
             diag(p) - p p^T <= 2 diag(p_k (1 - p_k)) (the bound of `_amat.py`). In the edge form the Gram matrix of
             the pair (a, c) is added to the blocks a and c.
  big_shape  what shape "auto" gives when (K-1) d > full_max: "kron" (`_curv.py`) or "blocks".
  rows_dim   how many curvature rows s a refresh draws. "matrix" (`_curv.py`): s = max(rows, rows_mult * D), D the
             side of the matrix estimated ((K-1) d for "full", d otherwise). "feature": s = max(rows, rows_mult * d)
             for every shape. "rank": s = max(rows, rows_mult * D / r), r the rank that one row brings to the matrix,
             min(K-1, pairs) in the edge form ("full"), K-1 with pairs = 0; for "blocks" in the edge form a row
             feeds 2 pairs of the K blocks and s = max(rows, rows_mult * d * max(1, K/(2 pairs))).
  lazy_tol   0: every scheduled refresh is made (`_curv.py`). tol > 0: a scheduled refresh is SKIPPED (no gradient,
             no Gram matrix, V keeps its value) when the stored probabilities have not moved since the last refresh
             made: drift = sum_i |x_i|^2 |kappa_i - kappa_i^ref| / sum_i |x_i|^2 kappa_i^ref < tol, kappa_i = 1 -
             |p_i|^2 at the table point of row i (kept up to date by the table at no charge), kappa^ref its copy
             at the last refresh made. Needs a table. When refreshes are skipped until the end, V is frozen from
             that point: the description of a method that uses it must say so (protocol A5.1 b).

The functions `edge_terms` and `curvature_term` below are the curvature module on its own: they build one sampled
term S from rows, probabilities and weights, and can be imported by another engine.

--- docstring of `_curv.py` ---
Engine of the second-round candidate `adam_curv` and of its ablation ladder: Adam whose second moment is fed by
curvature. It is not a method file (no SPEC). Development code (protocol, Amendments 4 and 5): nothing here is a
published algorithm as a whole.
''')

rep('''    "law_metric": "euclid", "law_rank": 8, "law_rank_rule": False,
}''', '''    "law_metric": "euclid", "law_rank": 8, "law_rank_rule": False,
    "pairs": 0, "big_shape": "kron", "rows_dim": "matrix", "lazy_tol": 0.0, "blk_mult": 2.0,
}''')
rep('''if o["second"] not in ("grad2", "curv") or o["shape"] not in ("diag", "full", "kron", "auto"):''',
    '''if o["second"] not in ("grad2", "curv") or o["shape"] not in ("diag", "full", "kron", "auto", "blocks"):''')
rep('''    if o["schedule"] not in ("const", "geom", "inv"):
        raise KeyError("_curv: schedule not known")
    return o
''', '''    if o["schedule"] not in ("const", "geom", "inv"):
        raise KeyError("_curv: schedule not known")
    if o["big_shape"] not in ("kron", "blocks") or o["rows_dim"] not in ("matrix", "feature", "rank"):
        raise KeyError("_cc_curv: big_shape or rows_dim not known")
    if float(o["lazy_tol"]) > 0 and o["estimator"] == "minibatch":
        raise KeyError("_cc_curv: lazy_tol reads the table")
    return o


# ---------------------------------------------------------------------------------------------------------------
# The curvature module (usable on its own). One sampled term of the second moment,
#     S = sum_i w_i (diag(p_i) - p_i p_i^T) (x) x_i x_i^T        (softmax regression: Fisher matrix = Hessian),
# from rows idx, their probabilities P (len(idx) x K, rows of the simplex) and weights w (they sum to one, exactly
# or in expectation). The only access to the data is prob.weighted_gram (len(rows)/n matrix passes per call).
# ---------------------------------------------------------------------------------------------------------------
def edge_terms(P, w, pairs, rng):
    """The edge form of the class factor. Identity (proved): for p in the simplex,
        diag(p) - p p^T = sum_{a < c} p_a p_c (e_a - e_c)(e_a - e_c)^T,
    since the right side has the entry -p_a p_c off the diagonal and sum_{c != a} p_a p_c = p_a (1 - p_a) on it.
    Returns (ia, ic, keep, Wt): the L = K (K-1)/2 pairs (ia[l], ic[l]), the boolean array keep (len(P) x L) of the
    (row, pair) items kept and their weights Wt (to be read where keep is True). pairs <= 0 or pairs >= L: every
    item of positive weight, exact weights w_i p_ia p_ic. Otherwise thresholded sampling with at most `pairs` items
    per row in expectation: item kept with probability min(1, u/theta_i), theta_i = (row sum of u)/pairs, weight
    max(u, theta_i): unbiased (E[weight * kept] = u) and every weight is positive."""
    K = P.shape[1]
    ia, ic = np.triu_indices(K, 1)
    U = (P[:, ia] * P[:, ic]) * np.asarray(w)[:, None]
    if pairs <= 0 or pairs >= len(ia):
        return ia, ic, U > 0, U
    theta = U.sum(axis=1) / float(pairs)
    draw = rng.random(U.shape)
    keep = (draw * theta[:, None] < U)                 # probability min(1, u/theta); never for u = 0
    return ia, ic, keep, np.maximum(U, theta[:, None])


def curvature_term(prob, idx, P, w, shape="full", pairs=0, rng=None, Q=None):
    """One sampled term S (see above) and the number of (row, Gram) items charged.
    shape "full":   ((K-1) d square) in the orthonormal gauge basis Q = core.gauge_basis(K); entry [(a, j), (c, l)].
    shape "blocks": (K, d, d), block k = sum_i w_i p_ik (1 - p_ik) x_i x_i^T (class-diagonal blocks, class basis).
    shape "kron":   the pair (A, B) of `_curv.py`: A = sum_i w_i Q^T (diag(p_i) - p_i p_i^T) Q, B = sum_i w_i
                    kappa_i x_i x_i^T / sum_i w_i kappa_i (one Gram matrix).
    pairs = 0: all the pairs on all the rows (K (K-1)/2 Gram matrices for "full", K for "blocks"). pairs = m > 0:
    the edge form of `edge_terms`, at most m items per row in expectation (rng: a numpy Generator)."""
    idx, w = np.asarray(idx), np.asarray(w, dtype=float)
    K, d = P.shape[1], prob.d
    K1 = K - 1
    if Q is None:
        Q = core.gauge_basis(K)
    items = 0
    if shape == "kron":
        PQ = P @ Q
        Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ
        wk = w * np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)
        kbar = float(wk.sum())
        Bm = prob.weighted_gram(idx, wk)
        if kbar > 0:
            Bm /= kbar
        return (Ar, Bm), len(idx)
    if pairs <= 0 and shape == "full":                 # the form of `_curv.py`: K (K-1)/2 Gram matrices in the basis Q
        PQ = P @ Q
        S = np.empty((K1, d, K1, d))
        for a in range(K1):
            for c in range(a, K1):
                wa = w * ((P * (Q[:, a] * Q[:, c])).sum(axis=1) - PQ[:, a] * PQ[:, c])
                Bm = prob.weighted_gram(idx, wa)
                items += len(idx)
                S[a, :, c, :] = Bm
                if c != a:
                    S[c, :, a, :] = Bm
        return S.reshape(K1 * d, K1 * d), items
    if pairs <= 0 and shape == "blocks":               # K Gram matrices
        S = np.empty((K, d, d))
        for k in range(K):
            S[k] = prob.weighted_gram(idx, w * P[:, k] * (1.0 - P[:, k]))
            items += len(idx)
        return S, items
    ia, ic, keep, Wt = edge_terms(P, w, pairs, rng)
    T = np.zeros((K1, K1, d, d)) if shape == "full" else np.zeros((K, d, d))
    for l in range(len(ia)):
        sel = np.flatnonzero(keep[:, l])
        if not len(sel):
            continue
        G = prob.weighted_gram(idx[sel], Wt[sel, l])   # len(sel)/n matrix passes, charged
        items += len(sel)
        if shape == "full":
            q = Q[ia[l]] - Q[ic[l]]                    # Q^T (e_a - e_c)
            T += np.multiply.outer(np.outer(q, q), G)
        else:
            T[ia[l]] += G
            T[ic[l]] += G
    if shape == "full":
        return np.ascontiguousarray(T.transpose(0, 2, 1, 3)).reshape(K1 * d, K1 * d), items
    return T, items
''')

# ---- MatrixMoment
rep('''    """V in the gauge basis Q (K x (K-1)): shape "full" ((K-1) d square) or "kron" (A (x) B)."""

    def __init__(self, prob, shape, beta2, bias, exponent, damp, damp_kind="sigma"):''',
    '''    """V in the gauge basis Q (K x (K-1)): shape "full" ((K-1) d square) or "kron" (A (x) B); or shape "blocks":
    K matrices d x d in the class basis."""

    def __init__(self, prob, shape, beta2, bias, exponent, damp, damp_kind="sigma", pairs=0, rng=None, blk_mult=2.0):
        self.pairs, self.rng, self.blk_mult, self.items = int(pairs), rng, float(blk_mult), 0''')
rep('''            self.V = np.zeros((D, D))
            self.op = None
        else:''', '''            self.V = np.zeros((D, D))
            self.op = None
        elif shape == "blocks":
            self.Vb = np.zeros((prob.K, self.d, self.d))
            self.ops = None
        else:''')
rep('''        if self.shape == "full":
            return 2 * self.V.size + self.d * self.d
        return''', '''        if self.shape == "full":
            return 2 * self.V.size + self.d * self.d
        if self.shape == "blocks":
            return 2 * self.Vb.size + self.d * self.d
        return''')
rep('''            self.V *= b2
            self.V += (1.0 - b2) * S
        else:''', '''            self.V *= b2
            self.V += (1.0 - b2) * S
        elif self.shape == "blocks":
            self.Vb *= b2
            self.Vb += (1.0 - b2) * S
        else:''')
rep('''            self.V0 = S.reshape(K1 * d, K1 * d).copy()
            self._average(S.reshape(K1 * d, K1 * d))
        else:''', '''            self.V0 = S.reshape(K1 * d, K1 * d).copy()
            self._average(S.reshape(K1 * d, K1 * d))
        elif self.shape == "blocks":                   # p_k (1 - p_k) = (1/K)(1 - 1/K) for every class
            S = np.tile(self.Sigma * ((1.0 / K) * (1.0 - 1.0 / K)), (K, 1, 1))
            self.V0 = S.copy()
            self._average(S)
        else:''')
rep('''        prob, Q, K1, d = self.prob, self.Q, self.K1, self.d
        PQ = P @ Q
        if self.shape == "full":
            S = np.empty((K1, d, K1, d))''', '''        prob, Q, K1, d = self.prob, self.Q, self.K1, self.d
        if self.shape == "blocks" or (self.shape == "full" and self.pairs > 0):
            S, it = curvature_term(prob, idx, P, w, self.shape, self.pairs, self.rng, Q)
            self.items += it
            self._average(S)
            return
        PQ = P @ Q
        if self.shape == "full":
            self.items += len(idx) * (K1 * (K1 + 1) // 2)
            S = np.empty((K1, d, K1, d))''')
rep('''            Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ
            kap = np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)''', '''            self.items += len(idx)
            Ar = (Q.T * (w @ P)) @ Q - (PQ * w[:, None]).T @ PQ
            kap = np.maximum(1.0 - np.einsum("ij,ij->i", P, P), 0.0)''')
rep('''            h, E = np.linalg.eigh(Vd)
            h = np.maximum(h, 0.0)
            self.op = (E * (h + self.delta) ** -self.p) @ E.T
        else:''', '''            h, E = np.linalg.eigh(Vd)
            h = np.maximum(h, 0.0)
            self.op = (E * (h + self.delta) ** -self.p) @ E.T
        elif self.shape == "blocks":
            self.ops = np.empty_like(self.Vb)
            for k in range(self.prob.K):
                Vd = self.Vb[k] * (corr * self.blk_mult)
                di = np.diag_indices_from(Vd)
                if self.floor is not None:
                    Vd[di] = np.maximum(Vd[di], self.floor[k])
                if self.damp > 0:
                    if self.damp_kind == "sigma":
                        Vd += (self.damp * self.scale * self.blk_mult) * self.V0[k]
                    else:
                        Vd[di] *= 1.0 + self.damp
                h, E = np.linalg.eigh(Vd)
                h = np.maximum(h, 0.0)
                self.ops[k] = (E * (h + self.delta) ** -self.p) @ E.T
        else:''')
rep('''        Mr = self.Q.T @ M
        if self.shape == "full":''', '''        if self.shape == "blocks":
            Mg = M - M.mean(axis=0)
            N = np.einsum("kij,kj->ki", self.ops, Mg)
            N -= N.mean(axis=0)
            nu2 = float(np.vdot(Mg, N)) if self.p == 1.0 else float(np.vdot(N, N))
            return N, math.sqrt(max(nu2, 0.0))
        Mr = self.Q.T @ M
        if self.shape == "full":''')

# ---- run_curv
rep('''        shape = "full" if (K - 1) * d <= int(o["full_max"]) else "kron"
    matrix = shape in ("full", "kron")''', '''        shape = "full" if (K - 1) * d <= int(o["full_max"]) else o["big_shape"]
    matrix = shape in ("full", "kron", "blocks")
    pairs, lazy_tol = int(o["pairs"]), float(o["lazy_tol"])''')
rep('''        mom = MatrixMoment(prob, shape, b2, bias, p, cfg.get("damp", o["damp"]), o["damp_kind"])
        # rows_mult rows per dimension of the matrix that the rows estimate ((K-1) d square, or the d x d factor B)
        s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * ((K - 1) * d if shape == "full" else d)))))''',
    '''        mom = MatrixMoment(prob, shape, b2, bias, p, cfg.get("damp", o["damp"]), o["damp_kind"], pairs, rng,
                           o["blk_mult"])
        # rows_mult rows per dimension of the matrix that the rows estimate ((K-1) d square, or the d x d factor B)
        dim_rows = float((K - 1) * d if shape == "full" else d)
        if o["rows_dim"] == "feature":
            dim_rows = float(d)
        elif o["rows_dim"] == "rank":
            if shape == "full":
                dim_rows = (K - 1) * d / float(min(K - 1, pairs) if pairs > 0 else K - 1)
            elif shape == "blocks" and pairs > 0:
                dim_rows = d * max(1.0, K / (2.0 * pairs))
        s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * dim_rows))))''')
rep('''            Cd = np.full((n, K - 1), 1.0 / K)
            Dg = np.tile(colms / K, (K - 1, 1))
            mem += n * (K - 1) + (K - 1) * d
        else:''', '''            Cd = np.full((n, K - 1), 1.0 / K)
            Dg = np.tile(colms / K, (K - 1, 1))
            mem += n * (K - 1) + (K - 1) * d
        elif shape == "blocks":                        # c_ik = p_ik (1 - p_ik); (1/K)(1 - 1/K) at W_0
            Cd = np.full((n, K), (1.0 / K) * (1.0 - 1.0 / K))
            Dg = np.tile(colms * ((1.0 / K) * (1.0 - 1.0 / K)), (K, 1))
            mem += n * K + K * d
        else:''')
rep('''            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        else:''', '''            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        elif shape == "blocks":
            cn = Pr * (1.0 - Pr)
            Dg[...] += prob.backproject(cn - Cd[rows], rows, squared=True) / n
            Cd[rows] = cn
        else:''')
rep('''            if shape == "full":
                mom.floor = dfl * Dg
            else:''', '''            if shape == "full":
                mom.floor = dfl * Dg
            elif shape == "blocks":
                mom.floor = (dfl * float(o["blk_mult"])) * Dg
            else:''')
rep('''    rec.note_memory(mem)
''', '''    kap_ref = None                                     # kappa at the last refresh made (lazy_tol > 0)
    if lazy_tol > 0 and matrix:
        mem += n
    rec.note_memory(mem)
''')
rep('''            "rows": s_rows, "burn": burn, "curv_grads": 0, "b_imp": b_imp, "exponent": p}''',
    '''            "rows": s_rows, "burn": burn, "curv_grads": 0, "b_imp": b_imp, "exponent": p, "skipped": 0,
            "last_refresh_passes": 0.0}''')
# the refresh block: wrap the body in "if not skip"
old_head = '''        if matrix and t >= next_refresh:
            fresh = o["curv_rows"] == "fresh" or (o["curv_rows"] == "table" and not table)
'''
i0 = src.index(old_head)
i1 = src.index('''            diag["refreshes"] += 1
            next_refresh = t + gap_refresh if t else first
''')
body = src[i0 + len(old_head):i1]
body = "".join(("    " + ln if ln.strip() else ln) for ln in body.splitlines(True))
new_head = '''        if matrix and t >= next_refresh:
            fresh = o["curv_rows"] == "fresh" or (o["curv_rows"] == "table" and not table)
            skip = False
            if lazy_tol > 0 and kap_ref is not None and not in_burn:
                # the stored probabilities have not moved since the last refresh made: V keeps its value
                den = float((rows2 * kap_ref).sum())
                drift = float((rows2 * np.abs(kap - kap_ref)).sum()) / den if den > 0 else math.inf
                skip = drift < lazy_tol
            if skip:
                diag["skipped"] += 1
            else:
'''
tail = '''                diag["refreshes"] += 1
                diag["last_refresh_passes"] = prob.grads / n
                if lazy_tol > 0 and table and t > 0 and not in_burn:
                    kap_ref = kap.copy()
            next_refresh = t + gap_refresh if t else first
'''
src = src[:i0] + new_head + body + tail + src[i1 + len('''            diag["refreshes"] += 1
            next_refresh = t + gap_refresh if t else first
'''):]
n_rep += 1
rep('''        diag["delta"] = mom.delta
''', '''        diag["delta"] = mom.delta
        diag["items"] = mom.items
''')
rep('raise KeyError(f"_curv: unknown option {k!r}")', 'raise KeyError(f"_cc_curv: unknown option {k!r}")')
import sys
VERSION = sys.argv[1] if len(sys.argv) > 1 else "v1"
out_name = "_cc_curv.py"
if VERSION in ("v2", "v3"):
    # ---- version 2: one more kind of damping, "trace" (the damping of `_amat.py`, lineage design_adam_matrix)
    out_name = "_cc_curv_v2.py"
    rep("""The functions `edge_terms` and `curvature_term` below are the curvature module on its own""",
        """ADDED IN VERSION 2 OF THIS FILE (`_cc_curv_v2.py`; `_cc_curv.py` is unchanged):
  damp_kind  new value "trace": the step uses V_hat + (damp * trace(V_hat)/D) I + lam I, D the side of the matrix
             (for "blocks": block by block, with blk_mult in V_hat): a damping relative to the mean eigenvalue of
             the second moment, the role of Adam's eps. It is the damping `rho` of `_amat.py` (design_adam_matrix).
             Shapes "full" and "blocks" only. cfg["damp"], when present, is the tuned value.

The functions `edge_terms` and `curvature_term` below are the curvature module on its own""")
    rep("""                if self.damp_kind == "sigma":          # damp * (curvature at W_0) = (damp/K) mean_i |S x_i|^2
                    Vd += (self.damp * self.scale) * self.V0
                else:""", """                if self.damp_kind == "sigma":          # damp * (curvature at W_0) = (damp/K) mean_i |S x_i|^2
                    Vd += (self.damp * self.scale) * self.V0
                elif self.damp_kind == "trace":
                    Vd[di] += self.damp * float(Vd[di].mean())
                else:""")
    rep("""                    if self.damp_kind == "sigma":
                        Vd += (self.damp * self.scale * self.blk_mult) * self.V0[k]
                    else:""", """                    if self.damp_kind == "sigma":
                        Vd += (self.damp * self.scale * self.blk_mult) * self.V0[k]
                    elif self.damp_kind == "trace":
                        Vd[di] += self.damp * float(Vd[di].mean())
                    else:""")
    rep("""    if float(o["lazy_tol"]) > 0 and o["estimator"] == "minibatch":""",
        """    if o["damp_kind"] == "trace" and o["shape"] == "kron":
        raise KeyError("_cc_curv_v2: damp_kind 'trace' is for the shapes 'full' and 'blocks'")
    if float(o["lazy_tol"]) > 0 and o["estimator"] == "minibatch":""")
    # ---- version 2, second addition: the number of curvature rows as a rule of psi
    rep("""             Shapes "full" and "blocks" only. cfg["damp"], when present, is the tuned value.
""", """             Shapes "full" and "blocks" only. cfg["damp"], when present, is the tuned value.
  rows_psi   0: the number of curvature rows is the rule of rows_dim. g > 0: that number is multiplied by g^psi,
             psi = 1 - (mean |x|^2)^2 / mean |x|^4 (the statistic of the exponent rule and of the importance share):
             s = min(n, max(rows, rows_mult * D) * g^psi). Reason: when the squared row norms are dispersed a few
             rows carry directions almost alone and a small sample does not see them (measured: Section 4 of the
             note of the lineage); when the rows have similar norms a quarter of the rows is enough.
""")
    rep(""""lazy_tol": 0.0, "blk_mult": 2.0,
}""", """"lazy_tol": 0.0, "blk_mult": 2.0, "rows_psi": 0.0,
}""")
    rep("""        s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * dim_rows))))""",
        """        s_base = max(float(int(o["rows"])), float(round(float(o["rows_mult"]) * dim_rows)))
        if float(o["rows_psi"]) > 0:
            r2 = prob.feature_stats()[0] if rows2 is None else rows2
            q1, q2 = float(r2.mean()), float((r2 * r2).mean())
            s_base *= float(o["rows_psi"]) ** (1.0 - q1 * q1 / q2 if q2 > 0 else 0.0)
        s_rows = int(min(n, round(s_base)))""")
if VERSION == "v3":
    # ---- version 3: a decreasing step during the first pass (the Robbins-Monro phase of `_amat.py`)
    out_name = "_cc_curv_v3.py"
    rep("  rows_psi   0: the number of curvature rows is the rule of rows_dim.",
        "  rm_t0      (version 3, `_cc_curv_v3.py`) 0: off. t0 > 0: until the first permutation is complete (the table is\n"
        "             incomplete and the estimator has the variance of a minibatch gradient) the step is at most\n"
        "             rm_lr1 / (1 + t/t0), t the number of updates: the decreasing step of stochastic approximation, the\n"
        "             first-pass law of `_amat.py` (lineage design_adam_matrix; there lr1 = 1, t0 = 8).\n"
        "  rows_psi   0: the number of curvature rows is the rule of rows_dim.")
    rep('"blk_mult": 2.0, "rows_psi": 0.0,', '"blk_mult": 2.0, "rows_psi": 0.0, "rm_t0": 0.0, "rm_lr1": 1.0,')
    rep("""            if pos >= n:
                pos = 0
""", """            if pos >= n:
                pos = 0
                first_done = True
""")
    rep("""    t, pos = 0, 0                                      # pos: rows of the current permutation already visited
""", """    t, pos = 0, 0                                      # pos: rows of the current permutation already visited
    first_done = False                                 # the first permutation is complete
    rm_t0, rm_lr1 = float(o["rm_t0"]), float(o["rm_lr1"])
""")
    rep("""        else:
            eta = lr
""", """        else:
            eta = lr
        if rm_t0 > 0 and not first_done:
            eta = min(eta, rm_lr1 / (1.0 + t / rm_t0))
""")
    rep("  rm_t0      (version 3, `_cc_curv_v3.py`) 0: off.",
        "  mult_psi   (version 3) 0: off. g > 0: the rows per dimension are rows_mult * g^psi and the floor `rows` is not\n"
        "             scaled: s = min(n, max(rows, rows_mult * g^psi * D)).\n"
        "  rm_t0      (version 3, `_cc_curv_v3.py`) 0: off.")
    rep('"rm_t0": 0.0, "rm_lr1": 1.0,', '"rm_t0": 0.0, "rm_lr1": 1.0, "mult_psi": 0.0,')
    rep("""        s_base = max(float(int(o["rows"])), float(round(float(o["rows_mult"]) * dim_rows)))
""", """        s_base = max(float(int(o["rows"])), float(round(float(o["rows_mult"]) * dim_rows)))
        if float(o["mult_psi"]) > 0:
            r2 = prob.feature_stats()[0] if rows2 is None else rows2
            q1, q2 = float(r2.mean()), float((r2 * r2).mean())
            gpsi = float(o["mult_psi"]) ** (1.0 - q1 * q1 / q2 if q2 > 0 else 0.0)
            s_base = max(float(int(o["rows"])), float(round(float(o["rows_mult"]) * gpsi * dim_rows)))
""")
    src = src.replace("_cc_curv_v2:", "_cc_curv_v3:")
if VERSION == "v4":
    raise SystemExit("v4 is built by make_engine_v4.py from _cc_curv_v3.py")
open(os.path.join(here, "..", "adam", "bench", "methods", out_name), "w").write(src)
print(out_name, "replacements:", n_rep, "bytes:", len(src))
