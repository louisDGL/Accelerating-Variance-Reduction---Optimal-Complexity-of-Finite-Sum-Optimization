"""Builds adam/bench/methods/_msi_two.py from _msi_one.py (the submitted engine, unchanged) by exact textual
replacements: one more shape of V, "blocks" (the class-diagonal blocks of the curvature, K matrices d x d), between
the full matrix and the diagonal. Reads and writes files only."""
import os
here = os.path.dirname(os.path.abspath(__file__))
M = os.path.join(here, "..", "adam", "bench", "methods")
src = open(os.path.join(M, "_msi_one.py")).read()


def rep(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:70])
    src = src.replace(old, new)


rep('''"""Engine of the lineage merge_simple (second round, development): the smallest algorithm of the round. It is not a
method file (no SPEC). One loop, three recurrences, each with the few switches its ablation ladder needs.
''', '''"""Engine of the lineage merge_simple (second round, development), version 2: `_msi_one.py` with ONE addition, the
shape "blocks" of V (see `shape`); with the shapes "full" and "diag" the code path is that of `_msi_one.py`
(checked: same iterates). It is not a method file (no SPEC). One loop, three recurrences, each with the few switches
its ablation ladder needs.
''')
rep('''gauge subspace (softmax does not see W + 1 v^T). "diag": its diagonal, K x d. "auto": "full" when the
             data are dense and D <= full_max, else "diag".''',
    '''gauge subspace (softmax does not see W + 1 v^T). "blocks": its K class-diagonal blocks, each d x d
             (block k = sum_i w_i p_ik (1 - p_ik) x_i x_i^T; the features of one class are coupled, the classes
             are not; the choice of the lineage design_adam_matrix, engine `_amat.py`). "diag": its diagonal,
             K x d. The three are nested: V keeps the Hessian on blocks of coordinates of size D, d or 1.
             "auto": the largest block that fits: "full" when the data are dense and D <= full_max, else
             "blocks" when the data are dense and d <= full_max, else "diag".
             blocks: sampled, fed and floored as the full shape, on s = min(n, max(rows, rows_mult d)) rows; in
                   the edge form the Gram matrix of the pair (a, c) is added to the blocks a and c (lineage
                   cheapcurv); the step of class k is (V_hat_k + lam I)^(-p) m_hat_k, then the gauge projection.''')
rep('''    if o["shape"] not in ("auto", "full", "diag") or o["schedule"] not in ("const", "inv"):''',
    '''    if o["shape"] not in ("auto", "full", "blocks", "diag") or o["schedule"] not in ("const", "inv"):''')
rep('''    return np.ascontiguousarray(T.transpose(0, 2, 1, 3)).reshape((K - 1) * d, (K - 1) * d)
''', '''    return np.ascontiguousarray(T.transpose(0, 2, 1, 3)).reshape((K - 1) * d, (K - 1) * d)


def edge_blocks(prob, rows, P, w, pairs, rng):
    """The K class-diagonal blocks of the same sampled term, (K, d, d): block k = sum_i w_i p_ik (1 - p_ik) x_i x_i^T
    = sum over the pairs that contain k of their Gram matrices (p_k (1 - p_k) = sum_{c != k} p_k p_c). Same
    thresholded sampling of the pairs and same charge as `edge_matrix`."""
    K, d = P.shape[1], prob.d
    ia, ic = np.triu_indices(K, 1)
    U = (P[:, ia] * P[:, ic]) * w[:, None]
    if 0 < pairs < len(ia):
        theta = U.sum(axis=1) / float(pairs)
        keep = rng.random(U.shape) * theta[:, None] < U
        U = np.maximum(U, theta[:, None])
    else:
        keep = U > 0
    T = np.zeros((K, d, d))
    for l in range(len(ia)):
        sel = np.flatnonzero(keep[:, l])
        if len(sel):
            G = prob.weighted_gram(rows[sel], U[sel, l])           # len(sel)/n matrix passes, charged
            T[ia[l]] += G
            T[ic[l]] += G
    return T
''')
rep('''        shape = "full" if (not prob.sparse and (K - 1) * d <= int(o["full_max"])) else "diag"
    full = shape == "full"''',
    '''        if not prob.sparse and (K - 1) * d <= int(o["full_max"]):
            shape = "full"
        elif not prob.sparse and d <= int(o["full_max"]):
            shape = "blocks"
        else:
            shape = "diag"
    full, mat = shape == "full", shape in ("full", "blocks")''')
rep('''    if full:
        D = (K - 1) * d
        V = np.zeros((D, D))
        s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * D))))''',
    '''    if mat:
        D = (K - 1) * d if full else d                             # side of the matrices that the rows estimate
        V = np.zeros((D, D)) if full else np.zeros((K, d, d))
        s_rows = int(min(n, max(int(o["rows"]), round(float(o["rows_mult"]) * D))))''')
rep('''        mem += 2 * D * D + d * d
    else:''', '''        mem += 2 * V.size + d * d
    else:''')
rep('''        if full and t >= next_feed:''', '''        if mat and t >= next_feed:''')
rep('''                Sigma = prob.weighted_gram(rows, wts)
                S = np.zeros((K - 1, d, K - 1, d))
                for a in range(K - 1):
                    S[a, :, a, :] = Sigma / K
                S = S.reshape(D, D)''',
    '''                Sigma = prob.weighted_gram(rows, wts)
                if full:
                    S = np.zeros((K - 1, d, K - 1, d))
                    for a in range(K - 1):
                        S[a, :, a, :] = Sigma / K
                    S = S.reshape(D, D)
                else:                                  # p_k (1 - p_k) = (K - 1)/K^2 for every class
                    S = np.tile(Sigma * ((K - 1.0) / (K * K)), (K, 1, 1))''')
rep('''                S = edge_matrix(prob, rows, prob.probabilities(cur, rows), wts, int(o["pairs"]), rng, Q)''',
    '''                if full:
                    S = edge_matrix(prob, rows, prob.probabilities(cur, rows), wts, int(o["pairs"]), rng, Q)
                else:
                    S = edge_blocks(prob, rows, prob.probabilities(cur, rows), wts, int(o["pairs"]), rng)''')
rep('''                Vd = V * (1.0 / (1.0 - b2 ** kfeed) if (bias and b2 > 0) else 1.0)
                if t and float(o["floor"]) > 0:
                    di = np.diag_indices_from(Vd)
                    Vd[di] = np.maximum(Vd[di], float(o["floor"]) * Dg.ravel())
                h, E = np.linalg.eigh(Vd)
                op = (E * (np.maximum(h, 0.0) + lam) ** -p) @ E.T''',
    '''                Vd = V * (1.0 / (1.0 - b2 ** kfeed) if (bias and b2 > 0) else 1.0)
                if full:
                    if t and float(o["floor"]) > 0:
                        di = np.diag_indices_from(Vd)
                        Vd[di] = np.maximum(Vd[di], float(o["floor"]) * Dg.ravel())
                    h, E = np.linalg.eigh(Vd)
                    op = (E * (np.maximum(h, 0.0) + lam) ** -p) @ E.T
                else:
                    op = np.empty_like(Vd)
                    di = np.diag_indices(d)
                    for k in range(K):
                        if t and float(o["floor"]) > 0:
                            Vd[k][di] = np.maximum(Vd[k][di], float(o["floor"]) * Dg[k])
                        h, E = np.linalg.eigh(Vd[k])
                        op[k] = (E * (np.maximum(h, 0.0) + lam) ** -p) @ E.T''')
rep('''        if full:
            Mr = Q.T @ mh
            N = Q @ (op @ Mr.ravel()).reshape(Mr.shape)''',
    '''        if mat:
            if full:
                Mr = Q.T @ mh
                N = Q @ (op @ Mr.ravel()).reshape(Mr.shape)
            else:
                N = core.gauge(np.einsum("kij,kj->ki", op, mh))''')
open(os.path.join(M, "_msi_two.py"), "w").write(src)
print("written _msi_two.py,", len(src.splitlines()), "lines")
