"""How much of the conditioning at the optimum W* a DIAGONAL metric removes (diagnostic for Adam-type designs).
H* = exact Hessian of F at W* (data part + lam I), restricted to the gauge subspace (orthonormal basis G = B (x) I_d,
B a basis of the vectors of R^K orthogonal to 1). For a metric M (K d x K d, diagonal), the linearized preconditioned
iteration on gauge coordinates is c <- c - eta G^T M^{-1} H* G c; its effective condition number is
max Re(eig) / min Re(eig) of G^T M^{-1} H* G. Metrics: identity; diag(F)^{1/2} (Adam's exponent, F = empirical
Fisher diagonal (1/n) sum_i r_ik^2 x_ij^2, the second moment that T4 reads off the SAGA table); diag(F); diag(S)
(S = diagonal of the data Hessian, the curvature diagonal, plus lam); full (exact Newton: 1 by construction);
Kronecker-free covariance metric I_K (x) (Sigma + delta I) with delta = trace(Sigma)/d (the centre of cov_saga's box)."""
import sys
sys.path.insert(0, "adam/bench")
import numpy as np, core
for ds in sys.argv[1:]:
    prob = core.load_problem(ds)
    X, y, n, d, K, lam = prob._X, prob._y, prob.n, prob.d, prob.K, prob.lam
    W = np.load(core.ref_path(ds, "main", "scaled").with_suffix(".npz"))["W"]
    Z = X @ W.T; Z -= Z.max(axis=1, keepdims=True); P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
    R = P.copy(); R[np.arange(n), y] -= 1.0
    H = np.zeros((K, d, K, d))
    for k in range(K):
        for j in range(K):
            w = (P[:, k] * ((k == j) - P[:, j])) / n
            H[k, :, j, :] = (X * w[:, None]).T @ X
    H = H.reshape(K * d, K * d); H[np.diag_indices_from(H)] += lam
    B = core.gauge_basis(K)                              # K x (K-1), orthonormal, orthogonal to 1
    G = np.kron(B, np.eye(d))                            # (K d) x ((K-1) d), row-major layout of K x d
    X2 = X * X
    F = (R * R).T @ X2 / n                               # K x d empirical Fisher diagonal at W*
    S = np.diag(H).reshape(K, d)                         # curvature diagonal (+ lam)
    Sig = X.T @ X / n; delta = np.trace(Sig) / d
    out = []
    def cond(Minv_apply, name):
        A = G.T @ Minv_apply(H @ G)
        ev = np.linalg.eigvals(A)
        re = np.real(ev)
        out.append(f"{name} {re.max()/re.min():.3g}" + ("" if np.abs(np.imag(ev)).max() < 1e-8 * re.max() else "(complex)"))
    cond(lambda A: A, "Euclid")
    for nm, m in (("adam:diag(F)^0.5", np.sqrt(F) + 1e-300), ("diag(F)", F + lam), ("diag(S)", S)):
        mv = m.ravel()
        cond(lambda A, mv=mv: A / mv[:, None], nm)
    Minv = np.linalg.inv(Sig + delta * np.eye(d))
    cond(lambda A: (np.kron(np.eye(K), Minv)) @ A, "cov(delta=mean eig)")
    Minv0 = np.linalg.inv(Sig + 1e-2 * delta * np.eye(d))
    cond(lambda A: (np.kron(np.eye(K), Minv0)) @ A, "cov(delta=0.01 mean eig)")
    print(f"{ds:10s} K={K:2d} d={d:4d}: " + "; ".join(out), flush=True)
