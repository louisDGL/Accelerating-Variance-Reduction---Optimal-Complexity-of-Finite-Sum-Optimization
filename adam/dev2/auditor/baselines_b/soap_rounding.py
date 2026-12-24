"""Why my rewriting of SOAP leaves the file's iterates: null space of the first factors. Same rewriting, with the
factors bracketed as in the file (bit-equal inputs of the eigendecomposition), then the final gaps of both forms."""
import os, sys, runpy
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'reimpl.py')).read()
src = src.replace("(1 - b2) * g @ g.T, (1 - b2) * g.T @ g\n", "(1 - b2) * (g @ g.T), (1 - b2) * (g.T @ g)\n")
src = src.replace("b2 * L + (1 - b2) * g @ g.T, b2 * R + (1 - b2) * g.T @ g", "b2 * L + (1 - b2) * (g @ g.T), b2 * R + (1 - b2) * (g.T @ g)")
src = src.replace("gp = QL.T @ g @ QR", "gp = (QL.T @ g) @ QR").replace("x - al(t) * QL @ N @ QR.T", "x - al(t) * ((QL @ N) @ QR.T)")
src = src.replace("N = (QL.T @ m @ QR / (1 - .95 ** t))", "N = ((QL.T @ m) @ QR / (1 - .95 ** t))")
src = src.replace("for name, c in CFG.items():", "for name, c in [('zp_soap', CFG['zp_soap'])]:")
src = src.replace("    print(f\"{name:15s}", "    print('   first differences', [float('%.1e' % np.abs(A - B).max()) for A, B in zip(r.it, mine(name, c))][:200:20], 'gap file %.4e mine %.4e' % ((p.objective(r.it[-1]) - p.fref) / (p.f0 - p.fref), (p.objective(B) - p.fref) / (p.f0 - p.fref)))\n    print(f\"{name:15s}")
src = src.replace("g = grad(x, next(S))\n            if t == 1:\n                L, R", "B_ = next(S); g = p.backproject(p.residuals(x, B_), B_) / len(B_) + lam * x\n            if t == 1:\n                L, R")
src = src.replace('[1][:, ::-1]', '[1][:, ::-1].copy()')
assert 'B_ = next(S)' in src
exec(compile(src, 'reimpl', 'exec'))
