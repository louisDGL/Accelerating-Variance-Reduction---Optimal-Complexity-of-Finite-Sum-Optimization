"""Delay equation of the table method for a direction shared by many rows (my note of 25 December, about 18:00): lambda^2 / (1 + theta lambda) = -a (1 - rho(lambda)), rho = Laplace transform of the age of a stored
residual at its next visit, a = step x curvature of the direction per pass. Slowest mode for the three orders and three theta."""
import numpy as np
from scipy.optimize import brentq
def rho(l, order):
    if order == "cyclic": return np.exp(-l)
    if order == "iid": return 1 / (1 + l)                       # exponential ages
    return ((1 - np.exp(-l)) / l) ** 2 if abs(l) > 1e-9 else 1.0    # one fresh permutation per pass: age = 1 + U' - U, triangular on (0, 2)
for order in ("cyclic", "perm", "iid"):
    for th in (0.5, 7 / 12, 0.75, 1.0):
        out = []
        for a in (0.1, 0.3, 1, 3, 10, 100):
            f = lambda l: l * l + a * (1 + th * l) * (1 - rho(l, order))
            g = -np.logspace(-4, np.log10(min(1 / th, 0.999 if order == "iid" else 1 / th) * (1 - 1e-9)), 4000); v = np.array([f(x) for x in g]); s = np.where(np.sign(v[1:]) != np.sign(v[:-1]))[0]
            out.append(brentq(f, g[s[0]], g[s[0] + 1]) if len(s) else np.nan)
        print(f"{order:7s} theta {th:.2f}: slowest real mode per pass at a = .1 .3 1 3 10 100: " + " ".join(f"{x:7.3f}" for x in out))
