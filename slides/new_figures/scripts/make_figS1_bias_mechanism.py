"""figS1_bias_mechanism: why a Muon-type step is biased, in the plane.

For a 1 x 2 matrix the polar factor is the normalization o(x) = x/|x| (the steepest step for the Euclidean norm), so
this planar toy is an exact instance of the statement "E o(G + xi) != o(G)".

Noise: xi = (e - 1, s), e ~ Exp(1), s ~ N(0, 0.6^2): mean zero, skewed along the first axis.
(a) At the minimizer (G = 0) the samples of the stochastic gradient G + xi average to zero.          [exact: E xi = 0]
(b) Their directions o(xi) do not: their mean is a nonzero vector, so the step keeps pushing.       [Monte Carlo]
(c) The iteration stops where the mean step vanishes, i.e. where the gradient is minus the geometric median of the
    minibatch noise (Theorem 2 of the paper; Theorem 1 of the bias-law study). Its size decays like 1/b
    (first-order law g*/b of the bias-law study). Monte Carlo + Weiszfeld, 4e5 draws per b.
States: s1 = (a), s2 = (a)+(b), s3 = all.
"""
import numpy as np

import slide_style

es = slide_style.es
ps = slide_style.setup()
plt = ps.plt
rng = np.random.default_rng(0)
SIG2 = 0.6


def noise(m, b=1):
    e = rng.exponential(1.0, size=(m, b)).mean(1) - 1.0
    s = rng.normal(0.0, SIG2, size=(m, b)).mean(1)
    return np.stack([e, s], 1)


def geomedian(x, it=200):
    m = np.median(x, 0)
    for _ in range(it):
        d = np.linalg.norm(x - m, axis=1)
        w = 1.0 / np.maximum(d, 1e-12)
        m_new = (x * w[:, None]).sum(0) / w.sum()
        if np.linalg.norm(m_new - m) < 1e-10:
            break
        m = m_new
    return m


# (a)/(b) samples
X = noise(400)
big = noise(400000)
dirs = big / np.linalg.norm(big, axis=1, keepdims=True)
mean_dir = dirs.mean(0)
print("mean of xi (400k):", big.mean(0), " mean of o(xi):", mean_dir)

# (c) offset vs b
bs = np.array([1, 2, 4, 8, 16, 32, 64])
off = []
for b in bs:
    xb = noise(400000, b)
    med = geomedian(xb)
    off.append(np.linalg.norm(med))
    print(f"b={b:3d}  geometric median of the minibatch noise = {med},  |.| = {off[-1]:.4g}")
off = np.array(off)

fig = es.figure("talk", height=2.55)
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.15])
build = es.Build()
ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))

# (a)
es.panel_title(ax1, "(a) SGD steps at $W_\\ast$")
ax1.scatter(X[:, 0], X[:, 1], s=6, color=ps.BLUE, alpha=0.45, lw=0)
ax1.plot([0], [0], marker="+", color=ps.INK["primary"], ms=12, mew=2)
es.label(ax1, 1.0, -2.1, "mean gradient $= 0$", colour=ps.INK["primary"])
ax1.set_axis_off()
ax1.set_xlim(-1.6, 3.6)
ax1.set_ylim(-2.4, 2.4)
ax1.set_aspect("equal")


# (b)
es.panel_title(ax2, "(b) Muon steps at $W_\\ast$")
th = np.linspace(0, 2 * np.pi, 300)
a = [ax2.plot(np.cos(th), np.sin(th), color=ps.INK["axis"], lw=1.0)]
d400 = X / np.linalg.norm(X, axis=1, keepdims=True)
for v in d400[:160]:
    a.append(ax2.plot([0, v[0]], [0, v[1]], color=ps.ORANGE, alpha=0.18, lw=0.8))
a.append(ax2.scatter(d400[:, 0], d400[:, 1], s=10, color=ps.ORANGE, alpha=0.5, lw=0))
k = 4
a.append(es.arrow(ax2, (0, 0), (k * mean_dir[0], k * mean_dir[1]), colour=ps.INK["primary"], lw=2.2,
                  mutation_scale=14))
a.append(es.label(ax2, 0.0, -1.55, f"mean direction $\\neq 0$ (×{k:g})", colour=ps.INK["primary"]))
ax2.set_xlim(-1.7, 1.7)
ax2.set_ylim(-1.75, 1.75)
ax2.set_aspect("equal")
ax2.set_axis_off()
build.add(2, a, ax2.title)

# (c)
es.panel_title(ax3, "(c) where Muon stops")
l1 = ax3.loglog(bs, off, "o-", color=ps.ORANGE, label="$|\\nabla F(W_\\infty)|$")
ref = off[3] * bs[3] / bs
l2 = ax3.loglog(bs, ref, "--", color=ps.INK["muted"], lw=1.4, label="$\\propto 1/b$")
ax3.set_xlabel("batch size $b$")
ax3.set_xticks([1, 4, 16, 64])
ax3.set_xticklabels(["1", "4", "16", "64"])
lg = ps.legend(ax3, loc="upper right")
build.add(3, l1, l2, lg, ax3.title, ax3.xaxis.label, ax3.get_xticklabels(), ax3.get_yticklabels(),
          ax3.patch, *ax3.spines.values(), ax3.get_xgridlines(), ax3.get_ygridlines(), ax3.xaxis, ax3.yaxis)

es.save(fig, "figS1_bias_mechanism", note="toy: $1\\times2$ matrix, polar = normalization; noise $(e-1,s)$, $e\\sim$Exp(1); Monte Carlo", build=build)
