"""figS2_bias_curvature: the same gradient bias costs more in flat directions.

Planar toy (a 1 x 2 matrix: the polar factor is the normalization), F(W) = (W - W*)^T H (W - W*)/2 with
H = diag(lam, 1), and the skewed noise of figS1 (xi = (e - 1, s), e ~ Exp(1), s ~ N(0, 0.6^2)), batch b = 4.
Muon-type steps W <- W - eta_t (G + xi)/|G + xi| with eta_t = 0.5 (1 + t/100)^(-3/4), 2e5 steps, 8 seeds; the limit is
estimated by the mean of the iterates over the last half.
Theory (Theorem 2 of the paper / Theorem 1 of the bias-law study): grad F(W_inf) = -Med(xi_b) =: g, independent of H;
hence W_inf - W* = H^{-1} g and F(W_inf) - F* = <g, H^{-1} g>/2 (the excess-loss formula of the bias-law study, with
the exact median in place of its first-order term g*/b).
(a), (b): limits for lam = 1 (sharp) and lam = 0.1 (flat), with the prediction. (c): excess loss against lam.
States: s1 = (a), s2 = (a)+(b), s3 = all.
"""
import numpy as np

import slide_style

es = slide_style.es
ps = slide_style.setup()
plt = ps.plt
rng = np.random.default_rng(1)
SIG2, B = 0.6, 4


def noise(shape):
    e = rng.exponential(1.0, size=shape + (B,)).mean(-1) - 1.0
    s = rng.normal(0.0, SIG2, size=shape + (B,)).mean(-1)
    return np.stack([e, s], -1)


def geomedian(x, it=500):
    m = np.median(x, 0)
    for _ in range(it):
        w = 1.0 / np.maximum(np.linalg.norm(x - m, axis=1), 1e-12)
        m = (x * w[:, None]).sum(0) / w.sum()
    return m


med = geomedian(noise((1_000_000,)))
g = -med
print("gradient at the limit, g = -Med(xi_b):", g)


def run(lam, T=200_000, seeds=8, chunk=20_000):
    H = np.array([lam, 1.0])
    W = np.tile([1.5, 1.0], (seeds, 1)).astype(float)
    acc = np.zeros_like(W)
    n_acc = 0
    path = [W[0].copy()]
    for t0 in range(0, T, chunk):
        xi = noise((chunk, seeds))
        for k in range(chunk):
            t = t0 + k
            G = H * W + xi[k]
            W = W - 0.5 * (1 + t / 100) ** (-0.75) * G / np.linalg.norm(G, axis=1, keepdims=True)
            if t >= T // 2:
                acc += W
                n_acc += 1
            if t >= T - 4000 and t % 4 == 0:
                path.append(W[0].copy())
    return acc / n_acc, np.array(path)


lams = [1.0, 0.3, 0.1, 0.03]
res = {}
for lam in lams:
    lim, path = run(lam)
    pred = g / np.array([lam, 1.0])
    exc = 0.5 * (lam * lim[:, 0] ** 2 + lim[:, 1] ** 2)
    res[lam] = (lim, path, pred, exc)
    print(f"lam={lam:5.2f}: limit (mean of seeds) {lim.mean(0)}, predicted {pred}; excess loss {np.median(exc):.3e} "
          f"(predicted {0.5 * (g[0]**2 / lam + g[1]**2):.3e})")

fig = es.figure("talk", height=2.6)
gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.1])
build = es.Build()
axs = [fig.add_subplot(gs[0, i]) for i in range(3)]

for i, (lam, title) in enumerate([(1.0, "(a) sharp: $\\lambda=1$"), (0.1, "(b) flat: $\\lambda=0.1$")]):
    ax = axs[i]
    lim, path, pred, exc = res[lam]
    xs = np.linspace(-1.2, 1.2, 200)
    X, Y = np.meshgrid(xs, xs)
    arts = [ax.contour(X, Y, 0.5 * (lam * X**2 + Y**2), levels=[0.003, 0.01, 0.025, 0.05, 0.08], colors=ps.INK["axis"],
                       linewidths=0.8)]
    arts.append(ax.plot(path[1:, 0], path[1:, 1], ".", color=ps.BLUE, ms=1.5, alpha=0.25))
    arts.append(ax.plot(0, 0, "o", color=ps.INK["primary"], ms=6))
    arts.append(es.label(ax, -0.12, 0.0, "$W_\\ast$", colour=ps.INK["primary"], ha="right"))
    arts.append(ax.plot(lim[:, 0], lim[:, 1], "o", color=ps.BLUE, ms=4, mec=ps.INK["surface"]))
    arts.append(ax.plot(*pred, "D", mfc="none", mec=ps.INK["primary"], ms=9, mew=1.4))
    arts.append(es.arrow(ax, (0, 0), tuple(pred), colour=ps.INK["primary"], lw=1.4))
    arts.append(es.label(ax, 0.3, -0.25, f"offset {np.linalg.norm(pred):.2f}", colour=ps.INK["primary"]))
    ax.set_xlim(-0.45, 1.0)
    ax.set_ylim(-0.4, 0.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("axis 1: curvature $\\lambda$")
    es.panel_title(ax, title)
    if i == 1:
        build.add(2, arts, ax.title, ax.xaxis.label, ax.patch, *ax.spines.values())

ax = axs[2]
es.panel_title(ax, "(c) excess loss")
ll = np.logspace(np.log10(0.02), 0, 50)
a1 = ax.loglog(ll, 0.5 * (g[0] ** 2 / ll + g[1] ** 2), "--", color=ps.INK["muted"], lw=1.4,
               label="$\\langle g, H^{-1} g\\rangle/2$")
a2 = ax.loglog(lams, [np.median(res[l][3]) for l in lams], "o", color=ps.BLUE, label="Muon-type runs")
ax.set_xlabel("curvature $\\lambda$ of axis 1")
lg = ps.legend(ax, loc="upper right")
build.add(3, a1, a2, lg, ax.title, ax.xaxis.label, ax.get_xticklabels(), ax.get_yticklabels(), ax.patch,
          *ax.spines.values(), ax.get_xgridlines(), ax.get_ygridlines(), ax.xaxis, ax.yaxis)
fig.legend(handles=[plt.Line2D([], [], color=ps.BLUE, marker="o", ls="", label="limit (8 seeds)"),
                    plt.Line2D([], [], color=ps.INK["primary"], marker="D", mfc="none", ls="",
                               label="predicted $W_\\ast + H^{-1}g$")],
           loc="lower right", bbox_to_anchor=(0.66, 0.06), ncol=2, frameon=False, fontsize=es.small())
es.save(fig, "figS2_bias_curvature", note="toy: $1\\times2$ matrix, $H=\\mathrm{diag}(\\lambda,1)$, noise of figS1, "
        "$b=4$; same gradient offset $g$ for every $H$", build=build)
