"""figS3_cost: memory and compute of a SAGA table inside polar steps (formulas, not timings).

Layer W in R^{K x d}, n samples, batch b, generalized linear model (softmax / least squares): the per-sample gradient
is rank one, r_i x_i^T with r_i in R^K, so the table stores the n x K residuals (as muon/lab/algorithms.py does),
not n matrices.
(a) Memory in floats against n, K = 10 classes, d = 1000 features: data n d; naive table n K d; rank-one table n K;
    Muon state (weights + momentum) 2 K d.
(b) Flops of the orthogonalization of one step, relative to the flops of the batch gradient (about 4 b K d for a GLM:
    forward and backward). ns5: 5 iterations of A = X X^T (2 K^2 d), B = aA + bA^2 (2 K^3), X <- cX + B X (2 K^2 d)
    with K <= d, so 5 (4 K^2 d + 2 K^3). Exact polar factor by a thin SVD: about 4 d K^2 + 22 K^3 (Golub-Van Loan
    count). The SAGA correction adds the table update and the running mean, O(b K + b d) beyond the gradient.
    The paper counts passes over the data and does not count the factorization (Section 3.3, (M6)).
"""
import numpy as np

import slide_style

es = slide_style.es
ps = slide_style.setup()
plt = ps.plt

fig = es.figure("talk", height=2.6)
gs = fig.add_gridspec(1, 2)
ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
build = es.Build()

K, d = 10, 1000
n = np.logspace(2, 7, 50)
es.panel_title(ax1, "(a) memory, $K\\times d = 10\\times1000$")
ax1.loglog(n, n * K * d, color=ps.BLUE, ls="--")
ax1.loglog(n, n * d, color=ps.INK["muted"])
ax1.loglog(n, n * K, color=ps.ORANGE)
ax1.loglog(n, 0 * n + 2 * K * d, color=ps.INK["secondary"], ls=":")
for y, t in [(3e7 * K * d, "naive\ntable $nKd$"), (4e6 * d, "data $nd$"), (1e7 * K, "rank-one\ntable $nK$"),
             (2 * K * d, "Muon\nstate $2Kd$")]:
    es.label(ax1, 1.6e7, y, t, ha="left", colour=ps.INK["primary"])
ax1.set_xlim(60, 2e10)
ax1.set_ylim(3e2, 3e12)
ax1.set_xticks([1e2, 1e4, 1e6])
ax1.set_xlabel("number of samples $n$")
ax1.set_ylabel("floats")
for nn in (1e6,):
    print(f"n={nn:.0e}: naive table {nn*K*d*8/1e9:.1f} GB, rank-one table {nn*K*8/1e6:.0f} MB, data {nn*d*8/1e9:.1f} GB")

es.panel_title(ax2, "(b) flops: polar / gradient")
b = np.logspace(0, 6, 60)
arts = []
for (KK, dd), c, lab in [((8, 40), ps.ORANGE, "$8\\times40$"), ((20, 20), ps.BLUE, "$20\\times20$"),
                         ((1024, 1024), ps.INK["secondary"], "$1024\\times1024$")]:
    grad = 4 * b * KK * dd
    ns5 = 5 * (4 * KK**2 * dd + 2 * KK**3)
    svd = 4 * dd * KK**2 + 22 * KK**3
    a = ax2.loglog(b, ns5 / grad, color=c, label=f"ns5, {lab}")
    s = ax2.loglog(b, svd / grad, color=c, ls="--", lw=1.4)
    print(f"{KK}x{dd}: ns5/grad at b=1: {ns5/(4*KK*dd):.0f}, b=32: {ns5/(4*32*KK*dd):.1f}; "
          f"svd/grad at b=1: {svd/(4*KK*dd):.0f}")
ax2.axhline(1, color=ps.INK["muted"], lw=1.0)
ax2.axvspan(1e5, 1e6, color=es.tint(ps.INK["muted"], 0.25), lw=0, zorder=0)
es.label(ax2, 3.2e5, 2e3, "LLM\ntokens", colour=ps.INK["secondary"])
ax2.set_xlabel("batch size $b$")
ax2.set_ylabel("flop ratio")
h = ax2.get_legend_handles_labels()
ps.legend(ax2, loc="lower left", handles=h[0] + [plt.Line2D([], [], color=ps.INK["secondary"], ls="--", lw=1.4)],
          labels=h[1] + ["exact SVD (dashed)"])
es.save(fig, "figS3_cost", note="flop and memory counts from formulas (GLM layer, rank-one per-sample gradients); "
        "not timings")
