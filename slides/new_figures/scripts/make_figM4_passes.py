"""Main-talk graph 4 of 4 (slide 10): data passes needed by the spectral SAGA variants, relative to the faster of
SAGA and B-SAGA (= 1), with minibatches. Covariance-metric SAGA, the fastest Euclidean method at batch one, was not
run with minibatches: the reference is not "the best Euclidean method".

Data: experiment M9, part A (muon/results/M9_summary.json, A/<instance>/cells/<b>/compare), the source of (M6) and of
Figure 4(b) of the paper. For each of the FOUR conditioning-limited instances and b = 16, 32:
    spectral  fastest spectral variant (exact polar or ns5, with or without Nesterov momentum) on its tuned cooldown
    euclid    faster of SAGA and B-SAGA with constant steps at the same batch size, tuned on grids of ratio 2^(1/4)
passes to the relative squared distance 1e-6, median over ten confirmation seeds. All eight ratios are drawn (bars:
b = 32, open circles: b = 16); none is left out. Their range is the 0.41-0.89 of the paper.
Passes count gradient evaluations: the factorization of each step is not counted (not wall-clock). Differences below
about 10 % are not resolved by the tuning protocol.

Run:    python slides/new_figures/scripts/make_figM4_passes.py
Output: slides/new_figures/figM4_passes.{pdf,png}
"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import main_style as ms  # noqa: E402

plt = ms.setup()

ROWS = (   # instance key, label (top to bottom)
    ("ls-cond", r"least squares, $8\times40$"),
    ("soft-cond", r"softmax, $8\times40$"),
    ("soft-sq", r"softmax, $20\times20$"),
    ("ls-orth", r"least squares, $20\times20$"),
)


def main():
    m9 = json.load(open(os.path.join(ms.ROOT, "muon", "results", "M9_summary.json")))
    ratio = {}
    for inst, _ in ROWS:
        for b in ("16", "32"):
            c = m9["A"][inst]["cells"][b]["compare"]
            ratio[(inst, b)] = c["spectral"]["median"] / c["euclid"]["median"]
            print(f"{inst:10s} b={b}: spectral {c['spectral']['variant']:8s} {c['spectral']['median']:6.2f} "
                  f"({c['spectral']['reached']}/{c['spectral']['runs']}) / {c['euclid']['variant']} "
                  f"{c['euclid']['median']:6.2f} = {ratio[(inst, b)]:.2f}")
    allr = list(ratio.values())
    print(f"range {min(allr):.2f}-{max(allr):.2f} -> {100 * (1 - max(allr)):.0f}-{100 * (1 - min(allr)):.0f} % fewer")

    fig, ax = plt.subplots(figsize=(3.45, 2.05), layout="constrained")
    ys = list(range(len(ROWS)))[::-1]
    for y, (inst, _) in zip(ys, ROWS):
        r32, r16 = ratio[(inst, "32")], ratio[(inst, "16")]
        ax.barh(y, r32, height=0.58, color=ms.OURS, zorder=2)
        ax.plot([r16], [y], marker="o", ms=7.5, mfc="white", mec=ms.INK, mew=1.4, ls="none", zorder=4)
        ax.text(0.03, y, f"{r32:.2f}", va="center", ha="left", color="white", fontsize=11, zorder=5)
    ax.axvline(1.0, color=ms.SAGA, lw=2.4, zorder=3)
    ax.text(1.03, ys[0], "SAGA or\nB-SAGA\n(faster)\n$= 1$", color=ms.INK, ha="left", va="top", fontsize=10.5,
            linespacing=1.05)
    # key, once: bar = batch 32, circle = batch 16
    ky = len(ROWS) - 0.35
    ax.barh(ky, 0.06, height=0.34, left=0.02, color=ms.OURS, clip_on=False)
    ax.text(0.11, ky, "$b = 32$", va="center", fontsize=10.5)
    ax.plot([0.50], [ky], marker="o", ms=7.5, mfc="white", mec=ms.INK, mew=1.4, ls="none", clip_on=False)
    ax.text(0.575, ky, "$b = 16$", va="center", fontsize=10.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in ROWS], fontsize=11)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlim(0, 1.3)
    ax.set_ylim(-0.55, len(ROWS) - 0.1)
    ax.set_xticks([0, 0.5, 1.0])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("relative data passes", fontsize=11)
    ax.spines["left"].set_visible(False)
    ms.save(fig, "figM4_passes")


if __name__ == "__main__":
    main()
