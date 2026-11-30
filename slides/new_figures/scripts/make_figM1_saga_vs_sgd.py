"""Main-talk graph 1 of 4 (slide 2): SGD stalls at a noise floor, SAGA does not.

The data are those of panel (b) of the lecture figure figT02 (paper/scripts/make_figT02_saga_table.py, whose
simulation functions are imported unchanged): ridge logistic regression, n = 50, d = 2, kappa = 20, both methods with
the SAME constant step gamma = 1/(4 R^2) (the step of Proposition 5.9 of Bach's book) and the same sampled indices;
median over 20 seeds of the squared distance to the minimizer, band = range over the seeds. The SGD floor is the floor
of this constant-step experiment (a decreasing step would let SGD converge, slowly).

Run:    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python slides/new_figures/scripts/make_figM1_saga_vs_sgd.py
Output: slides/new_figures/figM1_saga_vs_sgd.{pdf,png}
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import main_style as ms  # noqa: E402

sys.path.insert(0, os.path.join(ms.ROOT, "paper", "scripts"))
sys.path.insert(0, ms.ROOT)
import make_figT02_saga_table as t02  # noqa: E402
import numpy as np  # noqa: E402

plt = ms.setup()


def main():
    D = t02.data()
    S = D["stats"]
    fig, ax = plt.subplots(figsize=(2.3, 2.1), layout="constrained")
    for m, c in (("SGD", ms.NO_TABLE), ("SAGA", ms.SAGA)):
        p = S[m]["passes"]
        ax.fill_between(p, S[m]["D_lo"], S[m]["D_hi"], color=c, alpha=0.18, lw=0)
        ax.plot(p, S[m]["D_med"], color=c)
    ax.set_yscale("log")
    ax.set_xlim(0, 40)
    ax.set_ylim(1e-27, 1e3)
    ax.set_yticks([1e0, 1e-8, 1e-16, 1e-24])
    ax.minorticks_off()
    ax.tick_params(labelsize=10)
    ax.set_xlabel("passes over the data", fontsize=11)
    ax.set_ylabel(r"$\|W_t - W_\ast\|^2$", fontsize=11)
    sgd_level = float(np.median(S["SGD"]["D_med"][len(S["SGD"]["D_med"]) // 2:]))
    ax.text(39, sgd_level * 30, "SGD: noise floor", color=ms.INK, ha="right", va="bottom", fontsize=11)
    ax.text(17, 1e-17, "SAGA", color=ms.INK, ha="left", va="center", fontsize=11)
    ms.save(fig, "figM1_saga_vs_sgd")
    print(f"SGD median floor (second half) {sgd_level:.2e}; SAGA final median {S['SAGA']['D_med'][-1]:.2e}; "
          f"step 1/(4R^2) = {D['gamma']:.4f}")


if __name__ == "__main__":
    main()
