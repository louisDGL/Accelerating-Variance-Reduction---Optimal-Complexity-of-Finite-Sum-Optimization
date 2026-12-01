"""Slide 4: the paper's Figure 1 (SAGA against Proposition 5.9) with the notation of the talk.

The drawing functions and the checks against results/digest.md and results/B3_summary.json are those of the paper's
script (paper/scripts/make_figR1_classical.py, imported unchanged). One difference in the drawing, made in this script:
the y-label of panel (a) names the minimizer W_* (as on slides 3 and 5) instead of the paper's eta*; in the talk eta_t
is Muon's learning rate. The paper's figure is not touched.

Data. Panels (b) and (c) are read from results/B3_summary.json, as in the paper's script. Panel (a) needs the stored
runs of results/B3.pkl, a cache that git ignores; when it is absent, the five runs of panel (a) (kappa = 1e4,
alpha = 1) are recomputed in memory with the calls of experiments/exp_B3_tightness.py (same problem, seeds,
recording and instrumentation), and nothing is written to results/. The end point of the mean curve must agree with
the digest at its printed precision, or no figure is drawn. Against B3_summary.json the paper's script asks stored
runs for a relative 1e-12 and for identical constants; recomputed runs differ from the stored ones by rounding only
(on 1 December 2026: R^2 by one ulp, 2.2e-16 relative, mu identical, final E D_t by 7.5e-11 relative after 1e5
iterations), so for them the tolerances are 1e-14 on R^2 and mu and 1e-9 on the end point. Without B3.pkl the check
of the whole summary against the 15 stored configurations (seed_statistics of the paper's script) is skipped: it
concerns panels (b) and (c), which are the paper's numbers unchanged.

Run from the project root (about two minutes without the cache):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 slides/new_figures/scripts/make_figR1_classical_talk.py
Output: slides/new_figures/figR1_classical_talk.{png,pdf}
"""
import importlib.util
import os
import sys
import types

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.abspath(os.path.join(HERE, ".."))                       # slides/new_figures
NAME = "figR1_classical_talk"
YLABEL_A = r"squared distance to $W_\ast$"

sys.modules["common"] = types.SimpleNamespace(FIGURES=OUT)              # plotstyle saves to common.FIGURES


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R1 = _load(os.path.join(ROOT, "paper", "scripts", "make_figR1_classical.py"), "make_figR1_classical")


def runs_panel_a():
    """The five runs of panel (a), recomputed as experiments/exp_B3_tightness.py (run_all) computes them."""
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    exp_common = _load(os.path.join(ROOT, "experiments", "common.py"), "exp_common")   # not the 'common' above
    from vrlab import algorithms
    n, d, passes, seeds = 1000, 50, 100, list(range(5))                 # the full (not --quick) B3 configuration
    prob = exp_common.logistic_problem(n, d, R1.KAPPA_A, R1.ALPHA_A, seed=0)
    theta0 = R1.np.zeros(d)
    runs = []
    for s in seeds:
        r = algorithms.saga(prob, theta0, passes=passes, seed=s, record_every=max(1, n // 20),
                            instrument_every=max(1, n // 10), stop_D=1e-26)
        runs.append(exp_common.strip_run(r))
        print(f"   seed {s}: final D {r['D'][-1]:.3e}", flush=True)
    return {"config": dict(n=n, d=d, seeds=seeds, passes=passes), "runs": {(R1.KAPPA_A, R1.ALPHA_A): runs}}


RTOL_CONSTANTS, RTOL_FINAL = 1e-14, 1e-9          # recomputed runs only (see the docstring)


def check_recomputed(summary, curves, bad):
    """Replace the two checks of the paper's script that only stored runs can pass bit for bit (end point against
    B3_summary.json at 1e-12, identical constants) by tolerances for rounding; keep every other disagreement."""
    k_a = R1.key(R1.KAPPA_A, R1.ALPHA_A)
    kept = [line for line in bad if not (line.startswith(k_a + " final E D_t: B3.pkl") and "B3_summary.json" in line)
            and not line.startswith(k_a + ": constants")]
    final, ref = float(curves["mean"][-1]), summary["attribution"][k_a]["final_D"]
    if not R1.np.isclose(final, ref, rtol=RTOL_FINAL, atol=0.0):
        kept.append(f"{k_a} final E D_t: recomputed {final!r}, B3_summary.json {ref!r} (rtol {RTOL_FINAL:g})")
    prob = summary["problems"][k_a]
    if prob["n"] != curves["n"] or not all(R1.np.isclose(curves[c], prob[c], rtol=RTOL_CONSTANTS, atol=0.0)
                                           for c in ("R2", "mu")):
        kept.append(f"{k_a}: recomputed constants differ from B3_summary.json (rtol {RTOL_CONSTANTS:g})")
    print(f"recomputed runs: end point {final!r} against {ref!r} (relative {abs(final - ref) / ref:.1e}); "
          f"R^2 {curves['R2']!r} against {prob['R2']!r}, mu {curves['mu']!r} against {prob['mu']!r}")
    return kept


def main():
    summary = R1.load_summary()
    cached = os.path.exists(os.path.join(R1.RESULTS, "B3.pkl"))
    res = R1.load_runs() if cached else runs_panel_a()
    curves = R1.data_curves(res)
    speed, shares = R1.data_speedup(summary), R1.data_shares(summary)
    bad_runs = []
    if cached:
        seed_range, bad_runs, count_runs = R1.seed_statistics(res, summary)
        R1.print_numbers(curves, speed, shares, seed_range)
    bad, count = R1.check_digest(summary, curves)
    if not cached:
        bad = check_recomputed(summary, curves, bad)
    if bad or bad_runs:
        for line in bad + bad_runs:
            print("   ", line)
        raise SystemExit("the figure is not drawn: the numbers above disagree with the digest or the summary")
    print(f"digest check: {count} numbers agree (panel (a) end point {curves['mean'][-1]:.6e}, "
          f"{'stored' if cached else 'recomputed'} runs)")
    ps = R1._plotstyle()
    fig = R1.build_figure(ps, curves, speed, shares)
    fig.axes[0].set_ylabel(YLABEL_A, labelpad=R1.YPAD)
    R1.check_layout(fig)
    ps.savefig(fig, NAME)


if __name__ == "__main__":
    main()
