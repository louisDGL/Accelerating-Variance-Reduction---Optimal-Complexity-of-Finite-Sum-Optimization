"""openramp_sw: Ramp v2 with its switch moved to the domain of Laplace propagation: the second-order form (one quadratic model per row, one linear system per block)
wherever the unknowns of that form, (K - 1) d, are at most `unknowns` (300, the size up to which the study runs Laplace propagation), the first-order form of ramp_v2 elsewhere.

Why. At the gap 1e-6 Ramp loses to the best published method (Laplace propagation, LP) on every task where LP runs, and by a factor 3 to 30 on the tasks where Ramp's own switch
(two classes, n >= d^2, d <= 100) sends a small problem to its first-order form: kc2, wdbc, qsar-biodeg, pc3, pc4, cylinder-bands, and every task with more than two classes.
  * two classes, full rows, d <= unknowns: RampNewton of harness/methods/ramp_newton.py, verbatim (as copied in ideas/ramp_v2.py), whatever n;
  * more than two classes, full rows, (K - 1) d <= unknowns: ideas/newtonk2_b.py (RampNewton for K classes, with its three fixes), its own settings;
  * elsewhere: ideas/ramp_v2.py's first-order form (RampSAGA with the end-of-pass extrapolation and the floored restart).
The two forms are loaded from their own files (unchanged); the version of this record is the sha of this file only.
Closest published: Laplace propagation (Smola, Vishwanathan and Eskin 2003) and the incremental Newton method NIM (Rodomanov and Kropotov 2016) for the second form;
the switch by size is that of Ramp itself with another threshold. Development results only."""
import importlib.util
import pathlib


def _load(name):
    p = pathlib.Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_openramp_{name}", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V2 = _load("ramp_v2")
NK = _load("newtonk2_b")

KNOBS = dict(V2.KNOBS, unknowns=300,    # the second-order form up to (K - 1) d unknowns (full rows); 0: Ramp's own switch (ramp_v2 exactly)
             kform=1)                   # 1: newtonk2_b for K > 2 within `unknowns`; 0: the first-order form for K > 2


def form(prob, o):
    if prob.sparse:
        return "saga"
    if not o["unknowns"]:
        return "newton" if V2.newton_form(prob) else "saga"
    q = (prob.K - 1) * prob.d
    if prob.K == 2 and q <= o["unknowns"]:
        return "newton"
    if prob.K > 2 and o["kform"] and q <= o["unknowns"]:
        return "newtonk"
    return "saga"


def run(prob, knobs, seed, rec):
    f = form(prob, knobs)
    if f == "newton":
        return V2.run_newton(prob, knobs, seed, rec)
    if f == "newtonk":
        return NK.run(prob, dict(NK.KNOBS), seed, rec)
    return V2.run_saga(prob, knobs, seed, rec)
