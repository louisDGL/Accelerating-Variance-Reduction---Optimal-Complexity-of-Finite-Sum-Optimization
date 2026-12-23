"""Writes the thin oracle method files orc_<form>_<metric>[_nus].py of the private copy (agent diag_oracle).
Usage: python3 make_orc.py   (from the root of the private copy)"""
import os

DST = os.path.join("adam", "bench", "methods")
TEMPLATE = '''"""ORACLE diagnostic of agent diag_oracle (not a method of the benchmark): SAGA table estimator, {form} step,
preconditioned by the metric "{metric}" computed at the stored solution W_ref (uncharged), sampling {sampling}.
Engine: _orc.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _orc  # noqa: E402

SPEC = {{
    "name": "{name}",
    "hypers": {hypers},
    "fixed": {{"metric": "{metric}", "form": "{form}", "sampling": "{sampling}", "alpha": 0.5, "order": "iid"}},
    "default": None,
    "source": "oracle diagnostic (diag_oracle, 23 Dec 2026): metric from W_ref, not charged; not a method",
    "needs_dense": {dense},
    "role": "arm",
}}


def run(prob, cfg, seed, rec):
    return _orc.run_orc(prob, cfg, seed, rec, "{metric}", "{form}", "{sampling}", 0.5)
'''

TEMPLATE_DG = '''"""ORACLE diagnostic of agent diag_oracle (not a method of the benchmark): SAGA table estimator, {form} step,
preconditioned by the DIAGONAL metric "{metric}" computed at the stored solution W_ref (uncharged). Engine: _orc_dg.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _orc_dg  # noqa: E402

SPEC = {{
    "name": "{name}",
    "hypers": {hypers},
    "fixed": {{"metric": "{metric}", "form": "{form}", "sampling": "uniform", "order": "iid"}},
    "default": None,
    "source": "oracle diagnostic (diag_oracle, 23 Dec 2026): diagonal metric from W_ref, not charged; not a method",
    "needs_dense": False,
    "role": "arm",
}}


def run(prob, cfg, seed, rec):
    return _orc_dg.run_diag(prob, cfg, seed, rec, "{metric}", "{form}")
'''

HYP = {
    "linear": '{"lr": {"center": 0.25, "kind": "log"}}',
    # normalized: length per update in the metric norm; centre: the distance |W_ref| in the metric covered in about
    # half a pass (lambda prob: 2 * wnorm * b / n); q as every cooldown of the benchmark
    "normalized": '{"lr": {"center": lambda prob: 2.0 * float(_orc.load(prob.name, "%s", "__wnorm")) * prob.b / '
                  'prob.n, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}}',
    "normalized_dg": '{"lr": {"center": lambda prob: 2.0 * float(_orc_dg.load_diag(prob.name, "%s", "__wnorm")) * prob.b / '
                     'prob.n, "kind": "log"}, "q": {"center": 0.85, "kind": "log1m"}}',
    "clipped": '{"lr": {"center": 0.25, "kind": "log"}, "c": {"center": lambda prob: 2.0 * float(_orc.load('
               'prob.name, "%s", "__wnorm")) * prob.b / prob.n, "kind": "log"}}',
}

PLAN = [("linear", m, "uniform") for m in ("adam_sqrt", "adam_v", "hdiag", "kron", "h0", "href", "lr64d")]
PLAN += [("normalized", m, "uniform") for m in ("href", "h0", "adam_sqrt")]
PLAN += [("clipped", m, "uniform") for m in ("href", "h0", "adam_sqrt")]
PLAN += [("linear", m, "nus") for m in ("href", "h0")]
PLAN += [(f, m, "uniform") for f in ("normalized", "clipped") for m in ("hmid90", "hbd90", "hlev16", "hlev4", "hsub16")]
PLAN += [(f, m, "uniform") for f in ("linear", "normalized") for m in ("hdiag_dg", "adam_sqrt_dg", "eye_dg")]
PLAN += [("normalized", "href", "nus"), ("normalized", "hlev16", "nus")]
PLAN += [("normalized", "hlev16w", "nus")]
PLAN += [("linear", "hlev16", "uniform"), ("linear", "hsub16", "uniform"), ("linear", "hmid90", "uniform")]

ABBR = {"linear": "lin", "normalized": "nrm", "clipped": "clp"}
for form, metric, sampling in PLAN:
    name = f"orc_{ABBR[form]}_{metric}" + ("_nus" if sampling == "nus" else "")
    key = form + ("_dg" if metric.endswith("_dg") and form == "normalized" else "")
    hyp = HYP[key] % metric[:-3 if metric.endswith("_dg") else None] if "%s" in HYP[key] else HYP[key]
    with open(os.path.join(DST, name + ".py"), "w") as f:
        if metric.endswith("_dg"):
            f.write(TEMPLATE_DG.format(form=form, metric=metric[:-3], name=name, hypers=hyp))
        else:
            f.write(TEMPLATE.format(form=form, metric=metric, sampling=sampling, name=name, hypers=hyp,
                                    dense="True"))
    print(name)
