"""Macros of the complementary runs (extra/x_*.py) of the two-batch study, for analyze.py.

Each run writes results/bias_law/two_batch/extra/<name>_macros.json:
    {"XSomeName": ["LaTeX string", "provenance"], ...}
collect() merges these files. Names are letters only and start with "X" (the macro is \\tbXSomeName).

Hook for analyze.py (three lines):
    from extra.extra_macros import collect
    for name, (tex, src) in collect().items():
        put(name, tex, src)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
RES = os.path.join(ROOT, "results", "bias_law", "two_batch", "extra")


RUNS = ("bigb", "cdiag", "coolx", "eta", "heavy", "inst", "logit", "momx", "ns", "runsx", "sgd",
        "wor")                                           # one macro file per run; other files (first passes) are ignored


def collect():
    out = {}
    for run in RUNS:
        path = os.path.join(RES, f"{run}_macros.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            d = json.load(f)
        for name, (tex, src) in d.items():
            assert name.isalpha() and name.startswith("X"), (path, name)
            assert name not in out, (path, name)
            out[name] = (tex, src)
    return out


if __name__ == "__main__":
    for k, (tex, src) in sorted(collect().items()):
        print(f"{k:30s} {tex:44s} <- {src}")
