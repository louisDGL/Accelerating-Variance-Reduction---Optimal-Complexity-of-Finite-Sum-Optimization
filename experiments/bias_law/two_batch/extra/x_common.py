"""Helpers shared by the complementary runs (extra/x_*.py) of the two-batch study (10 December 2026).

The complementary runs answer the questions of the jury read (process/reviews/jury.md). They import the study's
modules read-only and write only under results/bias_law/two_batch/extra/.
"""
import json
import os
import socket
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STUDY = os.path.abspath(os.path.join(HERE, ".."))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
MAIN = os.path.join(ROOT, "results", "bias_law", "two_batch")      # results of the main phases (read-only here)
OUT = os.path.join(MAIN, "extra")                                  # results of the complementary runs
os.makedirs(OUT, exist_ok=True)
if STUDY not in sys.path:
    sys.path.insert(0, STUDY)
SQ2 = float(np.sqrt(2.0))


def meta(**design):
    """Provenance block stored in every result file."""
    try:
        commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip()
    except Exception:
        commit = "unknown"
    return {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "host": socket.gethostname().split(".")[0],
            "commit": commit, "python": sys.version.split()[0], "numpy": np.__version__, "design": design}


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    raise TypeError(type(o))


def dump(name, obj):
    """Atomic JSON dump into the extra results directory."""
    path = os.path.join(OUT, name)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_default)
    os.replace(tmp, path)
    return path


def append_line(name, obj):
    """Append one finished task to a JSON-lines file (call from the parent process only)."""
    with open(os.path.join(OUT, name), "a") as f:
        f.write(json.dumps(obj, default=_default) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_lines(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:      # a line cut by a kill: ignored
                    pass
    return rows


def mean_se(v, axis=0):
    """Mean and standard error over independent replications (first axis by default)."""
    v = np.asarray(v, dtype=float)
    n = v.shape[axis]
    return v.mean(axis), (v.std(axis, ddof=1) / np.sqrt(n) if n > 1 else np.full(v.mean(axis).shape, np.nan))


def ratio_jackknife(num, den):
    """Ratio of means of two paired samples, with a delete-one jackknife standard error."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    n = len(num)
    r = num.mean() / den.mean()
    loo = (num.sum() - num) / (den.sum() - den)
    return r, float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))


# LaTeX formatting, identical to analyze.py
def sci(x, digits=1):
    if x == 0 or not np.isfinite(x):
        return "0" if x == 0 else r"\infty"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10.0 ** e
    if round(abs(m), digits) >= 10.0:
        m, e = m / 10.0, e + 1
    return f"{m:.{digits}f}\\cdot10^{{{e}}}"


def pm(x, se, digits=None):
    if digits is None:
        digits = max(0, int(-np.floor(np.log10(se))) + 1) if se > 0 else 4
    return f"{x:.{digits}f}\\pm{se:.{digits}f}"


def scipm(x, se):
    if x == 0 or not np.isfinite(x):
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    return f"({x / 10.0 ** e:.2f}\\pm{se / 10.0 ** e:.2f})\\cdot10^{{{e}}}"


def write_macros(name, macros):
    """macros: {"XSomeName": ("LaTeX string, math mode not included", "provenance: file and key")}."""
    for k, v in macros.items():
        assert k.isalpha() and k.startswith("X"), k
        assert len(v) == 2 and all(isinstance(s, str) for s in v), (k, v)
    return dump(f"{name}_macros.json", {k: list(v) for k, v in macros.items()})
