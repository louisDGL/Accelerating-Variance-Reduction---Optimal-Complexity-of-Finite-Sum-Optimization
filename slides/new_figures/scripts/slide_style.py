"""Style of the new figures of the project talk (slides/new_figures/).

The figures reuse the talk mode of paper/scripts/explain_style.py (same palette, inks, sizes and build mechanism as
the lecture figures paper/talk/figures/figT*), but they are written to slides/new_figures/ so that the figures made
for this talk stay apart from the rest of the repository.

Run from the project root:  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python slides/new_figures/scripts/<script>.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "paper", "scripts"))
sys.dont_write_bytecode = True

import explain_style as es  # noqa: E402

es.MODES["talk"]["folder"] = OUT


def setup():
    return es.setup("talk")
