"""One more block for `blocks.py`: the published methods on suite E (the LIBSVM sets of Amendment 8) at the ridge 1/n.

The count of A8.2 compares each registered method with "the best published method (roster and added ones)" on these sets. The plan of block 4 holds the two registered methods, tuned
Adam and the standard solvers, but not the published methods: this was seen on 26 December 2026, during the test. The units below are those of block 8 (`blocks.published`), with the
rivals of the main table, without timings (A8.2 counts reads); same functions, same tuning, same seeds. `blocks.py` is locked and does not change: the block is added at run time.

  python3 adam/recognized/published_e.py show 4-E-published
  python3 adam/recognized/published_e.py status 4-E-published
  python3 adam/recognized/published_e.py run 4-E-published JOB          (one job of the plan, on the machine where it is called)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import blocks  # noqa: E402
import rivals  # noqa: E402

NAME = "4-E-published"


def units():
    main = [u for p in blocks.fresh("libsvm") for u in blocks.rival_units(p, rivals.MAIN)]
    return main + [u for u in blocks.published("libsvm") if u[0] != "timing"]


blocks.BLOCKS[NAME] = ("published methods on suite E, for the count of A8.2: the row methods, compiled, and those written in numpy; no timing", units)

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("show", "status", "run") or sys.argv[2] != NAME:
        sys.exit(__doc__)
    sys.exit(blocks.main())
