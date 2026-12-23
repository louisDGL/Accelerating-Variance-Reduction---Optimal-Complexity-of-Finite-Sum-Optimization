"""Re-run of the bit-exactness checks of check_zm2.py after options were added to _zm_tad.py and _zm_curv.py."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_zm2  # noqa: E402
check_zm2.checks()
