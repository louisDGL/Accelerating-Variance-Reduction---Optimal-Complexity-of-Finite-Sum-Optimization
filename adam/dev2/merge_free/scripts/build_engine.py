"""Builds adam/bench/methods/_mf_engine.py from the two submitted engines of the queue (file operations only).
Usage: python3 work/build_engine.py <queue inbox folder>"""
import re
import sys

inbox = sys.argv[1]
curv = open(inbox + "/1223-222842_design_adam_curv_adam_curv_psi/_curv.py").read()
tas = open(inbox + "/1223-222844_design_adam_sparse_adam_visit/_tas.py").read()

# ---- matrix branch: _curv.py from its DEFAULTS on (docstring and imports replaced by the header below)
i = curv.index("DEFAULTS = {")
curv_body = curv[i:]
curv_body = curv_body.replace('raise KeyError(f"_curv: unknown option', 'raise KeyError(f"_mf_engine (matrix): unknown option')
curv_body = curv_body.replace('"_curv: ', '"_mf_engine (matrix): ').replace('f"_curv: ', 'f"_mf_engine (matrix): ')
curv_body = curv_body.replace('os.environ.get("CURV_DEBUG", "0")', 'os.environ.get("MF_DEBUG", "0")')

# ---- diagonal branch: _tas.py from PLAIN on; its options() and LAST renamed
j = tas.index("# the documented setting of the switches that IS plain minibatch Adam")
tas_body = tas[j:]
tas_body = tas_body.replace("LAST = {}          # diagnostics of the last run of the process",
                            "TAS_LAST = {}      # diagnostics of the last run of the diagonal branch")
tas_body = tas_body.replace("def options(opts, cfg):", "def tas_options(opts, cfg):")
tas_body = tas_body.replace("o = options(opts, cfg)", "o = tas_options(opts, cfg)")
tas_body = tas_body.replace("    LAST.clear()\n    LAST.update({\"updates\": t, \"n_seen\": n_seen, \"options\": o})",
                            "    TAS_LAST.clear()\n    TAS_LAST.update({\"updates\": t, \"n_seen\": n_seen, \"options\": o})")
assert "TAS_LAST.update" in tas_body and "def tas_options" in tas_body

header = open("work/engine_header.txt").read()
tail = open("work/engine_tail.txt").read()
out = header + "\n\n# " + "=" * 110 + "\n# MATRIX BRANCH: the engine _curv.py of the lineage design_adam_curv, unchanged from its DEFAULTS on\n# " + "=" * 110 + "\n" + curv_body.rstrip() + "\n\n\n# " + "=" * 110 + "\n# DIAGONAL BRANCH: the engine _tas.py of the lineage design_adam_sparse, unchanged (options and LAST renamed)\n# " + "=" * 110 + "\n" + tas_body.rstrip() + "\n\n\n" + tail
open("adam/bench/methods/_mf_engine.py", "w").write(out)
print("written", len(out.splitlines()), "lines")
