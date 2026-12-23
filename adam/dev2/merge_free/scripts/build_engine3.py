"""Builds adam/bench/methods/_mf_engine3.py from two submitted engines of the queue (file operations only):
the matrix branch from _cc_curv.py (lineage cheapcurv, submission 1223-224730: _curv.py of design_adam_curv plus the
edge form of the curvature), the diagonal branch from _tas.py (lineage design_adam_sparse, submission 1223-222844).
Usage: python3 work/build_engine3.py <queue inbox folder>"""
import sys

inbox = sys.argv[1]
curv = open(inbox + "/1223-224730_cheapcurv_cc_curv_edge/_cc_curv.py").read()
tas = open(inbox + "/1223-222844_design_adam_sparse_adam_visit/_tas.py").read()

i = curv.index("DEFAULTS = {")
curv_body = curv[i:]
n_names = curv_body.count("_cc_curv: ")
curv_body = curv_body.replace("_cc_curv: ", "_mf_engine3 (matrix): ")
assert 'os.environ.get("CURV_DEBUG", "0")' in curv_body or "DEBUG" in curv_body

j = tas.index("# the documented setting of the switches that IS plain minibatch Adam")
tas_body = tas[j:]
tas_body = tas_body.replace("LAST = {}          # diagnostics of the last run of the process",
                            "TAS_LAST = {}      # diagnostics of the last run of the diagonal branch")
tas_body = tas_body.replace("def options(opts, cfg):", "def tas_options(opts, cfg):")
tas_body = tas_body.replace("o = options(opts, cfg)", "o = tas_options(opts, cfg)")
tas_body = tas_body.replace("    LAST.clear()\n    LAST.update({\"updates\": t, \"n_seen\": n_seen, \"options\": o})",
                            "    TAS_LAST.clear()\n    TAS_LAST.update({\"updates\": t, \"n_seen\": n_seen, \"options\": o})")
assert "TAS_LAST.update" in tas_body and "def tas_options" in tas_body

header = open("work/engine3_header.txt").read()
tail = open("work/engine_tail.txt").read()
bar = "# " + "=" * 110
out = (header + "\n\n" + bar + "\n# MATRIX BRANCH: the engine _cc_curv.py of the lineage cheapcurv, unchanged from its DEFAULTS on\n" + bar
       + "\n" + curv_body.rstrip() + "\n\n\n" + bar
       + "\n# DIAGONAL BRANCH: the engine _tas.py of the lineage design_adam_sparse, unchanged (options and LAST renamed)\n"
       + bar + "\n" + tas_body.rstrip() + "\n\n\n" + tail)
open("adam/bench/methods/_mf_engine3.py", "w").write(out)
print("written", len(out.splitlines()), "lines;", n_names, "error messages renamed")
