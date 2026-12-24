"""Development driver entry for a method file: METHOD=name, its own default configuration."""
import importlib, os
M = importlib.import_module(os.environ["METHOD"])
LAST = {}
def run_mc(prob, cfg, seed, rec, opt):
    c = dict(M.SPEC["default"](prob)); c.update({k: v for k, v in opt.items() if k in c})
    return M.run(prob, c, seed, rec)
