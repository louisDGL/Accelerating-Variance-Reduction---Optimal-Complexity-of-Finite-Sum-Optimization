from common import *
p = core.load_problem("w8a", "ill"); X = p._X; a, b = X[:, 210] != 0, X[:, 188] != 0
print("rows with feature 210:", a.sum(), "188:", b.sum(), "both:", (a & b).sum())
import _ct_adam2 as v2
for seed in (58, 59, 60):
    f = v2.feed(p, seed, core.Recorder(p, 1), None); i = np.ix_([210, 188], [210, 188]); print(seed, "sampled", f.Sigma[i].round(2).tolist(), "true", (X[:, [210, 188]].T @ X[:, [210, 188]] / p.n).round(2).tolist())
