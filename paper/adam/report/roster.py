"""The published methods of the benchmark, as read by make_numbers.py: one line per METHOD FILE of role "published".

This file holds words only (what a file does, its reference, the group it is counted in). The numbers (how many
methods, which hyperparameters are tuned, what they reach) are computed by make_numbers.py from the SPEC of the method
files and from the stored results. A published file that has no line here makes make_numbers.py stop: add a line.

Fields:  method   name of the method, common to all the files that implement it: the count of methods counts these
         family   key of FAMILIES
         short    name printed in the tables of results
         what     what it does, in one line
         cite     BibTeX keys (refs_*.bib)
         origin   "print": a method found in a publication; "project": written by this project (paper S or this study).
                  Such a file is counted among the methods to beat, as registered, but not among the published ones
         variant  empty for the form of the source; otherwise what the file changes
         read     note of paper/adam/notes/ in which an agent other than the author of the file read it ("" = none).
                  For the methods added in the second round the verdicts of the auditor (audit.json) are used as well
Sources: SPEC and docstring of each file; notes bench_methods_*.md, bench_check_*.md, v2_base_published.md,
v2_zoo_momentum.md, v2_zoo_precond.md, v2_zoo_vr.md, v2_stepfree.md, v2_freecurv.md, v3_audit_published.md, v3_check_baselines_a.md, v3_check_baselines_b.md.
"""

FAMILIES = [
    ("sg", "Minibatch gradients without memory of the rows"),
    ("adam", "Published variants of Adam"),
    ("vr", "Variance-reduced gradient methods"),
    ("vrm", "Variance reduction in a metric"),
    ("newton", "Newton-type and quasi-Newton methods"),
    ("dual", "Dual coordinate ascent"),
]


def E(method, family, short, what, cite, origin="print", variant="", read=""):
    return dict(method=method, family=family, short=short, what=what, cite=cite, origin=origin, variant=variant, read=read)


SRC, VAR = "bench_check_sources.md", "bench_check_variants.md"
CKA, CKB, AP = "v3_check_baselines_a.md", "v3_check_baselines_b.md", "v3_audit_published.md"
CKC = "v3_check_baselines_c.md"
SR = "residuals of the reference point stored (one gradient per row and update instead of two)"

ROSTER = {
    # ---- minibatch gradients
    "sgd": E("SGD", "sg", "SGD", "minibatch gradient, step decreasing as $1/t$", "", read=SRC),
    "adam": E("Adam", "sg", "Adam", "minibatch Adam, bias corrections, step decreasing as $1/t$", "ax1412_6980", read=SRC),
    "sf_dog": E("DoG", "sg", "DoG", "SGD whose step is the distance travelled over the root of the sum of squared "
                "gradient norms; averaged iterate", "ax2302_12022", read=CKB),
    # ---- variants of Adam
    "zm_nadam": E("NAdam", "adam", "NAdam", "Adam with Nesterov's look-ahead in the first moment", "dozat2016nadam", read=CKB),
    "zm_amsgrad": E("AMSGrad", "adam", "AMSGrad", "divides by the running maximum of the second moment", "ax1904_09237", read=CKB),
    "zm_adabelief": E("AdaBelief", "adam", "AdaBelief", "second moment of the gradient minus its running mean", "ax2010_07468", read=CKB),
    "zm_adan": E("Adan", "adam", "Adan", "three moments: gradient, difference of gradients, squared look-ahead", "ax2208_06677",
                 variant="initial values set to zero, not those of the source", read=CKB),
    "zm_adan2": E("Adan", "adam", "Adan", "the same with the initial values of the source", "ax2208_06677", read=CKB),
    "zm_adopt": E("ADOPT", "adam", "ADOPT", "divides by the previous second moment, before the momentum", "ax2411_02853", read=CKB),
    "zm_adopt_clip": E("ADOPT", "adam", "ADOPT (clip)", "the clipped form of the same paper", "ax2411_02853", read=CKB),
    "zm_ademamix": E("AdEMAMix", "adam", "AdEMAMix", "first moment with a fast and a slow average", "ax2409_03137", read=CKB),
    "zm_lion": E("Lion", "adam", "Lion", "sign of an interpolation between momentum and gradient; no second moment", "ax2302_06675", read=CKB),
    "zp_adahessian": E("AdaHessian", "adam", "AdaHessian", "second moment of a random estimate of the diagonal of the Hessian", "ax2006_00719", read=CKB),
    "zp_sophia": E("Sophia", "adam", "Sophia", "average of a diagonal curvature estimate (labels drawn from the model), clipped step", "ax2305_14342", read=CKB),
    "zp_shampoo": E("Shampoo", "adam", "Shampoo", "inverse fourth roots of two matrix second moments, left and right", "ax1802_09568", read=CKB),
    "zp_soap": E("SOAP", "adam", "SOAP", "Adam in the eigenbasis of Shampoo's two matrices", "ax2409_11321", read=CKB),
    "sf_prodigy": E("Prodigy", "adam", "Prodigy", "Adam whose step grows with an estimate of the distance to the solution", "ax2306_06101", read=CKB),
    "sf_sfadam": E("Schedule-free Adam", "adam", "SF-Adam", "averaging of the iterates in place of a schedule", "ax2405_15682", read=CKB),
    "zv_mars": E("MARS", "adam", "MARS", "recursive variance-reduced momentum in the first moment", "ax2411_10438", read=CKB),
    "zv_vradam": E("VRAdam", "adam", "VRAdam", "SVRG estimator inside Adam, moments reset at each reference point", "ax2210_05607", read=CKB),
    "zv_vradam_sr": E("VRAdam", "adam", "VRAdam*", "the same iteration", "ax2210_05607", variant=SR, read=CKB),
    "adamsaga": E("AdamSAGA", "adam", "AdamSAGA", "SAGA estimator in both moments of Adam, constant step", "ax2307_12615", read=SRC),
    "table_adam": E("Table-fed Adam", "adam", "table Adam", "the same with $\\bo=\\bt=0.7$, $\\varepsilon=0$ and a geometric cooldown "
                    "(Finding~5)", "", origin="project", read=SRC),
    # ---- variance-reduced gradient methods
    "sag_ls": E("SAG", "vr", "SAG", "average of a table of gradients, one entry per row; line search in the default form", "ax1309_2388", read=SRC),
    "saga": E("SAGA", "vr", "SAGA", "unbiased correction of the mean of the table", "ax1407_0202,ax1901_09401", read=SRC),
    "nus_saga": E("Non-uniform SAGA", "vr", "NU-SAGA", "SAGA, half of the draws in proportion to the smoothness of the rows", "ax1504_04406", read=SRC),
    "lsvrg": E("Loopless SVRG", "vr", "L-SVRG", "reference point renewed at random", "ax1901_08689", read=SRC),
    "lsvrg_sr": E("Loopless SVRG", "vr", "L-SVRG*", "the same iteration", "ax1901_08689", variant=SR, read=VAR),
    "svrg_bb": E("SVRG-BB", "vr", "SVRG-BB", "SVRG with Barzilai--Borwein step sizes", "ax1605_04131", read=SRC),
    "lkatyusha": E("Loopless Katyusha", "vr", "L-Katyusha", "accelerated loopless SVRG, strong convexity set to $\\lambda$", "ax1901_08689", read=SRC),
    "lkatyusha_mu": E("Loopless Katyusha", "vr", "L-Katyusha*", "the same iteration", "ax1901_08689",
                      variant="strong-convexity constant tuned", read=VAR),
    "lkatyusha_sr": E("Loopless Katyusha", "vr", "L-Katyusha*", "the same iteration", "ax1901_08689",
                      variant="strong-convexity constant tuned; " + SR, read=VAR),
    "lkatyusha_sr1": E("Loopless Katyusha", "vr", "L-Katyusha*", "the same iteration", "ax1901_08689", variant=SR, read=CKA),
    # ---- variance reduction in a metric
    "scaled_lsvrg": E("Scaled L-SVRG", "vrm", "scaled L-SVRG", "loopless SVRG divided by the root of an average of squared gradients", "ax2206_00285",
                      variant="two constants fixed that the source tunes", read=SRC),
    "sketchysaga_ssn": E("SketchySAGA", "vrm", "SketchySAGA", "SAGA in the metric of a sub-sampled Hessian, renewed once per pass", "ax2309_02014", read=SRC),
    "sketchysaga_nys": E("SketchySAGA", "vrm", "SketchySAGA (Nys.)", "the same with a Nystr\\\"om approximation of rank $10$", "ax2309_02014", read=SRC),
    "cov_saga": E("Covariance-metric SAGA", "vrm", "cov.-SAGA", "SAGA in the metric of the damped feature covariance (paper~S)", "", origin="project", read=SRC),
    "cov_saga_box2": E("Covariance-metric SAGA", "vrm", "cov.-SAGA", "the same", "", origin="project", variant="second search box", read=VAR),
    "saga_muon": E("SAGA-Muon", "vrm", "SAGA-Muon", "polar factor of the SAGA estimate, geometric cooldown (paper~S)", "", origin="project", read=SRC),
    # ---- Newton-type
    "lbfgs": E("L-BFGS", "newton", "L-BFGS", "full gradients; the implementation of SciPy", "", read=SRC),
    "newton_cg": E("Newton-CG", "newton", "Newton-CG", "full gradients, conjugate gradients on the full Hessian, line search", "ax1609_08502", read=SRC),
    "newton_cg_sub": E("Sub-sampled Newton-CG", "newton", "sub. Newton-CG", "full gradients, conjugate gradients on a sampled Hessian", "ax1609_08502", read=SRC),
    "newton_exact": E("Newton's method", "newton", "Newton", "exact Hessian, exact solve, line search", "boyd2004convex", read=CKC),
    "bp_tron": E("TRON", "newton", "TRON", "trust-region Newton method of LIBLINEAR", "lin2008trust", read=AP),
    "bp_dss_ncg": E("Dynamic-sample Newton-CG", "newton", "dyn. Newton-CG", "sample of the gradient grown by a variance test", "byrd2012sample", read=AP),
    "bp_ssn_uniform": E("Sub-sampled Newton, uniform", "newton", "sub. Newton (unif.)", "full gradients, Hessian on uniformly drawn rows, exact solve, line search", "ax1601_04737", read=CKA),
    "bp_ssn_bns": E("Sub-sampled Newton, block norms", "newton", "sub. Newton", "the same, rows drawn in proportion to their curvature", "ax1607_00559,ax1601_04737", read=CKA),
    "bp_ssn_bns_c20": E("Sub-sampled Newton, block norms", "newton", "sub. Newton (def.)", "the same", "ax1607_00559,ax1601_04737",
                        variant="sample size of the source, not tuned", read=CKA),
    "fc_slbfgs": E("Stochastic L-BFGS", "newton", "SLBFGS", "SVRG estimator in a metric built from sampled Hessian products", "ax1508_02087", read=CKA),
    "bp_nim": E("NIM", "newton", "NIM", "incremental Newton: one second-order model per row, cyclic order, exact solve", "rodomanov2016superlinearly", read=CKA),
    "bp_nim_step": E("NIM", "newton", "NIM (step)", "the same", "rodomanov2016superlinearly", variant="step length tuned", read=CKA),
    "bp_nim_b1": E("NIM", "newton", "NIM ($b=1$)", "the same", "rodomanov2016superlinearly", variant="one row per update", read=CKA),
    "bp_nim_sgd": E("NIM", "newton", "NIM (SGD start)", "the same", "rodomanov2016superlinearly", variant="first pass by SGD, its step tuned", read=CKA),
    "bp_nim_pub": E("NIM", "newton", "NIM (CG)", "the same", "rodomanov2016superlinearly", variant="inexact conjugate gradients, as in the authors' public code", read=CKC),
    "bp_ssn_unit": E("Sub-sampled Newton, block norms", "newton", "sub. Newton (unit)", "the same, unit steps without line search, as printed", "ax1607_00559,ax1601_04737", read=CKC),
    "bp_ssn_unit_c20": E("Sub-sampled Newton, block norms", "newton", "sub. Newton (unit, def.)", "the same", "ax1607_00559,ax1601_04737",
                         variant="sample size of the source, not tuned", read=CKC),
    # ---- dual
    "bp_dcd_lr": E("Dual coordinate descent", "dual", "dual CD", "exact ascent on one dual variable at a time ($b=1$); two classes", "yu2011dual", read=AP),
    "bp_dcd_me": E("Dual coordinate descent", "dual", "dual CD", "the same for more than two classes ($b=1$)", "yu2011dual", read=AP),
    "bp_mbsdca": E("Mini-batch SDCA", "dual", "mb-SDCA", "the same in blocks of $b$ rows, damped; two classes", "ax1507_08322",
                   variant="reshuffled blocks, damping tuned", read=AP),
}

# What a tuned hyperparameter is, by the name it has in the SPEC; (file, name) overrides name.
HYPERS = {
    "lr": "step", "q": "cooldown", "delta": "damping", "L": "smoothness constant", "mu_mult": "strong convexity",
    "lr0": "first step", "step_scale": "step multiplier", "rho": "ridge of the metric", "frac": "sample share",
    "maxcg": "number of CG steps", "gamma": "decay of the step", "eps": "$\\varepsilon$", "beta2": "$\\bt$", "k": "power of the curvature",
    "alpha": "step length", "c": "sample size", "beta": "damping", "R": "tolerance of CG", "theta": "variance test",
    "horizon": "length of the schedule", "warmup": "warm-up", "gam": "step of the first pass",
    ("zp_sophia", "gamma"): "clipping factor", ("zv_mars", "gamma"): "correction weight", ("sf_prodigy", "gamma"): "step multiplier",
    ("sf_dog", "alpha"): "first distance",
}
