B = dict(exponent=0.5, diag_imp=False)
VARIANTS = [
    ("f1 p=1/2, no imp, damp 0.1", dict(B, diag_damp=0.1)),
    ("f2 damp 0.3", dict(B, diag_damp=0.3)),
    ("f3 damp 1", dict(B, diag_damp=1.0)),
    ("f4 damp 4", dict(B, diag_damp=4.0)),
    ("f5 damp 1, beta1 = 0", dict(B, diag_damp=1.0, beta1=0.0)),
    ("f6 damp 1, beta1 = 0.5", dict(B, diag_damp=1.0, beta1=0.5)),
    ("f7 damp 1, p = 1", dict(B, diag_damp=1.0, exponent=1.0)),
    ("f8 damp 0.3, p = 3/4", dict(B, diag_damp=0.3, exponent=0.75)),
    ("f9 damp 0, beta1 = 0.5", dict(B, beta1=0.5)),
    ("f10 damp 0, p = 1/4", dict(B, exponent=0.25)),
]
GRID = [0.005 * 2.0 ** k for k in range(14)]
