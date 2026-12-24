VARIANTS = [
    ("g1 p=3/4, importance part only if psi >= 1/2", dict(exponent=0.75, imp_min=0.5)),
    ("g2 p=3/4, importance part by the old rule", dict(exponent=0.75)),
    ("g3 p=1, imp only if psi >= 1/2", dict(exponent=1.0, imp_min=0.5)),
    ("g4 p=1/2, imp only if psi >= 1/2", dict(exponent=0.5, imp_min=0.5)),
    ("g5 p=3/4, imp only if psi >= 1/2, beta1 = 0", dict(exponent=0.75, imp_min=0.5, beta1=0.0)),
    ("g6 p=3/4, imp only if psi >= 1/2, beta1 = 0.97", dict(exponent=0.75, imp_min=0.5, beta1=0.97)),
]
GRID = [0.03 * 2.0 ** (k - 7.5) for k in range(16)]
