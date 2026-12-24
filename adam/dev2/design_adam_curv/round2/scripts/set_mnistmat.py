B = dict(auto_diag=False, imp_min=0.5)
VARIANTS = [
    ("h1 kron p=1/2, no importance part", dict(B, exponent=0.5)),
    ("h2 kron p=3/4, no importance part", dict(B, exponent=0.75)),
    ("h3 blocks p=1/2, no importance part", dict(B, exponent=0.5, big_shape="blocks")),
    ("h4 blocks p=3/4, no importance part", dict(B, exponent=0.75, big_shape="blocks")),
    ("h5 blocks p=1, no importance part", dict(B, exponent=1.0, big_shape="blocks")),
]
GRID = [0.03 * 2.0 ** (k - 4.5) for k in range(10)]
