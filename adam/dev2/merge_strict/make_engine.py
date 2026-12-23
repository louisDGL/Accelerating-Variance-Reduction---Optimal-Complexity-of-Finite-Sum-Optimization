"""Builds the merged engine of the lineage merge_strict from a base engine of the `_curv.py` family, by textual
patches (each asserted to apply exactly once), so that what the lineage added can be read in one place.
    python3 work/make_engine.py <base engine file> <output engine file> <entry point of the base>
Reads and writes files only (no computation)."""
import re
import sys

base, out, entry = sys.argv[1], sys.argv[2], sys.argv[3]
name = out.split("/")[-1][:-3]
s = open(base).read()


def rep(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:90])
    s = s.replace(old, new)


HEAD = '''"""Engine of the merged strict candidates of the lineage merge_strict (`ms_adam_one*`): ONE Adam-type method for
dense and sparse data, whose second moment is a second moment of the per-sample gradient and whose SHAPE (matrix or
diagonal) is set by a rule on (d, b, density). It is not a method file (no SPEC). Development code (protocol,
Amendments 4, 5 and 6).

Origin. This file is the engine `BASE` (GENEALOGY), copied unchanged, to which the lineage merge_strict added
(search "MS:"; the patches are in adam/dev2/merge_strict/make_engine.py):
  shape "rule"   the matrix shapes ("auto") when the data are dense and d <= dmax_mult * b, the diagonal otherwise;
  diag_src       where the diagonal shape reads its statistic: "batch" (as _curv.py) or "table": the exact diagonal
                 of the statistic over all the rows of the table seen so far, kept up to date by the squared
                 back-projection of each batch (no charge: "the second half of the same gradients"), the device of
                 the engine `_tas.py` of the designer design_adam_sparse (its second "curv" / "fisher");
  second_diag    the statistic of the diagonal shape when it differs from `second`: None, "curv" (model-label second
                 moment p o (1 - p), plus lam) or "fisher" (observed-label second moment r o r of the table, no lam:
                 the statistic of adam_visit);
  exponent_diag, beta2_diag, eps_rel, imp_share_diag, burn_mult_diag   the constants of the diagonal shape when
                 they differ (None: the same as the matrix shapes); eps_rel: eps_t = eps_rel * (mean of the positive
                 entries of V_hat) ** p, the relative epsilon of adam_visit (cfg["eps_rel"] wins over the option);
                 imp_share_diag = 0: the batches of the diagonal shape are the plain permutation with the visit
                 weight (the estimator of adam_visit).
With every added switch at its default the code path is that of the base engine.

--- docstring of the base engine ---
'''
genealogy = {"_curv.py": "of the designer design_adam_curv",
             "_cc_curv.py": "of the lineage cheapcurv: the engine `_curv.py` of the designer design_adam_curv with "
                            "the edge form of the curvature feed"}[base.split("/")[-1]]
assert s.startswith('"""')
s = HEAD.replace("BASE", base.split("/")[-1]).replace("GENEALOGY", genealogy) + s[3:]

rep('''    "law_metric": "euclid", "law_rank": 8, "law_rank_rule": False,
''', '''    "law_metric": "euclid", "law_rank": 8, "law_rank_rule": False,
    # MS: switches added by the lineage merge_strict (defaults = the behaviour of the base engine)
    "dmax_mult": 4.0, "diag_src": "batch", "second_diag": None, "exponent_diag": None, "beta2_diag": None,
    "eps_rel": None, "imp_share_diag": None, "burn_mult_diag": None,
''')
s = re.sub(r'DEBUG = int\(os\.environ\.get\("[A-Z_]+", "0"\)\)', 'DEBUG = int(os.environ.get("MS_DEBUG", "0"))', s)
m = re.search(r'o\["shape"\] not in \(("diag", "full", "kron", "auto"(?:, "blocks")?)\):', s)
assert m
s = s.replace(m.group(0), 'o["shape"] not in (%s, "rule"):' % m.group(1))
m = re.search(r'        raise KeyError\("(_[a-z_]+): schedule not known"\)\n', s)
assert m
s = s.replace(m.group(0), m.group(0) + '''    if o["diag_src"] not in ("batch", "table") or o["second_diag"] not in (None, "curv", "fisher"):
        raise KeyError("%s: diag_src or second_diag not known")
''' % name)

# ---- the shape rule and the constants of the diagonal shape (placed before the batch law, which needs the shape)
m = re.search(r'    p = None if o\["exponent"\] == "psi" else float\(o\["exponent"\]\)\n    est, shape = o\["estimator"\], '
              r'o\["shape"\]\n    if shape == "auto":\n(.*?)\n    matrix = shape in \(([^)]*)\)\n', s, re.S)
assert m, "shape block not found"
auto_body, matrix_tuple = m.group(1), m.group(2)
s = s.replace(m.group(0), '''    est, shape = o["estimator"], o["shape"]
    if shape == "rule":
        # MS: the shape rule. A matrix second moment where the data are dense and d <= dmax_mult * b (the d x d
        # linear algebra of a step then costs at most dmax_mult times the K d b operations of the batch gradient),
        # the diagonal otherwise (sparse data, or many features).
        shape = "auto" if (not prob.sparse and d <= float(o["dmax_mult"]) * b) else "diag"
    if shape == "auto":
%s
    matrix = shape in (%s)
    second = o["second"]
    expo = o["exponent"]
    imp_share = float(o["imp_share"])
    burn_mult = float(o["burn_mult"])
    if not matrix:                                     # MS: constants of the diagonal shape when they differ
        if o["second_diag"] is not None:
            second = o["second_diag"]
        if o["exponent_diag"] is not None:
            expo = o["exponent_diag"]
        if o["beta2_diag"] is not None:
            b2 = float(o["beta2_diag"])
        if o["imp_share_diag"] is not None:
            imp_share = float(o["imp_share_diag"])
        if o["burn_mult_diag"] is not None:
            burn_mult = float(o["burn_mult_diag"])
    p = None if expo == "psi" else float(expo)
''' % (auto_body, matrix_tuple))
rep('''        b_imp = int(round(b * float(o["imp_share"]) * psi))
        if b_imp == 0:''', '''        b_imp = int(round(b * imp_share * psi))
        if b_imp == 0:''')
rep('''    lr1 = min(float(o["burn_lr"]), float(o["burn_mult"]) * lr)      # step of the burn-in''',
    '''    lr1 = min(float(o["burn_lr"]), burn_mult * lr)      # step of the burn-in''')

# ---- the table statistic of the diagonal shape
rep('''    rec.note_memory(mem)

    first, growth = ''', '''    # MS: the diagonal shape reading its statistic off the table: Tq = (1/n) sum_{i seen} w(T_i)^T (x_i o x_i),
    # w = p o (1 - p) ("curv") or r o r ("fisher"); a row never written has w = 0 in both (r = 0, p = e_y)
    tdiag = (not matrix) and table and second in ("curv", "fisher") and o["diag_src"] == "table"
    if (not matrix) and second == "fisher" and not tdiag:
        raise KeyError("%s: second 'fisher' is read off the table (diag_src 'table', a table estimator)")
    Tq = seen = None
    n_seen = 0
    if tdiag:
        Tq = np.zeros((K, d))
        if est == "saga":                              # table filled at W_0
            Tq = np.ascontiguousarray(prob.full_backproject(_tw(prob, R, None, second), squared=True)) / n
            n_seen = n
        else:
            seen = np.zeros(n, dtype=bool)
        mem += K * d + n
    eps_rel = cfg.get("eps_rel", o["eps_rel"])
    rec.note_memory(mem)

    first, growth = ''' % name)
rep('''        cur = prob.residuals(W, idx)                   # one gradient per distinct row, charged
        if not table or in_burn:''', '''        cur = prob.residuals(W, idx)                   # one gradient per distinct row, charged
        if tdiag and not in_burn:                      # MS: the table statistic follows the rows being written
            Tq += np.ascontiguousarray(prob.backproject(
                _tw(prob, cur, idx, second) - _tw(prob, R[idx], idx, second), idx, squared=True)) / n
            if seen is not None and n_seen < n:
                n_seen += int(len(idx) - np.count_nonzero(seen[idx]))
                seen[idx] = True
        if not table or in_burn:''')
rep('''        if matrix or o["second"] == "curv":
            Pb = prob.probabilities(cur, idx)          # no charge''', '''        if matrix or second == "curv":
            Pb = prob.probabilities(cur, idx)          # no charge''')
rep('''        if strat and Pb is None and not in_burn:
            Pb = prob.probabilities(cur, idx)''', '''        if (strat or kap is not None) and table and Pb is None and not in_burn:   # MS: kap needs the probabilities
            Pb = prob.probabilities(cur, idx)''')
rep('''            if o["second"] == "grad2":
                s2 = g * g
            else:
                s2 = prob.backproject(Pb * (1.0 - Pb), idx, squared=True) / nb + lam
            v *= b2
            v += (1 - b2) * s2
            vh = v / (1 - b2 ** t1) if (bias and b2 > 0) else v
            den = np.sqrt(vh) if p == 0.5 else vh ** p
            if eps > 0:
                S = eta * mh / (den + eps)''', '''            if second == "grad2":
                s2 = g * g
            elif tdiag and n_seen > 0 and not in_burn:  # MS: the statistic of the whole table (rows seen so far)
                s2 = np.maximum(Tq, 0.0) * (n / n_seen)    # (a running sum of differences: rounding may leave -1e-20)
                if second == "curv":
                    s2 = s2 + lam
            elif second == "fisher":                   # MS: burn-in of the table form: the batch statistic
                s2 = prob.backproject(cur * cur, idx, squared=True) / nb
            else:
                s2 = prob.backproject(Pb * (1.0 - Pb), idx, squared=True) / nb + lam
            v *= b2
            v += (1 - b2) * s2
            vh = v / (1 - b2 ** t1) if (bias and b2 > 0) else v
            den = np.sqrt(vh) if p == 0.5 else (vh if p == 1.0 else vh ** p)
            if eps_rel is not None:                    # MS: Adam's eps set relative to the present second moment
                pos_v = vh[vh > 0]
                e_t = float(eps_rel) * (float(pos_v.mean()) ** p if pos_v.size else 0.0)
            else:
                e_t = eps
            if e_t > 0:
                S = eta * mh / (den + e_t)
            elif eps > 0:
                S = eta * mh / (den + eps)''')
rep('''            Gbar[...] = prob.full_backproject(R) / n   # drift control, as core.saga_run (not charged)''',
    '''            Gbar[...] = prob.full_backproject(R) / n   # drift control, as core.saga_run (not charged)
            if tdiag:
                Tq[...] = np.ascontiguousarray(prob.full_backproject(_tw(prob, R, None, second), squared=True)) / n''')
m = re.search(r'\ndef (%s)\(prob, cfg, seed, rec, opts\):' % re.escape(entry), s)
assert m
s = s.replace(m.group(0), "\ndef run_one(prob, cfg, seed, rec, opts):")
assert s.rstrip().endswith("return W")
s = s.rstrip() + '''


def _tw(prob, Rb, idx, second):
    """MS: per-row weights whose squared back-projection is the table statistic of the diagonal shape: r o r
    ("fisher") or p o (1 - p) ("curv", p = r + e_y: prob.probabilities, no charge). A row never written (zero table
    entry) weighs 0 in both. (The function _weights of the engine _tas.py of design_adam_sparse.)"""
    if second == "fisher":
        return Rb * Rb
    P = prob.probabilities(Rb, idx)
    return P * (1.0 - P)
'''
open(out, "w").write(s)
print("written", out, len(s.split("\n")), "lines")
