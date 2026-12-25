#!/usr/bin/env python3
"""Tests of cc18.py. Without argument: made-up data, the lock and the list (seconds, no network). With names of OPENED
problems (cc18_<task id>): downloads them and compares both scalings with scikit-learn's SimpleImputer, OneHotEncoder and
StandardScaler.

    python3 adam/recognized/test_cc18.py [cc18_28 cc18_7592 ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cc18  # noqa: E402


def by_sklearn(raw, scaling):
    """(training, held-out) matrices made by scikit-learn, one column of the file after the other."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    A, cols, _, kinds, tr, te = raw
    parts, i = [], 0
    for j, k in enumerate(kinds):
        if k == "n":
            v, tool = A[:, i:i + 1], SimpleImputer()
            i += 1
        elif k == "s":                               # "missing" sorts after every category
            v = np.array([["\x7f" if x is None else str(x)] for x in cols[j]], dtype=object)
            tool = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        else:
            continue
        if k == "s" or not np.isnan(v[tr]).all():
            tool.fit(v[tr])
            parts.append([tool.transform(v[tr]), tool.transform(v[te])])
    T, H = (np.concatenate([p[i] for p in parts], axis=1) for i in (0, 1))
    if scaling == "cc18":
        keep = np.ptp(T, axis=0) > 0
        sc = StandardScaler().fit(T[:, keep])
        return [np.column_stack([sc.transform(M[:, keep]), np.ones(len(M))]) for M in (T, H)]
    keep = (T != 0).any(axis=0)
    sc = StandardScaler().fit(T[:, keep])
    return [M[:, keep] / np.sqrt(sc.var_ + sc.mean_ ** 2) for M in (T, H)]


def compare(raw, scaling, X, Xt):
    """Largest difference with scikit-learn."""
    Q, Qt = by_sklearn(raw, scaling)
    assert Q.shape == X.shape and Qt.shape == Xt.shape, (Q.shape, X.shape)
    return max(float(np.abs(X - Q).max()), float(np.abs(Xt - Qt).max()))


ARFF = b"""% made-up file
@relation toy
@attribute id string
@attribute 'a b' numeric
@attribute gone real
@attribute colour {red, 'dark blue', green}
@attribute same {x}
@attribute flat integer
@attribute class {no,yes}
@data
r0,1,?,red,x,3,no
r1,?,?,'dark blue',x,3,yes
r2,3,?,?,x,3,no
r3,5,?,red,x,3,yes
r4,1e3,7,green,x,3,no
r5,?,?,red,x,3,yes
"""


def test_made_up():
    kinds = cc18._kinds("i1 n2 s2 n1 t1")
    A, cols, y, names = cc18.parse_arff(ARFF, kinds)
    assert names[1] == "a b" and A.shape == (6, 3) and cols[3][1] == "dark blue" and cols[3][2] is None
    split = b"@relation s\n@data\n" + b"".join(b"%s,%d,0,0\n" % (b"TEST" if i > 3 else b"TRAIN", i) for i in (3, 0, 5, 1, 2, 4)) + b"TRAIN,4,0,1\n"
    tr, te = cc18.read_split(split, 6)
    assert tr.tolist() == [0, 1, 2, 3] and te.tolist() == [4, 5]
    Z, info = cc18.code(A, cols, kinds, tr)
    # a b (mean of 1, 3, 5), gone dropped (missing in every training row), dark blue, red, missing, same, flat
    want = np.array([[1, 0, 1, 0, 1, 3], [3, 1, 0, 0, 1, 3], [3, 0, 0, 1, 1, 3], [5, 0, 1, 0, 1, 3], [1e3, 0, 0, 0, 1, 3], [3, 0, 1, 0, 1, 3]])
    assert np.array_equal(Z, want) and info["all_missing"] == 1 and info["unseen"] == 1
    S, drop = cc18.scale(Z, tr, "cc18")
    assert S.shape == (6, 5) and drop == 2 and np.allclose(S[tr].mean(axis=0), [0, 0, 0, 0, 1]) and np.allclose((S[tr] ** 2).mean(axis=0), 1)
    R, drop = cc18.scale(Z, tr, "cc18rms")
    assert R.shape == (6, 6) and drop == 0 and np.allclose((R[tr] ** 2).mean(axis=0), 1) and np.allclose(R[:, 5], 1)
    for s in ("cc18", "cc18rms"):
        M = cc18.scale(Z, tr, s)[0]
        assert compare((A, cols, y, kinds, tr, te), s, M[tr], M[te]) < 1e-12
    # huge offset, small deviation
    v = np.column_stack([1e9 + np.arange(5.0), np.arange(5.0)])
    W = cc18.scale(v, np.arange(5), "cc18")[0]
    assert np.abs(W[:, 0] - W[:, 1]).max() < 1e-12


def test_list_and_lock():
    fresh = [k for k, t in cc18.TASKS.items() if t["status"] == "fresh"]
    opened = [k for k, t in cc18.TASKS.items() if t["status"] == "opened"]
    assert len(fresh) == 128 and len(opened) == 16 and len(cc18.EXCLUDED) == 8 and len(cc18.META) == 72
    assert len({cc18.TASKS[k]["family"] for k in fresh}) == 53
    assert cc18.groups("cc18_146822") == {"n/D": "10 to 100", "batches per pass": "10 to 78", "classes": "more than two", "D": "up to 1024"}
    G = [cc18.groups(k) for k in fresh if k.startswith("cc18_")]
    assert [sum(g["n/D"] == c for g in G) for c in cc18.GROUPS["n/D"]] == [24, 29, 11] and sum(g["D"] == "above 1024" for g in G) == 11
    from problems import get_data
    locked, seen = get_data.frozen_problem() is not None, []
    get, cc18._get = cc18._get, lambda url, tries=4: seen.append(url)      # any download would be recorded here
    try:
        for k in fresh:
            for call in ((cc18.build, cc18.read_raw) if locked else ()):
                try:
                    call(k)
                except RuntimeError:
                    continue
                raise AssertionError("%s was not refused" % k)
    finally:
        cc18._get = get
    assert not seen, seen


def test_parquet():
    """The reader of the second copy, on encodings made by hand (the real files: command `copies` of cc18.py)."""
    import parquet
    packed = bytes([15, 2 << 2]) + b"abc" + bytes([((9 - 4) << 2) | 1, 3]) + bytes([2 << 2]) + b"XYZ"      # literal, copy that overlaps, literal
    assert parquet.snappy(packed) == b"abcabcabcabcXYZ"
    out = parquet.hybrid(bytes([6, 5, (1 << 1) | 1, 0b10001000, 0b11000110, 0b11111010]), 0, 3, 11)
    assert out.tolist() == [5, 5, 5, 0, 1, 2, 3, 4, 5, 6, 7], out


if __name__ == "__main__":
    test_made_up()
    test_list_and_lock()
    test_parquet()
    print("made-up data, list and lock: ok")
    for name in sys.argv[1:]:
        assert cc18.TASKS[name]["status"] == "opened", name
        raw = cc18.read_raw(name)
        for s in ("cc18", "cc18rms"):
            nm = "%s_%s" % (s, name.split("_")[1])
            p = cc18.check(nm, raw)
            diff = compare(raw, s, p["X"], p["X_test"])
            print("%s: largest difference with scikit-learn %.1e" % (nm, diff))
            assert diff < 1e-9
