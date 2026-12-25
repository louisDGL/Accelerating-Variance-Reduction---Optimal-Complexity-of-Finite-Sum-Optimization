#!/usr/bin/env python3
"""Tests of adam/recognized/text.py, on invented files and on the 20 newsgroups (opened data) only.

    bash adam/tools/calc.sh -t 2 python3 adam/recognized/test_text.py [CODE]

    python3 adam/recognized/test_text.py scale           # test 4, about ten minutes, as a job of the cluster

1. The lock refuses `build` and `download`.
2. Word counts: the 20 newsgroups written in the format of imdb.npz, against scikit-learn's CountVectorizer and against the
   rule of load_data of Keras (offset 3, start 1, unknown 2). The 20 newsgroups are fetched into a temporary folder.
3. SentEval: invented sentences and vectors in the format of the real files, with every special case met in the code
   (quotes, bytes that are not ASCII, empty sentence, word without vector, word present twice, sentence without any known
   word). With CODE, a folder that holds the CODE of SentEval (never its data: examples/bow.py, senteval/*.py,
   data/downstream/tokenizer.sed) and optionally keras_imdb.py (the file keras/src/datasets/imdb.py), the rows are compared
   with those that the toolkit's own classes give to their classifier (a recorder takes the place of PyTorch).
4. scale: invented texts and vectors of the real sizes (2,000,000 vectors; probing tasks of 120,000 sentences): seconds,
   memory, size of the stored files, seconds of the accuracy check on the largest task (20 classes).
"""
import importlib.util
import logging
import os
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
spec = importlib.util.spec_from_file_location("suite_text", Path(__file__).resolve().parent / "text.py")
text = importlib.util.module_from_spec(spec)
spec.loader.exec_module(text)


def refused(f, *args):
    try:
        f(*args)
    except RuntimeError as e:
        return "refused" in str(e)
    return False


def test_lock(tmp):
    import problems
    if problems.get_data.frozen_problem() is None:
        return print("lock: the method is frozen, nothing to refuse: test skipped")
    for name in text.TASKS:
        assert refused(text.build, name), name
    for key in text.SOURCES:
        assert refused(text.download, key, tmp), key
    assert not os.listdir(tmp)
    print("lock: %d problems and %d sources refused" % (len(text.TASKS), len(text.SOURCES)))


def rows_of(X):
    """Rows in an order that depends only on their content, to compare two sets of rows."""
    X = np.asarray(X)
    return X[np.lexsort(X.T[::-1])]


def stored(probs, tmp):
    """Each problem goes through the storage of problems.py and comes back unchanged; core.Problem accepts it."""
    import problems
    for name, p in probs.items():
        d = problems._checked(name, p)
        f = os.path.join(tmp, "stored.npz")
        np.savez_compressed(f, info=np.array(problems.json.dumps(d["info"])), **problems._pack("X", d["X"]))
        with np.load(f) as z:
            X = problems._unpack(z, "X")
        assert abs(X - p["X"]).max() == 0, name
        lam = text.TASKS[name]["lams"]["main"](len(p["y"]))
        F = problems.core.Problem(name, X, p["y"], lam)
        assert abs(F.f0 - np.log(F.K)) < 1e-12, name
    print("storage of problems.py: %d problems unchanged" % len(probs))


# ------------------------------------------------------------------ word counts
def test_counts(tmp, code):
    from sklearn.datasets import fetch_20newsgroups
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression
    parts = [fetch_20newsgroups(data_home=tmp, subset=s, remove=("headers", "footers", "quotes")) for s in ("train", "test")]
    cv = CountVectorizer().fit(parts[0].data)
    total = np.asarray(cv.transform(parts[0].data).sum(axis=0)).ravel()
    names = np.array(cv.get_feature_names_out())
    order = np.lexsort((names, -total))                    # frequency rank, ties in alphabetical order
    rank = {w: i + 1 for i, w in enumerate(names[order])}
    split = cv.build_analyzer()
    file = {}
    for part, d in zip(("train", "test"), parts):
        seq = [[rank[w] for w in split(t) if w in rank] for t in d.data]
        keep = [i for i, s in enumerate(seq) if s]
        a = np.empty(len(keep), dtype=object)
        a[:] = [seq[i] for i in keep]
        file["x_" + part], file["y_" + part] = a, np.array([int(d.target[i] >= 10) for i in keep])
    path = os.path.join(tmp, "imdb.npz")
    np.savez_compressed(path, **file)
    p, q = text.imdb_problem(path, False), text.imdb_problem(path, True)
    X, y, info = p["X"], p["y"], p["info"]
    stored({"imdb_counts": p, "imdb_binary": q}, tmp)
    # the same counts from CountVectorizer with the same 10,000 words, rows in the order of load_data
    rng = np.random.RandomState(113)
    for part, d, A, b in ((0, parts[0], X, y), (1, parts[1], p["X_test"], p["y_test"])):
        keep = [i for i, t in enumerate(d.data) if any(w in rank for w in split(t))]
        idx = np.arange(len(keep))
        rng.shuffle(idx)
        keep = [keep[i] for i in idx]
        C = CountVectorizer(vocabulary=names[order][:text.IMDB_WORDS]).transform([d.data[i] for i in keep])
        assert A.shape == C.shape and (A != C).nnz == 0
        assert (b == (d.target[keep] >= 10)).all()
    B = q["X"]
    assert set(B.data) == {1.0} and (B.indices == X.indices).all() and (B.indptr == X.indptr).all()
    assert info["share_of_columns_in_frequency_order"] == 1.0 and X.has_canonical_format and X.dtype == np.float64
    print("counts: 20 newsgroups, %d + %d rows, %d columns, %d nonzeros: equal to CountVectorizer"
          % (X.shape[0], p["X_test"].shape[0], X.shape[1], X.nnz), info)
    if code and (Path(code) / "keras_imdb.py").exists():   # the loader of Keras itself, its imports replaced
        def module(name, **k):
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__dict__.update(k)
        same = lambda *a, **k: (lambda f: f)
        module("keras"), module("keras.src"), module("keras.src.datasets"), module("keras.src.utils")
        load = lambda f: np.load(f, allow_pickle=True)
        npz = types.SimpleNamespace(load_npz=load)
        sys.modules["keras.src.datasets"].npz_utils = npz
        module("keras.src.api_export", keras_export=same)
        module("keras.src.utils.file_utils", get_file=lambda **k: path)
        module("keras.src.utils.python_utils", remove_long_seq=None)
        s = importlib.util.spec_from_file_location("keras_imdb", Path(code) / "keras_imdb.py")
        k = importlib.util.module_from_spec(s)
        s.loader.exec_module(k)
        for num, last in ((10000, 9996), (10004, 10000)):
            (kx, ky), (kt, kz) = k.load_data(num_words=num)
            for A, b, xs, ys in ((X, y, kx, ky), (p["X_test"], p["y_test"], kt, kz)):
                D = text.counts([[v - 3 for v in x if v > 3] or [10 ** 6] for x in xs])
                assert (D != A[:, :]).nnz == A[:, last:].nnz and (D[:, :last] != A[:, :last]).nnz == 0 and (ys == b).all()
        print("counts: equal to load_data of Keras; its num_words=10000 keeps the ranks 1 to 9996")
    # the accuracy check of `accuracies` against scikit-learn, on 2,000 rows
    X, y, lam = X[:2000], y[:2000], 1e-3
    ours = text.accuracies(X, y, p["X_test"], p["y_test"], [lam])[lam]
    m = LogisticRegression(C=2.0 / (lam * len(y)), fit_intercept=False, tol=1e-8, max_iter=5000).fit(X, y)
    ref = 100 * m.score(p["X_test"], p["y_test"])
    assert abs(ours - ref) < 0.1, (ours, ref)
    print("accuracies: %.2f, scikit-learn %.2f" % (ours, ref))


# ------------------------------------------------------------------ SentEval
WORDS = ("the a film , plot is n't good bad 's very dull acting ` `` '' \" ( ) . ! ? ... -- never caf\u00e9 na\u00efve "
         "Paris paris 1999 $ 5 % don cannot gonna it was he said unknownword").split()


def invent(folder, rng, n=120):
    """Invented raw files, one per key of SOURCES (suite D)."""
    def sentence(lo=1, hi=14):
        return " ".join(rng.choice(WORDS, size=rng.integers(lo, hi)))
    odd = ["\"It's a film,\" he said.", "I can't (really) say... that they'll go!", "'Tis a dull plot -- cannot win",
           "unknownword", "caf\u00e9 na\u00efve; 5% of $5", "d'ye wanna go? more'n that.", ""]
    with zipfile.ZipFile(folder / "binary.zip", "w") as z:
        for t, v in text.SE_TASKS.items():
            if v[0] == "binary":
                for m in v[1]:
                    z.writestr("data/" + m, "\n".join(odd + [sentence() for _ in range(n)]).encode("latin-1") + b"\n")
    for part, m in (("train", 5 * n), ("dev", n), ("test", n)):
        (folder / ("sst2." + part)).write_text(
            "".join("%s\t%d\n" % (sentence(), i % 2) for i in range(m)), encoding="utf-8")
        (folder / ("sst5." + part)).write_text(
            "".join("%d %s\n" % (i % 5, sentence()) for i in range(m)), encoding="utf-8")
        c = ["ABBR:exp", "DESC:manner", "ENTY:cremat", "HUM:ind", "LOC:other", "NUM:date"]
        (folder / ("trec." + part)).write_bytes(
            "".join("%s %s ?\n" % (c[i % 6], sentence()) for i in range(m)).encode("latin-1"))
    for t, v in text.SE_TASKS.items():
        if v[0] == "probing":
            K = v[4]
            label = [str(5 + i) for i in range(K)] if K == 8 else ["C%02d" % i for i in range(K)]
            rows = ["%s\t%s\t%s" % (p, label[i % K], sentence()) for p, m in (("tr", 5 * n), ("va", n), ("te", n))
                    for i in range(m)]
            (folder / v[1]).write_text("\n".join(rows) + "\n", encoding="utf-8")
    known = [w for w in sorted(set(WORDS) | {"M-i", "It", "I", "ca", "'ll"}) if w != "unknownword"]
    lines = [(w, rng.normal(size=text.SE_DIM) * 0.2) for w in known + ["never", "other\u00a0word", "zzz"]]
    body = "%d %d\n" % (len(lines), text.SE_DIM) + "".join(
        "%s %s \n" % (w, " ".join("%.4f" % x for x in v)) for w, v in lines)
    with zipfile.ZipFile(folder / "vectors.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("crawl-300d-2M.vec", body.encode("utf-8"))
    return body


def official(code, folder, work, body):
    """{task: (X, y, X_test, y_test)} given by the toolkit's own code to its classifier."""
    code, log = Path(code), []

    class Recorder:                                        # takes the place of the PyTorch classifier
        def __init__(self, *a, **k):
            pass

        def fit(self, X, y, validation_data=None, validation_split=None):
            log.append(("fit", X, y))

        def score(self, X, y):
            log.append(("score", X, y))
            return 0.5

        def predict(self, X):
            return np.zeros(len(X))
    sys.modules["torch"] = types.ModuleType("torch")
    sys.modules["torch"].nn = sys.modules["torch.nn"] = types.ModuleType("torch.nn")
    sys.modules["torch.nn.functional"] = sys.modules["torch.nn"].functional = types.ModuleType("torch.nn.functional")
    sys.modules["torch"].optim = sys.modules["torch.optim"] = types.ModuleType("torch.optim")
    pack = types.ModuleType("senteval")
    pack.__path__ = [str(code / "senteval")]
    tools = types.ModuleType("senteval.tools")
    tools.__path__ = [str(code / "senteval" / "tools")]
    classifier = types.ModuleType("senteval.tools.classifier")
    classifier.MLP = Recorder
    sys.modules.update({"senteval": pack, "senteval.tools": tools, "senteval.tools.classifier": classifier})
    s = importlib.util.spec_from_file_location("bow", code / "examples" / "bow.py")
    bow = importlib.util.module_from_spec(s)
    s.loader.exec_module(bow)
    logging.disable(logging.CRITICAL)
    vec = work / "vectors.vec"
    vec.write_text(body.split("\n", 1)[1], encoding="utf-8")      # bow.py reads the header as a word: leave it out
    bow.PATH_TO_VEC = str(vec)
    from senteval import binary, probing, sst, trec
    # raw files -> files of the toolkit, by the commands of get_transfer_data.bash
    sed, env = code / "data" / "downstream" / "tokenizer.sed", dict(os.environ, LC_ALL="C")
    with zipfile.ZipFile(folder / "binary.zip") as z:
        for m in z.namelist():
            (work / "raw").write_bytes(z.read(m))
            subprocess.run("cat -v raw | sed -f '%s' > '%s'" % (sed.resolve(), m.split("/")[-1]), shell=True, check=True,
                           cwd=work, env=env)
    for a, b in (("trec.train", "train_5500.label"), ("trec.test", "TREC_10.label")):
        subprocess.run("sed -e \"s/\\`//g\" '%s' | sed -e \"s/'//g\" > %s" % (folder / a, b), shell=True, check=True,
                       cwd=work, env=env)
    for t in ("sst2", "sst5"):
        (work / t).mkdir()
        for p in ("train", "dev", "test"):
            (work / t / ("sentiment-" + p)).write_bytes((folder / (t + "." + p)).read_bytes())
    out = {}
    for t, v in text.SE_TASKS.items():
        params = types.SimpleNamespace(batch_size=128, usepytorch=True, classifier={"nhid": 0}, nhid=0, kfold=10)
        if v[0] == "binary":
            e = getattr(binary, t + "Eval")(str(work))
        elif v[0] == "sst":
            e = sst.SSTEval(str(work / t.lower()), nclasses=v[4])
        elif v[0] == "trec":
            e = trec.TRECEval(str(work))
        else:
            e = getattr(probing, t + "Eval")(str(folder))
        log.clear()
        e.do_prepare(params, bow.prepare)
        e.run(params, bow.batcher)
        # the first fit on the whole optimized part is the one after the validation runs over the four ridges
        k = {"binary": 40 * 2, "trec": 40 * 2}.get(v[0], 4 * 2)
        assert log[k][0] == "fit" and log[k + 1][0] == "score"
        out[t] = log[k][1:] + log[k + 1][1:]
    return out


def test_senteval(tmp, code):
    folder, work = Path(tmp) / "data", Path(tmp) / "work"
    folder.mkdir(), work.mkdir()
    rng = np.random.default_rng(0)
    body = invent(folder, rng)
    texts = text.Texts(text.SE_TASKS, lambda key: str(folder / key))
    assert not texts.failed, texts.failed
    probs = {t: text.senteval_problem(texts, t) for t in text.SE_TASKS}
    for t, p in probs.items():
        X, y = p["X"], p["y"]
        assert X.shape == (len(y), 301) and X.dtype == np.float64 and y.dtype == np.int64 and (X[:, -1] == 1).all()
        assert (X.astype(np.float32) == X).all() and set(y) == set(p["y_test"]) == set(range(text.SE_TASKS[t][4])), t
    assert probs["MR"]["info"]["zero_rows"] > 0 and probs["Tense"]["info"]["known_words"] < 1
    # by hand: the word given twice takes its last vector; words of one row
    v = {line.split(" ", 1)[0]: np.array(line.split(" ", 1)[1].split(), float) for line in body.split("\n")[1:-1]}
    assert (texts.vec[texts.row[texts.word["never"]]] == v["never"]).all() and texts.row[texts.word["unknownword"]] == -1
    got = text.treebank("\"It's caf\u00e9,\" he said.\n".encode("latin-1"))
    assert got == b"`` It 's cafM-i , '' he said . \n", got
    # a source that fails stops its own task only
    broken = text.Texts(["TREC", "Tense"], lambda k: str(folder / ("absent" if k.startswith("trec") else k)))
    assert list(broken.failed) == ["TREC"] and "Tense" in broken.data
    print("senteval: %d invented tasks built" % len(probs), probs["MR"]["info"])
    stored({"senteval_" + t: p for t, p in probs.items()}, tmp)
    if code:
        for t, (X, y, Xt, yt) in official(code, folder, work, body).items():
            p = probs[t]
            for A, a, B, b in ((X, y, p["X"], p["y"]), (Xt, yt, p["X_test"], p["y_test"])):
                want = np.column_stack([A.astype(np.float32), a]).astype(float)
                assert want.shape == (len(b), 301), (t, want.shape, B.shape)
                assert (rows_of(want) == rows_of(np.column_stack([B[:, :-1], b]))).all(), t
        print("senteval: the 16 tasks give exactly the rows, labels and split of the toolkit's own code")


def test_scale(tmp):
    import resource
    import time
    import problems
    folder, rng, t0 = Path(tmp), np.random.default_rng(0), time.perf_counter()

    def lap(what):
        print("%-58s %7.1f s, peak memory %.2f GB" % (what, time.perf_counter() - t0,
              resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), flush=True)
    tasks = [t for t, v in text.SE_TASKS.items() if v[0] == "probing"]
    p = 1.0 / np.arange(1, 100001)
    for t in tasks:                                        # sentences of 5 to 28 words, 100,000 different words
        K, m = text.SE_TASKS[t][4], 120000
        size = rng.integers(5, 29, m)
        w, at = rng.choice(100000, size=size.sum(), p=p / p.sum()), np.concatenate([[0], np.cumsum(size)])
        (folder / text.SE_TASKS[t][1]).write_text("".join(
            "%s\t%d\t%s\n" % ("tr" if i < 100000 else "va" if i < 110000 else "te", 5 + w[at[i]] % K,
                               " ".join("w%d" % j for j in w[at[i]:at[i + 1]])) for i in range(m)), encoding="utf-8")
    pool = [" ".join("%.4f" % x for x in v) for v in rng.normal(size=(5000, 300)) * 0.05]
    with zipfile.ZipFile(folder / "vectors.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        with z.open("v.vec", "w", force_zip64=True) as f:
            f.write(b"2000000 300\n")
            for i in range(0, 2000000, 1000):
                f.write("".join("w%d %s\n" % (j, pool[(7 * j + j // 5000) % 5000]) for j in range(i, i + 1000)).encode())
    lap("invented files written, vectors of %.2f GB" % (os.path.getsize(folder / "vectors.zip") / 1e9))
    texts = text.Texts(tasks, lambda k: str(folder / k))
    assert not texts.failed, texts.failed
    lap("%d tasks and the vectors read (%d words)" % (len(tasks), len(texts.vec)))
    for t in tasks[:3]:
        q = text.senteval_problem(texts, t)
        lap("features of " + t)
        out = folder / "out.npz"
        np.savez_compressed(out, y=q["y"], y_test=q["y_test"], **problems._pack("X", q["X"]),
                            **problems._pack("Xt", q["X_test"]))
        lap("stored, %.0f MB" % (os.path.getsize(out) / 1e6))
    acc = text.accuracies(q["X"], q["y"], q["X_test"], q["y_test"], text.SE_LAMS.values())
    lap("accuracy check of %s, %s" % (t, acc))


if __name__ == "__main__":
    code = sys.argv[1] if len(sys.argv) > 1 else None
    with tempfile.TemporaryDirectory(prefix="t_") as tmp:
        if code == "scale":
            test_scale(tmp)
            sys.exit()
        for name in ("lock", "senteval", "counts"):
            sub = os.path.join(tmp, name)
            os.mkdir(sub)
            if name == "lock":
                test_lock(sub)
            else:
                globals()["test_" + name](sub, code)
    print("all tests passed")
