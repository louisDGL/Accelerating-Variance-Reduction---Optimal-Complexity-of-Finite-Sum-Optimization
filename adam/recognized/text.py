#!/usr/bin/env python3
"""Suites C and D of the test on recognized benchmarks: word counts of film reviews, and the classifiers of SentEval.

Interface: adam/recognized/README.md, Section 2 (TASKS, build). Design: paper/adam/notes/v3_recognized_benchmarks.md.
Every dataset of this file is FRESH: `build` and `download` refuse to work until the method is frozen.

Suite C, `imdb_counts` and `imdb_binary`. Kingma and Ba, arXiv 1412.6980, Section 6.1, p. 5: "bag-of-words (BoW) feature
vectors including the first 10,000 most frequent words". Source: the file imdb.npz of Keras (keras/src/datasets/imdb.py).
  THE MAPPING. The file holds, for each review, the list of the frequency ranks of its words: 1 is the most frequent word.
  The special numbers 0 (padding), 1 (start), 2 (unknown word) and the offset 3 are NOT in the file: `load_data` of Keras
  adds them when it reads it, and its `num_words=10000` then keeps the ranks 1 to 9,996 only. Here the file is read
  directly: column j is the word of rank j + 1, j = 0..9999; no start, no padding, no column for unknown words; the
  ranks above 10,000 are dropped. Words of a test review that never occur in training are absent from the file.
  Rows in the order of `load_data` (shuffled with seed 113). No scaling, no column of ones, lam = 1/n, batch 128.
  Not as in the paper: no dropout (with dropout the objective is not a finite sum); the paper gives no ridge for IMDB.

Suite D, `senteval_<task>`. Conneau and Kiela, arXiv 1803.05449; code facebookresearch/SentEval at the commit SENTEVAL.
  Texts and labels: senteval/binary.py, sst.py, trec.py, probing.py (functions loadFile), copied rule by rule below; raw
  files and tokenization: data/downstream/get_transfer_data.bash (lines 31-35, 59-72, 131-140, 174-198).
  Features: examples/bow.py, lines 54-92: words separated by blanks, case kept; mean of the fastText vectors
  crawl-300d-2M over the occurrences of the words that have one; a sentence without any gets the zero vector. Then
  float32 (tools/classifier.py, prepare_split) and a column of ones: the bias, which the toolkit penalizes too.
  Rows: SST and probing tasks: the training part is optimized, the validation part is not used, the test part is held
  out. TREC: training and test files. MR, CR, SUBJ, MPQA have no test part: the toolkit uses ten outer folds
  (tools/validation.py, lines 63-67: stratified, shuffled, seed 1111, on the sentences sorted by length and label;
  kfold 10 is the README's default configuration): fold 0 is held out, the nine others are optimized.
  Ridge: validation.py line 61, 1e-5 to 1e-2; batch 64: README, default configuration. F is the MEAN loss plus
  (lam/2)||W||^2 (what the code does with a recent PyTorch; with 0.3 the loss was a sum over the batch).

Use: python3 adam/recognized/text.py list | sources | accuracy NAMES      (`sources` sends header requests only)
"""
import hashlib
import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
AGENT = {"User-Agent": "Mozilla/5.0"}

# ------------------------------------------------------------------ constants of the design
IMDB_WORDS, IMDB_BATCH, IMDB_SEED = 10000, 128, 113       # 113: default seed of keras.datasets.imdb.load_data
SE_BATCH, SE_FOLDS, SE_SEED, SE_DIM = 64, 10, 1111, 300
SE_LAMS = {"main": 1e-5, "r5": 1e-5, "r4": 1e-4, "r3": 1e-3, "r2": 1e-2}      # "main" and "r5" are the same problem

# ------------------------------------------------------------------ sources: key -> (address, bytes, checksum)
# Checksums that the publishers print themselves: "sha256" from the source code of Keras, "git" the identifier of the
# file in its GitHub tree. The others have none: the size of the header is compared, and zip files check their content.
SENTEVAL = "5d6dc117d1ac30357ddaeb7347fb5684e9b87015"
_GIT = "https://raw.githubusercontent.com/"
_SE = _GIT + "facebookresearch/SentEval/" + SENTEVAL + "/data/probing/"
_SIF = _GIT + "PrincetonML/SIF/84b5b4c1c1ca20b6af19fc78cae005a1818ec571/data/sentiment-"
_FINE = _GIT + "AcademiaSinicaNLPLab/sentiment_dataset/23c72429de5fb3d2f3da87bf2efb5559c15b78f7/data/stsa.fine."
_QC = "https://cogcomp.seas.upenn.edu/Data/QA/QC/"        # the address of the script redirects here
SOURCES = {
    "imdb.npz": ("https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz", 17464789,
                 "sha256:69664113be75683a8fe16e3ed0ab59fda8886cb3cd7ada244f7d9544e4676b9f"),
    "vectors.zip": ("https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M.vec.zip", 1523785255, None),
    "binary.zip": ("https://dl.fbaipublicfiles.com/senteval/senteval_data/datasmall_NB_ACL12.zip", 113806923, None),
    "trec.train": (_QC + "train_5500.label", 335858, None),
    "trec.test": (_QC + "TREC_10.label", 23354, None),
    "sst2.train": (_SIF + "train", 3806066, "git:457f09184c977587122ab5de3b99fdbfa32b2ef1"),
    "sst2.dev": (_SIF + "dev", 94916, "git:a4bf8be10595519527e6008cfdf7215fc181ef7c"),
    "sst2.test": (_SIF + "test", 194788, "git:34f6a2396f54a504e00bbd57b43d9aac9eeb1245"),
    "sst5.train": (_FINE + "train", 902818, "git:25b1b4149c996691724fe64ed71346bf4ade71fb"),
    "sst5.dev": (_FINE + "dev", 117239, "git:c20389d69d2506df15f82a514733fde37be3cbb5"),
    "sst5.test": (_FINE + "test", 233634, "git:6d676c86ab7db33e430c2ae36c6dc16efcc1caa3"),
    "sentence_length.txt": (_SE + "sentence_length.txt", 9965996, "git:9799e50a7579b5b60294b708cedc063aea16f0be"),
    "tree_depth.txt": (_SE + "tree_depth.txt", 8141642, "git:91567ad524de360c38105afc39d29fb7ef6b5eb8"),
    "top_constituents.txt": (_SE + "top_constituents.txt", 8810636, "git:1d00fe9b16f71303af7f0471fa028077f742d8b0"),
    "bigram_shift.txt": (_SE + "bigram_shift.txt", 8521370, "git:1226c0467bd342c92132dd2fd26e54b7bd066bd7"),
    "past_present.txt": (_SE + "past_present.txt", 8485450, "git:d11394b28383bb1a8148670e33d39e5fcd326b16"),
    "subj_number.txt": (_SE + "subj_number.txt", 9266094, "git:dee5770953ad194ceafc68106bd9c071986c6d2a"),
    "obj_number.txt": (_SE + "obj_number.txt", 8947485, "git:c5a6f758f2293d0ed0774de327ff8199322d12ee"),
    "odd_man_out.txt": (_SE + "odd_man_out.txt", 10220234, "git:ca1ec154df17e366330c542b48bdca5cfa65bf1c"),
    "coordination_inversion.txt": (_SE + "coordination_inversion.txt", 10276804,
                                   "git:281888217fd1ed7faef2c63c5350d2ff1b8e64ce"),
}

# ------------------------------------------------------------------ the tasks of SentEval
# name of the toolkit -> (kind, files, n optimized, n held out, K, published accuracy, family). Sizes are rounded public
# figures: README of the toolkit; Wang and Manning 2012, Table 1, for the four binary tasks (times 9/10 and 1/10).
# Accuracies (per cent) of "fastText LogReg": SentEval paper, Table 3; "BoV fastText", logistic regression: probing
# paper (arXiv 1805.01070), appendix, Table 4. All the probing sentences come from the Toronto Book Corpus (its Section 2);
# the sentences of SST are those of MR (film reviews of Pang and Lee 2005), hence one family for the three tasks.
# files of the binary tasks: members of data/ in binary.zip, (class 1, class 0)
SE_TASKS = {
    "MR": ("binary", ("rt10662/rt-polarity.pos", "rt10662/rt-polarity.neg"), 9596, 1066, 2, 78.2, "film_sentences"),
    "CR": ("binary", ("customerr/custrev.pos", "customerr/custrev.neg"), 3395, 377, 2, 80.2, "customer_reviews"),
    "SUBJ": ("binary", ("subj/subj.objective", "subj/subj.subjective"), 9000, 1000, 2, 91.8, "subjectivity"),
    "MPQA": ("binary", ("mpqa/mpqa.pos", "mpqa/mpqa.neg"), 9562, 1062, 2, 88.0, "mpqa"),
    "SST2": ("sst", "sst2", 67000, 1800, 2, 82.3, "film_sentences"),
    "SST5": ("sst", "sst5", 8500, 2200, 5, 45.1, "film_sentences"),
    "TREC": ("trec", "trec", 5500, 500, 6, 83.4, "trec"),
    "Length": ("probing", "sentence_length.txt", 100000, 10000, 6, 54.8, "book_corpus"),
    "Depth": ("probing", "tree_depth.txt", 100000, 10000, 8, 32.3, "book_corpus"),
    "TopConstituents": ("probing", "top_constituents.txt", 100000, 10000, 20, 63.1, "book_corpus"),
    "BigramShift": ("probing", "bigram_shift.txt", 100000, 10000, 2, 50.8, "book_corpus"),
    "Tense": ("probing", "past_present.txt", 100000, 10000, 2, 87.8, "book_corpus"),
    "SubjNumber": ("probing", "subj_number.txt", 100000, 10000, 2, 81.9, "book_corpus"),
    "ObjNumber": ("probing", "obj_number.txt", 100000, 10000, 2, 79.3, "book_corpus"),
    "OddManOut": ("probing", "odd_man_out.txt", 100000, 10000, 2, 50.3, "book_corpus"),
    "CoordinationInversion": ("probing", "coordination_inversion.txt", 100000, 10000, 2, 52.7, "book_corpus"),
}
EXCLUDED = {                                               # the other tasks of the toolkit (README, list of tasks)
    "WordContent": "1,000 classes (rule: at most 20)",
    "MRPC": "pairs of sentences", "SICKEntailment": "pairs of sentences",
    "SNLI": "pairs of sentences; the toolkit trains it almost without penalty (1e-9)",
    "SICKRelatedness": "pairs of sentences, a score and not a class",
    "STSBenchmark": "pairs of sentences, a score and not a class",
    "STS12 to STS16": "pairs of sentences, no classifier is trained", "ImageCaptionRetrieval": "retrieval, no classes",
}

TASKS = {}
for _name, _title in (("imdb_counts", "IMDB reviews, counts of the 10,000 most frequent words"),
                      ("imdb_binary", "IMDB reviews, presence of the 10,000 most frequent words")):
    TASKS[_name] = {"suite": "imdb", "status": "fresh", "family": "imdb", "title": _title, "b": IMDB_BATCH,
                    "lams": {"main": lambda n: 1.0 / n}, "expected": {"n": 25000, "d": IMDB_WORDS, "K": 2},
                    "abs_target": None, "note": "sparse; 12,500 reviews per class in both parts (Maas et al. 2011)"}
for _t, (_kind, _files, _n, _m, _K, _acc, _fam) in SE_TASKS.items():
    TASKS["senteval_" + _t] = {
        "suite": "senteval", "status": "fresh", "family": _fam, "title": _t, "b": SE_BATCH,
        "lams": {k: (lambda n, v=v: v) for k, v in SE_LAMS.items()},
        "expected": {"n": _n, "d": SE_DIM + 1, "K": _K}, "abs_target": None,
        "note": "n rounded (within 3 %%); lam main = r5; published test accuracy %.1f %%" % _acc,
        "n_test": _m, "published_accuracy": _acc}


# ------------------------------------------------------------------ lock and downloads
def _check_lock():
    """Refuse everything until the method is frozen: the rule of adam/tools/get_data.py, then lock() of problems.py."""
    spec = importlib.util.spec_from_file_location("adam_get_data", HERE.parent / "tools" / "get_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    reason = mod.frozen_problem()
    if reason:
        raise RuntimeError("fresh problem, refused: " + reason)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import problems
    problems.lock()


def verify(path, key):
    """Compare a file with the size and the checksum of SOURCES."""
    _, size, check = SOURCES[key]
    if os.path.getsize(path) != size:
        raise RuntimeError("%s: %d bytes instead of %d" % (key, os.path.getsize(path), size))
    if check:
        kind, want = check.split(":")
        raw = Path(path).read_bytes()
        got = hashlib.sha256(raw).hexdigest() if kind == "sha256" else \
            hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
        if got != want:
            raise RuntimeError("%s: checksum %s instead of %s" % (key, got, want))


def download(key, folder):
    """Fetch one source into a temporary folder and verify it; returns the path. Locked."""
    _check_lock()
    path = os.path.join(folder, key)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(SOURCES[key][0], headers=AGENT), timeout=120) as r, \
                    open(path, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            verify(path, key)
            return path
        except (OSError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(5)


def local_folder():
    """A temporary folder that deletes itself, on a local disk with 3 GB free (the vectors take 1.5 GB)."""
    base = os.path.realpath(tempfile.gettempdir())
    if base.startswith(os.path.realpath(os.path.expanduser("~")) + os.sep):
        raise RuntimeError("the temporary folder is inside the home: set TMPDIR to a local disk")
    if shutil.disk_usage(base).free < 3e9:
        raise RuntimeError("less than 3 GB free in the temporary folder")
    return tempfile.TemporaryDirectory(prefix="text_")


# ------------------------------------------------------------------ suite C: word counts
def counts(rows, words=IMDB_WORDS, binary=False):
    """CSR matrix of the counts: rows = lists of frequency ranks (1 = most frequent), column j = rank j + 1."""
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    rank = np.concatenate([np.asarray(r, dtype=np.int64) for r in rows])
    if rank.min() < 1:
        raise ValueError("a rank below 1: the file does not hold plain frequency ranks")
    keep = rank <= words
    ptr = np.concatenate([[0], np.cumsum(keep)])[ptr]
    X = sp.csr_matrix((np.ones(ptr[-1]), rank[keep] - 1, ptr), shape=(len(rows), words))
    X.sum_duplicates()                                     # adds the occurrences and sorts the columns
    if binary:
        X.data[:] = 1.0
    return X


def read_imdb(path):
    """(rows, labels, test rows, test labels) in the order of load_data of Keras. The file contains pickled lists: call
    this only on a file whose checksum has been verified."""
    with np.load(path, allow_pickle=True) as z:
        parts = [z[k] for k in ("x_train", "y_train", "x_test", "y_test")]
    rng, out = np.random.RandomState(IMDB_SEED), []
    for x, y in (parts[:2], parts[2:]):
        idx = np.arange(len(x))
        rng.shuffle(idx)
        out += [x[idx], np.asarray(y, dtype=np.int64)[idx]]
    return out


def imdb_problem(path, binary, words=IMDB_WORDS):
    x, y, xt, yt = read_imdb(path)
    X, Xt = counts(x, words, binary), counts(xt, words, binary)
    total = np.asarray(counts(x, words).sum(axis=0)).ravel()
    info = {"rows_order": "keras load_data, seed %d" % IMDB_SEED, "mapping": "column j = frequency rank j + 1",
            "nonzeros": int(X.nnz), "empty_columns": int((total == 0).sum()),
            "empty_rows": int((np.diff(X.indptr) == 0).sum()),
            # close to 1 if the columns are really sorted by frequency (exactly 1 only if ranked on the training part)
            "share_of_columns_in_frequency_order": float((np.diff(total) <= 0).mean()),
            "class_counts": np.bincount(y).tolist(), "class_counts_test": np.bincount(yt).tolist()}
    return {"X": X, "y": y, "X_test": Xt, "y_test": yt, "info": info}


# ------------------------------------------------------------------ suite D: texts and labels, as in the toolkit
def text_lines(raw, encoding):
    """Lines of a file as `io.open(path, encoding=...)` gives them in the toolkit."""
    return io.TextIOWrapper(io.BytesIO(raw), encoding=encoding)


def treebank(raw):
    """`cat -v file | sed -f tokenizer.sed` of get_transfer_data.bash (lines 182-198); rules: end of this file."""
    env = dict(os.environ, LC_ALL="C")
    seen = subprocess.run(["cat", "-v"], input=raw, stdout=subprocess.PIPE, check=True, env=env).stdout
    return subprocess.run(["sed", "-e", TOKENIZER], input=seen, stdout=subprocess.PIPE, check=True, env=env).stdout


def read_binary(files, path):                              # senteval/binary.py, lines 24, 33-35, 63-92
    X, y = [], []
    with zipfile.ZipFile(path) as z:
        for label, member in zip((1, 0), files):
            text = treebank(z.read("data/" + member)).decode("latin-1")
            rows = [line.split() for line in text.splitlines()]
            X, y = X + rows, y + [label] * len(rows)
    return {"all": (X, y)}


def read_sst(raw, fine):                                   # senteval/sst.py, lines 42-55
    X, y = [], []
    for line in text_lines(raw, "utf-8"):
        if fine:
            label, text = line.strip().split(" ", 1)
        else:
            text, label = line.strip().split("\t")[:2]
        X.append(text.split())
        y.append(int(label))
    return X, y


def read_trec(raw):                                        # script, lines 138-139; senteval/trec.py, lines 33-44
    X, y, index = [], [], {"ABBR": 0, "DESC": 1, "ENTY": 2, "HUM": 3, "LOC": 4, "NUM": 5}
    for line in text_lines(raw.replace(b"`", b"").replace(b"'", b""), "latin-1"):
        target, text = line.strip().split(":", 1)
        X.append(text.split(" ", 1)[1].split())
        y.append(index[target])
    return X, y


def read_probing(raw):                                     # senteval/probing.py, lines 41-55
    out = {"tr": ([], []), "va": ([], []), "te": ([], [])}
    for line in text_lines(raw, "utf-8"):
        f = line.rstrip().split("\t")
        out[f[0]][0].append(f[-1].split())
        out[f[0]][1].append(f[1])
    index = {c: i for i, c in enumerate(sorted(set(out["tr"][1])))}
    return {new: (out[old][0], [index[c] for c in out[old][1]])
            for old, new in (("tr", "train"), ("va", "dev"), ("te", "test"))}


def read_task(task, get):
    """{"all" or "train", "dev", "test": (list of lists of words, labels)}; `get(key)` gives the path of a source."""
    kind, files = SE_TASKS[task][:2]
    if kind == "binary":
        return read_binary(files, get("binary.zip"))
    if kind == "probing":
        return read_probing(Path(get(files)).read_bytes())
    parts = ("train", "test") if kind == "trec" else ("train", "dev", "test")
    raw = {p: Path(get(files + "." + p)).read_bytes() for p in parts}
    return {p: read_trec(r) if kind == "trec" else read_sst(r, files == "sst5") for p, r in raw.items()}


# ------------------------------------------------------------------ suite D: features
class Texts:
    """The sentences of several tasks as word numbers, and the vectors of the words that have one. One reading of the 1.5 GB
    of vectors serves all the tasks of a process."""

    def __init__(self, tasks, get):
        self.word, self.data, self.failed = {}, {}, {}
        for task in tasks:
            try:
                parts = read_task(task, get)
            except Exception as e:                         # a source that fails must not stop the other tasks
                self.failed[task] = "%s: %s" % (type(e).__name__, e)
                continue
            # bow.py, line 77: an empty sentence becomes "."; its vector is known only if "." is a word of the task
            dot = ["."] if any("." in s for X, _ in parts.values() for s in X) else []
            self.data[task] = {}
            for part, (X, y) in parts.items():             # the toolkit sorts each part by length, then by label
                rows = sorted(zip(X, y), key=lambda z: (len(z[0]), z[1]))
                self.data[task][part] = ([np.array([self.word.setdefault(w, len(self.word)) for w in (s or dot)],
                                                   dtype=np.int32) for s, _ in rows],
                                         np.array([c for _, c in rows], dtype=np.int64))
        self.row, self.vec = read_vectors(get("vectors.zip"), self.word)

    def features(self, task, part):
        """bow.py, lines 76-92: mean of the known vectors, in float64, then float32; share of known words; zero rows."""
        sentences, y = self.data[task][part]
        out, total, zero = np.zeros((len(sentences), self.vec.shape[1]), dtype=np.float32), [0, 0], 0
        for i, s in enumerate(sentences):
            r = self.row[s]
            known = r[r >= 0]
            total[0] += len(known)
            total[1] += len(r)
            if len(known):
                out[i] = self.vec[known].mean(axis=0)
            else:
                zero += 1
        return out, y, {"known_words": total[0] / max(total[1], 1), "zero_rows": zero}


def read_vectors(path, word):
    """bow.py, lines 54-66, on the zip read as a stream: (row of each word number or -1, vectors). As there, the last
    line of a word wins. The first line (number of vectors, dimension) is skipped."""
    row, vec = np.full(len(word), -1, dtype=np.int64), []
    with zipfile.ZipFile(path) as z:
        member, = [m for m in z.namelist() if m.endswith(".vec")]
        with z.open(member) as f:                          # reading to the end checks the CRC of the archive
            lines = io.TextIOWrapper(f, encoding="utf-8")
            count, dim = map(int, next(lines).split())
            seen = 0
            for line in lines:
                seen += 1
                w, values = line.split(" ", 1)
                if w in word:
                    v = np.fromstring(values, sep=" ")
                    if len(v) != dim:
                        raise ValueError("a vector of length %d instead of %d" % (len(v), dim))
                    row[word[w]] = len(vec)
                    vec.append(v)
    if seen != count:
        raise ValueError("%d vectors instead of %d" % (seen, count))
    return row, np.array(vec).reshape(-1, dim)


def ones(X):
    return np.hstack([X.astype(np.float64), np.ones((len(X), 1))])


def senteval_problem(texts, task):
    """The problem of one task (see the head of this file for the rows)."""
    if task in texts.failed:
        raise RuntimeError("senteval_%s: %s" % (task, texts.failed[task]))
    info = {"vocabulary_with_vector": len(texts.vec)}
    if "all" in texts.data[task]:
        import sklearn
        from sklearn.model_selection import StratifiedKFold
        X, y, stats = texts.features(task, "all")
        a, b = next(StratifiedKFold(n_splits=SE_FOLDS, shuffle=True, random_state=SE_SEED).split(X, y))
        X, y, Xt, yt = X[a], y[a], X[b], y[b]
        info.update(stats, split="outer fold 0 of %d, seed %d" % (SE_FOLDS, SE_SEED), sklearn=sklearn.__version__)
    else:
        X, y, stats = texts.features(task, "train")
        Xt, yt, _ = texts.features(task, "test")
        info.update(stats, split="training part and test part of the toolkit")
    # The toolkit's rows are sorted by length; it shuffles them before each pass. One fixed shuffle here, so that no
    # method meets blocks of sentences of equal length. F does not depend on the order.
    p = np.random.RandomState(SE_SEED).permutation(len(y))
    info["class_counts"] = np.bincount(y).tolist()
    info["majority_test"] = float(np.bincount(yt).max() / len(yt))
    info["published_accuracy"] = SE_TASKS[task][5]
    return {"X": ones(X[p]), "y": y[p], "X_test": ones(Xt), "y_test": yt, "info": info}


_TEXTS = None                                              # filled by the first senteval problem of the process


def build(name):
    """The problem `name` of TASKS (interface: README.md, Section 2). The first `senteval_` problem of a process reads the
    texts of the 16 tasks and the vectors once (1.7 GB of downloads): build all of them in ONE process."""
    global _TEXTS
    task = TASKS[name]
    if task["status"] == "fresh":
        _check_lock()
    if name.startswith("imdb_"):
        with local_folder() as tmp:
            out = imdb_problem(download("imdb.npz", tmp), name == "imdb_binary")
    else:
        if _TEXTS is None:
            with local_folder() as tmp:
                have = {}
                _TEXTS = Texts(SE_TASKS, lambda key: have.get(key) or have.setdefault(key, download(key, tmp)))
        out = senteval_problem(_TEXTS, name[len("senteval_"):])
    n, d = out["X"].shape
    want, K = task["expected"], int(out["y"].max()) + 1
    if K != want["K"] or d != want["d"] or len(np.unique(out["y"])) != K:
        raise RuntimeError("%s: d = %d, K = %d instead of %s" % (name, d, K, want))
    out["info"]["size_as_expected"] = abs(n - want["n"]) <= 0.03 * want["n"]
    return out


# ------------------------------------------------------------------ after the freeze: are the features the right ones?
def accuracies(X, y, Xt, yt, lams):
    """{lam: held-out accuracy in per cent at the minimizer of F}, by L-BFGS, from the largest ridge down."""
    from scipy.optimize import minimize
    n, K = len(y), int(y.max()) + 1
    Y, W, out = np.eye(K)[y], np.zeros(K * X.shape[1]), {}

    def f(w, lam):
        Z = np.asarray(X @ w.reshape(K, -1).T)
        Z -= Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        s = E.sum(axis=1, keepdims=True)
        G = np.asarray((X.T @ (E / s - Y)).T) / n
        return float((np.log(s[:, 0]) - (Z * Y).sum(axis=1)).mean() + lam / 2 * (w @ w)), G.ravel() + lam * w
    for lam in sorted(set(lams), reverse=True):
        W = minimize(f, W, args=(lam,), jac=True, method="L-BFGS-B", options={"maxiter": 500, "gtol": 1e-6}).x
        out[lam] = 100.0 * float((np.asarray(Xt @ W.reshape(K, -1).T).argmax(axis=1) == yt).mean())
    return out


def compare(name, acc, n_test):
    """One line: best accuracy over the ridges against the published one. "ok" if they differ by at most 2 points plus two
    standard errors of a held-out sample of this size (the toolkit chooses the ridge on validation rows, stops early and,
    for the four binary tasks, averages ten folds: equality is not expected)."""
    pub, best = TASKS[name].get("published_accuracy"), max(acc.values())
    text = "%-32s %s" % (name, "  ".join("lam %.0e: %.1f" % kv for kv in sorted(acc.items())))
    if pub is None:
        return text + "   no published figure for this baseline"
    room = 2.0 + 200.0 * np.sqrt(pub / 100 * (1 - pub / 100) / n_test)
    return text + "   published %.1f, room %.1f: %s" % (pub, room, "ok" if abs(best - pub) <= room else "TO EXAMINE")


def main():
    what, names = (sys.argv[1:] or ["list"])[0], sys.argv[2:]
    if what == "list":
        for name, t in TASKS.items():
            print("%-32s b = %3d  %s  family %s  %s" % (name, t["b"], t["expected"], t["family"], t["note"]))
        for name, why in EXCLUDED.items():
            print("excluded: %-23s %s" % (name, why))
    elif what == "sources":
        for key, (url, size, _) in SOURCES.items():
            try:
                r = urllib.request.urlopen(urllib.request.Request(url, headers=AGENT, method="HEAD"), timeout=60)
                got = int(r.headers.get("Content-Length", -1))
                print("%-28s %d  %d bytes  %s" % (key, r.status, got, "ok" if got == size else "SIZE CHANGED"))
            except OSError as e:
                print("%-28s FAILED %s" % (key, e))
    elif what == "accuracy":                               # on the files stored by `problems.py fetch`
        _check_lock()
        import problems
        for name in names:
            p = problems.load(name, need_ref=False)
            Xt, yt = problems.heldout(name)
            lams = [f(p.n) for f in TASKS[name]["lams"].values()]
            print(compare(name, accuracies(p._X, p._y, Xt, yt, lams), len(yt)), flush=True)
    else:
        sys.exit(__doc__)


# ------------------------------------------------------------------ data/downstream/tokenizer.sed of the toolkit
# (Penn Treebank tokenization, Robert MacIntyre, University of Pennsylvania, 1995), without its comments.
TOKENIZER = r'''
s=^"=`` =g
s=\([ ([{<]\)"=\1 `` =g
s=\.\.\.= ... =g
s=[,;:@#$%&]= & =g
s=\([^.]\)\([.]\)\([])}>"']*\)[     ]*$=\1 \2\3 =g
s=[?!]= & =g
s=[][(){}<>]= & =g
s=--= -- =g
s=$= =
s=^= =
s="= '' =g
s=\([^']\)' =\1 ' =g
s='\([sSmMdD]\) = '\1 =g
s='ll = 'll =g
s='re = 're =g
s='ve = 've =g
s=n't = n't =g
s='LL = 'LL =g
s='RE = 'RE =g
s='VE = 'VE =g
s=N'T = N'T =g
s= \([Cc]\)annot = \1an not =g
s= \([Dd]\)'ye = \1' ye =g
s= \([Gg]\)imme = \1im me =g
s= \([Gg]\)onna = \1on na =g
s= \([Gg]\)otta = \1ot ta =g
s= \([Ll]\)emme = \1em me =g
s= \([Mm]\)ore'n = \1ore 'n =g
s= '\([Tt]\)is = '\1 is =g
s= '\([Tt]\)was = '\1 was =g
s= \([Ww]\)anna = \1an na =g
s=  *= =g
s=^ *==g
'''

if __name__ == "__main__":
    main()
