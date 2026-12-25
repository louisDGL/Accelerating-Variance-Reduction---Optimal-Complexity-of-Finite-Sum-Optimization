"""Smallest reader of Parquet files that serves the fallback of cc18.py: OpenML keeps a second copy of every dataset in this format, and no Parquet library
is installed here. Flat tables only; pages of version 1 and 2; encodings PLAIN, dictionary and RLE; codecs none, Snappy, gzip, Zstandard (if a module exists).
Specification: github.com/apache/parquet-format (README.md, Encodings.md, parquet.thrift) and google/snappy (format_description.txt).

read(raw) -> (names, columns, declared), columns: float64 array with nan for missing (numbers), object array with None for missing (strings, booleans as
"True"/"False"); declared: the dtype that pandas would give each column ("category", "uint8", ...) when the file says it, else None."""
import json
import struct
import zlib

import numpy as np


class Thrift:
    """Compact protocol of Thrift, read into dictionaries {field number: value}."""

    def __init__(self, b, i=0):
        self.b, self.i = b, i

    def varint(self):
        r = s = 0
        while True:
            x = self.b[self.i]
            self.i += 1
            r |= (x & 127) << s
            if x < 128:
                return r
            s += 7

    def zigzag(self):
        v = self.varint()
        return (v >> 1) ^ -(v & 1)

    def value(self, t):
        if t in (1, 2):
            return t == 1
        if t == 3:
            self.i += 1
            return struct.unpack("b", self.b[self.i - 1:self.i])[0]
        if t in (4, 5, 6):
            return self.zigzag()
        if t == 7:
            self.i += 8
            return struct.unpack("<d", self.b[self.i - 8:self.i])[0]
        if t == 8:
            n = self.varint()
            self.i += n
            return bytes(self.b[self.i - n:self.i])
        if t in (9, 10):
            h = self.b[self.i]
            self.i += 1
            n, e = h >> 4, h & 15
            n = self.varint() if n == 15 else n
            if e in (1, 2):                                # booleans in a list take one byte each
                self.i += n
                return [x == 1 for x in self.b[self.i - n:self.i]]
            return [self.value(e) for _ in range(n)]
        if t == 12:
            return self.struct()
        raise ValueError("Thrift type %d" % t)

    def struct(self):
        out, last = {}, 0
        while True:
            h = self.b[self.i]
            self.i += 1
            if h == 0:
                return out
            last = last + (h >> 4) if h >> 4 else self.zigzag()
            out[last] = self.value(h & 15)


def snappy(b):
    r = Thrift(b)
    n, i, out = r.varint(), r.i, bytearray()
    while i < len(b):
        t = b[i]
        i += 1
        if t & 3 == 0:                                     # literal
            k = t >> 2
            if k >= 60:
                m = k - 59
                k = int.from_bytes(b[i:i + m], "little")
                i += m
            out += b[i:i + k + 1]
            i += k + 1
            continue
        if t & 3 == 1:
            k, off = 4 + ((t >> 2) & 7), ((t >> 5) << 8) | b[i]
            i += 1
        else:
            m = 2 if t & 3 == 2 else 4
            k, off = (t >> 2) + 1, int.from_bytes(b[i:i + m], "little")
            i += m
        s = len(out) - off
        if off >= k:
            out += out[s:s + k]
        else:                                              # the copy overlaps what it writes
            out += (bytes(out[s:]) * (k // off + 1))[:k]
    if len(out) != n:
        raise ValueError("Snappy: wrong length")
    return bytes(out)


def unpack(codec, b, size):
    if codec == 0:
        return b
    if codec == 1:
        return snappy(b)
    if codec == 2:
        return zlib.decompress(b, 31)
    if codec == 6:
        import zstandard
        return zstandard.ZstdDecompressor().decompress(b, max_output_size=size)
    raise ValueError("Parquet codec %d" % codec)


def hybrid(b, i, width, n):
    """n integers in the hybrid of run lengths and packed bits."""
    out, got, nbytes = [], 0, (width + 7) // 8
    while got < n:
        r = Thrift(b, i)
        h, i = r.varint(), r.i
        if h & 1:
            k = h >> 1
            bits = np.unpackbits(np.frombuffer(b, np.uint8, k * width, i), bitorder="little").reshape(8 * k, width)
            i += k * width
            out.append(bits @ (1 << np.arange(width, dtype=np.int64)))
        else:
            out.append(np.full(h >> 1, int.from_bytes(b[i:i + nbytes], "little"), dtype=np.int64))
            i += nbytes
        got += len(out[-1])
    return np.concatenate(out)[:n] if out else np.zeros(0, dtype=np.int64)


def plain(b, kind, n):
    if kind in (1, 2, 4, 5):
        return np.frombuffer(b, {1: "<i4", 2: "<i8", 4: "<f4", 5: "<f8"}[kind], n)
    if kind == 0:
        return np.unpackbits(np.frombuffer(b, np.uint8), bitorder="little")[:n].astype(bool)
    if kind == 6:
        out, i = np.empty(n, dtype=object), 0
        for j in range(n):
            k = int.from_bytes(b[i:i + 4], "little")
            out[j] = b[i + 4:i + 4 + k].decode("utf-8", errors="replace")
            i += 4 + k
        return out
    raise ValueError("Parquet type %d" % kind)


def column(raw, meta, optional):
    """All the values of one column chunk: (values present, mask of the rows that are present)."""
    kind, codec, total = meta[1], meta[4], meta[5]
    i, words, parts, here, seen = min(meta[9], meta.get(11, meta[9])), None, [], [], 0
    while seen < total:
        t = Thrift(raw, i)
        h = t.struct()
        body, i = raw[t.i:t.i + h[3]], t.i + h[3]
        if h[1] == 2:                                      # dictionary
            words = plain(unpack(codec, body, h[2]), kind, h[7][1])
            continue
        if h[1] == 0:
            n, enc = h[5][1], h[5][2]
            b, j, ok = unpack(codec, body, h[2]), 0, np.ones(n, dtype=bool)
            if optional:
                k = int.from_bytes(b[:4], "little")
                ok, j = hybrid(b, 4, 1, n) == 1, 4 + k
            b = b[j:]
        elif h[1] == 3:
            q = h[8]
            n, enc, k = q[1], q[4], q[5] + q[6]
            ok = hybrid(body, q[6], 1, n) == 1 if optional and q[5] else np.ones(n, dtype=bool)
            b = unpack(codec, body[k:], h[2] - k) if q.get(7, True) else body[k:]
        else:
            raise ValueError("Parquet page type %d" % h[1])
        m = int(ok.sum())
        if enc in (2, 8):                                  # indices of the dictionary, after one byte: their width
            v = words[hybrid(b, 1, b[0], m)] if m else words[:0]
        elif enc == 0:
            v = plain(b, kind, m)
        elif enc == 3 and kind == 0:
            v = hybrid(b, 4, 1, m) == 1
        else:
            raise ValueError("Parquet encoding %d" % enc)
        parts.append(v)
        here.append(ok)
        seen += n
    return np.concatenate(parts), np.concatenate(here)


def read(raw):
    if raw[:4] != b"PAR1" or raw[-4:] != b"PAR1":
        raise ValueError("not a Parquet file")
    k = int.from_bytes(raw[-8:-4], "little")
    f = Thrift(raw, len(raw) - 8 - k).struct()
    leaves = [s for s in f[2][1:]]
    if any(s.get(5) for s in leaves):
        raise ValueError("nested columns")
    names = [s[4].decode() for s in leaves]
    out = []
    for j, s in enumerate(leaves):
        got = [column(raw, g[1][j][3], s.get(3, 0) == 1) for g in f[4]]
        v, ok = np.concatenate([a for a, _ in got]), np.concatenate([b for _, b in got])
        if s[1] in (0, 6):
            x = np.full(len(ok), None, dtype=object)
            x[ok] = [str(a) for a in v]
        else:
            x = np.full(len(ok), np.nan)
            x[ok] = v
        out.append(x)
    declared = dict.fromkeys(names)
    for kv in f.get(5) or []:
        if kv[1] == b"pandas":
            for c in json.loads(kv[2])["columns"]:
                declared[c["field_name"]] = c["pandas_type"] if c["pandas_type"] == "categorical" else c["numpy_type"]
    return names, out, [declared[a] for a in names]
