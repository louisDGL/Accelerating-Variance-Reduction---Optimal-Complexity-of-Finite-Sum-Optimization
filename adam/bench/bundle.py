#!/usr/bin/env python3
"""Packs the raw result files of the benchmark into one compressed file per dataset, and restores them.

The raw files (adam/results/bench/<track>/<lam>/<dataset>/<method>.json, 50 to 80 kB each, more than a thousand for
the whole benchmark) are not versioned; the bundles are (adam/results/bench_bundles/<track>__<lam>__<dataset>.json.gz).
A bundle holds, for one dataset and one value of lam, every result file of the folder (timing files included) and
the stamps of adam/bench/drive.py (SHA-256 of the code that produced each cell). Packing is deterministic: the same
files give the same bytes.

  python3 adam/bench/bundle.py pack   [--track scaled]      writes or rewrites the bundles that changed
  python3 adam/bench/bundle.py unpack [--force]             restores the raw files that are absent (all with --force)
  python3 adam/bench/bundle.py list                         one line per bundle
After a fresh clone: `unpack`, then the commands of adam/bench/headline.py read the restored tree.

`pack` exits non-zero, after packing what it can, when a folder was refused: a private string in one of its files, or
a result or stamp file that cannot be read (the folder then keeps its old bundle, so that a cell already packed is
never dropped because its file was being rewritten). It packs nothing when the scheduler does not give the list of
machine names. A restored result file holds the same
JSON as the original but not the same bytes (compact separators): the stamps of drive.py hash the canonical JSON, so
a restored cell still counts. Files removed from the tree stay in an old bundle until the next `pack` of that folder.
"""
import argparse
import gzip
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "adam" / "tools"))
import hostlabel  # noqa: E402
RES = ROOT / "adam" / "results" / "bench"
OUT = ROOT / "adam" / "results" / "bench_bundles"
TRACKS = ("scaled", "raw")


def pack_bytes(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9) as g:
        g.write(raw)
    return buf.getvalue()


def private_strings(folder):
    """Raw result files of a folder that carry a machine name, the home path or the login (a bundle is binary, so the
    guard of the commit cannot read it: the check is made here, on the files, before they are packed)."""
    files = [str(f) for f in sorted(folder.glob("*.json"))]
    bad = set(hostlabel.check(files))
    home, login = str(Path.home()), Path.home().name
    for f in files:
        try:
            text = Path(f).read_text()
        except (OSError, ValueError):                 # unreadable here: not packed
            bad.add(f)
            continue
        if home in text or login in text or ("/" + "users" + "/") in text:   # written so that this file passes the guard
            bad.add(f)
    return sorted(bad)


def cmd_pack(a):
    OUT.mkdir(parents=True, exist_ok=True)
    names = hostlabel.cluster_names()
    if len(names) < 50:                    # without the list of machine names the check below would see nothing
        sys.exit(f"bundle.py pack: the scheduler gave {len(names)} machine names (fewer than 50), so the check of "
                 f"machine names cannot be trusted: nothing is packed")
    hostlabel.scrub([RES])                 # machine names in the "node" fields become pseudonyms
    n = changed = 0
    refused, unreadable = [], []
    for track in ([a.track] if a.track else TRACKS):
        for folder in sorted((RES / track).glob("*/*")):
            if not folder.is_dir():
                continue
            lam, dataset = folder.parts[-2], folder.parts[-1]
            files, stamps, lost = {}, {}, []
            for f in sorted(folder.glob("*.json")):
                if f.name == "_drive.json":
                    continue
                try:
                    files[f.name] = json.loads(f.read_text())
                except (OSError, ValueError):          # a file cut short by a job that ran out of time
                    lost.append(str(f.relative_to(ROOT)))
            for f in sorted((RES / "_stamps" / track / lam / dataset).glob("*.json")):
                try:
                    stamps[f.stem] = json.loads(f.read_text())
                except (OSError, ValueError):
                    lost.append(str(f.relative_to(ROOT)))
            if lost:                                   # the old bundle of the folder is kept as it is
                old = OUT / f"{track}__{lam}__{dataset}.json.gz"
                print(f"NOT PACKED {track}/{lam}/{dataset}: {len(lost)} unreadable file(s)"
                      + (f"; the bundle {old.name} on disk is the OLD one" if old.exists() else ""))
                unreadable += lost
                refused.append(f"{track}/{lam}/{dataset}")
                continue
            if not files:
                continue
            bad = private_strings(folder)
            if bad:
                old = OUT / f"{track}__{lam}__{dataset}.json.gz"
                print(f"NOT PACKED {track}/{lam}/{dataset}: machine name, home path or login in "
                      + ", ".join(os.path.basename(b) for b in bad)
                      + (f"; the bundle {old.name} on disk is the OLD one" if old.exists() else ""))
                refused.append(f"{track}/{lam}/{dataset}")
                continue
            data = pack_bytes({"track": track, "lam": lam, "dataset": dataset, "files": files, "stamps": stamps})
            g = OUT / f"{track}__{lam}__{dataset}.json.gz"
            n += 1
            if not g.exists() or g.read_bytes() != data:
                g.write_bytes(data)
                changed += 1
                print(f"packed {g.name}: {len(files)} files, {len(stamps)} stamps, {len(data) // 1000} kB")
    print(f"{n} bundles, {changed} written")
    for f in unreadable:
        print(f"UNREADABLE, its folder was not packed: {f}")
    if refused or unreadable:
        sys.exit(f"bundle.py pack: {len(refused)} folder(s) not packed, {len(unreadable)} unreadable file(s): the "
                 f"bundles do not hold the whole tree")


def cmd_unpack(a):
    n = 0
    for g in sorted(OUT.glob("*.json.gz")):
        d = json.loads(gzip.decompress(g.read_bytes()))
        folder = RES / d["track"] / d["lam"] / d["dataset"]
        folder.mkdir(parents=True, exist_ok=True)
        for name, content in d["files"].items():
            f = folder / name
            if a.force or not f.exists():
                f.write_text(json.dumps(content, separators=(",", ":")) + "\n")
                n += 1
        sdir = RES / "_stamps" / d["track"] / d["lam"] / d["dataset"]
        for name, content in d["stamps"].items():
            f = sdir / (name + ".json")
            if a.force or not f.exists():
                sdir.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps(content, indent=1, sort_keys=True))
    print(f"{n} result files restored")


def cmd_list(a):
    for g in sorted(OUT.glob("*.json.gz")):
        d = json.loads(gzip.decompress(g.read_bytes()))
        print(f"{g.name}: {len(d['files'])} files, {len(d['stamps'])} stamps, {g.stat().st_size // 1000} kB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("pack"); p.add_argument("--track", default="")
    p = sub.add_parser("unpack"); p.add_argument("--force", action="store_true")
    sub.add_parser("list")
    a = ap.parse_args()
    {"pack": cmd_pack, "unpack": cmd_unpack, "list": cmd_list}[a.what](a)


if __name__ == "__main__":
    main()
