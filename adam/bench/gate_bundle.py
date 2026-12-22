#!/usr/bin/env python3
"""Packs the raw result files of the development gate (adam/results/gate/, written by the gate of 22 Dec 2026 with
ADAM_BENCH_OUT, development data only: MNIST and digits) into one compressed file, and restores them. The raw tree is
not versioned; the bundle adam/results/bench_bundles/gate.json.gz is. Packing is deterministic.

  python3 adam/bench/gate_bundle.py pack
  python3 adam/bench/gate_bundle.py unpack [--force]
"""
import gzip
import io
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "adam" / "results" / "gate"
OUT = ROOT / "adam" / "results" / "bench_bundles" / "gate.json.gz"


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "pack":
        files = sorted(p for p in SRC.rglob("*") if p.is_file())
        r = subprocess.run([sys.executable, str(ROOT / "adam" / "tools" / "hostlabel.py"), "check"]
                           + [str(p) for p in files])
        if r.returncode != 0:
            sys.exit("gate_bundle.py: a file carries a machine name, the home path or the login: nothing is packed")
        obj = {}
        for p in files:
            txt = p.read_text()
            try:
                obj[str(p.relative_to(SRC))] = {"json": json.loads(txt)}
            except ValueError:
                obj[str(p.relative_to(SRC))] = {"text": txt}
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9) as g:
            g.write(raw)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_bytes(buf.getvalue())
        print(f"{len(files)} files, {len(raw) / 1e6:.1f} MB -> {OUT.relative_to(ROOT)} ({len(buf.getvalue()) / 1e3:.0f} kB)")
    elif what == "unpack":
        obj = json.loads(gzip.decompress(OUT.read_bytes()))
        n = 0
        for rel, v in obj.items():
            p = SRC / rel
            if p.exists() and "--force" not in sys.argv:
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(v["json"], indent=1) if "json" in v else v["text"])
            n += 1
        print(f"{n} files restored under {SRC.relative_to(ROOT)}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
