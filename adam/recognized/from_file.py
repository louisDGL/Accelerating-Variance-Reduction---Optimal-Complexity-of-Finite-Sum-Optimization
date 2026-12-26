"""Builds a problem of the final test from a file of the LIBSVM collection that was downloaded beforehand.

Why: the server of the collection sent the file of webspam (93 MB) at about 15 kB/s, so the download did not end within a job. The file was then downloaded by itself, with a
program that can go on after a cut, and this script gives it to the same functions as the network would. Nothing else changes: the same address, the same corrections of the two
damaged rows, the same preparation. Written during the test (26 December 2026); it changes no file of the freeze. The event is in paper/adam/process/TEST_LOG.md.

  python3 adam/recognized/from_file.py FILE --problem lib_webspam --bytes 92977652
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import problems                                                                      # noqa: E402
import promise                                                                       # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--problem", default="lib_webspam")
    ap.add_argument("--bytes", type=int, required=True, help="size that the server announces: a file of another size is refused")
    a = ap.parse_args()
    f = Path(a.file)
    data = f.read_bytes()
    if len(data) != a.bytes:
        sys.exit(f"{f.name}: {len(data)} bytes, {a.bytes} expected: the download is not complete")
    network, served = promise._get, []

    def get(url):
        if url.endswith("/" + f.name):
            served.append(url)
            return data
        return network(url)
    promise._get = get
    out = problems.fetch(a.problem)
    d = problems.data(a.problem)
    if not served and not out:
        sys.exit("the file was not asked for")
    print(f"{a.problem}: rows and columns {d['X'].shape}, classes {len(set(d['y'].tolist()))}, file {f.name}, sha256 {hashlib.sha256(data).hexdigest()}, read in the place of {served[0] if served else 'nothing'}")


if __name__ == "__main__":
    main()
