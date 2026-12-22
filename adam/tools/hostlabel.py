"""Anonymous labels for the machines on which runs are made.

Result files record where a run was made, because seconds are comparable only on one machine. Real machine names
must not appear in versioned files. `label()` returns a pseudonym of the current machine: "node-" followed by six
hexadecimal digits of a keyed hash of its name. The key is a local file that is not versioned, so a pseudonym cannot
be turned back into a name from a list of machine names; the same machine always gets the same pseudonym in this
checkout. `cpu()` gives the processor model, which is what matters to read a time.

  python3 adam/tools/hostlabel.py label
  python3 adam/tools/hostlabel.py scrub [files or directories]   (default: adam/results, logs excluded)

`scrub` rewrites, in JSON files, the values of the fields "host", "node", "hostname", "nodename" and "machine" that
are not pseudonyms yet. It changes nothing else. A file that changes while it is being read is left for the next call.

  python3 adam/tools/hostlabel.py check FILE...

`check` prints the files that still carry a machine name and exits with status 1 if there is one: a field above whose
value is not a pseudonym, or a whole word equal to the name of a machine of the cluster. The list of machines is asked
to the scheduler when the command runs and is stored nowhere; names that are also ordinary words can be listed, one
per line, in the local file adam/results/logs/.host_stoplist, and are then caught through the fields only.
"""
import hashlib
import hmac
import os
import re
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SALT = ROOT / "adam" / "results" / "logs" / ".host_salt"          # adam/results/logs/ is not versioned
FIELD = re.compile(r'("(?:host|node|hostname|nodename|machine)"\s*:\s*")([^"]*)(")')
PSEUDO = re.compile(r"^node-[0-9a-f]{6}$")


def _key():
    if not SALT.exists():
        SALT.parent.mkdir(parents=True, exist_ok=True)
        tmp = SALT.with_name(SALT.name + f".{os.getpid()}")
        tmp.write_bytes(os.urandom(32))
        try:
            os.link(tmp, SALT)                                    # atomic: the first writer wins
        except FileExistsError:
            pass
        tmp.unlink()
    return SALT.read_bytes()


def pseudonym(name):
    """Pseudonym of a machine name (short name, without the domain)."""
    name = name.split(".")[0].strip().lower()
    if PSEUDO.match(name) or not name:
        return name
    return "node-" + hmac.new(_key(), name.encode(), hashlib.sha1).hexdigest()[:6]


def label():
    """Pseudonym of the machine this process runs on."""
    return pseudonym(socket.gethostname())


def cpu():
    """Processor model of this machine, as printed by the kernel."""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def scrub_text(text):
    n = 0

    def rep(m):
        nonlocal n
        if PSEUDO.match(m.group(2)) or not m.group(2):
            return m.group(0)
        n += 1
        return m.group(1) + pseudonym(m.group(2)) + m.group(3)

    return FIELD.sub(rep, text), n


def scrub_file(path):
    path = Path(path)
    st = path.stat()
    try:
        text = path.read_text()
    except UnicodeDecodeError:
        return 0
    new, n = scrub_text(text)
    if n == 0:
        return 0
    if path.stat().st_mtime_ns != st.st_mtime_ns:                 # being written: next call
        return 0
    tmp = path.with_name(path.name + ".scrub")
    tmp.write_text(new)
    os.replace(tmp, path)
    return n


def scrub(paths):
    total = 0
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else [f for f in p.rglob("*.json") if "logs" not in f.parts]
        for f in files:
            n = scrub_file(f)
            if n:
                print(f"scrub: {n} field(s) in {f.relative_to(ROOT) if f.is_absolute() else f}")
                total += n
    return total


def cluster_names():
    """Short names of the machines known to the scheduler, minus the local stoplist (empty without a scheduler)."""
    import subprocess
    try:
        out = subprocess.run(["sinfo", "-h", "-N", "-o", "%N"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    names = {x.strip().split(".")[0].lower() for x in out.split() if x.strip()}
    names.add(socket.gethostname().split(".")[0].lower())
    stop = SALT.with_name(".host_stoplist")
    if stop.exists():
        names -= {x.strip().lower() for x in stop.read_text().split() if x.strip()}
    return names


def check(paths):
    names = cluster_names()
    word = re.compile(r"(?<![A-Za-z0-9_-])(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True))
                      + r")(?![A-Za-z0-9_-])", re.I) if names else None
    bad = []
    for p in paths:
        p = Path(p)
        if not p.is_file():
            continue
        try:
            text = p.read_text()
        except UnicodeDecodeError:
            continue
        if any(m.group(2) and not PSEUDO.match(m.group(2)) for m in FIELD.finditer(text)) \
                or (word is not None and word.search(text)):
            bad.append(str(p))
    return bad


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "label"
    if cmd == "label":
        print(label(), "|", cpu())
    elif cmd == "scrub":
        scrub(sys.argv[2:] or [ROOT / "adam" / "results"])
    elif cmd == "check":
        found = check(sys.argv[2:])
        if found:
            print("machine name in: " + " ".join(found))
            sys.exit(1)
    else:
        sys.exit(__doc__)
