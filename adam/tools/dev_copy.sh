#!/bin/bash
# Private copy of the benchmark harness for one developer agent (second design round, 23 Dec 2026).
# Usage, from the repository root:  bash adam/tools/dev_copy.sh <name>
# Creates <base>/<name>/ with a copy of adam/bench and adam/tools, a link to the data and a copy of the reference
# values; <base> is the folder adam-study-v2 of the home directory (shared with the cluster nodes, so that the driver
# of the copy can submit development jobs), or $ADAM_DEV_BASE. Results written by the copy's run.py and by the copy's
# driver stay inside the copy: the frozen method files, the stored results and their stamps in the repository are
# never touched. The jobs submitted from a copy are named adam-dev-<name>-..., so that they are told apart from the
# benchmark's jobs. Running the script again keeps the copy as it is.
set -eu
name="$1"
root="$(cd "$(dirname "$0")/../.." && pwd)"
dst="${ADAM_DEV_BASE:-$HOME/adam-study-v2}/$name"
if [ -d "$dst/adam/bench" ]; then echo "$dst"; exit 0; fi
mkdir -p "$dst/adam/results/bench" "$dst/work"
command cp -rp "$root/adam/bench" "$root/adam/tools" "$dst/adam/"
command rm -rf "$dst/adam/bench/__pycache__" "$dst/adam/bench/methods/__pycache__" "$dst/adam/tools/__pycache__"
ln -s "$root/adam/data" "$dst/adam/data"
ln -s "$root/_scratch" "$dst/_scratch"          # the MNIST file read by core.py lives there
command cp -rp "$root/adam/results/bench/ref" "$dst/adam/results/bench/"
# development jobs carry the name of the copy
sed -i "s/base = (f\"bench-{a.stage}-{dataset}-{lam}\"/base = (f\"dev-$name-{a.stage}-{dataset}-{lam}\"/" "$dst/adam/bench/drive.py"
grep -q "dev-$name-" "$dst/adam/bench/drive.py" || { echo "dev_copy.sh: could not tag the job names" >&2; exit 1; }
echo "$dst"
