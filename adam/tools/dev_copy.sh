#!/bin/bash
# Private copy of the benchmark harness for one developer agent (second design round, 23 Dec 2026).
# Usage, from the repository root:  bash adam/tools/dev_copy.sh <name>
# Creates /tmp/adam-study/v2/<name>/ with a copy of adam/bench and adam/tools, a link to the data and a copy of the
# reference values. Results written by the copy's run.py stay inside the copy: the frozen method files, the stored
# results and their stamps in the repository are never touched. Running it again keeps the copy as it is.
set -eu
name="$1"
root="$(cd "$(dirname "$0")/../.." && pwd)"
dst="/tmp/adam-study/v2/$name"
if [ -d "$dst/adam/bench" ]; then echo "$dst"; exit 0; fi
mkdir -p "$dst/adam/results/bench"
command cp -rp "$root/adam/bench" "$root/adam/tools" "$dst/adam/"
command rm -rf "$dst/adam/bench/__pycache__" "$dst/adam/bench/methods/__pycache__"
ln -s "$root/adam/data" "$dst/adam/data"
ln -s "$root/_scratch" "$dst/_scratch"          # the MNIST file read by core.py lives there
command cp -rp "$root/adam/results/bench/ref" "$dst/adam/results/bench/"
echo "$dst"
