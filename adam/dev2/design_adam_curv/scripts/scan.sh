#!/bin/bash
# usage: work/scan.sh dataset passes seed cfg1 cfg2 ...   (one line per cfg: passes to 1e-3 / 1e-6, matrix at the end, final gap)
cd "$(dirname "$0")/.."
ds=$1; passes=$2; seed=$3; shift 3
for cfg in "$@"; do
  bash adam/tools/calc.sh -t 8 python3 adam/bench/run.py one --dataset "$ds" --method adam_curvd --cfg "$cfg" --seed "$seed" --passes "$passes" --stop-gap 1e-6 2>&1 | awk -v c="$cfg" -v d="$ds" 'NR==1{st=$0; sub(/.*seed [0-9]+: /,"",st); sub(/ memory.*/,"",st)} /^ +[0-9]/{last=$0; n=split($0,f," "); p=f[1]; g=f[3]; m=f[4]} /passes to/{pt=$0} END{printf "%-10s %-95s | %s | last: pass %s gap %s matrix %s |%s\n", d, c, st, p, g, m, pt}'
done
