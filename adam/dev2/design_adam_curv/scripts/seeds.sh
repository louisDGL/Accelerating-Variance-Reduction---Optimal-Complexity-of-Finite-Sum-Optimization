#!/bin/bash
# usage: work/seeds.sh method dataset passes cfg seed1 seed2 ...   (one line per seed: passes and matrix passes to 1e-6)
cd "$(dirname "$0")/.."
m=$1; ds=$2; passes=$3; cfg=$4; shift 4
for sd in "$@"; do
  bash adam/tools/calc.sh -t 8 python3 adam/bench/run.py one --dataset "$ds" --method "$m" --cfg "$cfg" --seed "$sd" --passes "$passes" --stop-gap 1e-6 2>&1 | awk -v s="$sd" -v d="$ds" -v c="$cfg" '/^ +[0-9]/{p=$1; g=$3; mm=$4} END{printf "%s %s seed %s: last checkpoint pass %s gap %s matrix %s\n", d, c, s, p, g, mm}'
done
