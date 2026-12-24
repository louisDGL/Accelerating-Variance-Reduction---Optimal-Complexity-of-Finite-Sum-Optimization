#!/bin/bash
# bash work/one.sh METHOD 'DATASET SEED JSON' ...   (run.py one, in parallel; prints the last lines of each)
m=$1; shift
i=0
for a in "$@"; do
  set -- $a; ds=$1; seed=$2; cfg=$3
  ( python3 adam/bench/run.py one --dataset $ds --method $m --cfg "$cfg" --seed $seed 2>&1 | tail -4 | sed "s/^/[$ds $seed $cfg] /" ) &
done
wait
