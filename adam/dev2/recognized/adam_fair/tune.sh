#!/bin/bash
# tune.sh LAM B "methods" "datasets": the tuning procedure of the harness without the stall rule, one cell after the other
for d in $4; do for m in $3; do
  echo "== $d $1 b=$2 $m $(date +%H:%M:%S)"
  python3 adam/bench/run.py tune --dataset $d --lam $1 --b $2 --method $m --no-stall 2>&1 | tail -4
done; done
