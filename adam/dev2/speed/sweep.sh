#!/bin/bash
# sweep.sh "datasets" "batch sizes" "methods": registered tuning of every cell that has no file yet
for d in $1; do for b in $2; do for m in $3; do
  f=adam/results/bench/scaled/main/$d/$m; [ $b != 128 ] && f=${f}__b$b
  [ -e $f.json ] && continue
  python3 adam/bench/run.py tune --dataset $d --method $m --b $b 2>&1 | grep -E "selected|tuned track|Error|error|needs" | sed "s/^/$d b=$b $m /"
done; done; done
