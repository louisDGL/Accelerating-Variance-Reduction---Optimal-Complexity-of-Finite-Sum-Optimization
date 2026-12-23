#!/bin/bash
# one process at a time: exact Newton, seed 10, every dense dataset of stage A except mnist
for ds in phishing codrna shuttle ijcnn1 seismic connect4 protein w8a sensorless; do
  echo "=== $ds"
  python3 adam/bench/run.py one --dataset $ds --method newton_exact --cfg '{}' --seed 10 2>&1 | tail -40
done
