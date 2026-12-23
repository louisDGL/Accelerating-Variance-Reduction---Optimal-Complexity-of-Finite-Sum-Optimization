#!/bin/bash
# tuning configurations of sketchysaga_ssn that the stall rule cut, rerun for 100 passes without it (seed 0, as in tuning)
python3 adam/bench/run.py one --dataset shuttle --method sketchysaga_ssn --cfg '{"step_scale": 0.1767766952966369, "rho": 0.016}' --seed 0 --stop-gap 1e-6 | grep -E "sketchysaga|passes to"
python3 adam/bench/run.py one --dataset shuttle --method sketchysaga_ssn --cfg '{"step_scale": 0.3535533905932738, "rho": 0.256}' --seed 0 --stop-gap 1e-6 | grep -E "sketchysaga|passes to"
python3 adam/bench/run.py one --dataset sensorless --method sketchysaga_ssn --cfg '{"step_scale": 0.3535533905932738, "rho": 0.016}' --seed 0 --stop-gap 1e-6 | grep -E "sketchysaga|passes to"
python3 adam/bench/run.py one --dataset w8a --method sketchysaga_ssn --cfg '{"step_scale": 0.3535533905932738, "rho": 0.016}' --seed 0 --stop-gap 1e-6 | grep -E "sketchysaga|passes to"
