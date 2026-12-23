#!/bin/bash
# sampling-law ablation on sensorless (construction and settings of the shuttle runs of ssn_is_runs.sh), budget cut
# to 25 total passes: at 100 passes one run exceeded the local time limit of a few minutes
python3 work/ssn_is.py sensorless 0.27 1e-3 10 is 1 25 | grep -v curvature
python3 work/ssn_is.py sensorless 0.27 1e-3 10 uniform 1 25
