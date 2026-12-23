#!/bin/bash
for s in 0.27 0.1; do
python3 work/ssn_is.py shuttle $s 1e-3 10 is | grep -v curvature
python3 work/ssn_is.py shuttle $s 1e-3 10 uniform
done
