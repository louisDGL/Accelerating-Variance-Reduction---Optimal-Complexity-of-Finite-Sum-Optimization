#!/bin/bash
python3 work/ssn_is.py shuttle 0.27 1e-3 10 is | grep -v curvature
python3 work/ssn_is.py w8a 0.27 1e-3 10 is
python3 work/ssn_is.py w8a 0.27 1e-3 10 uniform
