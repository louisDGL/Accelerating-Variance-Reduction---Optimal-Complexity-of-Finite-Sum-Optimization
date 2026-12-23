#!/bin/bash
python3 work/ssn_is.py w8a 0.27 0.016 10 is | grep -v curvature
python3 work/ssn_is.py w8a 0.27 0.016 10 uniform
