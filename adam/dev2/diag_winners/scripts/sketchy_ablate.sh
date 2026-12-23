#!/bin/bash
# $1 dataset, $2 step_scale, $3 rho, $4 seed
for v in ssn ssn_lamfull ssn_Pfull ssn_both; do python3 work/sketchy_diag.py $1 $v $2 $3 $4; done
