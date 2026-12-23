#!/bin/bash
# bash work/run_sparse.sh ENGINE DATASET BUDGET SEEDS
mapfile -t T < <(python3 work/sparse_grid.py "$2" "$3")
python3 work/par.py "$1" "$4" "${T[@]}"
