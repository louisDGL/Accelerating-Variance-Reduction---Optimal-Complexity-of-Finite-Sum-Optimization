#!/bin/bash
# usage: bash work/multi.sh "<groups>" dataset1 dataset2 ...   (one abl.py run per dataset, in sequence, in one job)
g="$1"; shift
for ds in "$@"; do python3 work/abl.py "$ds" --groups "$g"; done
