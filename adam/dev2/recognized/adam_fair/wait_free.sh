#!/bin/bash
# waits (at most MAX s) until fewer than 4 of my af- jobs run or wait
for i in $(seq 1 $((${1:-300}/5))); do n=$(squeue -h -u $USER -o "%j %T" | grep "af-" | grep -vc COMPLETING); [ $n -lt 4 ] && break; sleep 5; done; echo "jobs $n"; date +%T
