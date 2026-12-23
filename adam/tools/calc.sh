#!/bin/bash
# Runs ONE local computation, only when remote computing is allowed (adam/tools/compute_window.py: nights from 18:00
# to 08:00, weekends, public holidays, the school's closure days), and stops it before the allowed time ends.
# Low priority, single-threaded BLAS. Every experiment, optimizer run, benchmark or numerical test started by an
# agent on this machine goes through this script; outside the allowed time it refuses and exits with code 3.
# Usage:  bash adam/tools/calc.sh [-t MINUTES] <command ...>      (default 30 minutes, at most 240)
set -u
here="$(cd "$(dirname "$0")" && pwd)"
T=30
if [ "${1:-}" = "-t" ]; then T="$2"; shift 2; fi
[ "$#" -ge 1 ] || { echo "calc.sh: no command given" >&2; exit 2; }
case "$T" in ''|*[!0-9]*) echo "calc.sh: -t takes whole minutes" >&2; exit 2;; esac
[ "$T" -le 240 ] || T=240
left=$(python3 "$here/compute_window.py" --left) || left=0
if [ "$left" -lt 1 ]; then
  echo "calc.sh: remote computing is not allowed now (or the allowed time is about to end): nothing was run." >&2
  python3 "$here/compute_window.py" >&2
  exit 3
fi
[ "$T" -le "$left" ] || T="$left"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec timeout "${T}m" nice -n 19 "$@"
