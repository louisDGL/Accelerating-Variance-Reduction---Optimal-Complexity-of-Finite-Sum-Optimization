#!/bin/bash
# Runs ONE local computation, only when remote computing is allowed (adam/tools/compute_window.py: nights from 18:00
# to 08:00, weekends, public holidays, the school's closure days), and stops it before the allowed time ends.
# Low priority, single-threaded BLAS. Every experiment, optimizer run, benchmark or numerical test started by an
# agent on this machine goes through this script; outside the allowed time it refuses: it prints "calc.sh: REFUSED"
# and exits with code 3 without running anything.
# Usage:  bash adam/tools/calc.sh [-t MINUTES] <command ...>      (MINUTES: 1 to 240, default 30)
# At the end of the limit the command and the processes of its group receive SIGTERM, then SIGKILL thirty seconds
# later. A process that the command detaches (setsid, nohup, a daemon) is NOT covered: start none.
set -u
here="$(cd "$(dirname "$0")" && pwd)"
T=30
if [ "${1:-}" = "-t" ]; then
  [ "$#" -ge 2 ] || { echo "calc.sh: REFUSED, -t needs a number of minutes" >&2; exit 2; }
  T="$2"; shift 2
fi
[ "$#" -ge 1 ] || { echo "calc.sh: REFUSED, no command given" >&2; exit 2; }
case "$T" in ''|*[!0-9]*) echo "calc.sh: REFUSED, -t takes whole minutes" >&2; exit 2;; esac
T=$((10#$T))
[ "$T" -ge 1 ] || { echo "calc.sh: REFUSED, a limit below one minute would mean no limit" >&2; exit 2; }
[ "$T" -le 240 ] || T=240
left=$(python3 "$here/compute_window.py" --left 2>/dev/null) || left=0
case "$left" in ''|*[!0-9]*) left=0;; esac
if [ "$left" -lt 1 ]; then
  echo "calc.sh: REFUSED, remote computing is not allowed now (or the allowed time is about to end): nothing was run." >&2
  python3 "$here/compute_window.py" >&2
  exit 3
fi
[ "$T" -le "$left" ] || T="$left"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec timeout -k 30s "${T}m" nice -n 19 "$@"
