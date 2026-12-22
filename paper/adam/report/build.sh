#!/bin/bash
# Builds the report of the Adam study in a folder outside the repository and copies the PDF next to the source.
#   bash paper/adam/report/build.sh [build folder]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; TOP="$(dirname "$HERE")"
OUT="${1:-${TMPDIR:-/tmp}/adam-report-build}"; mkdir -p "$OUT"
python3 "$HERE/merge_bib.py" || exit 1
cd "$TOP" || exit 1
pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$OUT" report_adam.tex > "$OUT/pass1.log" 2>&1 \
  || { echo "build.sh: first pdflatex pass failed"; grep -n -A4 "^!" "$OUT/pass1.log" | head -30; exit 1; }
( cd "$OUT" && BIBINPUTS="$HERE:" BSTINPUTS="$HERE:" bibtex report_adam > bibtex.log 2>&1 ); grep -E "Warning|Error" "$OUT/bibtex.log" | head -20
pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$OUT" report_adam.tex > /dev/null 2>&1
pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$OUT" report_adam.tex > "$OUT/pass3.log" 2>&1
grep -E "undefined|multiply defined|Overfull \\\\hbox \((1[0-9]|[2-9][0-9])" "$OUT/pass3.log" | sort | uniq -c | head -20
grep -E "^Output written" "$OUT/pass3.log" | sed "s#$OUT/##"
cp -f "$OUT/report_adam.pdf" "$TOP/report_adam.pdf" && echo "build.sh: copied to paper/adam/report_adam.pdf"
