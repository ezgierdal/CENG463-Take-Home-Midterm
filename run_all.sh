#!/usr/bin/env bash
# Reproduce every result of the study, then compile the report.
# Usage:  ./run_all.sh          (expects the virtual environment in .venv, see README)
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin

for nb in notebooks/0*.ipynb; do          # 01_..., 02_..., ... in question order
  echo ">>> executing $nb"
  "$PY/jupyter" nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "$nb"
done

"$PY/python" -m src.report_tables   # typeset the report tables from the .csv files

if command -v tectonic >/dev/null 2>&1; then
  (cd report && tectonic main.tex)
elif command -v latexmk >/dev/null 2>&1; then
  (cd report && latexmk -pdf -interaction=nonstopmode main.tex)
else
  echo "No LaTeX engine found: compile report/main.tex manually (e.g. on Overleaf with the report/ folder)."
fi
