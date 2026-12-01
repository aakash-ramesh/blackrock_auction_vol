#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 prepare_data.py
if command -v tectonic >/dev/null 2>&1; then
  tectonic --keep-logs daily_model_opening.tex
elif command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error daily_model_opening.tex
else
  echo 'Install Tectonic or a TeX distribution with latexmk and Beamer.' >&2
  exit 1
fi
