#!/bin/bash
# Build report/report.pdf from report/report.md (needs pandoc + xelatex).
# Run from the repo root:  bash report/build_pdf.sh
set -e
pandoc report/report.md -o report/report.pdf --pdf-engine=xelatex \
  --resource-path=.:report:experiments/results -V colorlinks=true -V linkcolor=blue -V urlcolor=blue
echo "wrote report/report.pdf"
