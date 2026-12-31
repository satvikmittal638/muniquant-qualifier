#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1
py=../../.venv/bin/python
"$py" research/generator.py > research/generator.txt
"$py" research/macro_audit.py > research/macro_results.txt
"$py" research/mechanism_test.py > research/mechanism_results.txt
"$py" research/generator_plot.py
"$py" -m unittest -v
