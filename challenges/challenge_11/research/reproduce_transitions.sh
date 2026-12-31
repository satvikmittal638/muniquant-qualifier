#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1
python_bin=../../.venv/bin/python
for module in transitions transition_checks transition_stress transition_selection transition_models
do
    echo "Running $module"
    log="$module"
    if [ "$module" = transitions ]; then log=transition_results; fi
    "$python_bin" "research/$module.py" > "research/$log.txt"
done
"$python_bin" research/transition_plot.py
"$python_bin" -m unittest -v
