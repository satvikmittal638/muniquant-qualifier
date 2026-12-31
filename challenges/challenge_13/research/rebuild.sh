#!/bin/sh
# Offline only. Leave the live feed and holdout files untouched.
set -eu
cd "$(dirname "$0")/.."
python=${PYTHON:-../../.venv/bin/python}
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mq13plotcache"
export VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$python" -B -m unittest -v test_bot.py
"$python" -B backtest.py
for step in check audit robustness selection shuffle cutoff forward features overlay reversal incremental intraday technical newstest paired links link_search deployment holdout figures
do
    printf '\nRunning %s\n' "$step"
    "$python" -B "research/$step.py"
done
