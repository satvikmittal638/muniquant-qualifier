#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD"
python_bin=../../.venv/bin/python
for module in deep_check feature_lab intraday_lab validation hourly_sizing check_refusal
do
    case "$module" in
        deep_check) log=deep ;;
        feature_lab) log=feature ;;
        intraday_lab) log=intraday ;;
        hourly_sizing) log=sizing ;;
        check_refusal) log=refusal ;;
        *) log=$module ;;
    esac
    echo "Running $module"
    "$python_bin" "research/$module.py" > "research/${log}_results.txt"
done
"$python_bin" research/charts.py
"$python_bin" research/explorer.py
"$python_bin" -m unittest -v
