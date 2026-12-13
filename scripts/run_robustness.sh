#!/bin/sh
# Robustness module (after the main pipeline on the same SAMPLE). Each block is independent of the others.
# Usage: sh scripts/run_robustness.sh [pu|funding|ranking|all]   (default: all)
#   pu:       SI-1 by stratum, SI-2 and placebos, Elkan–Noto × SAR-EM × COP, arbiter, SI-1′, precision by version
#   funding:  FAPESP funding (Lattes + OpenAlex; fund2 uses the network and respects OpenAlex's daily limit)
#   ranking:  stability of the project ranking under the uncertainty of the link
# The comparison of text representations (TF-IDF, MiniLM, e5, abstracts) is in robustness/run_e5.sh and in the README.
set -e
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # works without pip install -e .
mkdir -p logs
step() { echo "== $*"; "$P" -u "$@" 2>&1 | tee -a "logs/$(basename "$1" .py).log"; }
B=${1:-all}

if [ "$B" = pu ] || [ "$B" = all ]; then
  step robustness/propensity_si1.py
  step robustness/sensitivity_si2.py
  step robustness/pu_estimators.py
  step robustness/known_positives_arbiter.py --tag ""
  step robustness/propensity_x.py --tag ""
  step robustness/encoder_precision.py ""
fi
if [ "$B" = funding ] || [ "$B" = all ]; then
  step robustness/fund1_extract.py
  step robustness/fund2_openalex.py
  step robustness/fund3_measure.py
  step robustness/known_positives.py
  step robustness/article_has_project.py
fi
if [ "$B" = ranking ] || [ "$B" = all ]; then
  step robustness/ranking_stability.py
fi
