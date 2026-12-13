#!/bin/sh
# Main pipeline, in order. Set up .env first (see config.example.env).
# Usage: sh scripts/run_main.sh [--with-encoder]
#   --with-encoder: fine-tunes the encoder on the declared pairs (p05, GPU recommended) and also runs p06–p11 with it (tag "sup").
# Each step writes to $DATA_DIR / $RESULTS_DIR; if a step fails, fix it and run again from that step.
set -e
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # works without pip install -e .
mkdir -p logs
step() { echo "== $*"; "$P" -u "$@" 2>&1 | tee -a "logs/$(basename "$1" .py).log"; }

step pipeline/p00_extract.py
step pipeline/p01_split.py
step pipeline/p02_candidates.py
step pipeline/p03_sample.py
step pipeline/p04_teams.py
step pipeline/p06_features.py
step pipeline/p07_siblings.py
step pipeline/p08_distribution.py
step pipeline/p09_gamma_bounds.py
step pipeline/p10_si1_test.py
step pipeline/p11_bands.py

if [ "$1" = "--with-encoder" ]; then
  DATA=${DATA_DIR:-./data}
  step pipeline/p05_train_text.py
  step pipeline/p06_features.py --tag sup --model "$DATA/minilm_sup"
  step pipeline/p08_distribution.py --tag sup
  step pipeline/p09_gamma_bounds.py --tag sup
  step pipeline/p10_si1_test.py --tag sup
  step pipeline/p11_bands.py --tag sup
fi
