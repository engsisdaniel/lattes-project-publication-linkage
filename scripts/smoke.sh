#!/bin/sh
# Smoke test: the whole main pipeline on a small sample, in separate folders (does not touch the real data).
# Prerequisite: the four p00 CSVs already extracted in $DATA_DIR (they are symlinked) or access to the database.
# Usage: sh scripts/smoke.sh [N=60]
set -e
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # works without pip install -e .
N=${1:-60}
ORIG=${DATA_DIR:-./data}
F=${SMOKE_DIR:-./smoke}
mkdir -p "$F/data" "$F/split" "$F/results"
for f in cvs articles declarations projects; do
  [ -e "$ORIG/$f.csv.gz" ] && ln -sf "$(cd "$ORIG" && pwd)/$f.csv.gz" "$F/data/"
done
cp split/split_metadata.json split/leakage.json "$F/split/"
export DATA_DIR="$F/data" SPLIT_DIR="$F/split" RESULTS_DIR="$F/results" SAMPLE=$N
for s in p00_extract p01_split p02_candidates p03_sample p04_teams p06_features p07_siblings p08_distribution p09_gamma_bounds p10_si1_test; do
  echo "== $s"
  if ! "$P" -u pipeline/$s.py; then
    if [ $s = p07_siblings ]; then echo "(p07 has no capture-recapture data on such a small sample: expected; p08 skips the cr scenario)"
    else echo "FAILED at $s"; exit 1; fi
  fi
done
"$P" -u pipeline/p11_bands.py --B 20
echo "smoke ok: results in $F/results"
