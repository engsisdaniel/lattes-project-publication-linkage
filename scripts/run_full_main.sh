#!/bin/sh
# Whole development set (SAMPLE=0) with the main setup decided on 2026-12-14:
#   k from Sucupira by period (suc5_k, cross-half), classifier and recalibration with the Sucupira hp positives
#   (p08 --ext-pos sucupira_hp --ext-train, cross-fitted), Gamma bounds 1.5 (main) and 2 (conservative; suc6_gamma on s2000).
# Robustness kept in the same run: k from siblings (cr) and the versions without Sucupira (cal).
# Requires p00-p02 and the Sucupira stages suc1-suc4 (they do not depend on SAMPLE). Logs in logs_all/.
# Usage: sh scripts/run_full_main.sh [first_step]   (e.g. "p08" to resume from p08)
set -e
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" SAMPLE=0
mkdir -p logs_all
FROM=${1:-p03}; go=0
step() { name=$1; shift
  [ "$name" = "$FROM" ] && go=1
  [ $go = 1 ] || { echo "== skip $name"; return 0; }
  echo "== $name $(date '+%H:%M')"; "$P" -u "$@" 2>&1 | tee -a "logs_all/$name.log"; }

step p03  pipeline/p03_sample.py
step p04  pipeline/p04_teams.py
step p06  pipeline/p06_features.py
step p07  pipeline/p07_siblings.py
step suc5 robustness/suc5_k.py
step p08  pipeline/p08_distribution.py --k suc suc_lo suc_hi cr --ext-pos sucupira_hp --ext-train
step kp   robustness/known_positives.py --pi pi_ksucX_calx
step kpr  robustness/known_positives.py --pi pi_ksucX_raw
step kp0  robustness/known_positives.py --pi pi_ksuc_cal
step p09  pipeline/p09_gamma_bounds.py --k-source suc --ext-train --gammas 1.25 1.5 2.0
step p10  pipeline/p10_si1_test.py
step p10s pipeline/p10_si1_test.py --source sucupira_hp
step p11  pipeline/p11_bands.py --pi pi_ksucX_calx --k 0.45
echo "== done $(date '+%H:%M')"
