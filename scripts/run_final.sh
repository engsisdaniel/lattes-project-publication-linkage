#!/bin/sh
# Single final evaluation on the locked test set (protocol §8.8). Run ONCE, after the specification is frozen and after
# run_full_main.sh (development) has finished with the frozen code.
#   1. dev:  p12 fit   (whole development set, saves $DATA_DIR/final_model.pkl; development numbers with the same code)
#   2. test: builds the test partition (PARTITION=test: data in $DATA_DIR/test, results in $RESULTS_DIR/test) with the
#            same steps as development: ent1, p02, p03, Sucupira (suc1 for the test CVs only, suc3, suc4), p04, p06, p07;
#            then p12 apply (no refit) and project_view (no ablation).
# Read-only on the databases, like the rest. Logs in logs_final/. Resume from a step: sh scripts/run_final.sh <step>
set -e
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" SAMPLE=0
mkdir -p logs_final
FROM=${1:-fit}; go=0
step() { name=$1; shift
  [ "$name" = "$FROM" ] && go=1
  [ $go = 1 ] || { echo "== skip $name"; return 0; }
  echo "== $name $(date '+%H:%M') (PARTITION=${PARTITION:-dev})"
  { "$P" -u "$@" 2>&1 && echo 0 > logs_final/.rc || echo $? > logs_final/.rc; } | tee -a "logs_final/$name.log"
  [ "$(cat logs_final/.rc)" = 0 ] || { echo "== FAILED at $name (resume with: sh scripts/run_final.sh $name)"; exit 1; }; }

step fit pipeline/p12_final.py fit
DEV_D=$("$P" -c "from linkage import config as c; print(c.DEV_D)")
export PARTITION=test
TD=$("$P" -c "from linkage import config as c; print(c.D)")
mkdir -p "$TD/sucupira"
# Sucupira projects and links carry no Lattes ID: shared with development
for f in projects links; do [ -e "$TD/sucupira/$f.csv.gz" ] || ln -s "$DEV_D/sucupira/$f.csv.gz" "$TD/sucupira/$f.csv.gz"; done
step ent1 robustness/ent1_extract.py
step p02  pipeline/p02_candidates.py
step p03  pipeline/p03_sample.py
step suc1 robustness/suc1_extract.py --only teachers productions article_dois
step suc3 robustness/suc3_match.py
step suc4 robustness/suc4_precision.py
step p04  pipeline/p04_teams.py
step p06  pipeline/p06_features.py
step p07  pipeline/p07_siblings.py
step apply pipeline/p12_final.py apply
step pview robustness/project_view.py --pi ksucX_raw
RT=$("$P" -c "from linkage import config as c; print(c.RES)")
DR=$(dirname "$RT")
tar czf results_final.tgz -C "$DR" final test/final test/project_view test/sucupira
echo "== done $(date '+%H:%M'): results packed in results_final.tgz (tables only, no Lattes IDs)"
