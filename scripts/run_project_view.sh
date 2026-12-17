#!/bin/sh
# Project-side view (Daniel, 2026-12-17): given a deduplicated project, rank its candidate articles.
# Whole development set (SAMPLE=0), main setup (pi_ksucX_raw). Never touches the locked test set.
# Usage: sh scripts/run_project_view.sh          only the evaluation (after run_full_main.sh)
#        sh scripts/run_project_view.sh rerun    first reruns the main pipeline: from p06 (CSLS with r_T excluding j) when
#                                                p02 already ran with the project identity (D5), else from ent1; then the evaluation
# Logs in logs_all/.
set -e
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" SAMPLE=0
mkdir -p logs_all
D=$("$P" -c "from linkage import config as c; print(c.D)")
if [ "${1:-}" = rerun ]; then
  C="$D/entity/pid_cluster.pkl"; PU="$D/pairs_pu_all.pkl"
  if [ -f "$C" ] && [ "$C" -nt "$D/entity/members.csv.gz" ]; then
    # p02 already ran with D5; p06 can start only if p03, suc4 and p04 ran after it
    if [ "$PU" -nt "$C" ] && [ "$D/sucupira/pairs_main.pkl" -nt "$PU" ] && [ "$D/members_pu_all.csv.gz" -nt "$PU" ]; then FROM=p06; else FROM=p03; fi
  else FROM=ent1; fi
  echo "== main pipeline from $FROM"
  sh scripts/run_full_main.sh "$FROM"
fi
step() { name=$1; shift
  echo "== $name $(date '+%H:%M')"
  { "$P" -u "$@" 2>&1 && echo 0 > logs_all/.rc || echo $? > logs_all/.rc; } | tee "logs_all/$name.log"
  [ "$(cat logs_all/.rc)" = 0 ] || { echo "== FAILED at $name"; exit 1; }; }
# area feature (vocabulary-1.0 reader, folder ./area_reader or AREA_READER_DIR): optional, skipped when the reader is absent
if [ -f "${AREA_READER_DIR:-area_reader}/dicionario_cnpq.py" ]; then
  step areas robustness/area_features.py --workers "${AREA_WORKERS:-4}"
else echo "== skip areas (no reader in ${AREA_READER_DIR:-area_reader})"; fi
step project_view robustness/project_view.py --pi ksucX_raw --ablation
step rank_dedup   robustness/ranking_stability.py --pi ksucX_raw --projects cluster --B 200 --seeds 2
step rank_copy    robustness/ranking_stability.py --pi ksucX_raw --B 200 --seeds 2
echo "== done $(date '+%H:%M')"
tar czf results_project_view.tgz -C "$("$P" -c "from linkage import config as c; print(c.RES)")" project_view ranking areas \
  distribution_pu_all.csv k_capture_pu_all.csv siblings_summary_pu_all.csv 2>/dev/null || true
echo "== results packed in results_project_view.tgz (tables only, no Lattes IDs)"
