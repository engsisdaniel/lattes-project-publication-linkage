#!/bin/sh
# Robustness of the text representation: long-text encoder (multilingual-e5-small, 512 tokens) and OpenAlex abstracts
# on 500 researchers contained in the 2,000 sample (sample selected by declaration; ranking only).
# Prerequisites: pipeline up to p02; robustness/text_ranking.py --repr emb --sample 2000; robustness/abstracts_openalex.py pairs_emb_s2000;
# BASE_TEAMS=emb_s2000 with p04 run for pairs_emb_s2000 (python pipeline/p04_teams.py pairs_emb_s2000).
# On the Mac CPU, about 7 h; on a GPU, much less. The vectors are cached: if it stops, run it again.
set -e
export PYTHONWARNINGS=ignore
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"   # works without pip install -e .
# 0. Abstracts of the 500 sample (the 500 researchers are contained in the 2,000 sample: reuse its file)
[ -f "${DATA_DIR:-data}/abstracts_emb_s500.pkl" ] || cp "${DATA_DIR:-data}/abstracts_emb_s2000.pkl" "${DATA_DIR:-data}/abstracts_emb_s500.pkl"
# 1. MiniLM reference, title only, on the same 500 sample
"$P" -u robustness/text_ranking.py --repr emb --sample 500
"$P" -u robustness/text_model.py emb_s500
# 2. e5 with title; projects with up to 512 tokens
"$P" -u robustness/text_ranking.py --repr emb --sample 500 --model intfloat/multilingual-e5-small --tag e5 --maxlen 512 --prefix "query: "
"$P" -u robustness/text_model.py e5_s500
# 3. e5 with title + abstract (the long step)
"$P" -u robustness/text_ranking.py --repr emb --sample 500 --abstracts --model intfloat/multilingual-e5-small --tag e5 --maxlen 512 --prefix "query: "
"$P" -u robustness/text_model.py e5res_s500
COMBINE=1 "$P" -u robustness/text_model.py e5res_s500
# 4. Paired comparisons
"$P" -u robustness/abstracts_gain.py e5_s500 emb_s500       # effect of the encoder (title only)
"$P" -u robustness/abstracts_gain.py e5comb_s500 e5_s500    # gain from the abstract as additional evidence
"$P" -u robustness/abstracts_gain.py e5res_s500 e5_s500     # gain from the abstract by replacement
