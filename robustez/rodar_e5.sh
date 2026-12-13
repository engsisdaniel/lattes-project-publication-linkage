#!/bin/sh
# Robustez da representação do texto: codificador de texto longo (multilingual-e5-small, 512 tokens) e resumos do OpenAlex
# em 500 pesquisadores contidos na amostra de 2.000 (amostra selecionada pela declaração; só ranking).
# Pré-requisitos: pipeline até p02; robustez/texto_ranking.py --repr emb --amostra 2000; robustez/resumos_openalex.py pares_emb_am2000;
# BASE_EQUIPES=emb_am2000 com p04 rodado para pares_emb_am2000 (python pipeline/p04_equipes.py pares_emb_am2000).
# No CPU do Mac, cerca de 7 h; em GPU, bem menos. Os vetores ficam em cache: se parar, rode de novo.
set -e
export PYTHONWARNINGS=ignore
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
# 1. Referência MiniLM só com título na mesma amostra de 500
"$P" -u robustez/texto_ranking.py --repr emb --amostra 500
"$P" -u robustez/texto_modelo.py emb_am500
# 2. e5 com título; projetos com até 512 tokens
"$P" -u robustez/texto_ranking.py --repr emb --amostra 500 --modelo intfloat/multilingual-e5-small --tag e5 --maxlen 512 --prefixo "query: "
"$P" -u robustez/texto_modelo.py e5_am500
# 3. e5 com título + resumo (a etapa longa)
"$P" -u robustez/texto_ranking.py --repr emb --amostra 500 --resumos --modelo intfloat/multilingual-e5-small --tag e5 --maxlen 512 --prefixo "query: "
"$P" -u robustez/texto_modelo.py e5res_am500
COMBINAR=1 "$P" -u robustez/texto_modelo.py e5res_am500
# 4. Comparações pareadas
"$P" -u robustez/resumos_ganho.py e5_am500 emb_am500       # efeito do codificador (só título)
"$P" -u robustez/resumos_ganho.py e5comb_am500 e5_am500    # ganho do resumo como evidência adicional
"$P" -u robustez/resumos_ganho.py e5res_am500 e5_am500     # ganho do resumo por substituição
