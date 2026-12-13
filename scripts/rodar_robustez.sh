#!/bin/sh
# Módulo de robustez (depois do pipeline principal na mesma AMOSTRA). Cada bloco é independente dos outros.
# Uso: sh scripts/rodar_robustez.sh [pu|fin|ranking|tudo]   (padrão: tudo)
#   pu:      SI-1 por estrato, SI-2 e placebos, Elkan–Noto × SAR-EM × COP, árbitro, SI-1′, precisão por versão
#   fin:     financiamento FAPESP (Lattes + OpenAlex; fin2 usa a rede e respeita o limite diário do OpenAlex)
#   ranking: estabilidade do ranking de projetos sob a incerteza do vínculo
# A comparação de representações de texto (TF-IDF, MiniLM, e5, resumos) está em robustez/rodar_e5.sh e no README.
set -e
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
mkdir -p logs
passo() { echo "== $*"; "$P" -u "$@" 2>&1 | tee -a "logs/$(basename "$1" .py).log"; }
B=${1:-tudo}

if [ "$B" = pu ] || [ "$B" = tudo ]; then
  passo robustez/propensao_si1.py
  passo robustez/sensibilidade_si2.py
  passo robustez/estimadores_pu.py
  passo robustez/arbitro_positivos.py --tag ""
  passo robustez/propensao_x.py --tag ""
  passo robustez/precisao_codificador.py ""
fi
if [ "$B" = fin ] || [ "$B" = tudo ]; then
  passo robustez/fin1_extrai.py
  passo robustez/fin2_openalex.py
  passo robustez/fin3_mede.py
  passo robustez/positivos_sabidos.py
  passo robustez/artigo_tem_projeto.py
fi
if [ "$B" = ranking ] || [ "$B" = tudo ]; then
  passo robustez/ranking_estabilidade.py
fi
