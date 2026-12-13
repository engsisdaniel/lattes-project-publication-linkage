#!/bin/sh
# Pipeline principal, na ordem. Configure antes o .env (ver config.example.env).
# Uso: sh scripts/rodar_principal.sh [--com-codificador]
#   --com-codificador: treina o codificador nos pares declarados (p05, GPU recomendada) e roda p06–p11 também com ele (tag "sup").
# Cada passo grava em $DATA_DIR / $RESULTADOS_DIR; se um passo falhar, corrija e rode de novo a partir dele.
set -e
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
mkdir -p logs
passo() { echo "== $*"; "$P" -u "$@" 2>&1 | tee -a "logs/$(basename "$1" .py).log"; }

passo pipeline/p00_extrair.py
passo pipeline/p01_divisao.py
passo pipeline/p02_candidatos.py
passo pipeline/p03_amostra.py
passo pipeline/p04_equipes.py
passo pipeline/p06_features.py
passo pipeline/p07_irmas.py
passo pipeline/p08_distribuicao.py
passo pipeline/p09_limites_gamma.py
passo pipeline/p10_teste_si1.py
passo pipeline/p11_faixas.py

if [ "$1" = "--com-codificador" ]; then
  DADOS=${DATA_DIR:-./dados}
  passo pipeline/p05_treina_texto.py
  passo pipeline/p06_features.py --tag sup --modelo "$DADOS/minilm_sup"
  passo pipeline/p08_distribuicao.py --tag sup
  passo pipeline/p09_limites_gamma.py --tag sup
  passo pipeline/p10_teste_si1.py --tag sup
  passo pipeline/p11_faixas.py --tag sup
fi
