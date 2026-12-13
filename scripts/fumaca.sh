#!/bin/sh
# Teste de fumaça: pipeline principal inteiro numa amostra pequena, em pastas separadas (não toca nos dados reais).
# Pré-requisito: os quatro CSVs de p00 já extraídos em $DATA_DIR (são ligados por link simbólico) ou acesso à base.
# Uso: sh scripts/fumaca.sh [N=60]
set -e
P=${PYTHON:-python}
cd "$(dirname "$0")/.."
N=${1:-60}
ORIG=${DATA_DIR:-./dados}
F=${FUMACA_DIR:-./fumaca}
mkdir -p "$F/dados" "$F/split" "$F/resultados"
for f in curriculos artigos declaracoes projetos; do
  [ -e "$ORIG/$f.csv.gz" ] && ln -sf "$(cd "$ORIG" && pwd)/$f.csv.gz" "$F/dados/"
done
cp split/divisao_metadados.json split/vazamento.json "$F/split/"
export DATA_DIR="$F/dados" SPLIT_DIR="$F/split" RESULTADOS_DIR="$F/resultados" AMOSTRA=$N
for s in p00_extrair p01_divisao p02_candidatos p03_amostra p04_equipes p06_features p07_irmas p08_distribuicao p09_limites_gamma p10_teste_si1; do
  echo "== $s"
  if ! "$P" -u pipeline/$s.py; then
    if [ $s = p07_irmas ]; then echo "(p07 sem dados de captura e recaptura numa amostra tão pequena: esperado; p08 pula o cenário cr)"
    else echo "FALHOU em $s"; exit 1; fi
  fi
done
"$P" -u pipeline/p11_faixas.py --B 20
echo "fumaça ok: resultados em $F/resultados"
