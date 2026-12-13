"""p00: extrai da base bruta (somente leitura) para $DATA_DIR os quatro CSVs comprimidos do pipeline.

  curriculos.csv.gz   todos os currículos (unidade de sorteio do teste travado, D4)
  artigos.csv.gz      artigos com título e IDs dos coautores
  declaracoes.csv.gz  itens declarados do tipo artigo em projetos de pesquisa (o rótulo parcial s)
  projetos.csv.gz     cópias de projeto de pesquisa, com texto e equipe

Uso: python pipeline/p00_extrair.py [--so curriculos artigos ...] [--refaz]
Na base completa leva de dezenas de minutos a algumas horas (consultas jsonpath sobre ~650 mil currículos).
"""
import argparse, os, time
from vinculo import config as cfg, db

ap = argparse.ArgumentParser()
ap.add_argument("--so", nargs="*", default=["curriculos", "artigos", "declaracoes", "projetos"])
ap.add_argument("--refaz", action="store_true", help="extrai de novo mesmo se o arquivo já existe")
a = ap.parse_args()
SQL = cfg.RAIZ / "sql"
for nome in a.so:
    dest = f"{cfg.D}/{nome}.csv.gz"
    if os.path.exists(dest) and not a.refaz:
        print(f"{nome}: já existe ({dest}); use --refaz para extrair de novo", flush=True); continue
    t0 = time.time(); print(f"extraindo {nome} ...", flush=True)
    db.copy_gz((SQL / f"{nome}.sql").read_text(), dest)
    print(f"{nome}: {os.path.getsize(dest) / 1e6:.0f} MB em {time.time() - t0:.0f}s", flush=True)
