"""Configuração única do projeto, lida de variáveis de ambiente (e de um arquivo .env na raiz, se existir).

Variáveis (todas opcionais; ver config.example.env):
  DATA_DIR        pasta dos dados extraídos e intermediários (padrão: ./dados). Contém IDs Lattes: nunca vai para o git.
  RESULTADOS_DIR  pasta das tabelas de resultado (padrão: ./resultados)
  SPLIT_DIR       pasta do conjunto de teste travado (padrão: ./split)
  AMOSTRA         número de pesquisadores da amostra PU (padrão 2000; 0 = todos os pesquisadores do desenvolvimento)
  DISPOSITIVO     auto | cpu | cuda | mps (codificadores de texto; auto = cuda se houver)
  NUCLEOS         threads do DuckDB (padrão 8)
  Banco: ver vinculo/db.py (LATTES_PSQL_MODO, LATTES_PG_CONTAINER, PGHOST, ...)
  OPENALEX_API_KEY, CROSSREF_MAILTO: só nos passos de robustez que consultam APIs externas.
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def _carrega_env(arq=RAIZ / ".env"):
    """Lê KEY=VALOR de .env sem sobrescrever o que já está no ambiente."""
    if not arq.exists(): return
    for linha in arq.read_text().splitlines():
        linha = linha.strip()
        if not linha or linha.startswith("#") or "=" not in linha: continue
        k, v = linha.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))


_carrega_env()


def _env(nome, padrao):
    v = os.environ.get(nome, "")
    return v if v.strip() else padrao


DATA_DIR = Path(_env("DATA_DIR", RAIZ / "dados")).expanduser().resolve()
RESULTADOS = Path(_env("RESULTADOS_DIR", RAIZ / "resultados")).expanduser().resolve()
SPLIT_DIR = Path(_env("SPLIT_DIR", RAIZ / "split")).expanduser().resolve()
AMOSTRA = int(_env("AMOSTRA", "2000"))
NUCLEOS = int(_env("NUCLEOS", "8"))

# Sementes do protocolo. NÃO mudar: a do teste travado define quem fica fora de todo ajuste (D4).
SEMENTE_DIVISAO = "vinculo-piloto-2026-12-08"
SEMENTE_PU = "vinculo-piloto-2026-12-08:pu"
SEED = 20261212                       # bootstrap, dobras, simulações
SEED_RANKING = 20261208               # passos de representação de texto (piloto de 08/12/2026)
D1, D2, FIM_AUSENTE = 1, 3, 2026       # bloqueio temporal [t_ini - D1, t_fim + D2]; fim ausente = 2026 (imputado)
MODELO_TEXTO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

D = str(DATA_DIR)                     # atalho usado nos scripts
RES = str(RESULTADOS)
SPLIT = str(SPLIT_DIR)


def rotulo(n=None):
    """Sufixo dos arquivos da amostra PU: 'am2000' ou 'todos' (AMOSTRA=0)."""
    n = AMOSTRA if n is None else n
    return f"am{n}" if n else "todos"


def arq_teste():
    return f"{SPLIT}/teste_pesquisadores.csv"


def teste_ids():
    """Currículos do teste travado (gerados por pipeline/p01_divisao.py). Nunca usar em ajuste ou piloto."""
    import pandas as pd
    a = arq_teste()
    if not os.path.exists(a):
        raise SystemExit(f"falta {a}: rode antes  python pipeline/p01_divisao.py")
    return set(pd.read_csv(a, dtype=str).lattes)


def dispositivo():
    d = _env("DISPOSITIVO", "auto")
    if d != "auto": return d
    try:
        import torch
        if torch.cuda.is_available(): return "cuda"
    except ImportError:
        pass
    return "cpu"


def resultados(*sub):
    """Cria e devolve a pasta de resultados (ou uma subpasta)."""
    p = RESULTADOS.joinpath(*sub); p.mkdir(parents=True, exist_ok=True); return str(p)


def duckdb_con(read_only=True):
    """Conexão ao banco intermediário do pipeline ($DATA_DIR/piloto.duckdb)."""
    import duckdb
    con = duckdb.connect(f"{D}/piloto.duckdb", read_only=read_only)
    con.execute(f"pragma threads={NUCLEOS}")
    return con


DATA_DIR.mkdir(parents=True, exist_ok=True)
