"""Acesso somente leitura à base bruta do Lattes (PostgreSQL), por psql.

Dois modos (variável LATTES_PSQL_MODO):
  docker (padrão): docker exec no container LATTES_PG_CONTAINER (padrão lattes-db-local),
                   usuário LATTES_PG_USER (postgres), base LATTES_PG_DB (tarrafadb_lattes).
  direto:          psql local; a conexão vem das variáveis padrão do libpq
                   (PGHOST, PGPORT, PGUSER, PGPASSWORD ou ~/.pgpass, PGDATABASE).
Toda consulta roda em transação somente leitura (default_transaction_read_only=on).
"""
import gzip, io, os, shutil, subprocess, sys

MODO = os.environ.get("LATTES_PSQL_MODO", "docker").strip() or "docker"
CONTAINER = os.environ.get("LATTES_PG_CONTAINER", "lattes-db-local").strip() or "lattes-db-local"
USUARIO = os.environ.get("LATTES_PG_USER", "postgres").strip() or "postgres"
BASE = os.environ.get("LATTES_PG_DB", "tarrafadb_lattes").strip() or "tarrafadb_lattes"
PGOPT = "-c default_transaction_read_only=on -c statement_timeout=0"


def _cmd(variaveis=None):
    v = []
    for k, x in (variaveis or {}).items(): v += ["-v", f"{k}={x}"]
    if MODO == "docker":
        return ["docker", "exec", "-i", "-e", f"PGOPTIONS={PGOPT}", CONTAINER,
                "psql", "-U", USUARIO, "-d", BASE, "-X", "-q", "-v", "ON_ERROR_STOP=1"] + v, None
    if MODO == "direto":
        env = dict(os.environ, PGOPTIONS=PGOPT)
        return ["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1"] + v, env
    raise SystemExit(f"LATTES_PSQL_MODO inválido: {MODO!r} (use docker ou direto)")


def psql(sql, variaveis=None):
    """Executa um COPY ... TO STDOUT e devolve os bytes (CSV)."""
    cmd, env = _cmd(variaveis)
    r = subprocess.run(cmd, input=sql.encode(), capture_output=True, env=env)
    if r.returncode: sys.exit("psql falhou:\n" + r.stderr.decode()[-3000:])
    return r.stdout


def copy_df(sql, variaveis=None, **kw):
    import pandas as pd
    return pd.read_csv(io.BytesIO(psql(sql, variaveis)), **kw)


def copy_gz(sql, destino, variaveis=None):
    """COPY em fluxo direto para um .csv.gz (extrações grandes, sem carregar na memória)."""
    cmd, env = _cmd(variaveis)
    tmp = destino + ".parcial"
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        pr.stdin.write(sql.encode()); pr.stdin.close()
        shutil.copyfileobj(pr.stdout, f, 1 << 20)
        err = pr.stderr.read(); pr.wait()
    if pr.returncode: os.remove(tmp); sys.exit("psql falhou:\n" + err.decode()[-3000:])
    os.replace(tmp, destino)


def array_sql(ids):
    """Literal array['a','b',...] para filtros por currículo (IDs Lattes são só dígitos)."""
    ids = [str(x) for x in ids]
    assert all(x.isdigit() for x in ids), "ID Lattes inesperado"
    return "array[" + ",".join(f"'{x}'" for x in ids) + "]::text[]"
