"""Read-only access to the raw Lattes database (PostgreSQL), through psql.

Two modes (variable LATTES_PSQL_MODE):
  docker (default): docker exec into container LATTES_PG_CONTAINER (default lattes-db-local),
                    user LATTES_PG_USER (postgres), database LATTES_PG_DB (tarrafadb_lattes).
  direct:           local psql; the connection comes from the standard libpq variables
                    (PGHOST, PGPORT, PGUSER, PGPASSWORD or ~/.pgpass, PGDATABASE).
Every query runs in a read-only transaction (default_transaction_read_only=on).

Table names (schema-qualified if needed) come from LATTES_TABLE_CVS, LATTES_TABLE_ARTICLES and LATTES_TABLE_FELLOWS;
the SQL uses the placeholders __CVS__, __ARTICLES__ and __FELLOWS__, replaced here before sending.
Docker defaults: curriculos_completos, artigos, bolsistas. Server: bruto_lattes.curriculos_completos, public.artigos.
The PQ fellows table may live in another database (LATTES_PQ_DB, e.g. produtividade_cnpq on the server); it is read
through a second, equally read-only, connection. LATTES_TABLE_FELLOWS=none disables it.

Safety: the databases are in production. Besides the read-only session, resolve() refuses any statement that is not a
single COPY (SELECT ...) TO STDOUT, so no script can create, insert, update or make temporary tables there. Every
intermediate result is written to local files ($DATA_DIR). The database user should have SELECT permission only.
"""
import gzip, io, os, re, shutil, subprocess, sys

MODE = os.environ.get("LATTES_PSQL_MODE", "docker").strip() or "docker"
CONTAINER = os.environ.get("LATTES_PG_CONTAINER", "lattes-db-local").strip() or "lattes-db-local"
USER = os.environ.get("LATTES_PG_USER", "postgres").strip() or "postgres"
DATABASE = os.environ.get("LATTES_PG_DB", "tarrafadb_lattes").strip() or "tarrafadb_lattes"
PQ_DATABASE = os.environ.get("LATTES_PQ_DB", "").strip()   # empty: same database as the CVs
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?")


def _table(var, default):
    t = os.environ.get(var, "").strip() or default
    if t.lower() == "none": return "none"
    if not _IDENT.fullmatch(t): raise SystemExit(f"invalid table name in {var}: {t!r}")
    return t


TABLES = {"__CVS__": _table("LATTES_TABLE_CVS", "curriculos_completos"),
          "__ARTICLES__": _table("LATTES_TABLE_ARTICLES", "artigos"),
          "__FELLOWS__": _table("LATTES_TABLE_FELLOWS", "bolsistas")}


_READ_ONLY = re.compile(r"^\s*copy\s*\(\s*(select|with)\b.*\)\s*to\s+stdout\b[^;]*;?\s*$", re.I | re.S)
_WRITE = re.compile(r"\b(insert|update|delete|create|drop|alter|truncate|grant|revoke|vacuum|cluster|reindex|comment|lock|call|do)\b\s", re.I)


def resolve(sql):
    """Replace the table placeholders with the configured names and check that the statement only reads."""
    for k, v in TABLES.items(): sql = sql.replace(k, v)
    body = "\n".join(l for l in sql.splitlines() if not l.lstrip().startswith("--"))
    if not _READ_ONLY.match(body) or _WRITE.search(re.sub(r"'[^']*'", "''", body)):
        raise SystemExit("refused: only a single COPY (SELECT ...) TO STDOUT is sent to the database")
    return sql


PGOPT = "-c default_transaction_read_only=on -c statement_timeout=0"


def _cmd(variables=None, database=None):
    v = []
    for k, x in (variables or {}).items(): v += ["-v", f"{k}={x}"]
    if MODE == "docker":
        return ["docker", "exec", "-i", "-e", f"PGOPTIONS={PGOPT}", CONTAINER,
                "psql", "-U", USER, "-d", database or DATABASE, "-X", "-q", "-v", "ON_ERROR_STOP=1"] + v, None
    if MODE == "direct":
        env = dict(os.environ, PGOPTIONS=PGOPT)
        return ["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1"] + (["-d", database] if database else []) + v, env
    raise SystemExit(f"invalid LATTES_PSQL_MODE: {MODE!r} (use docker or direct)")


def psql(sql, variables=None, database=None):
    """Run a COPY ... TO STDOUT and return the bytes (CSV). database: another database on the same server (e.g. PQ_DATABASE)."""
    cmd, env = _cmd(variables, database)
    r = subprocess.run(cmd, input=resolve(sql).encode(), capture_output=True, env=env)
    if r.returncode: sys.exit("psql failed:\n" + r.stderr.decode()[-3000:])
    return r.stdout


def copy_df(sql, variables=None, database=None, **kw):
    import pandas as pd
    return pd.read_csv(io.BytesIO(psql(sql, variables, database)), **kw)


def copy_gz(sql, dest, variables=None):
    """Stream a COPY straight into a .csv.gz (large extractions, without loading them in memory)."""
    cmd, env = _cmd(variables)
    tmp = dest + ".partial"
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        pr.stdin.write(resolve(sql).encode()); pr.stdin.close()
        shutil.copyfileobj(pr.stdout, f, 1 << 20)
        err = pr.stderr.read(); pr.wait()
    if pr.returncode: os.remove(tmp); sys.exit("psql failed:\n" + err.decode()[-3000:])
    os.replace(tmp, dest)


def array_sql(ids):
    """Literal array['a','b',...] for per-CV filters (Lattes IDs are digits only)."""
    ids = [str(x) for x in ids]
    assert all(x.isdigit() for x in ids), "unexpected Lattes ID"
    return "array[" + ",".join(f"'{x}'" for x in ids) + "]::text[]"
