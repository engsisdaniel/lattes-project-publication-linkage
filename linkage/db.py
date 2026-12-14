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

Sucupira (CAPES), only on the server and only for the robustness steps robustness/suc*.py (an external arbiter, never a
feature x): placeholders __SUC_PROD__ (treated productions), __SUC_PROD_RAW__ and __SUC_PROJ_RAW__ (raw JSON of productions
and projects) and __SUC_TEACHERS__ (bridge person -> Lattes ID), from LATTES_TABLE_SUC_PRODUCTIONS, LATTES_TABLE_SUC_PROD_RAW,
LATTES_TABLE_SUC_PROJ_RAW and LATTES_TABLE_SUC_TEACHERS; the defaults are the server names. They live in the same database as
the CVs (tarrafadb_plataforma) unless LATTES_SUC_DB says otherwise.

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
SUC_DATABASE = os.environ.get("LATTES_SUC_DB", "").strip() or None   # empty: same database as the CVs
DEDUP_DATABASE = os.environ.get("LATTES_DEDUP_DB", "daniel_testes").strip() or None   # deduplicated projects (deduply_app)
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)?")


def _table(var, default):
    t = os.environ.get(var, "").strip() or default
    if t.lower() == "none": return "none"
    if not _IDENT.fullmatch(t): raise SystemExit(f"invalid table name in {var}: {t!r}")
    return t


TABLES = {"__CVS__": _table("LATTES_TABLE_CVS", "curriculos_completos"),
          "__ARTICLES__": _table("LATTES_TABLE_ARTICLES", "artigos"),
          "__FELLOWS__": _table("LATTES_TABLE_FELLOWS", "bolsistas"),
          "__SUC_PROD__": _table("LATTES_TABLE_SUC_PRODUCTIONS", "public.sucupira_producoes"),
          "__SUC_PROD_RAW__": _table("LATTES_TABLE_SUC_PROD_RAW", "bruto_sucupira.producoes_completas"),
          "__SUC_PROJ_RAW__": _table("LATTES_TABLE_SUC_PROJ_RAW", "bruto_sucupira.projetos_completos"),
          "__SUC_TEACHERS__": _table("LATTES_TABLE_SUC_TEACHERS", "public.sucupira_docentes"),
          "__DEDUP_PROJ__": _table("LATTES_TABLE_DEDUP_PROJECTS", "public.research_projects")}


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


def copy_gz(sql, dest, variables=None, database=None):
    """Stream a COPY straight into a .csv.gz (large extractions, without loading them in memory)."""
    cmd, env = _cmd(variables, database)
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


def array_sql_int(ids):
    """Literal array[1,2,...]::bigint[] for filters by numeric keys (Sucupira ids)."""
    ids = [str(int(x)) for x in ids]
    return "array[" + ",".join(ids) + "]::bigint[]"


def copy_filtered(sql, dest, keep, variables=None, database=None):
    """Stream a COPY into a .csv.gz, passing every row through keep(row: dict) -> dict | None before it is written.

    Used when the filter cannot go into the SQL (e.g. dropping the locked test set from a whole-table extraction: the list
    of IDs is too large for the statement). Rows that keep() rejects, or the parts of a row it removes, never reach the disk.
    Returns (rows read, rows written).
    """
    import csv
    csv.field_size_limit(1 << 30)
    cmd, env = _cmd(variables, database)
    tmp = dest + ".partial"; n_in = n_out = 0
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    pr.stdin.write(resolve(sql).encode()); pr.stdin.close()
    try:
        with gzip.open(tmp, "wt", compresslevel=1, newline="") as f:
            rd = csv.DictReader(io.TextIOWrapper(pr.stdout, encoding="utf-8", newline=""))
            wr = None
            for row in rd:
                n_in += 1
                r = keep(row)
                if r is None: continue
                if wr is None:
                    wr = csv.DictWriter(f, fieldnames=list(r.keys())); wr.writeheader()
                wr.writerow(r); n_out += 1
            if wr is None and rd.fieldnames: csv.writer(f).writerow(rd.fieldnames)
        err = pr.stderr.read(); pr.wait()
    except BaseException:
        pr.kill(); pr.wait()
        if os.path.exists(tmp): os.remove(tmp)
        raise
    if pr.returncode: os.remove(tmp); sys.exit("psql failed:\n" + err.decode()[-3000:])
    os.replace(tmp, dest)
    return n_in, n_out


def pg_array(s):
    """Parse a PostgreSQL text[] in CSV form ('{a,b,"c d"}') into a list of strings (Lattes IDs: digits only)."""
    s = (s or "").strip()
    if len(s) < 2 or s in ("{}", ""): return []
    return [x.strip().strip('"') for x in s[1:-1].split(",") if x.strip() and x.strip().upper() != "NULL"]
