"""Read-only access to the raw Lattes database (PostgreSQL), through psql.

Two modes (variable LATTES_PSQL_MODE):
  docker (default): docker exec into container LATTES_PG_CONTAINER (default lattes-db-local),
                    user LATTES_PG_USER (postgres), database LATTES_PG_DB (tarrafadb_lattes).
  direct:           local psql; the connection comes from the standard libpq variables
                    (PGHOST, PGPORT, PGUSER, PGPASSWORD or ~/.pgpass, PGDATABASE).
Every query runs in a read-only transaction (default_transaction_read_only=on).
"""
import gzip, io, os, shutil, subprocess, sys

MODE = os.environ.get("LATTES_PSQL_MODE", "docker").strip() or "docker"
CONTAINER = os.environ.get("LATTES_PG_CONTAINER", "lattes-db-local").strip() or "lattes-db-local"
USER = os.environ.get("LATTES_PG_USER", "postgres").strip() or "postgres"
DATABASE = os.environ.get("LATTES_PG_DB", "tarrafadb_lattes").strip() or "tarrafadb_lattes"
PGOPT = "-c default_transaction_read_only=on -c statement_timeout=0"


def _cmd(variables=None):
    v = []
    for k, x in (variables or {}).items(): v += ["-v", f"{k}={x}"]
    if MODE == "docker":
        return ["docker", "exec", "-i", "-e", f"PGOPTIONS={PGOPT}", CONTAINER,
                "psql", "-U", USER, "-d", DATABASE, "-X", "-q", "-v", "ON_ERROR_STOP=1"] + v, None
    if MODE == "direct":
        env = dict(os.environ, PGOPTIONS=PGOPT)
        return ["psql", "-X", "-q", "-v", "ON_ERROR_STOP=1"] + v, env
    raise SystemExit(f"invalid LATTES_PSQL_MODE: {MODE!r} (use docker or direct)")


def psql(sql, variables=None):
    """Run a COPY ... TO STDOUT and return the bytes (CSV)."""
    cmd, env = _cmd(variables)
    r = subprocess.run(cmd, input=sql.encode(), capture_output=True, env=env)
    if r.returncode: sys.exit("psql failed:\n" + r.stderr.decode()[-3000:])
    return r.stdout


def copy_df(sql, variables=None, **kw):
    import pandas as pd
    return pd.read_csv(io.BytesIO(psql(sql, variables)), **kw)


def copy_gz(sql, dest, variables=None):
    """Stream a COPY straight into a .csv.gz (large extractions, without loading them in memory)."""
    cmd, env = _cmd(variables)
    tmp = dest + ".partial"
    with gzip.open(tmp, "wb", compresslevel=1) as f:
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        pr.stdin.write(sql.encode()); pr.stdin.close()
        shutil.copyfileobj(pr.stdout, f, 1 << 20)
        err = pr.stderr.read(); pr.wait()
    if pr.returncode: os.remove(tmp); sys.exit("psql failed:\n" + err.decode()[-3000:])
    os.replace(tmp, dest)


def array_sql(ids):
    """Literal array['a','b',...] for per-CV filters (Lattes IDs are digits only)."""
    ids = [str(x) for x in ids]
    assert all(x.isdigit() for x in ids), "unexpected Lattes ID"
    return "array[" + ",".join(f"'{x}'" for x in ids) + "]::text[]"
