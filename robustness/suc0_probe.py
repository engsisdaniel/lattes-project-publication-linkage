"""suc0_probe: cheap checks of the Sucupira (CAPES) tables before any extraction (plan stage 1).

Sucupira is evaluated as an external source of known positives (production -> project link declared by the graduate program,
field idProjetoPesquisa). It is an arbiter only: never a feature x, never in the blocking. Server only (tarrafadb_plataforma).
Read-only: every query is a COPY (SELECT ...) TO STDOUT through linkage/db.py. Nothing written here contains a Lattes ID:
only aggregates, Sucupira production ids and titles.

  P0 the four tables exist (fails early on lattes-db-local)
  P1 subtypes inside BIBLIOGRAFICA: count and share with a project, raw and treated tables (pending item 2)
  P2 key check: treated (id_producao, ano_base) = raw (id, ano)? title agreement, id <> idProducao, and authors:
     docentes in the raw JSON vs cardinality(autores_lattes) in the treated table (pending item 7)
  P3 bridge id_pessoa -> lattes: is it one to one? (aggregates only)
  P4 idProjetoPesquisa without a project in the raw projects table, by program and base year (pending item 5):
     coverage gap (whole program-years missing) or scattered junk?
Block samples (TABLESAMPLE SYSTEM ... REPEATABLE) cluster by program and year: shares are approximate.

Outputs: results/sucupira/probe_*.csv and a summary on the terminal.
Usage: python robustness/suc0_probe.py [--pct 0.5]
"""
from linkage import config as cfg, db
import argparse, difflib, io
import numpy as np, pandas as pd
from linkage.funding_common import norm

ap = argparse.ArgumentParser(); ap.add_argument("--pct", type=float, default=0.5, help="TABLESAMPLE percentage of the raw productions")
ap.add_argument("--seed", type=int, default=cfg.SEED % 100000)
a = ap.parse_args()
R = cfg.results("sucupira"); DB = db.SUC_DATABASE
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
def q(sql): return db.copy_df(sql, database=DB, dtype=str, keep_default_na=False)
def show(name, df): df.to_csv(f"{R}/probe_{name}.csv", index=False); print(f"\n=== {name}\n{df.to_string(index=False)}", flush=True)
SAMPLE = f"TABLESAMPLE SYSTEM ({a.pct}) REPEATABLE ({a.seed})"

# ---------------- P0 tables exist ----------------
t = q("""COPY (select to_regclass('__SUC_PROD__')::text as prod, to_regclass('__SUC_PROD_RAW__')::text as prod_raw,
  to_regclass('__SUC_PROJ_RAW__')::text as proj_raw, to_regclass('__SUC_TEACHERS__')::text as teachers) TO STDOUT WITH CSV HEADER""")
missing = [c for c in t.columns if not t[c].iloc[0]]
if missing:
    raise SystemExit(f"Sucupira tables not found in this database ({missing}): run on the server (tarrafadb_plataforma), "
                     "or set LATTES_TABLE_SUC_* / LATTES_SUC_DB")
print("tables:", t.iloc[0].to_dict(), flush=True)

# ---------------- P1 subtypes ----------------
raw = q(f"""COPY (select b.dados->>'nomeSubTipoProducao' as subtype, count(*) as n,
  count(*) filter (where b.dados->>'idProjetoPesquisa' is not null) as with_project, count(distinct (b.dados->>'idPrograma')) as programs
 from __SUC_PROD_RAW__ b {SAMPLE} where b.dados->>'nomeTipoProducao' = 'BIBLIOGRÁFICA' group by 1) TO STDOUT WITH CSV HEADER""")
for c in ("n", "with_project", "programs"): raw[c] = raw[c].astype(int)
raw["share_with_project"] = (raw.with_project / raw.n).round(3)
show("subtypes_raw", raw.sort_values("n", ascending=False))
tr = q(f"""COPY (select tipo, subtipo, count(*) as n from __SUC_PROD__ {SAMPLE} where tipo = 'BIBLIOGRÁFICA' group by 1, 2)
 TO STDOUT WITH CSV HEADER""")
tr["n"] = tr.n.astype(int); show("subtypes_treated", tr.sort_values("n", ascending=False))

# ---------------- P2 keys and authors ----------------
k = q(f"""COPY (select s.id_producao, s.ano_base, s.subtipo, s.titulo, b.id is not null as found,
  b.dados->>'idProducao' as id_producao_json, b.dados->>'nomeProducao' as title_raw, b.dados->>'nomeSubTipoProducao' as subtype_raw,
  b.dados->>'idProjetoPesquisa' as id_project,
  coalesce(cardinality(s.autores_lattes), 0) as n_lattes,
  case when jsonb_typeof(b.dados->'autores') = 'array' then jsonb_array_length(b.dados->'autores') end as n_authors_raw,
  case when jsonb_typeof(b.dados->'autores') = 'array' then
    (select count(*) from jsonb_array_elements(b.dados->'autores') x where x->>'tipoVinculo' = 'Docente') end as n_docentes_raw,
  case when jsonb_typeof(b.dados->'autores') = 'array' then
    (select count(*) from jsonb_array_elements(b.dados->'autores') x where x->>'tipoVinculo' = 'Discente') end as n_discentes_raw
 from __SUC_PROD__ s {SAMPLE}
 left join __SUC_PROD_RAW__ b on b.id = s.id_producao::bigint and b.ano = s.ano_base::int
 where s.tipo = 'BIBLIOGRÁFICA') TO STDOUT WITH CSV HEADER""")
k["found"] = k.found == "t"
kf = k[k.found].copy()
kf["sim"] = [difflib.SequenceMatcher(None, norm(x), norm(y)).ratio() for x, y in zip(kf.titulo, kf.title_raw)]
for c in ("n_lattes", "n_authors_raw", "n_docentes_raw", "n_discentes_raw"): kf[c] = pd.to_numeric(kf[c], errors="coerce")
show("keys", pd.DataFrame([{
    "treated rows sampled": len(k), "found in raw by (id, ano)": int(k.found.sum()), "share found": round(k.found.mean(), 4),
    "title sim >= 0.9": round((kf.sim >= 0.9).mean(), 4), "title sim < 0.5": round((kf.sim < 0.5).mean(), 4),
    "id <> idProducao": round((kf.id_producao != kf.id_producao_json).mean(), 4),
    "title sim >= 0.9 when id <> idProducao": round((kf.sim[kf.id_producao != kf.id_producao_json] >= 0.9).mean(), 4),
    "subtype treated = raw": round((kf.subtipo.str.upper() == kf.subtype_raw.str.upper()).mean(), 4),
    "with project (raw)": round((kf.id_project != "").mean(), 4)}]).T.reset_index().rename(columns={"index": "check", 0: "value"}))
au = kf.dropna(subset=["n_docentes_raw"])
show("authors", pd.DataFrame([{
    "rows": len(au), "mean authors (raw)": au.n_authors_raw.mean(), "mean docentes (raw)": au.n_docentes_raw.mean(),
    "mean discentes (raw)": au.n_discentes_raw.mean(), "mean autores_lattes (treated)": au.n_lattes.mean(),
    "autores_lattes <= docentes": (au.n_lattes <= au.n_docentes_raw).mean(),
    "autores_lattes > docentes (discentes or others included)": (au.n_lattes > au.n_docentes_raw).mean(),
    "no Lattes ID at all": (au.n_lattes == 0).mean()}]).T.round(4).reset_index().rename(columns={"index": "check", 0: "value"}))
bad = kf[kf.sim < 0.5].head(15)[["id_producao", "id_producao_json", "ano_base", "titulo", "title_raw"]]
if len(bad): show("keys_mismatch_examples", bad.assign(titulo=bad.titulo.str[:70], title_raw=bad.title_raw.str[:70]))

# ---------------- P3 bridge ----------------
b = q("""COPY (with pl as (select id_pessoa, count(distinct lattes) as n_l from __SUC_TEACHERS__ where lattes is not null and lattes <> ''
                          group by id_pessoa),
                lp as (select lattes, count(distinct id_pessoa) as n_p from __SUC_TEACHERS__ where lattes is not null and lattes <> ''
                          group by lattes)
  select (select count(*) from pl) as persons, (select count(*) from pl where n_l > 1) as persons_with_2plus_lattes,
         (select count(*) from lp) as lattes_ids, (select count(*) from lp where n_p > 1) as lattes_with_2plus_persons,
         (select count(distinct id_pessoa) from __SUC_TEACHERS__ where lattes is null or lattes = '') as persons_without_lattes)
 TO STDOUT WITH CSV HEADER""")
show("bridge", b.T.reset_index().rename(columns={"index": "check", 0: "value"}))

# ---------------- P4 orphan project ids ----------------
o = q(f"""COPY (select (b.dados->>'idPrograma') as program, b.ano as year, count(*) as n,
  count(*) filter (where exists (select 1 from __SUC_PROJ_RAW__ p where p.id = (b.dados->>'idProjetoPesquisa')::bigint)) as found
 from __SUC_PROD_RAW__ b {SAMPLE} where b.dados->>'idProjetoPesquisa' is not null group by 1, 2) TO STDOUT WITH CSV HEADER""")
for c in ("n", "found", "year"): o[c] = o[c].astype(int)
o["share"] = o.found / o.n
cls = np.select([o.share == 1, o.share == 0], ["all found", "none found"], "partial")
s = o.assign(cls=cls).groupby("cls").agg(program_years=("n", "size"), links=("n", "sum")).reset_index()
s["share_of_links"] = (s.links / s.links.sum()).round(4)
show("orphans_by_program_year", s)
show("orphans_by_year", o.groupby("year").agg(links=("n", "sum"), found=("found", "sum")).assign(
    share=lambda d: (d.found / d.links).round(3)).reset_index())
print(f"\noverall: {o.found.sum() / o.n.sum():.3f} of the project ids find the project | tables in {R}")
