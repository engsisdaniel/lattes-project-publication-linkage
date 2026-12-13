"""fund1_extract: extracts, for the PU sample only (pi_pu_<A>.pkl), what Lattes has on funding.

Read-only on the database (lattes-db-local). Does not touch the locked test set.
  - funders of each project copy (institution name, code, nature);
  - FAPESP grant numbers cited in the name or description of the copy (FAPESP only: decision of 2026-12-13);
  - full name of the CV owner and of the lead of each copy (to match with the grant's lead investigator);
  - DOI of each sample article.
Outputs in $DATA_DIR/funding/: copies.pkl, articles.pkl
Usage: python robustness/fund1_extract.py
"""
from linkage import config as cfg
import os
import pandas as pd
from linkage import db
from linkage.funding_common import ndoi, fapesp_numbers, agency

D = cfg.D; N = cfg.SAMPLE; AM = cfg.label(N)
OUT = f"{D}/funding"; os.makedirs(OUT, exist_ok=True)


def psql(q):
    return db.copy_df(q, dtype=str, keep_default_na=False)


o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "lattes"]]
ids = sorted(o.lattes.unique())
test = cfg.test_ids()
assert not (set(ids) & test), "sample contains a test CV"
print(f"sample: {len(ids)} researchers, {o.pid.nunique()} copies, {o.aid.nunique()} articles", flush=True)

con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": ids}))
cop = con.execute("select lattes, pkey, pid, name, description from copies where lattes in (select lattes from own)").fetchdf()
cop = cop[cop.pid.isin(set(o.pid))]
aseq = con.execute("select aid, lattes, seq from art_seq where lattes in (select lattes from own)").fetchdf()
aseq = aseq[aseq.aid.isin(set(o.aid))]
arr = db.array_sql(ids)
PATH = """from curriculos_completos c
 cross join lateral jsonb_path_query(c.dados,'lax $."DADOS-GERAIS"."ATUACOES-PROFISSIONAIS"."ATUACAO-PROFISSIONAL"[*]') with ordinality as A(ap,ai)
 cross join lateral jsonb_path_query(ap,'lax $."ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO"."PARTICIPACAO-EM-PROJETO"[*]') with ordinality as P(pp,pi)
 cross join lateral jsonb_path_query(pp,'lax $."PROJETO-DE-PESQUISA"[*]') with ordinality as R(pr,ri)"""

print("extracting funders", flush=True)
fund = psql(f"""COPY (select c.lattes as lattes, ai||'.'||pi||'.'||ri as pkey, f->>'@NOME-INSTITUICAO' as funder,
  f->>'@CODIGO-INSTITUICAO' as code, f->>'@NATUREZA' as nature {PATH}
 cross join lateral jsonb_path_query(pr,'lax $."FINANCIADORES-DO-PROJETO"."FINANCIADOR-DO-PROJETO"[*]') f
 where pr->>'@NATUREZA'='PESQUISA' and c.lattes = any({arr})) TO STDOUT WITH CSV HEADER""")
print("  rows:", len(fund), "| natures:", fund.nature.value_counts().head(8).to_dict(), flush=True)
fund["ag"] = fund.funder.map(agency)
fund = fund.merge(cop[["lattes", "pkey", "pid"]], on=["lattes", "pkey"])

print("extracting owner names", flush=True)
names = psql(f"""COPY (select c.lattes as lattes, c.dados #>> '{{DADOS-GERAIS,@NOME-COMPLETO}}' as name
 from curriculos_completos c where c.lattes = any({arr})) TO STDOUT WITH CSV HEADER""")
mem = pd.read_csv(f"{D}/members_pu_{AM}.csv.gz", dtype=str, keep_default_na=False)
mem = mem.merge(cop[["lattes", "pkey", "pid"]], on=["lattes", "pkey"])
lead = mem[mem.lead == "t"].groupby("pid").name.agg(lambda s: sorted(set(s)))

print("extracting DOIs", flush=True)
art = psql(f"COPY (select lattes, sequencia as seq, doi from artigos where lattes = any({arr})) TO STDOUT WITH CSV HEADER")
art["seq"] = pd.to_numeric(art.seq, errors="coerce")
art = art.merge(aseq, on=["lattes", "seq"])
art["doi_n"] = art.doi.map(ndoi)
art = art.groupby("aid").agg(lattes=("lattes", "first"), doi=("doi_n", lambda s: next((x for x in s if x), ""))).reset_index()
art.to_pickle(f"{OUT}/articles.pkl")
print(f"  articles: {len(art)} | with a usable DOI: {(art.doi != '').mean():.3f}", flush=True)

# ---------------- copies: agencies and numbers ----------------
cop["text"] = cop.name.fillna("") + " \n " + cop.description.fillna("")
cop["n_fapesp"] = cop.text.map(fapesp_numbers)
# one row per pid (minimal pilot deduplication: same normalized name and year within the CV)
c = cop.groupby("pid").agg(lattes=("lattes", "first"), name=("name", lambda s: max(s, key=len)),
                           n_fapesp=("n_fapesp", lambda s: set().union(*s))).reset_index()
ags = fund.groupby("pid").agg(agencies=("ag", lambda s: sorted(set(x for x in s if x))),
                              natures=("nature", lambda s: sorted(set(x for x in s if x)))).reset_index()
c = c.merge(ags, on="pid", how="left")
for k in ("agencies", "natures"): c[k] = c[k].map(lambda v: v if isinstance(v, list) else [])
c = c.merge(names.rename(columns={"name": "owner_name"}), on="lattes", how="left")
c["lead_names"] = c.pid.map(lead).map(lambda v: v if isinstance(v, list) else [])
c.to_pickle(f"{OUT}/copies.pkl")
print(f"  copies: {len(c)} | with some funder: {c.agencies.map(bool).mean():.3f} | FAPESP: {c.agencies.map(lambda v: 'FAPESP' in v).mean():.3f}"
      f" | FAPESP no. in the text: {c.n_fapesp.map(bool).mean():.4f}", flush=True)
