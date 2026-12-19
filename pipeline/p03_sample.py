"""p03: sample for estimating the propensity to declare (c_g), WITHOUT selecting on the declaration.

The earlier samples (pairs_*_s2000) came only from researchers with some declared article and only from the candidates
of declared articles: that is selection on s and inflates any estimate of c_g. Here:
  - development researchers with >= 1 article and >= 1 candidate project, drawn by hash (own seed),
    whether they declare or not;
  - ALL articles of these researchers and all their candidate projects (same blocking as the pilot).
It also extracts (read-only) the declarant's attributes for the strata g: PQ fellowship and PhD year.

Usage: python pipeline/p03_sample.py [N]   (N = SAMPLE from the environment; 0 = all eligible development researchers)
Outputs in $DATA_DIR: pairs_pu_<A>.pkl, strata_pu_<A>.pkl  (<A> = s<N> or 'all')
"""
from linkage import config as cfg
import hashlib, os, sys
from linkage import db
import duckdb, numpy as np, pandas as pd

N = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.SAMPLE
AM = cfg.label(N)
D = cfg.D
SEED = cfg.PU_SEED
D1, D2 = cfg.D1, cfg.D2
con = cfg.duckdb_con()

cand = con.execute("select distinct a.lattes from dev_art a semi join dev_proj p on p.lattes = a.lattes").fetchdf().lattes
test = cfg.excluded_ids()
assert not (set(cand) & test), "dev_art contains a test CV"
h = cand.map(lambda x: int(hashlib.sha256(f"{SEED}:{x}".encode()).hexdigest()[:15], 16))
order = cand.iloc[np.argsort(h.values)].reset_index(drop=True)
print("eligible researchers (article and project in development):", len(cand), flush=True)

# draw with some slack and keep the first N that have some candidate pair
sel = order.iloc[: int(N * 1.3)] if N else order
con.register("sel", pd.DataFrame({"lattes": sel.values, "rk": np.arange(len(sel))}))
pairs = con.execute(f"""
select a.aid, a.lattes, p.pid, (d.aid is not null) declared, a.pub_year, a.language, p.t_start, p.t_end_imp, p.end_imputed,
       p.desc_len, p.owner_is_lead, p.n_copies, s.rk
from dev_art a join sel s using(lattes)
join dev_proj p on p.lattes = a.lattes and a.pub_year between p.t_start - {D1} and p.t_end_imp + {D2}
left join decl d on d.aid = a.aid and d.pid = p.pid""").fetchdf()
keep = np.sort(pairs.rk.unique())[:N] if N else pairs.rk.unique()
pairs = pairs[pairs.rk.isin(keep)].drop(columns="rk").reset_index(drop=True)
pairs["h"] = pairs.groupby("pid").declared.transform("max")   # the copy has some declaration among its candidates
own = pairs.lattes.unique()
print(f"researchers {len(own)} | articles {pairs.aid.nunique()} | copies {pairs.pid.nunique()} | pairs {len(pairs)}", flush=True)
print(f"declared pairs {pairs.declared.mean():.4f} | copies with a declaration {pairs.groupby('pid').h.first().mean():.3f} | "
      f"researchers who declare {pairs.groupby('lattes').declared.max().mean():.3f}", flush=True)
pairs.to_pickle(f"{D}/pairs_pu_{AM}.pkl")

# ---------------- declarant attributes (read-only) ----------------
# PQ fellowship (stratum g_pq), from one of three sources, in this order:
#   PQ_FILE=path.csv            CSV with a "lattes" column (e.g. the public CNPq list of PQ fellows, matched to Lattes IDs)
#   LATTES_TABLE_FELLOWS=table  table with an "id_lattes" column (Docker: bolsistas), in database LATTES_PQ_DB
#                               (server: produtividade_cnpq; empty = the CVs database), read-only like the rest
#   LATTES_TABLE_FELLOWS=none   no source: every researcher is "non-PQ" and the PQ stratum drops out (warning)
arr = db.array_sql(own)
PQ_FILE = os.environ.get("PQ_FILE", "").strip()
NO_PQ = db.TABLES["__FELLOWS__"] == "none"
q = f"""COPY (select c.lattes,
  (select min(nullif(x #>> '{{}}','')::int) from jsonb_path_query(c.dados,
     'lax $."DADOS-GERAIS"."FORMACAO-ACADEMICA-TITULACAO"."DOUTORADO"[*]."@ANO-DE-CONCLUSAO"') x
     where (x #>> '{{}}') ~ '^[0-9]{{4}}$') as phd_year
 from __CVS__ c where c.lattes = any({arr})) TO STDOUT WITH CSV HEADER"""
e = db.copy_df(q, dtype={"lattes": str})
if PQ_FILE:
    pq_ids = set(pd.read_csv(PQ_FILE, dtype={"lattes": str}).lattes.str.strip())
    print(f"PQ from {PQ_FILE}: {len(pq_ids)} IDs in the file", flush=True)
elif NO_PQ:
    pq_ids = set()
    print("WARNING: no PQ source (LATTES_TABLE_FELLOWS=none): every researcher is non-PQ; "
          "the PQ stratum drops out of the propensity model and the PQ/non-PQ comparisons come out empty", flush=True)
else:
    pq_ids = set(db.copy_df(f"COPY (select distinct id_lattes as lattes from __FELLOWS__ where id_lattes = any({arr})) TO STDOUT WITH CSV HEADER",
                            database=db.PQ_DATABASE or None, dtype={"lattes": str}).lattes)
e["pq"] = e.lattes.isin(pq_ids)
assert len(e) == len(own)
e.to_pickle(f"{D}/strata_pu_{AM}.pkl")
print("PQ:", round(e.pq.mean(), 3), "| with PhD:", round(e.phd_year.notna().mean(), 3), flush=True)
