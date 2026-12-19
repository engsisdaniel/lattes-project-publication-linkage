"""ent1_extract: project identity from the deduplicated projects (deduply_app, D5): cluster -> (title, Lattes ID).

Read-only (COPY ... TO STDOUT through linkage/db.py) on LATTES_DEDUP_DB (default daniel_testes), table
LATTES_TABLE_DEDUP_PROJECTS (default public.research_projects). One row per cluster: the representative and its variants
in the JSONB `duplicates`, each with its own lattes_ids; both are unnested here, so each output row is a
(cluster, title, lattes) of one variant. The table was built on the whole database: rows of locked-test CVs are dropped
here, before anything is written (same check as fund1_extract), and the cluster size is counted on development CVs only.

Output: $DATA_DIR/entity/members.csv.gz (cluster, title, lattes); manifest.json
Usage: python robustness/ent1_extract.py
"""
from linkage import config as cfg, db
import gzip, json, os, time
import pandas as pd

D = cfg.D; OUT = f"{D}/entity"; os.makedirs(OUT, exist_ok=True)
t0 = time.time()
test = cfg.excluded_ids()
print(f"locked test CVs: {len(test)}", flush=True)
SQL = """COPY (
  select r.id as cluster, r.title, trim(l) as lattes
  from __DEDUP_PROJ__ r cross join lateral unnest(string_to_array(r.lattes_ids, ',')) l
  union all
  select r.id, d->>'title', trim(l)
  from __DEDUP_PROJ__ r cross join lateral jsonb_array_elements(coalesce(r.duplicates, '[]'::jsonb)) d
  cross join lateral unnest(string_to_array(d->>'lattes_ids', ',')) l
) TO STDOUT WITH CSV HEADER;"""
def keep(r):
    l = (r["lattes"] or "").strip()
    if len(l) != 16 or not l.isdigit() or l in test: return None
    return {"cluster": r["cluster"], "title": r["title"], "lattes": l}
n_in, n_out = db.copy_filtered(SQL, f"{OUT}/members.csv.gz", keep, database=db.DEDUP_DATABASE)
print(f"rows read {n_in} | kept {n_out} (test CVs and malformed ids dropped) | {time.time() - t0:.0f}s", flush=True)
m = pd.read_csv(f"{OUT}/members.csv.gz", dtype={"lattes": str, "cluster": int}, usecols=["cluster", "lattes"])
assert not (set(m.lattes) & test), "a test CV reached the output"
json.dump({"rows_read": n_in, "rows_kept": n_out, "clusters": int(m.cluster.nunique()), "researchers": int(m.lattes.nunique()),
           "database": db.DEDUP_DATABASE, "table": db.TABLES["__DEDUP_PROJ__"]}, open(f"{OUT}/manifest.json", "w"), indent=1)
print("check passed: no test CV in the output", flush=True)
