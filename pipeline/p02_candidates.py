"""p02: queries (articles with a declared project) and candidate projects, development set only.

Query unit: article i of CV k with at least one research project declared in k's copy.
Candidates: research projects of the same CV k with t_pub in [t_start - D1, t_end + D2],
t_end = 2026 when missing (indicator end_imputed).
Deduplication within the CV (D5): copies with the same normalized name and the same start year are the same project;
articles with the same normalized title and year are the same article. HTML entities in project names and descriptions
are decoded before normalizing (&amp;, &#231;, ...).
Project identity (D5, decision of 2026-12-14): when $DATA_DIR/entity/members.csv.gz exists (robustness/ent1_extract.py,
from the deduplicated projects of deduply_app), each copy goes to the cluster where the same researcher registered a
variant with the same normalized title; copies of the same researcher in the same cluster whose windows overlap (gap of
at most 1 year) become one project, with the union of the windows (no size cap: it is the same person). The cluster of
each project and its size (development researchers) go to $DATA_DIR/entity/pid_cluster.pkl, used by p07 (siblings).

Outputs: tables copies, dev_proj, dev_art, art_seq, decl, queries, pairs in $DATA_DIR/linkage.duckdb
Usage: python pipeline/p02_candidates.py   (after p01_split.py)
"""
from linkage import config as cfg
import html, os, sys, time
import duckdb, pandas as pd
from linkage.funding_common import norm

D = cfg.D
D1, D2, MISSING_END = cfg.D1, cfg.D2, cfg.MISSING_END
con = duckdb.connect(f"{D}/linkage.duckdb")
con.execute(f"pragma threads={cfg.THREADS}")
cfg.test_ids()   # fail early if the locked test set does not exist
PART = "not in" if cfg.PARTITION == "dev" else "in"   # test partition: the locked test CVs only (final evaluation)
R0 = cfg.RAW                                          # raw p00 CSVs, shared by both partitions
con.execute(f"create or replace table test as select lattes from read_csv('{cfg.test_file()}', header=true, types={{'lattes':'VARCHAR'}})")

NORM = "trim(regexp_replace(lower(strip_accents({c})), '[^a-z0-9]+', ' ', 'g'))"

# Development projects, deduplicated within the CV
con.execute(f"""
create or replace table copies_raw as
select lattes, pkey, start_year, end_year, coalesce(name,'') name, coalesce(description,'') description, owner_is_lead
from read_csv('{R0}/projects.csv.gz', header=true, sample_size=-1,
     types={{'lattes':'VARCHAR','pkey':'VARCHAR','start_year':'VARCHAR','end_year':'VARCHAR','member_ids':'VARCHAR'}})
where lattes {PART} (select lattes from test)
""")
# HTML entities (&amp;, &#231;, &atilde; ...) left by the XML export: decode before normalizing
ent = con.execute("""select lattes, pkey, name, description from copies_raw
  where regexp_matches(name, '&[#a-zA-Z0-9]+;') or regexp_matches(description, '&[#a-zA-Z0-9]+;')""").fetchdf()
if len(ent):
    ent["name"] = ent.name.map(html.unescape); ent["description"] = ent.description.map(html.unescape)
    con.register("ent", ent)
    con.execute("""update copies_raw set name = ent.name, description = ent.description from ent
                   where copies_raw.lattes = ent.lattes and copies_raw.pkey = ent.pkey""")
print(f"copies with HTML entities decoded: {len(ent)}", flush=True)
con.execute(f"""
create or replace table copies as
select lattes, pkey, try_cast(start_year as int) t_start, try_cast(nullif(end_year,'') as int) t_end,
       name, description, coalesce(owner_is_lead,false) owner_is_lead,
       lattes || '|' || {NORM.format(c='name')} || '|' || coalesce(start_year,'') pid
from copies_raw
""")
con.execute("drop table copies_raw")

# Project identity from the deduplicated projects (D5): cluster of each copy, merge of the same researcher's copies
E = f"{D}/entity"
if os.path.exists(f"{E}/members.csv.gz"):
    t0 = time.time()
    test = cfg.excluded_ids()
    m = pd.read_csv(f"{E}/members.csv.gz", dtype={"lattes": str, "title": str}, keep_default_na=False)
    m = m[[x not in test for x in m.lattes]]
    m["tn"] = m.title.map(lambda t: norm(html.unescape(t)))
    m = m[m.tn != ""]
    n_res = m.groupby("cluster").lattes.nunique().rename("n_res")
    key = m.groupby(["lattes", "tn"]).cluster.min().rename("cluster").reset_index()
    cp = con.execute(f"""select pid, any_value(lattes) lattes, any_value(name) name, min(t_start) t_start,
        coalesce(max(t_end), {MISSING_END}) t_end_imp from copies where t_start between 1950 and 2026 group by pid""").fetchdf()
    cp["tn"] = cp.name.map(norm)
    cp = cp.merge(key, on=["lattes", "tn"], how="left")
    print(f"projects (pid) {len(cp)} | with a cluster {cp.cluster.notna().mean():.4f} | {time.time() - t0:.0f}s", flush=True)
    c1 = cp[cp.cluster.notna()].sort_values(["lattes", "cluster", "t_start", "pid"])
    c1 = c1[c1.duplicated(["lattes", "cluster"], keep=False)]
    remap = {}
    for _, g in c1.groupby(["lattes", "cluster"], sort=False):
        canon, end = None, None
        for r in g.itertuples():
            if canon is None or r.t_start > end + 1:
                canon, end = r.pid, r.t_end_imp
            else:
                remap[r.pid] = canon; end = max(end, r.t_end_imp)
    print(f"same researcher, same cluster: {len(c1)} projects in {c1.groupby(['lattes', 'cluster']).ngroups} groups | "
          f"merged into another (windows overlap): {len(remap)}", flush=True)
    if remap:
        con.register("remap", pd.DataFrame({"pid": list(remap), "canon": list(remap.values())}))
        con.execute("update copies set pid = remap.canon from remap where copies.pid = remap.pid")
    pc = cp[cp.cluster.notna() & ~cp.pid.isin(set(remap))][["pid", "cluster"]].astype({"cluster": "int64"})
    pc = pc.join(n_res, on="cluster")
    pc.to_pickle(f"{E}/pid_cluster.pkl")
    print(f"written {E}/pid_cluster.pkl: {len(pc)} projects", flush=True)
else:
    print(f"WARNING: {E}/members.csv.gz not found: no project identity from the deduplicated projects (D5). "
          "Run robustness/ent1_extract.py first for the article results.", file=sys.stderr, flush=True)
    if os.path.exists(f"{E}/pid_cluster.pkl"): os.remove(f"{E}/pid_cluster.pkl")
con.execute(f"""
create or replace table dev_proj as
select pid, any_value(lattes) lattes, min(t_start) t_start, max(t_end) t_end, max(t_end) is null end_imputed,
       coalesce(max(t_end), {MISSING_END}) t_end_imp, arg_max(name, length(name)) name,
       arg_max(description, length(description)) description, max(length(description)) desc_len,
       bool_or(owner_is_lead) owner_is_lead, count(*) n_copies
from copies where t_start between 1950 and 2026 group by pid
""")

# Development articles, deduplicated within the CV
con.execute(f"""
create or replace table art0 as
select id, lattes, seq, pub_year, title, coalesce(nullif(title_norm,''), {NORM.format(c='title')}) tnorm, language
from read_csv('{R0}/articles.csv.gz', header=true, sample_size=-1,
     types={{'lattes':'VARCHAR','coauthor_ids':'VARCHAR','title':'VARCHAR','title_norm':'VARCHAR'}})
where lattes {PART} (select lattes from test) and pub_year between 1950 and 2026 and length(title) > 0
""")
con.execute("""
create or replace table dev_art as
select lattes || '|' || tnorm || '|' || pub_year aid, any_value(lattes) lattes, any_value(pub_year) pub_year,
       arg_max(title, length(title)) title, any_value(tnorm) tnorm, mode(language) language, list(seq) seqs
from art0 group by 1
""")
con.execute("create or replace table art_seq as select aid, lattes, unnest(seqs) seq from dev_art")

# Linked declarations: (deduplicated project, deduplicated article)
con.execute(f"""
create or replace table decl as
select distinct c.pid, s.aid
from read_csv('{R0}/declarations.csv.gz', header=true, types={{'lattes':'VARCHAR','pkey':'VARCHAR','prod_seq':'VARCHAR'}}) d
join copies c on c.lattes=d.lattes and c.pkey=d.pkey
join art_seq s on s.lattes=d.lattes and s.seq=try_cast(d.prod_seq as int)
join dev_proj p on p.pid=c.pid
""")

# Queries and candidate pairs
con.execute(f"""
create or replace table queries as
select a.aid, a.lattes, a.pub_year, a.language, count(*) n_decl from decl d join dev_art a using(aid) group by all
""")
con.execute(f"""
create or replace table pairs as
select q.aid, q.lattes, p.pid, (d.pid is not null) declared
from queries q join dev_proj p on p.lattes=q.lattes and q.pub_year between p.t_start - {D1} and p.t_end_imp + {D2}
left join decl d on d.aid=q.aid and d.pid=p.pid
""")
# Blocking ceiling: fraction of the declarations that survive the blocking
print(con.execute("""
select count(*) n_decl, avg((pr.aid is not null)::int) frac_in_block
from decl d left join pairs pr on pr.aid=d.aid and pr.pid=d.pid
""").fetchdf())
print(con.execute("""
select count(*) n_queries, avg(n_cand) mean_cand, median(n_cand) median_cand,
       avg((n_cand=1)::int) frac_1cand, avg((n_rel=0)::int) frac_no_decl_in_block, count(distinct lattes) n_researchers
from (select aid, any_value(lattes) lattes, count(*) n_cand, sum(declared::int) n_rel from pairs group by aid)
""").fetchdf())
for t in ["dev_proj", "dev_art", "queries", "pairs", "decl"]:
    print(t, con.execute(f"select count(*) from {t}").fetchone())
