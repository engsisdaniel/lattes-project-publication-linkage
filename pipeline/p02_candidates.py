"""p02: queries (articles with a declared project) and candidate projects, development set only.

Query unit: article i of CV k with at least one research project declared in k's copy.
Candidates: research projects of the same CV k with t_pub in [t_start - D1, t_end + D2],
t_end = 2026 when missing (indicator end_imputed).
Deduplication within the CV (D5, minimal version): copies with the same normalized name and the same
start year are the same project; articles with the same normalized title and year are the same article.

Outputs: tables copies, dev_proj, dev_art, art_seq, decl, queries, pairs in $DATA_DIR/linkage.duckdb
Usage: python pipeline/p02_candidates.py   (after p01_split.py)
"""
from linkage import config as cfg
import os, duckdb

D = cfg.D
D1, D2, MISSING_END = cfg.D1, cfg.D2, cfg.MISSING_END
con = duckdb.connect(f"{D}/linkage.duckdb")
con.execute(f"pragma threads={cfg.THREADS}")
cfg.test_ids()   # fail early if the locked test set does not exist
con.execute(f"create or replace table test as select lattes from read_csv('{cfg.test_file()}', header=true, types={{'lattes':'VARCHAR'}})")

NORM = "trim(regexp_replace(lower(strip_accents({c})), '[^a-z0-9]+', ' ', 'g'))"

# Development projects, deduplicated within the CV
con.execute(f"""
create or replace table copies as
select lattes, pkey, try_cast(start_year as int) t_start, try_cast(nullif(end_year,'') as int) t_end,
       name, description, coalesce(owner_is_lead,false) owner_is_lead,
       lattes || '|' || {NORM.format(c='name')} || '|' || coalesce(start_year,'') pid
from read_csv('{D}/projects.csv.gz', header=true, sample_size=-1,
     types={{'lattes':'VARCHAR','pkey':'VARCHAR','start_year':'VARCHAR','end_year':'VARCHAR','member_ids':'VARCHAR'}})
where lattes not in (select lattes from test)
""")
con.execute(f"""
create or replace table dev_proj as
select pid, any_value(lattes) lattes, any_value(t_start) t_start, max(t_end) t_end, max(t_end) is null end_imputed,
       coalesce(max(t_end), {MISSING_END}) t_end_imp, arg_max(name, length(name)) name,
       arg_max(description, length(description)) description, max(length(description)) desc_len,
       bool_or(owner_is_lead) owner_is_lead, count(*) n_copies
from copies where t_start between 1950 and 2026 group by pid
""")

# Development articles, deduplicated within the CV
con.execute(f"""
create or replace table art0 as
select id, lattes, seq, pub_year, title, coalesce(nullif(title_norm,''), {NORM.format(c='title')}) tnorm, language
from read_csv('{D}/articles.csv.gz', header=true, sample_size=-1,
     types={{'lattes':'VARCHAR','coauthor_ids':'VARCHAR','title':'VARCHAR','title_norm':'VARCHAR'}})
where lattes not in (select lattes from test) and pub_year between 1950 and 2026 and length(title) > 0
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
from read_csv('{D}/declarations.csv.gz', header=true, types={{'lattes':'VARCHAR','pkey':'VARCHAR','prod_seq':'VARCHAR'}}) d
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
