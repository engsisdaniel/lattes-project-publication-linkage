"""Shared setup of the Sucupira robustness steps (robustness/suc2_*, suc3_*): loads the suc1_extract files and the p02
tables into an in-memory DuckDB connection and matches articles to Sucupira productions (coarse rule).

Tables created:
  teach   id_pessoa -> lattes (docentes, development only)
  links   journal-article productions of the raw table: (id_producao, ano_base) -> program, project (null = no link)
  prod    treated productions x development author (lattes), normalized title, DOI
  prodl   prod + program and project
  projy   Sucupira projects, one row per base year;  proj  one row per project (latest name, start year, base years)
  pmem    (id_projeto, lattes, principal) for the members with a Lattes ID
  art     development articles (aid, lattes, pub_year, normalized title)
  amatch  article <-> production: same owner, normalized title equal (|year difference| <= 1, title >= 15 chars) or same DOI
  cop     development project copies (pid, lattes, t_start, t_end_imp, lead, normalized name nn)
"""
import os

NORM = "trim(regexp_replace(lower(strip_accents(coalesce({c}, ''))), '[^a-z0-9]+', ' ', 'g'))"
DOI = "regexp_extract(lower(coalesce({c}, '')), '10\\.[0-9]{{4,9}}/[^\\s?#]+')"
RC = "header=true, all_varchar=true, sample_size=-1"
FILES = ("teachers", "productions", "links", "projects", "article_dois")


def check_files(S):
    for f in FILES:
        if not os.path.exists(f"{S}/{f}.csv.gz"): raise SystemExit(f"missing {S}/{f}.csv.gz: run robustness/suc1_extract.py")


def setup(con, D, S, log=print):
    check_files(S)
    con.execute(f"attach '{D}/linkage.duckdb' as L (read_only)")
    con.execute(f"create table teach as select distinct id_pessoa, lattes from read_csv('{S}/teachers.csv.gz', {RC})")
    con.execute(f"""create table links as select try_cast(id_producao as bigint) id_producao, try_cast(ano as int) ano_base,
      id_programa, nullif(id_projeto, '') id_projeto from read_csv('{S}/links.csv.gz', {RC})""")
    con.execute(f"""create table prod as
      select try_cast(id_producao as bigint) id_producao, try_cast(ano_base as int) ano_base, try_cast(ano as int) pyear,
             {NORM.format(c='titulo')} tn, {DOI.format(c='doi')} doi, unnest(string_split(authors_lattes, ' ')) lattes
      from read_csv('{S}/productions.csv.gz', {RC})""")
    con.execute("create table prodl as select p.*, l.id_programa, l.id_projeto from prod p join links l using (id_producao, ano_base)")
    con.execute(f"""create table projy as select id_projeto, try_cast(ano as int) ano_base, id_programa, nome, natureza, situacao,
      try_cast(regexp_extract(coalesce(inicio, ''), '(19|20)[0-9]{{2}}') as int) start_year, members
      from read_csv('{S}/projects.csv.gz', {RC})""")
    con.execute(f"""create table proj as select id_projeto, any_value(id_programa) id_programa, arg_max(nome, ano_base) nome,
      {NORM.format(c='arg_max(nome, ano_base)')} sn, arg_max(start_year, ano_base) start_year, list(distinct ano_base) yrs,
      arg_max(natureza, ano_base) natureza, arg_max(situacao, ano_base) situacao
      from projy group by id_projeto""")
    con.execute("""create table pmem as select p.id_projeto, t.lattes, bool_or(p.principal = '1') principal
      from (select id_projeto, split_part(m, ':', 1) id_pessoa, split_part(m, ':', 3) principal
            from (select id_projeto, unnest(string_split(coalesce(members, ''), ';')) m from projy)) p
      join teach t using (id_pessoa) group by all""")
    log("productions x owner:", con.execute("select count(*) from prodl").fetchall()[0][0],
        "| projects:", con.execute("select count(*) from proj").fetchall()[0][0],
        "| project x member:", con.execute("select count(*) from pmem").fetchall()[0][0])
    con.execute(f"create table art as select aid, lattes, pub_year, {NORM.format(c='title')} tn from L.dev_art")
    con.execute(f"""create table adoi as select s.aid, d.lattes, {DOI.format(c='d.doi')} doi
      from read_csv('{S}/article_dois.csv.gz', {RC}) d join L.art_seq s on s.lattes = d.lattes and s.seq = try_cast(d.seq as int)""")
    con.execute("""create table amatch as
      select a.aid, a.lattes, a.pub_year, p.id_producao, p.ano_base, p.id_programa, p.id_projeto, 'title' via
      from art a join prodl p on p.lattes = a.lattes and p.tn = a.tn and abs(a.pub_year - p.pyear) <= 1 where length(a.tn) >= 15
      union
      select a.aid, a.lattes, a.pub_year, p.id_producao, p.ano_base, p.id_programa, p.id_projeto, 'doi' via
      from adoi d join art a using (aid) join prodl p on p.lattes = d.lattes and p.doi = d.doi where d.doi <> ''""")
    con.execute("""create table cop as select pid, lattes, t_start, t_end_imp, coalesce(owner_is_lead, false) lead,
      split_part(pid, '|', 2) nn from L.dev_proj""")
