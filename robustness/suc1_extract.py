"""suc1_extract: extraction of the Sucupira (CAPES) tables for the whole development set (plan stage 2).

Sucupira is an external arbiter (known positives), never a feature x. Server only. Read-only: COPY (SELECT ...) TO STDOUT.
Locked test set (D4): no Lattes ID of a test CV reaches the disk. The list is too large for the SQL, so the rows are
streamed through db.copy_filtered and the test IDs are dropped before writing; at the end every file is re-read and checked.
The raw productions and projects carry only Sucupira person ids (idPessoa), never Lattes IDs; a test person can only be
linked to a Lattes ID through the bridge (teachers), which has no test row.

Probe results that fix the choices below (suc0_probe, 2026-12-13): subtype 'ARTIGO EM PERIÓDICO'; key (id, ano) of the raw
productions = (id_producao, ano_base) of the treated table (100%, titles agree; idProducao is another id); bridge one to one.

Outputs in $DATA_DIR/sucupira/:
  teachers.csv.gz     id_pessoa, lattes, programa_codigo, ano_base, categoria       (docentes; test removed)
  productions.csv.gz  treated journal articles: id_producao, ano_base, programa_codigo, titulo, ano, doi, issn,
                      authors_lattes (space-separated, test removed; rows with no development author dropped)
  links.csv.gz        raw journal articles, with or without a project (id_projeto empty = no link; the program of the
                      unlinked ones is needed to know which projects could have been chosen): id_producao, ano,
                      id_programa, id_projeto, nome_projeto, id_linha, authors ("idPessoa:tipoVinculo:ordem" separated by ';')
  article_dois.csv.gz DOI of the development articles (Lattes articles table): lattes, seq, doi   (test removed)
  projects.csv.gz     raw projects, ALL base years (members change between years): id_projeto, ano, id_programa,
                      nome, inicio, fim, natureza, situacao, id_linha, members ("idPessoa:tipoVinculo:principal" ';'),
                      funders (names ';')
  manifest.json       row counts and the test-set check
Costs: links scans 23 GB of JSON and projects 4 GB (hours): run in tmux. The others take minutes.
Usage: python robustness/suc1_extract.py [--only teachers productions article_dois projects links] [--redo]
"""
from linkage import config as cfg, db
import argparse, gzip, csv, json, os, time

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", default=["teachers", "productions", "article_dois", "projects", "links"])
ap.add_argument("--redo", action="store_true")
a = ap.parse_args()
OUT = f"{cfg.D}/sucupira"; os.makedirs(OUT, exist_ok=True)
DB = db.SUC_DATABASE
SUBTYPE = "ARTIGO EM PERIÓDICO"
test = cfg.excluded_ids()
print(f"locked test set: {len(test)} CVs (dropped before writing)", flush=True)
csv.field_size_limit(1 << 30)


def keep_teacher(r):
    l = (r["lattes"] or "").strip()
    if not l or l in test: return None
    r["lattes"] = l; return r


def keep_production(r):
    ids = [x for x in db.pg_array(r.pop("autores_lattes")) if x not in test]
    if not ids: return None
    r["authors_lattes"] = " ".join(sorted(set(ids))); return r


def keep_all(r): return r


MEMBERS = """(select string_agg(coalesce(x->>'idPessoa','') || ':' || coalesce(x->>'tipoVinculo','') || ':' || coalesce(x->>'principal',''), ';')
   from jsonb_array_elements(case when jsonb_typeof(p.dados->'membros') = 'array' then p.dados->'membros' else '[]'::jsonb end) x)"""
FUNDERS = """(select string_agg(coalesce(x->>'nomeFinanciador', x->>'nome', x::text), ';')
   from jsonb_array_elements(case when jsonb_typeof(p.dados->'financiadores') = 'array' then p.dados->'financiadores' else '[]'::jsonb end) x)"""
AUTHORS = """(select string_agg(coalesce(x->>'idPessoa','') || ':' || coalesce(x->>'tipoVinculo','') || ':' || coalesce(x->>'ordem',''), ';')
   from jsonb_array_elements(case when jsonb_typeof(b.dados->'autores') = 'array' then b.dados->'autores' else '[]'::jsonb end) x)"""

JOBS = {
    "teachers": ("""COPY (select distinct id_pessoa, lattes, programa_codigo, ano_base, categoria from __SUC_TEACHERS__
                  where lattes is not null and lattes <> '') TO STDOUT WITH CSV HEADER""", keep_teacher),
    "productions": (f"""COPY (select id_producao, ano_base, programa_codigo, titulo, ano, doi, issn, autores_lattes
                  from __SUC_PROD__ where tipo = 'BIBLIOGRÁFICA' and subtipo = '{SUBTYPE}' and cardinality(autores_lattes) > 0)
                  TO STDOUT WITH CSV HEADER""", keep_production),
    "article_dois": ("""COPY (select lattes, sequencia as seq, doi from __ARTICLES__ where coalesce(doi, '') <> '')
                  TO STDOUT WITH CSV HEADER""", keep_teacher),
    "links": (f"""COPY (select b.id as id_producao, b.ano, b.dados->>'idPrograma' as id_programa,
                  b.dados->>'idProjetoPesquisa' as id_projeto, b.dados->>'nomeProjetoPesquisa' as nome_projeto,
                  b.dados->>'idLinhaPesquisa' as id_linha, {AUTHORS} as authors
                  from __SUC_PROD_RAW__ b
                  where b.dados->>'nomeSubTipoProducao' = '{SUBTYPE}')
                  TO STDOUT WITH CSV HEADER""", keep_all),
    "projects": (f"""COPY (select p.id as id_projeto, p.ano, p.dados->>'idPrograma' as id_programa, p.dados->>'nomeProjeto' as nome,
                  left(p.dados->>'inicioProjeto', 10) as inicio, left(p.dados->>'fimProjeto', 10) as fim,
                  p.dados->>'nomeNaturezaProjeto' as natureza, p.dados->>'nomeSituacaoProjeto' as situacao,
                  p.dados->>'idLinhaPesquisa' as id_linha, {MEMBERS} as members, {FUNDERS} as funders
                  from __SUC_PROJ_RAW__ p) TO STDOUT WITH CSV HEADER""", keep_all),
}

man_file = f"{OUT}/manifest.json"
man = json.load(open(man_file)) if os.path.exists(man_file) else {}
for name in a.only:
    dest = f"{OUT}/{name}.csv.gz"
    if os.path.exists(dest) and not a.redo:
        print(f"{name}: already exists; use --redo", flush=True); continue
    sql, keep = JOBS[name]; t0 = time.time(); print(f"extracting {name} ...", flush=True)
    n_in, n_out = db.copy_filtered(sql, dest, keep, database=None if name == "article_dois" else DB)
    man[name] = dict(rows_read=n_in, rows_written=n_out, seconds=round(time.time() - t0), mb=round(os.path.getsize(dest) / 1e6, 1))
    print(f"{name}: {n_in} rows read, {n_out} written, {man[name]['mb']} MB in {man[name]['seconds']}s", flush=True)

# ---------------- test-set check on every file with Lattes IDs ----------------
for name, col in [("teachers", "lattes"), ("productions", "authors_lattes"), ("article_dois", "lattes")]:
    f = f"{OUT}/{name}.csv.gz"
    if not os.path.exists(f): continue
    hit = 0
    with gzip.open(f, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            hit += any(x in test for x in (r[col] or "").split())
    assert hit == 0, f"{name}: {hit} rows with a test CV"
    man.setdefault(name, {})["test_rows"] = 0
man["test_set_size"] = len(test); man["subtype"] = SUBTYPE
json.dump(man, open(man_file, "w"), indent=2, ensure_ascii=False)
print("test-set check passed |", json.dumps(man, ensure_ascii=False), flush=True)
