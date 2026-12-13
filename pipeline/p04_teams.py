"""p04: extract, only for the researchers of the development sample, the project teams with names and the article authors.
Usage: python pipeline/p04_teams.py [pairs_pu_<A>]   (default: the PU sample of the environment; reads the CVs from the pairs file)
Outputs in $DATA_DIR: members_<sample>.csv.gz, authors_<sample>.csv.gz
"""
from linkage import config as cfg
import os, sys
from linkage import db
import pandas as pd
D = cfg.D
src = sys.argv[1] if len(sys.argv) > 1 else f"pairs_pu_{cfg.label()}"; suf = src.replace("pairs_", "")
ids = sorted(pd.read_pickle(f"{D}/{src}.pkl").lattes.unique())
test = cfg.test_ids()
assert not (set(ids) & test), "sample contains a test CV"
arr = db.array_sql(ids)
SQL = {
 "members": f"""COPY (select c.lattes, ai||'.'||pi||'.'||ri as pkey, m->>'@NRO-ID-CNPQ' as mid, m->>'@FLAG-RESPONSAVEL'='SIM' as lead,
   m->>'@NOME-COMPLETO' as name, m->>'@NOME-PARA-CITACAO' as citation
 from curriculos_completos c
 cross join lateral jsonb_path_query(c.dados,'lax $."DADOS-GERAIS"."ATUACOES-PROFISSIONAIS"."ATUACAO-PROFISSIONAL"[*]') with ordinality as A(ap,ai)
 cross join lateral jsonb_path_query(ap,'lax $."ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO"."PARTICIPACAO-EM-PROJETO"[*]') with ordinality as P(pp,pi)
 cross join lateral jsonb_path_query(pp,'lax $."PROJETO-DE-PESQUISA"[*]') with ordinality as R(pr,ri)
 cross join lateral jsonb_path_query(pr,'lax $."EQUIPE-DO-PROJETO"."INTEGRANTES-DO-PROJETO"[*]') m
 where pr->>'@NATUREZA'='PESQUISA' and c.lattes = any({arr})) TO STDOUT WITH CSV HEADER""",
 "authors": f"""COPY (select a.lattes, a.sequencia as seq, x->>'ordem' as author_pos, x->>'nome' as name, x->>'citacao' as citation, x->>'lattes' as author_lattes
 from artigos a cross join lateral jsonb_array_elements(a.autores) x where a.lattes = any({arr})) TO STDOUT WITH CSV HEADER""",
}
for name, q in SQL.items():
    print("extracting", name, flush=True)
    db.copy_gz(q, f"{D}/{name}_{suf}.csv.gz")
    print(name, "done", flush=True)
