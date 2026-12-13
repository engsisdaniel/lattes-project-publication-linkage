"""p04: extrai, só para os pesquisadores da amostra de desenvolvimento, as equipes com nomes e os autores dos artigos.
Uso: python pipeline/p04_equipes.py [pares_pu_<A>]   (padrão: a amostra PU do ambiente; lê os currículos do arquivo de pares)
Saídas em $DATA_DIR: membros_<amostra>.csv.gz, autores_<amostra>.csv.gz
"""
from vinculo import config as cfg
import os, sys
from vinculo import db
import pandas as pd
D = cfg.D
arq = sys.argv[1] if len(sys.argv) > 1 else f"pares_pu_{cfg.rotulo()}"; suf = arq.replace("pares_", "")
ids = sorted(pd.read_pickle(f"{D}/{arq}.pkl").lattes.unique())
teste = cfg.teste_ids()
assert not (set(ids) & teste), "amostra contém currículo do teste"
arr = db.array_sql(ids)
SQL = {
 "membros": f"""COPY (select c.lattes, ai||'.'||pi||'.'||ri pkey, m->>'@NRO-ID-CNPQ' mid, m->>'@FLAG-RESPONSAVEL'='SIM' resp,
   m->>'@NOME-COMPLETO' nome, m->>'@NOME-PARA-CITACAO' citacao
 from curriculos_completos c
 cross join lateral jsonb_path_query(c.dados,'lax $."DADOS-GERAIS"."ATUACOES-PROFISSIONAIS"."ATUACAO-PROFISSIONAL"[*]') with ordinality as A(ap,ai)
 cross join lateral jsonb_path_query(ap,'lax $."ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO"."PARTICIPACAO-EM-PROJETO"[*]') with ordinality as P(pp,pi)
 cross join lateral jsonb_path_query(pp,'lax $."PROJETO-DE-PESQUISA"[*]') with ordinality as R(pr,ri)
 cross join lateral jsonb_path_query(pr,'lax $."EQUIPE-DO-PROJETO"."INTEGRANTES-DO-PROJETO"[*]') m
 where pr->>'@NATUREZA'='PESQUISA' and c.lattes = any({arr})) TO STDOUT WITH CSV HEADER""",
 "autores": f"""COPY (select a.lattes, a.sequencia, x->>'ordem' ordem, x->>'nome' nome, x->>'citacao' citacao, x->>'lattes' aut_lattes
 from artigos a cross join lateral jsonb_array_elements(a.autores) x where a.lattes = any({arr})) TO STDOUT WITH CSV HEADER""",
}
for nome, q in SQL.items():
    print("extraindo", nome, flush=True)
    db.copy_gz(q, f"{D}/{nome}_{suf}.csv.gz")
    print(nome, "pronto", flush=True)
