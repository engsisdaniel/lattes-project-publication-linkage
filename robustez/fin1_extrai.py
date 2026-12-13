"""fin1_extrai: extrai, só para a amostra PU (pi_pu_<A>.pkl), o que o Lattes tem de financiamento.

Só leitura na base (lattes-db-local). Não toca no teste travado.
  - financiadores de cada cópia de projeto (nome da instituição, código, natureza);
  - números de processo FAPESP citados no nome ou na descrição da cópia (só FAPESP: decisão de 13/12/2026);
  - nome completo do dono do currículo e do responsável de cada cópia (para casar com o responsável do auxílio);
  - DOI de cada artigo da amostra.
Saídas em $DATA_DIR/financiamento/: copias.pkl, artigos.pkl
Uso: python robustez/fin1_extrai.py
"""
from vinculo import config as cfg
import os
import pandas as pd
from vinculo import db
from vinculo.fin_comum import ndoi, nums_fapesp, agencia

D = cfg.D; N = cfg.AMOSTRA; AM = cfg.rotulo(N)
OUT = f"{D}/financiamento"; os.makedirs(OUT, exist_ok=True)


def psql(q):
    return db.copy_df(q, dtype=str, keep_default_na=False)


o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "lattes"]]
ids = sorted(o.lattes.unique())
teste = cfg.teste_ids()
assert not (set(ids) & teste), "amostra contém currículo do teste"
print(f"amostra: {len(ids)} pesquisadores, {o.pid.nunique()} cópias, {o.aid.nunique()} artigos", flush=True)

con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": ids}))
cop = con.execute("select lattes, pkey, pid, nome, descricao from cop where lattes in (select lattes from own)").fetchdf()
cop = cop[cop.pid.isin(set(o.pid))]
aseq = con.execute("select aid, lattes, sequencia from art_seq where lattes in (select lattes from own)").fetchdf()
aseq = aseq[aseq.aid.isin(set(o.aid))]
arr = db.array_sql(ids)
CAMINHO = """from curriculos_completos c
 cross join lateral jsonb_path_query(c.dados,'lax $."DADOS-GERAIS"."ATUACOES-PROFISSIONAIS"."ATUACAO-PROFISSIONAL"[*]') with ordinality as A(ap,ai)
 cross join lateral jsonb_path_query(ap,'lax $."ATIVIDADES-DE-PARTICIPACAO-EM-PROJETO"."PARTICIPACAO-EM-PROJETO"[*]') with ordinality as P(pp,pi)
 cross join lateral jsonb_path_query(pp,'lax $."PROJETO-DE-PESQUISA"[*]') with ordinality as R(pr,ri)"""

print("extraindo financiadores", flush=True)
fin = psql(f"""COPY (select c.lattes, ai||'.'||pi||'.'||ri pkey, f->>'@NOME-INSTITUICAO' financiador,
  f->>'@CODIGO-INSTITUICAO' cod, f->>'@NATUREZA' natureza {CAMINHO}
 cross join lateral jsonb_path_query(pr,'lax $."FINANCIADORES-DO-PROJETO"."FINANCIADOR-DO-PROJETO"[*]') f
 where pr->>'@NATUREZA'='PESQUISA' and c.lattes = any({arr})) TO STDOUT WITH CSV HEADER""")
print("  linhas:", len(fin), "| naturezas:", fin.natureza.value_counts().head(8).to_dict(), flush=True)
fin["ag"] = fin.financiador.map(agencia)
fin = fin.merge(cop[["lattes", "pkey", "pid"]], on=["lattes", "pkey"])

print("extraindo nomes dos donos", flush=True)
nomes = psql(f"""COPY (select c.lattes, c.dados #>> '{{DADOS-GERAIS,@NOME-COMPLETO}}' nome
 from curriculos_completos c where c.lattes = any({arr})) TO STDOUT WITH CSV HEADER""")
mem = pd.read_csv(f"{D}/membros_pu_{AM}.csv.gz", dtype=str, keep_default_na=False)
mem = mem.merge(cop[["lattes", "pkey", "pid"]], on=["lattes", "pkey"])
resp = mem[mem.resp == "t"].groupby("pid").nome.agg(lambda s: sorted(set(s)))

print("extraindo DOIs", flush=True)
art = psql(f"COPY (select lattes, sequencia, doi from artigos where lattes = any({arr})) TO STDOUT WITH CSV HEADER")
art["sequencia"] = pd.to_numeric(art.sequencia, errors="coerce")
art = art.merge(aseq, on=["lattes", "sequencia"])
art["doi_n"] = art.doi.map(ndoi)
art = art.groupby("aid").agg(lattes=("lattes", "first"), doi=("doi_n", lambda s: next((x for x in s if x), ""))).reset_index()
art.to_pickle(f"{OUT}/artigos.pkl")
print(f"  artigos: {len(art)} | com DOI utilizável: {(art.doi != '').mean():.3f}", flush=True)

# ---------------- cópias: agências e números ----------------
cop["texto"] = cop.nome.fillna("") + " \n " + cop.descricao.fillna("")
cop["n_fapesp"] = cop.texto.map(nums_fapesp)
# uma linha por pid (deduplicação mínima do piloto: mesmo nome normalizado e ano dentro do currículo)
c = cop.groupby("pid").agg(lattes=("lattes", "first"), nome=("nome", lambda s: max(s, key=len)),
                           n_fapesp=("n_fapesp", lambda s: set().union(*s))).reset_index()
ags = fin.groupby("pid").agg(agencias=("ag", lambda s: sorted(set(x for x in s if x))),
                             naturezas=("natureza", lambda s: sorted(set(x for x in s if x)))).reset_index()
c = c.merge(ags, on="pid", how="left")
for k in ("agencias", "naturezas"): c[k] = c[k].map(lambda v: v if isinstance(v, list) else [])
c = c.merge(nomes.rename(columns={"nome": "nome_dono"}), on="lattes", how="left")
c["nomes_resp"] = c.pid.map(resp).map(lambda v: v if isinstance(v, list) else [])
c.to_pickle(f"{OUT}/copias.pkl")
print(f"  cópias: {len(c)} | com algum financiador: {c.agencias.map(bool).mean():.3f} | FAPESP: {c.agencias.map(lambda v: 'FAPESP' in v).mean():.3f}"
      f" | nº FAPESP no texto: {c.n_fapesp.map(bool).mean():.4f}", flush=True)
