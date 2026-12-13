"""p03: amostra para estimar a propensão a declarar (c_g), SEM selecionar pela declaração.

As amostras anteriores (pares_*_am2000) vinham só de pesquisadores com algum artigo declarado e só dos candidatos
de artigos declarados: isso é seleção em s e infla qualquer estimativa de c_g. Aqui:
  - pesquisadores do desenvolvimento com >= 1 artigo e >= 1 projeto candidato, sorteados por hash (semente própria),
    declarem ou não;
  - TODOS os artigos desses pesquisadores e todos os seus projetos candidatos (mesmo bloqueio do piloto).
Também extrai (só leitura) os atributos do declarante para os estratos g: bolsa PQ e ano do doutorado.

Uso: python pipeline/p03_amostra.py [N]   (N = AMOSTRA do ambiente; 0 = todos os pesquisadores elegíveis do desenvolvimento)
Saídas em $DATA_DIR: pares_pu_<A>.pkl, estratos_pu_<A>.pkl  (<A> = am<N> ou 'todos')
"""
from vinculo import config as cfg
import hashlib, os, sys
from vinculo import db
import duckdb, numpy as np, pandas as pd

N = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.AMOSTRA
AM = cfg.rotulo(N)
D = cfg.D
SEMENTE = cfg.SEMENTE_PU
D1, D2 = cfg.D1, cfg.D2
con = cfg.duckdb_con()

cand = con.execute("select distinct a.lattes from dev_art a semi join dev_proj p on p.lattes = a.lattes").fetchdf().lattes
teste = cfg.teste_ids()
assert not (set(cand) & teste), "dev_art contém currículo do teste"
h = cand.map(lambda x: int(hashlib.sha256(f"{SEMENTE}:{x}".encode()).hexdigest()[:15], 16))
ordem = cand.iloc[np.argsort(h.values)].reset_index(drop=True)
print("pesquisadores elegíveis (artigo e projeto no desenvolvimento):", len(cand), flush=True)

# sorteia com folga e fica com os N primeiros que têm algum par candidato
sel = ordem.iloc[: int(N * 1.3)] if N else ordem
con.register("sel", pd.DataFrame({"lattes": sel.values, "rk": np.arange(len(sel))}))
pares = con.execute(f"""
select a.aid, a.lattes, p.pid, (d.aid is not null) declarado, a.ano, a.idioma, p.ini, p.fim_imp, p.fim_imputado,
       p.len_desc, p.dono_resp, p.n_copias, s.rk
from dev_art a join sel s using(lattes)
join dev_proj p on p.lattes = a.lattes and a.ano between p.ini - {D1} and p.fim_imp + {D2}
left join decl d on d.aid = a.aid and d.pid = p.pid""").fetchdf()
manter = np.sort(pares.rk.unique())[:N] if N else pares.rk.unique()
pares = pares[pares.rk.isin(manter)].drop(columns="rk").reset_index(drop=True)
pares["h"] = pares.groupby("pid").declarado.transform("max")   # a cópia tem alguma declaração entre seus candidatos
own = pares.lattes.unique()
print(f"pesquisadores {len(own)} | artigos {pares.aid.nunique()} | cópias {pares.pid.nunique()} | pares {len(pares)}", flush=True)
print(f"pares declarados {pares.declarado.mean():.4f} | cópias com declaração {pares.groupby('pid').h.first().mean():.3f} | "
      f"pesquisadores que declaram {pares.groupby('lattes').declarado.max().mean():.3f}", flush=True)
pares.to_pickle(f"{D}/pares_pu_{AM}.pkl")

# ---------------- atributos do declarante (só leitura) ----------------
arr = db.array_sql(own)
q = f"""COPY (select c.lattes,
  (select min(nullif(x #>> '{{}}','')::int) from jsonb_path_query(c.dados,
     'lax $."DADOS-GERAIS"."FORMACAO-ACADEMICA-TITULACAO"."DOUTORADO"[*]."@ANO-DE-CONCLUSAO"') x
     where (x #>> '{{}}') ~ '^[0-9]{{4}}$') ano_doutorado,
  exists (select 1 from bolsistas b where b.id_lattes = c.lattes) pq
 from curriculos_completos c where c.lattes = any({arr})) TO STDOUT WITH CSV HEADER"""
e = db.copy_df(q, dtype={"lattes": str})
e["pq"] = e.pq.astype(str).str.lower().isin(["t", "true"])
assert len(e) == len(own)
e.to_pickle(f"{D}/estratos_pu_{AM}.pkl")
print("PQ:", round(e.pq.mean(), 3), "| com doutorado:", round(e.ano_doutorado.notna().mean(), 3), flush=True)
