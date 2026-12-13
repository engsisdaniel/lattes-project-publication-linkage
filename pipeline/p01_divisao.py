"""p01: sorteio do conjunto de teste travado (D4) e medida de vazamento por coautoria/coparticipação.

Regra: um currículo vai para o teste se U(lattes) < 0,20, com
U(lattes) = int(sha256(SEMENTE + ":" + lattes)[:15], 16) / 16**15.
A regra é determinística, não depende da ordem das linhas e não muda quando a base cresce
(um currículo novo cai sempre no mesmo lado).

Saídas (pasta $SPLIT_DIR, padrão split/):
  teste_pesquisadores.csv   lista travada dos currículos de teste (NÃO abrir no piloto)
  divisao_metadados.json    semente, regra, contagens e hash do arquivo
  vazamento.json            medidas de ligação entre teste e desenvolvimento
Uso: python pipeline/p01_divisao.py   (depois de p00_extrair.py)
Se split/divisao_metadados.json já existe (o do piloto está no repositório), compara o hash do arquivo novo com o registrado.
"""
from vinculo import config as cfg
import hashlib, json, os
import duckdb, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SEMENTE = cfg.SEMENTE_DIVISAO
FRACAO_TESTE = 0.20
D = cfg.D
OUT = cfg.SPLIT
ANTES = json.load(open(f"{OUT}/divisao_metadados.json")) if os.path.exists(f"{OUT}/divisao_metadados.json") else None
os.makedirs(OUT, exist_ok=True)


def u(lattes: str) -> float:
    return int(hashlib.sha256(f"{SEMENTE}:{lattes}".encode()).hexdigest()[:15], 16) / 16**15


con = duckdb.connect()
cv = con.execute(f"select lattes from read_csv('{D}/curriculos.csv.gz', header=true, types={{'lattes':'VARCHAR'}})").fetchdf()
cv["u"] = cv.lattes.map(u)
cv["teste"] = cv.u < FRACAO_TESTE
teste = cv.loc[cv.teste, ["lattes"]].sort_values("lattes")
teste.to_csv(f"{OUT}/teste_pesquisadores.csv", index=False)
h = hashlib.sha256(open(f"{OUT}/teste_pesquisadores.csv", "rb").read()).hexdigest()
con.register("cv", cv[["lattes", "teste"]])

# Balanço da divisão em subconjuntos relevantes
con.execute(f"create table art as select lattes, id, ano, coalesce(coaut_id,'') coaut_id from read_csv('{D}/artigos.csv.gz', header=true, sample_size=-1, types={{'lattes':'VARCHAR','coaut_id':'VARCHAR'}})")
con.execute(f"create table pr as select lattes, pkey, coalesce(membros_id,'') membros_id from read_csv('{D}/projetos.csv.gz', header=true, sample_size=-1, types={{'lattes':'VARCHAR','membros_id':'VARCHAR','ano_ini':'VARCHAR','ano_fim':'VARCHAR'}})")
con.execute(f"create table dec as select lattes, pkey, seq_prod from read_csv('{D}/declaracoes.csv.gz', header=true, types={{'lattes':'VARCHAR','seq_prod':'VARCHAR'}})")
bal = con.execute("""
  select
    (select count(*) from cv) n_cv, (select count(*) from cv where teste) n_cv_teste,
    (select count(distinct lattes) from art) n_cv_art,
    (select count(distinct a.lattes) from art a join cv using(lattes) where teste) n_cv_art_teste,
    (select count(distinct lattes) from dec) n_cv_decl,
    (select count(distinct d.lattes) from dec d join cv using(lattes) where teste) n_cv_decl_teste
""").fetchdf().iloc[0].to_dict()

meta = dict(semente=SEMENTE, fracao_teste=FRACAO_TESTE,
            regra="teste se int(sha256(SEMENTE+':'+lattes)[:15],16)/16**15 < fracao_teste",
            unidade="currículo (pesquisador inteiro, D4)", sha256_arquivo_teste=h,
            **{k: int(v) for k, v in bal.items()})
json.dump(meta, open(f"{OUT}/divisao_metadados.json", "w"), indent=2, ensure_ascii=False)
print(meta)
if ANTES:
    igual = ANTES.get("sha256_arquivo_teste") == h
    print("hash do teste igual ao registrado antes:" if igual else "ATENÇÃO: hash do teste DIFERENTE do registrado antes (base diferente?):",
          ANTES.get("sha256_arquivo_teste"), "->", h, "| currículos de teste", ANTES.get("n_cv_teste"), "->", meta["n_cv_teste"])

# ---------------------------------------------------------------------------
# Vazamento: o mesmo projeto ou o mesmo artigo aparece nos dois lados?
# Um projeto do teste "toca" o desenvolvimento se algum membro identificado (ID CNPq)
# é um currículo de desenvolvimento (que provavelmente tem uma cópia do projeto,
# com descrição e, às vezes, declaração). Um artigo do teste toca o desenvolvimento
# se algum coautor identificado é currículo de desenvolvimento (cópia do artigo).
# ---------------------------------------------------------------------------
con.execute("create table pm as select p.lattes, p.pkey, unnest(string_split(p.membros_id,' ')) mid from pr p where membros_id<>''")
con.execute("create table ac as select a.lattes, a.id, unnest(string_split(a.coaut_id,' ')) cid from art a where coaut_id<>''")
vz = con.execute("""
with ptb as (select p.lattes, p.pkey, bool_or(c2.teste = false) toca_dev
            from pr p join cv c1 on c1.lattes=p.lattes and c1.teste
            left join pm m on m.lattes=p.lattes and m.pkey=p.pkey and m.mid<>p.lattes
            left join cv c2 on c2.lattes=m.mid group by 1,2),
     atb as (select a.lattes, a.id, bool_or(c2.teste = false) toca_dev
            from art a join cv c1 on c1.lattes=a.lattes and c1.teste
            left join ac x on x.id=a.id and x.cid<>a.lattes
            left join cv c2 on c2.lattes=x.cid group by 1,2),
     dt as (select d.lattes, d.pkey from dec d join cv c on c.lattes=d.lattes and c.teste),
     dpair as (select d.lattes, d.pkey, coalesce(p.toca_dev,false) p_toca from dt d left join ptb p using(lattes,pkey))
select (select avg(coalesce(toca_dev,false)::int) from ptb) frac_proj_teste_com_membro_dev,
       (select avg(coalesce(toca_dev,false)::int) from atb) frac_art_teste_com_coautor_dev,
       (select avg(p_toca::int) from dpair) frac_decl_teste_proj_com_membro_dev
""").fetchdf().iloc[0].to_dict()

# Componentes do grafo pesquisador–pesquisador (coparticipação por ID + coautoria por ID),
# restrito aos currículos com artigos na base.
ids = con.execute("select distinct lattes from art order by 1").fetchdf().lattes
idx = {x: n for n, x in enumerate(ids)}
e1 = con.execute("select distinct lattes, mid from pm where mid<>lattes").fetchdf()
e2 = con.execute("select distinct lattes, cid mid from ac where cid<>lattes").fetchdf()
e = np.concatenate([e1.values, e2.values])
a = np.array([idx.get(x, -1) for x in e[:, 0]]); b = np.array([idx.get(x, -1) for x in e[:, 1]])
ok = (a >= 0) & (b >= 0)
g = coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(len(ids), len(ids)))
nc, lab = connected_components(g, directed=False)
sz = np.bincount(lab)
vz.update(n_cv_art=len(ids), n_componentes=int(nc), maior_componente=int(sz.max()),
          frac_maior_componente=float(sz.max() / len(ids)), n_arestas=int(ok.sum()),
          frac_isolados=float((sz == 1).sum() / len(ids)))
vz = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in vz.items()}
json.dump(vz, open(f"{OUT}/vazamento.json", "w"), indent=2, ensure_ascii=False)
print(vz)
