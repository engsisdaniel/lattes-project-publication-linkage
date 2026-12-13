"""p07: cópias irmãs do mesmo projeto, positivos sabidos e completude k por captura e recaptura (protocolo §6.3).

Cópia irmã: projeto de PESQUISA no currículo de outro membro da equipe (membro com ID Lattes, fora do teste travado),
com o mesmo ano de início e nome normalizado com semelhança >= 0,9 (difflib) ao da cópia do dono.
A declaração da irmã traz o título do artigo, então ela é casada com os artigos do dono pelo título normalizado,
mesmo quando a irmã não está na tabela de artigos.

Saídas em $DATA_DIR:
  irmas_pu_<A>.csv.gz      extração bruta (sql/irmas.sql), só leitura na base
  decl_irmas_pu_<A>.pkl    positivos sabidos: pares (artigo do dono, cópia do dono) declarados por uma irmã
                           (colunas aid, pid, lattes, declarado = o dono também declarou, tn, irma)
  k_cr_pu_<A>.pkl          completude k por cópia do dono (pid -> k do seu perfil), para pipeline/p08 --k cr
Saídas em $RESULTADOS_DIR: irmas_resumo_pu_<A>.csv, k_captura_pu_<A>.csv

Captura e recaptura: nas cópias em que dono e irmã preencheram o campo, restrito aos pares candidatos cujo artigo a irmã
também assina (artigos que os dois poderiam declarar):  k_dono = |declarados pelos dois| / |declarados pela irmã|.
Se os dois tendem a declarar os mesmos artigos (os óbvios, SI-1 violada), k_dono é LIMITE SUPERIOR da completude.
k por perfil: o estrato escolhido em --perfil; com menos de --min-copias cópias no estrato, usa o k global.
IC por bootstrap de cópias.

Uso: python pipeline/p07_irmas.py [N] [--perfil periodo] [--sim 0.9] [--B 1000]
"""
import argparse, difflib, os, time
import numpy as np, pandas as pd
from vinculo import config as cfg, db
from vinculo.equipe import chave
from vinculo.fin_comum import norm
from vinculo.pu_comum import carrega

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.AMOSTRA)
ap.add_argument("--tag", default="", help="features usadas para os estratos (o estrato não depende do texto)")
ap.add_argument("--perfil", default="periodo", choices=["periodo", "g_coord", "g_pq", "g_sen", "g_coorte", "nenhum"],
                help="estrato do k; 'periodo' = início até 2009 / 2010+")
ap.add_argument("--sim", type=float, default=0.9); ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--min-copias", type=int, default=20)
a = ap.parse_args(); N = a.N; AM = cfg.rotulo(N); D = cfg.D
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)

p = pd.read_pickle(f"{D}/pares_pu_{AM}.pkl")
con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": p.lattes.unique()}))
cop = con.execute("select lattes, pkey, pid from cop where lattes in (select lattes from own)").fetchdf()
cop = cop[cop.pid.isin(set(p.pid))]
teste = cfg.teste_ids()

# ---------------- membros com ID (as irmãs possíveis) ----------------
mem = pd.read_csv(f"{D}/membros_pu_{AM}.csv.gz", dtype=str).merge(cop, on=["lattes", "pkey"])
mem = mem[mem.mid.notna() & (mem.mid != mem.lattes) & ~mem.mid.isin(teste)].drop_duplicates(["pid", "mid"])
ids = sorted(mem.mid.unique())
log(f"cópias do dono com membro identificado: {mem.pid.nunique()} | membros (currículos a extrair): {len(ids)}")

arq = f"{D}/irmas_pu_{AM}.csv.gz"
if not os.path.exists(arq):
    sql = (cfg.RAIZ / "sql" / "irmas.sql").read_text().replace("string_to_array(:'ids', ',')", db.array_sql(ids))
    log("extraindo cópias dos membros (só leitura)"); db.copy_gz(sql, arq)
ir = pd.read_csv(arq, dtype=str)
ir = ir[ir.lattes.isin(set(ids))]
ir["nn"] = ir.nome.fillna("").map(norm); ir["ano_ini"] = pd.to_numeric(ir.ano_ini, errors="coerce")
log(f"linhas das irmãs: {len(ir)} | currículos: {ir.lattes.nunique()}")

# ---------------- casamento cópia do dono -> cópia irmã ----------------
dono = p.groupby("pid").agg(lattes=("lattes", "first"), ini=("ini", "first")).reset_index()
dono["nn"] = dono.pid.str.split("|").str[1]
ir_cop = ir.groupby(["lattes", "pkey"]).agg(ano_ini=("ano_ini", "first"), nn=("nn", "first"),
                                            preenchida=("titulo", lambda s: s.notna().any())).reset_index()
por_mem = {k: g for k, g in ir_cop.groupby("lattes")}
pares_irma = []
for r in mem.merge(dono[["pid", "ini", "nn"]], on="pid").itertuples():
    g = por_mem.get(r.mid)
    if g is None: continue
    g = g[g.ano_ini == r.ini]
    for s in g.itertuples():
        if difflib.SequenceMatcher(None, r.nn, s.nn).ratio() >= a.sim:
            pares_irma.append((r.pid, r.mid, s.pkey, s.preenchida))
irmas = pd.DataFrame(pares_irma, columns=["pid", "mid", "pkey_irma", "irma_preenchida"]).drop_duplicates(["pid", "mid", "pkey_irma"])
log(f"cópias do dono com irmã: {irmas.pid.nunique()} ({irmas.pid.nunique() / p.pid.nunique():.3f}) | "
    f"com irmã que preencheu: {irmas[irmas.irma_preenchida].pid.nunique()}")

# ---------------- declarações das irmãs -> artigos do dono ----------------
dec = ir[ir.titulo.notna()].merge(irmas.rename(columns={"mid": "lattes", "pkey_irma": "pkey"}), on=["lattes", "pkey"])
dec["tn"] = dec.titulo.map(norm)
dec = dec.rename(columns={"lattes": "irma"})[["pid", "irma", "tn"]].drop_duplicates()
art = p[["aid", "pid", "lattes", "declarado"]].copy()
art["tn"] = art.aid.str.split("|").str[1].map(norm)
known = art.merge(dec, on=["pid", "tn"])
decl_irmas = known.drop_duplicates(["aid", "pid"])[["aid", "pid", "lattes", "declarado", "tn", "irma"]].reset_index(drop=True)
decl_irmas.to_pickle(f"{D}/decl_irmas_pu_{AM}.pkl")
log(f"positivos sabidos (pares declarados por irmã): {len(decl_irmas)} em {decl_irmas.pid.nunique()} cópias | "
    f"também declarados pelo dono: {int(decl_irmas.declarado.sum())}")

# ---------------- captura e recaptura ----------------
# universo: pares candidatos de cópias com irmã que preencheu, cópia do dono preenchida (h=1), artigo assinado pela irmã
c = carrega(N, D, a.tag)
copias = c.copias.copy(); copias["periodo"] = np.where(p.groupby("pid").ini.first().loc[copias.index] < 2010, "até 2009", "2010+")
h_dono = p.groupby("pid").h.first()
aut = pd.read_csv(f"{D}/autores_pu_{AM}.csv.gz", dtype={"lattes": str, "aut_lattes": str})
aut["sequencia"] = pd.to_numeric(aut.sequencia, errors="coerce")
aseq = con.execute("select lattes, sequencia, aid from art_seq where lattes in (select lattes from own)").fetchdf()
aut = aut.merge(aseq, on=["lattes", "sequencia"])
aut["k"] = aut.citacao.map(chave).fillna(aut.nome.map(chave))
mk = mem.assign(k=mem.nome.map(chave))[["pid", "mid", "k"]]
pf = irmas[irmas.irma_preenchida][["pid", "mid"]].drop_duplicates()
pf = pf[pf.pid.map(h_dono) == 1].merge(mk, on=["pid", "mid"], how="left")
U = art[art.pid.isin(set(pf.pid))].merge(pf, on="pid")
assina_id = U.merge(aut[["aid", "aut_lattes"]].dropna(), left_on=["aid", "mid"], right_on=["aid", "aut_lattes"])[["aid", "pid", "mid"]]
assina_k = U.dropna(subset=["k"]).merge(aut[["aid", "k"]].dropna(), on=["aid", "k"])[["aid", "pid", "mid"]]
U = U.merge(pd.concat([assina_id, assina_k]).drop_duplicates(), on=["aid", "pid", "mid"])
dec_irma = dec.rename(columns={"irma": "mid"}).merge(art[["aid", "pid", "tn"]], on=["pid", "tn"])[["aid", "pid", "mid"]].drop_duplicates()
U = U.merge(dec_irma.assign(s_irma=1), on=["aid", "pid", "mid"], how="left").fillna({"s_irma": 0})
U = U.groupby(["aid", "pid"]).agg(s_dono=("declarado", "max"), s_irma=("s_irma", "max")).reset_index()
U = U[(U.s_dono == 1) | (U.s_irma == 1)]


def k_de(df):
    n_irma = df.s_irma.sum(); n_dono = df.s_dono.sum(); ambos = ((df.s_irma == 1) & (df.s_dono == 1)).sum()
    return dict(copias=df.pid.nunique(), decl_dono=int(n_dono), decl_irma=int(n_irma), ambos=int(ambos),
                k_dono=ambos / n_irma if n_irma else np.nan, k_irma=ambos / n_dono if n_dono else np.nan)


rng = np.random.default_rng(cfg.SEED)
def boot(df):
    if df.empty: return (np.nan, np.nan)
    ix = df.groupby("pid").indices; L = list(ix); out = []
    for _ in range(a.B):
        d_ = df.iloc[np.concatenate([ix[x] for x in rng.choice(L, len(L))])]
        n = d_.s_irma.sum(); out.append(((d_.s_irma == 1) & (d_.s_dono == 1)).sum() / n if n else np.nan)
    return tuple(np.nanquantile(out, [.025, .975]))


U = U.join(copias[["g_coord", "g_pq", "g_sen", "g_coorte", "periodo"]], on="pid")
linhas = [dict(estrato="total", valor="total", **k_de(U))]; linhas[0]["k_dono_lo"], linhas[0]["k_dono_hi"] = boot(U)
for gv in ("periodo", "g_coord", "g_pq", "g_sen", "g_coorte"):
    for val, d_ in U.groupby(gv):
        lin = dict(estrato=gv, valor=val, **k_de(d_)); lin["k_dono_lo"], lin["k_dono_hi"] = boot(d_); linhas.append(lin)
kk = pd.DataFrame(linhas)
kk.to_csv(f"{cfg.resultados()}/k_captura_pu_{AM}.csv", index=False)
pd.set_option("display.width", 200); print(kk.round(3).to_string(index=False))

# k por cópia do dono, segundo o perfil escolhido (estrato pequeno ou sem dado: k global)
k_glob = kk.k_dono.iloc[0]
if not np.isfinite(k_glob):
    raise SystemExit("captura e recaptura sem dados (nenhuma cópia com dono e irmã preenchidos): aumente a amostra")
kmap = {}
if a.perfil != "nenhum":
    s = kk[(kk.estrato == a.perfil) & (kk.copias >= a.min_copias) & kk.k_dono.notna()]
    kmap = dict(zip(s.valor, s.k_dono))
kc = pd.DataFrame({"pid": copias.index, "perfil": copias[a.perfil].values if a.perfil != "nenhum" else "total"})
kc["k"] = kc.perfil.map(kmap).fillna(k_glob).clip(0.05, 1.0)
kc.to_pickle(f"{D}/k_cr_pu_{AM}.pkl")
log(f"k global {k_glob:.3f} | por perfil ({a.perfil}): {kc.groupby('perfil').k.first().round(3).to_dict()}")
pd.DataFrame([dict(copias=p.pid.nunique(), copias_com_irma=irmas.pid.nunique(),
                   copias_com_irma_preenchida=irmas[irmas.irma_preenchida].pid.nunique(),
                   positivos_sabidos=len(decl_irmas), positivos_tambem_dono=int(decl_irmas.declarado.sum()),
                   copias_captura=U.pid.nunique(), k_global=k_glob, perfil=a.perfil)]).to_csv(
    f"{cfg.resultados()}/irmas_resumo_pu_{AM}.csv", index=False)
