"""p06: features x_ij de todos os pares da amostra não selecionada (p03_amostra.py).

Mesmas features do modelo de referência (robustez/texto_modelo.py, sem "dono é coordenador"):
  texto: cos e CSLS_3 (MiniLM, só título, D2 revisada), descrição vazia
  tempo: anos até o início e o fim, dentro da janela, fim imputado, duração
  equipe: coautores-membros (contagem e frações), equipe só com o dono, coordenador coautor
  competição: ln do número de candidatos do artigo
Nenhuma feature lê a declaração (s) nem atributo do declarante (estrato g).
A codificação dos textos é a etapa longa (cerca de 40 min) e fica em cache.

Uso: python pipeline/p06_features.py [N] [--tag sup] [--modelo CAMINHO_OU_NOME]
  ex.: python pipeline/p06_features.py --tag sup --modelo "$DATA_DIR/minilm_sup"  (codificador ajustado no p05)
Dispositivo: DISPOSITIVO do ambiente (auto = cuda se houver). Na base completa os pares passam de dezenas de milhões:
o cosseno é calculado em blocos para não materializar a matriz pares x dimensão.
"""
from vinculo import config as cfg
import os, sys, time
import duckdb, numpy as np, pandas as pd
from vinculo.equipe import features_equipe, cos_pares

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.AMOSTRA)
ap.add_argument("--tag", default=""); ap.add_argument("--modelo", default=cfg.MODELO_TEXTO)
ap.add_argument("--lote", type=int, default=256)
args = ap.parse_args()
N = args.N; AM = cfg.rotulo(N); D = cfg.D; TAG = args.tag; MODELO = args.modelo
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

p = pd.read_pickle(f"{D}/pares_pu_{AM}.pkl").sort_values(["lattes", "aid", "pid"]).reset_index(drop=True)
con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": p.lattes.unique()}))
arts = con.execute("select aid, lattes, coalesce(titulo, '') titulo from dev_art where lattes in (select lattes from own) order by lattes, aid").fetchdf()
projs = con.execute("""select pid, lattes, coalesce(nome,'') || '. ' || coalesce(descricao,'') texto from dev_proj
                       where lattes in (select lattes from own) order by lattes, pid""").fetchdf()
projs = projs[projs.pid.isin(set(p.pid))].reset_index(drop=True)
log("artigos", len(arts), "projetos", len(projs), "pares", len(p))

cache = f"{D}/vetores_pu_{TAG}{AM}.npz"
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    assert (z["aid"] == arts.aid.values).all() and (z["pid"] == projs.pid.values).all(), "cache desalinhado"
    A, P = z["A"], z["P"]; log("vetores lidos do cache")
else:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODELO, device=cfg.dispositivo()); log("codificador", MODELO, "em", m.device)
    A = m.encode(arts.titulo.tolist(), batch_size=args.lote, normalize_embeddings=True, show_progress_bar=True); log("títulos codificados")
    P = m.encode(projs.texto.str.slice(0, 2000).tolist(), batch_size=max(args.lote // 4, 8), normalize_embeddings=True, show_progress_bar=True)
    np.savez(cache, A=A, P=P, aid=arts.aid.values, pid=projs.pid.values); log("projetos codificados")

# ---------------- cos e CSLS_3, por pesquisador ----------------
ai = pd.Series(np.arange(len(arts)), index=arts.aid)[p.aid].values
pj = pd.Series(np.arange(len(projs)), index=projs.pid)[p.pid].values
p["cos"] = cos_pares(A, P, ai, pj)
# r_T^3(i): média dos 3 maiores cossenos do artigo com seus candidatos
top3 = p.groupby("aid").cos.rank(method="first", ascending=False) <= 3
p["rT3"] = p.cos.where(top3).groupby(p.aid).transform("mean")
# r_S^3(j): média dos 3 maiores cossenos do projeto com os demais artigos do autor (excluído i)
rS = np.zeros(len(p), np.float32)
a_rng = arts.groupby("lattes").indices; p_rng = projs.groupby("lattes").indices
for own_, idx in p.groupby("lattes").indices.items():
    ia, ip = a_rng[own_], p_rng[own_]
    Mx = P[ip] @ A[ia].T                                    # projetos x artigos do autor
    n = Mx.shape[1]
    if n == 1: rS[idx] = 0.0; continue
    k = min(4, n)
    arg = np.argsort(-Mx, axis=1)[:, :k]; top = np.take_along_axis(Mx, arg, 1)
    lp = pd.Series(np.arange(len(ip)), index=ip)[pj[idx]].values
    la = pd.Series(np.arange(len(ia)), index=ia)[ai[idx]].values
    proprio = Mx[lp, la]
    em_top = (arg[lp, :min(3, n)] == la[:, None]).any(1)   # o próprio artigo está entre os 3 maiores?
    m3 = np.where(em_top, (top[lp].sum(1) - proprio) / (k - 1), top[lp, :3].mean(1))
    rS[idx] = m3
p["rS3"] = rS
p["csls3"] = 2 * p.cos - p.rT3 - p.rS3
log("texto pronto")

# ---------------- tempo, competição, equipe ----------------
p["d_ini"] = p.ano - p.ini; p["d_fim"] = p.ano - p.fim_imp
p["dentro"] = ((p.ano >= p.ini) & (p.ano <= p.fim_imp)).astype(int)
p["dur"] = (p.fim_imp - p.ini).clip(0, 40); p["fim_imputado"] = p.fim_imputado.astype(int)
p["desc_vazia"] = (p.len_desc.fillna(0) == 0).astype(int)
p["log_ncand"] = np.log(p.groupby("aid").aid.transform("size"))
eq = features_equipe(p, con, f"{D}/membros_pu_{AM}.csv.gz", f"{D}/autores_pu_{AM}.csv.gz")
p = pd.concat([p, eq], axis=1)
log("pares com coautor-membro:", round((p.eq_n > 0).mean(), 3), "| entre declarados:", round((p.eq_n[p.declarado] > 0).mean(), 3))
p.to_pickle(f"{D}/feat_pu_{TAG}{AM}.pkl"); log("salvo", f"{D}/feat_pu_{TAG}{AM}.pkl")
