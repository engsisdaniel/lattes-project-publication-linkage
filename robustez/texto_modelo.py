"""texto_modelo: modelo simples combinando features, só no desenvolvimento (amostra de 2.000 pesquisadores).

Rótulo: s_ij (declarado). Treino ingênuo em s, como no primeiro passo de Elkan–Noto; serve para ordenar
e para medir a contribuição de cada grupo de features, e não como estimativa de P(y=1|x).
Validação cruzada em 5 partes agrupadas por pesquisador (D4): escores fora da dobra.
Métricas: MRR e recall@1 dentro da consulta; AUC e AP agrupadas (limiar comum). IC por bootstrap de pesquisadores.

Grupos de features:
  texto   cos, CSLS_3                                              [D2 revisada]
  tempo   t_pub - t_ini, t_pub - t_fim, dentro da janela, fim imputado, duração
  equipe  coautores do artigo que são membros do projeto (sem o dono), por ID ou nome (sobrenome + inicial)
  papel   coordenador (outro que não o dono) é coautor. "Dono é coordenador" fica fora: é atributo de propensão (estrato g, SI-1)
  compet  log do número de candidatos do artigo
Uso: python robustez/texto_modelo.py emb_am2000
"""
from vinculo import config as cfg
import os, re, sys, unicodedata
import duckdb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

D = cfg.D
suf = sys.argv[1] if len(sys.argv) > 1 else "emb_am2000"
SEED = cfg.SEED_RANKING
p = pd.read_pickle(f"{D}/pares_{suf}.pkl")
p = p[p.groupby("aid").aid.transform("size") >= 2].reset_index(drop=True)
COMBINAR = os.environ.get("COMBINAR") == "1" and "res_am" in suf
if COMBINAR:
    # Título e título+resumo como features separadas: o modelo decide o peso do resumo
    t = pd.read_pickle(f"{D}/pares_{suf.replace('res_am', '_am')}.pkl")[["aid", "pid", "cos", "csls3"]]
    p = p.merge(t.rename(columns={"cos": "cos_t", "csls3": "csls3_t"}), on=["aid", "pid"], validate="1:1")
    tr = p.tem_resumo.fillna(False).astype(int)
    p["tem_res"] = tr; p["d_cos"] = tr * (p.cos - p.cos_t); p["d_csls3"] = tr * (p.csls3 - p.csls3_t)
print("pares", len(p), "consultas", p.aid.nunique(), "pesquisadores", p.lattes.nunique(), flush=True)

# ---------------- nomes: chave sobrenome + inicial ----------------
SUFIXOS = {"filho", "junior", "jr", "neto", "sobrinho", "segundo"}
PART = {"de", "da", "do", "das", "dos", "e"}


def chave(nome):
    if not isinstance(nome, str) or not nome.strip(): return None
    n = unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode().lower()
    if "," in n:
        sob, dado = n.split(",", 1)
        sob = [w for w in re.findall(r"[a-z]+", sob) if w not in PART]
        dado = [w for w in re.findall(r"[a-z]+", dado) if w not in PART]
        if not sob or not dado: return None
        s = sob[-1] if sob[-1] not in SUFIXOS or len(sob) == 1 else sob[-2]
        return f"{s}_{dado[0][0]}"
    w = [x for x in re.findall(r"[a-z]+", n) if x not in PART]
    if len(w) < 2: return None
    s = w[-1] if w[-1] not in SUFIXOS else w[-2]
    return f"{s}_{w[0][0]}"


con = cfg.duckdb_con()
own = pd.DataFrame({"lattes": p.lattes.unique()}); con.register("own", own)
cop = con.execute("select lattes, pkey, pid from cop where lattes in (select lattes from own)").fetchdf()
aseq = con.execute("select lattes, sequencia, aid from art_seq where lattes in (select lattes from own)").fetchdf()

base = os.environ.get("BASE_EQUIPES", "emb_am2000")   # equipes e autores não dependem do texto; amostras menores estão contidas na de 2.000
mem = pd.read_csv(f"{D}/membros_{base}.csv.gz", dtype=str).merge(cop, on=["lattes", "pkey"])
mem["k"] = mem.nome.map(chave)
mem["resp"] = mem.resp == "t"
aut = pd.read_csv(f"{D}/autores_{base}.csv.gz", dtype={"lattes": str, "aut_lattes": str})
aut["sequencia"] = pd.to_numeric(aut.sequencia, errors="coerce")
aut = aut.merge(aseq, on=["lattes", "sequencia"])
aut["k"] = aut.citacao.map(chave).fillna(aut.nome.map(chave))
# Chave do dono: a da sua linha na equipe (ID = currículo); sem isso, a chave mais frequente entre seus artigos
dono_k = mem[mem.mid == mem.lattes].groupby("lattes").k.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
dono_k2 = aut[aut.aut_lattes.isna()].groupby("lattes").k.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
dono_k = dono_k.combine_first(dono_k2)
mem["dono"] = (mem.mid == mem.lattes) | (mem.k == mem.lattes.map(dono_k))
aut["dono"] = (aut.k == aut.lattes.map(dono_k)) | (aut.aut_lattes == aut.lattes)
print("chave do dono encontrada em", round(own.lattes.isin(dono_k.dropna().index).mean(), 3), "dos pesquisadores", flush=True)

M = mem[~mem.dono].groupby("pid").agg(m_k=("k", lambda s: set(s.dropna())), m_id=("mid", lambda s: set(s.dropna())),
                                       c_k=("k", lambda s: set()), n_mem=("k", "size"))
coord = mem[~mem.dono & mem.resp].groupby("pid").agg(c_k=("k", lambda s: set(s.dropna())), c_id=("mid", lambda s: set(s.dropna())))
A = aut[~aut.dono].groupby("aid").agg(a_k=("k", lambda s: set(s.dropna())), a_id=("aut_lattes", lambda s: set(s.dropna())), n_aut=("k", "size"))
q = p[["aid", "pid"]].join(M[["m_k", "m_id", "n_mem"]], on="pid").join(coord, on="pid").join(A, on="aid")
E = set()
S_ = lambda x: x if isinstance(x, set) else E
nc = [len((S_(a) & S_(m)) | (S_(ai) & S_(mi))) for a, m, ai, mi in zip(q.a_k, q.m_k, q.a_id, q.m_id)]
p["eq_n"] = nc
p["eq_nmem"] = q.n_mem.fillna(0).values
p["eq_naut"] = q.n_aut.fillna(0).values
p["eq_fmem"] = p.eq_n / np.maximum(p.eq_nmem, 1)
p["eq_faut"] = p.eq_n / np.maximum(p.eq_naut, 1)
p["eq_unitaria"] = (p.eq_nmem == 0).astype(int)
p["coord_autor"] = [int(bool((S_(a) & S_(c)) | (S_(ai) & S_(ci))))
                    for a, c, ai, ci in zip(q.a_k, q.c_k, q.a_id, q.c_id)]
p["dono_resp"] = p.dono_resp.fillna(False).astype(int)
# Tempo
p["d_ini"] = p.ano - p.ini; p["d_fim"] = p.ano - p.fim_imp
p["dentro"] = ((p.ano >= p.ini) & (p.ano <= p.fim_imp)).astype(int)
p["fim_imputado"] = p.fim_imputado.astype(int); p["dur"] = p.fim_imp - p.ini
p["log_ncand"] = np.log(p.groupby("aid").aid.transform("size"))
p["csls3"] = p["csls3"]; p["desc_vazia"] = (p.len_desc.fillna(0) == 0).astype(int)
print("pares com coautor-membro:", round((p.eq_n > 0).mean(), 3), "| entre declarados:", round((p.eq_n[p.declarado] > 0).mean(), 3), flush=True)

G = {"texto": ["cos", "csls3", "desc_vazia"], "tempo": ["d_ini", "d_fim", "dentro", "fim_imputado", "dur"],
     "equipe": ["eq_n", "eq_fmem", "eq_faut", "eq_unitaria"], "papel": ["coord_autor"], "compet": ["log_ncand"]}
# dono_resp retirado em 09/12/2026 (decisão do Daniel): é propensão (estrato g da SI-1), não vínculo
if COMBINAR:
    G["texto"] = ["cos_t", "csls3_t", "desc_vazia", "tem_res", "d_cos", "d_csls3"]; suf = suf.replace("res_am", "comb_am")
y = p.declarado.values.astype(int); grp = p.lattes.values
folds = list(GroupKFold(n_splits=5).split(p, y, grp))


def oof(cols, tipo="log"):
    s = np.zeros(len(p))
    for tr, te in folds:
        cat = [c for c in ("d_ini", "d_fim") if c in cols]
        num = [c for c in cols if c not in cat]
        Xd = p[cols].copy()
        for c in cat: Xd[c] = Xd[c].clip(-3, 10).astype(int).astype(str)
        ct = ColumnTransformer([("n", StandardScaler(), num)] + ([("c", OneHotEncoder(handle_unknown="ignore"), cat)] if cat else []))
        m = make_pipeline(ct, LogisticRegression(C=1.0, max_iter=2000))
        m.fit(Xd.iloc[tr], y[tr]); s[te] = m.decision_function(Xd.iloc[te])
    return s


own_codes = p.lattes.astype("category").cat.codes.values; n_own = own_codes.max() + 1
rng = np.random.default_rng(SEED)
WB = [np.bincount(rng.integers(0, n_own, n_own), minlength=n_own) for _ in range(200)]


def avalia(nome, s):
    df = pd.DataFrame({"aid": p.aid, "lattes": p.lattes, "s": np.round(s, 8), "rel": p.declarado})
    df["rk"] = df.groupby("aid").s.rank(ascending=False, method="average")
    rel = df[df.rel]
    rr = 1 / rel.groupby("aid").rk.min(); r1 = (rel.rk <= 1).groupby(rel.aid).mean()
    qq = pd.DataFrame({"rr": rr, "r1": r1}).join(df.groupby("aid").lattes.first())
    qc = qq.lattes.map(dict(zip(p.lattes, own_codes))).values
    sums = {m: np.bincount(qc, qq[m].values, n_own) for m in ("rr", "r1")}; cnt = np.bincount(qc, minlength=n_own)
    out = dict(modelo=nome, mrr=qq.rr.mean(), rec1=qq.r1.mean(), auc=roc_auc_score(y, s), ap=average_precision_score(y, s))
    bs = {m: [] for m in ("mrr", "rec1", "auc", "ap")}
    for n_, w in enumerate(WB):
        bs["mrr"].append((w @ sums["rr"]) / (w @ cnt)); bs["rec1"].append((w @ sums["r1"]) / (w @ cnt))
        if n_ < 100:
            ww = w[own_codes]; bs["auc"].append(roc_auc_score(y, s, sample_weight=ww)); bs["ap"].append(average_precision_score(y, s, sample_weight=ww))
    for m, v in bs.items(): out[m + "_lo"], out[m + "_hi"] = np.percentile(v, [2.5, 97.5])
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if not k.endswith(("_lo", "_hi"))}, flush=True)
    return out


R = [avalia("ref: temporal (sem ajuste)", p.temporal.values), avalia("ref: cos (sem ajuste)", p.cos.values),
     avalia("ref: CSLS_3 (sem ajuste)", p.csls3.values)]
todos = sum(G.values(), [])
conj = {"texto": G["texto"], "texto+tempo": G["texto"] + G["tempo"], "texto+equipe": G["texto"] + G["equipe"],
        "texto+papel": G["texto"] + G["papel"], "tempo+equipe+papel (sem texto)": G["tempo"] + G["equipe"] + G["papel"] + G["compet"],
        "todas": todos}
for g in G: conj[f"todas menos {g}"] = [c for c in todos if c not in G[g]]
ESC = {}   # escores fora da dobra, para comparações pareadas entre versões do texto
for nome, cols in conj.items():
    s_ = oof(cols, "log"); R.append(avalia(f"logística: {nome}", s_))
    if nome in ("texto", "todas"): ESC[f"log_{nome}"] = s_
os.makedirs(cfg.RES, exist_ok=True)
pd.DataFrame(R).to_csv(f"{cfg.RES}/modelo_{suf}.csv", index=False)
pd.DataFrame({"aid": p.aid, "pid": p.pid, "lattes": p.lattes, "declarado": p.declarado, **ESC}).to_pickle(f"{D}/escores_{suf}.pkl")
p[["eq_n", "eq_nmem", "eq_naut", "coord_autor", "dono_resp", "declarado"]].groupby("declarado").mean().to_csv(f"{cfg.RES}/modelo_{suf}_equipe_descritivo.csv")
