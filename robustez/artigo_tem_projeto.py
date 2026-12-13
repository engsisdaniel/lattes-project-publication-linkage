"""Modelo no nível do artigo: "o artigo tem algum projeto?" (amostra PU de 2.000 pesquisadores).

Rótulo disponível: o artigo foi DECLARADO em algum registro (s_i), e não "tem projeto". Para não aprender só a propensão:
  - população: artigos com pelo menos um candidato em registro que preencheu o campo (h = 1), ou seja, que podiam ser declarados;
  - atributos de quem declara (perfil g: PQ, senioridade, período, papel de coordenador) entram só como covariáveis de
    incômodo (protocolo §6.1): ajusta-se s ~ x + g e o escore "tem projeto" usa só beta'x, com g fixado na referência;
  - x: características do artigo (nº de autores, idioma, OpenAlex: financiador/auxílio/domínio) e resumo dos candidatos
    (texto, equipe, janela, nº de candidatos). Nenhuma feature lê a declaração.
Validação: dobras por pesquisador (as mesmas do passo 9, D4); placebo temporal (artigos de 3 a 6 anos antes do início do
projeto, pareados só com esse projeto) deve ter escore baixo.
Recombinação com o par a par sem quebrar D1: pi'_ij = pi_ij * r_i, com r_i = P(tem_i) / Q_i e Q_i = 1 - prod_j (1 - pi_ij),
de modo que a probabilidade de o artigo ter ao menos um projeto passe a ser P(tem_i), e os pares continuem Bernoulli
independentes (0, 1 ou mais projetos por artigo).
Uso: python robustez/artigo_tem_projeto.py [--pi pi_k0.8_cal]
"""
from vinculo import config as cfg
import argparse, json, os, sys, warnings
import duckdb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
from vinculo.fin_comum import FAPESP
ap = argparse.ArgumentParser(); ap.add_argument("--pi", default="pi_k0.8_cal"); a = ap.parse_args(); P = a.pi
D = cfg.D; N = cfg.AMOSTRA; AM = cfg.rotulo(N); R = f"{cfg.RES}/artigo/{P}"; os.makedirs(R, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def mostra(nome, df): df.to_csv(f"{R}/{nome}.csv"); print(f"\n=== {nome}\n{df.round(4).to_string()}", flush=True)

# ---------------- pares: features, pi fora da dobra, dobra ----------------
FP = ["aid", "pid", "lattes", "declarado", "ano", "ini", "cos", "csls3", "eq_n", "eq_fmem", "eq_faut", "coord_autor",
      "dentro", "d_ini", "desc_vazia", "log_ncand", "dono_resp", "idioma"]
f = pd.read_pickle(f"{D}/feat_pu_{AM}.pkl")
f = f[[c for c in FP if c in f.columns]]
o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "h", "dobra", P]]
p = f.merge(o, on=["aid", "pid"])
print(f"pares {len(p)} | artigos {p.aid.nunique()}", flush=True)

def resumo_candidatos(q):
    g = q.groupby("aid")
    r = pd.DataFrame({"lattes": g.lattes.first(), "ano": g.ano.first(),
        "max_cos": g.cos.max(), "max_csls": g.csls3.max(), "max_eq_n": g.eq_n.max(), "max_eq_fmem": g.eq_fmem.max(),
        "max_eq_faut": g.eq_faut.max(), "algum_coord_autor": g.coord_autor.max(), "n_dentro": g.dentro.sum(),
        "log_ncand": np.log1p(g.size()), "min_abs_d_ini": g.d_ini.apply(lambda s: s.abs().min()),
        "frac_desc_vazia": g.desc_vazia.mean()})
    return r

A = resumo_candidatos(p)
g_ = p.groupby("aid")
A["s"] = g_.declarado.max().astype(int); A["pode"] = g_.h.max() == 1
A["dobra"] = g_.dobra.first(); A["pi_max"] = g_[P].max()
A["Q"] = 1 - g_[P].apply(lambda s: np.prod(1 - s.values))
A["frac_dono_resp"] = g_.dono_resp.apply(lambda s: s.fillna(False).astype(bool).mean())   # papel de quem declara -> g
if "idioma" in p: A["ingles"] = (g_.idioma.first().astype(str).str.lower().str.startswith(("en", "ingl"))).astype(int)

# ---------------- características do artigo ----------------
con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": A.lattes.unique()}))
aseq = con.execute("select aid, lattes, sequencia from art_seq where lattes in (select lattes from own)").fetchdf()
prod = con.execute("select lattes, ano, count(*) n from dev_art where lattes in (select lattes from own) group by 1, 2").fetchdf()
aut = pd.read_csv(f"{D}/autores_pu_{AM}.csv.gz", dtype={"lattes": str, "aut_lattes": str}, usecols=["lattes", "sequencia"])
aut["sequencia"] = pd.to_numeric(aut.sequencia, errors="coerce")
nau = aut.groupby(["lattes", "sequencia"]).size().rename("n_aut").reset_index().merge(aseq, on=["lattes", "sequencia"]).groupby("aid").n_aut.max()
A["log_n_autores"] = np.log1p(A.index.map(nau).astype(float)); A["n_autores_falta"] = A.log_n_autores.isna().astype(int)
A["log_n_autores"] = A.log_n_autores.fillna(A.log_n_autores.median())
A = A.reset_index().merge(prod.rename(columns={"n": "art_no_ano"}), on=["lattes", "ano"], how="left").set_index("aid")
A["log_art_no_ano"] = np.log1p(A.art_no_ano.fillna(1))
art = pd.read_pickle(f"{D}/financiamento/artigos.pkl")
wk = pd.DataFrame([json.loads(l) for l in open(f"{D}/financiamento/works.jsonl")]).drop_duplicates("doi_consultado")
art = art.merge(wk, left_on="doi", right_on="doi_consultado", how="left").set_index("aid")
achado = art.achado.fillna(False).astype(bool)
A["oa_achado"] = A.index.map(achado).fillna(False).astype(int)
A["tem_funder"] = A.index.map(art.funders.map(lambda v: isinstance(v, list) and len(v) > 0)).fillna(False).astype(int)
A["tem_award"] = A.index.map(art.awards.map(lambda v: isinstance(v, list) and len(v) > 0)).fillna(False).astype(int)
dom = A.index.map(art.dominio).fillna("sem").astype(str)
for d_ in ["Health Sciences", "Life Sciences", "Physical Sciences", "Social Sciences"]: A["dom_" + d_.split()[0].lower()] = (dom == d_).astype(int)

# ---------------- perfil de declaração g (só incômodo) ----------------
e = pd.read_pickle(f"{D}/estratos_pu_{AM}.pkl").set_index("lattes")
A = A.join(e[["pq", "ano_doutorado"]], on="lattes")
sen = A.ano - A.ano_doutorado
A["g_pq"] = A.pq.fillna(False).astype(int)
A["g_sen_0_9"] = ((sen >= 0) & (sen < 10)).astype(int); A["g_sen_10"] = (sen >= 10).astype(int)
A["g_2000"] = ((A.ano >= 2000) & (A.ano <= 2009)).astype(int); A["g_2010"] = ((A.ano >= 2010) & (A.ano <= 2019)).astype(int)
A["g_2020"] = (A.ano >= 2020).astype(int); A["g_coord"] = A.frac_dono_resp
X_ = ["max_cos", "max_csls", "max_eq_n", "max_eq_fmem", "max_eq_faut", "algum_coord_autor", "n_dentro", "log_ncand",
      "min_abs_d_ini", "frac_desc_vazia", "log_n_autores", "n_autores_falta", "log_art_no_ano", "oa_achado", "tem_funder",
      "tem_award", "dom_health", "dom_life", "dom_physical", "dom_social"] + (["ingles"] if "ingles" in A else [])
G_ = ["g_pq", "g_sen_0_9", "g_sen_10", "g_2000", "g_2010", "g_2020", "g_coord"]
for c in X_ + G_: A[c] = pd.to_numeric(A[c], errors="coerce").astype(float).fillna(0.0)

# ---------------- ajuste fora da dobra ----------------
M = A[A.pode].copy(); print(f"artigos que podiam ser declarados: {len(M)} | declarados: {M.s.mean():.3f}", flush=True)
mu, sd = M[X_].mean(), M[X_].std().replace(0, 1)
Z = lambda df: ((df[X_] - mu) / sd).values
gref = M[G_].mean().values                                   # perfil de referência (média)
M["esc_xg"] = np.nan; M["esc_x"] = np.nan; M["esc_pimax"] = np.nan; coefs = []
modelos = {}
for fo in sorted(M.dobra.unique()):
    tr, te = M.dobra != fo, M.dobra == fo
    Xtr = np.hstack([Z(M[tr]), M.loc[tr, G_].values]); Xte = np.hstack([Z(M[te]), M.loc[te, G_].values])
    m = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, M.s[tr]); modelos[fo] = m
    M.loc[te, "esc_xg"] = m.predict_proba(Xte)[:, 1]
    Xref = np.hstack([Z(M[te]), np.tile(gref, (te.sum(), 1))]); M.loc[te, "esc_x"] = m.predict_proba(Xref)[:, 1]
    lp = np.log(np.clip(M.pi_max, 1e-6, 1 - 1e-6) / (1 - np.clip(M.pi_max, 1e-6, 1 - 1e-6))).values.reshape(-1, 1)
    mb = LogisticRegression(max_iter=1000).fit(lp[tr.values], M.s[tr]); M.loc[te, "esc_pimax"] = mb.predict_proba(lp[te.values])[:, 1]
    coefs.append(m.coef_[0])
L = []
for nome in ["esc_pimax", "esc_xg", "esc_x"]:
    L.append(dict(escore=nome, AUC=roc_auc_score(M.s, M[nome]), AP=average_precision_score(M.s, M[nome])))
mostra("artigo_auc_ap", pd.DataFrame(L).set_index("escore"))
mostra("artigo_coef", pd.Series(np.mean(coefs, 0), index=X_ + G_, name="coef padronizado (média das dobras)").to_frame())

# ---------------- placebo temporal ----------------
try:
    pa, _ = pd.read_pickle(f"{D}/placebos_pu_{AM}.pkl")
    pa = pa[pa.aid.isin(M.index)].copy()
    if "d_ini" not in pa: pa["d_ini"] = pa.ano - pa.ini
    for c in ["eq_fmem", "eq_faut", "coord_autor", "desc_vazia"]:
        if c not in pa: pa[c] = 0.0
    pa["log_ncand"] = 0.0
    B = resumo_candidatos(pa)
    for c in X_:
        if c not in B: B[c] = M.loc[B.index, c]                   # características do próprio artigo
    B["dobra"] = M.loc[B.index, "dobra"]; B["log_ncand"] = np.log1p(pa.groupby("aid").size())
    B["n_dentro"] = 0.0
    esc = np.zeros(len(B))
    for fo, m in modelos.items():
        k_ = (B.dobra == fo).values
        if k_.any(): esc[k_] = m.predict_proba(np.hstack([Z(B[k_]), np.tile(gref, (k_.sum(), 1))]))[:, 1]
    mostra("placebo_temporal", pd.DataFrame({"artigos": [len(B)], "esc_x placebo": [esc.mean()],
            "esc_x reais não declarados": [M[M.s == 0].esc_x.mean()], "esc_x reais declarados": [M[M.s == 1].esc_x.mean()]}))
except Exception as ex:
    print("placebo não rodou:", repr(ex))

# ---------------- recombinação com o par a par (D1 preservada) e faixas ----------------
A2 = M[["esc_x", "Q"]]
q = p[p.aid.isin(M.index)].merge(A2, left_on="aid", right_index=True)
# o escore "tem projeto" vem de um modelo de s; reescala-se pela razão entre a média de Q e a de esc_x, para que o nível
# agregado de vínculos continue o do modelo PU (só a ordem entre artigos muda)
esc_n = q.esc_x * (M.Q.mean() / M.esc_x.mean())
r = np.clip(esc_n / q.Q.clip(1e-6), 0, None)
q["pi_novo"] = np.clip(q[P] * r, 0, 0.999)
h1 = q[q.h == 1]
L = []
for nome, col in [("pi (par a par)", P), ("pi x P(tem)", "pi_novo")]:
    amax = q.groupby("aid")[col].max()
    for t in (0.5, 0.7, 0.8):
        mk = h1[col] >= t
        L.append(dict(modelo=nome, t_alto=t, artigos_atribui=(amax >= t).mean(), pares=int(mk.sum()),
                      precisao=h1.declarado[mk].mean() if mk.any() else np.nan,
                      revocacao=h1.declarado[mk].sum() / h1.declarado.sum()))
    y = h1.declarado.values; s_ = h1[col].values
    o_ = np.argsort(-s_); tp = np.cumsum(y[o_]); i = np.searchsorted(tp, 0.5 * tp[-1])
    L.append(dict(modelo=nome, t_alto="prec@rev0.5", precisao=tp[i] / (i + 1), AP=average_precision_score(y, s_)))
mostra("faixas_recombinado", pd.DataFrame(L).set_index(["modelo", "t_alto"]))
