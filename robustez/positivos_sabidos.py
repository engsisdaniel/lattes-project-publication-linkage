"""Positivos sabidos unificados (amostra PU), para calibrar a propensão e validar o pi nos não declarados.

Origens (um par pode ter várias), sempre do ponto de vista do registro do DONO do artigo:
  dono        o próprio dono declarou (s = 1)                        -> é o rótulo a explicar, não positivo sabido
  irma        a cópia irmã do mesmo projeto declarou (melhoria 1)    -> declaração de outro membro
  fap_txt     mesmo nº FAPESP no artigo e na descrição do Lattes      -> escrito pelo pesquisador
  fap_bv      mesmo nº FAPESP no artigo e casado pela BV (só esse)    -> única origem externa ao Lattes
Positivo sabido K = irma OU fap_txt OU fap_bv (não depende da declaração do dono). Os pares FAPESP têm precisão < 1
(agradecimentos listam vários auxílios): ~0,6 [0,47; 0,85], e por isso cada análise sai também por origem.

A. Contagens por origem.
B. Propensão do dono a declarar um positivo sabido, nos registros que preencheram o campo (h = 1), com ajuste cruzado por
   metades de pesquisadores (D4): modelo SI-1 (s ~ g, k constante por perfil) x modelo SAR (s ~ g + x). Log-verossimilhança
   e AUC fora da metade, calibração por decil. Variante entre origens: ajusta na irmã e valida na FAPESP, e vice-versa.
C. O pi acha os vínculos que o dono NÃO declarou? Revocação em limiares e posição entre os candidatos do artigo (MRR),
   comparando com os pares declarados. IC por bootstrap de pesquisadores.
Uso: python robustez/positivos_sabidos.py [--pi pi_k0.8_cal] [--B 200]
"""
from vinculo import config as cfg
import argparse, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
from vinculo.pu_comum import carrega, GV
ap = argparse.ArgumentParser(); ap.add_argument("--pi", default="pi_k0.8_cal"); ap.add_argument("--B", type=int, default=200)
a = ap.parse_args(); P = a.pi
D = cfg.D; N = cfg.AMOSTRA; AM = cfg.rotulo(N); R = f"{cfg.RES}/positivos/{P}"; os.makedirs(R, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def mostra(nome, df): df.to_csv(f"{R}/{nome}.csv"); print(f"\n=== {nome}\n{df.round(4).to_string()}", flush=True)
rng = np.random.default_rng(20261213)
XF = ["cos", "csls3", "eq_n", "eq_fmem", "eq_faut", "coord_autor", "dentro", "d_ini", "log_ncand", "desc_vazia"]

c = carrega(N, D); p = c.p
o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "h", "dobra", P]]
p = p.merge(o, on=["aid", "pid"], suffixes=("", "_o"))
if "h_o" in p: p["h"] = p.h_o
irm = pd.read_pickle(f"{D}/decl_irmas_pu_{AM}.pkl")[["aid", "pid"]].drop_duplicates().assign(irma=True)
e1 = pd.read_pickle(f"{D}/financiamento/pares_E1_{P}.pkl")[["aid", "pid", "E1_bv", "E1_txt"]]
p = p.merge(irm, on=["aid", "pid"], how="left").merge(e1, on=["aid", "pid"], how="left")
p["irma"] = p.irma.fillna(False).astype(bool)
p["fap_txt"] = p.E1_txt.fillna(False).astype(bool); p["fap_bv"] = p.E1_bv.fillna(False).astype(bool) & ~p.fap_txt
p["K"] = p.irma | p.fap_txt | p.fap_bv
p["s"] = p.declarado.astype(int)
print(f"pares {len(p)} | positivos sabidos {int(p.K.sum())}", flush=True)
ORIG = [("irmã", p.irma), ("FAPESP texto", p.fap_txt), ("FAPESP só BV", p.fap_bv), ("qualquer (K)", p.K)]

# ---------------- A. contagens ----------------
L = []
for nome, m in ORIG:
    s_ = p[m]; h1 = s_[s_.h == 1]
    L.append({"origem": nome, "pares": len(s_), "pesquisadores": s_.lattes.nunique(), "não declarados pelo dono": int((s_.s == 0).sum()),
              "em registro h=1": len(h1), "P(dono declara | h=1)": h1.s.mean() if len(h1) else np.nan})
L.append({"origem": "referência: todos os pares h=1", "pares": int((p.h == 1).sum()), "P(dono declara | h=1)": p[p.h == 1].s.mean()})
mostra("A_contagens", pd.DataFrame(L).set_index("origem"))

# ---------------- B. propensão: k constante por perfil (SI-1) x e(x, g) (SAR) ----------------
K1 = p[p.K & (p.h == 1)].copy()
Gd = pd.get_dummies(K1[GV], drop_first=True).astype(float)
Xs = (K1[XF].astype(float) - K1[XF].astype(float).mean()) / K1[XF].astype(float).std().replace(0, 1)
K1["metade"] = K1.dobra % 2; y = K1.s.values
def ll(y_, q): q = np.clip(q, 1e-6, 1 - 1e-6); return (y_ * np.log(q) + (1 - y_) * np.log(1 - q)).sum()
def cruzado(Xm, treino_mask=None, teste_mask=None):
    out = np.full(len(K1), np.nan)
    for H in (0, 1):
        tr = (K1.metade != H).to_numpy().copy(); te = (K1.metade == H).to_numpy().copy()
        if treino_mask is not None: tr &= treino_mask
        if teste_mask is not None: te &= teste_mask
        if tr.sum() < 20 or len(set(y[tr])) < 2 or te.sum() == 0: continue
        m = LogisticRegression(C=1.0, max_iter=5000).fit(Xm[tr], y[tr]); out[te] = m.predict_proba(Xm[te])[:, 1]
    return out
XG, XGX = Gd.values, np.hstack([Gd.values, Xs.values])
L = []; cal = {}
for nome, trm, tem in [("todas as origens", None, None),
                       ("ajusta irmã -> valida FAPESP", K1.irma.to_numpy().copy(), (K1.fap_txt | K1.fap_bv).to_numpy().copy()),
                       ("ajusta FAPESP -> valida irmã", (K1.fap_txt | K1.fap_bv).to_numpy().copy(), K1.irma.to_numpy().copy()),
                       ("ajusta tudo -> valida FAPESP só BV", None, K1.fap_bv.to_numpy().copy())]:
    q0 = cruzado(XG, trm, tem); q1 = cruzado(XGX, trm, tem); ok = ~np.isnan(q0) & ~np.isnan(q1)
    if ok.sum() < 10: L.append({"desenho": nome, "pares validados": int(ok.sum())}); continue
    L.append({"desenho": nome, "pares validados": int(ok.sum()), "declarados": int(y[ok].sum()),
              "loglik k por perfil (SI-1)": ll(y[ok], q0[ok]), "loglik e(x,g) (SAR)": ll(y[ok], q1[ok]),
              "ganho por par": (ll(y[ok], q1[ok]) - ll(y[ok], q0[ok])) / ok.sum(),
              "AUC SI-1": roc_auc_score(y[ok], q0[ok]) if 0 < y[ok].sum() < ok.sum() else np.nan,
              "AUC SAR": roc_auc_score(y[ok], q1[ok]) if 0 < y[ok].sum() < ok.sum() else np.nan})
    if nome == "todas as origens": cal = pd.DataFrame({"e_prev": q1[ok], "s": y[ok]})
mostra("B_propensao_cruzada", pd.DataFrame(L).set_index("desenho"))
if len(cal):
    cal["decil"] = pd.qcut(cal.e_prev, 5, duplicates="drop")
    mostra("B_calibracao_e", cal.groupby("decil", observed=True).agg(pares=("s", "size"), e_previsto=("e_prev", "mean"), taxa_observada=("s", "mean")))
m_all = LogisticRegression(C=1.0, max_iter=5000).fit(XGX, y)
mostra("B_coef_e", pd.Series(m_all.coef_[0][-len(XF):], index=XF, name="coef padronizado (x)").to_frame())

# ---------------- C. o pi acha os vínculos não declarados? ----------------
p["rank"] = p.groupby("aid")[P].rank(ascending=False, method="average")
grp = p.groupby("lattes").indices; labs = list(grp.keys())
def resumo(mask):
    s_ = p[mask]
    r = {"pares": len(s_), "pi médio": s_[P].mean(), "rev@0.5": (s_[P] >= 0.5).mean(), "rev@0.7": (s_[P] >= 0.7).mean(),
         "MRR no artigo": (1 / s_["rank"]).mean(), "top-1 no artigo": (s_["rank"] <= 1).mean()}
    return r
G = [("declarados pelo dono", p.s == 1), ("K não declarados pelo dono", p.K & (p.s == 0)),
     ("  irmã, não declarados", p.irma & (p.s == 0)), ("  FAPESP texto, não declarados", p.fap_txt & (p.s == 0)),
     ("  FAPESP só BV, não declarados", p.fap_bv & (p.s == 0)), ("K declarados pelo dono", p.K & (p.s == 1)),
     ("K não declarados, sem coautor-membro", p.K & (p.s == 0) & (p.eq_n == 0)),
     ("declarados, sem coautor-membro", (p.s == 1) & (p.eq_n == 0)), ("todos os pares (acaso)", np.ones(len(p), bool))]
L = []
for nome, m in G:
    r = resumo(np.asarray(m)); bs = []
    if nome in ("declarados pelo dono", "K não declarados pelo dono"):
        mm = np.asarray(m)
        for _ in range(a.B):
            ix = np.concatenate([grp[l] for l in rng.choice(labs, len(labs))]); ix = ix[mm[ix]]
            bs.append((p[P].values[ix] >= 0.5).mean() if len(ix) else np.nan)
        r["rev@0.5 IC95"] = f"[{np.nanquantile(bs, .025):.3f}; {np.nanquantile(bs, .975):.3f}]"
    L.append({"grupo": nome, **r})
mostra("C_pi_nos_positivos", pd.DataFrame(L).set_index("grupo"))
p[p.K][["aid", "pid", "lattes", "s", "h", "irma", "fap_txt", "fap_bv", P]].to_pickle(f"{D}/financiamento/positivos_sabidos_{P}.pkl")
print("\nconjunto salvo em", f"{D}/financiamento/positivos_sabidos_{P}.pkl")
