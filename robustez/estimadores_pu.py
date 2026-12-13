"""estimadores_pu: comparação de estimadores PU sob SI-1 (protocolo §6.4).

Três estimadores, todos com a propensão dependendo só do estrato g do declarante (SI-1) e o vínculo de x:
  EN   Elkan–Noto por estrato (baseline didático, em duas etapas):
         classificador não tradicional s ~ x (logístico);  c_g = média de s_hat(x) nos pares declarados do estrato;
         pi = s_hat / c_g  (pode passar de 1: reporta-se a fração e corta-se em 1).
  SAR  SAR-EM (Bekker, Robberechts e Davis, 2019), por par: s_ij ~ Bernoulli(y_ij e_g), e_g = sigma(gamma' z_g),
         pi = sigma(beta' x). EM: E-passo w = P(y=1 | s, x, g); M-passo = dois logísticos ponderados.
  COP  modelo de duas etapas por cópia dos passos 7 a 9 (preenchimento da cópia p_g, completude k): c_g = k p_g,
         nos cenários k = 0,33; 0,45; 0,60 (SI-2 revisada, protocolo §6.3).
Mesma divisão por pesquisador (D4), mesmas features, mesmos placebos do p08.

Saídas, para cada estimador:
  c_g total e por estrato (ajuste em toda a amostra); vínculos por cópia (soma de pi a priori); fração de pi > 1 (EN);
  pi fora da dobra: MRR nos artigos declarados, AP e precisão x cobertura contra o rótulo do dono (cópias com declaração),
  placebos (pi médio).
Validação semissintética (R repetições, dois processos geradores, verdade tirada do ajuste COP com k = 0,45):
  G1 por cópia (o processo do COP);  G2 por par (o processo do SAR). Cada estimador é ajustado nos dois; mede-se o viés
  de c_g (total, coordenador, membro) e de vínculos por cópia.

Uso: python robustez/estimadores_pu.py [N] [--tag ""] [--R 3] [--sub 0 (pesquisadores, só para teste)]
"""
from vinculo import config as cfg
import argparse, os, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score
from vinculo.pu_comum import carrega, ajusta, GV

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.AMOSTRA); ap.add_argument("--tag", default="")
ap.add_argument("--R", type=int, default=3); ap.add_argument("--sub", type=int, default=0)
args = ap.parse_args(); N, T = args.N, args.tag; AM = cfg.rotulo(N)
D = cfg.D; SEED = cfg.SEED
KS = [0.33, 0.45, 0.60]
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

c = carrega(N, D, T); p = c.p
pa, pb = pd.read_pickle(f"{D}/placebos_pu_{T}{AM}.pkl")          # gerados pelo passo 9
if args.sub:   # só para teste rápido: subconjunto de pesquisadores, desenho recalculado
    keep = set(sorted(p.lattes.unique())[:args.sub])
    m = p.lattes.isin(keep).values
    p = p[m].reset_index(drop=True); X = c.X[m]
    cop = pd.Series(np.arange(p.pid.nunique()), index=p.pid.unique()); jc = cop[p.pid].values; nC = len(cop)
    copias = c.copias.loc[cop.index]; Z = c.Z[c.cop[cop.index].values]
    pa = pa[pa.lattes.isin(keep)]; pb = pb[pb.lattes.isin(keep) & pb.lattes_proj.isin(keep)]
else:
    X, Z, jc, nC, copias = c.X, c.Z, c.jc, c.nC, c.copias
s_obs = p.declarado.values.astype(float); h_obs = np.bincount(jc, s_obs, nC).clip(0, 1)
Zp = Z[jc]                                                        # estrato do declarante, por par
Xa, Xb = c.desenho(pa), c.desenho(pb)
cel = copias[GV].astype(str).agg("|".join, axis=1).values[jc]     # célula de estratos (EN)
log(f"pares {len(p)} | cópias {nC} | placebos {len(pa)} + {len(pb)}")

owners = np.array(sorted(p.lattes.unique()))
fold_of = pd.Series(np.random.default_rng(SEED).permutation(len(owners)) % 5, index=owners)
fp = fold_of[p.lattes].values; fc = fold_of[copias.lattes].values
fa = fold_of[pa.lattes].values; fb = fold_of[pb.lattes].values


# ---------------- estimadores ----------------
def logit_w(M, t, w, x0=None, l2=1e-4):
    """Logístico com alvo suave t em [0,1] e pesos w."""
    def f(b):
        q = expit(M @ b); q = np.clip(q, 1e-12, 1 - 1e-12)
        return (-(w * (t * np.log(q) + (1 - t) * np.log1p(-q))).sum() + l2 * b @ b,
                M.T @ (w * (q - t)) + 2 * l2 * b)
    return minimize(f, np.zeros(M.shape[1]) if x0 is None else x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000}).x


def est_en(s, wp):
    b = logit_w(X, s, wp)
    sh = expit(X @ b); lab = (s == 1) & (wp > 0)
    cg_glob = sh[lab].mean()
    cc = pd.Series(sh[lab]).groupby(cel[lab]).agg(["mean", "size"])
    cmap = cc["mean"].where(cc["size"] >= 30, cg_glob)               # célula com < 30 declarados: c global
    c_par = pd.Series(cel).map(cmap).fillna(cg_glob).values
    return dict(b=b, pred=lambda M, cp_: expit(M @ b) / cp_, c_par=c_par, nome="EN")


def est_sar(s, wp, it=30, tol=1e-7):
    b = logit_w(X, s, wp); b[0] += 2.0; g = np.zeros(Z.shape[1]); g[0] = -1.0   # início: pi ~ s_hat deslocado, e ~ 0,27
    ll0 = -np.inf
    for i in range(it):
        pi = expit(X @ b); e = expit(Zp @ g); q = np.clip(pi * e, 1e-12, 1 - 1e-12)
        ll = (wp * (s * np.log(q) + (1 - s) * np.log1p(-q))).sum()
        if ll - ll0 < tol * abs(ll): break
        ll0 = ll
        w = np.where(s == 1, 1.0, pi * (1 - e) / (1 - q))                 # E-passo: P(y=1 | s, x, g)
        b = logit_w(X, w, wp, b)                                         # M-passo do vínculo
        g = logit_w(Zp, s, wp * w, g)                                     # M-passo da propensão (entre os y=1 esperados)
    # o EM converge devagar (verossimilhança plana entre pi e e): termina-se pela mesma verossimilhança, com L-BFGS
    kb = X.shape[1]
    def f(th):
        b_, g_ = th[:kb], th[kb:]
        pi = expit(X @ b_); e = expit(Zp @ g_); q = np.clip(pi * e, 1e-12, 1 - 1e-12)
        ll = (wp * (s * np.log(q) + (1 - s) * np.log1p(-q))).sum()
        r = (1 - s) * q / (1 - q)
        return -ll, -np.concatenate([X.T @ (wp * (s - r) * (1 - pi)), Zp.T @ (wp * (s - r) * (1 - e))])
    rr = minimize(f, np.r_[b, g], jac=True, method="L-BFGS-B", options={"maxiter": 5000})
    b, g = rr.x[:kb], rr.x[kb:]
    return dict(b=b, g=g, iters=i, ok=rr.success, pred=lambda M, cp_=None: expit(M @ b), c_par=expit(Zp @ g), nome="SAR")


def est_cop(s, wp, wc, k):
    hh = np.bincount(jc, s, nC).clip(0, 1)
    b, g, ok = ajusta(k, X, Z, jc, nC, s, hh, wp, wc)
    return dict(b=b, g=g, pred=lambda M, cp_=None: expit(M @ b), c_par=k * expit(Z @ g)[jc], nome=f"COP k={k}")


def roda(nome, s, wp, wc):
    if nome == "EN": return est_en(s, wp)
    if nome == "SAR": return est_sar(s, wp)
    return est_cop(s, wp, wc, float(nome.split("=")[1]))


METODOS = ["EN", "SAR"] + [f"COP k={k}" for k in KS]


def resumo_c(F, pi, w=None):
    """c_g da população de vínculos: média da propensão ponderada por pi (por par)."""
    w = np.ones(len(pi)) if w is None else w
    out = {"c_total": np.average(F["c_par"], weights=pi * w)}
    for gv in ("g_coord", "g_coorte"):
        for val, idx in pd.Series(np.arange(len(pi))).groupby(copias[gv].values[jc]).indices.items():
            out[f"c[{val}]"] = np.average(F["c_par"][idx], weights=(pi * w)[idx])
    return out


# ---------------- ajuste em toda a amostra e fora da dobra ----------------
um_p, um_c = np.ones(len(p)), np.ones(nC)
R_ = []
for met in METODOS:
    F = roda(met, s_obs, um_p, um_c)
    pi_raw = F["pred"](X, F["c_par"]) if met == "EN" else F["pred"](X)
    pi = np.clip(pi_raw, 0, 1)
    lin = dict(metodo=met, frac_pi_acima_1=(pi_raw > 1).mean(), vinc_por_copia=np.bincount(jc, pi, nC).mean(),
               frac_copias_com_vinculo=(1 - np.exp(np.bincount(jc, np.log1p(-np.clip(pi, 0, 1 - 1e-9)), nC))).mean(),
               **resumo_c(F, pi))
    if met == "SAR": lin["iteracoes_EM"] = F["iters"]; lin["convergiu"] = F["ok"]
    # fora da dobra
    oof = np.zeros(len(p)); oa = np.zeros(len(pa)); ob = np.zeros(len(pb))
    for f in range(5):
        Ff = roda(met, s_obs, (fp != f).astype(float), (fc != f).astype(float))
        if met == "EN":
            cg_p = Ff["c_par"]                                           # c da célula, estimado no treino
            cel_c = pd.Series(cg_p[fp != f]).groupby(cel[fp != f]).first()
            oof[fp == f] = np.clip(Ff["pred"](X[fp == f], pd.Series(cel[fp == f]).map(cel_c).fillna(np.median(cg_p)).values), 0, 1)
            ca = np.median(cg_p)                                         # placebo: c mediano (sem célula própria)
            oa[fa == f] = np.clip(Ff["pred"](Xa[fa == f], ca), 0, 1); ob[fb == f] = np.clip(Ff["pred"](Xb[fb == f], ca), 0, 1)
        else:
            oof[fp == f] = Ff["pred"](X[fp == f]); oa[fa == f] = Ff["pred"](Xa[fa == f]); ob[fb == f] = Ff["pred"](Xb[fb == f])
    dec = pd.DataFrame({"aid": p.aid.values, "e": oof, "s": s_obs})
    dec = dec[dec.aid.isin(dec[dec.s == 1].aid)]
    dec["pos"] = dec.groupby("aid").e.rank(ascending=False, method="average")
    lin["MRR_declarados"] = (1 / dec[dec.s == 1].groupby("aid").pos.min()).mean()
    hm = h_obs[jc] == 1; y, sc = s_obs[hm], oof[hm]
    lin["AP_dono"] = average_precision_score(y, sc)
    for t in (0.7, 0.5, 0.3):
        mk = sc >= t; lin[f"n@{t}"] = int(mk.sum()); lin[f"prec@{t}"] = y[mk].mean() if mk.any() else np.nan; lin[f"rev@{t}"] = y[mk].sum() / y.sum()
    o_ = np.argsort(-sc); tp = np.cumsum(y[o_]); i_ = np.searchsorted(tp, 0.5 * tp[-1]); lin["prec@rev0.5"] = tp[i_] / (i_ + 1)
    lin["pi_placebo_temporal"], lin["pi_placebo_fora_autor"] = oa.mean(), ob.mean()
    lin["pi_nao_decl"] = oof[s_obs == 0].mean()
    R_.append(lin); log(met, {k: round(v, 3) for k, v in lin.items() if isinstance(v, float) and k in ("c_total", "vinc_por_copia", "MRR_declarados", "AP_dono", "pi_placebo_fora_autor", "frac_pi_acima_1")})

os.makedirs(cfg.RES, exist_ok=True)
r = pd.DataFrame(R_); r.to_csv(f"{cfg.RES}/estimadores_pu_{T}{AM}.csv", index=False)
pd.set_option("display.width", 250); print(r.set_index("metodo").T.round(4).to_string())

# ---------------- validação semissintética ----------------
rng = np.random.default_rng(SEED + 7)
V0 = est_cop(s_obs, um_p, um_c, 0.45)
pi_v = expit(X @ V0["b"]); pc_v = expit(Z @ V0["g"]); c_v = 0.45 * pc_v         # verdade
V = []
for ger in ("G1 por cópia", "G2 por par"):
    for rep in range(args.R):
        y = (rng.random(len(p)) < pi_v).astype(float)
        if ger.startswith("G1"):
            tem = np.bincount(jc, y, nC) > 0
            fill = (rng.random(nC) < pc_v) & tem
            s = y * fill[jc] * (rng.random(len(p)) < 0.45)
        else:
            s = y * (rng.random(len(p)) < c_v[jc])
        alvo = resumo_c(dict(c_par=c_v[jc]), y)                       # c verdadeiro entre os vínculos sorteados
        alvo_v = np.bincount(jc, y, nC).mean()
        for met in METODOS:
            F = roda(met, s, um_p, um_c)
            pi = np.clip(F["pred"](X, F["c_par"]) if met == "EN" else F["pred"](X), 0, 1)
            est = resumo_c(F, pi)
            V.append(dict(gerador=ger, rep=rep, metodo=met, alvo_c=alvo["c_total"], est_c=est["c_total"],
                          alvo_c_coord=alvo["c[coordenador]"], est_c_coord=est["c[coordenador]"],
                          alvo_c_membro=alvo["c[membro]"], est_c_membro=est["c[membro]"],
                          alvo_vinc=alvo_v, est_vinc=np.bincount(jc, pi, nC).mean()))
        log(ger, rep)
v = pd.DataFrame(V)
for a in ("c", "c_coord", "c_membro", "vinc"):
    v[f"vies_rel_{a}"] = v[f"est_{a}"] / v[f"alvo_{a}"] - 1
vv = v.groupby(["gerador", "metodo"]).mean(numeric_only=True).drop(columns="rep")
vv.to_csv(f"{cfg.RES}/estimadores_validacao_pu_{T}{AM}.csv")
print(vv[["alvo_c", "est_c", "vies_rel_c", "vies_rel_c_coord", "vies_rel_c_membro", "alvo_vinc", "est_vinc", "vies_rel_vinc"]].round(3).to_string())
