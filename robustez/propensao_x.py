"""propensao_x: estimador sob SI-1′ (protocolo §6.1, revisão de 13/12/2026), com limites por Gamma e validação G3.

SI-1′: e(x, g) = P(s=1 | y=1, x, g) depende do estrato g e de atributos de saliência do par, e é a mesma nos positivos
sabidos (pares declarados por uma cópia irmã, melhoria 1) e nos demais vínculos.
Estrutura (a do modelo por cópia, passos 7 a 9): e(x, g) = p_g k(x, g).
  preenchimento p_g: a cópia com vínculo preenche o campo com prob. que depende só de g (estimada pela verossimilhança);
  completude k(x, g): na cópia preenchida, cada vínculo é declarado com prob. k(x, g), estimada nos positivos sabidos
     de cópias do dono que preencheram o campo (T2 do passo 13).
     g: coordenador/membro, PQ, início 2010+ (a amostra é pequena); saliência: dentro, eq_faut, csls3.
  Por que não estimar e(x, g) direto (SAR com propensão dada): e ~ 0,05 na maioria dos pares, e dividir por ela deixa
  pi mal determinado (a verossimilhança de s = 0 quase não informa). k ~ 0,45 é bem condicionado.
  Incerteza de k: bootstrap de cópias dos positivos sabidos, propagado aos totais (--Be réplicas).
  Fora da dobra (D4): a propensão e o vínculo de cada dobra são ajustados sem os pesquisadores da dobra.
Limites (identificação parcial): completude verdadeira em [k_hat / G, G k_hat] (cortada em 1), G = 1,25; 1,5; 2.
  Totais: pior caso com escala uniforme (k_hat / G dá o máximo, G k_hat o mínimo).
  Razões da RQ2 (vínculos por cópia, grupo A / grupo B): pior caso com escala oposta nos dois grupos.
Validação G3: verdade = (pi, e) deste ajuste, que viola a SI-1 como nos dados. Compara EN, SAR, COP k=0,45 e este
estimador, com a completude reestimada em vínculos simulados de cópias preenchidas (caso ideal: sem viés de seleção).
Uso: python robustez/propensao_x.py [--tag sup] [--Be 30] [--R 3] [--sub 0]
"""
from vinculo import config as cfg
import sys, argparse, time
import numpy as np, pandas as pd
ap0 = argparse.ArgumentParser(); ap0.add_argument("--tag", default="sup"); ap0.add_argument("--Be", type=int, default=30)
ap0.add_argument("--R", type=int, default=3); ap0.add_argument("--sub", type=int, default=0)
a0 = ap0.parse_args()
sys.argv = [sys.argv[0], str(cfg.AMOSTRA), "--tag", a0.tag, "--R", "0", "--sub", str(a0.sub)]
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "estimadores_pu.py")).read()
exec(src[:src.index("# ---------------- ajuste em toda a amostra")])      # dados, dobras, EN, SAR, COP, resumo_c
from scipy.optimize import minimize
from scipy.special import expit
from vinculo.pu_comum import ajusta
from sklearn.metrics import average_precision_score
GAMMAS = [1.25, 1.5, 2.0]
um_p, um_c = np.ones(len(p)), np.ones(nC)

# ---------------- desenho da propensão ----------------
SAL = ["dentro", "eq_faut", "csls3"]
gp = pd.DataFrame({"coord": copias.g_coord.values[jc] == "coordenador", "pq": copias.g_pq.values[jc] == "PQ",
                   "recente": p.ini.values >= 2010}).astype(float)
S = p[SAL].astype(float); S = (S - S.mean()) / S.std(ddof=0)
E = np.column_stack([np.ones(len(p)), gp.values, S.values])
ENOMES = ["intercepto", "coordenador", "PQ", "início 2010+"] + SAL
j = pd.read_pickle(f"{D}/decl_irmas_pu_{AM}.pkl")[["aid", "pid"]]
kp_all = p.reset_index().merge(j, on=["aid", "pid"])["index"].values
kp = kp_all[h_obs[jc[kp_all]] == 1]                                 # completude: só cópias do dono que preencheram
log(f"positivos sabidos {len(kp_all)} | em cópias preenchidas {len(kp)} ({len(np.unique(p.pid.values[kp]))} cópias)")


def fit_e(idx, l2=1.0):
    """Propensão nos positivos sabidos idx (y = 1); L2 moderado: amostra pequena."""
    y = s_obs[idx]; M = E[idx]
    def f(a):
        q = np.clip(expit(M @ a), 1e-9, 1 - 1e-9)
        return -(y * np.log(q) + (1 - y) * np.log1p(-q)).sum() + l2 * a[1:] @ a[1:], M.T @ (q - y) + 2 * l2 * np.r_[0, a[1:]]
    return minimize(f, np.zeros(E.shape[1]), jac=True, method="L-BFGS-B").x


def fit_pi(k, s, wp, x0=None, wc=None):
    """Modelo por cópia com completude por par k (vetor): devolve (beta, gamma)."""
    hh = np.bincount(jc, s, nC).clip(0, 1); wc = np.bincount(jc, wp, nC).clip(0, 1) if wc is None else wc
    b, g, ok = ajusta(np.clip(k, 1e-6, 1), X, Z, jc, nC, s, hh, wp, wc, x0=x0)
    return np.r_[b, g]


def pe(th, k):
    """pi e propensão total e = p_g k, a partir de theta = (beta, gamma)."""
    return expit(X @ th[:X.shape[1]]), expit(Z @ th[X.shape[1]:])[jc] * k


def grupos():
    return {"coordenador/membro": copias.g_coord.values == "coordenador", "PQ/não PQ": copias.g_pq.values == "PQ",
            "início até 2009/2010+": p.groupby("pid", sort=False).ini.first().loc[copias.index].values < 2010}


GR = grupos()


def totais(pi, e):
    vc = np.bincount(jc, pi, nC)
    out = dict(vinc_por_copia=vc.mean(), c_total=np.average(e, weights=pi),
               c_coord=np.average(e[gp.coord.values == 1], weights=pi[gp.coord.values == 1]),
               c_membro=np.average(e[gp.coord.values == 0], weights=pi[gp.coord.values == 0]))
    for nm, m in GR.items(): out[f"razao {nm}"] = vc[m].mean() / vc[~m].mean()
    return out


# ---------------- ajuste principal ----------------
a_hat = fit_e(kp); k_hat = expit(E @ a_hat)
b_hat = fit_pi(k_hat, s_obs, um_p); pi_hat, e_hat = pe(b_hat, k_hat)
T = totais(pi_hat, e_hat) | dict(k_medio=np.average(k_hat, weights=pi_hat))
log("completude k(x, g):", dict(zip(ENOMES, np.round(a_hat, 2))))
log("SI-1′:", {k: round(v, 3) for k, v in T.items()})
rng = np.random.default_rng(SEED + 15)
cps = p.pid.values[kp]; idx_c = pd.Series(np.arange(len(kp))).groupby(cps).indices; Lc = list(idx_c)
BS = []
for bb in range(a0.Be):
    ii = kp[np.concatenate([idx_c[c_] for c_ in rng.choice(Lc, len(Lc))])]
    kb = expit(E @ fit_e(ii)); th = fit_pi(kb, s_obs, um_p, b_hat); pib, eb = pe(th, kb)
    BS.append(totais(pib, eb) | dict(k_medio=np.average(kb, weights=pib)))
BS = pd.DataFrame(BS)

# ---------------- comparação com os estimadores sob SI-1 ----------------
linhas = [dict(metodo="SI-1′ (propensão dos positivos sabidos)", **T, **{f"{k}_lo": BS[k].quantile(.025) for k in T}, **{f"{k}_hi": BS[k].quantile(.975) for k in T})]
for met in ["EN", "SAR", "COP k=0.45"]:
    F = roda(met, s_obs, um_p, um_c)
    pi = np.clip(F["pred"](X, F["c_par"]) if met == "EN" else F["pred"](X), 0, 1)
    linhas.append(dict(metodo=met + " (SI-1)", **totais(pi, F["c_par"])))
log("comparação pronta")

# ---------------- fora da dobra: ranking, precisão, placebos ----------------
oof = np.zeros(len(p)); oa = np.zeros(len(pa)); ob = np.zeros(len(pb)); fk = fp[kp]
for f in range(5):
    kf = expit(E @ fit_e(kp[fk != f])); bf = fit_pi(kf, s_obs, (fp != f).astype(float), b_hat, (fc != f).astype(float))[:X.shape[1]]
    oof[fp == f] = expit(X[fp == f] @ bf); oa[fa == f] = expit(Xa[fa == f] @ bf); ob[fb == f] = expit(Xb[fb == f] @ bf)
dec = pd.DataFrame({"aid": p.aid.values, "e": oof, "s": s_obs}); dec = dec[dec.aid.isin(dec[dec.s == 1].aid)]
dec["pos"] = dec.groupby("aid").e.rank(ascending=False, method="average")
hm = h_obs[jc] == 1; y, sc = s_obs[hm], oof[hm]; o_ = np.argsort(-sc); tp = np.cumsum(y[o_]); i_ = np.searchsorted(tp, 0.5 * tp[-1])
linhas[0].update(MRR_declarados=(1 / dec[dec.s == 1].groupby("aid").pos.min()).mean(), AP_dono=average_precision_score(y, sc),
                 prec_rev05=tp[i_] / (i_ + 1), pi_placebo_temporal=oa.mean(), pi_placebo_fora_autor=ob.mean())
log("fora da dobra pronto")

# ---------------- limites por Gamma ----------------
LIM = []
for G in GAMMAS:
    hi = totais(*pe(fit_pi(k_hat / G, s_obs, um_p, b_hat), np.clip(k_hat / G, 0, 1)))
    lo = totais(*pe(fit_pi(np.clip(k_hat * G, 0, 1), s_obs, um_p, b_hat), np.clip(k_hat * G, 0, 1)))
    lin = dict(Gamma=G, vinc_por_copia_lo=lo["vinc_por_copia"], vinc_por_copia_hi=hi["vinc_por_copia"],
               c_total_lo=lo["c_total"], c_total_hi=hi["c_total"])
    for nm, m in GR.items():
        mp = m[jc]
        r = []
        for sa, sb in ((1 / G, G), (G, 1 / G)):        # grupo A com e/G e B com eG, e o oposto
            kk = np.clip(np.where(mp, k_hat * sa, k_hat * sb), 0, 1)
            r.append(totais(*pe(fit_pi(kk, s_obs, um_p, b_hat), kk))[f"razao {nm}"])
        lin[f"razao {nm}_lo"], lin[f"razao {nm}_hi"] = min(r), max(r)
    LIM.append(lin); log("limites Gamma", G)

# ---------------- validação G3 ----------------
V = []
for rep in range(a0.R):
    y_ = (rng.random(len(p)) < pi_hat).astype(float)
    fill = (rng.random(nC) < expit(Z @ b_hat[X.shape[1]:])) & (np.bincount(jc, y_, nC) > 0)
    s_ = y_ * fill[jc] * (rng.random(len(p)) < k_hat)
    alvo = totais(pi_hat, e_hat) | dict(vinc_por_copia=np.bincount(jc, y_, nC).mean(), c_total=s_.sum() / y_.sum())
    kp_ = rng.choice(np.flatnonzero((y_ == 1) & fill[jc]), len(kp), replace=False)   # positivos sabidos simulados, em cópias preenchidas
    s_save = s_obs.copy(); s_obs[:] = s_                                  # fit_e lê s_obs
    kk = expit(E @ fit_e(kp_)); est = {"SI-1′": totais(*pe(fit_pi(kk, s_, um_p, b_hat), kk))}
    for met in ["EN", "SAR", "COP k=0.45"]:
        F = roda(met, s_, um_p, um_c); pi_m = np.clip(F["pred"](X, F["c_par"]) if met == "EN" else F["pred"](X), 0, 1)
        est[met] = totais(pi_m, F["c_par"])
    s_obs[:] = s_save
    for met, t_ in est.items():
        V.append(dict(rep=rep, metodo=met, alvo_c=alvo["c_total"], est_c=t_["c_total"], alvo_vinc=alvo["vinc_por_copia"],
                      est_vinc=t_["vinc_por_copia"], alvo_razao_coord=alvo["razao coordenador/membro"], est_razao_coord=t_["razao coordenador/membro"]))
    log("G3", rep)
V = pd.DataFrame(V)
for a in ("c", "vinc", "razao_coord"): V[f"vies_rel_{a}"] = V[f"est_{a}"] / V[f"alvo_{a}"] - 1

pd.set_option("display.width", 250)
r = pd.DataFrame(linhas); l = pd.DataFrame(LIM); v = V.groupby("metodo").mean(numeric_only=True).drop(columns="rep")
pd.DataFrame({"param": ENOMES, "coef": a_hat}).to_csv(f"{cfg.RES}/si1linha_completude_pu_{a0.tag}{AM}.csv", index=False)
r.to_csv(f"{cfg.RES}/si1linha_pu_{a0.tag}{AM}.csv", index=False); l.to_csv(f"{cfg.RES}/si1linha_limites_pu_{a0.tag}{AM}.csv", index=False)
v.to_csv(f"{cfg.RES}/si1linha_validacao_G3_pu_{a0.tag}{AM}.csv")
print(r.set_index("metodo").T.round(4).to_string()); print(l.round(3).T.to_string()); print(v.round(3).to_string())
