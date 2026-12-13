"""propensao_si1: propensão a declarar por estrato (c_g) sob SI-1, sem rotulagem manual, com validação semissintética.

Modelo (protocolo §6.1, decomposição em duas etapas; completude dada a declaração = 1, isto é, SI-2 na cópia):
  vínculo:     y_ij ~ Bernoulli(pi_ij),  pi_ij = sigma(beta' x_ij)          x: features do par (pipeline/p06_features.py)
  preenchimento: a cópia j com >= 1 vínculo entre seus candidatos tem o campo preenchido com prob. p_g = sigma(gamma' z_g),
                 z_g: estrato do declarante (coordenador, PQ, senioridade no início, coorte do início) — SI-1
  observado:   h_j = 1 (alguma declaração) => s_ij = y_ij;   h_j = 0 => nada declarado
Verossimilhança por cópia:  h_j=1: ln p_g + sum_i [s ln pi + (1-s) ln(1-pi)]      h_j=0: ln(1 - p_g Q_j),  Q_j = 1 - prod_i (1 - pi_ij)
Então c_g = P(s=1 | y=1, g) = p_g.  O ajuste é conjunto (beta, gamma) por máxima verossimilhança.

Validações:
  V1 (ocultação): esconde todas as declarações de cópias declaradas com prob. 1 - kappa_g conhecida; espera-se
      p_g(ocultado) ~ kappa_g * p_g(original) e o total estimado de vínculos (sum pi) inalterado.
  V2 (paramétrica): simula y e h a partir do modelo ajustado e verifica se o ajuste recupera p_g e o total.
  V3 (violação de SI-1): na simulação, o preenchimento passa a depender do vínculo mais forte da cópia; mede o viés.
IC por bootstrap de pesquisadores (D4).

Uso: python robustez/propensao_si1.py [N] [--B 50] [--R 5]
"""
from vinculo import config as cfg
import argparse, os, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log1p

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.AMOSTRA)
ap.add_argument("--B", type=int, default=50); ap.add_argument("--R", type=int, default=5)
args = ap.parse_args()
D = cfg.D; SEED = cfg.SEED
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

p = pd.read_pickle(f"{D}/feat_pu_{cfg.rotulo(args.N)}.pkl")
e = pd.read_pickle(f"{D}/estratos_pu_{cfg.rotulo(args.N)}.pkl").set_index("lattes")
p = p.join(e, on="lattes")

# ---------------- estratos g (por cópia) ----------------
sen = p.ini - p.ano_doutorado
p["g_sen"] = np.select([sen.isna() | (sen < 0), sen < 10], ["antes do dout.", "0-9 anos"], "10+ anos")   # sem doutorado: 3 cópias, unidas a "antes"
p["g_coorte"] = pd.cut(p.ini, [0, 1999, 2009, 2019, 3000], labels=["até 1999", "2000-09", "2010-19", "2020+"]).astype(str)
p["g_coord"] = np.where(p.dono_resp.fillna(False).astype(bool), "coordenador", "membro")
p["g_pq"] = np.where(p.pq, "PQ", "não PQ")
GV = ["g_coord", "g_pq", "g_sen", "g_coorte"]

# ---------------- matrizes ----------------
NUM = ["cos", "csls3", "desc_vazia", "dentro", "fim_imputado", "dur", "eq_n", "eq_fmem", "eq_faut", "eq_unitaria", "coord_autor", "log_ncand"]
X = p[NUM].astype(float).values
X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
cat = pd.get_dummies(pd.DataFrame({c: p[c].clip(-3, 10).astype(int).astype(str) for c in ("d_ini", "d_fim")}), drop_first=True).astype(float).values
X = np.hstack([np.ones((len(p), 1)), X, cat])
cop = pd.Series(np.arange(p.pid.nunique()), index=p.pid.unique())
jc = cop[p.pid].values; nC = len(cop)
copias = p.groupby("pid", sort=False).agg(lattes=("lattes", "first"), **{c: (c, "first") for c in GV})
copias = copias.loc[cop.index]
Z = pd.get_dummies(copias[GV], drop_first=True).astype(float)
ZN = ["intercepto"] + list(Z.columns)
Z = np.hstack([np.ones((nC, 1)), Z.values])
s_obs = p.declarado.values.astype(float)
own_c = copias.lattes.values
log(f"pares {len(p)} | cópias {nC} | features {X.shape[1]} | parâmetros de estrato {Z.shape[1]}")


def nll(theta, Xm, Zm, jcm, s, h, nc, w_par=None, w_cop=None):
    kb = Xm.shape[1]; b, g = theta[:kb], theta[kb:]
    eta = Xm @ b; pi = expit(eta); pc = expit(Zm @ g)
    l1m = np.log1p(-np.clip(pi, 0, 1 - 1e-12))                                   # ln(1 - pi)
    wp = np.ones(len(s)) if w_par is None else w_par; wc = np.ones(nc) if w_cop is None else w_cop
    lnR = np.bincount(jcm, l1m, nc); R = np.exp(lnR); Q = 1 - R
    den = np.clip(1 - pc * Q, 1e-12, None)
    hp = h[jcm]
    # cópias declaradas: ln p + sum [s ln pi + (1-s) ln(1-pi)];  não declaradas: ln(1 - p Q)
    ll_par = np.where(hp == 1, s * np.log(np.clip(pi, 1e-12, None)) + (1 - s) * l1m, 0.0)
    ll = (wp * ll_par).sum() + (wc * np.where(h == 1, np.log(np.clip(pc, 1e-12, None)), np.log(den))).sum()
    # gradiente
    gp = np.where(hp == 1, s - pi, -(pc * R / den)[jcm] * pi)
    gb = Xm.T @ (wp * gp)
    gcop = np.where(h == 1, 1 - pc, -Q * pc * (1 - pc) / den)
    gg = Zm.T @ (wc * gcop)
    return -ll, -np.concatenate([gb, gg])


def ajusta(s, h, w_par=None, w_cop=None, x0=None):
    th0 = np.zeros(X.shape[1] + Z.shape[1]) if x0 is None else x0
    r = minimize(nll, th0, args=(X, Z, jc, s, h, nC, w_par, w_cop), jac=True, method="L-BFGS-B",
                 options={"maxiter": 2000})
    th = r.x; b, g = th[:X.shape[1]], th[X.shape[1]:]
    pi = expit(X @ b); pc = expit(Z @ g)
    Q = 1 - np.exp(np.bincount(jc, np.log1p(-np.clip(pi, 0, 1 - 1e-12)), nC))
    return dict(theta=th, pi=pi, pc=pc, Q=Q, ok=r.success, it=r.nit)


h_obs = np.bincount(jc, s_obs, nC).clip(0, 1)
F = ajusta(s_obs, h_obs); log("ajuste completo", "convergiu" if F["ok"] else "NÃO convergiu", F["it"], "iterações")


def resumo(fit, s, h, w_cop=None):
    """Por estrato: cópias, taxa ingênua de cópias declaradas, c_g estimado, frações de cópias com vínculo e vínculos por cópia."""
    df = copias[GV].copy(); df["h"] = h; df["c"] = fit["pc"]; df["Q"] = fit["Q"]
    df["s"] = np.bincount(jc, s, nC); df["pi"] = np.bincount(jc, fit["pi"], nC)
    df["w"] = 1.0 if w_cop is None else w_cop
    out = []
    for gv in ["total"] + GV:
        grp = df.assign(total="total").groupby(gv)
        for k, d in grp:
            w = d.w
            if w.sum() == 0: continue   # estrato ausente nesta réplica do bootstrap
            out.append(dict(estrato=gv, valor=k, copias=int(len(d)), decl_ingenua=np.average(d.h, weights=w),
                            c_g=np.average(d.c, weights=w * d.Q) if (w * d.Q).sum() > 0 else np.nan,
                            frac_com_vinculo=np.average(d.Q, weights=w), vinc_por_copia_ingenuo=np.average(d.s, weights=w),
                            vinc_por_copia_corrigido=np.average(d.pi, weights=w)))
    return pd.DataFrame(out)


base = resumo(F, s_obs, h_obs)
log("estimativas pontuais:\n" + base.round(3).to_string(index=False))

# ---------------- bootstrap por pesquisador ----------------
rng = np.random.default_rng(SEED)
owners = np.unique(own_c); oi = pd.Series(np.arange(len(owners)), index=owners)
oc_cop = oi[own_c].values; oc_par = oc_cop[jc]
BS = []
for b in range(args.B):
    wo = np.bincount(rng.integers(0, len(owners), len(owners)), minlength=len(owners)).astype(float)
    fb = ajusta(s_obs, h_obs, w_par=wo[oc_par], w_cop=wo[oc_cop], x0=F["theta"])
    BS.append(resumo(fb, s_obs, h_obs, w_cop=wo[oc_cop]).assign(rep=b))
    if b % 10 == 0: log("bootstrap", b)
if BS:
    bs = pd.concat(BS)
    ic = bs.groupby(["estrato", "valor"])[["c_g", "frac_com_vinculo", "vinc_por_copia_corrigido"]].quantile([0.025, 0.975]).unstack()
    ic.columns = [f"{a}_{'lo' if q < 0.5 else 'hi'}" for a, q in ic.columns]
    base = base.merge(ic.reset_index(), on=["estrato", "valor"], how="left")
os.makedirs(cfg.RES, exist_ok=True)
base.to_csv(f"{cfg.RES}/propensao_pu_{cfg.rotulo(args.N)}.csv", index=False)
coef = pd.DataFrame({"param": ["(int.)"] + NUM + [f"d_{i}" for i in range(cat.shape[1])] + ZN, "valor": F["theta"]})
coef.to_csv(f"{cfg.RES}/propensao_pu_{cfg.rotulo(args.N)}_coef.csv", index=False)

# ---------------- V1: ocultação de cópias declaradas ----------------
KAPPA = {"coordenador": 0.5, "membro": 0.8}   # fração mantida, diferente por estrato para testar a separação
V = []
dec_c = np.flatnonzero(h_obs == 1)
for r in range(args.R):
    kap = copias.g_coord.map(KAPPA).values
    some = np.zeros(nC, bool); some[dec_c] = rng.random(len(dec_c)) > kap[dec_c]
    s1 = np.where(some[jc], 0.0, s_obs); h1 = np.where(some, 0.0, h_obs)
    f1 = ajusta(s1, h1, x0=F["theta"]); r1 = resumo(f1, s1, h1)
    for gv in ["coordenador", "membro"]:
        a0 = base.query("estrato=='g_coord' and valor==@gv").iloc[0]; a1 = r1.query("estrato=='g_coord' and valor==@gv").iloc[0]
        V.append(dict(validacao="V1 ocultação", rep=r, estrato=gv, alvo_c=KAPPA[gv] * a0.c_g, estimado_c=a1.c_g,
                      alvo_vinc=a0.vinc_por_copia_corrigido, estimado_vinc=a1.vinc_por_copia_corrigido))
    log("V1", r)

# ---------------- V2 e V3: simulação a partir do modelo ajustado ----------------
for nome, viola in [("V2 paramétrica", False), ("V3 SI-1 violada", True)]:
    for r in range(args.R):
        y = (rng.random(len(p)) < F["pi"]).astype(float)
        tem = np.bincount(jc, y, nC) > 0
        pf = F["pc"].copy()
        if viola:   # preenche mais quem tem o vínculo mais forte (artigo central ao projeto)
            mx = pd.Series(np.where(y == 1, F["pi"], 0)).groupby(jc).max().reindex(range(nC), fill_value=0).values
            pf = np.clip(pf * (0.5 + mx), 0, 1)
        h2 = (tem & (rng.random(nC) < pf)).astype(float); s2 = y * h2[jc]
        f2 = ajusta(s2, h2, x0=F["theta"]); r2 = resumo(f2, s2, h2)
        verd_c = pd.Series(np.where(tem, pf, np.nan)).groupby(copias.g_coord.values).mean()
        verd_v = pd.Series(np.bincount(jc, y, nC)).groupby(copias.g_coord.values).mean()
        for gv in ["coordenador", "membro"]:
            a2 = r2.query("estrato=='g_coord' and valor==@gv").iloc[0]
            V.append(dict(validacao=nome, rep=r, estrato=gv, alvo_c=verd_c[gv], estimado_c=a2.c_g,
                          alvo_vinc=verd_v[gv], estimado_vinc=a2.vinc_por_copia_corrigido))
        log(nome, r)
v = pd.DataFrame(V); v.to_csv(f"{cfg.RES}/propensao_pu_{cfg.rotulo(args.N)}_validacao.csv", index=False)
vs = v.groupby(["validacao", "estrato"])[["alvo_c", "estimado_c", "alvo_vinc", "estimado_vinc"]].mean()
vs["vies_rel_c"] = vs.estimado_c / vs.alvo_c - 1; vs["vies_rel_vinc"] = vs.estimado_vinc / vs.alvo_vinc - 1
log("validação (médias sobre repetições):\n" + vs.round(3).to_string())
