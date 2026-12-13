"""sensibilidade_si2: sensibilidade de SI-2 (completude da cópia preenchida) e testes placebo.

Extensão do modelo do passo 7: na cópia preenchida, cada vínculo é declarado com probabilidade k (completude).
  h_j=1: ln p_g + sum_i [ s ln(k pi) + (1-s) ln(1 - k pi) ]       h_j=0: ln(1 - p_g (1 - prod_i (1 - k pi_ij)))
  c_g = P(s=1 | y=1, g) = k p_g.
k NÃO é identificado pelos dados (o produto k*pi é o que a declaração observa); por isso entra como cenário fixo:
k = 1 (SI-2 exata, passo 7), 0,8, 0,6 e 0,4.

Placebos (pares que NÃO podem ser vínculo; só checagem, nunca treino):
  (a) temporal: artigo do próprio pesquisador publicado de 3 a 6 anos antes do início do projeto (fora do bloqueio).
      O modelo nunca viu esse trecho do tempo: as features de tempo caem no limite admitido (artigo 1 ano antes do
      início), de modo que o placebo mede quanto texto e equipe, somados à correção, empurram o par para cima.
  (b) fora do autor: artigo do pesquisador A e projeto do pesquisador B, ano dentro da janela do projeto,
      sem coautor-membro em comum. Tempo e texto realistas; equipe nula por construção.
Para cada cenário: pi corrigido médio nos placebos, comparado ao dos pares reais.

Uso: python robustez/sensibilidade_si2.py [N] [--B 20]
"""
from vinculo import config as cfg
import argparse, os, time
import duckdb, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from vinculo.equipe import features_equipe, cos_pares
from vinculo.pu_comum import sorteia_fora_autor

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.AMOSTRA); ap.add_argument("--B", type=int, default=20)
args = ap.parse_args()
D = cfg.D; SEED = cfg.SEED; N = args.N; AM = cfg.rotulo(N)
KS = [1.0, 0.8, 0.6, 0.4, 0.2]
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)
rng = np.random.default_rng(SEED)

p = pd.read_pickle(f"{D}/feat_pu_{AM}.pkl")
e = pd.read_pickle(f"{D}/estratos_pu_{AM}.pkl").set_index("lattes")
p = p.join(e, on="lattes")
sen = p.ini - p.ano_doutorado
p["g_sen"] = np.select([sen.isna() | (sen < 0), sen < 10], ["antes do dout.", "0-9 anos"], "10+ anos")
p["g_coorte"] = pd.cut(p.ini, [0, 1999, 2009, 2019, 3000], labels=["até 1999", "2000-09", "2010-19", "2020+"]).astype(str)
p["g_coord"] = np.where(p.dono_resp.fillna(False).astype(bool), "coordenador", "membro")
p["g_pq"] = np.where(p.pq, "PQ", "não PQ")
GV = ["g_coord", "g_pq", "g_sen", "g_coorte"]

# ---------------- desenho de x com codificação fixa (para aplicar aos placebos) ----------------
NUM = ["cos", "csls3", "desc_vazia", "dentro", "fim_imputado", "dur", "eq_n", "eq_fmem", "eq_faut", "eq_unitaria", "coord_autor", "log_ncand"]
MU, SD = p[NUM].astype(float).mean().values, p[NUM].astype(float).std(ddof=0).replace(0, 1).values
CATS = {c: sorted(p[c].clip(-3, 10).astype(int).unique()) for c in ("d_ini", "d_fim")}


def desenho(df):
    Xn = (df[NUM].astype(float).values - MU) / SD
    cols = [np.ones((len(df), 1)), Xn]
    for c in ("d_ini", "d_fim"):
        v = df[c].clip(CATS[c][0], CATS[c][-1]).astype(int).values   # fora do intervalo visto: vai ao limite
        cols.append(np.stack([(v == k) for k in CATS[c][1:]], 1).astype(float))
    return np.hstack(cols)


X = desenho(p)
cop = pd.Series(np.arange(p.pid.nunique()), index=p.pid.unique()); jc = cop[p.pid].values; nC = len(cop)
copias = p.groupby("pid", sort=False).agg(lattes=("lattes", "first"), **{c: (c, "first") for c in GV}).loc[cop.index]
Z = np.hstack([np.ones((nC, 1)), pd.get_dummies(copias[GV], drop_first=True).astype(float).values])
s_obs = p.declarado.values.astype(float); h_obs = np.bincount(jc, s_obs, nC).clip(0, 1)
log(f"pares {len(p)} | cópias {nC} | colunas de x {X.shape[1]}")


def nll(theta, k, wp, wc):
    kb = X.shape[1]; b, g = theta[:kb], theta[kb:]
    pi = expit(X @ b); q = np.clip(k * pi, 1e-12, 1 - 1e-12); pc = expit(Z @ g)
    l1q = np.log1p(-q); R = np.exp(np.bincount(jc, l1q, nC)); den = np.clip(1 - pc * (1 - R), 1e-12, None)
    hp = h_obs[jc]
    ll = (wp * np.where(hp == 1, s_obs * np.log(q) + (1 - s_obs) * l1q, 0.0)).sum()
    ll += (wc * np.where(h_obs == 1, np.log(np.clip(pc, 1e-12, None)), np.log(den))).sum()
    dq = k * pi * (1 - pi)                                                     # dq/d eta
    gp = np.where(hp == 1, s_obs * (1 - pi) - (1 - s_obs) * dq / (1 - q), -(pc * R / den)[jc] * dq / (1 - q))
    gc = np.where(h_obs == 1, 1 - pc, -(1 - R) * pc * (1 - pc) / den)
    return -ll, -np.concatenate([X.T @ (wp * gp), Z.T @ (wc * gc)])


def ajusta(k, wp=None, wc=None, x0=None):
    wp = np.ones(len(p)) if wp is None else wp; wc = np.ones(nC) if wc is None else wc
    th0 = np.zeros(X.shape[1] + Z.shape[1]) if x0 is None else x0
    r = minimize(nll, th0, args=(k, wp, wc), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    b, g = r.x[:X.shape[1]], r.x[X.shape[1]:]
    pi = expit(X @ b); pc = expit(Z @ g)
    Q = 1 - np.exp(np.bincount(jc, np.log1p(-np.clip(pi, 0, 1 - 1e-12)), nC))
    return dict(theta=r.x, b=b, pi=pi, pc=pc, Q=Q, ok=r.success, ll=-r.fun)


# ---------------- placebos ----------------
con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": p.lattes.unique()}))
proj = p.groupby("pid").agg(lattes=("lattes", "first"), ini=("ini", "first"), fim_imp=("fim_imp", "first"),
                            fim_imputado=("fim_imputado", "first"), dur=("dur", "first"), desc_vazia=("desc_vazia", "first"),
                            rS3_proj=("rS3", "mean")).reset_index()
art = p.groupby("aid").agg(lattes=("lattes", "first"), ano=("ano", "first"), rT3=("rT3", "first"), log_ncand=("log_ncand", "first")).reset_index()
z = np.load(f"{D}/vetores_pu_{AM}.npz", allow_pickle=True)
A, P = z["A"], z["P"]; a_ix = pd.Series(np.arange(len(z["aid"])), index=z["aid"]); p_ix = pd.Series(np.arange(len(z["pid"])), index=z["pid"])

# (a) temporal: artigos do próprio pesquisador de 3 a 6 anos antes do início (todos os artigos do pesquisador, não só os candidatos)
todos = con.execute("select aid, lattes, ano from dev_art where lattes in (select lattes from own) order by aid").fetchdf()
todos = todos[todos.aid.isin(a_ix.index)]
pa = todos.merge(proj, on="lattes")
pa = pa[(pa.ano <= pa.ini - 3) & (pa.ano >= pa.ini - 6)].sort_values(["aid", "pid"]).reset_index(drop=True)
pa = pa.sample(min(len(pa), 150_000), random_state=SEED)
# (b) fora do autor: para cada artigo, até 2 projetos de outro pesquisador cuja janela contém o ano
pb = sorteia_fora_autor(art, proj, rng)
pb = pd.DataFrame(pb, columns=["aid", "pid"]).merge(art[["aid", "lattes", "ano"]], on="aid").merge(proj.rename(columns={"lattes": "lattes_proj"}), on="pid")


def completa(df, rT_de_art):
    df = df.copy()
    df["cos"] = cos_pares(A, P, a_ix[df.aid].values, p_ix[df.pid].values)
    if rT_de_art: df = df.drop(columns=[c for c in ("rT3", "log_ncand") if c in df]).merge(art[["aid", "rT3", "log_ncand"]], on="aid", how="left")
    df["rT3"] = df.rT3.fillna(art.rT3.median()); df["log_ncand"] = df.log_ncand.fillna(0.0)
    df["csls3"] = 2 * df.cos - df.rT3 - df.rS3_proj
    df["d_ini"] = df.ano - df.ini; df["d_fim"] = df.ano - df.fim_imp
    df["dentro"] = ((df.ano >= df.ini) & (df.ano <= df.fim_imp)).astype(int); df["fim_imputado"] = df.fim_imputado.astype(int)
    df = df.reset_index(drop=True)
    eq = features_equipe(df, con, f"{D}/membros_pu_{AM}.csv.gz", f"{D}/autores_pu_{AM}.csv.gz")
    return pd.concat([df, eq], axis=1)


pa = completa(pa, True); pb = completa(pb, True)
pb = pb[(pb.eq_n == 0) & (pb.coord_autor == 0)].reset_index(drop=True)
Xa, Xb = desenho(pa), desenho(pb)
log(f"placebo (a) temporal: {len(pa)} pares | (b) fora do autor: {len(pb)} pares")

# ---------------- cenários de completude ----------------
owners = copias.lattes.unique(); oi = pd.Series(np.arange(len(owners)), index=owners)
oc_c = oi[copias.lattes.values].values; oc_p = oc_c[jc]
R_ = []; x0 = None
for k in KS:
    F = ajusta(k, x0=x0); x0 = F["theta"]
    cg = np.average(k * F["pc"], weights=F["Q"]); vinc = np.bincount(jc, F["pi"], nC).mean()
    pa_pi, pb_pi = expit(Xa @ F["b"]), expit(Xb @ F["b"])
    real_nd = F["pi"][(s_obs == 0)]; real_nd_sem_eq = F["pi"][(s_obs == 0) & (p.eq_n.values == 0)]
    lin = dict(k=k, convergiu=F["ok"], logver=F["ll"], c_g=cg, vinc_por_copia=vinc, frac_com_vinculo=F["Q"].mean(),
               pi_real=F["pi"].mean(), pi_real_nao_decl=real_nd.mean(), pi_real_nao_decl_sem_equipe=real_nd_sem_eq.mean(),
               pi_placebo_temporal=pa_pi.mean(), pi_placebo_fora_autor=pb_pi.mean(),
               p90_placebo_temporal=np.quantile(pa_pi, .9), p90_placebo_fora_autor=np.quantile(pb_pi, .9),
               frac_placebo_temporal_acima_05=(pa_pi > .5).mean(), frac_placebo_fora_autor_acima_05=(pb_pi > .5).mean())
    for gv in GV:   # c_g por estrato neste cenário
        for val, idx in pd.Series(np.arange(nC)).groupby(copias[gv].values).indices.items():
            lin[f"c[{val}]"] = np.average(k * F["pc"][idx], weights=F["Q"][idx])
    bs_c, bs_v, bs_a, bs_b = [], [], [], []
    for b in range(args.B):
        wo = np.bincount(rng.integers(0, len(owners), len(owners)), minlength=len(owners)).astype(float)
        Fb = ajusta(k, wo[oc_p], wo[oc_c], x0=F["theta"])
        bs_c.append(np.average(k * Fb["pc"], weights=Fb["Q"] * wo[oc_c])); bs_v.append(np.average(np.bincount(jc, Fb["pi"], nC), weights=wo[oc_c]))
        bs_a.append(expit(Xa @ Fb["b"]).mean()); bs_b.append(expit(Xb @ Fb["b"]).mean())
    if args.B:
        for nm, v in [("c_g", bs_c), ("vinc_por_copia", bs_v), ("pi_placebo_temporal", bs_a), ("pi_placebo_fora_autor", bs_b)]:
            lin[f"{nm}_lo"], lin[f"{nm}_hi"] = np.percentile(v, [2.5, 97.5])
    R_.append(lin); log(f"k={k}: c_g={cg:.3f} vínculos/cópia={vinc:.2f} placebo temporal={pa_pi.mean():.4f} fora do autor={pb_pi.mean():.4f}")

r = pd.DataFrame(R_)
os.makedirs(cfg.RES, exist_ok=True); r.to_csv(f"{cfg.RES}/sensibilidade_si2_pu_{AM}.csv", index=False)
pd.set_option("display.width", 250)
print(r.T.round(4).to_string())
