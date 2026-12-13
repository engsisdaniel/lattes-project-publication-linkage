"""p10: teste direto da SI-1 com positivos sabidos.

Positivo sabido: par (artigo do dono, cópia do dono) cujo artigo foi declarado pela cópia irmã do mesmo projeto no
currículo de outro membro (p07_irmas.py, decl_irmas_pu_<A>.pkl). Então y = 1, e a declaração do dono s varia.
SI-1 diz P(s=1 | y=1, x, g) = c_g: dentro do estrato g, as features do par x não predizem a declaração.

Testes (logístico s ~ g + x nos positivos sabidos):
  T1 todos os positivos sabidos;  T2 só cópias do dono que preencheram o campo (h=1): testa a SI-2 revisada (k constante).
  Razão de verossimilhança do bloco x (gl = número de features), coeficientes padronizados com IC por bootstrap de
  cópias (os pares da mesma cópia são dependentes) e taxa de declaração por tercil de cada feature.
Ressalvas: só projetos com vários membros que declaram (~11% das cópias); o y = 1 vem do colega, então o teste não
vê viés compartilhado pelos dois; depende do casamento entre cópias (D5).

Uso: python pipeline/p10_teste_si1.py [--tag ""] [--B 1000]
"""
from vinculo import config as cfg
import argparse, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2
from vinculo.pu_comum import GV

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.AMOSTRA)
ap.add_argument("--tag", default=""); ap.add_argument("--B", type=int, default=1000)
args = ap.parse_args()
D = cfg.D; N = args.N; AM = cfg.rotulo(N); SEED = cfg.SEED
XF = ["cos", "csls3", "eq_n", "eq_fmem", "eq_faut", "coord_autor", "dentro", "d_ini", "log_ncand", "desc_vazia"]

f = pd.read_pickle(f"{D}/feat_pu_{args.tag}{AM}.pkl")
e = pd.read_pickle(f"{D}/estratos_pu_{AM}.pkl").set_index("lattes"); f = f.join(e, on="lattes")
sen = f.ini - f.ano_doutorado
f["g_sen"] = np.select([sen.isna() | (sen < 0), sen < 10], ["antes do dout.", "0-9 anos"], "10+ anos")
f["g_coorte"] = np.where(f.ini < 2010, "até 2009", "2010+")              # 2 classes: a amostra é pequena
f["g_coord"] = np.where(f.dono_resp.fillna(False).astype(bool), "coordenador", "membro")
f["g_pq"] = np.where(f.pq, "PQ", "não PQ")
j = pd.read_pickle(f"{D}/decl_irmas_pu_{AM}.pkl")[["aid", "pid"]]
k = f.merge(j, on=["aid", "pid"]).reset_index(drop=True)


def logit(M, y, l2=1e-3):
    def fn(b):
        q = np.clip(expit(M @ b), 1e-12, 1 - 1e-12)
        return -(y * np.log(q) + (1 - y) * np.log1p(-q)).sum() + l2 * b[1:] @ b[1:], M.T @ (q - y) + 2 * l2 * np.r_[0, b[1:]]
    r = minimize(fn, np.zeros(M.shape[1]), jac=True, method="L-BFGS-B"); return r.x, -r.fun


rng = np.random.default_rng(SEED); L = []
for nome, d in [("T1 todos os positivos sabidos", k), ("T2 cópia do dono preenchida (h=1)", k[k.h == 1])]:
    d = d.reset_index(drop=True); y = d.declarado.values.astype(float)
    if len(d) < 20 or y.min() == y.max():
        print(f"\n{nome}: pares {len(d)}, declarados pelo dono {int(y.sum())}: sem variação para o teste (amostra pequena), pulado")
        continue
    G = pd.get_dummies(d[GV], drop_first=True).astype(float).values
    Xs = d[XF].astype(float); Xs = ((Xs - Xs.mean()) / Xs.std(ddof=0).replace(0, 1)).values
    M0 = np.hstack([np.ones((len(d), 1)), G]); M1 = np.hstack([M0, Xs])
    b0, l0 = logit(M0, y); b1, l1 = logit(M1, y)
    LR = 2 * (l1 - l0); pv = chi2.sf(LR, Xs.shape[1])
    cps = d.pid.unique(); idx = d.groupby("pid").indices; Bc = []
    for _ in range(args.B):
        ii = np.concatenate([idx[c_] for c_ in rng.choice(cps, len(cps))])
        if y[ii].min() == y[ii].max(): continue
        Bc.append(logit(M1[ii], y[ii])[0][-Xs.shape[1]:])
    Bc = np.array(Bc)
    print(f"\n{nome}: pares {len(d)} | cópias {d.pid.nunique()} | declarados pelo dono {int(y.sum())} ({y.mean():.2f})")
    print(f"  razão de verossimilhança do bloco x: {LR:.1f} (gl {Xs.shape[1]}), p = {pv:.3g}")
    for i_, xf in enumerate(XF):
        lo, hi = np.percentile(Bc[:, i_], [2.5, 97.5]) if len(Bc) else (np.nan, np.nan)
        terc = pd.qcut(d[xf].rank(method="first"), 3, labels=["baixo", "médio", "alto"])
        taxa = pd.Series(y).groupby(terc.values).mean()
        L.append(dict(teste=nome, feature=xf, coef_padronizado=b1[M0.shape[1] + i_], ic_lo=lo, ic_hi=hi,
                      taxa_tercil_baixo=taxa.get("baixo"), taxa_tercil_medio=taxa.get("médio"), taxa_tercil_alto=taxa.get("alto"),
                      n=len(d), copias=d.pid.nunique(), declarados=int(y.sum()), LR=LR, gl=Xs.shape[1], p_bloco_x=pv))
        print(f"  {xf:12s} coef {b1[M0.shape[1] + i_]:+.2f} [{lo:+.2f}; {hi:+.2f}]  declaração por tercil: "
              + " / ".join(f"{taxa.get(t_, np.nan):.2f}" for t_ in ("baixo", "médio", "alto")))
os.makedirs(cfg.RES, exist_ok=True)
pd.DataFrame(L).to_csv(f"{cfg.RES}/teste_si1_pu_{args.tag}{AM}.csv", index=False)
