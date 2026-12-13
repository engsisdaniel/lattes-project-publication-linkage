"""p09: limites por Gamma (identificação parcial) em torno do estimador por cópia com k de captura e recaptura.

A SI-1 é violada (p10, protocolo §6.1): declara-se o vínculo óbvio, então a completude verdadeira varia com o par.
Em vez de supor k conhecido, admite-se que a completude de cada par esteja em [k_hat / G, G k_hat] (cortada em 1).
  Totais (vínculos por cópia, c): pior caso com escala uniforme (k_hat / G dá o máximo de vínculos, G k_hat o mínimo).
  Razões entre grupos (RQ2: coordenador/membro, PQ/não PQ, início até 2009/2010+): pior caso com escala oposta nos dois grupos.
Referência empírica para G: nos positivos sabidos de cópias do dono preenchidas (p07), a razão entre a taxa de declaração
dentro e fora da janela do projeto, G_ref = sqrt(k_dentro / k_fora) (a faixa [k/G, kG] tem razão G^2).

Lógica extraída do estimador SI-1′ do piloto (robustez/propensao_x.py, bloco "limites por Gamma"), aqui com k_hat = k por
perfil da captura e recaptura (p07) em vez da propensão ajustada por par.
Saídas: $RESULTADOS_DIR/limites_gamma_pu_<tag><A>.csv
Uso: python pipeline/p09_limites_gamma.py [N] [--tag sup] [--gammas 1.25 1.5 2] [--k0 0.45 (se não houver k_cr)]
"""
import argparse, os, time
import numpy as np, pandas as pd
from scipy.special import expit
from vinculo import config as cfg
from vinculo.pu_comum import carrega, ajusta

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.AMOSTRA)
ap.add_argument("--tag", default=""); ap.add_argument("--gammas", nargs="+", type=float, default=[1.25, 1.5, 2.0])
ap.add_argument("--k0", type=float, default=0.45)
a = ap.parse_args(); N = a.N; AM = cfg.rotulo(N); D = cfg.D
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)

c = carrega(N, D, a.tag); p = c.p; X, Z, jc, nC, copias = c.X, c.Z, c.jc, c.nC, c.copias
s_obs, h_obs = c.s_obs, c.h_obs
arq_k = f"{D}/k_cr_pu_{AM}.pkl"
if os.path.exists(arq_k):
    k_hat = p.pid.map(pd.read_pickle(arq_k).set_index("pid").k).values.astype(float); fonte = "captura e recaptura (p07)"
else:
    k_hat = np.full(len(p), a.k0); fonte = f"constante {a.k0} (sem {arq_k})"
log(f"pares {len(p)} | cópias {nC} | k: {fonte}, médio {k_hat.mean():.3f}")
um = np.ones(len(p))


def fit(k):
    b, g, ok = ajusta(np.clip(k, 1e-6, 1), X, Z, jc, nC, s_obs, h_obs, um, np.ones(nC))
    return expit(X @ b), expit(Z @ g)[jc] * np.clip(k, 0, 1), ok


GR = {"coordenador/membro": copias.g_coord.values == "coordenador", "PQ/não PQ": copias.g_pq.values == "PQ",
      "início até 2009/2010+": p.groupby("pid", sort=False).ini.first().loc[copias.index].values < 2010}
coord = (copias.g_coord.values == "coordenador")[jc]


def totais(pi, e):
    vc = np.bincount(jc, pi, nC)
    out = dict(vinc_por_copia=vc.mean(), c_total=np.average(e, weights=pi),
               c_coord=np.average(e[coord], weights=pi[coord]), c_membro=np.average(e[~coord], weights=pi[~coord]))
    for nm, m in GR.items(): out[f"razao {nm}"] = vc[m].mean() / vc[~m].mean()
    return out


pi0, e0, ok = fit(k_hat); central = totais(pi0, e0)
log("central (G = 1):", {k: round(v, 3) for k, v in central.items()}, "| convergiu", ok)
L = [dict(Gamma=1.0, **{f"{k}_lo": v for k, v in central.items()}, **{f"{k}_hi": v for k, v in central.items()})]
for G in a.gammas:
    hi = totais(*fit(k_hat / G)[:2]); lo = totais(*fit(k_hat * G)[:2])
    lin = dict(Gamma=G, vinc_por_copia_lo=lo["vinc_por_copia"], vinc_por_copia_hi=hi["vinc_por_copia"],
               c_total_lo=lo["c_total"], c_total_hi=hi["c_total"])
    for nm, m in GR.items():
        mp = m[jc]; r = []
        for sa, sb in ((1 / G, G), (G, 1 / G)):        # grupo A com k/G e B com kG, e o oposto
            r.append(totais(*fit(np.where(mp, k_hat * sa, k_hat * sb))[:2])[f"razao {nm}"])
        lin[f"razao {nm}_lo"], lin[f"razao {nm}_hi"] = min(r), max(r)
    L.append(lin); log("Gamma", G, {k: round(v, 3) for k, v in lin.items() if k != "Gamma"})

# referência empírica para G: positivos sabidos em cópias do dono preenchidas
arq_i = f"{D}/decl_irmas_pu_{AM}.pkl"
if os.path.exists(arq_i):
    kp = p.reset_index().merge(pd.read_pickle(arq_i)[["aid", "pid"]], on=["aid", "pid"])
    kp = kp[kp.h == 1]
    if len(kp) and kp.dentro.nunique() == 2:
        t = kp.groupby("dentro").declarado.agg(["mean", "size"])
        g_ref = np.sqrt(t.loc[1, "mean"] / max(t.loc[0, "mean"], 1e-9))
        log(f"positivos sabidos em cópias preenchidas: {len(kp)} | k dentro da janela {t.loc[1, 'mean']:.2f} (n={t.loc[1, 'size']})"
            f" | fora {t.loc[0, 'mean']:.2f} (n={t.loc[0, 'size']}) | G_ref = {g_ref:.2f}")
        for lin in L: lin["G_ref_positivos_sabidos"] = g_ref
r = pd.DataFrame(L); r.to_csv(f"{cfg.resultados()}/limites_gamma_pu_{a.tag}{AM}.csv", index=False)
pd.set_option("display.width", 250); print(r.round(3).T.to_string())
