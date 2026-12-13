"""p08: distribuição completa pi_ij com 0 ou mais projetos por artigo (D1, D3), fora da dobra por pesquisador (D4),
com e sem recalibração pelos placebos.

1. Dobras: 5 grupos de pesquisadores. Para cada dobra, o modelo de duas etapas (modelo por cópia, vinculo/pu_comum.py) é ajustado nas outras quatro, e
   eta_ij = beta'x_ij e p_g são previstos para a dobra retida. Isso dá o "pi a priori", que não usa nenhuma declaração do
   próprio pesquisador e é o único que entra na avaliação.
2. Recalibração (opcional, por cenário): pi_cal = sigma(a + b eta), com (a, b, gamma) ajustados pela mesma verossimilhança PU
   somada ao termo de negativos sabidos sum ln(1 - pi_cal) dos placebos. O classificador (beta) não é retreinado.
   Ajuste cruzado em duas metades de pesquisadores: a recalibração estimada na metade A é aplicada à metade B, e vice-versa.
   Os placebos da metade que recebe a recalibração só validam. Placebo (b) entra só se os dois pesquisadores estão na mesma metade.
3. Posterior dado o que foi declarado (é o que se persiste, D3):
     par declarado: 1
     cópia com declaração, par não declarado: pi (1-k) / (1 - k pi)
     cópia sem declaração: pi [1 - p + p (1-k) R_{-i}] / [1 - p (1 - R)],  R = prod_l (1 - k pi_l),  R_{-i} = R / (1 - k pi_i)
4. Resumos: por artigo, P(0 projetos), P(1), P(2+), número esperado de projetos; por cópia, vínculos esperados;
   diagnóstico da recalibração nos pares declarados (positivos sabidos), com e sem coautor-membro.

Completude k (protocolo §6.3), um cenário por valor de --k:
  número   k constante (cenários de sensibilidade; o piloto usou 1,0, 0,8 e 0,6);
  cr       k por cópia, do perfil de declaração da cópia, estimado por captura e recaptura entre cópias irmãs (p07).
Colunas geradas: pi_k<rótulo>_<sem|cal> e post_k<rótulo>_<sem|cal>, com rótulo 1.0, 0.8, 0.45, cr ...

Saídas: $DATA_DIR/pi_pu_<tag><A>.pkl (um par por linha, todas as colunas de pi), $RESULTADOS_DIR/distribuicao_pu_<tag><A>.csv.
Uso: python pipeline/p08_distribuicao.py [N] [--tag sup] [--k cr 1.0 0.8 0.6]
"""
from vinculo import config as cfg
import argparse, os, time
import numpy as np, pandas as pd
from scipy.special import expit
from vinculo.pu_comum import carrega, placebos, ajusta

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.AMOSTRA); ap.add_argument("--tag", default="")
ap.add_argument("--k", nargs="+", default=["cr", "1.0", "0.8", "0.6"])
args = ap.parse_args(); N = args.N; T = args.tag; AM = cfg.rotulo(N)
D = cfg.D; SEED = cfg.SEED
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

c = carrega(N, D, T); p = c.p


def rot(k):
    return f"{k:.1f}" if abs(k * 10 - round(k * 10)) < 1e-9 else f"{k:.2f}"


KS = []   # (rótulo, k escalar ou vetor por par)
for v in args.k:
    if v == "cr":
        arq_k = f"{D}/k_cr_pu_{AM}.pkl"
        if not os.path.exists(arq_k):
            print(f"AVISO: {arq_k} não existe (rode pipeline/p07_irmas.py); cenário 'cr' pulado", flush=True); continue
        kc = pd.read_pickle(arq_k).set_index("pid").k
        kv = p.pid.map(kc).values.astype(float)
        if np.isnan(kv).any(): raise SystemExit("k_cr sem valor para alguma cópia: refaça p07 com a mesma amostra")
        KS.append(("cr", kv))
    else:
        KS.append((rot(float(v)), float(v)))
log("cenários de k:", [r for r, _ in KS])
log(f"pares {len(p)} | cópias {c.nC}")
arq_pl = f"{D}/placebos_pu_{T}{AM}.pkl"
if os.path.exists(arq_pl): pa, pb = pd.read_pickle(arq_pl)
else:
    pa, pb = placebos(c, N, D, SEED, T); pd.to_pickle((pa, pb), arq_pl)
Xa, Xb = c.desenho(pa), c.desenho(pb)
log(f"placebos: temporal {len(pa)} | fora do autor {len(pb)}")

# ---------------- dobras por pesquisador ----------------
owners = np.array(sorted(p.lattes.unique()))
fold_of = pd.Series(np.random.default_rng(SEED).permutation(len(owners)) % 5, index=owners)
fp = fold_of[p.lattes].values; fc = fold_of[c.copias.lattes].values
half = lambda f: f % 2                                     # metades para a recalibração: dobras {0,2,4} e {1,3}
fa = fold_of[pa.lattes].values
fb, fb2 = fold_of[pb.lattes].values, fold_of[pb.lattes_proj].values
hp, hc, ha, hb = half(fp), half(fc), half(fa), np.where(half(fb) == half(fb2), half(fb), -1)

base = dict(Z=c.Z, jc=c.jc, nC=c.nC, s_obs=c.s_obs, h_obs=c.h_obs)
out = p[["aid", "pid", "lattes", "declarado", "h", "eq_n"]].copy(); out["dobra"] = fp
res = []

for rk, k in KS:
    eta = np.zeros(len(p)); g_c = np.zeros(c.nC); eta_a = np.zeros(len(pa)); eta_b = np.zeros(len(pb)); x0 = None
    for f in range(5):
        b, g, ok = ajusta(k, c.X, wp=(fp != f).astype(float), wc=(fc != f).astype(float), x0=x0, **base)
        x0 = np.concatenate([b, g])
        eta[fp == f] = c.X[fp == f] @ b; g_c[fc == f] = c.Z[fc == f] @ g
        eta_a[fa == f] = Xa[fa == f] @ b; eta_b[fb == f] = Xb[fb == f] @ b
        log(f"k={rk} dobra {f}: convergiu={ok}")

    # recalibração cruzada por metade
    Xc = np.column_stack([np.ones(len(p)), eta]); Xca = np.column_stack([np.ones(len(pa)), eta_a]); Xcb = np.column_stack([np.ones(len(pb)), eta_b])
    cal = {}
    eta_cal, g_cal = np.zeros(len(p)), np.zeros(c.nC)
    for H in (0, 1):
        Xpl = np.vstack([Xca[ha == H], Xcb[hb == H]])
        ab, g, ok = ajusta(k, Xc, wp=(hp == H).astype(float), wc=(hc == H).astype(float), x0=np.r_[0.0, 1.0, np.zeros(c.Z.shape[1])],
                           Xpl=Xpl, wpl=np.ones(len(Xpl)), **base)
        o = 1 - H; cal[H] = ab
        eta_cal[hp == o] = Xc[hp == o] @ ab; g_cal[hc == o] = c.Z[hc == o] @ g
        log(f"k={rk} recalibração na metade {H}: a={ab[0]:.3f} b={ab[1]:.3f} convergiu={ok}")
    eta_cal_a = np.where(ha == 0, Xca @ cal[1], Xca @ cal[0])          # placebo recalibrado pela outra metade
    eta_cal_b = np.where(hb == 0, Xcb @ cal[1], np.where(hb == 1, Xcb @ cal[0], np.nan))

    for nome, et, gg, ea, eb in [("sem", eta, g_c, eta_a, eta_b), ("cal", eta_cal, g_cal, eta_cal_a, eta_cal_b)]:
        pi = expit(et); pc = expit(gg)[c.jc]
        q = np.clip(k * pi, 0, 1 - 1e-12); l1q = np.log1p(-q)
        R = np.exp(np.bincount(c.jc, l1q, c.nC))[c.jc]; R_i = R / (1 - q)
        post = np.where(c.h_obs[c.jc] == 1,
                        np.where(c.s_obs == 1, 1.0, pi * (1 - k) / (1 - q)),
                        pi * (1 - pc + pc * (1 - k) * R_i) / (1 - pc * (1 - R)))
        tag = f"k{rk}_{nome}"; out[f"pi_{tag}"] = pi.astype("float32"); out[f"post_{tag}"] = post.astype("float32")

        # por artigo (D1): P(0), P(1), P(2+), número esperado de projetos
        pp = np.clip(post, 0, 1 - 1e-9); la = pd.Series(np.log1p(-pp)).groupby(p.aid.values).sum()
        r1 = pd.Series(pp / (1 - pp)).groupby(p.aid.values).sum()
        P0 = np.exp(la); P1 = P0 * r1; En = pd.Series(post).groupby(p.aid.values).sum()
        decl_art = pd.Series(c.s_obs).groupby(p.aid.values).max()
        pa_pi = expit(ea); pb_pi = expit(eb[~np.isnan(eb)])
        d = p.declarado.values == 1; sem_eq = p.eq_n.values == 0
        # ranking fora da dobra nos artigos declarados (sanidade: recalibração monótona não muda a ordem se b > 0)
        ordem = pd.DataFrame({"aid": p.aid.values, "e": et, "s": c.s_obs})
        ordem = ordem[ordem.aid.isin(decl_art[decl_art == 1].index)]
        ordem["pos"] = ordem.groupby("aid").e.rank(ascending=False, method="average")
        mrr = (1 / ordem[ordem.s == 1].groupby("aid").pos.min()).mean()
        ncand = np.bincount(c.jc, minlength=c.nC).mean()
        res.append(dict(k=rk, recalibracao=nome,
                        a_b_metade0=None if nome == "sem" else f"{cal[0][0]:.2f}; {cal[0][1]:.2f}",
                        a_b_metade1=None if nome == "sem" else f"{cal[1][0]:.2f}; {cal[1][1]:.2f}",
                        mrr_declarados=mrr,
                        pi_declarados=pi[d].mean(), pi_declarados_com_equipe=pi[d & ~sem_eq].mean(), pi_declarados_sem_equipe=pi[d & sem_eq].mean(),
                        pi_nao_decl=pi[~d].mean(), pi_nao_decl_sem_equipe=pi[~d & sem_eq].mean(),
                        pi_placebo_temporal=pa_pi.mean(), pi_placebo_fora_autor=pb_pi.mean(),
                        piso_por_copia=pb_pi.mean() * ncand,
                        vinc_por_copia_priori=np.bincount(c.jc, pi, c.nC).mean(),
                        vinc_por_copia_post=np.bincount(c.jc, post, c.nC).mean(),
                        art_P0=P0.mean(), art_P1=P1.mean(), art_P2mais=(1 - P0 - P1).mean(), art_E_projetos=En.mean(),
                        art_E_projetos_nao_decl=En[decl_art == 0].mean(), art_P2mais_nao_decl=(1 - P0 - P1)[decl_art == 0].mean(),
                        art_decl_mais_de_1=(pd.Series(c.s_obs).groupby(p.aid.values).sum() > 1)[decl_art == 1].mean()))
        log(f"k={rk} {nome}: vínculos/cópia={res[-1]['vinc_por_copia_post']:.2f} placebo={pb_pi.mean():.4f} "
            f"declarados sem equipe={res[-1]['pi_declarados_sem_equipe']:.3f} P(2+)={res[-1]['art_P2mais']:.3f}")

os.makedirs(cfg.RES, exist_ok=True)
out.to_pickle(f"{D}/pi_pu_{T}{AM}.pkl")
r = pd.DataFrame(res); r.to_csv(f"{cfg.RES}/distribuicao_pu_{T}{AM}.csv", index=False)
pd.set_option("display.width", 250); print(r.set_index(["k", "recalibracao"]).T.to_string())
