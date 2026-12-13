"""p11: atribuição em três faixas para o pipeline aplicado: atribui (pi >= t_alto), fracionado (carrega pi, D3), não atribui (pi < t_baixo).

Usa só o que já existe: pi a priori fora da dobra por pesquisador (p08, D4), declarações do dono e das cópias irmãs (p07).
Avaliação contra a declaração só nos registros que preencheram o campo (h = 1). Como a declaração é incompleta (k < 1),
a precisão medida é limite inferior; a coluna 'prec_corr' divide pelo k das irmãs (0,45, teto de k; sem usar a FAPESP),
limitada a 1, e é só indicativa (SI-1 violada).
No pipeline real, o par declarado pelo próprio pesquisador é atribuído direto, e os demais usam o posterior (post_*).
Saídas: $RESULTADOS_DIR/faixas/<tag><pi>/*.csv
Uso: python pipeline/p11_faixas.py [--pi pi_k0.8_cal] [--B 200]
"""
from vinculo import config as cfg
import argparse, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--pi", default="pi_k0.8_cal"); ap.add_argument("--B", type=int, default=200)
ap.add_argument("--k", type=float, default=0.45); ap.add_argument("--tag", default="")
a = ap.parse_args(); P = a.pi
D = cfg.D; N = cfg.AMOSTRA; AM = cfg.rotulo(N); R = f"{cfg.RES}/faixas/{a.tag}{P}"; os.makedirs(R, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def mostra(nome, df): df.to_csv(f"{R}/{nome}.csv"); print(f"\n=== {nome}\n{df.round(4).to_string()}", flush=True)

o = pd.read_pickle(f"{D}/pi_pu_{a.tag}{AM}.pkl")[["aid", "pid", "lattes", "declarado", "h", "eq_n", P]]
irm = pd.read_pickle(f"{D}/decl_irmas_pu_{AM}.pkl")[["aid", "pid"]].drop_duplicates()
o = o.merge(irm.assign(irma=True), on=["aid", "pid"], how="left"); o["irma"] = o.irma.fillna(False).astype(bool)
o["s_or"] = o.declarado.astype(bool) | o.irma
pids_irma = set(irm.pid); pi = o[P].values
print(f"pares {len(o)} | artigos {o.aid.nunique()} | registros {o.pid.nunique()} | pesquisadores {o.lattes.nunique()}")
ALTOS, BAIXOS = [0.5, 0.6, 0.7, 0.8, 0.9], [0.05, 0.1, 0.2]
rng = np.random.default_rng(20261213)
pes = o.lattes.unique()

# ---------------- 1. distribuição dos artigos por faixa (todos os artigos da amostra) ----------------
amax = o.groupby("aid")[P].max()
L = []
for ta in ALTOS:
    for tb in BAIXOS:
        L.append(dict(t_alto=ta, t_baixo=tb, artigos_atribui=(amax >= ta).mean(), artigos_fracionado=((amax < ta) & (amax >= tb)).mean(),
                      artigos_nao_atribui=(amax < tb).mean(),
                      pares_atribuidos_por_artigo_atribuido=(o[pi >= ta].groupby("aid").size().mean())))
mostra("faixas_artigos", pd.DataFrame(L).set_index(["t_alto", "t_baixo"]))

# ---------------- 2. precisão e cobertura da faixa "atribui" (registros h = 1) ----------------
h1 = o[o.h == 1]; y = h1.declarado.values.astype(int); s = h1[P].values; lat = h1.lattes.values
grp = pd.Series(np.arange(len(h1))).groupby(lat).indices
def prec_rev(ix, t):
    m = s[ix] >= t; yy = y[ix]
    return (yy[m].mean() if m.any() else np.nan), (yy[m].sum() / max(yy.sum(), 1)), m.mean()
L = []
for ta in ALTOS:
    pr, rv, fr = prec_rev(np.arange(len(h1)), ta)
    bs = []
    for _ in range(a.B):
        ix = np.concatenate([grp[l] for l in rng.choice(list(grp.keys()), len(grp))])
        bs.append(prec_rev(ix, ta)[0])
    sub = h1[h1.pid.isin(pids_irma)]; mi = sub[P].values >= ta
    L.append(dict(t_alto=ta, pares_atribuidos=int((s >= ta).sum()), fracao_pares=fr, precisao_vs_declaracao=pr,
                  IC95_inf=np.nanquantile(bs, .025), IC95_sup=np.nanquantile(bs, .975),
                  prec_corr=min(pr / a.k, 1.0), revocacao_das_declaracoes=rv,
                  precisao_dono_ou_irma=sub.s_or.values[mi].mean() if mi.any() else np.nan, pares_com_irma=int(mi.sum())))
mostra("precisao_atribui_h1", pd.DataFrame(L).set_index("t_alto"))

# ---------------- 3. faixa fracionada: o pi carregado é calibrado? (registros h = 1) ----------------
# Em h = 1, E[s] = k * P(y=1 | x, h=1). Compara-se a soma de pi com declarados / k, por decil de pi (só pares fora da faixa 'atribui').
fx = h1[(h1[P] < 0.7) & (h1[P] >= 0.05)].copy()
fx["decil"] = pd.qcut(fx[P], 10, duplicates="drop")
cal = fx.groupby("decil", observed=True).agg(pares=(P, "size"), pi_medio=(P, "mean"), taxa_declarada=("declarado", "mean"))
cal["taxa_declarada_sobre_k"] = cal.taxa_declarada / a.k
mostra("calibracao_fracionado_h1", cal)
print(f"\nsoma de pi na faixa fracionada (h=1): {fx[P].sum():.0f} | declarados: {fx.declarado.sum()} | declarados/k: {fx.declarado.sum() / a.k:.0f}")

# ---------------- 4. nível do artigo: o projeto atribuído é o declarado? ----------------
L = []
dec_art = h1.groupby("aid").declarado.max()
for ta in ALTOS:
    top = h1.sort_values(P, ascending=False).drop_duplicates("aid")
    top = top[top[P] >= ta]
    top = top[top.aid.isin(dec_art[dec_art == 1].index)]          # artigos com alguma declaração: o topo é um dos declarados?
    L.append(dict(t_alto=ta, artigos_declarados_com_atribuicao=len(top), acerto_topo=top.declarado.mean() if len(top) else np.nan,
                  fracao_dos_artigos_declarados=len(top) / max((dec_art == 1).sum(), 1)))
mostra("acerto_por_artigo_declarado", pd.DataFrame(L).set_index("t_alto"))

# ---------------- 5. onde falha: com e sem coautor-membro da equipe (registros h = 1) ----------------
# Os três gabaritos (dono, irmã, FAPESP) sub-representam os vínculos sem equipe em comum (SI-1 violada duas vezes):
# a precisão do grupo "sem equipe" é a mais incerta e a mais provavelmente subestimada/superestimada.
L = []
for nome, m_ in [("com coautor-membro", h1.eq_n > 0), ("sem coautor-membro", h1.eq_n == 0)]:
    sub = h1[m_]
    for ta in (0.5, 0.7):
        mk = sub[P] >= ta
        L.append(dict(grupo=nome, t_alto=ta, pares=len(sub), declarados=int(sub.declarado.sum()), atribuidos=int(mk.sum()),
                      precisao=sub.declarado[mk].mean() if mk.any() else np.nan,
                      revocacao=sub.declarado[mk].sum() / max(sub.declarado.sum(), 1)))
mostra("precisao_por_equipe_h1", pd.DataFrame(L).set_index(["grupo", "t_alto"]))
