"""texto_idioma: viés de mesmo idioma. Uso: python robustez/texto_idioma.py pares_emb_am2000 [pares_tfidf_am2000 ...]

Para cada par de idiomas (projeto–artigo), compara o cosseno médio dos pares declarados e não declarados.
Viés de mesmo idioma: PT–PT com cosseno mais alto que PT–EN também entre os NÃO declarados (nível),
o que, sob um limiar comum, favorece artigos em português independentemente do vínculo.
Também mede a revocação dos declarados por par de idiomas no limiar comum que seleciona a mesma
fração de pares que a prevalência de declarados. IC por bootstrap de pesquisadores (B = 1000).
"""
from vinculo import config as cfg
import os, sys
import numpy as np, pandas as pd

D = cfg.D
B, SEED = 1000, 20261208
for arq in sys.argv[1:]:
    p = pd.read_pickle(f"{D}/{arq}.pkl")
    p = p[p.groupby("aid").aid.transform("size") >= 2].copy()
    ia = p.idioma_art.map({"Português": "PT", "Inglês": "EN"}).fillna("outro")
    p["par"] = p.idioma_proj.fillna("?") + "–" + ia
    p = p[p.par.isin(["PT–PT", "PT–EN", "EN–EN", "EN–PT"])]
    own = p.lattes.astype("category").cat.codes.values; n = own.max() + 1
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)
    def media(mask, col):
        x = p[col].values * mask; s = np.bincount(own, x, n); c = np.bincount(own, mask.astype(float), n)
        return x.sum() / mask.sum(), (W @ s) / (W @ c)
    rows = []
    escores = ["cos", "csls5", "csls10", "resid"]
    for col in ["cos_bruto"] + [c for c in escores if c in p]:
        # limiar comum: seleciona a mesma fração de pares que a prevalência de declarados
        thr = np.quantile(p[col], 1 - p.declarado.mean())
        p["_sel"] = (p[col] >= thr).astype(float)
        for par in ["PT–PT", "PT–EN", "EN–EN", "EN–PT"]:
            m = (p.par == par).values
            r = dict(arquivo=arq, escore=col, par=par, n_pares=int(m.sum()), n_decl=int((m & p.declarado.values).sum()))
            for nome, mk in [("decl", m & p.declarado.values), ("nao_decl", m & ~p.declarado.values)]:
                v, bs = media(mk, col); r[f"media_{nome}"] = v; r[f"{nome}_lo"], r[f"{nome}_hi"] = np.percentile(bs, [2.5, 97.5])
            v, bs = media(m & p.declarado.values, "_sel"); r["revocacao_limiar_comum"] = v
            r["rev_lo"], r["rev_hi"] = np.percentile(bs, [2.5, 97.5])
            rows.append(r)
    out = pd.DataFrame(rows); out.to_csv(f"{cfg.RES}/{arq}_idioma.csv", index=False)
    print(out.round(3).to_string(index=False))
