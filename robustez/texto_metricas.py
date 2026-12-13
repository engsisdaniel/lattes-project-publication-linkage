"""texto_metricas: médias com IC 95% por bootstrap que reamostra pesquisadores inteiros (D4), global e por estrato.

Uso: python robustez/texto_metricas.py consultas_tfidf [consultas_emb_am3000 ...]
Saída: resultados/<arquivo>_<estrato>.csv
"""
from vinculo import config as cfg
import os, sys
import numpy as np, pandas as pd

D = cfg.D
B, SEED = 1000, 20261208
MET = ["rec@1", "rec@3", "rec@5", "rr"]


def coorte(a):
    return pd.cut(a, [0, 1999, 2004, 2009, 2014, 2019, 2026],
                  labels=["≤1999", "2000–04", "2005–09", "2010–14", "2015–19", "2020–26"])


def faixa_desc(n):
    return pd.cut(n, [-1, 0, 199, 799, 10**9], labels=["vazia", "1–199", "200–799", "≥800"])


def faixa_cand(n):
    return pd.cut(n, [0, 1, 3, 7, 15, 10**9], labels=["1", "2–3", "4–7", "8–15", ">15"])


def boot(df):
    """Média por consulta, IC por reamostragem de pesquisadores (mesmos pesos para todas as ordenações)."""
    g = df.groupby("lattes")[MET].agg(["sum", "count"])
    n = len(g)
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)
    cnt = g[(MET[0], "count")].values.astype(np.float32)
    out = {"n_consultas": len(df), "n_pesq": n}
    for m in MET:
        bs = (W @ g[(m, "sum")].values.astype(np.float32)) / (W @ cnt)
        out[m] = df[m].mean(); out[m + "_lo"], out[m + "_hi"] = np.percentile(bs, [2.5, 97.5])
    return pd.Series(out)


def tabela(res, by=None):
    keys = ["ordem"] + ([by] if by else [])
    return res.groupby(keys, observed=True).apply(boot, include_groups=False).reset_index()


for arq in sys.argv[1:]:
    r = pd.read_pickle(f"{D}/{arq}.pkl")
    r["coorte"] = coorte(r.ini_decl); r["desc"] = faixa_desc(r.len_desc_decl.fillna(0)); r["cand"] = faixa_cand(r.n_cand)
    top = r.idioma.fillna("?").value_counts().index[:3]
    r["idioma_art"] = r.idioma.fillna("?").where(r.idioma.fillna("?").isin(top), "outro")
    r["fim"] = np.where(r.fim_imp_decl, "imputado", "declarado")
    if "idioma_proj_decl" in r:
        ia = r.idioma.map({"Português": "PT", "Inglês": "EN"}).fillna("outro")
        r["par_idioma"] = r.idioma_proj_decl.fillna("?") + "–" + ia
    base = r[r.n_cand >= 2]
    os.makedirs(cfg.RES, exist_ok=True)
    resumo = dict(consultas=r.aid.nunique(), frac_1cand=float((r.groupby("aid").n_cand.first() == 1).mean()),
                  frac_titulo_no_projeto=float(r.groupby("aid").titulo_no_projeto.first().mean()),
                  frac_art_vazio=float(r.groupby("aid").art_vazio.first().mean()), L=float(r.L.iloc[0]))
    pd.Series(resumo).to_csv(f"{cfg.RES}/{arq}_resumo.csv")
    print(arq, resumo)
    tabela(base).to_csv(f"{cfg.RES}/{arq}_global.csv", index=False)
    tabela(base[~base.titulo_no_projeto]).to_csv(f"{cfg.RES}/{arq}_global_sem_titulo_no_projeto.csv", index=False)
    for by in ["coorte", "desc", "cand", "idioma_art", "fim"] + (["par_idioma"] if "par_idioma" in r else []):
        sub = base if by != "cand" else r
        tabela(sub, by).to_csv(f"{cfg.RES}/{arq}_{by}.csv", index=False)
    print(pd.read_csv(f"{cfg.RES}/{arq}_global.csv").round(3).to_string())
