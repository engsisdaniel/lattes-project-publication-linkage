"""texto_pareado: comparação pareada embeddings vs. TF-IDF na mesma amostra (mesmas consultas), por idioma do artigo.
Diferença de MRR e recall@1 com IC por bootstrap de pesquisadores. Saída: resultados/pareado_emb_tfidf.csv
"""
from vinculo import config as cfg
import os
import numpy as np, pandas as pd

D = cfg.D
B, SEED = 1000, 20261208
import sys
AM_ = sys.argv[1] if len(sys.argv) > 1 else "am2000"   # amostra das duas rodadas de texto_ranking.py
e = pd.read_pickle(f"{D}/consultas_emb_{AM_}.pkl"); t = pd.read_pickle(f"{D}/consultas_tfidf_{AM_}.pkl")
k = ["aid", "ordem"]
m = e[k + ["lattes", "idioma", "n_cand", "rr", "rec@1"]].merge(t[k + ["rr", "rec@1"]], on=k, suffixes=("_emb", "_tf"))
m = m[m.n_cand >= 2]
m["idioma"] = m.idioma.where(m.idioma.isin(["Português", "Inglês"]), "outro")
rows = []
for (ordem, idi), g in [((o, "todos"), g) for o, g in m.groupby("ordem")] + list(m.groupby(["ordem", "idioma"])):
    for met in ["rr", "rec@1"]:
        d = (g[f"{met}_emb"] - g[f"{met}_tf"]).groupby(g.lattes).agg(["sum", "count"])
        n = len(d); rng = np.random.default_rng(SEED)
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)])
        bs = (W @ d["sum"].values) / (W @ d["count"].values)
        rows.append(dict(ordem=ordem, idioma=idi, metrica=met, n_consultas=len(g),
                         emb=g[f"{met}_emb"].mean(), tfidf=g[f"{met}_tf"].mean(),
                         dif=d["sum"].sum() / d["count"].sum(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
r = pd.DataFrame(rows)
os.makedirs(cfg.RES, exist_ok=True)
r.to_csv(f"{cfg.RES}/pareado_emb_tfidf_{AM_}.csv", index=False)
print(r[r.ordem.isin(["cos", "csls3", "cos+temporal"])].round(3).to_string(index=False))
