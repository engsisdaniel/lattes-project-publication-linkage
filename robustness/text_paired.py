"""text_paired: paired comparison embeddings vs. TF-IDF on the same sample (same queries), by article language.
Difference in MRR and recall@1 with a CI by bootstrap over researchers. Output: results/paired_emb_tfidf_<sample>.csv
Usage: python robustness/text_paired.py [s2000]
"""
from linkage import config as cfg
import os, sys
import numpy as np, pandas as pd

D = cfg.D
B, SEED = 1000, 20261208
SM = sys.argv[1] if len(sys.argv) > 1 else "s2000"   # sample of the two text_ranking.py runs
e = pd.read_pickle(f"{D}/queries_emb_{SM}.pkl"); t = pd.read_pickle(f"{D}/queries_tfidf_{SM}.pkl")
k = ["aid", "ranking"]
m = e[k + ["lattes", "language", "n_cand", "rr", "rec@1"]].merge(t[k + ["rr", "rec@1"]], on=k, suffixes=("_emb", "_tf"))
m = m[m.n_cand >= 2]
m["language"] = m.language.where(m.language.isin(["Português", "Inglês"]), "other")   # values in Lattes are in Portuguese
rows = []
for (rk, lang), g in [((o, "all"), g) for o, g in m.groupby("ranking")] + list(m.groupby(["ranking", "language"])):
    for met in ["rr", "rec@1"]:
        d = (g[f"{met}_emb"] - g[f"{met}_tf"]).groupby(g.lattes).agg(["sum", "count"])
        n = len(d); rng = np.random.default_rng(SEED)
        W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)])
        bs = (W @ d["sum"].values) / (W @ d["count"].values)
        rows.append(dict(ranking=rk, language=lang, metric=met, n_queries=len(g),
                         emb=g[f"{met}_emb"].mean(), tfidf=g[f"{met}_tf"].mean(),
                         diff=d["sum"].sum() / d["count"].sum(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5)))
r = pd.DataFrame(rows)
os.makedirs(cfg.RES, exist_ok=True)
r.to_csv(f"{cfg.RES}/paired_emb_tfidf_{SM}.csv", index=False)
print(r[r.ranking.isin(["cos", "csls3", "cos+temporal"])].round(3).to_string(index=False))
