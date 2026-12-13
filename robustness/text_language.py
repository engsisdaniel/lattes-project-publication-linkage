"""text_language: same-language bias. Usage: python robustness/text_language.py pairs_emb_s2000 [pairs_tfidf_s2000 ...]

For each language pair (project–article), compares the mean cosine of the declared and undeclared pairs.
Same-language bias: PT–PT with a higher cosine than PT–EN also among the UNDECLARED (level),
which, under a common threshold, favours articles in Portuguese regardless of the link.
Also measures the recall of the declared pairs per language pair at the common threshold that selects the same
fraction of pairs as the prevalence of declared pairs. CI by bootstrap over researchers (B = 1000).
"""
from linkage import config as cfg
import os, sys
import numpy as np, pandas as pd

D = cfg.D
B, SEED = 1000, 20261208
for fname in sys.argv[1:]:
    p = pd.read_pickle(f"{D}/{fname}.pkl")
    p = p[p.groupby("aid").aid.transform("size") >= 2].copy()
    ia = p.art_language.map({"Português": "PT", "Inglês": "EN"}).fillna("other")   # values in Lattes are in Portuguese
    p["pair"] = p.proj_language.fillna("?") + "–" + ia
    p = p[p.pair.isin(["PT–PT", "PT–EN", "EN–EN", "EN–PT"])]
    own = p.lattes.astype("category").cat.codes.values; n = own.max() + 1
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)
    def mean(mask, col):
        x = p[col].values * mask; s = np.bincount(own, x, n); c = np.bincount(own, mask.astype(float), n)
        return x.sum() / mask.sum(), (W @ s) / (W @ c)
    rows = []
    scores = ["cos", "csls5", "csls10", "resid"]
    for col in ["cos_raw"] + [c for c in scores if c in p]:
        # common threshold: selects the same fraction of pairs as the prevalence of declared pairs
        thr = np.quantile(p[col], 1 - p.declared.mean())
        p["_sel"] = (p[col] >= thr).astype(float)
        for pair in ["PT–PT", "PT–EN", "EN–EN", "EN–PT"]:
            m = (p.pair == pair).values
            r = dict(file=fname, score=col, pair=pair, n_pairs=int(m.sum()), n_decl=int((m & p.declared.values).sum()))
            for name, mk in [("decl", m & p.declared.values), ("undecl", m & ~p.declared.values)]:
                v, bs = mean(mk, col); r[f"mean_{name}"] = v; r[f"{name}_lo"], r[f"{name}_hi"] = np.percentile(bs, [2.5, 97.5])
            v, bs = mean(m & p.declared.values, "_sel"); r["recall_common_threshold"] = v
            r["rec_lo"], r["rec_hi"] = np.percentile(bs, [2.5, 97.5])
            rows.append(r)
    out = pd.DataFrame(rows); out.to_csv(f"{cfg.RES}/{fname}_language.csv", index=False)
    print(out.round(3).to_string(index=False))
