"""text_pooled: discrimination pooled across researchers (all candidate pairs under a single threshold).

Within a query, any shift that depends only on the article or on the author does not change the order.
In a per-pair classifier with a common threshold (π_ij > τ, §6), the author's baseline level starts to matter.
This metric measures that: ROC-AUC and average precision (AP) of declared vs. undeclared, pooling the
pairs of all queries. CI by bootstrap over researchers (B = 100).
Usage: python robustness/text_pooled.py pairs_tfidf [pairs_emb_s2000 ...]
"""
from linkage import config as cfg
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

D = cfg.D
B, SEED = 100, 20261208
for fname in sys.argv[1:]:
    p = pd.read_pickle(f"{D}/{fname}.pkl")
    p = p[p.groupby("aid").aid.transform("size") >= 2]
    codes = p.lattes.astype("category").cat.codes.values; n = codes.max() + 1
    rng = np.random.default_rng(SEED)
    W = [np.bincount(rng.integers(0, n, n), minlength=n)[codes] for _ in range(B)]
    y = p.declared.values
    rows = []
    for k in [c for c in p.columns if c in ("temporal", "cos", "delta_art", "resid", "resid_z", "cos+temporal") or c.startswith("csls")]:
        s = p[k].values
        auc = [roc_auc_score(y, s, sample_weight=w) for w in W]
        apr = [average_precision_score(y, s, sample_weight=w) for w in W]
        rows.append(dict(ranking=k, auc=roc_auc_score(y, s), auc_lo=np.percentile(auc, 2.5), auc_hi=np.percentile(auc, 97.5),
                         ap=average_precision_score(y, s), ap_lo=np.percentile(apr, 2.5), ap_hi=np.percentile(apr, 97.5),
                         prevalence=y.mean(), n_pairs=len(y)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{cfg.RES}/{fname}_pooled.csv", index=False)
