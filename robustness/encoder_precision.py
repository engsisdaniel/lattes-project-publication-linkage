"""encoder_precision: precision of the (pairwise) assignment with each model version, out of fold.

Owner label: copies with a declaration (h = 1), where the label is the most complete one available (lower bound of the precision, k < 1).
"Owner or sibling" label: copies where owner and sibling copy declared (pipeline/p07_siblings.py, decl_siblings_pu_<A>.pkl).
Usage: python robustness/encoder_precision.py [TAG ...]   (e.g.: python robustness/encoder_precision.py "" sup)
"""
from linkage import config as cfg
import sys, os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
D = cfg.D; N = cfg.SAMPLE; AM = cfg.label(N)
TAGS = sys.argv[1:] or ["", "sup"]
j = pd.read_pickle(f"{D}/decl_siblings_pu_{AM}.pkl").set_index(["aid", "pid"]).index
L = []
for tag in TAGS:
    o = pd.read_pickle(f"{D}/pi_pu_{tag}{AM}.pkl")
    o["s_or"] = o.declared | o.set_index(["aid", "pid"]).index.isin(j)
    dist = pd.read_csv(f"{cfg.RES}/distribution_pu_{tag}{AM}.csv", dtype={"k": str}).set_index(["k", "recalibration"])
    for col in ("pi_k1.0_raw", "pi_k0.8_cal"):
        for name, sub, lab in [("owner", o[o.h == 1], "declared"),
                               ("owner or sibling", o[(o.h == 1) & o.pid.isin(j.get_level_values(1))], "s_or")]:
            y, s = sub[lab].values, sub[col].values
            if y.sum() == 0 or y.min() == y.max():
                print(f"{tag or 'generic MiniLM'} {col} {name}: no positives in this sample, skipped"); continue
            row = dict(model=tag or "generic MiniLM", pi=col, label=name, pairs=len(sub), positives=int(y.sum()),
                       AP=average_precision_score(y, s), MRR_declared=dist.loc[(col.split("_")[1][1:], col.split("_")[2]), "mrr_declared"])
            for t in (0.7, 0.5, 0.3):
                m = s >= t; row[f"n@{t}"] = int(m.sum()); row[f"prec@{t}"] = y[m].mean() if m.any() else np.nan; row[f"rec@{t}"] = y[m].sum() / y.sum()
            order = np.argsort(-s); tp = np.cumsum(y[order]); i = np.searchsorted(tp, 0.5 * tp[-1]); row["prec@rec0.5"] = tp[i] / (i + 1)
            L.append(row)
r = pd.DataFrame(L); os.makedirs(cfg.RES, exist_ok=True); r.to_csv(f"{cfg.RES}/assignment_precision.csv", index=False)
pd.set_option("display.width", 250); print(r.round(3).to_string(index=False))
