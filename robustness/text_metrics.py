"""text_metrics: means with a 95% CI by bootstrap resampling whole researchers (D4), overall and by stratum.

Usage: python robustness/text_metrics.py queries_tfidf [queries_emb_s3000 ...]
Output: results/<file>_<stratum>.csv
"""
from linkage import config as cfg
import os, sys
import numpy as np, pandas as pd

D = cfg.D
B, SEED = 1000, 20261208
MET = ["rec@1", "rec@3", "rec@5", "rr"]


def cohort(a):
    return pd.cut(a, [0, 1999, 2004, 2009, 2014, 2019, 2026],
                  labels=["≤1999", "2000–04", "2005–09", "2010–14", "2015–19", "2020–26"])


def desc_band(n):
    return pd.cut(n, [-1, 0, 199, 799, 10**9], labels=["empty", "1–199", "200–799", "≥800"])


def cand_band(n):
    return pd.cut(n, [0, 1, 3, 7, 15, 10**9], labels=["1", "2–3", "4–7", "8–15", ">15"])


def boot(df):
    """Mean per query, CI by resampling researchers (same weights for every ranking)."""
    g = df.groupby("lattes")[MET].agg(["sum", "count"])
    n = len(g)
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(B)]).astype(np.float32)
    cnt = g[(MET[0], "count")].values.astype(np.float32)
    out = {"n_queries": len(df), "n_researchers": n}
    for m in MET:
        bs = (W @ g[(m, "sum")].values.astype(np.float32)) / (W @ cnt)
        out[m] = df[m].mean(); out[m + "_lo"], out[m + "_hi"] = np.percentile(bs, [2.5, 97.5])
    return pd.Series(out)


def table(res, by=None):
    keys = ["ranking"] + ([by] if by else [])
    return res.groupby(keys, observed=True).apply(boot, include_groups=False).reset_index()


for fname in sys.argv[1:]:
    r = pd.read_pickle(f"{D}/{fname}.pkl")
    r["cohort"] = cohort(r.start_decl); r["desc"] = desc_band(r.desc_len_decl.fillna(0)); r["cand"] = cand_band(r.n_cand)
    top = r.language.fillna("?").value_counts().index[:3]
    r["art_language"] = r.language.fillna("?").where(r.language.fillna("?").isin(top), "other")
    r["end"] = np.where(r.end_imputed_decl, "imputed", "declared")
    if "proj_language_decl" in r:
        ia = r.language.map({"Português": "PT", "Inglês": "EN"}).fillna("other")   # language values in Lattes are in Portuguese
        r["language_pair"] = r.proj_language_decl.fillna("?") + "–" + ia
    base = r[r.n_cand >= 2]
    os.makedirs(cfg.RES, exist_ok=True)
    summary = dict(queries=r.aid.nunique(), frac_1cand=float((r.groupby("aid").n_cand.first() == 1).mean()),
                   frac_title_in_project=float(r.groupby("aid").title_in_project.first().mean()),
                   frac_art_empty=float(r.groupby("aid").art_empty.first().mean()), L=float(r.L.iloc[0]))
    pd.Series(summary).to_csv(f"{cfg.RES}/{fname}_summary.csv")
    print(fname, summary)
    table(base).to_csv(f"{cfg.RES}/{fname}_overall.csv", index=False)
    table(base[~base.title_in_project]).to_csv(f"{cfg.RES}/{fname}_overall_without_title_in_project.csv", index=False)
    for by in ["cohort", "desc", "cand", "art_language", "end"] + (["language_pair"] if "language_pair" in r else []):
        sub = base if by != "cand" else r
        table(sub, by).to_csv(f"{cfg.RES}/{fname}_{by}.csv", index=False)
    print(pd.read_csv(f"{cfg.RES}/{fname}_overall.csv").round(3).to_string())
