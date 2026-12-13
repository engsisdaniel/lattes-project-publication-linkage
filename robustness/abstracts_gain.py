"""abstracts_gain: gain from adding the OpenAlex abstract to the article text.

PAIRED comparison: same queries, same candidates, same researchers; only the article vector changes
(title  ->  title + abstract, when there is an abstract). Differences with a 95% CI by bootstrap over researchers (D4).
Strata: does the query article have an abstract?; abstract route (Lattes DOI, title match, none);
article language; decade of publication. In the "no abstract" stratum the article vector does not change, so
any difference there comes only from the CSLS neighbourhood (other articles of the author) or from the model refit:
it serves as a control.

Usage: python robustness/abstracts_gain.py [VARIANT BASE]   (after text_ranking.py --abstracts and text_model.py on both versions)
"""
from linkage import config as cfg
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

D = cfg.D
SEED = cfg.RANKING_SEED; B_MRR, B_AP = 1000, 200
SC = {"cos": "cos (no fitting)", "csls3": "CSLS_3 (no fitting)", "log_text": "logistic: text", "log_all": "logistic: all"}


def load(suf):
    p = pd.read_pickle(f"{D}/pairs_{suf.replace('comb_s', 'res_s')}.pkl")
    e = pd.read_pickle(f"{D}/scores_{suf}.pkl")
    p = p[p.groupby("aid").aid.transform("size") >= 2]
    return p.merge(e[["aid", "pid", "log_text", "log_all"]], on=["aid", "pid"], validate="1:1")


VAR = sys.argv[1] if len(sys.argv) > 1 else "embres_s2000"
BASE = sys.argv[2] if len(sys.argv) > 2 else "emb_s2000"
a, b = load(BASE), load(VAR)
k = ["aid", "pid", "lattes", "declared"]
m = a[k + ["pub_year", "art_language"] + list(SC)].merge(b[k + list(SC)], on=k, suffixes=("_0", "_1"), validate="1:1")
assert len(m) == len(a) == len(b), "the two versions do not have the same pairs"
RZ = f"{D}/abstracts_emb_" + BASE.split("_")[-1] + ".pkl"   # e.g.: abstracts_emb_s2000.pkl
via = pd.read_pickle(RZ).set_index("aid").via.replace("", "none")
m["via"] = m.aid.map(via).fillna("none")
has = pd.read_pickle(RZ).set_index("aid").abstract.fillna("").str.len() > 50
m["has_abstract"] = m.aid.map(has).fillna(False).astype(bool)
m["decade"] = pd.cut(m.pub_year.astype(float), [0, 1999, 2009, 2019, 3000], labels=["up to 1999", "2000-09", "2010-19", "2020+"]).astype(str)
top = m.art_language.value_counts().index[:3]; m["language"] = m.art_language.where(m.art_language.isin(top), "other")
m["abstract"] = m.has_abstract.map({True: "with abstract", False: "no abstract"})
print("pairs", len(m), "queries", m.aid.nunique(), "researchers", m.lattes.nunique())
print("queries whose article has an abstract:", round(m.groupby("aid").has_abstract.first().mean(), 3))

# ---------------- metrics per query ----------------
Q = m.groupby("aid")[["lattes", "abstract", "via", "decade", "language"]].first()
for s in SC:
    for v in ("0", "1"):
        rk = m.groupby("aid")[f"{s}_{v}"].rank(ascending=False, method="average")
        rel = m.declared
        Q[f"rr_{s}_{v}"] = (1 / rk[rel]).groupby(m.aid[rel]).max()
        Q[f"r1_{s}_{v}"] = (rk[rel] <= 1).groupby(m.aid[rel]).mean()

own = Q.lattes.astype("category"); oc = own.cat.codes.values; n_own = oc.max() + 1
pc = m.lattes.map(dict(zip(own.values, oc))).values
rng = np.random.default_rng(SEED)
W = [np.bincount(rng.integers(0, n_own, n_own), minlength=n_own) for _ in range(B_MRR)]


def ci(v): return np.percentile(v, [2.5, 97.5])


def summarize(mask_q, mask_p, stratum_name, value):
    out = []
    qc, cnt = oc[mask_q], np.bincount(oc[mask_q], minlength=n_own)
    for s, lab in SC.items():
        row = dict(stratum=stratum_name, value=value, score=lab, queries=int(mask_q.sum()))
        for met in ("rr", "r1"):
            x0, x1 = Q[f"{met}_{s}_0"].values[mask_q], Q[f"{met}_{s}_1"].values[mask_q]
            s0, s1 = np.bincount(qc, x0, n_own), np.bincount(qc, x1, n_own)
            d = [(w @ (s1 - s0)) / (w @ cnt) for w in W]
            nm = "mrr" if met == "rr" else "rec1"
            row.update({f"{nm}_base": x0.mean(), f"{nm}_variant": x1.mean(), f"d_{nm}": x1.mean() - x0.mean()})
            row[f"d_{nm}_lo"], row[f"d_{nm}_hi"] = ci(d)
        y = m.declared.values[mask_p]; s0, s1 = m[f"{s}_0"].values[mask_p], m[f"{s}_1"].values[mask_p]
        ap0, ap1 = average_precision_score(y, s0), average_precision_score(y, s1)
        dd = []
        for w in W[:B_AP]:
            ww = w[pc[mask_p]]
            dd.append(average_precision_score(y, s1, sample_weight=ww) - average_precision_score(y, s0, sample_weight=ww))
        row.update(ap_base=ap0, ap_variant=ap1, d_ap=ap1 - ap0); row["d_ap_lo"], row["d_ap_hi"] = ci(dd)
        out.append(row)
    return out


R = summarize(np.ones(len(Q), bool), np.ones(len(m), bool), "total", "total")
for st in ("abstract", "via", "decade", "language"):
    for val in sorted(Q[st].unique()):
        mask_q = (Q[st] == val).values
        if mask_q.sum() < 200: continue
        R += summarize(mask_q, m.aid.map(Q[st]).eq(val).values, st, val)
    print("stratum", st, "done", flush=True)

r = pd.DataFrame(R)
os.makedirs(cfg.RES, exist_ok=True); r.to_csv(f"{cfg.RES}/gain_{VAR}_vs_{BASE}.csv", index=False)
pd.set_option("display.width", 220)
col = ["stratum", "value", "score", "queries", "mrr_base", "mrr_variant", "d_mrr", "d_mrr_lo", "d_mrr_hi", "d_rec1", "ap_base", "ap_variant", "d_ap", "d_ap_lo", "d_ap_hi"]
print(r[col].round(3).to_string(index=False))
