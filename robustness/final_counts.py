"""final_counts: how many links / non-links the frozen model infers on the locked test set, and how reliable they are.
Reads only the files written by pipeline/p12_final.py apply (no refit, no new evaluation choice). Run with PARTITION=test.

pi_ij is the prior probability of the link (out of the test's own declarations). Under calibration (protocol §8.8, observed /
predicted = 0.96 on the declared copies), a set of pairs with probabilities pi has an expected number of true links
sum(pi), so its expected precision is mean(pi) and the expected number of missed links among the pairs left out is the
sum of their pi. Reported by band of pi and for thresholds tau (link inferred if pi >= tau):
  pairs, declared among them, expected true links (sum pi), expected precision (mean pi), share of all expected links
  captured (expected recall), and the same net of the placebo floor (off-author placebo pi, a lower bound of the false
  positive rate of a non-link that looks like a link only by chance).
Also the declared recall at each tau (share of the declared pairs with pi >= tau), which does not depend on calibration.

Output: results/test/final/counts_*.csv. Usage: PARTITION=test SAMPLE=0 python robustness/final_counts.py
"""
from linkage import config as cfg
import numpy as np, pandas as pd

if cfg.PARTITION != "test": raise SystemExit("run with PARTITION=test")
D = cfg.D; AM = cfg.label(); R = cfg.results("final")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
def show(name, df): df.to_csv(f"{R}/counts_{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)

o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "lattes", "declared", "pi_ksucX_raw"]].rename(columns={"pi_ksucX_raw": "pi"})
floor = float(pd.read_csv(f"{cfg.RES}/distribution_pu_{AM}.csv").pi_placebo_off_author.iloc[0])
pi, d = o.pi.values.astype(float), o.declared.values.astype(bool)
E = pi.sum(); En = np.clip(pi - floor, 0, None).sum()
show("totals", pd.Series({"pairs": len(o), "declared pairs": d.sum(), "declared share": d.mean(),
                          "copies": o.pid.nunique(), "articles (in CV)": o.aid.nunique(), "researchers": o.lattes.nunique(),
                          "expected links, sum pi": E, "expected links net of floor": En, "placebo floor per pair": floor,
                          "expected links / pairs": E / len(o), "expected links net / pairs": En / len(o),
                          "expected undeclared links (net)": En - d.sum()}).to_frame("value"))

bands = [0, .05, .1, .2, .3, .5, .7, .9, 1.0001]
o["band"] = pd.cut(o.pi, bands, right=False)
g = o.groupby("band", observed=True)
show("by_band", pd.DataFrame({"pairs": g.size(), "share_pairs": g.size() / len(o), "declared": g.declared.sum(),
                              "declared_share": g.declared.mean(), "expected_links": g.pi.sum(), "mean_pi": g.pi.mean(),
                              "expected_links_net": g.pi.apply(lambda v: np.clip(v - floor, 0, None).sum())}))
rows = []
for tau in (.1, .2, .3, .4, .5, .6, .7, .8, .9):
    m = pi >= tau
    rows.append(dict(tau=tau, links_inferred=int(m.sum()), share_pairs=m.mean(), non_links=int((~m).sum()),
                     expected_precision=pi[m].mean() if m.any() else np.nan,
                     expected_true_links_in=pi[m].sum(), expected_recall=pi[m].sum() / E,
                     expected_missed_links=pi[~m].sum(), expected_npv=1 - pi[~m].mean(),
                     declared_recall=(m & d).sum() / d.sum(), declared_share_of_inferred=(m & d).sum() / max(m.sum(), 1)))
show("by_threshold", pd.DataFrame(rows).set_index("tau"))
# per article: number of projects inferred (D1: 0 or more)
art = o.groupby("aid").pi.agg(lambda v: (1 - np.prod(1 - v)))
show("articles", pd.Series({"articles": len(art), "P(at least one project) mean": art.mean(),
                            "articles with P >= 0.5": (art >= .5).sum(), "share": (art >= .5).mean(),
                            "articles with a declared project": o.groupby("aid").declared.max().sum()}).to_frame("value"))
