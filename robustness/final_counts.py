"""final_counts: how many links / non-links the frozen model infers on the locked test set, and how reliable they are.
Reads only the files written by pipeline/p12_final.py apply (no refit, no new evaluation choice). Run with PARTITION=test.

pi_ij is the prior probability of the link (out of the test's own declarations). Under calibration (protocol §8.8, observed /
predicted = 0.96 on the declared copies), a set of pairs with probabilities pi has an expected number of true links
sum(pi), so its expected precision is mean(pi) and the expected number of missed links among the pairs left out is the
sum of their pi. Reported by band of pi and for thresholds tau (link inferred if pi >= tau):
  pairs, declared among them, expected true links (sum pi), expected precision (mean pi), share of all expected links
  captured (expected recall), and the same net of the placebo floor (sum pi - floor x pairs, as in p08; the off-author placebo pi is the mass
  the model gives to pairs that cannot be links, so it is subtracted from every pair, not clipped per pair).
Also the declared recall at each tau (share of the declared pairs with pi >= tau), which does not depend on calibration.

Three columns: development (pi out of fold, p08), locked test (pi of the model fitted on the whole development set, p12
apply) and the whole base (both together; each part keeps its own placebo floor).
Output: results/test/final/counts_*.csv. Usage: PARTITION=test SAMPLE=0 python robustness/final_counts.py
"""
from linkage import config as cfg
import numpy as np, pandas as pd

if cfg.PARTITION != "test": raise SystemExit("run with PARTITION=test (it reads the development files too)")
AM = cfg.label(); R = cfg.results("final")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def show(name, df): df.to_csv(f"{R}/counts_{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)


def part(D, RES):
    o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "lattes", "declared", "pi_ksucX_raw"]].rename(columns={"pi_ksucX_raw": "pi"})
    dd = pd.read_csv(f"{RES}/distribution_pu_{AM}.csv")
    dd = dd[(dd.k.astype(str) == "sucX") & (dd.recalibration == "raw")]
    o["floor"] = float(dd.pi_placebo_off_author.iloc[0])
    return o


P = {"development": part(cfg.DEV_D, cfg.DEV_RES), "locked test": part(cfg.D, cfg.RES)}
P["whole base"] = pd.concat(P.values(), ignore_index=True)
bands = [0, .05, .1, .2, .3, .5, .7, .9, 1.0001]
T, B, H, A = {}, [], [], {}
for name, o in P.items():
    pi, d, fl = o.pi.values.astype(float), o.declared.values.astype(bool), o.floor.values
    E = pi.sum(); En = (pi - fl).sum()   # net of the floor as in p08 (sum pi - floor x pairs), not clipped per pair
    T[name] = {"pairs": len(o), "declared pairs": d.sum(), "declared share": d.mean(),
               "copies": o.pid.nunique(), "articles (in CV)": o.aid.nunique(), "researchers": o.lattes.nunique(),
               "expected links, sum pi": E, "expected links net of floor": En, "placebo floor per pair": fl.mean(),
               "expected links / pairs": E / len(o), "expected links net / pairs": En / len(o),
               "declared / expected links net": d.sum() / En, "expected undeclared links (net)": En - d.sum()}
    o = o.assign(band=pd.cut(o.pi, bands, right=False), net=pi - fl); g = o.groupby("band", observed=True)
    B.append(pd.DataFrame({"pairs": g.size(), "share_pairs": g.size() / len(o), "declared": g.declared.sum(),
                           "declared_share": g.declared.mean(), "expected_links": g.pi.sum(), "mean_pi": g.pi.mean(),
                           "expected_links_net": g.net.sum()}).assign(part=name).set_index("part", append=True))
    for tau in (.1, .2, .3, .4, .5, .6, .7, .8, .9):
        m = pi >= tau
        H.append(dict(part=name, tau=tau, links_inferred=int(m.sum()), share_pairs=m.mean(), non_links=int((~m).sum()),
                      expected_precision=pi[m].mean() if m.any() else np.nan, expected_true_links_in=pi[m].sum(),
                      expected_recall=pi[m].sum() / E, expected_missed_links=pi[~m].sum(), expected_npv=1 - pi[~m].mean(),
                      declared_recall=(m & d).sum() / d.sum(), declared_share_of_inferred=(m & d).sum() / max(m.sum(), 1)))
    art = 1 - np.exp(pd.Series(np.log1p(-np.clip(pi, 0, 1 - 1e-12))).groupby(o.aid.values).sum())
    A[name] = {"articles (in CV)": len(art), "mean P(at least one project)": art.mean(),
               "articles with P >= 0.5": (art >= .5).sum(), "share": (art >= .5).mean(),
               "articles with a declared project": o.groupby("aid").declared.max().sum()}
show("totals", pd.DataFrame(T))
show("by_band", pd.concat(B).swaplevel().sort_index())
show("by_threshold", pd.DataFrame(H).set_index(["part", "tau"]))
show("articles", pd.DataFrame(A))
