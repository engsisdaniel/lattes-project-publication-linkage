"""p10: direct test of SI-1 with known positives.

Known positive: pair (owner's article, owner's copy) whose article was declared by the sibling copy of the same project in
another member's CV (p07_siblings.py, decl_siblings_pu_<A>.pkl). Then y = 1, and the owner's declaration s varies.
SI-1 says P(s=1 | y=1, x, g) = c_g: within stratum g, the pair features x do not predict the declaration.

Tests (logistic s ~ g + x on the known positives):
  T1 all known positives;  T2 only owner copies that filled the field (h=1): tests the revised SI-2 (constant k).
  Likelihood ratio of the x block (df = number of features), standardized coefficients with CI by bootstrap over
  copies (pairs of the same copy are dependent) and declaration rate by tercile of each feature.
Caveats: only projects with several members who declare (~11% of the copies); y = 1 comes from the colleague, so the test
cannot see a bias shared by both; it depends on the matching between copies (D5).

--source sucupira_hp uses the Sucupira positives instead (external to Lattes, many more pairs, precision >= 0.85): output
si1_test_pu_<tag><A>_sucupira_hp.csv. Report it beside the sibling test, never alone.

Usage: python pipeline/p10_si1_test.py [--tag ""] [--B 1000] [--source sibling|sucupira_hp]
"""
from linkage import config as cfg
import argparse, os
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2
from linkage.pu_common import GV

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.SAMPLE)
ap.add_argument("--tag", default=""); ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--source", default="sibling", choices=["sibling", "sucupira_hp"],
                help="known positives: sibling copies (p07) or Sucupira, projects with up to 5 articles (robustness/suc4_precision.py)")
args = ap.parse_args()
D = cfg.D; N = args.N; AM = cfg.label(N); SEED = cfg.SEED
XF = ["cos", "csls3", "team_n", "team_fmem", "team_faut", "coord_author", "inside", "d_start", "log_ncand", "desc_empty"]

f = pd.read_pickle(f"{D}/feat_pu_{args.tag}{AM}.pkl")
e = pd.read_pickle(f"{D}/strata_pu_{AM}.pkl").set_index("lattes"); f = f.join(e, on="lattes")
sen = f.t_start - f.phd_year
f["g_sen"] = np.select([sen.isna() | (sen < 0), sen < 10], ["before PhD", "0-9 years"], "10+ years")
f["g_cohort"] = np.where(f.t_start < 2010, "up to 2009", "2010+")              # 2 classes: the sample is small
f["g_coord"] = np.where(f.owner_is_lead.fillna(False).astype(bool), "coordinator", "member")
f["g_pq"] = np.where(f.pq, "PQ", "non-PQ")
if args.source == "sibling":
    j = pd.read_pickle(f"{D}/decl_siblings_pu_{AM}.pkl")[["aid", "pid"]]
else:   # precision < 1 (lower bound 0.85): false positives have s = 0 and low x, so the test leans towards rejecting SI-1
    j = pd.read_pickle(f"{D}/sucupira/pairs_main.pkl")
    j = j[j.suc_main & j.band.eq("1-5")][["aid", "pid"]].drop_duplicates()
k = f.merge(j, on=["aid", "pid"]).reset_index(drop=True)


def logit(M, y, l2=1e-3):
    def fn(b):
        q = np.clip(expit(M @ b), 1e-12, 1 - 1e-12)
        return -(y * np.log(q) + (1 - y) * np.log1p(-q)).sum() + l2 * b[1:] @ b[1:], M.T @ (q - y) + 2 * l2 * np.r_[0, b[1:]]
    r = minimize(fn, np.zeros(M.shape[1]), jac=True, method="L-BFGS-B"); return r.x, -r.fun


rng = np.random.default_rng(SEED); L = []
for name, d in [("T1 all known positives", k), ("T2 owner copy filled (h=1)", k[k.h == 1])]:
    d = d.reset_index(drop=True); y = d.declared.values.astype(float)
    if len(d) < 20 or y.min() == y.max():
        print(f"\n{name}: pairs {len(d)}, declared by the owner {int(y.sum())}: no variation for the test (small sample), skipped")
        continue
    G = pd.get_dummies(d[GV], drop_first=True).astype(float).values
    Xs = d[XF].astype(float); Xs = ((Xs - Xs.mean()) / Xs.std(ddof=0).replace(0, 1)).values
    M0 = np.hstack([np.ones((len(d), 1)), G]); M1 = np.hstack([M0, Xs])
    b0, l0 = logit(M0, y); b1, l1 = logit(M1, y)
    LR = 2 * (l1 - l0); pv = chi2.sf(LR, Xs.shape[1])
    cps = d.pid.unique(); idx = d.groupby("pid").indices; Bc = []
    for _ in range(args.B):
        ii = np.concatenate([idx[c_] for c_ in rng.choice(cps, len(cps))])
        if y[ii].min() == y[ii].max(): continue
        Bc.append(logit(M1[ii], y[ii])[0][-Xs.shape[1]:])
    Bc = np.array(Bc)
    print(f"\n{name}: pairs {len(d)} | copies {d.pid.nunique()} | declared by the owner {int(y.sum())} ({y.mean():.2f})")
    print(f"  likelihood ratio of the x block: {LR:.1f} (df {Xs.shape[1]}), p = {pv:.3g}")
    for i_, xf in enumerate(XF):
        lo, hi = np.percentile(Bc[:, i_], [2.5, 97.5]) if len(Bc) else (np.nan, np.nan)
        terc = pd.qcut(d[xf].rank(method="first"), 3, labels=["low", "mid", "high"])
        rate = pd.Series(y).groupby(terc.values).mean()
        L.append(dict(test=name, feature=xf, std_coef=b1[M0.shape[1] + i_], ci_lo=lo, ci_hi=hi,
                      rate_tercile_low=rate.get("low"), rate_tercile_mid=rate.get("mid"), rate_tercile_high=rate.get("high"),
                      n=len(d), copies=d.pid.nunique(), declared=int(y.sum()), LR=LR, df=Xs.shape[1], p_x_block=pv))
        print(f"  {xf:12s} coef {b1[M0.shape[1] + i_]:+.2f} [{lo:+.2f}; {hi:+.2f}]  declaration by tercile: "
              + " / ".join(f"{rate.get(t_, np.nan):.2f}" for t_ in ("low", "mid", "high")))
os.makedirs(cfg.RES, exist_ok=True)
SUF = "" if args.source == "sibling" else f"_{args.source}"
pd.DataFrame(L).to_csv(f"{cfg.RES}/si1_test_pu_{args.tag}{AM}{SUF}.csv", index=False)
