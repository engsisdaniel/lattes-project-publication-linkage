"""propensity_x: estimator under SI-1′ (protocol §6.1, revision of 2026-12-13), with Gamma bounds and G3 validation.

SI-1′: e(x, g) = P(s=1 | y=1, x, g) depends on the stratum g and on salience attributes of the pair, and is the same on the
known positives (pairs declared by a sibling copy, improvement 1) and on the other links.
Structure (that of the per-copy model, pipeline p07 to p09): e(x, g) = p_g k(x, g).
  filling p_g: the copy with a link fills the field with a probability that depends only on g (estimated by the likelihood);
  completeness k(x, g): in the filled copy, each link is declared with prob. k(x, g), estimated on the known positives
     of owner copies that filled the field (T2 of p10).
     g: coordinator/member, PQ, start 2010+ (the sample is small); salience: inside, team_faut, csls3.
  Why not estimate e(x, g) directly (SAR with a given propensity): e ~ 0.05 for most pairs, and dividing by it leaves
  pi poorly determined (the likelihood of s = 0 is almost uninformative). k ~ 0.45 is well conditioned.
  Uncertainty of k: bootstrap over copies of the known positives, propagated to the totals (--Be replicates).
  Out of fold (D4): the propensity and the link of each fold are fitted without the fold's researchers.
Bounds (partial identification): true completeness in [k_hat / G, G k_hat] (capped at 1), G = 1.25; 1.5; 2.
  Totals: worst case with a uniform scale (k_hat / G gives the maximum, G k_hat the minimum).
  RQ2 ratios (links per copy, group A / group B): worst case with opposite scales in the two groups.
G3 validation: truth = (pi, e) of this fit, which violates SI-1 as in the data. Compares EN, SAR, COP k=0.45 and this
estimator, with the completeness re-estimated on simulated links of filled copies (ideal case: no selection bias).
Usage: python robustness/propensity_x.py [--tag sup] [--Be 30] [--R 3] [--sub 0]
"""
from linkage import config as cfg
import sys, argparse, time
import numpy as np, pandas as pd
ap0 = argparse.ArgumentParser(); ap0.add_argument("--tag", default="sup"); ap0.add_argument("--Be", type=int, default=30)
ap0.add_argument("--R", type=int, default=3); ap0.add_argument("--sub", type=int, default=0)
a0 = ap0.parse_args()
sys.argv = [sys.argv[0], str(cfg.SAMPLE), "--tag", a0.tag, "--R", "0", "--sub", str(a0.sub)]
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pu_estimators.py")).read()
exec(src[:src.index("# ---------------- fit on the whole sample")])      # data, folds, EN, SAR, COP, c_summary
from scipy.optimize import minimize
from scipy.special import expit
from linkage.pu_common import fit
from sklearn.metrics import average_precision_score
GAMMAS = [1.25, 1.5, 2.0]
ones_p, ones_c = np.ones(len(p)), np.ones(nC)

# ---------------- propensity design ----------------
SAL = ["inside", "team_faut", "csls3"]
gp = pd.DataFrame({"coord": copies.g_coord.values[jc] == "coordinator", "pq": copies.g_pq.values[jc] == "PQ",
                   "recent": p.t_start.values >= 2010}).astype(float)
S = p[SAL].astype(float); S = (S - S.mean()) / S.std(ddof=0)
E = np.column_stack([np.ones(len(p)), gp.values, S.values])
ENAMES = ["intercept", "coordinator", "PQ", "start 2010+"] + SAL
j = pd.read_pickle(f"{D}/decl_siblings_pu_{AM}.pkl")[["aid", "pid"]]
kp_all = p.reset_index().merge(j, on=["aid", "pid"])["index"].values
kp = kp_all[h_obs[jc[kp_all]] == 1]                                 # completeness: only owner copies that filled the field
log(f"known positives {len(kp_all)} | in filled copies {len(kp)} ({len(np.unique(p.pid.values[kp]))} copies)")


def fit_e(idx, l2=1.0):
    """Propensity on the known positives idx (y = 1); moderate L2: small sample."""
    y = s_obs[idx]; M = E[idx]
    def f(a):
        q = np.clip(expit(M @ a), 1e-9, 1 - 1e-9)
        return -(y * np.log(q) + (1 - y) * np.log1p(-q)).sum() + l2 * a[1:] @ a[1:], M.T @ (q - y) + 2 * l2 * np.r_[0, a[1:]]
    return minimize(f, np.zeros(E.shape[1]), jac=True, method="L-BFGS-B").x


def fit_pi(k, s, wp, x0=None, wc=None):
    """Per-copy model with per-pair completeness k (vector): returns (beta, gamma)."""
    hh = np.bincount(jc, s, nC).clip(0, 1); wc = np.bincount(jc, wp, nC).clip(0, 1) if wc is None else wc
    b, g, ok = fit(np.clip(k, 1e-6, 1), X, Z, jc, nC, s, hh, wp, wc, x0=x0)
    return np.r_[b, g]


def pe(th, k):
    """pi and total propensity e = p_g k, from theta = (beta, gamma)."""
    return expit(X @ th[:X.shape[1]]), expit(Z @ th[X.shape[1]:])[jc] * k


def groups():
    return {"coordinator/member": copies.g_coord.values == "coordinator", "PQ/non-PQ": copies.g_pq.values == "PQ",
            "start up to 2009/2010+": p.groupby("pid", sort=False).t_start.first().loc[copies.index].values < 2010}


GR = groups()


def totals(pi, e):
    vc = np.bincount(jc, pi, nC)
    out = dict(links_per_copy=vc.mean(), c_total=np.average(e, weights=pi),
               c_coord=np.average(e[gp.coord.values == 1], weights=pi[gp.coord.values == 1]),
               c_member=np.average(e[gp.coord.values == 0], weights=pi[gp.coord.values == 0]))
    for nm, m in GR.items(): out[f"ratio {nm}"] = vc[m].mean() / vc[~m].mean()
    return out


# ---------------- main fit ----------------
a_hat = fit_e(kp); k_hat = expit(E @ a_hat)
b_hat = fit_pi(k_hat, s_obs, ones_p); pi_hat, e_hat = pe(b_hat, k_hat)
T = totals(pi_hat, e_hat) | dict(k_mean=np.average(k_hat, weights=pi_hat))
log("completeness k(x, g):", dict(zip(ENAMES, np.round(a_hat, 2))))
log("SI-1′:", {k: round(v, 3) for k, v in T.items()})
rng = np.random.default_rng(SEED + 15)
cps = p.pid.values[kp]; idx_c = pd.Series(np.arange(len(kp))).groupby(cps).indices; Lc = list(idx_c)
BS = []
for bb in range(a0.Be):
    if not Lc: break
    ii = kp[np.concatenate([idx_c[c_] for c_ in rng.choice(Lc, len(Lc))])]
    kb = expit(E @ fit_e(ii)); th = fit_pi(kb, s_obs, ones_p, b_hat); pib, eb = pe(th, kb)
    BS.append(totals(pib, eb) | dict(k_mean=np.average(kb, weights=pib)))
BS = pd.DataFrame(BS, columns=list(T))

# ---------------- comparison with the estimators under SI-1 ----------------
rows = [dict(method="SI-1′ (propensity of the known positives)", **T, **{f"{k}_lo": BS[k].quantile(.025) for k in T}, **{f"{k}_hi": BS[k].quantile(.975) for k in T})]
for met in ["EN", "SAR", "COP k=0.45"]:
    F = run(met, s_obs, ones_p, ones_c)
    pi = np.clip(F["pred"](X, F["c_pair"]) if met == "EN" else F["pred"](X), 0, 1)
    rows.append(dict(method=met + " (SI-1)", **totals(pi, F["c_pair"])))
log("comparison done")

# ---------------- out of fold: ranking, precision, placebos ----------------
oof = np.zeros(len(p)); oa = np.zeros(len(pa)); ob = np.zeros(len(pb)); fk = fp[kp]
for f in range(5):
    kf = expit(E @ fit_e(kp[fk != f])); bf = fit_pi(kf, s_obs, (fp != f).astype(float), b_hat, (fc != f).astype(float))[:X.shape[1]]
    oof[fp == f] = expit(X[fp == f] @ bf); oa[fa == f] = expit(Xa[fa == f] @ bf); ob[fb == f] = expit(Xb[fb == f] @ bf)
dec = pd.DataFrame({"aid": p.aid.values, "e": oof, "s": s_obs}); dec = dec[dec.aid.isin(dec[dec.s == 1].aid)]
dec["pos"] = dec.groupby("aid").e.rank(ascending=False, method="average")
hm = h_obs[jc] == 1; y, sc = s_obs[hm], oof[hm]; o_ = np.argsort(-sc); tp = np.cumsum(y[o_]); i_ = np.searchsorted(tp, 0.5 * tp[-1])
rows[0].update(MRR_declared=(1 / dec[dec.s == 1].groupby("aid").pos.min()).mean(), AP_owner=average_precision_score(y, sc),
               prec_rec05=tp[i_] / (i_ + 1), pi_placebo_temporal=oa.mean(), pi_placebo_off_author=ob.mean())
log("out of fold done")

# ---------------- Gamma bounds ----------------
LIM = []
for G in GAMMAS:
    hi = totals(*pe(fit_pi(k_hat / G, s_obs, ones_p, b_hat), np.clip(k_hat / G, 0, 1)))
    lo = totals(*pe(fit_pi(np.clip(k_hat * G, 0, 1), s_obs, ones_p, b_hat), np.clip(k_hat * G, 0, 1)))
    row = dict(Gamma=G, links_per_copy_lo=lo["links_per_copy"], links_per_copy_hi=hi["links_per_copy"],
               c_total_lo=lo["c_total"], c_total_hi=hi["c_total"])
    for nm, m in GR.items():
        mp = m[jc]
        r = []
        for sa, sb in ((1 / G, G), (G, 1 / G)):        # group A with e/G and B with eG, and the opposite
            kk = np.clip(np.where(mp, k_hat * sa, k_hat * sb), 0, 1)
            r.append(totals(*pe(fit_pi(kk, s_obs, ones_p, b_hat), kk))[f"ratio {nm}"])
        row[f"ratio {nm}_lo"], row[f"ratio {nm}_hi"] = min(r), max(r)
    LIM.append(row); log("Gamma bounds", G)

# ---------------- G3 validation ----------------
V = []
for rep in range(a0.R):
    y_ = (rng.random(len(p)) < pi_hat).astype(float)
    fill = (rng.random(nC) < expit(Z @ b_hat[X.shape[1]:])) & (np.bincount(jc, y_, nC) > 0)
    s_ = y_ * fill[jc] * (rng.random(len(p)) < k_hat)
    target = totals(pi_hat, e_hat) | dict(links_per_copy=np.bincount(jc, y_, nC).mean(), c_total=s_.sum() / y_.sum())
    kp_ = rng.choice(np.flatnonzero((y_ == 1) & fill[jc]), len(kp), replace=False)   # simulated known positives, in filled copies
    s_save = s_obs.copy(); s_obs[:] = s_                                  # fit_e reads s_obs
    kk = expit(E @ fit_e(kp_)); est = {"SI-1′": totals(*pe(fit_pi(kk, s_, ones_p, b_hat), kk))}
    for met in ["EN", "SAR", "COP k=0.45"]:
        F = run(met, s_, ones_p, ones_c); pi_m = np.clip(F["pred"](X, F["c_pair"]) if met == "EN" else F["pred"](X), 0, 1)
        est[met] = totals(pi_m, F["c_pair"])
    s_obs[:] = s_save
    for met, t_ in est.items():
        V.append(dict(rep=rep, method=met, target_c=target["c_total"], est_c=t_["c_total"], target_links=target["links_per_copy"],
                      est_links=t_["links_per_copy"], target_ratio_coord=target["ratio coordinator/member"], est_ratio_coord=t_["ratio coordinator/member"]))
    log("G3", rep)
V = pd.DataFrame(V, columns=["rep", "method", "target_c", "est_c", "target_links", "est_links", "target_ratio_coord", "est_ratio_coord"])
for a in ("c", "links", "ratio_coord"): V[f"rel_bias_{a}"] = V[f"est_{a}"] / V[f"target_{a}"] - 1

pd.set_option("display.width", 250)
r = pd.DataFrame(rows); l = pd.DataFrame(LIM); v = V.groupby("method").mean(numeric_only=True).drop(columns="rep")
pd.DataFrame({"param": ENAMES, "coef": a_hat}).to_csv(f"{cfg.RES}/si1prime_completeness_pu_{a0.tag}{AM}.csv", index=False)
r.to_csv(f"{cfg.RES}/si1prime_pu_{a0.tag}{AM}.csv", index=False); l.to_csv(f"{cfg.RES}/si1prime_bounds_pu_{a0.tag}{AM}.csv", index=False)
v.to_csv(f"{cfg.RES}/si1prime_validation_G3_pu_{a0.tag}{AM}.csv")
print(r.set_index("method").T.round(4).to_string()); print(l.round(3).T.to_string()); print(v.round(3).to_string())
