"""propensity_si1: propensity to declare by stratum (c_g) under SI-1, without manual labeling, with semi-synthetic validation.

Model (protocol §6.1, two-stage decomposition; completeness given the declaration = 1, that is, SI-2 on the copy):
  link:        y_ij ~ Bernoulli(pi_ij),  pi_ij = sigma(beta' x_ij)          x: pair features (pipeline/p06_features.py)
  filling:     copy j with >= 1 link among its candidates has the field filled with prob. p_g = sigma(gamma' z_g),
               z_g: declarant stratum (coordinator, PQ, seniority at the start, start cohort) — SI-1
  observed:    h_j = 1 (some declaration) => s_ij = y_ij;   h_j = 0 => nothing declared
Likelihood per copy:  h_j=1: ln p_g + sum_i [s ln pi + (1-s) ln(1-pi)]      h_j=0: ln(1 - p_g Q_j),  Q_j = 1 - prod_i (1 - pi_ij)
Then c_g = P(s=1 | y=1, g) = p_g.  The fit is joint (beta, gamma) by maximum likelihood.

Validations:
  V1 (hiding): hides all declarations of declared copies with known prob. 1 - kappa_g; we expect
      p_g(hidden) ~ kappa_g * p_g(original) and the estimated total of links (sum pi) unchanged.
  V2 (parametric): simulates y and h from the fitted model and checks whether the fit recovers p_g and the total.
  V3 (SI-1 violation): in the simulation, filling depends on the strongest link of the copy; measures the bias.
CI by bootstrap over researchers (D4).

Usage: python robustness/propensity_si1.py [N] [--B 50] [--R 5]
"""
from linkage import config as cfg
import argparse, os, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log1p

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.SAMPLE)
ap.add_argument("--B", type=int, default=50); ap.add_argument("--R", type=int, default=5)
args = ap.parse_args()
D = cfg.D; SEED = cfg.SEED
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

p = pd.read_pickle(f"{D}/feat_pu_{cfg.label(args.N)}.pkl")
e = pd.read_pickle(f"{D}/strata_pu_{cfg.label(args.N)}.pkl").set_index("lattes")
p = p.join(e, on="lattes")

# ---------------- strata g (per copy) ----------------
sen = p.t_start - p.phd_year
p["g_sen"] = np.select([sen.isna() | (sen < 0), sen < 10], ["before PhD", "0-9 years"], "10+ years")   # no PhD: 3 copies, merged into "before"
p["g_cohort"] = pd.cut(p.t_start, [0, 1999, 2009, 2019, 3000], labels=["up to 1999", "2000-09", "2010-19", "2020+"]).astype(str)
p["g_coord"] = np.where(p.owner_is_lead.fillna(False).astype(bool), "coordinator", "member")
p["g_pq"] = np.where(p.pq, "PQ", "non-PQ")
GV = ["g_coord", "g_pq", "g_sen", "g_cohort"]

# ---------------- matrices ----------------
NUM = ["cos", "csls3", "desc_empty", "inside", "end_imputed", "dur", "team_n", "team_fmem", "team_faut", "team_single", "coord_author", "log_ncand"]
X = p[NUM].astype(float).values
X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
cat = pd.get_dummies(pd.DataFrame({c: p[c].clip(-3, 10).astype(int).astype(str) for c in ("d_start", "d_end")}), drop_first=True).astype(float).values
X = np.hstack([np.ones((len(p), 1)), X, cat])
cop = pd.Series(np.arange(p.pid.nunique()), index=p.pid.unique())
jc = cop[p.pid].values; nC = len(cop)
copies = p.groupby("pid", sort=False).agg(lattes=("lattes", "first"), **{c: (c, "first") for c in GV})
copies = copies.loc[cop.index]
Z = pd.get_dummies(copies[GV], drop_first=True).astype(float)
ZN = ["intercept"] + list(Z.columns)
Z = np.hstack([np.ones((nC, 1)), Z.values])
s_obs = p.declared.values.astype(float)
own_c = copies.lattes.values
log(f"pairs {len(p)} | copies {nC} | features {X.shape[1]} | stratum parameters {Z.shape[1]}")


def nll(theta, Xm, Zm, jcm, s, h, nc, w_pair=None, w_cop=None):
    kb = Xm.shape[1]; b, g = theta[:kb], theta[kb:]
    eta = Xm @ b; pi = expit(eta); pc = expit(Zm @ g)
    l1m = np.log1p(-np.clip(pi, 0, 1 - 1e-12))                                   # ln(1 - pi)
    wp = np.ones(len(s)) if w_pair is None else w_pair; wc = np.ones(nc) if w_cop is None else w_cop
    lnR = np.bincount(jcm, l1m, nc); R = np.exp(lnR); Q = 1 - R
    den = np.clip(1 - pc * Q, 1e-12, None)
    hp = h[jcm]
    # declared copies: ln p + sum [s ln pi + (1-s) ln(1-pi)];  undeclared: ln(1 - p Q)
    ll_pair = np.where(hp == 1, s * np.log(np.clip(pi, 1e-12, None)) + (1 - s) * l1m, 0.0)
    ll = (wp * ll_pair).sum() + (wc * np.where(h == 1, np.log(np.clip(pc, 1e-12, None)), np.log(den))).sum()
    # gradient
    gp = np.where(hp == 1, s - pi, -(pc * R / den)[jcm] * pi)
    gb = Xm.T @ (wp * gp)
    gcop = np.where(h == 1, 1 - pc, -Q * pc * (1 - pc) / den)
    gg = Zm.T @ (wc * gcop)
    return -ll, -np.concatenate([gb, gg])


def fit(s, h, w_pair=None, w_cop=None, x0=None):
    th0 = np.zeros(X.shape[1] + Z.shape[1]) if x0 is None else x0
    r = minimize(nll, th0, args=(X, Z, jc, s, h, nC, w_pair, w_cop), jac=True, method="L-BFGS-B",
                 options={"maxiter": 2000})
    th = r.x; b, g = th[:X.shape[1]], th[X.shape[1]:]
    pi = expit(X @ b); pc = expit(Z @ g)
    Q = 1 - np.exp(np.bincount(jc, np.log1p(-np.clip(pi, 0, 1 - 1e-12)), nC))
    return dict(theta=th, pi=pi, pc=pc, Q=Q, ok=r.success, it=r.nit)


h_obs = np.bincount(jc, s_obs, nC).clip(0, 1)
F = fit(s_obs, h_obs); log("full fit", "converged" if F["ok"] else "did NOT converge", F["it"], "iterations")


def summary(res, s, h, w_cop=None):
    """Per stratum: copies, naive rate of declared copies, estimated c_g, fraction of copies with a link and links per copy."""
    df = copies[GV].copy(); df["h"] = h; df["c"] = res["pc"]; df["Q"] = res["Q"]
    df["s"] = np.bincount(jc, s, nC); df["pi"] = np.bincount(jc, res["pi"], nC)
    df["w"] = 1.0 if w_cop is None else w_cop
    out = []
    for gv in ["total"] + GV:
        grp = df.assign(total="total").groupby(gv)
        for k, d in grp:
            w = d.w
            if w.sum() == 0: continue   # stratum absent in this bootstrap replicate
            out.append(dict(stratum=gv, value=k, copies=int(len(d)), naive_decl=np.average(d.h, weights=w),
                            c_g=np.average(d.c, weights=w * d.Q) if (w * d.Q).sum() > 0 else np.nan,
                            frac_with_link=np.average(d.Q, weights=w), links_per_copy_naive=np.average(d.s, weights=w),
                            links_per_copy_corrected=np.average(d.pi, weights=w)))
    return pd.DataFrame(out)


base = summary(F, s_obs, h_obs)
log("point estimates:\n" + base.round(3).to_string(index=False))

# ---------------- bootstrap by researcher ----------------
rng = np.random.default_rng(SEED)
owners = np.unique(own_c); oi = pd.Series(np.arange(len(owners)), index=owners)
oc_cop = oi[own_c].values; oc_pair = oc_cop[jc]
BS = []
for b in range(args.B):
    wo = np.bincount(rng.integers(0, len(owners), len(owners)), minlength=len(owners)).astype(float)
    fb = fit(s_obs, h_obs, w_pair=wo[oc_pair], w_cop=wo[oc_cop], x0=F["theta"])
    BS.append(summary(fb, s_obs, h_obs, w_cop=wo[oc_cop]).assign(rep=b))
    if b % 10 == 0: log("bootstrap", b)
if BS:
    bs = pd.concat(BS)
    ci = bs.groupby(["stratum", "value"])[["c_g", "frac_with_link", "links_per_copy_corrected"]].quantile([0.025, 0.975]).unstack()
    ci.columns = [f"{a}_{'lo' if q < 0.5 else 'hi'}" for a, q in ci.columns]
    base = base.merge(ci.reset_index(), on=["stratum", "value"], how="left")
os.makedirs(cfg.RES, exist_ok=True)
base.to_csv(f"{cfg.RES}/propensity_pu_{cfg.label(args.N)}.csv", index=False)
coef = pd.DataFrame({"param": ["(int.)"] + NUM + [f"d_{i}" for i in range(cat.shape[1])] + ZN, "value": F["theta"]})
coef.to_csv(f"{cfg.RES}/propensity_pu_{cfg.label(args.N)}_coef.csv", index=False)

# ---------------- V1: hiding declared copies ----------------
KAPPA = {"coordinator": 0.5, "member": 0.8}   # fraction kept, different by stratum to test the separation
V = []
dec_c = np.flatnonzero(h_obs == 1)
for r in range(args.R):
    kap = copies.g_coord.map(KAPPA).values
    hide = np.zeros(nC, bool); hide[dec_c] = rng.random(len(dec_c)) > kap[dec_c]
    s1 = np.where(hide[jc], 0.0, s_obs); h1 = np.where(hide, 0.0, h_obs)
    f1 = fit(s1, h1, x0=F["theta"]); r1 = summary(f1, s1, h1)
    for gv in ["coordinator", "member"]:
        a0 = base.query("stratum=='g_coord' and value==@gv").iloc[0]; a1 = r1.query("stratum=='g_coord' and value==@gv").iloc[0]
        V.append(dict(validation="V1 hiding", rep=r, stratum=gv, target_c=KAPPA[gv] * a0.c_g, estimated_c=a1.c_g,
                      target_links=a0.links_per_copy_corrected, estimated_links=a1.links_per_copy_corrected))
    log("V1", r)

# ---------------- V2 and V3: simulation from the fitted model ----------------
for name, violate in [("V2 parametric", False), ("V3 SI-1 violated", True)]:
    for r in range(args.R):
        y = (rng.random(len(p)) < F["pi"]).astype(float)
        has = np.bincount(jc, y, nC) > 0
        pf = F["pc"].copy()
        if violate:   # copies with the strongest link fill more (article central to the project)
            mx = pd.Series(np.where(y == 1, F["pi"], 0)).groupby(jc).max().reindex(range(nC), fill_value=0).values
            pf = np.clip(pf * (0.5 + mx), 0, 1)
        h2 = (has & (rng.random(nC) < pf)).astype(float); s2 = y * h2[jc]
        f2 = fit(s2, h2, x0=F["theta"]); r2 = summary(f2, s2, h2)
        true_c = pd.Series(np.where(has, pf, np.nan)).groupby(copies.g_coord.values).mean()
        true_v = pd.Series(np.bincount(jc, y, nC)).groupby(copies.g_coord.values).mean()
        for gv in ["coordinator", "member"]:
            a2 = r2.query("stratum=='g_coord' and value==@gv").iloc[0]
            V.append(dict(validation=name, rep=r, stratum=gv, target_c=true_c[gv], estimated_c=a2.c_g,
                          target_links=true_v[gv], estimated_links=a2.links_per_copy_corrected))
        log(name, r)
v = pd.DataFrame(V); v.to_csv(f"{cfg.RES}/propensity_pu_{cfg.label(args.N)}_validation.csv", index=False)
vs = v.groupby(["validation", "stratum"])[["target_c", "estimated_c", "target_links", "estimated_links"]].mean()
vs["rel_bias_c"] = vs.estimated_c / vs.target_c - 1; vs["rel_bias_links"] = vs.estimated_links / vs.target_links - 1
log("validation (means over replicates):\n" + vs.round(3).to_string())
