"""sensitivity_si2: sensitivity of SI-2 (completeness of the filled copy) and placebo tests.

Extension of the propensity_si1 model: in the filled copy, each link is declared with probability k (completeness).
  h_j=1: ln p_g + sum_i [ s ln(k pi) + (1-s) ln(1 - k pi) ]       h_j=0: ln(1 - p_g (1 - prod_i (1 - k pi_ij)))
  c_g = P(s=1 | y=1, g) = k p_g.
k is NOT identified by the data (the product k*pi is what the declaration observes); so it enters as a fixed scenario:
k = 1 (exact SI-2, propensity_si1), 0.8, 0.6 and 0.4.

Placebos (pairs that CANNOT be links; check only, never training):
  (a) temporal: the researcher's own article published 3 to 6 years before the project start (outside the blocking).
      The model never saw this stretch of time: the time features fall at the admitted limit (article 1 year before
      the start), so the placebo measures how much text and team, plus the correction, push the pair up.
  (b) off-author: article of researcher A and project of researcher B, year inside the project window,
      no shared coauthor-member. Realistic time and text; null team by construction.
For each scenario: mean corrected pi on the placebos, compared with the real pairs.

Usage: python robustness/sensitivity_si2.py [N] [--B 20]
"""
from linkage import config as cfg
import argparse, os, time
import duckdb, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from linkage.team import team_features, pair_cos
from linkage.pu_common import sample_off_author

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.SAMPLE); ap.add_argument("--B", type=int, default=20)
args = ap.parse_args()
D = cfg.D; SEED = cfg.SEED; N = args.N; AM = cfg.label(N)
KS = [1.0, 0.8, 0.6, 0.4, 0.2]
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)
rng = np.random.default_rng(SEED)

p = pd.read_pickle(f"{D}/feat_pu_{AM}.pkl")
e = pd.read_pickle(f"{D}/strata_pu_{AM}.pkl").set_index("lattes")
p = p.join(e, on="lattes")
sen = p.t_start - p.phd_year
p["g_sen"] = np.select([sen.isna() | (sen < 0), sen < 10], ["before PhD", "0-9 years"], "10+ years")
p["g_cohort"] = pd.cut(p.t_start, [0, 1999, 2009, 2019, 3000], labels=["up to 1999", "2000-09", "2010-19", "2020+"]).astype(str)
p["g_coord"] = np.where(p.owner_is_lead.fillna(False).astype(bool), "coordinator", "member")
p["g_pq"] = np.where(p.pq, "PQ", "non-PQ")
GV = ["g_coord", "g_pq", "g_sen", "g_cohort"]

# ---------------- design of x with a fixed encoding (to apply it to the placebos) ----------------
NUM = ["cos", "csls3", "desc_empty", "inside", "end_imputed", "dur", "team_n", "team_fmem", "team_faut", "team_single", "coord_author", "log_ncand"]
MU, SD = p[NUM].astype(float).mean().values, p[NUM].astype(float).std(ddof=0).replace(0, 1).values
CATS = {c: sorted(p[c].clip(-3, 10).astype(int).unique()) for c in ("d_start", "d_end")}


def design(df):
    Xn = (df[NUM].astype(float).values - MU) / SD
    cols = [np.ones((len(df), 1)), Xn]
    for c in ("d_start", "d_end"):
        v = df[c].clip(CATS[c][0], CATS[c][-1]).astype(int).values   # outside the seen range: goes to the limit
        cols.append(np.stack([(v == k) for k in CATS[c][1:]], 1).astype(float))
    return np.hstack(cols)


X = design(p)
cop = pd.Series(np.arange(p.pid.nunique()), index=p.pid.unique()); jc = cop[p.pid].values; nC = len(cop)
copies = p.groupby("pid", sort=False).agg(lattes=("lattes", "first"), **{c: (c, "first") for c in GV}).loc[cop.index]
Z = np.hstack([np.ones((nC, 1)), pd.get_dummies(copies[GV], drop_first=True).astype(float).values])
s_obs = p.declared.values.astype(float); h_obs = np.bincount(jc, s_obs, nC).clip(0, 1)
log(f"pairs {len(p)} | copies {nC} | columns of x {X.shape[1]}")


def nll(theta, k, wp, wc):
    kb = X.shape[1]; b, g = theta[:kb], theta[kb:]
    pi = expit(X @ b); q = np.clip(k * pi, 1e-12, 1 - 1e-12); pc = expit(Z @ g)
    l1q = np.log1p(-q); R = np.exp(np.bincount(jc, l1q, nC)); den = np.clip(1 - pc * (1 - R), 1e-12, None)
    hp = h_obs[jc]
    ll = (wp * np.where(hp == 1, s_obs * np.log(q) + (1 - s_obs) * l1q, 0.0)).sum()
    ll += (wc * np.where(h_obs == 1, np.log(np.clip(pc, 1e-12, None)), np.log(den))).sum()
    dq = k * pi * (1 - pi)                                                     # dq/d eta
    gp = np.where(hp == 1, s_obs * (1 - pi) - (1 - s_obs) * dq / (1 - q), -(pc * R / den)[jc] * dq / (1 - q))
    gc = np.where(h_obs == 1, 1 - pc, -(1 - R) * pc * (1 - pc) / den)
    return -ll, -np.concatenate([X.T @ (wp * gp), Z.T @ (wc * gc)])


def fit(k, wp=None, wc=None, x0=None):
    wp = np.ones(len(p)) if wp is None else wp; wc = np.ones(nC) if wc is None else wc
    th0 = np.zeros(X.shape[1] + Z.shape[1]) if x0 is None else x0
    r = minimize(nll, th0, args=(k, wp, wc), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    b, g = r.x[:X.shape[1]], r.x[X.shape[1]:]
    pi = expit(X @ b); pc = expit(Z @ g)
    Q = 1 - np.exp(np.bincount(jc, np.log1p(-np.clip(pi, 0, 1 - 1e-12)), nC))
    return dict(theta=r.x, b=b, pi=pi, pc=pc, Q=Q, ok=r.success, ll=-r.fun)


# ---------------- placebos ----------------
con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": p.lattes.unique()}))
proj = p.groupby("pid").agg(lattes=("lattes", "first"), t_start=("t_start", "first"), t_end_imp=("t_end_imp", "first"),
                            end_imputed=("end_imputed", "first"), dur=("dur", "first"), desc_empty=("desc_empty", "first"),
                            rS3_proj=("rS3", "mean")).reset_index()
art = p.groupby("aid").agg(lattes=("lattes", "first"), pub_year=("pub_year", "first"), rT3=("rT3_all", "first"), log_ncand=("log_ncand", "first")).reset_index()
z = np.load(f"{D}/vectors_pu_{AM}.npz", allow_pickle=True)
A, P = z["A"], z["P"]; a_ix = pd.Series(np.arange(len(z["aid"])), index=z["aid"]); p_ix = pd.Series(np.arange(len(z["pid"])), index=z["pid"])

# (a) temporal: the researcher's own articles 3 to 6 years before the start (all of the researcher's articles, not only candidates)
every = con.execute("select aid, lattes, pub_year from dev_art where lattes in (select lattes from own) order by aid").fetchdf()
every = every[every.aid.isin(a_ix.index)]
pa = every.merge(proj, on="lattes")
pa = pa[(pa.pub_year <= pa.t_start - 3) & (pa.pub_year >= pa.t_start - 6)].sort_values(["aid", "pid"]).reset_index(drop=True)
pa = pa.sample(min(len(pa), 150_000), random_state=SEED)
# (b) off-author: for each article, up to 2 projects of another researcher whose window contains the year
pb = sample_off_author(art, proj, rng)
pb = pd.DataFrame(pb, columns=["aid", "pid"]).merge(art[["aid", "lattes", "pub_year"]], on="aid").merge(proj.rename(columns={"lattes": "lattes_proj"}), on="pid")


def complete(df, rT_from_art):
    df = df.copy()
    df["cos"] = pair_cos(A, P, a_ix[df.aid].values, p_ix[df.pid].values)
    if rT_from_art: df = df.drop(columns=[c for c in ("rT3", "log_ncand") if c in df]).merge(art[["aid", "rT3", "log_ncand"]], on="aid", how="left")
    df["rT3"] = df.rT3.fillna(art.rT3.median()); df["log_ncand"] = df.log_ncand.fillna(0.0)
    df["csls3"] = 2 * df.cos - df.rT3 - df.rS3_proj
    df["d_start"] = df.pub_year - df.t_start; df["d_end"] = df.pub_year - df.t_end_imp
    df["inside"] = ((df.pub_year >= df.t_start) & (df.pub_year <= df.t_end_imp)).astype(int); df["end_imputed"] = df.end_imputed.astype(int)
    df = df.reset_index(drop=True)
    tm = team_features(df, con, f"{D}/members_pu_{AM}.csv.gz", f"{D}/authors_pu_{AM}.csv.gz")
    return pd.concat([df, tm], axis=1)


pa = complete(pa, True); pb = complete(pb, True)
pb = pb[(pb.team_n == 0) & (pb.coord_author == 0)].reset_index(drop=True)
Xa, Xb = design(pa), design(pb)
log(f"placebo (a) temporal: {len(pa)} pairs | (b) off-author: {len(pb)} pairs")

# ---------------- completeness scenarios ----------------
owners = copies.lattes.unique(); oi = pd.Series(np.arange(len(owners)), index=owners)
oc_c = oi[copies.lattes.values].values; oc_p = oc_c[jc]
R_ = []; x0 = None
for k in KS:
    F = fit(k, x0=x0); x0 = F["theta"]
    cg = np.average(k * F["pc"], weights=F["Q"]); links = np.bincount(jc, F["pi"], nC).mean()
    pa_pi, pb_pi = expit(Xa @ F["b"]), expit(Xb @ F["b"])
    real_nd = F["pi"][(s_obs == 0)]; real_nd_no_team = F["pi"][(s_obs == 0) & (p.team_n.values == 0)]
    row = dict(k=k, converged=F["ok"], loglik=F["ll"], c_g=cg, links_per_copy=links, frac_with_link=F["Q"].mean(),
               pi_real=F["pi"].mean(), pi_real_undeclared=real_nd.mean(), pi_real_undeclared_no_team=real_nd_no_team.mean(),
               pi_placebo_temporal=pa_pi.mean(), pi_placebo_off_author=pb_pi.mean(),
               p90_placebo_temporal=np.quantile(pa_pi, .9), p90_placebo_off_author=np.quantile(pb_pi, .9),
               frac_placebo_temporal_above_05=(pa_pi > .5).mean(), frac_placebo_off_author_above_05=(pb_pi > .5).mean())
    for gv in GV:   # c_g by stratum in this scenario
        for val, idx in pd.Series(np.arange(nC)).groupby(copies[gv].values).indices.items():
            row[f"c[{val}]"] = np.average(k * F["pc"][idx], weights=F["Q"][idx])
    bs_c, bs_v, bs_a, bs_b = [], [], [], []
    for b in range(args.B):
        wo = np.bincount(rng.integers(0, len(owners), len(owners)), minlength=len(owners)).astype(float)
        Fb = fit(k, wo[oc_p], wo[oc_c], x0=F["theta"])
        bs_c.append(np.average(k * Fb["pc"], weights=Fb["Q"] * wo[oc_c])); bs_v.append(np.average(np.bincount(jc, Fb["pi"], nC), weights=wo[oc_c]))
        bs_a.append(expit(Xa @ Fb["b"]).mean()); bs_b.append(expit(Xb @ Fb["b"]).mean())
    if args.B:
        for nm, v in [("c_g", bs_c), ("links_per_copy", bs_v), ("pi_placebo_temporal", bs_a), ("pi_placebo_off_author", bs_b)]:
            row[f"{nm}_lo"], row[f"{nm}_hi"] = np.percentile(v, [2.5, 97.5])
    R_.append(row); log(f"k={k}: c_g={cg:.3f} links/copy={links:.2f} temporal placebo={pa_pi.mean():.4f} off-author={pb_pi.mean():.4f}")

r = pd.DataFrame(R_)
os.makedirs(cfg.RES, exist_ok=True); r.to_csv(f"{cfg.RES}/sensitivity_si2_pu_{AM}.csv", index=False)
pd.set_option("display.width", 250)
print(r.T.round(4).to_string())
