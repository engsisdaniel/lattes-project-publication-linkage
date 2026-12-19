"""Code shared by the per-copy model (COP): PU-sample data, design of x, two-stage model and placebos.
(Taken from step 8 of the pilot with no change of logic; the off-author placebo has a fast path for the full database.)"""
import os
import duckdb, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from types import SimpleNamespace
from linkage.team import team_features
from linkage.config import label

NUM = ["cos", "csls3", "desc_empty", "inside", "end_imputed", "dur", "team_n", "team_fmem", "team_faut", "team_single", "coord_author", "log_ncand",
       "log_nart", "log_rank_proj"]
# log_nart, log_rank_proj: project-side normalization (Daniel, 2026-12-19; relatorio-visao-projeto §4): ln of the number of
# candidates of the copy and ln of the article's rank by cos within the copy. For a pair outside the copy's candidates
# (placebos) the rank is where its cos would fall among them: 1 + number of candidates with a higher cos.
GV = ["g_coord", "g_pq", "g_sen", "g_cohort"]
# Stratum labels keep the alphabetical order of the pilot's labels, so that get_dummies(drop_first=True) drops the same level.


def load(N, D, tag=""):
    p = pd.read_pickle(f"{D}/feat_pu_{tag}{label(N)}.pkl")
    e = pd.read_pickle(f"{D}/strata_pu_{label(N)}.pkl").set_index("lattes")
    p = p.join(e, on="lattes")
    sen = p.t_start - p.phd_year
    p["g_sen"] = np.select([sen.isna() | (sen < 0), sen < 10], ["before PhD", "0-9 years"], "10+ years")
    p["g_cohort"] = pd.cut(p.t_start, [0, 1999, 2009, 2019, 3000], labels=["up to 1999", "2000-09", "2010-19", "2020+"]).astype(str)
    p["g_coord"] = np.where(p.owner_is_lead.fillna(False).astype(bool), "coordinator", "member")
    p["g_pq"] = np.where(p.pq, "PQ", "non-PQ")
    p["log_nart"] = np.log(p.groupby("pid").pid.transform("size"))
    p["log_rank_proj"] = np.log(p.groupby("pid").cos.rank(ascending=False, method="average"))
    _cs = p.sort_values(["pid", "cos"]).groupby("pid").cos.apply(lambda v: v.values)   # cos of each copy's candidates, ascending


    def proj_side(df):
        """log_nart and log_rank_proj for pairs that are not candidates of the copy (placebos)."""
        df = df.copy(); n, r = np.empty(len(df)), np.empty(len(df))
        for i, (pid, c) in enumerate(zip(df.pid.values, df.cos.values)):
            v = _cs.get(pid)
            if v is None: n[i], r[i] = 1, 1
            else: n[i] = len(v) + 1; r[i] = 1 + len(v) - np.searchsorted(v, c, side="right")
        df["log_nart"], df["log_rank_proj"] = np.log(n), np.log(r)
        return df

    # ---------------- design of x with a fixed encoding (to apply it to the placebos) ----------------
    MU, SD = p[NUM].astype(float).mean().values, p[NUM].astype(float).std(ddof=0).replace(0, 1).values
    CATS = {c: sorted(p[c].clip(-3, 10).astype(int).unique()) for c in ("d_start", "d_end")}


    def design(df):
        if "log_rank_proj" not in df: df = proj_side(df)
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
    return SimpleNamespace(**{k: v for k, v in locals().items() if k in
        ("p", "X", "Z", "jc", "nC", "cop", "copies", "s_obs", "h_obs", "design", "MU", "SD", "CATS", "proj_side")})


def sample_off_author(art, proj, rng, n_art=75_000, exact_limit=200_000):
    """Placebo (b): for up to n_art articles, up to 2 projects of ANOTHER researcher whose window [start-1, end+3] contains the year.
    Up to exact_limit projects it uses the pilot's exact loop (same draws). Above that (full database) it uses a per-year
    index and rejects the author's own projects: same distribution (uniform over the eligible ones), different draws."""
    years = art.pub_year.values; a_own = art.lattes.values; pb = []
    pj_start, pj_end, pj_own = proj.t_start.values, proj.t_end_imp.values, proj.lattes.values
    if len(proj) <= exact_limit:
        for i in rng.permutation(len(art))[:n_art]:
            ok = np.flatnonzero((pj_start - 1 <= years[i]) & (years[i] <= pj_end + 3) & (pj_own != a_own[i]))
            if len(ok): pb += [(art.aid.values[i], proj.pid.values[j]) for j in rng.choice(ok, min(2, len(ok)), replace=False)]
        return pb
    elig = {y: np.flatnonzero((pj_start - 1 <= y) & (y <= pj_end + 3)) for y in np.unique(years)}
    for i in rng.permutation(len(art))[:n_art]:
        e_ = elig[years[i]]
        if not len(e_): continue
        pick = rng.choice(e_, min(len(e_), 20), replace=False)
        pick = pick[pj_own[pick] != a_own[i]][:2]
        if len(pick) < min(2, len(e_)):    # rare: many projects of the author; fall back to the full filter
            ok = e_[pj_own[e_] != a_own[i]]
            pick = rng.choice(ok, min(2, len(ok)), replace=False) if len(ok) else pick
        pb += [(art.aid.values[i], proj.pid.values[j]) for j in pick]
    return pb


def placebos(ctx, N, D, SEED, tag=""):
    p = ctx.p; rng = np.random.default_rng(SEED + 1)
    con = duckdb.connect(f"{D}/linkage.duckdb", read_only=True)
    from linkage.team import pair_cos
    con.register("own", pd.DataFrame({"lattes": p.lattes.unique()}))
    proj = p.groupby("pid").agg(lattes=("lattes", "first"), t_start=("t_start", "first"), t_end_imp=("t_end_imp", "first"),
                                end_imputed=("end_imputed", "first"), dur=("dur", "first"), desc_empty=("desc_empty", "first"),
                                rS3_proj=("rS3", "mean")).reset_index()
    art = p.groupby("aid").agg(lattes=("lattes", "first"), pub_year=("pub_year", "first"), rT3=("rT3_all", "first"), log_ncand=("log_ncand", "first")).reset_index()
    z = np.load(f"{D}/vectors_pu_{tag}{label(N)}.npz", allow_pickle=True)
    A, P = z["A"], z["P"]; a_ix = pd.Series(np.arange(len(z["aid"])), index=z["aid"]); p_ix = pd.Series(np.arange(len(z["pid"])), index=z["pid"])

    # (a) temporal: the researcher's own articles 3 to 6 years before the start (all of the researcher's articles, not only candidates)
    # fixed order: without it the draw below changes between runs (DuckDB is parallel)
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
        tm = team_features(df, con, f"{D}/members_pu_{label(N)}.csv.gz", f"{D}/authors_pu_{label(N)}.csv.gz")
        return pd.concat([df, tm], axis=1)


    pa = complete(pa, True); pb = complete(pb, True)
    pb = pb[(pb.team_n == 0) & (pb.coord_author == 0)].reset_index(drop=True)
    return pa, pb


def nll(theta, k, X, Z, jc, nC, s_obs, h_obs, wp, wc, Xpl=None, wpl=None, Xpos=None, wpos=None, rpos=None):
    """Negative log-likelihood of the two-stage model with completeness k; optional known-negatives term (placebos) and
    external positives with soft label rpos (= their precision): sum wpos [rpos ln pi + (1 - rpos) ln(1 - pi)]."""
    kb = X.shape[1]; b, g = theta[:kb], theta[kb:]
    pi = expit(X @ b); q = np.clip(k * pi, 1e-12, 1 - 1e-12); pc = expit(Z @ g)
    l1q = np.log1p(-q); R = np.exp(np.bincount(jc, l1q, nC)); den = np.clip(1 - pc * (1 - R), 1e-12, None)
    hp = h_obs[jc]
    ll = (wp * np.where(hp == 1, s_obs * np.log(q) + (1 - s_obs) * l1q, 0.0)).sum()
    ll += (wc * np.where(h_obs == 1, np.log(np.clip(pc, 1e-12, None)), np.log(den))).sum()
    dq = k * pi * (1 - pi)
    gp = np.where(hp == 1, s_obs * (1 - pi) - (1 - s_obs) * dq / (1 - q), -(pc * R / den)[jc] * dq / (1 - q))
    gc = np.where(h_obs == 1, 1 - pc, -(1 - R) * pc * (1 - pc) / den)
    gb = X.T @ (wp * gp)
    if Xpl is not None:
        ppl = expit(Xpl @ b); ll += (wpl * np.log1p(-np.clip(ppl, 0, 1 - 1e-12))).sum(); gb = gb - Xpl.T @ (wpl * ppl)
    if Xpos is not None:
        pp_ = np.clip(expit(Xpos @ b), 1e-12, 1 - 1e-12)
        ll += (wpos * (rpos * np.log(pp_) + (1 - rpos) * np.log1p(-pp_))).sum(); gb = gb + Xpos.T @ (wpos * (rpos - pp_))
    return -ll, -np.concatenate([gb, Z.T @ (wc * gc)])


def fit(k, X, Z, jc, nC, s_obs, h_obs, wp, wc, x0=None, Xpl=None, wpl=None, Xpos=None, wpos=None, rpos=None):
    th0 = np.zeros(X.shape[1] + Z.shape[1]) if x0 is None else x0
    r = minimize(nll, th0, args=(k, X, Z, jc, nC, s_obs, h_obs, wp, wc, Xpl, wpl, Xpos, wpos, rpos), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    for _ in range(3):   # premature stop of the line search: restart from the point reached
        if r.success: break
        r = minimize(nll, r.x, args=(k, X, Z, jc, nC, s_obs, h_obs, wp, wc, Xpl, wpl, Xpos, wpos, rpos), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    return r.x[:X.shape[1]], r.x[X.shape[1]:], r.success
