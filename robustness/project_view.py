"""Project-side view (Daniel, 2026-12-17): given a deduplicated project j, rank its candidate articles.

The pair model is the same (pi_ij independent across pairs, D1; out of fold by researcher, D4): only the unit of the
evaluation changes. Units (linkage/entity.py, D5): the copies of the same cluster of the deduplicated projects are one
project (clusters up to --cap development researchers); the same article in two coauthors' CVs is one article.
Candidate articles of a project = union of the candidates of its copies (articles of every member who registered the
project, in the window [t_start - 1, t_end + 3] of that member's copy). Score of (project, article) = max of the prior pi
over the copies (noisy-OR as robustness). Members who did not register the project contribute no candidate: that
ceiling is measured in A.

Labels (positives); the PU caveat holds: an undeclared article is not a negative.
  decl     declared by some copy of the project (owner or sibling, union over the members)
  suc_hp   Sucupira (CAPES) link, projects with up to 5 articles (precision lower bound ~0.85); external to Lattes
  suc_all  every Sucupira link (umbrella projects included)
Under SI-1 the declared articles are a random subset of the true links of the copy, so recall@k on 'decl' estimates the
recall on the true links; precision@k on 'decl' is a lower bound (undeclared true links count as errors).

A. Units: projects, copies per project, candidate articles, positives.
B. Ranking per project (projects with >= 1 positive): recall@k, precision@k, AP, R-precision, reciprocal rank,
   for pi, cos, CSLS and the random order (analytic). By candidate band and start period. CI by bootstrap over
   coauthorship components (connected researcher-project groups; by researcher when one component is too large).
C. Calibration of sum_i pi_ij per copy (the model's unit): in copies with a declaration (h = 1) the model says
   s_ij ~ Bernoulli(k_j pi_ij), so E[n_decl | n_decl >= 1] = mu / (1 - prod(1 - k pi)), mu = sum k pi. By decile of mu
   and by the copy's number of candidates (a ratio that drifts with size is what a project-side normalization would fix).
D. Expected links per deduplicated project: sum of pi over its articles, gross and net of the placebo floor.
E. (--ablation) Normalization on the article side vs the project side: refits the COP (same k, same Sucupira training as
   the main setup) with  main (with the project-side terms since 2026-12-19) | -proj (without log_nart, log_rank_proj) |
   projnorm (cos - r_S, without r_T and log_ncand) | cos_only; compares B, C and the article-side MRR.
   With the area feature (robustness/area_features.py): +t (t_rel, t_missing) | no_text (without cos, CSLS, desc_empty) |
   no_text+t, i.e. the gain of the text family and the sub-ablation with/without t, in both views.

Outputs: results/project_view/<pi>/*.csv  (project-level table in $DATA_DIR/project_view_<pi>_<A>.pkl)
Usage: python robustness/project_view.py [--pi ksucX_raw] [--cap 20] [--B 200] [--ablation] [--ablation-frac 1.0]
"""
from linkage import config as cfg
import argparse, hashlib, os, time, warnings
import numpy as np, pandas as pd
from linkage.entity import article_key, project_map, coauthor_blocks
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--pi", default="ksucX_raw", help="suffix of the pi_<...> column of p08 (prior, out of fold)")
ap.add_argument("--cap", type=int, default=20, help="largest cluster (development researchers) that becomes one project")
ap.add_argument("--B", type=int, default=200)
ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10, 20])
ap.add_argument("--ablation", action="store_true")
ap.add_argument("--ablation-frac", type=float, default=1.0, help="fraction of researchers (by hash) in the ablation refits")
a = ap.parse_args()
D = cfg.D; N = cfg.SAMPLE; AM = cfg.label(N); PI = f"pi_{a.pi}"
R = cfg.results("project_view", a.pi)
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
def show(name, df): df.to_csv(f"{R}/{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)

o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")
if PI not in o: raise SystemExit(f"{PI} not in pi_pu_{AM}.pkl (columns: {[c for c in o.columns if c.startswith('pi_')]})")
o = o[["aid", "pid", "lattes", "declared", "h", "fold", PI]].rename(columns={PI: "pi"})
assert not (set(o.lattes) & cfg.excluded_ids()), "sample contains a CV of the other partition"
f = pd.read_pickle(f"{D}/feat_pu_{AM}.pkl")[["aid", "pid", "cos", "csls3", "rS3", "log_ncand", "t_start"]]
o = o.merge(f, on=["aid", "pid"], how="left"); del f
AREA = f"{D}/feat_area_pu_{AM}.pkl"   # robustness/area_features.py (CNPq area profile, vocabulary 1.0)
HAS_T = os.path.exists(AREA)
if HAS_T: o = o.merge(pd.read_pickle(AREA)[["aid", "pid", "t_rel", "t_missing"]], on=["aid", "pid"], how="left")
else: log(f"{AREA} not found: no area feature (run robustness/area_features.py)")
log(f"pairs {len(o)} | copies {o.pid.nunique()} | articles (in CV) {o.aid.nunique()} | researchers {o.lattes.nunique()}")

# ---------------- positives ----------------
sib = pd.read_pickle(f"{D}/decl_siblings_pu_{AM}.pkl")[["aid", "pid"]].drop_duplicates().assign(sib=True)
o = o.merge(sib, on=["aid", "pid"], how="left")
suf = f"{D}/sucupira/pairs_main.pkl"
if os.path.exists(suf):
    su = pd.read_pickle(suf); su = su[su.suc_main][["aid", "pid", "band"]].drop_duplicates(["aid", "pid"])
    o = o.merge(su, on=["aid", "pid"], how="left")
else:
    log(f"WARNING: {suf} missing (robustness/suc4_precision.py): Sucupira labels empty"); o["band"] = np.nan
o["decl"] = o.declared.astype(bool) | o.sib.fillna(False).astype(bool)
o["suc_hp"] = o.band.eq("1-5"); o["suc_all"] = o.band.notna()
o = o.drop(columns=["sib", "band"])
LABELS = ["decl", "suc_hp", "suc_all"]

# ---------------- units (D5) ----------------
pm = project_map(o.pid, D, a.cap)
o["project"] = o.pid.map(pm).values
o["akey"] = article_key(o.aid).values
o["l1p"] = np.log1p(-o.pi.clip(upper=1 - 1e-12))
pp = (o.groupby(["project", "akey"], sort=False)
       .agg(pi=("pi", "max"), l1p=("l1p", "sum"), cos=("cos", "max"), csls3=("csls3", "max"),
            **({"t_rel": ("t_rel", "max")} if HAS_T else {}),
            decl=("decl", "max"), suc_hp=("suc_hp", "max"), suc_all=("suc_all", "max"), n_pairs=("pid", "size"))
       .reset_index())
pp["pi_nor"] = 1 - np.exp(pp.pop("l1p")); o = o.drop(columns="l1p")
proj = (o.groupby("project").agg(copies=("pid", "nunique"), researchers=("lattes", "nunique"), lattes=("lattes", "first"),
                                 t_start=("t_start", "min"), h=("h", "max"))
         .join(pp.groupby("project").agg(n_art=("akey", "size"), **{f"n_{l}": (l, "sum") for l in LABELS})))
proj["period"] = pd.cut(proj.t_start, [-np.inf, 1999, 2009, 2019, np.inf], labels=["up to 1999", "2000-09", "2010-19", "2020+"]).astype(str)
proj["cand_band"] = pd.cut(proj.n_art, [0, 5, 20, 50, np.inf], labels=["1-5", "6-20", "21-50", "51+"]).astype(str)
log(f"projects {len(proj)} | articles across CVs {pp.akey.nunique()} | (project, article) {len(pp)}")

# A. units
cp = o.drop_duplicates("pid")
A = pd.DataFrame([dict(
    copies=o.pid.nunique(), projects=len(proj), projects_multi_copy=(proj.copies > 1).sum(),
    copies_in_multi_copy=proj.copies[proj.copies > 1].sum(), max_copies=proj.copies.max(),
    articles_in_cv=o.aid.nunique(), articles_across_cvs=pp.akey.nunique(),
    merged_article_rows=(pp.n_pairs > 1).sum(), cand_per_project_median=proj.n_art.median(), cand_per_project_p90=proj.n_art.quantile(.9),
    cand_per_copy_median=o.groupby("pid").size().median(),
    **{f"projects_with_{l}": (proj[f"n_{l}"] > 0).sum() for l in LABELS},
    **{f"pairs_{l}": int(pp[l].sum()) for l in LABELS})]).T.rename(columns={0: "value"})
show("A_units", A)

# coauthorship components for the bootstrap
lp = o[["lattes", "project"]].drop_duplicates()
lp["block"] = coauthor_blocks(lp.lattes.values, lp.project.values)
proj["block"] = lp.groupby("project").block.first().reindex(proj.index).values
share = proj.block.value_counts(normalize=True).iloc[0]
if share > 0.2:
    log(f"largest coauthorship component holds {share:.2f} of the projects: bootstrap by researcher instead")
    proj["block"] = pd.factorize(proj.lattes)[0]
else: log(f"bootstrap by coauthorship component ({proj.block.nunique()} components, largest {share:.3f} of the projects)")


# ---------------- B. ranking per project ----------------
def harmonic(n): return np.log(n) + 0.5772156649 + 1 / (2 * n)


def per_project(df, score, label, ks):
    """Metrics per project with >= 1 positive. df: project, score column, label column."""
    d = df[["project", score, label]].copy()
    d["tie"] = np.random.default_rng(cfg.SEED).random(len(d))
    d = d.sort_values(["project", score, "tie"], ascending=[True, False, True])
    d["r"] = d.groupby("project").cumcount() + 1
    y = d[label].values.astype(float)
    d["cum"] = pd.Series(y, index=d.index).groupby(d.project.values).cumsum().values
    g = d.groupby("project")
    n, npos = g.size(), g[label].sum()
    keep = npos[npos > 0].index
    pos = d[d[label].astype(bool)]
    gp = pos.groupby("project")
    m = pd.DataFrame(index=keep)
    m["n"] = n[keep]; m["npos"] = npos[keep]
    m["AP"] = (pos.cum / pos.r).groupby(pos.project).sum()[keep] / m.npos
    m["RR"] = 1 / gp.r.min()[keep]
    m["Rprec"] = pos[pos.r <= pos.project.map(npos)].groupby("project").size().reindex(keep).fillna(0) / m.npos
    for k in ks:
        hit = pos[pos.r <= k].groupby("project").size().reindex(keep).fillna(0)
        m[f"R@{k}"] = hit / m.npos; m[f"P@{k}"] = hit / np.minimum(k, m.n)
    return m


def random_metrics(m, ks):
    """Expected metrics of the random order (AP: Bestgen 2015)."""
    n, q = m.n.astype(float), m.npos.astype(float)
    r = pd.DataFrame(index=m.index)
    r["AP"] = np.where(n > 1, (q - 1) / (n - 1).clip(lower=1) + (n - q) / (n - 1).clip(lower=1) * harmonic(n) / n, 1.0)
    r["RR"] = np.nan; r["Rprec"] = q / n
    for k in ks: r[f"R@{k}"] = np.minimum(k, n) / n; r[f"P@{k}"] = q / n
    return r


rng = np.random.default_rng(cfg.SEED)
def boot_ci(m, cols, B):
    b = proj.block.reindex(m.index).values; ub, inv = np.unique(b, return_inverse=True)
    S = np.column_stack([np.bincount(inv, m[c].values, len(ub)) for c in cols]); C = np.bincount(inv, minlength=len(ub))
    out = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))
        out.append((w @ S) / (w @ C))
    return np.quantile(np.array(out), [.025, .975], axis=0)


MET = ["AP", "RR", "Rprec"] + [f"{x}@{k}" for k in a.ks for x in ("R", "P")]
SCORES = ["pi", "pi_nor", "cos", "csls3"] + (["t_rel"] if HAS_T else [])
rows, strat, store = [], [], {}
for lab in LABELS:
    if not pp[lab].any(): continue
    for sc in SCORES + ["random"]:
        m = per_project(pp, "pi" if sc == "random" else sc, lab, a.ks)
        if sc == "random": m = pd.concat([m[["n", "npos"]], random_metrics(m, a.ks)], axis=1)
        store[(lab, sc)] = m
        for sub, mm in (("all", m), ("n>=2", m[m.n >= 2])):
            r = dict(label=lab, score=sc, subset=sub, projects=len(mm), npos_mean=mm.npos.mean(), n_mean=mm.n.mean(), **mm[MET].mean())
            if sc != "random" and a.B and len(mm):
                lo, hi = boot_ci(mm, ["AP", "R@5", "P@5"], a.B)
                r.update({"AP_lo": lo[0], "AP_hi": hi[0], "R@5_lo": lo[1], "R@5_hi": hi[1], "P@5_lo": lo[2], "P@5_hi": hi[2]})
            rows.append(r)
        if sc in ("pi", "random"):
            mm = m.join(proj[["cand_band", "period"]])
            for col in ("cand_band", "period"):
                for v, d_ in mm.groupby(col):
                    strat.append(dict(label=lab, score=sc, breakdown=col, level=v, projects=len(d_), **d_[["AP", "R@1", "R@5", "R@10", "P@5"]].mean()))
    log(f"B done for {lab}")
show("B_ranking_per_project", pd.DataFrame(rows).set_index(["label", "score", "subset"]))
show("B_ranking_by_stratum", pd.DataFrame(strat).set_index(["label", "breakdown", "level", "score"]).sort_index())

# ---------------- C. calibration of sum pi per copy (model unit) ----------------
kf = f"{D}/k_suc_pu_{AM}.pkl"
klab = a.pi.rsplit("_", 1)[0][1:].rstrip("X")
if klab in ("suc", "suc_lo", "suc_hi"):
    kcol = {"suc": "k", "suc_lo": "k_lo", "suc_hi": "k_hi"}.get(klab, "k")
    kv = o.pid.map(pd.read_pickle(kf).set_index("pid")[kcol]).values.astype(float)
elif klab == "cr":
    kv = o.pid.map(pd.read_pickle(f"{D}/k_cr_pu_{AM}.pkl").set_index("pid").k).values.astype(float)
else: kv = np.full(len(o), float(klab))
q = np.clip(kv * o.pi.values, 0, 1 - 1e-12)
cc = pd.DataFrame({"pid": o.pid.values, "q": q, "l1q": np.log1p(-q), "s": o.declared.values.astype(float), "h": o.h.values})
cc = cc.groupby("pid").agg(mu=("q", "sum"), l1q=("l1q", "sum"), n_decl=("s", "sum"), h=("h", "max"), n_cand=("q", "size"))
cc["P1"] = 1 - np.exp(cc.l1q); cc["mu_trunc"] = cc.mu / cc.P1.clip(lower=1e-9)
c1 = cc[cc.h == 1].copy()
c1["decile"] = pd.qcut(c1.mu_trunc.rank(method="first"), 10, labels=False)
c1["cand_band"] = pd.cut(c1.n_cand, [0, 5, 20, 50, np.inf], labels=["1-5", "6-20", "21-50", "51+"]).astype(str)
agg = dict(copies=("mu", "size"), predicted_mu=("mu", "mean"), predicted_given_ge1=("mu_trunc", "mean"), observed=("n_decl", "mean"))
cal = pd.concat([c1.groupby("decile").agg(**agg).assign(breakdown="decile of predicted"),
                 c1.groupby("cand_band").agg(**agg).assign(breakdown="copy candidates"),
                 c1.assign(x="all").groupby("x").agg(**agg).assign(breakdown="all")])
cal["obs_over_pred"] = cal.observed / cal.predicted_given_ge1
show("C_calibration_sum_pi_copy", cal.reset_index().rename(columns={"index": "level"}).set_index(["breakdown", "level"]))

# ---------------- D. expected links per deduplicated project ----------------
floor = np.nan
dist = f"{cfg.RES}/distribution_pu_{AM}.csv"
if os.path.exists(dist):
    dd = pd.read_csv(dist); kk, rr = a.pi.rsplit("_", 1)
    sel = dd[(dd.k.astype(str) == kk[1:]) & (dd.recalibration == rr)]
    if len(sel): floor = float(sel.pi_placebo_off_author.iloc[0])
log(f"placebo floor per pair (off-author): {floor}")
proj["E_links"] = pp.groupby("project").pi.sum().reindex(proj.index)
proj["E_links_net"] = proj.E_links - proj.n_art * (0 if np.isnan(floor) else floor)
rowsD = []
for col in ("all", "cand_band", "period", "h"):
    grp = proj.assign(all="all").groupby(col)
    for v, d_ in grp:
        rowsD.append(dict(breakdown=col, level=v, projects=len(d_), cand_median=d_.n_art.median(), decl_mean=d_.n_decl.mean(),
                          E_links_mean=d_.E_links.mean(), E_links_net_mean=d_.E_links_net.mean(), E_links_net_median=d_.E_links_net.median(),
                          frac_net_ge1=(d_.E_links_net >= 1).mean(), frac_decl_ge1=(d_.n_decl >= 1).mean()))
show("D_expected_links_per_project", pd.DataFrame(rowsD).set_index(["breakdown", "level"]))
proj.to_pickle(f"{D}/project_view_{a.pi}_{AM}.pkl")

# ---------------- E. ablation: article-side vs project-side normalization ----------------
if a.ablation:
    from linkage.pu_common import load, fit, NUM
    from scipy.special import expit
    c = load(N, D); p = c.p
    fsel = np.ones(len(p), bool)
    if a.ablation_frac < 1:
        hh = pd.Series(p.lattes.unique()); hv = hh.map(lambda x: int(hashlib.sha256(f"abl:{x}".encode()).hexdigest()[:8], 16) / 16**8)
        fsel = p.lattes.isin(set(hh[hv < a.ablation_frac])).values
    p = p[fsel].reset_index(drop=True)
    jc0 = c.jc[fsel]; uc, jc = np.unique(jc0, return_inverse=True); nC = len(uc)
    Z, h_obs, s_obs = c.Z[uc], c.h_obs[uc], p.declared.values.astype(float)
    k_ab = p.pid.map(pd.read_pickle(kf).set_index("pid").k).values.astype(float) if os.path.exists(kf) else np.full(len(p), 0.45)
    log(f"ablation: {len(p)} pairs, {nC} copies, k {'suc' if os.path.exists(kf) else '0.45'}")
    # project-side analogues of the article-side terms
    p["log_nart"] = np.log(p.groupby("pid").pid.transform("size"))
    p["log_rank_proj"] = np.log(p.groupby("pid").cos.rank(ascending=False, method="average"))
    p["cos_minus_rS"] = p.cos - p.rS3
    TEXT = ["cos", "csls3", "desc_empty"]
    VAR = {"main": NUM, "-proj": [x for x in NUM if x not in ("log_nart", "log_rank_proj")],
           "projnorm": [x for x in NUM if x not in ("csls3", "log_ncand")] + ["cos_minus_rS"],
           "cos_only": [x for x in NUM if x not in ("csls3", "log_ncand")]}
    if HAS_T:   # gain of the area feature: text family with and without t (absolute t never enters, D2)
        p = p.merge(pd.read_pickle(AREA)[["aid", "pid", "t_rel", "t_missing"]], on=["aid", "pid"], how="left")
        p[["t_rel", "t_missing"]] = p[["t_rel", "t_missing"]].fillna(0)
        VAR.update({"+t": NUM + ["t_rel", "t_missing"], "no_text": [x for x in NUM if x not in TEXT],
                    "no_text+t": [x for x in NUM if x not in TEXT] + ["t_rel", "t_missing"]})
    def design(cols):
        Xn = p[cols].astype(float).values; Xn = (Xn - Xn.mean(0)) / np.where(Xn.std(0) > 0, Xn.std(0), 1)
        out = [np.ones((len(p), 1)), Xn]
        for col in ("d_start", "d_end"):
            v = p[col].clip(c.CATS[col][0], c.CATS[col][-1]).astype(int).values
            out.append(np.stack([(v == kx) for kx in c.CATS[col][1:]], 1).astype(float))
        return np.hstack(out)
    owners = np.array(sorted(p.lattes.unique()))
    fold_of = pd.Series(np.random.default_rng(cfg.SEED).permutation(len(owners)) % 5, index=owners)
    fp = fold_of[p.lattes].values; fc = pd.Series(fp).groupby(jc).first().values
    ext = np.zeros(len(p), bool); rpos = 1.0
    if os.path.exists(suf):
        su_ = pd.read_pickle(suf); su_ = su_[su_.suc_main & su_.band.eq("1-5")][["aid", "pid"]].drop_duplicates()
        ext = p[["aid", "pid"]].merge(su_.assign(_e=True), on=["aid", "pid"], how="left")._e.fillna(False).to_numpy(bool)
        rpos = min(float(pd.read_csv(f"{cfg.results('sucupira')}/prec_sibling.csv").set_index("subset").loc["band 1-5", "precision lower bound"]), 1.0)
    base = dict(Z=Z, jc=jc, nC=nC, s_obs=s_obs, h_obs=h_obs)
    key = p[["aid", "pid"]].merge(o[["aid", "pid", "project", "akey", "decl", "suc_hp"]], on=["aid", "pid"], how="left")
    resE, perE = [], {}
    for name, cols in VAR.items():
        X = design(cols); eta = np.zeros(len(p)); x0 = None
        for fo in range(5):
            mx = ext & (fp != fo)
            b, g, ok = fit(k_ab, X, wp=(fp != fo).astype(float), wc=(fc != fo).astype(float), x0=x0,
                           Xpos=X[mx], wpos=np.ones(mx.sum()), rpos=rpos, **base)
            x0 = np.concatenate([b, g]); eta[fp == fo] = X[fp == fo] @ b
            log(f"ablation {name} fold {fo}: converged={ok}")
        pi_v = expit(eta); del X
        # article side: MRR of the declared among the article's candidates (declared articles)
        dfa = pd.DataFrame({"aid": p.aid.values, "e": eta, "s": s_obs})
        dfa = dfa[dfa.aid.isin(set(dfa.aid[dfa.s == 1]))]
        dfa["pos"] = dfa.groupby("aid").e.rank(ascending=False, method="average")
        rr_art = 1 / dfa[dfa.s == 1].groupby("aid").pos.min(); mrr_art = rr_art.mean()
        perE[(name, "article")] = rr_art
        # project side
        kp = key.assign(pi=pi_v).groupby(["project", "akey"]).agg(pi=("pi", "max"), decl=("decl", "max"), suc_hp=("suc_hp", "max")).reset_index()
        r = dict(variant=name, features=len(cols), mrr_article=mrr_art)
        for lab in ("decl", "suc_hp"):
            if kp[lab].any():
                m = per_project(kp, "pi", lab, [1, 5, 10]); m2 = m[m.n >= 2]; perE[(name, lab)] = m2
                r.update({f"{lab}_AP": m2.AP.mean(), f"{lab}_R@5": m2["R@5"].mean(), f"{lab}_P@5": m2["P@5"].mean(), f"{lab}_projects": len(m2)})
        # calibration of sum pi per copy (truncated), overall and by candidate band
        qv = np.clip(k_ab * pi_v, 0, 1 - 1e-12)
        cv = pd.DataFrame({"jc": jc, "q": qv, "l": np.log1p(-qv), "s": s_obs}).groupby("jc").agg(mu=("q", "sum"), l=("l", "sum"), n=("s", "sum"), nc=("q", "size"))
        cv = cv[h_obs == 1]; cv["pt"] = cv.mu / (1 - np.exp(cv.l)).clip(lower=1e-9)
        r["calib_obs_over_pred"] = cv.n.mean() / cv.pt.mean()
        for bnd, d_ in cv.groupby(pd.cut(cv.nc, [0, 5, 20, 50, np.inf], labels=["1-5", "6-20", "21-50", "51+"])):
            r[f"calib_cand_{bnd}"] = d_.n.mean() / d_.pt.mean() if len(d_) else np.nan
        if name == "main" and fsel.all():
            r["corr_with_p08"] = np.corrcoef(pi_v, p[["aid", "pid"]].merge(o[["aid", "pid", "pi"]], on=["aid", "pid"]).pi.values)[0, 1]
        resE.append(r); log(f"ablation {name}: {r}")
    show("E_ablation_normalization", pd.DataFrame(resE).set_index("variant").T)
    # paired differences against main, CI by bootstrap over coauthorship components (projects) / researchers (articles)
    art_blk = pd.Series(pd.factorize(pd.Series(perE[("main", "article")].index).str.split("|").str[0])[0],
                        index=perE[("main", "article")].index)
    rowsF = []
    for name in VAR:
        if name == "main": continue
        for unit, cols in (("article", ["RR"]), ("decl", ["AP", "R@5"]), ("suc_hp", ["AP", "R@5"])):
            if (name, unit) not in perE: continue
            if unit == "article":
                dlt = (perE[(name, unit)] - perE[("main", unit)]).dropna().to_frame("RR"); blk_ = art_blk.reindex(dlt.index).values
            else:
                dlt = (perE[(name, unit)][cols] - perE[("main", unit)][cols]).dropna(); blk_ = proj.block.reindex(dlt.index).values
            ub, inv = np.unique(blk_, return_inverse=True); C = np.bincount(inv, minlength=len(ub))
            for col in cols:
                S_ = np.bincount(inv, dlt[col].values, len(ub)); bs = []
                for _ in range(a.B):
                    w = np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub)); bs.append((w @ S_) / (w @ C))
                lo, hi = np.quantile(bs, [.025, .975]) if bs else (np.nan, np.nan)
                rowsF.append(dict(variant=name, view=unit, metric=col, diff_vs_main=dlt[col].mean(), lo=lo, hi=hi, n=len(dlt)))
    show("E_ablation_diff_vs_main", pd.DataFrame(rowsF).set_index(["variant", "view", "metric"]))
log("done")
