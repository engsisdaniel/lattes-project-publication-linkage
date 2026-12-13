"""Article-level model: "does the article have any project?" (PU sample of 2,000 researchers).

Available label: the article was DECLARED in some record (s_i), not "has a project". To avoid learning only the propensity:
  - population: articles with at least one candidate in a record that filled the field (h = 1), that is, that could be declared;
  - attributes of the declarant (profile g: PQ, seniority, period, coordinator role) enter only as nuisance
    covariates (protocol §6.1): s ~ x + g is fitted and the "has project" score uses only beta'x, with g fixed at the reference;
  - x: article characteristics (no. of authors, language, OpenAlex: funder/award/domain) and a summary of the candidates
    (text, team, window, no. of candidates). No feature reads the declaration.
Validation: folds by researcher (the same as p08, D4); temporal placebo (articles 3 to 6 years before the project
start, paired only with that project) must get a low score.
Recombination with the pairwise model without breaking D1: pi'_ij = pi_ij * r_i, with r_i = P(has_i) / Q_i and Q_i = 1 - prod_j (1 - pi_ij),
so that the probability of the article having at least one project becomes P(has_i), and the pairs remain independent
Bernoulli (0, 1 or more projects per article).
Usage: python robustness/article_has_project.py [--pi pi_k0.8_cal]
"""
from linkage import config as cfg
import argparse, json, os, sys, warnings
import duckdb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
warnings.filterwarnings("ignore")
from linkage.funding_common import FAPESP
ap = argparse.ArgumentParser(); ap.add_argument("--pi", default="pi_k0.8_cal"); a = ap.parse_args(); P = a.pi
D = cfg.D; N = cfg.SAMPLE; AM = cfg.label(N); R = f"{cfg.RES}/article/{P}"; os.makedirs(R, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def show(name, df): df.to_csv(f"{R}/{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)

# ---------------- pairs: features, out-of-fold pi, fold ----------------
FP = ["aid", "pid", "lattes", "declared", "pub_year", "t_start", "cos", "csls3", "team_n", "team_fmem", "team_faut", "coord_author",
      "inside", "d_start", "desc_empty", "log_ncand", "owner_is_lead", "language"]
f = pd.read_pickle(f"{D}/feat_pu_{AM}.pkl")
f = f[[c for c in FP if c in f.columns]]
o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "h", "fold", P]]
p = f.merge(o, on=["aid", "pid"])
print(f"pairs {len(p)} | articles {p.aid.nunique()}", flush=True)

def candidate_summary(q):
    g = q.groupby("aid")
    r = pd.DataFrame({"lattes": g.lattes.first(), "pub_year": g.pub_year.first(),
        "max_cos": g.cos.max(), "max_csls": g.csls3.max(), "max_team_n": g.team_n.max(), "max_team_fmem": g.team_fmem.max(),
        "max_team_faut": g.team_faut.max(), "any_coord_author": g.coord_author.max(), "n_inside": g.inside.sum(),
        "log_ncand": np.log1p(g.size()), "min_abs_d_start": g.d_start.apply(lambda s: s.abs().min()),
        "frac_desc_empty": g.desc_empty.mean()})
    return r

A = candidate_summary(p)
g_ = p.groupby("aid")
A["s"] = g_.declared.max().astype(int); A["can"] = g_.h.max() == 1
A["fold"] = g_.fold.first(); A["pi_max"] = g_[P].max()
A["Q"] = 1 - g_[P].apply(lambda s: np.prod(1 - s.values))
A["frac_owner_is_lead"] = g_.owner_is_lead.apply(lambda s: s.fillna(False).astype(bool).mean())   # declarant role -> g
if "language" in p: A["english"] = (g_.language.first().astype(str).str.lower().str.startswith(("en", "ingl"))).astype(int)   # values in Lattes are Portuguese ("Inglês")

# ---------------- article characteristics ----------------
con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": A.lattes.unique()}))
aseq = con.execute("select aid, lattes, seq from art_seq where lattes in (select lattes from own)").fetchdf()
prod = con.execute("select lattes, pub_year, count(*) as n from dev_art where lattes in (select lattes from own) group by 1, 2").fetchdf()
aut = pd.read_csv(f"{D}/authors_pu_{AM}.csv.gz", dtype={"lattes": str, "author_lattes": str}, usecols=["lattes", "seq"])
aut["seq"] = pd.to_numeric(aut.seq, errors="coerce")
nau = aut.groupby(["lattes", "seq"]).size().rename("n_aut").reset_index().merge(aseq, on=["lattes", "seq"]).groupby("aid").n_aut.max()
A["log_n_authors"] = np.log1p(A.index.map(nau).astype(float)); A["n_authors_missing"] = A.log_n_authors.isna().astype(int)
A["log_n_authors"] = A.log_n_authors.fillna(A.log_n_authors.median())
A = A.reset_index().merge(prod.rename(columns={"n": "art_in_year"}), on=["lattes", "pub_year"], how="left").set_index("aid")
A["log_art_in_year"] = np.log1p(A.art_in_year.fillna(1))
art = pd.read_pickle(f"{D}/funding/articles.pkl")
wk = pd.DataFrame([json.loads(l) for l in open(f"{D}/funding/works.jsonl")]).drop_duplicates("doi_queried")
art = art.merge(wk, left_on="doi", right_on="doi_queried", how="left").set_index("aid")
found = art.found.fillna(False).astype(bool)
A["oa_found"] = A.index.map(found).fillna(False).astype(int)
A["has_funder"] = A.index.map(art.funders.map(lambda v: isinstance(v, list) and len(v) > 0)).fillna(False).astype(int)
A["has_award"] = A.index.map(art.awards.map(lambda v: isinstance(v, list) and len(v) > 0)).fillna(False).astype(int)
dom = A.index.map(art.domain).fillna("none").astype(str)
for d_ in ["Health Sciences", "Life Sciences", "Physical Sciences", "Social Sciences"]: A["dom_" + d_.split()[0].lower()] = (dom == d_).astype(int)

# ---------------- declaration profile g (nuisance only) ----------------
e = pd.read_pickle(f"{D}/strata_pu_{AM}.pkl").set_index("lattes")
A = A.join(e[["pq", "phd_year"]], on="lattes")
sen = A.pub_year - A.phd_year
A["g_pq"] = A.pq.fillna(False).astype(int)
A["g_sen_0_9"] = ((sen >= 0) & (sen < 10)).astype(int); A["g_sen_10"] = (sen >= 10).astype(int)
A["g_2000"] = ((A.pub_year >= 2000) & (A.pub_year <= 2009)).astype(int); A["g_2010"] = ((A.pub_year >= 2010) & (A.pub_year <= 2019)).astype(int)
A["g_2020"] = (A.pub_year >= 2020).astype(int); A["g_coord"] = A.frac_owner_is_lead
X_ = ["max_cos", "max_csls", "max_team_n", "max_team_fmem", "max_team_faut", "any_coord_author", "n_inside", "log_ncand",
      "min_abs_d_start", "frac_desc_empty", "log_n_authors", "n_authors_missing", "log_art_in_year", "oa_found", "has_funder",
      "has_award", "dom_health", "dom_life", "dom_physical", "dom_social"] + (["english"] if "english" in A else [])
G_ = ["g_pq", "g_sen_0_9", "g_sen_10", "g_2000", "g_2010", "g_2020", "g_coord"]
for c in X_ + G_: A[c] = pd.to_numeric(A[c], errors="coerce").astype(float).fillna(0.0)

# ---------------- out-of-fold fit ----------------
M = A[A.can].copy(); print(f"articles that could be declared: {len(M)} | declared: {M.s.mean():.3f}", flush=True)
mu, sd = M[X_].mean(), M[X_].std().replace(0, 1)
Z = lambda df: ((df[X_] - mu) / sd).values
gref = M[G_].mean().values                                   # reference profile (mean)
M["sc_xg"] = np.nan; M["sc_x"] = np.nan; M["sc_pimax"] = np.nan; coefs = []
models = {}
for fo in sorted(M.fold.unique()):
    tr, te = M.fold != fo, M.fold == fo
    Xtr = np.hstack([Z(M[tr]), M.loc[tr, G_].values]); Xte = np.hstack([Z(M[te]), M.loc[te, G_].values])
    m = LogisticRegression(C=1.0, max_iter=3000).fit(Xtr, M.s[tr]); models[fo] = m
    M.loc[te, "sc_xg"] = m.predict_proba(Xte)[:, 1]
    Xref = np.hstack([Z(M[te]), np.tile(gref, (te.sum(), 1))]); M.loc[te, "sc_x"] = m.predict_proba(Xref)[:, 1]
    lp = np.log(np.clip(M.pi_max, 1e-6, 1 - 1e-6) / (1 - np.clip(M.pi_max, 1e-6, 1 - 1e-6))).values.reshape(-1, 1)
    mb = LogisticRegression(max_iter=1000).fit(lp[tr.values], M.s[tr]); M.loc[te, "sc_pimax"] = mb.predict_proba(lp[te.values])[:, 1]
    coefs.append(m.coef_[0])
L = []
for name in ["sc_pimax", "sc_xg", "sc_x"]:
    L.append(dict(score=name, AUC=roc_auc_score(M.s, M[name]), AP=average_precision_score(M.s, M[name])))
show("article_auc_ap", pd.DataFrame(L).set_index("score"))
show("article_coef", pd.Series(np.mean(coefs, 0), index=X_ + G_, name="standardized coef (mean over folds)").to_frame())

# ---------------- temporal placebo ----------------
try:
    pa, _ = pd.read_pickle(f"{D}/placebos_pu_{AM}.pkl")
    pa = pa[pa.aid.isin(M.index)].copy()
    if "d_start" not in pa: pa["d_start"] = pa.pub_year - pa.t_start
    for c in ["team_fmem", "team_faut", "coord_author", "desc_empty"]:
        if c not in pa: pa[c] = 0.0
    pa["log_ncand"] = 0.0
    B = candidate_summary(pa)
    for c in X_:
        if c not in B: B[c] = M.loc[B.index, c]                   # characteristics of the article itself
    B["fold"] = M.loc[B.index, "fold"]; B["log_ncand"] = np.log1p(pa.groupby("aid").size())
    B["n_inside"] = 0.0
    sc = np.zeros(len(B))
    for fo, m in models.items():
        k_ = (B.fold == fo).values
        if k_.any(): sc[k_] = m.predict_proba(np.hstack([Z(B[k_]), np.tile(gref, (k_.sum(), 1))]))[:, 1]
    show("temporal_placebo", pd.DataFrame({"articles": [len(B)], "sc_x placebo": [sc.mean()],
            "sc_x real undeclared": [M[M.s == 0].sc_x.mean()], "sc_x real declared": [M[M.s == 1].sc_x.mean()]}))
except Exception as ex:
    print("placebo did not run:", repr(ex))

# ---------------- recombination with the pairwise model (D1 preserved) and bands ----------------
A2 = M[["sc_x", "Q"]]
q = p[p.aid.isin(M.index)].merge(A2, left_on="aid", right_index=True)
# the "has project" score comes from a model of s; it is rescaled by the ratio between the mean of Q and that of sc_x, so that the
# aggregate level of links stays that of the PU model (only the order between articles changes)
sc_n = q.sc_x * (M.Q.mean() / M.sc_x.mean())
r = np.clip(sc_n / q.Q.clip(1e-6), 0, None)
q["pi_new"] = np.clip(q[P] * r, 0, 0.999)
h1 = q[q.h == 1]
L = []
for name, col in [("pi (pairwise)", P), ("pi x P(has)", "pi_new")]:
    amax = q.groupby("aid")[col].max()
    for t in (0.5, 0.7, 0.8):
        mk = h1[col] >= t
        L.append(dict(model=name, t_high=t, articles_assigned=(amax >= t).mean(), pairs=int(mk.sum()),
                      precision=h1.declared[mk].mean() if mk.any() else np.nan,
                      recall=h1.declared[mk].sum() / h1.declared.sum()))
    y = h1.declared.values; s_ = h1[col].values
    o_ = np.argsort(-s_); tp = np.cumsum(y[o_]); i = np.searchsorted(tp, 0.5 * tp[-1])
    L.append(dict(model=name, t_high="prec@rec0.5", precision=tp[i] / (i + 1), AP=average_precision_score(y, s_)))
show("bands_recombined", pd.DataFrame(L).set_index(["model", "t_high"]))
