"""fund3_measure: coverage, ceiling and gain of the FAPESP funding evidence (FAPESP only, decision of 2026-12-13) on the PU sample of 2,000 researchers.

Inputs: $DATA_DIR/funding/{copies.pkl, articles.pkl, works.jsonl, awards_fapesp.jsonl} (fund1, fund2)
        $DATA_DIR/pi_pu_<A>.pkl (out-of-fold prior pi, p08), decl_siblings_pu_<A>.pkl (p07)
Measures:
  (b) project side: fraction of copies with a reliable grant number, by source, and rate of ambiguous matches;
  (c) article side: fraction with a FAPESP grant number, by period and domain;
  (d) ceiling: fraction of the pairs and of the declared pairs that the evidence can cover;
  gain: precision x coverage (as robustness/encoder_precision.py), pi alone x pi + evidence, out of fold by researcher (D4),
        split into evaluable pairs (funded with a number on both sides) and the rest;
  extra: third list for capture-recapture (completeness k) and SI-1 test on the pairs with evidence. The declared fraction among
         the E1 pairs is prec x k, not k: the table also shows it divided by the FAPESP precision (0.6 [0.47; 0.85]).
Outputs: results/funding/*.csv and a summary on the terminal.
Usage: python robustness/fund3_measure.py [--pi pi_k0.8_cal]
"""
from linkage import config as cfg
import argparse, json, os, sys, warnings
warnings.filterwarnings("ignore")
import duckdb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from linkage.funding_common import FAPESP, fapesp_numbers, name_key, title_sim

ap = argparse.ArgumentParser(); ap.add_argument("--pi", default="pi_k0.8_cal"); ap.add_argument("--B", type=int, default=200)
args = ap.parse_args()
D = cfg.D; N = cfg.SAMPLE; AM = cfg.label(N); OUT = f"{D}/funding"; R = f"{cfg.RES}/funding/{args.pi}"
os.makedirs(R, exist_ok=True); SEED = cfg.SEED
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
TAB = {}
def show(name, df):
    TAB[name] = df; df.to_csv(f"{R}/{name}.csv", index=True); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)

P = args.pi
PERIODS = ["up to 1999", "2000-09", "2010-19", "2020+"]
# ---------------- data ----------------
o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")
o = o[["aid", "pid", "lattes", "declared", "h", "team_n", "fold", "pi_k1.0_raw", args.pi]].copy() if args.pi != "pi_k1.0_raw" else \
    o[["aid", "pid", "lattes", "declared", "h", "team_n", "fold", "pi_k1.0_raw"]].copy()
sib = pd.read_pickle(f"{D}/decl_siblings_pu_{AM}.pkl")[["aid", "pid"]].drop_duplicates()
o = o.merge(sib.assign(sibling=True), on=["aid", "pid"], how="left"); o["sibling"] = o.sibling.fillna(False).astype(bool)
o["s_or"] = o.declared.astype(bool) | o.sibling
pids_sib = set(sib.pid)
con = cfg.duckdb_con()
con.register("pp", pd.DataFrame({"pid": o.pid.unique()})); con.register("aa", pd.DataFrame({"aid": o.aid.unique()}))
pj = con.execute("select pid, t_start, t_end_imp from dev_proj where pid in (select pid from pp)").fetchdf()
aa = con.execute("select aid, pub_year from dev_art where aid in (select aid from aa)").fetchdf()
cop = pd.read_pickle(f"{OUT}/copies.pkl").merge(pj, on="pid", how="left")
art = pd.read_pickle(f"{OUT}/articles.pkl").merge(aa, on="aid", how="left")
wk = pd.DataFrame([json.loads(l) for l in open(f"{OUT}/works.jsonl")]).drop_duplicates("doi_queried").rename(columns={"year": "year_oa"})
art = art.merge(wk, left_on="doi", right_on="doi_queried", how="left")
art["found"] = art.found.fillna(False).astype(bool)
print(f"pairs {len(o)} | copies {o.pid.nunique()} | articles {o.aid.nunique()} | researchers {o.lattes.nunique()}", flush=True)

# ---------------- (c) article side ----------------
def article_numbers(aws):
    r, kinds, nf = set(), set(), {}
    for a in (aws if isinstance(aws, list) else []):
        num = a.get("num") or ""; f = a.get("funder")
        nf[f] = nf.get(f, 0) + 1
        if f == FAPESP: r |= {"FAPESP:" + x for x in fapesp_numbers(num)}   # FAPESP only (Daniel's decision, 2026-12-13)
    return r, kinds, nf
x = art.awards.map(article_numbers)
art["nums"] = x.map(lambda t: t[0])
art["n_aw_fapesp"] = x.map(lambda t: t[2].get(FAPESP, 0))
art["has_funder"] = art.funders.map(lambda v: isinstance(v, list) and len(v) > 0)
art["has_award"] = art.awards.map(lambda v: isinstance(v, list) and len(v) > 0)
art["fapesp_num"] = art.nums.map(lambda s: any(v.startswith("FAPESP:") for v in s))
art["period"] = pd.cut(art.pub_year, [0, 1999, 2009, 2019, 3000], labels=PERIODS).astype(str)
col_c = ["doi_ok", "found", "has_funder", "has_award", "fapesp_num"]
art["doi_ok"] = art.doi != ""
t = pd.concat([art[col_c].mean().rename("all").to_frame().T,
               art.groupby("period")[col_c].mean(),
               art[art.found].groupby(art.domain.fillna("no domain"))[col_c].mean().add_prefix("")])
t["articles"] = [len(art)] + list(art.groupby("period").size()) + list(art[art.found].groupby(art.domain.fillna("no domain")).size())
show("c_articles_coverage", t)
m = art[art.fapesp_num]
show("c_grants_per_article", pd.DataFrame({
    "articles with a FAPESP no.": [len(m)],
    "distinct nos. per article (mean)": [m.nums.map(len).mean()],
    "fraction with 2+ nos.": [(m.nums.map(len) >= 2).mean()],
    "fraction with 4+ nos.": [(m.nums.map(len) >= 4).mean()]}))

# ---------------- (b) project side ----------------
aw = pd.DataFrame([json.loads(l) for l in open(f"{OUT}/awards_fapesp.jsonl")]).drop_duplicates("g")
# only grants cited by some sample article (fund2 B): num_bv is a lower bound of the copies with a BV number,
# but it covers every pair in which the number can appear on both sides
aw["bv"] = aw.provenance.astype(str).str.contains("fapesp_bv")
aw["key"] = aw.lead.map(name_key)
aw["nk"] = aw.num.map(lambda s: sorted(fapesp_numbers(s or "")))
aw = aw[aw.bv & aw.key.notna() & aw.title.notna() & (aw.nk.map(len) > 0)].copy()
aw["nk"] = aw.nk.map(lambda v: "FAPESP:" + v[0])
print(f"\nFAPESP BV grants with title and lead: {len(aw)} | schemes: {aw.scheme.fillna('?').str.split(' - ').str[0].value_counts().head(6).to_dict()}", flush=True)
idx = aw.groupby("key").indices
cop["keys"] = cop.apply(lambda r: {k for k in [name_key(r.owner_name)] + [name_key(n) for n in r.lead_names] if k}, axis=1)
cand = []
A_start, A_nk, A_tit, A_sch = pd.to_numeric(aw.start, errors="coerce").values.astype(float), aw.nk.values, aw.title.values, aw.scheme.values
for r in cop.itertuples():
    ko = name_key(r.owner_name)
    for k in r.keys:
        ii = idx.get(k, [])
        if len(ii) and pd.notna(r.t_start): ii = ii[~(np.abs(A_start[ii] - r.t_start) > 2)]
        for i in ii:
            ov, jc = title_sim(r.name, A_tit[i])
            if jc < 0.15 and ov < 0.5: continue
            cand.append((r.pid, A_nk[i], ov, jc, A_sch[i], A_tit[i], r.name, k == ko))
cand = pd.DataFrame(cand, columns=["pid", "nk", "ov", "jac", "scheme", "title_bv", "title_lattes", "owner_is_lead"]).drop_duplicates(["pid", "nk"])
cand["accepted"] = (cand.jac >= 0.35) | ((cand.ov >= 0.75) & (cand.title_lattes.str.split().str.len() >= 4))
ac = cand[cand.accepted].sort_values("jac", ascending=False)
nacc = ac.groupby("pid").nk.nunique()
top2 = ac.groupby("pid").jac.apply(lambda s: (len(s) > 1) and (s.iloc[0] - s.iloc[1] < 0.1))
cop["n_bv"] = cop.pid.map(ac.groupby("pid").nk.agg(set)).map(lambda v: v if isinstance(v, set) else set())
cop["ambiguous_bv"] = cop.pid.map(top2).fillna(False).astype(bool)
print("\nSample of accepted matches (Lattes || FAPESP BV), for visual inspection:")
for r in ac.sample(min(25, len(ac)), random_state=SEED).itertuples():
    print(f"  jac={r.jac:.2f} ov={r.ov:.2f} | {str(r.title_lattes)[:90]} || {str(r.title_bv)[:90]}")
print("Borderline (0.25 <= jac < 0.35, not accepted):")
lim = cand[~cand.accepted & (cand.jac >= 0.25)]
for r in lim.sample(min(10, len(lim)), random_state=SEED).itertuples():
    print(f"  jac={r.jac:.2f} ov={r.ov:.2f} | {str(r.title_lattes)[:90]} || {str(r.title_bv)[:90]}")

cop["nums"] = cop.apply(lambda r: {"FAPESP:" + v for v in r.n_fapesp} | r.n_bv, axis=1)
cop["fund_fapesp"] = cop.agencies.map(lambda v: "FAPESP" in v)
cop["fund_any"] = cop.agencies.map(bool)
cop["fund_capes_only"] = cop.agencies.map(lambda v: v == ["CAPES"])
cop["num_text"] = cop.n_fapesp.map(bool)
cop["num_bv"] = cop.n_bv.map(bool); cop["num_any"] = cop.nums.map(bool)
cols_b = ["fund_any", "fund_fapesp", "num_text", "num_bv", "num_any", "ambiguous_bv"]
cop["period"] = pd.cut(cop.t_start, [0, 1999, 2009, 2019, 3000], labels=PERIODS).astype(str)
t = pd.concat([cop[cols_b].mean().rename("all").to_frame().T,
               cop[cop.fund_fapesp][cols_b].mean().rename("FAPESP funder in Lattes").to_frame().T,
               cop.groupby("period")[cols_b].mean()])
t["copies"] = [len(cop), cop.fund_fapesp.sum()] + list(cop.groupby("period").size())
show("b_copies_coverage", t)
print(f"copies with a number via the BV: {cop.num_bv.sum()} | of which ambiguous (2+ grants with similar titles): {cop[cop.num_bv].ambiguous_bv.mean():.3f}"
      f" | with 2+ accepted numbers: {(cop.n_bv.map(len) >= 2).sum()}", flush=True)

# ---------------- (d) pairs: evidence and ceiling ----------------
p = o.merge(cop[["pid", "nums", "fund_any", "fund_fapesp", "num_any"]], on="pid", how="left") \
     .merge(art[["aid", "nums", "found", "fapesp_num"]].rename(columns={"nums": "anums"}), on="aid", how="left")
for c_ in ("nums", "anums"): p[c_] = p[c_].map(lambda v: v if isinstance(v, set) else set())
ag = lambda s: {v.split(":")[0] for v in s}
p["evaluable"] = [bool(ag(a) & ag(b)) for a, b in zip(p.nums, p.anums)]        # same agency with a number on both sides
p["E1"] = [bool(a & b) for a, b in zip(p.nums, p.anums)]
p["E0"] = p.evaluable & ~p.E1
p["art_num"] = p.anums.map(bool); p["cop_num"] = p.nums.map(bool).astype(bool)
p["funded"] = p.fund_fapesp.fillna(False).astype(bool)
dec = p[p.declared == 1]
rows = {}
for name, sub in [("all pairs", p), ("declared pairs", dec), ("declared pairs in a FAPESP copy (Lattes)", dec[dec.funded]),
                  ("declared pairs in the other copies", dec[~dec.funded])]:
    rows[name] = dict(pairs=len(sub), article_with_no=sub.art_num.mean(), copy_with_no=sub.cop_num.mean(),
                      evaluable=sub.evaluable.mean(), E1=sub.E1.mean(), E0=sub.E0.mean())
show("d_ceiling_pairs", pd.DataFrame(rows).T)
art_E1 = p.groupby("aid").E1.sum()
print(f"articles with some E1 pair: {(art_E1 > 0).mean():.4f} | of these, with E1 in 2+ copies: {(art_E1[art_E1 > 0] >= 2).mean():.3f}"
      f" | copies with some E1 pair: {p.groupby('pid').E1.any().mean():.4f}", flush=True)

# ---------------- quality of the evidence against the declaration (copies that filled the field, h = 1) ----------------
h1 = p[p.h == 1].copy()
q = {}
for name, m_ in [("E1 (same number)", h1.E1), ("E0 (number of the same agency, another one)", h1.E0), ("not evaluable", ~h1.evaluable)]:
    s = h1[m_]; s2 = s[s.pid.isin(pids_sib)]
    q[name] = dict(pairs=len(s), P_decl=s.declared.mean(), P_owner_or_sibling=s2.s_or.mean() if len(s2) else np.nan,
                   pairs_with_sibling=len(s2), pi_mean=s[P].mean())
show("evidence_quality_h1", pd.DataFrame(q).T)

# ---------------- E1 by number of grants cited by the article and by source of the project's number ----------------
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    ph = k / n; d = 1 + z * z / n; c = ph + z * z / (2 * n); m = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)
nbv = cop.set_index("pid").n_bv; ntx = cop.set_index("pid").n_fapesp.map(lambda v: {"FAPESP:" + x for x in v})
p["n_grants_art"] = p.anums.map(len)
p["E1_bv"] = [bool(a & nbv.get(j, set())) for a, j in zip(p.anums, p.pid)]
p["E1_txt"] = [bool(a & ntx.get(j, set())) for a, j in zip(p.anums, p.pid)]
p["grants_band"] = pd.cut(p.n_grants_art, [0, 1, 3, 1000], labels=["1 no.", "2-3 nos.", "4+ nos."]).astype(str)
e1a = p[p.E1].copy()
U = []
for name, sub in [("all E1", e1a)] + [(f"article cites {f_}", e1a[e1a.grants_band == f_]) for f_ in ["1 no.", "2-3 nos.", "4+ nos."]] + \
                 [("E1 via the BV only", e1a[e1a.E1_bv & ~e1a.E1_txt]), ("E1 via the Lattes text", e1a[e1a.E1_txt]),
                  ("1 no. and via the BV only", e1a[(e1a.grants_band == "1 no.") & e1a.E1_bv & ~e1a.E1_txt])]:
    h = sub[sub.h == 1]; hi = h[h.pid.isin(pids_sib)]
    lo, up = wilson(int(h.declared.sum()), len(h))
    U.append({"subset": name, "E1 pairs": len(sub), "undeclared": int((sub.declared == 0).sum()),
              "in an h=1 record": len(h), "P(decl | h=1)": h.declared.mean() if len(h) else np.nan, "CI95 low": lo, "CI95 high": up,
              "pairs with sibling": len(hi), "P(owner or sibling)": hi.s_or.mean() if len(hi) else np.nan, "mean pi": sub[P].mean(),
              "records": sub.pid.nunique(), "researchers": sub.lattes.nunique()})
show("e1_by_number_of_grants", pd.DataFrame(U).set_index("subset"))
print(f"reference: P(decl | h=1) over all pairs = {p[p.h == 1].declared.mean():.4f}", flush=True)
e1a[["aid", "pid", "lattes", "declared", "h", "sibling", "s_or", "n_grants_art", "E1_bv", "E1_txt", P]].to_pickle(f"{OUT}/pairs_E1_{P}.pkl")

# ---------------- gain: precision x coverage (out of fold by researcher) ----------------
def lg(v): v = np.clip(v, 1e-6, 1 - 1e-6); return np.log(v / (1 - v))
def fit_cv(df, cols, y):
    X = df[cols].astype(float).values; out = np.zeros(len(df))
    for f in sorted(df.fold.unique()):
        tr, te = df.fold.values != f, df.fold.values == f
        if tr.sum() < 20 or len(set(y[tr])) < 2: out[te] = np.nan; continue
        m_ = LogisticRegression(C=1e4, max_iter=2000).fit(X[tr], y[tr]); out[te] = m_.predict_proba(X[te])[:, 1]
    return out
def metrics(y, s):
    ok = ~np.isnan(s); y, s = y[ok], s[ok]
    r = dict(pairs=len(y), positives=int(y.sum()), AP=average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan)
    for t_ in (0.7, 0.5, 0.3):
        mk = s >= t_; r[f"n@{t_}"] = int(mk.sum()); r[f"prec@{t_}"] = y[mk].mean() if mk.any() else np.nan
        r[f"rec@{t_}"] = y[mk].sum() / max(y.sum(), 1)
    if y.sum():
        order = np.argsort(-s); tp = np.cumsum(y[order]); i = np.searchsorted(tp, 0.5 * tp[-1]); r["prec@rec0.5"] = tp[i] / (i + 1)
    return r
h1["lpi"] = lg(h1[P].values)
for c_ in ("E1", "E0", "evaluable", "art_num", "cop_num"): h1[c_] = h1[c_].astype(float)
G = []
for lab_name, df, lab in [("owner", h1, "declared"), ("owner or sibling", h1[h1.pid.isin(pids_sib)], "s_or")]:
    if len(df) < 100: continue
    y = df[lab].astype(int).values
    sb = fit_cv(df, ["lpi"], y); sn = fit_cv(df, ["lpi", "E1", "E0", "evaluable", "art_num", "cop_num"], y)
    for sub_name, mk in [("all", np.ones(len(df), bool)), ("evaluable (number on both sides)", df.evaluable.values == 1),
                         ("FAPESP-funded copy", df.funded.values), ("others", (df.evaluable.values == 0) & ~df.funded.values)]:
        for mod, s in [("recalibrated pi", sb), ("pi + funding", sn), ("raw pi", df[P].values)]:
            G.append(dict(label=lab_name, subset=sub_name, model=mod, **metrics(y[mk], s[mk])))
        e1 = df.E1.values[mk] == 1
        G.append(dict(label=lab_name, subset=sub_name, model="E1 rule alone", pairs=int(mk.sum()), positives=int(y[mk].sum()),
                      **{"n@0.5": int(e1.sum()), "prec@0.5": y[mk][e1].mean() if e1.any() else np.nan, "rec@0.5": y[mk][e1].sum() / max(y[mk].sum(), 1)}))
if G: show("precision_gain", pd.DataFrame(G).set_index(["label", "subset", "model"]))

# ---------------- third list: completeness k among the E1 pairs ----------------
rng = np.random.default_rng(SEED)
e1 = h1[h1.E1 == 1]
if len(e1):
    gp = e1.groupby("pid").agg(n=("declared", "size"), d=("declared", "sum"))
    bs = [gp.iloc[rng.integers(0, len(gp), len(gp))].pipe(lambda g: g.d.sum() / g.n.sum()) for _ in range(args.B)]
    show("k_third_list", pd.DataFrame({"E1 pairs in h=1 copies": [len(e1)], "copies": [len(gp)],
            "k (declared fraction)": [e1.declared.mean()], "CI2.5": [np.quantile(bs, .025)], "CI97.5": [np.quantile(bs, .975)],
            # the declared fraction is prec x k, not k (FAPESP pairs have precision ~0.6 [0.47; 0.85]): k = fraction / prec
            "k = fraction / 0.6": [min(e1.declared.mean() / 0.6, 1)], "k if prec 0.85": [min(e1.declared.mean() / 0.85, 1)],
            "k if prec 0.47": [min(e1.declared.mean() / 0.47, 1)]}))

# ---------------- SI-1: on the E1 pairs, does x predict the declaration? ----------------
try:
    from linkage.pu_common import load, GV
    from scipy.stats import chi2
    c = load(N, D); f_ = c.p.merge(e1[["aid", "pid"]], on=["aid", "pid"])
    XF = ["cos", "csls3", "team_n", "team_fmem", "coord_author", "inside", "log_ncand", "desc_empty"]
    y = f_.declared.astype(int).values
    Zg = pd.get_dummies(f_[GV], drop_first=True).astype(float)
    Xx = (f_[XF].astype(float) - f_[XF].astype(float).mean()) / f_[XF].astype(float).std().replace(0, 1)
    def ll(X):
        m_ = LogisticRegression(C=1e6, max_iter=5000).fit(X, y); pr = np.clip(m_.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
        return (y * np.log(pr) + (1 - y) * np.log(1 - pr)).sum(), m_
    l0, _ = ll(Zg.values); l1, m1 = ll(np.hstack([Zg.values, Xx.values]))
    LR = 2 * (l1 - l0)
    show("si1_test_E1", pd.DataFrame({"pairs": [len(f_)], "declared": [int(y.sum())], "LR": [LR], "df": [len(XF)],
                                      "p": [chi2.sf(LR, len(XF))]}))
    show("si1_coef_E1", pd.Series(m1.coef_[0][-len(XF):], index=XF, name="standardized coef").to_frame())
except Exception as e:
    print("SI-1 did not run:", repr(e))
print("\nTables in", R)
