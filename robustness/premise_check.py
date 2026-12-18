"""Premise test of two candidate features, before any model (Daniel, 2026-12-18). Neither feature reads the declaration:
the declarations (and Sucupira) only label the evaluation.

Idea 1, novelty brought by the project. A project tends to bring new terms into the researcher's production. For a term tau
of article i (any expression of the vocabulary 1.0, with or without an area: method terms such as "analise de dados" have
no area), f(tau) = first year tau appears in the titles of the CV owner. Signals of the pair (i, j):
  nov_all    share of i's terms that debut in [t_ini(j) - 1, t_ini(j) + 2]
  nov_prior  the same, counting only terms that debut BEFORE i (f < year of i): a term the project brought in an earlier
             article and i reuses. Without this restriction a term that debuts in i itself only repeats the timing of i.
  timing     -| year(i) - t_ini(j) - 1 |  (baseline: what the window already says; nov must beat it)
Undefined when i has no term or the owner has fewer than 3 articles before t_ini(j) - 1 (no history to be new against).

Idea 4, the project as a set of articles. Article i against the OTHER articles of the deduplicated project j (D5; articles
deduplicated across CVs), weighted by the prior pi out of fold (pi_ksucX_raw), i itself excluded:
  nb_emb     weighted mean cosine of the MiniLM title vectors
  nb_terms   weighted mean cosine of the binary term vectors
  nb_coauth  weighted mean cosine of the binary coauthor vectors (CV owner left out)
  nb_emb_unw nb_emb with uniform weights (checks whether weighting by pi feeds the model's own errors back)

Test (criterion fixed before the data: promising if AUC >= 0.60 on the hard positives, for both 'decl' and 'suc_hp').
For each article with >= 2 candidates and each positive candidate j+ (decl: declared by the owner; suc_hp: Sucupira link,
projects with up to 5 articles), j- = the non-positive candidate with the highest CSLS. Hard: CSLS(j+) < CSLS(j-), i.e. the
text put another project first. AUC = P(S(i,j+) > S(i,j-)) + 0.5 P(tie), over the triplets where S is defined for both;
CI by bootstrap over researchers. Also on 'hard_pi' (the current model also ranks j- above j+) and on all positives.
Plus, for idea 1, the paired premise inside copies with a declaration: declared vs undeclared candidates.

Outputs: results/premise/*.csv. Usage: python robustness/premise_check.py [--workers 4] [--B 200]
"""
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
import scipy.sparse as sp


def main():
    from linkage import config as cfg, areas
    from linkage.entity import article_key, project_map
    from linkage.team import name_key
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--pi", default="pi_ksucX_raw"); ap.add_argument("--cap", type=int, default=20)
    a = ap.parse_args()
    D = cfg.D; AM = cfg.label(); R = cfg.results("premise")
    READER = os.environ.get("AREA_READER_DIR", "").strip() or str(cfg.ROOT / "area_reader")
    t0 = time.time()
    def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    def show(name, df): df.to_csv(f"{R}/{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)

    # ---------------- pairs, labels, units ----------------
    o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "lattes", "declared", a.pi]].rename(columns={a.pi: "pi"})
    assert not (set(o.lattes) & cfg.test_ids()), "sample contains a test CV"
    f = pd.read_pickle(f"{D}/feat_pu_{AM}.pkl")[["aid", "pid", "csls3", "pub_year", "t_start"]]
    o = o.merge(f, on=["aid", "pid"]); del f
    su = pd.read_pickle(f"{D}/sucupira/pairs_main.pkl"); su = su[su.suc_main & su.band.eq("1-5")][["aid", "pid"]].drop_duplicates()
    o = o.merge(su.assign(suc_hp=True), on=["aid", "pid"], how="left"); o["suc_hp"] = o.suc_hp.fillna(False).astype(bool)
    o["decl"] = o.declared.astype(bool)
    o["project"] = o.pid.map(project_map(o.pid, D, a.cap)).values
    o["akey"] = article_key(o.aid).values
    log(f"pairs {len(o)} | decl {o.decl.sum()} | suc_hp {o.suc_hp.sum()}")

    # ---------------- triplets (i, j+, j-) ----------------
    o["ncand"] = o.groupby("aid").aid.transform("size")
    T = []
    for lab in ("decl", "suc_hp"):
        q = o[(o.ncand >= 2) & o.aid.isin(set(o.aid[o[lab]]))]
        neg = q[~q[lab]].sort_values(["aid", "csls3"], ascending=[True, False]).drop_duplicates("aid")
        pos = q[q[lab]]
        t = pos[["aid", "lattes", "pid", "csls3", "pi"]].merge(neg[["aid", "pid", "csls3", "pi"]], on="aid", suffixes=("_p", "_n"))
        t["label"] = lab; t["hard"] = t.csls3_p < t.csls3_n; t["hard_pi"] = t.hard & (t.pi_p < t.pi_n)
        T.append(t)
    T = pd.concat(T, ignore_index=True)
    log(f"triplets: {T.groupby('label').size().to_dict()} | hard: {T[T.hard].groupby('label').size().to_dict()}")
    need = pd.concat([T[["aid", "pid_p"]].rename(columns={"pid_p": "pid"}), T[["aid", "pid_n"]].rename(columns={"pid_n": "pid"})]).drop_duplicates()

    # ---------------- terms of every article of the owners ----------------
    con = cfg.duckdb_con()
    con.register("own", pd.DataFrame({"lattes": o.lattes.unique()}))
    arts = con.execute("select aid, lattes, pub_year, coalesce(title, '') title from dev_art where lattes in (select lattes from own) order by lattes, aid").fetchdf()
    cache = f"{D}/terms_pu_{AM}.pkl"
    if os.path.exists(cache):
        tm = pd.read_pickle(cache); log("terms read from the cache")
    else:
        if not os.path.exists(f"{READER}/dicionario_cnpq.py"): raise SystemExit(f"area reader not found in {READER}")
        ch = [arts.title.values[i:i + 2000].tolist() for i in range(0, len(arts), 2000)]; res = []
        with Pool(a.workers, initializer=areas.init_terms, initargs=(READER,)) as pool:
            for n, r in enumerate(pool.imap(areas.terms, ch)):
                res += r
                if n % 300 == 0: log(f"  {len(res)}/{len(arts)}")
        tm = pd.DataFrame({"aid": np.repeat(arts.aid.values, [len(x) for x in res]), "term": [t for x in res for t in x]})
        tm["term"] = tm.term.astype("category"); tm.to_pickle(cache)
    log(f"articles {len(arts)} | with a term {tm.aid.nunique() / len(arts):.3f} | term occurrences {len(tm)}")

    # ---------------- idea 1: novelty ----------------
    tm = tm.merge(arts[["aid", "lattes", "pub_year"]], on="aid")
    tm["first"] = tm.groupby(["lattes", "term"], observed=True).pub_year.transform("min")
    yrs = arts.groupby("lattes").pub_year.apply(np.sort)
    pj = o.drop_duplicates("pid").set_index("pid").t_start
    # novelty for the triplet pairs and for every pair of the copies with and without declared candidates (paired premise)
    mix = o.groupby("pid").decl.transform("max") & ~o.groupby("pid").decl.transform("min")
    need_nov = pd.concat([need, o.loc[mix, ["aid", "pid"]]]).drop_duplicates()
    nd = need_nov.merge(arts[["aid", "lattes", "pub_year"]], on="aid"); nd["t_ini"] = nd.pid.map(pj).values
    nd["n_hist"] = [np.searchsorted(yrs[l], t - 1) for l, t in zip(nd.lattes, nd.t_ini)]   # owner's articles before t_ini - 1
    x = nd[["aid", "pid", "t_ini"]].merge(tm[["aid", "first", "pub_year"]], on="aid")
    x["in_win"] = (x["first"] >= x.t_ini - 1) & (x["first"] <= x.t_ini + 2)
    x["prior"] = x["first"] < x.pub_year
    g = x.groupby(["aid", "pid"])
    nov = pd.DataFrame({"nov_all": g.in_win.mean(), "n_terms": g.size()})
    xp = x[x.prior]; nov["nov_prior"] = xp.groupby(["aid", "pid"]).in_win.mean()
    nov["n_prior"] = xp.groupby(["aid", "pid"]).size()
    nd = nd.merge(nov.reset_index(), on=["aid", "pid"], how="left")
    has_hist = nd.n_hist >= 3
    nd.loc[~has_hist, ["nov_all", "nov_prior"]] = np.nan
    nd["timing"] = -(nd.pub_year - nd.t_ini - 1).abs()
    S = nd.set_index(["aid", "pid"])[["nov_all", "nov_prior", "timing"]]
    log("idea 1 done")

    # ---------------- idea 4: neighbours inside the deduplicated project ----------------
    pp = o.groupby(["project", "akey"]).agg(pi=("pi", "max"), aid=("aid", "first")).reset_index()
    projs_needed = set(o.set_index(["aid", "pid"]).project.reindex(pd.MultiIndex.from_frame(need)).values)
    pp = pp[pp.project.isin(projs_needed)].reset_index(drop=True)
    akeys = pd.Index(pd.unique(pd.concat([pp.akey, o.akey[o.aid.isin(set(need.aid))]])))
    ak_aid = pd.concat([pp[["akey", "aid"]], o.loc[o.aid.isin(set(need.aid)), ["akey", "aid"]]]).drop_duplicates("akey").set_index("akey").aid.reindex(akeys)
    prj = pd.Index(pp.project.unique())
    ri, ci = prj.get_indexer(pp.project), akeys.get_indexer(pp.akey)
    Wp = sp.csr_matrix((pp.pi.values, (ri, ci)), shape=(len(prj), len(akeys)))
    Wu = sp.csr_matrix((np.ones(len(pp)), (ri, ci)), shape=(len(prj), len(akeys)))
    log(f"idea 4: projects {len(prj)} | articles {len(akeys)}")
    # article representations, rows aligned to akeys
    z = np.load(f"{D}/vectors_pu_{AM}.npz", allow_pickle=True)
    vix = pd.Series(np.arange(len(z["aid"])), index=z["aid"])
    V = z["A"][vix.reindex(ak_aid.values).fillna(0).astype(int).values].astype(np.float32)
    V[vix.reindex(ak_aid.values).isna().values] = 0; del z
    tt = tm[tm.aid.isin(set(ak_aid.values))][["aid", "term"]]
    trow = pd.Series(np.arange(len(akeys)), index=ak_aid.values)
    tcode = tt.term.cat.codes.values
    Tm = sp.csr_matrix((np.ones(len(tt)), (trow[tt.aid].values, tcode)), shape=(len(akeys), len(tt.term.cat.categories)))
    Tm.data[:] = 1; Tm = sp.diags(1 / np.sqrt(np.maximum(np.asarray(Tm.sum(1)).ravel(), 1))) @ Tm
    aut = pd.read_csv(f"{D}/authors_pu_{AM}.csv.gz", dtype={"lattes": str, "author_lattes": str})
    aut["seq"] = pd.to_numeric(aut.seq, errors="coerce")
    aseq = con.execute("select lattes, seq, aid from art_seq where lattes in (select lattes from own)").fetchdf()
    aut = aut.merge(aseq, on=["lattes", "seq"]); aut = aut[aut.aid.isin(set(ak_aid.values))]
    aut["k"] = aut.citation.map(name_key).fillna(aut.name.map(name_key))
    # the owner signs every article of the own CV: the most frequent name key of the CV is the owner's
    owner_k = aut.groupby("lattes").k.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    aut = aut[(aut.author_lattes != aut.lattes) & (aut.k != aut.lattes.map(owner_k))]
    # author without a Lattes ID and without a usable name key is dropped (with pandas' string dtype a missing value
    # survives astype(str) and the concatenation as NA, which factorize codes as -1)
    aut = aut[aut.author_lattes.notna() | aut.k.notna()]
    aut["key"] = [f"id:{l}" if isinstance(l, str) and l else f"k:{k}" for l, k in zip(aut.author_lattes, aut.k)]
    aut = aut[~aut.key.isin(["k:None", "k:nan", "k:<NA>"])].drop_duplicates(["aid", "key"])
    kc, kk = pd.factorize(aut.key)
    Cm = sp.csr_matrix((np.ones(len(aut)), (trow[aut.aid].values, kc)), shape=(len(akeys), len(kk)))
    Cm = sp.diags(1 / np.sqrt(np.maximum(np.asarray(Cm.sum(1)).ravel(), 1))) @ Cm
    log("representations ready")

    q = need.copy(); q["project"] = o.set_index(["aid", "pid"]).project.reindex(pd.MultiIndex.from_frame(need)).values
    q["akey"] = article_key(q.aid).values
    pr, ar = prj.get_indexer(q.project), akeys.get_indexer(q.akey)
    w_self = np.asarray(Wp[pr, ar]).ravel(); u_self = np.asarray(Wu[pr, ar]).ravel()
    Wsum = np.asarray(Wp.sum(1)).ravel()[pr] - w_self; Usum = np.asarray(Wu.sum(1)).ravel()[pr] - u_self

    def nb(M, W, wself, wsum, dense):
        C = W @ M                                                     # projects x dim
        out = np.empty(len(q))
        for s in range(0, len(q), 500_000):
            e = slice(s, s + 500_000)
            if dense:
                Ci = np.asarray(C[pr[e]]); Xi = M[ar[e]]
                dot = np.einsum("ij,ij->i", Ci, Xi); selfdot = np.einsum("ij,ij->i", Xi, Xi)
            else:
                Ci = C[pr[e]]; Xi = M[ar[e]]
                dot = np.asarray(Ci.multiply(Xi).sum(1)).ravel(); selfdot = np.asarray(Xi.multiply(Xi).sum(1)).ravel()
            out[e] = (dot - wself[e] * selfdot) / np.where(wsum[e] > 1e-9, wsum[e], np.nan)
        return out
    q["nb_emb"] = nb(V, Wp, w_self, Wsum, True)
    q["nb_emb_unw"] = nb(V, Wu, u_self, Usum, True)
    q["nb_terms"] = nb(Tm, Wp, w_self, Wsum, False)
    q["nb_coauth"] = nb(Cm, Wp, w_self, Wsum, False)
    q.loc[np.asarray(Tm.sum(1)).ravel()[ar] == 0, "nb_terms"] = np.nan     # article without a term
    q.loc[np.asarray(Cm.sum(1)).ravel()[ar] == 0, "nb_coauth"] = np.nan    # article without a coauthor
    S = S.join(q.set_index(["aid", "pid"])[["nb_emb", "nb_emb_unw", "nb_terms", "nb_coauth"]])
    log("idea 4 done")

    # ---------------- AUC on the triplets ----------------
    SIG = ["nov_all", "nov_prior", "timing", "nb_emb", "nb_emb_unw", "nb_terms", "nb_coauth"]
    P_ = S.reindex(pd.MultiIndex.from_arrays([T.aid, T.pid_p])).reset_index(drop=True)
    N_ = S.reindex(pd.MultiIndex.from_arrays([T.aid, T.pid_n])).reset_index(drop=True)
    rng = np.random.default_rng(cfg.SEED); rows = []
    T["same_start"] = T.pid_p.map(pj).values == T.pid_n.map(pj).values
    for lab in ("decl", "suc_hp"):
        for sub in ("all", "hard", "hard_pi"):
            m = (T.label == lab) & (T[sub] if sub != "all" else True)
            r = dict(label=lab, subset=sub, triplets=int(m.sum()), share_same_start=T.same_start[m].mean(),
                     auc_pi=(np.sign(T.pi_p - T.pi_n)[m] * 0.5 + 0.5).mean())
            for sgl in SIG:
                d = (P_[sgl] - N_[sgl])[m]; ok = d.notna()
                v = (np.sign(d[ok]) * 0.5 + 0.5).values; lat = T.lattes[m][ok].values
                r[f"{sgl}_defined"] = ok.mean(); r[f"{sgl}_auc"] = v.mean() if len(v) else np.nan
                if len(v) and a.B:
                    ul, inv = np.unique(lat, return_inverse=True); Sv = np.bincount(inv, v, len(ul)); Cn = np.bincount(inv, minlength=len(ul)); bs = []
                    for _ in range(a.B):
                        w = np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul)); bs.append((w @ Sv) / max(w @ Cn, 1))
                    r[f"{sgl}_lo"], r[f"{sgl}_hi"] = np.quantile(bs, [.025, .975])
            rows.append(r)
    res = pd.DataFrame(rows).set_index(["label", "subset"])
    show("auc_triplets", res.T)

    # ---------------- idea 1: paired premise inside copies with a declaration ----------------
    h1 = o[mix].join(S[["nov_all", "nov_prior"]], on=["aid", "pid"])
    rowsP = []
    for sgl in ("nov_all", "nov_prior"):
        gg = h1.dropna(subset=[sgl]).groupby(["pid", "decl"])[sgl].mean().unstack()
        gg = gg.dropna()
        dlt = gg[True] - gg[False]
        rowsP.append(dict(signal=sgl, copies=len(dlt), mean_declared=gg[True].mean(), mean_undeclared=gg[False].mean(),
                          mean_diff=dlt.mean(), share_copies_diff_pos=(dlt > 0).mean(), share_copies_diff_neg=(dlt < 0).mean()))
    show("novelty_paired_in_copy", pd.DataFrame(rowsP).set_index("signal"))
    cov = pd.Series(dict(articles=len(arts), articles_with_term=tm.aid.nunique() / len(arts),
                         pairs_with_history=has_hist.mean(), terms_per_article_median=tm.groupby("aid").size().median()))
    show("coverage", cov.to_frame("value"))
    log("done")


if __name__ == "__main__":
    main()
