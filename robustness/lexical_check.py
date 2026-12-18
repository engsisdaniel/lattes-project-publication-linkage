"""Premise test of sparse (lexical) evidence, before any model (Daniel, 2026-12-18). Idea: a rare word shared by the title
of article i and the text of project j (Lattes, CNPq, a dataset, an acronym) links them even when the meaning differs, which
dense retrieval misses. Reads no declaration: declarations and Sucupira only label the evaluation (same triplets as
premise_check: j+ positive, j- the non-positive candidate with the highest CSLS; hard = CSLS(j+) < CSLS(j-)).

Tokens: lower case, accents stripped, words of >= 3 letters (acronyms included), Portuguese and English stop words dropped.
Project text = name + description. idf over the project texts of the development sample.
  bm25        BM25 (k1 = 1.2, b = 0.75) of the title as query against the project text
  idf_cover   share of the title's idf mass found in the project text
  name_cover  the same against the project name only
  max_idf     idf of the rarest shared word
  local       relative version (D2 spirit, as CSLS): sum over shared words w of idf(w) * log((n_i + 1) / (m_iw + 0.5)),
              n_i candidates of article i, m_iw candidates whose text has w. A word in every project of the researcher
              ("Lattes" for someone whose projects are all on the Lattes) weighs ~0; a word in a single candidate weighs most.
  local_name  the same against the project name only
AUC with a CI by bootstrap over researchers; criterion fixed before the data as in premise_check: promising if AUC >= 0.60 on
the hard positives, both for 'decl' and 'suc_hp'. Also the share of hard triplets where j+ shares a word and j- does not.

Abstracts (sample): --write-sample N draws researchers at random and keeps all their triplet articles until about N
articles, writing $DATA_DIR/pairs_lexabs.pkl (lattes, aid) for robustness/abstracts_openalex.py --aids. Then --abstracts
$DATA_DIR/abstracts_lexabs.pkl computes every signal twice on the same triplets (articles with an abstract only): title alone
and title + abstract, with the paired difference of AUC (bootstrap over researchers).

Outputs: results/lexical/*.csv. Usage: python robustness/lexical_check.py [--B 200] [--write-sample 25000 | --abstracts PKL]
"""
import argparse, time
import numpy as np, pandas as pd
import scipy.sparse as sp


def main():
    from linkage import config as cfg
    from sklearn.feature_extraction.text import CountVectorizer
    ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=200); ap.add_argument("--pi", default="pi_ksucX_raw")
    ap.add_argument("--write-sample", type=int, default=0); ap.add_argument("--abstracts", default="")
    a = ap.parse_args()
    D = cfg.D; AM = cfg.label(); R = cfg.results("lexical")
    t0 = time.time()
    def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    def show(name, df): df.to_csv(f"{R}/{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)

    o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "lattes", "declared", a.pi]].rename(columns={a.pi: "pi"})
    assert not (set(o.lattes) & cfg.test_ids()), "sample contains a test CV"
    f = pd.read_pickle(f"{D}/feat_pu_{AM}.pkl")[["aid", "pid", "csls3"]]
    o = o.merge(f, on=["aid", "pid"]); del f
    su = pd.read_pickle(f"{D}/sucupira/pairs_main.pkl"); su = su[su.suc_main & su.band.eq("1-5")][["aid", "pid"]].drop_duplicates()
    o = o.merge(su.assign(suc_hp=True), on=["aid", "pid"], how="left"); o["suc_hp"] = o.suc_hp.fillna(False).astype(bool)
    o["decl"] = o.declared.astype(bool)
    o["ncand"] = o.groupby("aid").aid.transform("size")
    T = []
    for lab in ("decl", "suc_hp"):
        q = o[(o.ncand >= 2) & o.aid.isin(set(o.aid[o[lab]]))]
        neg = q[~q[lab]].sort_values(["aid", "csls3"], ascending=[True, False]).drop_duplicates("aid")
        t = q[q[lab]][["aid", "lattes", "pid", "csls3", "pi"]].merge(neg[["aid", "pid", "csls3", "pi"]], on="aid", suffixes=("_p", "_n"))
        t["label"] = lab; t["hard"] = t.csls3_p < t.csls3_n; t["hard_pi"] = t.hard & (t.pi_p < t.pi_n)
        T.append(t)
    T = pd.concat(T, ignore_index=True)
    log(f"triplets: {T.groupby('label').size().to_dict()} | hard: {T[T.hard].groupby('label').size().to_dict()}")
    if a.write_sample:
        lat = T.lattes.drop_duplicates().sample(frac=1, random_state=cfg.SEED)
        na = T.drop_duplicates("aid").groupby("lattes").size().reindex(lat)
        keep = set(na.index[na.cumsum() <= a.write_sample])
        smp = T[T.lattes.isin(keep)][["lattes", "aid"]].drop_duplicates("aid")
        smp.to_pickle(f"{D}/pairs_lexabs.pkl")
        log(f"sample written: {smp.lattes.nunique()} researchers, {len(smp)} articles -> {D}/pairs_lexabs.pkl"); return
    ABS = None
    if a.abstracts:
        ab = pd.read_pickle(a.abstracts); ab = ab[ab.abstract.fillna("").str.len() > 50].drop_duplicates("aid")
        smp = pd.read_pickle(f"{D}/pairs_lexabs.pkl")
        cov = pd.Series(dict(sample_articles=len(smp), with_abstract=smp.aid.isin(set(ab.aid)).mean()))
        show("abstract_coverage", cov.to_frame("value"))
        T = T[T.aid.isin(set(ab.aid))].reset_index(drop=True); ABS = ab.set_index("aid").abstract
        log(f"triplets with an abstract: {T.groupby('label').size().to_dict()} | hard: {T[T.hard].groupby('label').size().to_dict()}")
    # every candidate of the triplet articles (the local idf needs the whole candidate set)
    C = o.loc[o.aid.isin(set(T.aid)), ["aid", "pid", "ncand"]].reset_index(drop=True)
    log(f"candidate pairs of the triplet articles: {len(C)}")

    con = cfg.duckdb_con()
    projs = con.execute("select pid, coalesce(name, '') name, coalesce(description, '') description from dev_proj").fetchdf()
    con.register("ta", pd.DataFrame({"aid": C.aid.unique()}))
    arts = con.execute("select aid, coalesce(title, '') title from dev_art where aid in (select aid from ta)").fetchdf().drop_duplicates("aid")
    STOP = """a o as os um uma uns umas de do da dos das em no na nos nas por para pelo pela pelos pelas com sem sob
    sobre entre e ou que se seu sua seus suas ao aos este esta estes estas esse essa isso isto como mais menos sua seu
    the of and in on for to with from by an at as is are be this that its their into between using under""".split()
    cv = CountVectorizer(strip_accents="unicode", lowercase=True, token_pattern=r"(?u)\b[^\W\d_]{3,}\b", stop_words=STOP,
                         min_df=2, dtype=np.float32)
    PT = cv.fit_transform(projs.name + " " + projs.description).tocsr()
    PN = cv.transform(projs.name).tocsr(); PN.data[:] = 1
    df = np.bincount(PT.indices, minlength=PT.shape[1]); N = PT.shape[0]
    idf = np.log((N - df + 0.5) / (df + 0.5) + 1).astype(np.float32)
    log(f"vocabulary {len(idf)} | projects {N} | articles {len(arts)}")
    # BM25 weights of the project text
    dl = np.asarray(PT.sum(1)).ravel(); k1, b = 1.2, 0.75
    B = PT.tocoo(); den = B.data + k1 * (1 - b + b * dl[B.row] / dl.mean())
    PB = sp.csr_matrix((idf[B.col] * B.data * (k1 + 1) / den, (B.row, B.col)), shape=PT.shape)
    PBin = PT.copy(); PBin.data[:] = 1
    pix = pd.Series(np.arange(N), index=projs.pid); aix = pd.Series(np.arange(len(arts)), index=arts.aid)
    ia, ip = aix.reindex(C.aid).values, pix.reindex(C.pid).values
    ok = ~(np.isnan(ia) | np.isnan(ip)); C = C[ok].reset_index(drop=True); ia, ip = ia[ok].astype(int), ip[ok].astype(int)
    Iw = sp.diags(idf)

    def signals(texts):
      AT = cv.transform(texts).tocsr(); AT.data[:] = 1
      tmass = np.asarray((AT @ Iw).sum(1)).ravel()
      # article x vocab counts of candidates containing w, for the local idf
      art_codes, art_u = pd.factorize(C.aid)
      out = {k: np.zeros(len(C), np.float32) for k in ("bm25", "idf_cover", "name_cover", "max_idf", "local", "local_name", "n_shared")}
      blocks = range(0, len(C), 1_000_000)
      M = sp.csr_matrix((len(art_u), PT.shape[1]), dtype=np.float32); MN = M.copy()
      for s in blocks:
          e = slice(s, s + 1_000_000); A_ = AT[ia[e]]
          G = sp.csr_matrix((np.ones(len(art_codes[e])), (art_codes[e], np.arange(len(art_codes[e])))), shape=(len(art_u), len(art_codes[e])))
          M = M + G @ A_.multiply(PBin[ip[e]]).tocsr(); MN = MN + G @ A_.multiply(PN[ip[e]]).tocsr()
      M, MN = M.tocsr(), MN.tocsr()
      log("candidate counts per word ready")
      nc = C.ncand.values.astype(np.float32)
      for s in blocks:
          e = slice(s, s + 1_000_000); A_ = AT[ia[e]]
          Sh = A_.multiply(PBin[ip[e]]).tocsr(); ShN = A_.multiply(PN[ip[e]]).tocsr()
          out["bm25"][e] = np.asarray(A_.multiply(PB[ip[e]]).sum(1)).ravel()
          m = np.maximum(tmass[ia[e]], 1e-9)
          out["idf_cover"][e] = np.asarray((Sh @ Iw).sum(1)).ravel() / m
          out["name_cover"][e] = np.asarray((ShN @ Iw).sum(1)).ravel() / m
          out["max_idf"][e] = (Sh @ Iw).max(1).toarray().ravel()
          out["n_shared"][e] = np.diff(Sh.indptr)
          for key, X, MM in (("local", Sh, M), ("local_name", ShN, MN)):
              X = X.tocoo(); ac = art_codes[e][X.row]
              mw = np.asarray(MM[ac, X.col]).ravel()
              v = idf[X.col] * np.log((nc[e][X.row] + 1) / (mw + 0.5))
              out[key][e] = np.bincount(X.row, v, X.shape[0])
          log(f"  {min(s + 1_000_000, len(C))}/{len(C)}")
      no_tok = tmass[ia] == 0
      S = pd.DataFrame(out); S["aid"], S["pid"] = C.aid.values, C.pid.values
      for k in ("bm25", "idf_cover", "name_cover", "max_idf", "local", "local_name"): S.loc[no_tok, k] = np.nan
      S = S.set_index(["aid", "pid"])
      return S


    SIG = ["bm25", "idf_cover", "name_cover", "max_idf", "local", "local_name"]

    def boot(v, lat, rng):
        ul, inv = np.unique(lat, return_inverse=True); Sv = np.bincount(inv, v, len(ul)); Cn = np.bincount(inv, minlength=len(ul)); bs = []
        for _ in range(a.B):
            w = np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul)); bs.append((w @ Sv) / max(w @ Cn, 1))
        return np.quantile(bs, [.025, .975])

    def table(S, name):
        P_ = S.reindex(pd.MultiIndex.from_arrays([T.aid, T.pid_p])).reset_index(drop=True)
        N_ = S.reindex(pd.MultiIndex.from_arrays([T.aid, T.pid_n])).reset_index(drop=True)
        rng = np.random.default_rng(cfg.SEED); rows = []; V = {}
        for lab in ("decl", "suc_hp"):
            for sub in ("all", "hard", "hard_pi"):
                m = ((T.label == lab) & (T[sub] if sub != "all" else True)).values
                r = dict(label=lab, subset=sub, triplets=int(m.sum()),
                         share_pos_shares_word=(P_.n_shared[m] > 0).mean(),
                         share_pos_only_shares=((P_.n_shared[m] > 0) & (N_.n_shared[m] == 0)).mean(),
                         share_neg_only_shares=((P_.n_shared[m] == 0) & (N_.n_shared[m] > 0)).mean())
                for sgl in SIG:
                    d = (P_[sgl] - N_[sgl]).values; v = np.sign(d) * 0.5 + 0.5    # NaN where undefined
                    V[(lab, sub, sgl)] = (v, m)
                    okd = m & ~np.isnan(v); r[f"{sgl}_defined"] = okd.sum() / max(m.sum(), 1)
                    r[f"{sgl}_auc"] = v[okd].mean() if okd.any() else np.nan
                    if okd.any() and a.B: r[f"{sgl}_lo"], r[f"{sgl}_hi"] = boot(v[okd], T.lattes.values[okd], rng)
                    dd = d[okd]; r[f"{sgl}_share_tie"] = (dd == 0).mean() if len(dd) else np.nan; nz = dd[dd != 0]
                    r[f"{sgl}_auc_untied"] = (nz > 0).mean() if len(nz) else np.nan
                rows.append(r)
        show(name, pd.DataFrame(rows).set_index(["label", "subset"]).T)
        return V

    if ABS is None:
        table(signals(arts.title), "auc_triplets")
    else:
        texts = arts.title + " " + arts.aid.map(ABS).fillna("")
        V0 = table(signals(arts.title), "abs_auc_title_only")
        V1 = table(signals(texts), "abs_auc_title_abstract")
        rng = np.random.default_rng(cfg.SEED); rows = []
        for k, (v1, m) in V1.items():
            v0 = V0[k][0]; ok = m & ~np.isnan(v0) & ~np.isnan(v1)
            if not ok.any(): continue
            dlt = v1[ok] - v0[ok]; lo, hi = boot(dlt, T.lattes.values[ok], rng) if a.B else (np.nan, np.nan)
            rows.append(dict(label=k[0], subset=k[1], signal=k[2], triplets=int(ok.sum()), auc_title=v0[ok].mean(),
                             auc_title_abstract=v1[ok].mean(), diff=dlt.mean(), lo=lo, hi=hi))
        show("abs_auc_diff", pd.DataFrame(rows).set_index(["label", "subset", "signal"]))
    log("done")

if __name__ == "__main__":
    main()
