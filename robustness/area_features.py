"""Area feature t_ij: CNPq area profile of the article title vs the project text (vocabulary 1.0, ramp reader).

Instrument: the reader of the article "O que o pesquisador diz de si e o que produz" (dicionario_cnpq.Leitor, vocabulary
1.0 frozen by sha256; ~120 thousand expressions labelled by LLM, never checked by a human). Folder given by AREA_READER_DIR
(default ./area_reader at the repository root; it is not versioned). The reader is Portuguese-only and does not translate:
English titles match only what coincides with the vocabulary, so coverage is reported by language.

Profile mu_j of the project (name + description, read as two texts): membership 0-1 in the 82 CNPq areas plus the 9 broad
areas ("GA:"), by the ramp. The title is scored against it as in the study (explanatory note of 2026-12-15, §5):
t_ij = mean over the title's counting terms of the mean membership that the term's areas have in mu_j (in [0, 1]); a term
of two areas splits its point, as in the votes. The cosine between the two ramp profiles is kept as t_cos (robustness only). Absolute t does not enter the model (D2):
the feature is the symmetric relative version, as in the text CSLS,
  t_rel = 2 t_ij - r_T(i, -j) - r_S(j, -i)      (means of the 3 largest t of the article with its other candidates, and of
                                                 the project with the author's other articles; neither contains the pair)
and t_missing = 1 when the article or the project has no area (then t = t_rel = 0). The researcher's own area profile
would be the same for every candidate of the article: if ever used, it goes to Z (stratum), never to x.

Ceiling (before any model): coverage; among articles with >= 2 candidates, the share whose candidates are all equal in t
(the feature cannot separate them) or share the same top area; for the declared articles, the rank of the declared
project by t_rel alone (MRR) against the random order.

Outputs: $DATA_DIR/feat_area_pu_<A>.pkl (aid, pid, t, t_rel, t_missing, art_missing, proj_missing),
         $DATA_DIR/areas_pu_<A>.npz (profiles, cache), $RESULTS_DIR/areas/*.csv
Usage: python robustness/area_features.py [N] [--workers 4]
Used by robustness/project_view.py --ablation (variants with t) and by the ranking table there.
"""
from linkage import config as cfg
import argparse, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.special import digamma
from linkage.team import csls_neighbourhoods, pair_cos
from linkage import areas


def main():

    ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.SAMPLE)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--chunk", type=int, default=2000)
    a = ap.parse_args(); N = a.N; AM = cfg.label(N); D = cfg.D
    READER = os.environ.get("AREA_READER_DIR", "").strip() or str(cfg.ROOT / "area_reader")
    R = cfg.results("areas")
    t0 = time.time()
    def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
    if not os.path.exists(f"{READER}/dicionario_cnpq.py"):
        raise SystemExit(f"area reader not found in {READER} (set AREA_READER_DIR or copy the folder to ./area_reader)")
    def profiles(texts, codes):
        chunks = [texts[i:i + a.chunk] for i in range(0, len(texts), a.chunk)]
        ix = {c: k for k, c in enumerate(codes)}
        M = np.zeros((len(texts), len(codes)), np.float32); W = np.zeros_like(M); r = 0
        with Pool(a.workers, initializer=areas.init, initargs=(READER,)) as pool:
            for n, res in enumerate(pool.imap(areas.profile, chunks)):
                for w, d in res:
                    for c, v in d.items(): M[r, ix[c]] = v
                    for c, v in w.items(): W[r, ix[c]] = v
                    r += 1
                if n % 200 == 0: log(f"  {r}/{len(texts)}")
        return W, M


    p = pd.read_pickle(f"{D}/pairs_pu_{AM}.pkl")[["aid", "pid", "lattes", "declared"]].sort_values(["lattes", "aid", "pid"]).reset_index(drop=True)
    con = cfg.duckdb_con()
    con.register("own", pd.DataFrame({"lattes": p.lattes.unique()}))
    arts = con.execute("select aid, lattes, coalesce(title, '') title, language from dev_art where lattes in (select lattes from own) order by lattes, aid").fetchdf()
    projs = con.execute("""select pid, lattes, coalesce(name, '') name, coalesce(description, '') description from dev_proj
                           where lattes in (select lattes from own) order by lattes, pid""").fetchdf()
    projs = projs[projs.pid.isin(set(p.pid))].reset_index(drop=True)
    log(f"articles {len(arts)} | projects {len(projs)} | pairs {len(p)} | reader {READER}")

    codes = [l.split(";")[0] for l in open(f"{READER}/dados/areas.csv", encoding="utf-8").read().splitlines()[1:]]
    codes += sorted({"GA:" + l.split(";")[1] for l in open(f"{READER}/dados/areas.csv", encoding="utf-8").read().splitlines()[1:]})
    cache = f"{D}/areas_pu_{AM}.npz"
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        assert (z["aid"] == arts.aid.values).all() and (z["pid"] == projs.pid.values).all(), "cache misaligned: delete it"
        WA, MA, MP = z["WA"], z["A"], z["P"]; log("profiles read from the cache")
    else:
        WA, MA = profiles([(t,) for t in arts.title], codes); log("article profiles done")
        _, MP = profiles(list(zip(projs.name, projs.description)), codes); log("project profiles done")
        np.savez(cache, WA=WA, A=MA, P=MP, aid=arts.aid.values, pid=projs.pid.values, codes=np.array(codes))
    na, np_ = WA.sum(1), MP.sum(1)    # article: some counting term; project: some area
    # t = fit of the title to the project profile (the study's measure, explanatory note §5): w_i . mu_j, in [0, 1]
    A, P = WA, MP

    ai = pd.Series(np.arange(len(arts)), index=arts.aid)[p.aid].values
    pj = pd.Series(np.arange(len(projs)), index=projs.pid)[p.pid].values
    p["t"] = pair_cos(A, P, ai, pj)
    nA, nP = np.linalg.norm(MA, axis=1), np.linalg.norm(MP, axis=1)   # robustness: cosine of the two ramp profiles
    p["t_cos"] = pair_cos(MA / np.where(nA > 0, nA, 1)[:, None], MP / np.where(nP > 0, nP, 1)[:, None], ai, pj)
    rT, _, rS = csls_neighbourhoods(p, A, P, arts, projs, ai, pj, col="t")
    p["art_missing"] = (na[ai] == 0).astype(np.int8); p["proj_missing"] = (np_[pj] == 0).astype(np.int8)
    p["t_missing"] = (p.art_missing | p.proj_missing).astype(np.int8)
    p["t_rel"] = np.where(p.t_missing == 1, 0.0, 2 * p.t - rT - rS).astype(np.float32)
    p[["aid", "pid", "t", "t_cos", "t_rel", "t_missing", "art_missing", "proj_missing"]].to_pickle(f"{D}/feat_area_pu_{AM}.pkl")
    log(f"saved {D}/feat_area_pu_{AM}.pkl")

    # ---------------- ceiling ----------------
    arts["has_area"] = na > 0
    lang = arts.language.fillna("").str.lower()
    arts["lang"] = np.where(lang.str.startswith("port"), "Portuguese", np.where(lang.str.startswith("ing") | lang.str.startswith("eng"), "English", "other/empty"))
    cov = arts.groupby("lang").has_area.agg(["size", "mean"]).rename(columns={"size": "articles", "mean": "with_area"})
    cov.loc["all"] = [len(arts), arts.has_area.mean()]
    cov.loc["projects"] = [len(projs), (np_ > 0).mean()]
    top_a, top_p = MA.argmax(1), MP.argmax(1)
    p["same_top"] = np.where(p.t_missing == 0, top_a[ai] == top_p[pj], False)
    p["ptop"] = np.where(p.proj_missing == 0, top_p[pj], -1)
    m2 = p[p.groupby("aid").aid.transform("size") >= 2]; g = m2.groupby("aid")
    art = pd.DataFrame({"n": g.size(), "has": g.art_missing.max().eq(0), "t_sd": g.t.std(ddof=0), "proj_cov": 1 - g.proj_missing.mean(),
                        "tops": m2[m2.ptop >= 0].groupby("aid").ptop.nunique().reindex(g.size().index).fillna(0)})
    art = art[art.has]
    ceil = pd.Series(dict(articles_ge2_candidates_with_area=len(art),
                          share_candidates_all_equal_t=(art.t_sd < 1e-6).mean(),
                          share_candidates_single_top_area=(art.tops <= 1).mean(),
                          mean_share_candidates_with_area=art.proj_cov.mean()))
    # t_rel alone on the declared articles (article side), against the random order
    d = p[p.aid.isin(set(p.aid[p.declared]))].copy()
    d["pos"] = d.groupby("aid").t_rel.rank(ascending=False, method="average")
    first = d[d.declared].groupby("aid").pos.min(); nc = d.groupby("aid").size()[first.index]
    ceil["mrr_declared_t_rel"] = (1 / first).mean()
    ceil["mrr_declared_random"] = ((digamma(nc.values + 1) + np.euler_gamma) / nc.values).mean()   # one declared: E[1/rank] = H_n / n
    cov.to_csv(f"{R}/coverage_{AM}.csv"); ceil.to_frame("value").to_csv(f"{R}/ceiling_{AM}.csv")
    pd.set_option("display.width", 200)
    print("\n=== coverage\n", cov.round(4).to_string(), "\n\n=== ceiling\n", ceil.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
