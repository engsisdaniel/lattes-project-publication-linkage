"""text_ranking: ranks the candidate projects of each query and computes the per-query metrics.

Rankings:
  random    random order within the window (exact value, no simulation)
  temporal  -|t_pub - t_start - L|, L = median lag of the declared pairs (dev)
  cos       raw cos(v_i, v_j), article-project
  cos+temporal  sum of the percentile ranks of cos and temporal (no fitting)
  csls<K>   2cos(v_i,v_j) - r_T^K(i) - r_S^K(j), neighbourhoods restricted to the author (K = 1, 3, 5, 10)
(The residual Δij against the author's baseline output, tested in the pilot, was dropped: D2 revised to CSLS + cos.)
Representation: --repr tfidf (default) or --repr emb (sentence-transformers, model in --model).
--sample N restricts to N researchers drawn by hash (fixed seed).

Sample selected by declaration (only researchers and articles with a declaration): it serves for ranking, never for c_g.
Outputs in $DATA_DIR: queries_<repr>[_sN].pkl (one row per query and ranking), pairs_<repr>[_sN].pkl
"""
from linkage import config as cfg
import argparse, hashlib, os, re, time
import duckdb, numpy as np, pandas as pd
from scipy import sparse

ap = argparse.ArgumentParser()
ap.add_argument("--repr", default="tfidf")
ap.add_argument("--sample", type=int, default=0)
ap.add_argument("--abstracts", action="store_true", help="article text = title + OpenAlex abstract, when available")
ap.add_argument("--model", default=cfg.TEXT_MODEL)
ap.add_argument("--tag", default="emb", help="encoder label in the file names (emb = MiniLM)")
ap.add_argument("--maxlen", type=int, default=0, help="maximum encoder tokens (0 = model default)")
ap.add_argument("--prefix", default="", help='text prefix, e.g. "query: " for e5')
args = ap.parse_args()
D = cfg.D
SEED = cfg.SPLIT_SEED
con = cfg.duckdb_con()
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

NORM = "trim(regexp_replace(lower(strip_accents({c})), '[^a-z0-9]+', ' ', 'g'))"
pairs = con.execute(f"""
select pr.aid, pr.lattes, pr.pid, pr.declared, q.pub_year, q.language, p.t_start, p.t_end_imp, p.end_imputed, p.desc_len,
       p.owner_is_lead, length(a.tnorm) >= 30 and strpos({NORM.format(c="p.name || ' ' || p.description")}, lower(a.tnorm)) > 0 as title_in_project
from pairs pr join queries q using(aid) join dev_proj p using(pid) join dev_art a using(aid)
where pr.aid in (select aid from pairs group by aid having bool_or(declared))
""").fetchdf()
if args.sample:
    own = pd.Series(pairs.lattes.unique())
    # the literal ":amostra:" is kept from the pilot so that the drawn researchers stay the same
    h = own.map(lambda x: int(hashlib.sha256(f"{SEED}:amostra:{x}".encode()).hexdigest()[:15], 16))
    pairs = pairs[pairs.lattes.isin(set(own[h.rank(method="first") <= args.sample]))]
owners = np.sort(pairs.lattes.unique())
log("pairs", len(pairs), "queries", pairs.aid.nunique(), "researchers", len(owners))

con.register("own", pd.DataFrame({"lattes": owners}))
arts = con.execute("select aid, lattes, title from dev_art where lattes in (select lattes from own) order by lattes, aid").fetchdf()
projs = con.execute("""select pid, lattes, coalesce(name,'') || '. ' || coalesce(description,'') as text from dev_proj
                       where pid in (select distinct pid from pairs) order by lattes, pid""").fetchdf()
projs = projs[projs.pid.isin(set(pairs.pid))].reset_index(drop=True)
projs["text"] = projs.text.fillna(""); arts["title"] = arts.title.fillna("")
arts["has_abstract"] = False
if args.abstracts:
    assert args.repr == "emb" and args.sample, "--abstracts only with --repr emb and --sample"
    rz = pd.read_pickle(f"{D}/abstracts_emb_s{args.sample}.pkl")[["aid", "abstract"]]   # abstracts do not depend on the encoder
    rz["abstract"] = rz.abstract.fillna("")
    arts = arts.merge(rz, on="aid", how="left"); arts["abstract"] = arts.abstract.fillna("")
    arts["has_abstract"] = arts.abstract.str.len() > 50
    log("articles with an abstract:", round(arts.has_abstract.mean(), 3))
# Language of the project text, by counting function words (heuristic)
_PT = set("de da do das dos que para com uma não nas nos pela pelo como entre sobre".split())
_EN = set("the of and to with for this that from are which these".split())
def _language(t):
    w = re.findall(r"[a-zà-ú]+", t.lower()); pt = sum(x in _PT for x in w); en = sum(x in _EN for x in w)
    return "PT" if pt > en else ("EN" if en > pt else "?")
projs["proj_language"] = projs.text.map(_language)
pairs["proj_language"] = pairs.pid.map(projs.set_index("pid").proj_language)
log("articles (baseline output)", len(arts), "projects", len(projs))

# ---------------- representation ----------------
if args.repr == "tfidf":
    from sklearn.feature_extraction.text import TfidfVectorizer
    STOP = """a o as os um uma uns umas de do da dos das em no na nos nas por para pelo pela pelos pelas com sem sob
    sobre entre e ou que se seu sua seus suas ao aos à às este esta estes estas esse essa isso isto como mais menos
    the of and in on for to with from by an at as is are be this that its their into between using under""".split()
    vec = TfidfVectorizer(strip_accents="unicode", lowercase=True, token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
                          stop_words=STOP, min_df=3, max_df=0.3, sublinear_tf=True, dtype=np.float32)
    # Fit on development only (these texts are all from development)
    vec.fit(pd.concat([arts.title, projs.text]))
    A = vec.transform(arts.title).tocsr(); P = vec.transform(projs.text).tocsr()
else:
    # Cached vectors: encoding is the long step. The label (--tag) separates the encoders.
    T, sm = args.tag, (f"_s{args.sample}" if args.sample else "")
    cache, cache_abs = f"{D}/vectors_{T}{sm}.npz", f"{D}/vectors_{T}res{sm}.npz"
    PRE = args.prefix   # e5: "query: " on both sides (symmetric task)
    NCH = 1500 if T == "emb" else 4000   # characters of abstract and description passed to the encoder
    _m = {}
    def model():
        if "m" not in _m:
            from sentence_transformers import SentenceTransformer
            _m["m"] = SentenceTransformer(args.model, device=cfg.device())
            if args.maxlen: _m["m"].max_seq_length = args.maxlen
            log("encoder", args.model, "max tokens", _m["m"].max_seq_length)
        return _m["m"]
    def read(fname):
        z = np.load(fname, allow_pickle=True)
        assert (z["aid"] == arts.aid.values).all() and (z["pid"] == projs.pid.values).all(), "cache out of alignment"
        log("vectors read from cache", fname); return z["A"], z["P"]
    if os.path.exists(cache):
        A, P = read(cache)
    else:
        A = model().encode((PRE + arts.title).tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=True)
        log("titles encoded")
        P = model().encode((PRE + projs.text.str.slice(0, 2000 if T == "emb" else NCH)).tolist(), batch_size=32,
                           normalize_embeddings=True, show_progress_bar=True)
        np.savez(cache, A=A, P=P, aid=arts.aid.values, pid=projs.pid.values); log("projects encoded")
    if args.abstracts:
        if os.path.exists(cache_abs):
            A, P = read(cache_abs)
        else:
            # Reuses projects and titles; re-encodes only the articles with an abstract
            A = A.copy()
            if T == "emb": model().max_seq_length = 256   # title + start of the abstract (run of 2026-12-11)
            ix = np.flatnonzero(arts.has_abstract.values)
            txt = (PRE + arts.title.values[ix] + ". " + arts.abstract.str.slice(0, NCH).values[ix]).tolist()
            log(f"encoding {len(ix)} articles with an abstract (long)")
            A[ix] = model().encode(txt, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
            np.savez(cache_abs, A=A, P=P, aid=arts.aid.values, pid=projs.pid.values); log("articles with an abstract encoded")
    A = sparse.csr_matrix(A); P = sparse.csr_matrix(P)
log("vectors", A.shape, P.shape)
a_empty = np.asarray((A.multiply(A)).sum(1)).ravel() < 1e-9

# ---------------- similarities per researcher ----------------
a_pos = pd.Series(np.arange(len(arts)), index=arts.aid)
p_pos = pd.Series(np.arange(len(projs)), index=projs.pid)
a_rng = arts.groupby("lattes").indices; p_rng = projs.groupby("lattes").indices
pairs = pairs.sort_values(["lattes", "aid", "pid"]).reset_index(drop=True)
KS = (1, 3, 5, 10)   # CSLS neighbourhoods
out = {k: np.zeros(len(pairs), np.float32) for k in ["cos"] + [f"rS{K}" for K in KS]}
for own_, grp in pairs.groupby("lattes").indices.items():
    ai, pj = a_rng[own_], p_rng[own_]
    Ak, Pk = A[ai], P[pj]
    M = (Pk @ Ak.T).toarray()                       # projects x articles
    nz = ~a_empty[ai]; n_nz = nz.sum()
    lp = {a: n for n, a in enumerate(arts.aid.values[ai])}; lj = {p: n for n, p in enumerate(projs.pid.values[pj])}
    g = pairs.iloc[grp]
    ia = np.array([lp[x] for x in g.aid]); ij = np.array([lj[x] for x in g.pid])
    c = M[ij, ia]; self_nz = nz[ia].astype(int)
    out["cos"][grp] = c
    # CSLS, project term: mean of the K largest cos(v_j, v_i') over the author's articles i' != i
    if n_nz > 0:
        Ms = -np.sort(-M[:, nz], axis=1)
        cs = np.concatenate([np.zeros((len(Ms), 1), M.dtype), np.cumsum(Ms, axis=1)], axis=1)
        for K in KS:
            ke = np.minimum(K, np.maximum(n_nz - self_nz, 1))
            inside = (self_nz == 1) & (c >= Ms[ij, ke - 1])
            top = np.where(inside, cs[ij, np.minimum(ke + 1, n_nz)] - c, cs[ij, ke])
            out[f"rS{K}"][grp] = np.where(n_nz - self_nz > 0, top / ke, 0)
for k, v in out.items(): pairs[k] = v
# CSLS, article term: mean of the K largest cos(v_i, v_j) among the query's candidates
_rk = pairs.groupby("aid").cos.rank(method="first", ascending=False)
for K in KS:
    pairs[f"rT{K}"] = pairs.cos.where(_rk <= K).groupby(pairs.aid).transform("mean")
pairs["art_empty"] = a_empty[a_pos[pairs.aid].values]
log("similarities done")
if os.environ.get("DEBUG"): pairs.to_pickle(f"{D}/debug_pairs.pkl")

# ---------------- rankings ----------------
dec = pairs[pairs.declared]
L = float(np.median(dec.pub_year - dec.t_start))
log("median lag L =", L)
S = {"random": np.zeros(len(pairs)),
     "temporal": -np.abs(pairs.pub_year - pairs.t_start - L).values,
     "cos": pairs.cos.values}
# Combination without fitting: sum of the percentile ranks (within the query) of cos and temporal
_pct = lambda v: pd.Series(v).groupby(pairs.aid.values).rank(pct=True).values
S["cos+temporal"] = _pct(S["cos"]) + _pct(S["temporal"])
# CSLS (Conneau et al., 2018) with the neighbourhood restricted to the author: 2cos - r_T(i) - r_S(j)
for K in KS:
    S[f"csls{K}"] = (2 * pairs.cos - pairs[f"rT{K}"] - pairs[f"rS{K}"]).values


def metrics(score):
    """Exact metrics under random tie-breaking: marginal recall@k and E[1/rank] of the first declared."""
    df = pd.DataFrame({"aid": pairs.aid.values, "s": np.round(score, 6), "rel": pairs.declared.values})
    gr = df.groupby("aid")["s"]
    lo = gr.rank(method="min", ascending=False).values      # G + 1
    hi = gr.rank(method="max", ascending=False).values      # G + T + 1
    df["lo"], df["w"] = lo, hi - lo + 1
    r = {}
    rel = df[df.rel]
    for k in (1, 3, 5):
        p = np.clip((k - (rel.lo - 1)) / rel.w, 0, 1)
        r[f"rec@{k}"] = p.groupby(rel.aid).mean()
    # MRR: the declared with the highest score; ties with undeclared and with other declared
    best = rel.groupby("aid").s.max().rename("sb")
    d2 = df.join(best, on="aid")
    agg = d2.assign(gt=d2.s > d2.sb, tn=(d2.s == d2.sb) & ~d2.rel, tr=(d2.s == d2.sb) & d2.rel).groupby("aid")[["gt", "tn", "tr"]].sum()
    rr = np.empty(len(agg))
    for n, (g_, t_, m_) in enumerate(agg.values):
        if t_ == 0: rr[n] = 1 / (g_ + 1); continue
        p = np.arange(1, t_ + 2)
        # P(first declared at position p among the t+m tied)
        from math import comb
        pr_ = np.array([comb(t_ + m_ - q, m_ - 1) for q in p], float) / comb(t_ + m_, m_)
        rr[n] = (pr_ / (g_ + p)).sum()
    r["rr"] = pd.Series(rr, index=agg.index)
    return pd.DataFrame(r)


q = pairs.groupby("aid").agg(lattes=("lattes", "first"), pub_year=("pub_year", "first"), language=("language", "first"),
                             n_cand=("pid", "size"), n_rel=("declared", "sum"), art_empty=("art_empty", "first"))
dq = dec.groupby("aid").agg(start_decl=("t_start", "min"), desc_len_decl=("desc_len", "max"),
                            end_imputed_decl=("end_imputed", "all"), title_in_project=("title_in_project", "any"),
                            owner_is_lead_decl=("owner_is_lead", "any"), proj_language_decl=("proj_language", "first"))
q = q.join(dq)
res = []
for name, s in S.items():
    m = metrics(s); m["ranking"] = name
    res.append(q.join(m, how="inner"))
    log("ranking", name, m.mean(numeric_only=True).round(3).to_dict())
res = pd.concat(res).reset_index()
res["repr"], res["L"] = args.repr, L
os.makedirs(cfg.RES, exist_ok=True)
suf = (args.tag if args.repr == "emb" else args.repr) + ("res" if args.abstracts else "") + (f"_s{args.sample}" if args.sample else "")
res.to_pickle(f"{D}/queries_{suf}.pkl")
# Per-pair scores, for the metric pooled across researchers (where the baseline shift matters)
pd.DataFrame({"aid": pairs.aid, "lattes": pairs.lattes, "pid": pairs.pid, "declared": pairs.declared, "cos_raw": pairs.cos,
              **{c: pairs[c] for c in ["pub_year", "t_start", "t_end_imp", "end_imputed", "owner_is_lead", "desc_len", "rT3", "rS3", "rT5", "rS5"]},
              "art_language": pairs.language, "proj_language": pairs.proj_language, "has_abstract": pairs.aid.map(dict(zip(arts.aid, arts.has_abstract))),
              **{k: v.astype(np.float32) for k, v in S.items() if k != "random"}}).to_pickle(f"{D}/pairs_{suf}.pkl")
