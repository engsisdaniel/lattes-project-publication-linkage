"""text_model: simple model combining features, on development only (sample of 2,000 researchers).

Label: s_ij (declared). Naive training on s, as in the first step of Elkan–Noto; it serves to rank
and to measure the contribution of each feature group, not as an estimate of P(y=1|x).
5-fold cross-validation grouped by researcher (D4): out-of-fold scores.
Metrics: MRR and recall@1 within the query; pooled AUC and AP (common threshold). CI by bootstrap over researchers.

Feature groups:
  text     cos, CSLS_3                                              [D2 revised]
  time     t_pub - t_start, t_pub - t_end, inside the window, imputed end, duration
  team     coauthors of the article who are members of the project (excluding the owner), by ID or name (surname + initial)
  role     coordinator (other than the owner) is a coauthor. "Owner is the coordinator" is left out: it is a propensity attribute (stratum g, SI-1)
  compet   log of the number of candidates of the article
Usage: python robustness/text_model.py emb_s2000
"""
from linkage import config as cfg
import os, re, sys, unicodedata
import duckdb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score

D = cfg.D
suf = sys.argv[1] if len(sys.argv) > 1 else "emb_s2000"
SEED = cfg.RANKING_SEED
p = pd.read_pickle(f"{D}/pairs_{suf}.pkl")
p = p[p.groupby("aid").aid.transform("size") >= 2].reset_index(drop=True)
COMBINE = os.environ.get("COMBINE") == "1" and "res_s" in suf
if COMBINE:
    # Title and title+abstract as separate features: the model decides the weight of the abstract
    t = pd.read_pickle(f"{D}/pairs_{suf.replace('res_s', '_s')}.pkl")[["aid", "pid", "cos", "csls3"]]
    p = p.merge(t.rename(columns={"cos": "cos_t", "csls3": "csls3_t"}), on=["aid", "pid"], validate="1:1")
    tr = p.has_abstract.fillna(False).astype(int)
    p["has_abs"] = tr; p["d_cos"] = tr * (p.cos - p.cos_t); p["d_csls3"] = tr * (p.csls3 - p.csls3_t)
print("pairs", len(p), "queries", p.aid.nunique(), "researchers", p.lattes.nunique(), flush=True)

# ---------------- names: surname + initial key ----------------
SUFFIXES = {"filho", "junior", "jr", "neto", "sobrinho", "segundo"}
PART = {"de", "da", "do", "das", "dos", "e"}


def key(name):
    if not isinstance(name, str) or not name.strip(): return None
    n = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    if "," in n:
        sur, given = n.split(",", 1)
        sur = [w for w in re.findall(r"[a-z]+", sur) if w not in PART]
        given = [w for w in re.findall(r"[a-z]+", given) if w not in PART]
        if not sur or not given: return None
        s = sur[-1] if sur[-1] not in SUFFIXES or len(sur) == 1 else sur[-2]
        return f"{s}_{given[0][0]}"
    w = [x for x in re.findall(r"[a-z]+", n) if x not in PART]
    if len(w) < 2: return None
    s = w[-1] if w[-1] not in SUFFIXES else w[-2]
    return f"{s}_{w[0][0]}"


con = cfg.duckdb_con()
own = pd.DataFrame({"lattes": p.lattes.unique()}); con.register("own", own)
cop = con.execute("select lattes, pkey, pid from copies where lattes in (select lattes from own)").fetchdf()
aseq = con.execute("select lattes, seq, aid from art_seq where lattes in (select lattes from own)").fetchdf()

base = os.environ.get("BASE_TEAMS", "emb_s2000")   # teams and authors do not depend on the text; smaller samples are contained in the 2,000 one
mem = pd.read_csv(f"{D}/members_{base}.csv.gz", dtype=str).merge(cop, on=["lattes", "pkey"])
mem["k"] = mem.name.map(key)
mem["lead"] = mem.lead == "t"
aut = pd.read_csv(f"{D}/authors_{base}.csv.gz", dtype={"lattes": str, "author_lattes": str})
aut["seq"] = pd.to_numeric(aut.seq, errors="coerce")
aut = aut.merge(aseq, on=["lattes", "seq"])
aut["k"] = aut.citation.map(key).fillna(aut.name.map(key))
# Owner key: that of their own row in the team (ID = CV); otherwise, the most frequent key among their articles
owner_k = mem[mem.mid == mem.lattes].groupby("lattes").k.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
owner_k2 = aut[aut.author_lattes.isna()].groupby("lattes").k.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
owner_k = owner_k.combine_first(owner_k2)
mem["owner"] = (mem.mid == mem.lattes) | (mem.k == mem.lattes.map(owner_k))
aut["owner"] = (aut.k == aut.lattes.map(owner_k)) | (aut.author_lattes == aut.lattes)
print("owner key found for", round(own.lattes.isin(owner_k.dropna().index).mean(), 3), "of the researchers", flush=True)

M = mem[~mem.owner].groupby("pid").agg(m_k=("k", lambda s: set(s.dropna())), m_id=("mid", lambda s: set(s.dropna())),
                                        c_k=("k", lambda s: set()), n_mem=("k", "size"))
coord = mem[~mem.owner & mem.lead].groupby("pid").agg(c_k=("k", lambda s: set(s.dropna())), c_id=("mid", lambda s: set(s.dropna())))
A = aut[~aut.owner].groupby("aid").agg(a_k=("k", lambda s: set(s.dropna())), a_id=("author_lattes", lambda s: set(s.dropna())), n_aut=("k", "size"))
q = p[["aid", "pid"]].join(M[["m_k", "m_id", "n_mem"]], on="pid").join(coord, on="pid").join(A, on="aid")
E = set()
S_ = lambda x: x if isinstance(x, set) else E
nc = [len((S_(a) & S_(m)) | (S_(ai) & S_(mi))) for a, m, ai, mi in zip(q.a_k, q.m_k, q.a_id, q.m_id)]
p["team_n"] = nc
p["team_nmem"] = q.n_mem.fillna(0).values
p["team_naut"] = q.n_aut.fillna(0).values
p["team_fmem"] = p.team_n / np.maximum(p.team_nmem, 1)
p["team_faut"] = p.team_n / np.maximum(p.team_naut, 1)
p["team_single"] = (p.team_nmem == 0).astype(int)
p["coord_author"] = [int(bool((S_(a) & S_(c)) | (S_(ai) & S_(ci))))
                     for a, c, ai, ci in zip(q.a_k, q.c_k, q.a_id, q.c_id)]
p["owner_is_lead"] = p.owner_is_lead.fillna(False).astype(int)
# Time
p["d_start"] = p.pub_year - p.t_start; p["d_end"] = p.pub_year - p.t_end_imp
p["inside"] = ((p.pub_year >= p.t_start) & (p.pub_year <= p.t_end_imp)).astype(int)
p["end_imputed"] = p.end_imputed.astype(int); p["dur"] = p.t_end_imp - p.t_start
p["log_ncand"] = np.log(p.groupby("aid").aid.transform("size"))
p["desc_empty"] = (p.desc_len.fillna(0) == 0).astype(int)
print("pairs with a coauthor-member:", round((p.team_n > 0).mean(), 3), "| among declared:", round((p.team_n[p.declared] > 0).mean(), 3), flush=True)

G = {"text": ["cos", "csls3", "desc_empty"], "time": ["d_start", "d_end", "inside", "end_imputed", "dur"],
     "team": ["team_n", "team_fmem", "team_faut", "team_single"], "role": ["coord_author"], "compet": ["log_ncand"]}
# owner_is_lead removed on 2026-12-09 (Daniel's decision): it is propensity (stratum g of SI-1), not link
if COMBINE:
    G["text"] = ["cos_t", "csls3_t", "desc_empty", "has_abs", "d_cos", "d_csls3"]; suf = suf.replace("res_s", "comb_s")
y = p.declared.values.astype(int); grp = p.lattes.values
folds = list(GroupKFold(n_splits=5).split(p, y, grp))


def oof(cols, kind="log"):
    s = np.zeros(len(p))
    for tr, te in folds:
        cat = [c for c in ("d_start", "d_end") if c in cols]
        num = [c for c in cols if c not in cat]
        Xd = p[cols].copy()
        for c in cat: Xd[c] = Xd[c].clip(-3, 10).astype(int).astype(str)
        ct = ColumnTransformer([("n", StandardScaler(), num)] + ([("c", OneHotEncoder(handle_unknown="ignore"), cat)] if cat else []))
        m = make_pipeline(ct, LogisticRegression(C=1.0, max_iter=2000))
        m.fit(Xd.iloc[tr], y[tr]); s[te] = m.decision_function(Xd.iloc[te])
    return s


own_codes = p.lattes.astype("category").cat.codes.values; n_own = own_codes.max() + 1
rng = np.random.default_rng(SEED)
WB = [np.bincount(rng.integers(0, n_own, n_own), minlength=n_own) for _ in range(200)]


def evaluate(name, s):
    df = pd.DataFrame({"aid": p.aid, "lattes": p.lattes, "s": np.round(s, 8), "rel": p.declared})
    df["rk"] = df.groupby("aid").s.rank(ascending=False, method="average")
    rel = df[df.rel]
    rr = 1 / rel.groupby("aid").rk.min(); r1 = (rel.rk <= 1).groupby(rel.aid).mean()
    qq = pd.DataFrame({"rr": rr, "r1": r1}).join(df.groupby("aid").lattes.first())
    qc = qq.lattes.map(dict(zip(p.lattes, own_codes))).values
    sums = {m: np.bincount(qc, qq[m].values, n_own) for m in ("rr", "r1")}; cnt = np.bincount(qc, minlength=n_own)
    out = dict(model=name, mrr=qq.rr.mean(), rec1=qq.r1.mean(), auc=roc_auc_score(y, s), ap=average_precision_score(y, s))
    bs = {m: [] for m in ("mrr", "rec1", "auc", "ap")}
    for n_, w in enumerate(WB):
        bs["mrr"].append((w @ sums["rr"]) / (w @ cnt)); bs["rec1"].append((w @ sums["r1"]) / (w @ cnt))
        if n_ < 100:
            ww = w[own_codes]; bs["auc"].append(roc_auc_score(y, s, sample_weight=ww)); bs["ap"].append(average_precision_score(y, s, sample_weight=ww))
    for m, v in bs.items(): out[m + "_lo"], out[m + "_hi"] = np.percentile(v, [2.5, 97.5])
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if not k.endswith(("_lo", "_hi"))}, flush=True)
    return out


R = [evaluate("ref: temporal (no fitting)", p.temporal.values), evaluate("ref: cos (no fitting)", p.cos.values),
     evaluate("ref: CSLS_3 (no fitting)", p.csls3.values)]
every = sum(G.values(), [])
sets = {"text": G["text"], "text+time": G["text"] + G["time"], "text+team": G["text"] + G["team"],
        "text+role": G["text"] + G["role"], "time+team+role (no text)": G["time"] + G["team"] + G["role"] + G["compet"],
        "all": every}
for g in G: sets[f"all but {g}"] = [c for c in every if c not in G[g]]
SC = {}   # out-of-fold scores, for paired comparisons between text versions
for name, cols in sets.items():
    s_ = oof(cols, "log"); R.append(evaluate(f"logistic: {name}", s_))
    if name in ("text", "all"): SC[f"log_{name}"] = s_
os.makedirs(cfg.RES, exist_ok=True)
pd.DataFrame(R).to_csv(f"{cfg.RES}/model_{suf}.csv", index=False)
pd.DataFrame({"aid": p.aid, "pid": p.pid, "lattes": p.lattes, "declared": p.declared, **SC}).to_pickle(f"{D}/scores_{suf}.pkl")
p[["team_n", "team_nmem", "team_naut", "coord_author", "owner_is_lead", "declared"]].groupby("declared").mean().to_csv(f"{cfg.RES}/model_{suf}_team_descriptive.csv")
