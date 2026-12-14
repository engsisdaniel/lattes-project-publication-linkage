"""suc5_k: completeness k of the owner's declaration with the Sucupira positives (plan stage 6).

Sucupira is an arbiter only, never a feature x. Positives: main matching rule and projects with up to 5 journal articles
(sucupira_hp; precision lower bound 0.85 [0.75; 0.96] by the sibling ratio, suc4_precision). Whole development set.

1. Ratio estimator per profile. In copies that declare something (h = 1), inside the window:
       P(s=1 | hp) = prec * k   ->   k in [P, P / prec_lb],  central P / ((1 + prec_lb) / 2)
   (prec assumed constant across profiles). Bootstrap over Sucupira projects for P. Profiles: period of the project
   start (the p07 default), coordinator, PQ, cohort (pu_common), publication years.
2. Three lists (owner, sibling, Sucupira hp) in the sibling universe: log-linear Poisson models on the 7 observed cells,
   with pairwise dependences; N = estimated number of true links, k_owner = (links the owner declared) / N.
   The false Sucupira positives fall in the Sucupira-only cell: it is reduced by (1 - prec) * n_suc (prec = 1 and prec_lb).
   Models: independence; owner x sibling; + owner x Sucupira; + sibling x Sucupira; all pairwise. AIC and bootstrap by project.
3. k per copy of the PU sample, by the chosen profile (as p07 does with capture-recapture), estimated only from researchers
   outside the copy's half of p08 (cross-half; with SAMPLE=0 every researcher is in a half): $DATA_DIR/k_suc_pu_<A>.pkl
   with columns pid, profile, k (central), k_lo (prec = 1), k_hi (prec = prec_lb); pipeline/p08 --k suc suc_lo suc_hi.

Outputs: results/sucupira/k_*.csv
Usage: python robustness/suc5_k.py [--prec-lb 0.85] [--profile period] [--B 500] [--max-prod 5]
"""
from linkage import config as cfg, db
import argparse, os, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--prec-lb", type=float, default=None, help="default: 'band 1-5' row of results/sucupira/prec_sibling.csv")
ap.add_argument("--profile", default="period", choices=["period", "coord", "pq", "cohort", "none"])
ap.add_argument("--B", type=int, default=500); ap.add_argument("--min-pairs", type=int, default=100)
a = ap.parse_args()
D = cfg.D; S = f"{D}/sucupira"; R = cfg.results("sucupira"); AM = cfg.label()
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def show(name, df): df.to_csv(f"{R}/k_{name}.csv", index=False); print(f"\n=== {name}\n{df.round(4).to_string(index=False)}", flush=True)
for f in ("pairs_main.pkl", "sibling_universe.pkl"):
    if not os.path.exists(f"{S}/{f}"): raise SystemExit(f"missing {S}/{f}: run robustness/suc4_precision.py")
lb = a.prec_lb
if lb is None:
    ps = pd.read_csv(f"{R}/prec_sibling.csv").set_index("subset")
    lb = float(ps.loc["band 1-5", "precision lower bound"])
lb = min(lb, 1.0); mid = (1 + lb) / 2
print(f"precision of sucupira_hp in [{lb:.3f}; 1], central {mid:.3f}", flush=True)
test = cfg.test_ids(); rng = np.random.default_rng(cfg.SEED)

# ---------------- 1. ratio estimator per profile ----------------
U = pd.read_pickle(f"{S}/pairs_main.pkl")
assert not (set(U.lattes) & test)
pq = set()
if db.TABLES["__FELLOWS__"] != "none":
    try:
        pq = set(db.copy_df("COPY (select distinct id_lattes as lattes from __FELLOWS__) TO STDOUT WITH CSV HEADER",
                            database=db.PQ_DATABASE or None, dtype={"lattes": str}).lattes) - test
    except SystemExit as e:
        print("PQ list not read:", e)
def profiles(df):
    df = df.copy(); df["t_start"] = df.t_start.astype(float); df["pub_year"] = df.pub_year.astype(float)
    df["period"] = np.where(df.t_start < 2010, "up to 2009", "2010+")
    df["coord"] = np.where(df.lead.fillna(False).astype(bool), "coordinator", "member")
    df["pq"] = np.where(df.lattes.isin(pq), "PQ", "non-PQ") if pq else "n/a"
    df["cohort"] = pd.cut(df.t_start, [0, 1999, 2009, 2019, 3000], labels=["up to 1999", "2000-09", "2010-19", "2020+"]).astype(str)
    df["pub"] = pd.cut(df.pub_year, [0, 2016, 2020, 3000], labels=["2013-16", "2017-20", "2021-24"]).astype(str)
    df["none"] = "total"
    return df
U = profiles(U)
# Halves of p08 (same draw): the Sucupira pairs of a half recalibrate / train pi of that half (p08 --ext-pos --ext-train),
# so the k applied to the copies of half o comes only from researchers outside half o (other half or outside the PU sample).
pu_ = f"{D}/pairs_pu_{AM}.pkl"
HALF = pd.Series(dtype=int)
if os.path.exists(pu_):
    owners = np.array(sorted(pd.read_pickle(pu_).lattes.unique()))
    HALF = pd.Series(np.random.default_rng(cfg.SEED).permutation(len(owners)) % 5 % 2, index=owners)
U["half"] = U.lattes.map(HALF).fillna(-1).astype(int)
HP = U[U.h & U.suc_main & (U.band == "1-5")]
print(f"Sucupira hp pairs in h=1 copies: {len(HP)} | by half (-1 = outside the PU sample): {HP.half.value_counts().to_dict()}", flush=True)
def kci(d):
    ix = d.groupby("J").indices; L = list(ix); y = d.s.values.astype(float)
    bs = [y[np.concatenate([ix[k] for k in rng.choice(L, len(L))])].mean() for _ in range(a.B)]
    return np.quantile(bs, [.025, .975])
rows = []
for st in ("none", "period", "coord", "pq", "cohort", "pub"):
    for v, d in HP.groupby(st):
        if len(d) < 20: continue
        P = d.s.mean(); lo, hi = kci(d)
        rows.append(dict(profile=st, value=v, pairs=len(d), projects=d.J.nunique(), **{"P(s|hp)": P, "P CI2.5": lo, "P CI97.5": hi,
                    "k_lo (prec=1)": P, "k central": min(P / mid, 1), "k_hi (prec=lb)": min(P / lb, 1), "k_hi CI97.5": min(hi / lb, 1)}))
K1 = pd.DataFrame(rows); show("ratio_by_profile", K1)

# ---------------- 2. three lists in the sibling universe ----------------
T = pd.read_pickle(f"{S}/sibling_universe.pkl")
T = T[(T.band == "1-5")].copy()
T["o"] = T.s.astype(int); T["b"] = T.sib_s.astype(int); T["c"] = T.suc_main.astype(int)
CELLS = [(o, b, c) for o in (0, 1) for b in (0, 1) for c in (0, 1) if (o, b, c) != (0, 0, 0)]
TERMS = {"indep": [], "o*b": [("o", "b")], "o*b + o*c": [("o", "b"), ("o", "c")], "o*b + b*c": [("o", "b"), ("b", "c")],
         "all pairwise": [("o", "b"), ("o", "c"), ("b", "c")]}
def design(terms, cells):
    X = []
    for o, b, c in cells:
        v = {"o": o, "b": b, "c": c}; X.append([1, o, b, c] + [v[x] * v[y] for x, y in terms])
    return np.array(X, float)
def poisson(X, n, it=100):
    beta = np.zeros(X.shape[1]); beta[0] = np.log(max(n.mean(), 1e-3))
    for _ in range(it):
        mu = np.exp(X @ beta); W = mu; z = X @ beta + (n - mu) / mu
        beta_new = np.linalg.lstsq(X * np.sqrt(W)[:, None], z * np.sqrt(W), rcond=None)[0]
        if np.max(np.abs(beta_new - beta)) < 1e-9: beta = beta_new; break
        beta = beta_new
    mu = np.exp(X @ beta); ll = (n * np.log(np.maximum(mu, 1e-300)) - mu).sum()
    return beta, ll
def fit_k(d, terms, prec):
    n = np.array([((d.o == o) & (d.b == b) & (d.c == c)).sum() for o, b, c in CELLS], float)
    n_c = n[[i for i, (o, b, c) in enumerate(CELLS) if c == 1]].sum()
    i001 = CELLS.index((0, 0, 1)); n[i001] = max(n[i001] - (1 - prec) * n_c, 0.0)
    X = design(terms, CELLS)
    if X.shape[1] > len(CELLS): return np.nan, np.nan, np.nan
    beta, ll = poisson(X, n)
    n000 = np.exp(beta[0]); N = n.sum() + n000
    if not np.isfinite(N) or N > 20 * n.sum(): return np.nan, np.nan, np.nan   # boundary (empty cell in a saturated model)
    n_o = n[[i for i, (o, b, c) in enumerate(CELLS) if o == 1]].sum()
    return n_o / N, N, 2 * X.shape[1] - 2 * ll
rows = []
for prec in (1.0, lb):
    for name, terms in TERMS.items():
        k, N, aic = fit_k(T, terms, prec)
        ix = T.groupby("J").indices; L = list(ix); bs = []
        for _ in range(a.B // 2):
            bs.append(fit_k(T.iloc[np.concatenate([ix[j] for j in rng.choice(L, len(L))])], terms, prec)[0])
        rows.append(dict(prec=round(prec, 3), model=name, k_owner=k, CI2_5=np.nanquantile(bs, .025), CI97_5=np.nanquantile(bs, .975),
                         N_true=N, AIC=aic, pairs=len(T), projects=T.J.nunique()))
show("three_lists", pd.DataFrame(rows))
show("three_lists_cells", T.groupby(["o", "b", "c"]).size().rename("pairs").reset_index())

# ---------------- 3. k per PU copy ----------------
pu = f"{D}/pairs_pu_{AM}.pkl"
if not os.path.exists(pu):
    print(f"\n(no {pu}: run pipeline/p03_sample.py to write k_suc_pu_{AM}.pkl)")
else:
    P = pd.read_pickle(pu); cop = P.groupby("pid").agg(lattes=("lattes", "first"), t_start=("t_start", "first"),
                                                       lead=("owner_is_lead", "first")).reset_index()
    cop["pub_year"] = np.nan; cop = profiles(cop); cop["half"] = cop.lattes.map(HALF).fillna(-1).astype(int)
    out = pd.DataFrame({"pid": cop.pid, "profile": cop[a.profile].values, "half": cop.half.values})
    rep = []
    for o in sorted(out.half.unique()):
        src_ = HP[HP.half != o]                       # never the copy's own half
        Pg = src_.s.mean(); Pp = src_.groupby(a.profile).s.agg(["mean", "size"]); Pp = Pp[Pp["size"] >= a.min_pairs]["mean"]
        m = out.half == o; Pv = out.loc[m, "profile"].map(Pp).fillna(Pg)
        out.loc[m, "k"] = (Pv / mid).clip(0.05, 1.0); out.loc[m, "k_lo"] = Pv.clip(0.05, 1.0); out.loc[m, "k_hi"] = (Pv / lb).clip(0.05, 1.0)
        rep.append({"copies of half": o, "k estimated from pairs": len(src_), **{f"k {v}": round(min(Pp.get(v, Pg) / mid, 1), 3) for v in sorted(out.profile.unique())}})
    print("\nk per PU copy, cross-half:\n" + pd.DataFrame(rep).to_string(index=False))
    out = out.drop(columns="half")
    out.to_pickle(f"{D}/k_suc_pu_{AM}.pkl")

