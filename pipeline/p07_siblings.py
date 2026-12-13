"""p07: sibling copies of the same project, known positives and completeness k by capture-recapture (protocol §6.3).

Sibling copy: a RESEARCH project in the CV of another team member (member with a Lattes ID, outside the locked test set),
with the same start year and a normalized name with similarity >= 0.9 (difflib) to the owner's copy.
The sibling's declaration carries the article title, so it is matched to the owner's articles by normalized title,
even when the sibling is not in the articles table.

Outputs in $DATA_DIR:
  siblings_pu_<A>.csv.gz       raw extraction (sql/siblings.sql), read-only on the database
  decl_siblings_pu_<A>.pkl     known positives: pairs (owner's article, owner's copy) declared by a sibling
                               (columns aid, pid, lattes, declared = the owner also declared, tn, sibling)
  k_cr_pu_<A>.pkl              completeness k per owner copy (pid -> k of its profile), for pipeline/p08 --k cr
Outputs in $RESULTS_DIR: siblings_summary_pu_<A>.csv, k_capture_pu_<A>.csv

Capture-recapture: in the copies where both owner and sibling filled the field, restricted to the candidate pairs whose
article the sibling also signs (articles both could declare):  k_owner = |declared by both| / |declared by the sibling|.
If both tend to declare the same articles (the obvious ones, SI-1 violated), k_owner is an UPPER BOUND of the completeness.
k per profile: the stratum chosen in --profile; with fewer than --min-copies copies in the stratum, the global k is used.
CI by bootstrap over copies.

Usage: python pipeline/p07_siblings.py [N] [--profile period] [--sim 0.9] [--B 1000]
"""
import argparse, difflib, os, time
import numpy as np, pandas as pd
from linkage import config as cfg, db
from linkage.team import name_key
from linkage.funding_common import norm
from linkage.pu_common import load

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.SAMPLE)
ap.add_argument("--tag", default="", help="features used for the strata (the stratum does not depend on the text)")
ap.add_argument("--profile", default="period", choices=["period", "g_coord", "g_pq", "g_sen", "g_cohort", "none"],
                help="stratum of k; 'period' = start up to 2009 / 2010+")
ap.add_argument("--sim", type=float, default=0.9); ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--min-copies", type=int, default=20)
a = ap.parse_args(); N = a.N; AM = cfg.label(N); D = cfg.D
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)

p = pd.read_pickle(f"{D}/pairs_pu_{AM}.pkl")
con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": p.lattes.unique()}))
cop = con.execute("select lattes, pkey, pid from copies where lattes in (select lattes from own)").fetchdf()
cop = cop[cop.pid.isin(set(p.pid))]
test = cfg.test_ids()

# ---------------- members with an ID (the possible siblings) ----------------
mem = pd.read_csv(f"{D}/members_pu_{AM}.csv.gz", dtype=str).merge(cop, on=["lattes", "pkey"])
mem = mem[mem.mid.notna() & (mem.mid != mem.lattes) & ~mem.mid.isin(test)].drop_duplicates(["pid", "mid"])
ids = sorted(mem.mid.unique())
log(f"owner copies with an identified member: {mem.pid.nunique()} | members (CVs to extract): {len(ids)}")

src = f"{D}/siblings_pu_{AM}.csv.gz"
if not os.path.exists(src):
    sql = (cfg.ROOT / "sql" / "siblings.sql").read_text().replace(":ids", db.array_sql(ids))
    log("extracting the members' copies (read-only)"); db.copy_gz(sql, src)
sb = pd.read_csv(src, dtype=str)
sb = sb[sb.lattes.isin(set(ids))]
sb["nn"] = sb.name.fillna("").map(norm); sb["start_year"] = pd.to_numeric(sb.start_year, errors="coerce")
log(f"sibling rows: {len(sb)} | CVs: {sb.lattes.nunique()}")

# ---------------- matching owner copy -> sibling copy ----------------
owner = p.groupby("pid").agg(lattes=("lattes", "first"), t_start=("t_start", "first")).reset_index()
owner["nn"] = owner.pid.str.split("|").str[1]
sb_cop = sb.groupby(["lattes", "pkey"]).agg(start_year=("start_year", "first"), nn=("nn", "first"),
                                            filled=("title", lambda s: s.notna().any())).reset_index()
by_mem = {k: g for k, g in sb_cop.groupby("lattes")}
sib_pairs = []
for r in mem.merge(owner[["pid", "t_start", "nn"]], on="pid").itertuples():
    g = by_mem.get(r.mid)
    if g is None: continue
    g = g[g.start_year == r.t_start]
    for s in g.itertuples():
        if difflib.SequenceMatcher(None, r.nn, s.nn).ratio() >= a.sim:
            sib_pairs.append((r.pid, r.mid, s.pkey, s.filled))
siblings = pd.DataFrame(sib_pairs, columns=["pid", "mid", "pkey_sibling", "sibling_filled"]).drop_duplicates(["pid", "mid", "pkey_sibling"])
log(f"owner copies with a sibling: {siblings.pid.nunique()} ({siblings.pid.nunique() / p.pid.nunique():.3f}) | "
    f"with a sibling that filled the field: {siblings[siblings.sibling_filled].pid.nunique()}")

# ---------------- sibling declarations -> owner's articles ----------------
dec = sb[sb.title.notna()].merge(siblings.rename(columns={"mid": "lattes", "pkey_sibling": "pkey"}), on=["lattes", "pkey"])
dec["tn"] = dec.title.map(norm)
dec = dec.rename(columns={"lattes": "sibling"})[["pid", "sibling", "tn"]].drop_duplicates()
art = p[["aid", "pid", "lattes", "declared"]].copy()
art["tn"] = art.aid.str.split("|").str[1].map(norm)
known = art.merge(dec, on=["pid", "tn"])
decl_siblings = known.drop_duplicates(["aid", "pid"])[["aid", "pid", "lattes", "declared", "tn", "sibling"]].reset_index(drop=True)
decl_siblings.to_pickle(f"{D}/decl_siblings_pu_{AM}.pkl")
log(f"known positives (pairs declared by a sibling): {len(decl_siblings)} in {decl_siblings.pid.nunique()} copies | "
    f"also declared by the owner: {int(decl_siblings.declared.sum())}")

# ---------------- capture-recapture ----------------
# universe: candidate pairs of copies with a sibling that filled the field, owner copy filled (h=1), article signed by the sibling
c = load(N, D, a.tag)
copies = c.copies.copy(); copies["period"] = np.where(p.groupby("pid").t_start.first().loc[copies.index] < 2010, "up to 2009", "2010+")
h_owner = p.groupby("pid").h.first()
aut = pd.read_csv(f"{D}/authors_pu_{AM}.csv.gz", dtype={"lattes": str, "author_lattes": str})
aut["seq"] = pd.to_numeric(aut.seq, errors="coerce")
aseq = con.execute("select lattes, seq, aid from art_seq where lattes in (select lattes from own)").fetchdf()
aut = aut.merge(aseq, on=["lattes", "seq"])
aut["k"] = aut.citation.map(name_key).fillna(aut.name.map(name_key))
mk = mem.assign(k=mem.name.map(name_key))[["pid", "mid", "k"]]
pf = siblings[siblings.sibling_filled][["pid", "mid"]].drop_duplicates()
pf = pf[pf.pid.map(h_owner) == 1].merge(mk, on=["pid", "mid"], how="left")
U = art[art.pid.isin(set(pf.pid))].merge(pf, on="pid")
signs_id = U.merge(aut[["aid", "author_lattes"]].dropna(), left_on=["aid", "mid"], right_on=["aid", "author_lattes"])[["aid", "pid", "mid"]]
signs_k = U.dropna(subset=["k"]).merge(aut[["aid", "k"]].dropna(), on=["aid", "k"])[["aid", "pid", "mid"]]
U = U.merge(pd.concat([signs_id, signs_k]).drop_duplicates(), on=["aid", "pid", "mid"])
dec_sib = dec.rename(columns={"sibling": "mid"}).merge(art[["aid", "pid", "tn"]], on=["pid", "tn"])[["aid", "pid", "mid"]].drop_duplicates()
U = U.merge(dec_sib.assign(s_sibling=1), on=["aid", "pid", "mid"], how="left").fillna({"s_sibling": 0})
U = U.groupby(["aid", "pid"]).agg(s_owner=("declared", "max"), s_sibling=("s_sibling", "max")).reset_index()
U = U[(U.s_owner == 1) | (U.s_sibling == 1)]


def k_of(df):
    n_sib = df.s_sibling.sum(); n_own = df.s_owner.sum(); both = ((df.s_sibling == 1) & (df.s_owner == 1)).sum()
    return dict(copies=df.pid.nunique(), decl_owner=int(n_own), decl_sibling=int(n_sib), both=int(both),
                k_owner=both / n_sib if n_sib else np.nan, k_sibling=both / n_own if n_own else np.nan)


rng = np.random.default_rng(cfg.SEED)
def boot(df):
    if df.empty: return (np.nan, np.nan)
    ix = df.groupby("pid").indices; L = list(ix); out = []
    for _ in range(a.B):
        d_ = df.iloc[np.concatenate([ix[x] for x in rng.choice(L, len(L))])]
        n = d_.s_sibling.sum(); out.append(((d_.s_sibling == 1) & (d_.s_owner == 1)).sum() / n if n else np.nan)
    return tuple(np.nanquantile(out, [.025, .975]))


U = U.join(copies[["g_coord", "g_pq", "g_sen", "g_cohort", "period"]], on="pid")
rows = [dict(stratum="total", value="total", **k_of(U))]; rows[0]["k_owner_lo"], rows[0]["k_owner_hi"] = boot(U)
for gv in ("period", "g_coord", "g_pq", "g_sen", "g_cohort"):
    for val, d_ in U.groupby(gv):
        row = dict(stratum=gv, value=val, **k_of(d_)); row["k_owner_lo"], row["k_owner_hi"] = boot(d_); rows.append(row)
kk = pd.DataFrame(rows)
kk.to_csv(f"{cfg.results()}/k_capture_pu_{AM}.csv", index=False)
pd.set_option("display.width", 200); print(kk.round(3).to_string(index=False))

# k per owner copy, by the chosen profile (small stratum or no data: global k)
k_glob = kk.k_owner.iloc[0]
if not np.isfinite(k_glob):
    raise SystemExit("capture-recapture without data (no copy with both owner and sibling filled): increase the sample")
kmap = {}
if a.profile != "none":
    s = kk[(kk.stratum == a.profile) & (kk.copies >= a.min_copies) & kk.k_owner.notna()]
    kmap = dict(zip(s.value, s.k_owner))
kc = pd.DataFrame({"pid": copies.index, "profile": copies[a.profile].values if a.profile != "none" else "total"})
kc["k"] = kc.profile.map(kmap).fillna(k_glob).clip(0.05, 1.0)
kc.to_pickle(f"{D}/k_cr_pu_{AM}.pkl")
log(f"global k {k_glob:.3f} | by profile ({a.profile}): {kc.groupby('profile').k.first().round(3).to_dict()}")
pd.DataFrame([dict(copies=p.pid.nunique(), copies_with_sibling=siblings.pid.nunique(),
                   copies_with_filled_sibling=siblings[siblings.sibling_filled].pid.nunique(),
                   known_positives=len(decl_siblings), positives_also_owner=int(decl_siblings.declared.sum()),
                   capture_copies=U.pid.nunique(), k_global=k_glob, profile=a.profile)]).to_csv(
    f"{cfg.results()}/siblings_summary_pu_{AM}.csv", index=False)
