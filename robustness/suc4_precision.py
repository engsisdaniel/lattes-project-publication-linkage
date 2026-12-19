"""suc4_precision: umbrella projects and precision of the Sucupira positives (plan stage 5).

Whole development set, main matching rule (difflib >= 0.9 and |start year difference| <= 1, suc3_match). Sucupira is an
arbiter only, never a feature x. Inputs: $DATA_DIR/sucupira/universe_ext.pkl and proj_copy_class.pkl (suc3_match).

Identification. With the owner's declaration s as the other list, P(s=1 | suc, h=1) = prec_suc * k_suc: precision and
completeness are not separable. Siblings (another docente member of the same Sucupira project, with a matched copy that
declares something, who also signs the article) give a list of precision ~1, and P(s=1 | sib, h=1) = k_sib. Then
    ratio = P(s=1 | suc) / P(s=1 | sib) = prec_suc * k_suc / k_sib.
Owner and sibling are strongly dependent (stage 3: OR 7.8, against 2.6 for owner x Sucupira): siblings catch the obvious
links, so k_sib >= k_suc and the ratio is a LOWER bound of prec_suc (the upper bound is 1). Reported with a bootstrap over
Sucupira projects.

Tables (results/sucupira/prec_*.csv):
  umbrella     productions per Sucupira project (journal articles, all programs and years): distribution
  gradient     P(s=1 | suc, h=1, window) and P(suc | s=1, h=1, window) by umbrella band, nature, status, Sucupira role,
               distance between publication and project start, number of Sucupira projects of the owner in the program
  sibling      the 2x2 owner x Sucupira in the sibling universe, and the ratio (lower bound of the precision), overall and
               by umbrella band
Saved for stage 6: $DATA_DIR/sucupira/pairs_main.pkl (main universe in the window) and sibling_universe.pkl.
Usage: python robustness/suc4_precision.py [--B 500]
"""
from linkage import config as cfg
import argparse, os, time
import duckdb, numpy as np, pandas as pd
from linkage.sucupira import setup

ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=500)
a = ap.parse_args()
D = cfg.D; S = f"{D}/sucupira"; R = cfg.results("sucupira")
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 120)
def show(name, df): df.to_csv(f"{R}/prec_{name}.csv", index=False); print(f"\n=== {name}\n{df.round(4).to_string(index=False)}", flush=True)
for f in ("universe_ext.pkl", "proj_copy_class.pkl"):
    if not os.path.exists(f"{S}/{f}"): raise SystemExit(f"missing {S}/{f}: run robustness/suc3_match.py")
test = cfg.excluded_ids()
con = duckdb.connect(); con.execute(f"pragma threads={cfg.THREADS}")
setup(con, D, S, log)
MAIN = ["p07", "year+-1"]

# ---------------- umbrella size ----------------
um = con.execute("""select l.id_projeto J, count(distinct l.id_producao::varchar || '-' || l.ano_base::varchar) n_prod, any_value(p.natureza) natureza,
  any_value(p.situacao) situacao, len(any_value(p.yrs)) n_years
  from links l join proj p on p.id_projeto = l.id_projeto where l.id_projeto is not null group by 1""").fetchdf()
um["n_per_year"] = um.n_prod / um.n_years.clip(lower=1)
BANDS = [0, 5, 10, 20, 50, 100, 10**9]; BL = ["1-5", "6-10", "11-20", "21-50", "51-100", "101+"]
um["band"] = pd.cut(um.n_prod, BANDS, labels=BL).astype(str)
um.to_pickle(f"{S}/umbrella.pkl")
show("umbrella", um.groupby("band").agg(projects=("J", "size"), productions=("n_prod", "sum")).reindex(BL).fillna(0).assign(
    share_projects=lambda d: d.projects / d.projects.sum(), share_productions=lambda d: d.productions / d.productions.sum()).reset_index())

# ---------------- pairs of the main universe, with the project each Sucupira pair points to ----------------
U = pd.read_pickle(f"{S}/universe_ext.pkl")
U = U[U.in_main & U.in_window].copy()
con.register("Uw", U[["aid", "pid", "lattes", "suc_main", "s", "h", "pub_year", "t_start", "lead"]])
pc = pd.read_pickle(f"{S}/proj_copy_class.pkl"); pc = pc[pc.cls.isin(MAIN)][["id_projeto", "lattes", "pid"]].drop_duplicates()
con.register("mm", pc.rename(columns={"id_projeto": "J"}))
# project of the pair: the linked one for Sucupira pairs; otherwise the matched project with the most links of the owner
pj = con.execute("""
  with cand as (select u.aid, u.pid, mm.J, max(coalesce((x.id_projeto = mm.J)::int, 0)) linked
                from Uw u join mm on mm.pid = u.pid and mm.lattes = u.lattes
                join amatch x on x.aid = u.aid group by all)
  select aid, pid, arg_max(J, linked) J from cand group by aid, pid""").fetchdf()
U = U.merge(pj, on=["aid", "pid"], how="left").merge(um[["J", "n_prod", "band", "natureza", "situacao"]], on="J", how="left")
pm = con.execute("select id_projeto J, lattes, principal from pmem").fetchdf()
U = U.merge(pm, on=["J", "lattes"], how="left")
nproj = pc.merge(con.execute("select id_projeto, id_programa from proj").fetchdf(), on="id_projeto").groupby(
    ["lattes", "id_programa"]).id_projeto.nunique().rename("n_suc_projects").reset_index()
U = U.merge(nproj, on=["lattes", "id_programa"], how="left")
U["dist"] = pd.cut(U.pub_year - U.t_start, [-99, 0, 2, 5, 99], labels=["<=0", "1-2", "3-5", "6+"]).astype(str)
U["n_suc_proj"] = pd.cut(U.n_suc_projects, [0, 1, 2, 4, 999], labels=["1", "2", "3-4", "5+"]).astype(str)
assert not (set(U.lattes) & test)
log(f"main universe in window: {len(U)} pairs | suc {int(U.suc_main.sum())} | h=1 {int(U.h.sum())}")

# ---------------- gradient (h = 1) ----------------
H = U[U.h]
def g(d):
    sc = d[d.suc_main]; dc = d[d.s]
    return {"pairs": len(d), "suc pairs": len(sc), "P(s=1|suc)": sc.s.mean() if len(sc) else np.nan,
            "P(suc|s=1)": dc.suc_main.mean() if len(dc) else np.nan, "projects": sc.J.nunique()}
rows = [dict(stratum="all", value="all", **g(H))]
for st in ("band", "natureza", "situacao", "principal", "dist", "n_suc_proj", "lead"):
    for v, d in H.groupby(H[st].astype(str)): rows.append(dict(stratum=st, value=v, **g(d)))
grad = pd.DataFrame(rows); grad = grad[grad["suc pairs"] >= 30]
show("gradient", grad)

# ---------------- siblings: ratio = lower bound of the precision ----------------
con.register("Uh", H[["aid", "pid", "lattes", "J"]].dropna())
sib = con.execute("""
  select u.aid, u.pid, max((d.aid is not null)::int) sib_s
  from Uh u join art a0 on a0.aid = u.aid
  join mm m on m.J = u.J and m.lattes <> u.lattes
  join (select distinct pid from L.decl) hf on hf.pid = m.pid
  join art a2 on a2.lattes = m.lattes and a2.tn = a0.tn
  left join L.decl d on d.pid = m.pid and d.aid = a2.aid
  group by u.aid, u.pid""").fetchdf()
T = H.merge(sib, on=["aid", "pid"])
log(f"sibling universe: {len(T)} pairs | projects {T.J.nunique()}")
rng = np.random.default_rng(cfg.SEED)
def ratio(d):
    a_ = d[d.suc_main].s.mean() if d.suc_main.any() else np.nan; b_ = d[d.sib_s == 1].s.mean() if (d.sib_s == 1).any() else np.nan
    return a_, b_, a_ / b_ if b_ else np.nan
def boot(d):
    ix = d.groupby("J").indices; L = list(ix); out = []
    for _ in range(a.B):
        out.append(ratio(d.iloc[np.concatenate([ix[k] for k in rng.choice(L, len(L))])])[2])
    return np.nanquantile(out, [.025, .975])
rows = []
for name, d in [("all", T)] + [(f"band {b}", T[T.band == b]) for b in BL] + \
               [("band 1-20", T[T.band.isin(BL[:3])]), ("band 21+", T[T.band.isin(BL[3:])])]:
    if len(d) < 30 or not d.suc_main.any() or not (d.sib_s == 1).any(): continue
    p1, p2, r = ratio(d); lo, hi = boot(d)
    rows.append({"subset": name, "pairs": len(d), "projects": d.J.nunique(), "suc": int(d.suc_main.sum()), "sib": int((d.sib_s == 1).sum()),
                 "P(s|suc)": p1, "P(s|sib)": p2, "P(s|suc & sib)": d[d.suc_main & (d.sib_s == 1)].s.mean(),
                 "precision lower bound": r, "CI2.5": lo, "CI97.5": hi})
show("sibling", pd.DataFrame(rows))
show("sibling_2x2", T.groupby([T.s.astype(int).rename("owner"), T.sib_s.rename("sibling"), T.suc_main.astype(int).rename("sucupira")]).size()
     .rename("pairs").reset_index())
U[["aid", "pid", "lattes", "J", "id_programa", "suc_main", "s", "h", "n_prod", "band", "natureza", "principal", "pub_year",
   "t_start", "lead"]].to_pickle(f"{S}/pairs_main.pkl")
T[["aid", "pid", "lattes", "J", "band", "suc_main", "s", "sib_s", "t_start", "lead"]].to_pickle(f"{S}/sibling_universe.pkl")
log("tables in", R)
