"""suc3_match: project <-> copy matching in detail, blocking recall and yield of the Sucupira positives (plan stage 4).

Whole development set (the matching does not need pi). Sucupira is an arbiter only, never a feature x.
Stage 3 (suc2_independence) showed that only ~30% of the (Sucupira project, owner) pairs find a copy in the owner's Lattes
with the p07 criterion, while ~80% of the articles find their production. This step explains the loss and fixes the rule.

1. Loss diagnosis, per (project J, owner) pair (owner = docente member of J with an article of J's program), against ALL
   the owner's RESEARCH copies, first class that applies:
     p07          difflib >= 0.9 on the normalized name and same start year (the p07 criterion; the main rule)
     year+-1      difflib >= 0.9, start years 1 apart
     year_far     difflib >= 0.9, start years 2+ apart (or missing)
     contained    one name contains the other (shorter one >= 25 chars), start years within 1
     sim_0.8      best difflib in [0.8, 0.9), start years within 1
     sim_0.7      best difflib in [0.7, 0.8), start years within 1
     no_similar   the owner has RESEARCH copies, none of the above (project absent from the owner's Lattes, or renamed)
     no_copies    the owner has no RESEARCH copy at all in the development set
   by Sucupira role (principal), nature, start period. Examples per class (names only, no Lattes ID) for inspection.
   Start years of the exact-name matches: does Sucupira register the start in the program (e.g. 2013) instead of the real one?
2. Variants: main = p07 | year+-1 (difflib >= 0.9, |start year difference| <= 1; decided 2026-12-14, because the start years
   of exact-name matches differ by 1 in 14.5% of the cases), p07 strict (comparison) and ext = main | year_far | contained. Universe as in suc2 for ext, with the
   variant flags, saved for stage 5.
3. Blocking recall against an external source: share of the Sucupira pairs inside the pipeline window [t_start - D1, t_end + D2],
   with the side on which the others fall; compared with the declared pairs of the same universe.
4. Yield: Sucupira pairs in the window by h (copy declares something or not), variant and stratum (coordinator, period,
   publication years, PQ, principal in Sucupira); and inside the PU sample (pairs_pu_<A>.pkl), if it exists.

Outputs: results/sucupira/match_*.csv; $DATA_DIR/sucupira/universe_ext.pkl, proj_copy_class.pkl
Usage: python robustness/suc3_match.py [--sim 0.9] [--examples 15]
"""
from linkage import config as cfg, db
import argparse, difflib, os, time
import duckdb, numpy as np, pandas as pd
from linkage.sucupira import setup

ap = argparse.ArgumentParser(); ap.add_argument("--sim", type=float, default=0.9); ap.add_argument("--examples", type=int, default=15)
a = ap.parse_args()
D = cfg.D; S = f"{D}/sucupira"; R = cfg.results("sucupira"); D1, D2 = cfg.D1, cfg.D2; AM = cfg.label()
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 120)
def show(name, df, index=False):
    df.to_csv(f"{R}/match_{name}.csv", index=index); print(f"\n=== {name}\n{df.round(4).to_string(index=index)}", flush=True)
test = cfg.excluded_ids()
con = duckdb.connect(); con.execute(f"pragma threads={cfg.THREADS}")
setup(con, D, S, log)

# ---------------- 1. loss diagnosis ----------------
con.execute("""create table jl as select distinct m.id_projeto, m.lattes, m.principal, p.sn, p.start_year, p.id_programa,
  p.natureza, p.situacao from pmem m join proj p using (id_projeto)
  where exists (select 1 from amatch x where x.lattes = m.lattes and x.id_programa = p.id_programa)""")
jl = con.execute("select * from jl").fetchdf()
jl["start_year"] = jl.start_year.astype(float)
cache = f"{S}/proj_copy_sim.pkl"     # the similarities take ~30 min on the whole development set: reused if present
if os.path.exists(cache):
    cand = pd.read_pickle(cache); log(f"similarities read from {cache} ({len(cand)} rows)")
else:
    cand = con.execute("""select j.id_projeto, j.lattes, j.sn, j.start_year, c.pid, c.nn, c.t_start from jl j join cop c using (lattes)
      order by 1, 2, 5""").fetchdf()
    log(f"(project, owner) pairs: {len(jl)} | owner copies to compare: {len(cand)}")

def sim(x, y):
    if x == y: return 1.0
    m = difflib.SequenceMatcher(None, x, y, autojunk=False)
    if m.real_quick_ratio() < 0.7 or m.quick_ratio() < 0.7: return 0.0
    return m.ratio()
sn, nn = cand.sn.fillna("").values, cand.nn.fillna("").values
if "sim" not in cand:
    cand["sim"] = [sim(x, y) for x, y in zip(sn, nn)]
    assert not (set(cand.lattes) & test)
    cand.to_pickle(cache); log("similarities done, cached")
for c_ in ("start_year", "t_start"): cand[c_] = cand[c_].astype(float)   # nullable ints -> float (NaN = missing year)
cand["dy"] = (cand.t_start - cand.start_year).abs()
cand["contained"] = [(x in y or y in x) and min(len(x), len(y)) >= 25 for x, y in zip(sn, nn)]
hi = (cand.sim >= a.sim).to_numpy(bool); near = (cand.dy <= 1).to_numpy(bool)
dy0 = (cand.dy == 0).to_numpy(bool); dy1 = (cand.dy == 1).to_numpy(bool); sv = cand.sim.to_numpy(float)
ct = cand.contained.to_numpy(bool)
rules = [("p07", hi & dy0), ("year+-1", hi & dy1), ("year_far", hi & ~near),
         ("contained", ct & near), ("sim_0.8", (sv >= 0.8) & ~hi & near), ("sim_0.7", (sv >= 0.7) & (sv < 0.8) & near)]
cand["cls"] = np.select([m for _, m in rules], [n for n, _ in rules], "none")
order = {n: i for i, (n, _) in enumerate(rules)}; order["none"] = 99
cand["rank"] = cand.cls.map(order)
best = cand.sort_values(["id_projeto", "lattes", "rank", "sim"], ascending=[True, True, True, False]).drop_duplicates(["id_projeto", "lattes"])
jl = jl.merge(best[["id_projeto", "lattes", "cls", "sim", "dy"]], on=["id_projeto", "lattes"], how="left")
has_cop = set(con.execute("select distinct lattes from cop").fetchdf().lattes)
jl["cls"] = np.where(jl.cls.notna() & (jl.cls != "none"), jl.cls, np.where(jl.lattes.isin(has_cop), "no_similar", "no_copies"))
CLS = [n for n, _ in rules] + ["no_similar", "no_copies"]
jl["period"] = pd.cut(jl.start_year, [0, 2009, 2012, 2016, 3000], labels=["up to 2009", "2010-12", "2013-16", "2017+"]).astype(str)
def dist(g):
    return g.cls.value_counts(normalize=True).reindex(CLS).fillna(0)
tab = pd.concat({"all": dist(jl), **{f"principal={v}": dist(g) for v, g in jl.groupby("principal")},
                 **{f"start {v}": dist(g) for v, g in jl.groupby("period")}}, axis=1).T
tab["pairs"] = [len(jl)] + [len(g) for _, g in jl.groupby("principal")] + [len(g) for _, g in jl.groupby("period")]
show("loss_classes", tab.reset_index().rename(columns={"index": "subset"}))
nat = jl.groupby(jl.natureza.fillna("(none)")).apply(dist).assign(pairs=jl.groupby(jl.natureza.fillna("(none)")).size())
show("loss_by_nature", nat.sort_values("pairs", ascending=False).head(12).reset_index())
pc = cand.merge(jl[["id_projeto", "lattes", "cls"]].rename(columns={"cls": "best"}), on=["id_projeto", "lattes"])
pc = pc[pc.cls != "none"][["id_projeto", "lattes", "pid", "cls", "sim", "dy", "best"]]
assert not (set(pc.lattes) & test)
pc.to_pickle(f"{S}/proj_copy_class.pkl")

# start years of exact-name matches
ex = cand[cand.sn == cand.nn]
ex = ex.assign(d=(ex.start_year - ex.t_start))
show("exact_name_year_gap", pd.DataFrame({
    "exact-name copies": [len(ex)], "same year": [(ex.d == 0).mean()], "Sucupira later": [(ex.d > 0).mean()],
    "Sucupira earlier": [(ex.d < 0).mean()], "Sucupira year missing": [ex.start_year.isna().mean()],
    "gap 1": [(ex.d.abs() == 1).mean()], "gap 2-4": [ex.d.abs().between(2, 4).mean()], "gap 5+": [(ex.d.abs() >= 5).mean()],
    "Sucupira start in 2013 when Lattes before 2013": [((ex.start_year == 2013) & (ex.t_start < 2013)).sum() / max((ex.t_start < 2013).sum(), 1)]}))

# examples for inspection (project names only)
rng = np.random.default_rng(cfg.SEED); E = []
for c_ in ["year+-1", "year_far", "contained", "sim_0.8", "sim_0.7"]:
    d = best[best.cls == c_]
    for r in d.iloc[rng.permutation(len(d))[: a.examples]].itertuples():
        E.append(dict(cls=c_, sim=round(r.sim, 3), sucupira_year=r.start_year, lattes_year=r.t_start, sucupira=r.sn[:90], lattes=r.nn[:90]))
show("examples", pd.DataFrame(E))

# ---------------- 2. universe for the ext variant ----------------
EXT = ["p07", "year+-1", "year_far", "contained"]
MAIN = ["p07", "year+-1"]   # main rule (Daniel, 2026-12-14): difflib >= 0.9 and |start year difference| <= 1; p07 strict for comparison
pm = pc[pc.cls.isin(EXT)].copy()
pm["v_p07"] = pm.cls == "p07"; pm["v_main"] = pm.cls.isin(MAIN)
pm = pm.groupby(["id_projeto", "lattes", "pid"]).agg(v_p07=("v_p07", "max"), v_main=("v_main", "max"), cls=("cls", "first")).reset_index()
con.register("pm", pm)
con.execute("""create table u0 as
  select m.aid, pm.pid, m.lattes, pm.id_projeto J, pm.v_p07, pm.v_main, pm.cls, p.id_programa, m.pub_year, (m.id_projeto = pm.id_projeto) suc
  from pm join proj p using (id_projeto)
  join amatch m on m.lattes = pm.lattes and m.id_programa = p.id_programa and list_contains(p.yrs, m.ano_base)""")
con.execute(f"""create table U as
  select u.aid, u.pid, any_value(u.lattes) lattes, list(distinct u.J) Js, any_value(u.id_programa) id_programa,
         any_value(u.pub_year) pub_year, bool_or(coalesce(u.suc, false)) suc,
         bool_or(coalesce(u.suc, false) and u.v_p07) suc_p07, bool_or(u.v_p07) in_p07,
         bool_or(coalesce(u.suc, false) and u.v_main) suc_main, bool_or(u.v_main) in_main,
         (d.aid is not null) s, (h.pid is not null) h, any_value(c.t_start) t_start, any_value(c.t_end_imp) t_end_imp,
         any_value(c.lead) lead
  from u0 u join cop c using (pid)
  left join L.decl d on d.aid = u.aid and d.pid = u.pid
  left join (select distinct pid from L.decl) h on h.pid = u.pid
  group by u.aid, u.pid, d.aid, h.pid""")
U = con.execute("select * from U").fetchdf()
assert not (set(U.lattes) & test), "universe contains a test CV"
U["in_window"] = U.pub_year.between(U.t_start - D1, U.t_end_imp + D2)
U["before"] = U.pub_year < U.t_start - D1; U["after"] = U.pub_year > U.t_end_imp + D2
U.to_pickle(f"{S}/universe_ext.pkl")
log(f"universe (ext): {len(U)} pairs | main subset {U.in_main.mean():.3f} | p07 subset {U.in_p07.mean():.3f} | suc {U.suc.mean():.3f}")

# ---------------- 3. blocking recall ----------------
B = []
for name, m in [("Sucupira pairs (main)", U.suc_main), ("Sucupira pairs (ext)", U.suc), ("Sucupira pairs (p07)", U.suc_p07),
                ("declared pairs, main universe", U.s & U.in_main), ("declared pairs, same universe", U.s),
                ("declared pairs, p07 universe", U.s & U.in_p07)]:
    d = U[m]
    B.append({"set": name, "pairs": len(d), "in window": d.in_window.mean(), "before start-1": d.before.mean(),
              "after end+3": d.after.mean(), "end imputed (2026)": (d.t_end_imp == cfg.MISSING_END).mean()})
show("blocking_recall", pd.DataFrame(B))

# ---------------- 4. yield ----------------
pq = set()
if db.TABLES["__FELLOWS__"] != "none":
    try:
        pq = set(db.copy_df("COPY (select distinct id_lattes as lattes from __FELLOWS__) TO STDOUT WITH CSV HEADER",
                            database=db.PQ_DATABASE or None, dtype={"lattes": str}).lattes) - test
    except SystemExit as e:
        print("PQ list not read:", e)
W = U[U.in_window].copy()
W["coord"] = np.where(W.lead, "coordinator", "member")
W["period"] = np.where(W.t_start < 2010, "up to 2009", "2010+")
W["pub"] = pd.cut(W.pub_year, [0, 2016, 2020, 3000], labels=["2013-16", "2017-20", "2021-24"]).astype(str)
W["pq"] = np.where(W.lattes.isin(pq), "PQ", "non-PQ") if pq else "n/a"
Y = []
def y(sub, st, v, d):
    Y.append({"subset": sub, "stratum": st, "value": v, "suc pairs (main)": int(d.suc_main.sum()), "suc pairs (ext)": int(d.suc.sum()), "suc pairs (p07)": int(d.suc_p07.sum()),
              "copies with suc (main)": d[d.suc_main].pid.nunique(), "researchers (main)": d[d.suc_main].lattes.nunique(),
              "P(s=1|suc main)": d[d.suc_main].s.mean() if d.suc_main.any() else np.nan})
for hv, dh in W.groupby("h"):
    lab = "h=1" if hv else "h=0"; y(lab, "all", "all", dh)
    for st in ("coord", "period", "pub", "pq"):
        for v, d in dh.groupby(st): y(lab, st, v, d)
show("yield", pd.DataFrame(Y))
pu = f"{D}/pairs_pu_{AM}.pkl"
if os.path.exists(pu):
    P = pd.read_pickle(pu)[["aid", "pid", "declared", "h"]]
    M = P.merge(U[["aid", "pid", "suc", "suc_p07", "suc_main"]], on=["aid", "pid"], how="left").fillna({"suc": False, "suc_p07": False, "suc_main": False})
    show("yield_pu_sample", M.groupby("h").agg(pairs=("aid", "size"), suc_main=("suc_main", "sum"), suc_ext=("suc", "sum"), suc_p07=("suc_p07", "sum"),
         declared=("declared", "sum")).reset_index().assign(sample=AM))
else:
    print(f"\n(no {pu}: run pipeline/p03_sample.py for the yield inside the PU sample)")
log("tables in", R)
