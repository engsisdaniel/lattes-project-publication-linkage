"""ent2_match: maps the development project copies to the deduplicated projects (D5) and measures what would change.

Input: $DATA_DIR/entity/members.csv.gz (ent1_extract) and the tables copies / dev_proj of linkage.duckdb (p02).
A copy (pid = lattes|norm(name)|start year) goes to a cluster when the same Lattes ID registered a variant of the cluster
whose normalized title equals the normalized name of the copy. Nothing in the pipeline changes here: only diagnostics,
to decide the rule before p02/p07 use the clusters.

Tables (results/entity/*.csv):
  coverage      share of copies (and of declared pairs) that reach a cluster
  size          clusters by number of development researchers (generic / institutional titles: PIBID, PET, ...)
  within_cv     copies of the same researcher in the same cluster: would merge (windows overlap) or are renewals
  siblings      cross-researcher copies in the same cluster against the p07 rule (difflib >= 0.9 and same start year),
                by cluster size band: how many cluster-siblings p07 misses, how many p07 siblings fall in other clusters
  examples      sample of cluster-siblings that p07 does not catch, and of large clusters
Output: $DATA_DIR/entity/pid_cluster.pkl (pid, cluster, n_researchers of the cluster)
Usage: python robustness/ent2_match.py [--sample 200000]
"""
from linkage import config as cfg
import argparse, difflib, os, time
import duckdb, numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--sample", type=int, default=200_000)
a = ap.parse_args()
D = cfg.D; E = f"{D}/entity"; R = cfg.results("entity")
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 70)
def show(name, df): df.to_csv(f"{R}/{name}.csv", index=False); print(f"\n=== {name}\n{df.round(4).to_string(index=False)}", flush=True)
if not os.path.exists(f"{E}/members.csv.gz"): raise SystemExit("missing entity/members.csv.gz: run robustness/ent1_extract.py")
NORM = "trim(regexp_replace(lower(strip_accents(coalesce({c}, ''))), '[^a-z0-9]+', ' ', 'g'))"
test = cfg.test_ids()
con = duckdb.connect(); con.execute(f"pragma threads={cfg.THREADS}")
con.execute(f"attach '{D}/linkage.duckdb' as L (read_only)")
con.execute(f"""create table mem as select distinct cluster, lattes, {NORM.format(c='title')} tn
  from read_csv('{E}/members.csv.gz', header=true, types={{'lattes':'VARCHAR','cluster':'BIGINT','title':'VARCHAR'}})""")
con.execute("create table csize as select cluster, count(distinct lattes) n_res from mem group by 1")
con.execute(f"""create table cp as select p.pid, p.lattes, p.t_start, p.t_end_imp, p.end_imputed,
  {NORM.format(c='p.name')} nn, p.name from L.dev_proj p""")
con.execute("""create table pc as select cp.pid, min(m.cluster) cluster, count(distinct m.cluster) n_clusters
  from cp join mem m on m.lattes = cp.lattes and m.tn = cp.nn group by 1""")
pc = con.execute("select pc.*, s.n_res from pc join csize s using (cluster)").fetchdf()
assert not (set(con.execute("select distinct lattes from mem").fetchdf().lattes) & test)
log(f"copies {con.execute('select count(*) from cp').fetchall()[0][0]} | matched {len(pc)} | to 2+ clusters {(pc.n_clusters > 1).sum()}")

# ---------------- coverage ----------------
cov = con.execute("""select count(*) copies, count(pc.pid) matched,
  (select count(*) from L.decl) declared_pairs,
  (select count(*) from L.decl d join pc using (pid)) declared_pairs_matched from cp left join pc using (pid)""").fetchdf()
cov["share copies"] = cov.matched / cov.copies; cov["share declared pairs"] = cov.declared_pairs_matched / cov.declared_pairs
show("coverage", cov)

# ---------------- cluster size ----------------
BANDS = [0, 1, 2, 5, 10, 20, 50, 10**9]; BL = ["1", "2", "3-5", "6-10", "11-20", "21-50", "51+"]
pc["band"] = pd.cut(pc.n_res, BANDS, labels=BL).astype(str)
cs = con.execute("select n_res from csize").fetchdf()
cs["band"] = pd.cut(cs.n_res, BANDS, labels=BL).astype(str)
show("size", cs.groupby("band").size().rename("clusters").to_frame().join(pc.groupby("band").size().rename("dev copies")).reindex(BL)
     .fillna(0).reset_index())

# ---------------- within CV ----------------
con.register("pcx", pc[["pid", "cluster", "n_res"]])
w = con.execute("""select a.pid pa, b.pid pb, a.lattes, ca.cluster, ca.n_res, a.t_start sa, b.t_start sb, a.t_end_imp ea, b.t_end_imp eb,
    a.name na, b.name nb
  from cp a join pcx ca on ca.pid = a.pid join pcx cb on cb.cluster = ca.cluster join cp b on b.pid = cb.pid
  where a.lattes = b.lattes and a.pid < b.pid""").fetchdf()
w["overlap"] = (w[["sa", "sb"]].max(axis=1) <= w[["ea", "eb"]].min(axis=1) + 1)
show("within_cv", pd.DataFrame([{"pairs of copies": len(w), "researchers": w.lattes.nunique(), "windows overlap (would merge)": int(w.overlap.sum()),
     "renewals (no overlap)": int((~w.overlap).sum()), "same normalized name": int((w.na.str.lower() == w.nb.str.lower()).sum())}]))

# ---------------- siblings: cluster against p07 ----------------
sib = con.execute(f"""select a.pid pa, b.pid pb, ca.n_res, a.t_start sa, b.t_start sb, a.t_end_imp ea, b.t_end_imp eb, a.nn na, b.nn nb
  from pcx ca join pcx cb on cb.cluster = ca.cluster and ca.pid < cb.pid
  join cp a on a.pid = ca.pid join cp b on b.pid = cb.pid
  where a.lattes <> b.lattes using sample {a.sample} rows (reservoir, {cfg.SEED})""").fetchdf()
sib["band"] = pd.cut(sib.n_res, BANDS, labels=BL).astype(str)
sib["dy"] = (sib.sa - sib.sb).abs()
sib["sim"] = [difflib.SequenceMatcher(None, x, y).ratio() for x, y in zip(sib.na, sib.nb)]
sib["p07"] = (sib.sim >= 0.9) & (sib.dy == 0)
sib["overlap"] = (sib[["sa", "sb"]].max(axis=1) <= sib[["ea", "eb"]].min(axis=1) + 1)
rows = []
for b_, d in [("all", sib)] + [(b, sib[sib.band == b]) for b in BL]:
    if not len(d): continue
    rows.append({"cluster size": b_, "cross-researcher pairs (sample)": len(d), "p07 would catch": d.p07.mean(),
                 "same year": (d.dy == 0).mean(), "|dy|<=1": (d.dy <= 1).mean(), "windows overlap": d.overlap.mean(),
                 "difflib>=0.9": (d.sim >= 0.9).mean()})
show("siblings", pd.DataFrame(rows))
# p07 siblings split across clusters: copies with the same name and start year in different clusters
split = con.execute("""select count(*) from (select a.pid, b.pid from cp a join cp b on a.nn = b.nn and a.t_start = b.t_start and a.lattes < b.lattes
  join pcx ca on ca.pid = a.pid join pcx cb on cb.pid = b.pid where ca.cluster <> cb.cluster
  using sample 1000000 rows (reservoir, 1))""").fetchall()[0][0]
same = con.execute("""select count(*) from (select a.pid, b.pid from cp a join cp b on a.nn = b.nn and a.t_start = b.t_start and a.lattes < b.lattes
  join pcx ca on ca.pid = a.pid join pcx cb on cb.pid = b.pid where ca.cluster = cb.cluster
  using sample 1000000 rows (reservoir, 1))""").fetchall()[0][0]
log(f"copies with identical name and start year in different researchers: same cluster {same} | different clusters {split}")
ex = pd.concat([sib[~sib.p07 & sib.overlap].sample(min(15, (~sib.p07 & sib.overlap).sum()), random_state=1).assign(kind="cluster-sibling missed by p07"),
                sib[sib.n_res > 50].sample(min(10, (sib.n_res > 50).sum()), random_state=1).assign(kind="large cluster")])
show("examples", ex[["kind", "n_res", "sa", "sb", "sim", "na", "nb"]])
pc[["pid", "cluster", "n_res"]].to_pickle(f"{E}/pid_cluster.pkl")
log("written", f"{E}/pid_cluster.pkl")
