"""p01: draw of the locked test set (D4) and measurement of leakage through coauthorship/co-participation.

Rule: a CV goes to the test set if U(lattes) < 0.20, with
U(lattes) = int(sha256(SEED + ":" + lattes)[:15], 16) / 16**15.
The rule is deterministic, does not depend on row order and does not change when the database grows
(a new CV always falls on the same side).

Outputs (folder $SPLIT_DIR, default split/):
  test_researchers.csv  locked list of test CVs (DO NOT open it in pilots)
  split_metadata.json   seed, rule, counts and file hash
  leakage.json          measures of the links between test and development
Usage: python pipeline/p01_split.py   (after p00_extract.py)
If split/split_metadata.json already exists (the pilot's is in the repository), the hash of the new file is compared with it.
--split-only: writes only test_researchers.csv (needs only cvs.csv.gz) and stops, without touching the metadata; lets steps
that need only the test list (e.g. robustness/suc1_extract.py) start before the other extractions finish. Run p01 again
without the flag afterwards: the list is deterministic, so it comes out identical.
"""
from linkage import config as cfg
import argparse, hashlib, json, os, sys
import duckdb, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SEED = cfg.SPLIT_SEED
TEST_FRACTION = 0.20
D = cfg.D
OUT = cfg.SPLIT
BEFORE = json.load(open(f"{OUT}/split_metadata.json")) if os.path.exists(f"{OUT}/split_metadata.json") else None
os.makedirs(OUT, exist_ok=True)


def u(lattes: str) -> float:
    return int(hashlib.sha256(f"{SEED}:{lattes}".encode()).hexdigest()[:15], 16) / 16**15


con = duckdb.connect()
cv = con.execute(f"select lattes from read_csv('{D}/cvs.csv.gz', header=true, quote='\"', escape='\"', types={{'lattes':'VARCHAR'}})").fetchdf()
cv["u"] = cv.lattes.map(u)
cv["test"] = cv.u < TEST_FRACTION
test = cv.loc[cv.test, ["lattes"]].sort_values("lattes")
test.to_csv(f"{OUT}/test_researchers.csv", index=False)
h = hashlib.sha256(open(f"{OUT}/test_researchers.csv", "rb").read()).hexdigest()
_ap = argparse.ArgumentParser(); _ap.add_argument("--split-only", action="store_true")
if _ap.parse_args().split_only:
    print(f"CVs {len(cv)} | test {len(test)} | sha256 {h}")
    if BEFORE and BEFORE.get("sha256_test_file") != h:
        print("note: hash differs from the recorded one (expected if the database is not the pilot's):", BEFORE.get("sha256_test_file"))
    sys.exit(0)
con.register("cv", cv[["lattes", "test"]])

# Balance of the split in the relevant subsets
con.execute(f"create table art as select lattes, id, pub_year, coalesce(coauthor_ids,'') coauthor_ids from read_csv('{D}/articles.csv.gz', header=true, sample_size=-1, types={{'lattes':'VARCHAR','coauthor_ids':'VARCHAR'}})")
con.execute(f"create table pr as select lattes, pkey, coalesce(member_ids,'') member_ids from read_csv('{D}/projects.csv.gz', header=true, sample_size=-1, types={{'lattes':'VARCHAR','member_ids':'VARCHAR','start_year':'VARCHAR','end_year':'VARCHAR'}})")
con.execute(f"create table dec as select lattes, pkey, prod_seq from read_csv('{D}/declarations.csv.gz', header=true, types={{'lattes':'VARCHAR','prod_seq':'VARCHAR'}})")
bal = con.execute("""
  select
    (select count(*) from cv) n_cv, (select count(*) from cv where test) n_cv_test,
    (select count(distinct lattes) from art) n_cv_art,
    (select count(distinct a.lattes) from art a join cv using(lattes) where test) n_cv_art_test,
    (select count(distinct lattes) from dec) n_cv_decl,
    (select count(distinct d.lattes) from dec d join cv using(lattes) where test) n_cv_decl_test
""").fetchdf().iloc[0].to_dict()

meta = dict(seed=SEED, test_fraction=TEST_FRACTION,
            rule="test if int(sha256(SEED+':'+lattes)[:15],16)/16**15 < test_fraction",
            unit="CV (whole researcher, D4)", sha256_test_file=h,
            **{k: int(v) for k, v in bal.items()})
json.dump(meta, open(f"{OUT}/split_metadata.json", "w"), indent=2, ensure_ascii=False)
print(meta)
if BEFORE:
    same = BEFORE.get("sha256_test_file") == h
    print("test hash equal to the one recorded before:" if same else "WARNING: test hash DIFFERENT from the one recorded before (different database?):",
          BEFORE.get("sha256_test_file"), "->", h, "| test CVs", BEFORE.get("n_cv_test"), "->", meta["n_cv_test"])

# ---------------------------------------------------------------------------
# Leakage: does the same project or the same article appear on both sides?
# A test project "touches" development if some identified member (CNPq ID)
# is a development CV (which probably holds a copy of the project,
# with description and, sometimes, a declaration). A test article touches development
# if some identified coauthor is a development CV (copy of the article).
# ---------------------------------------------------------------------------
con.execute("create table pm as select p.lattes, p.pkey, unnest(string_split(p.member_ids,' ')) mid from pr p where member_ids<>''")
con.execute("create table ac as select a.lattes, a.id, unnest(string_split(a.coauthor_ids,' ')) cid from art a where coauthor_ids<>''")
lk = con.execute("""
with ptb as (select p.lattes, p.pkey, bool_or(c2.test = false) touches_dev
            from pr p join cv c1 on c1.lattes=p.lattes and c1.test
            left join pm m on m.lattes=p.lattes and m.pkey=p.pkey and m.mid<>p.lattes
            left join cv c2 on c2.lattes=m.mid group by 1,2),
     atb as (select a.lattes, a.id, bool_or(c2.test = false) touches_dev
            from art a join cv c1 on c1.lattes=a.lattes and c1.test
            left join ac x on x.id=a.id and x.cid<>a.lattes
            left join cv c2 on c2.lattes=x.cid group by 1,2),
     dt as (select d.lattes, d.pkey from dec d join cv c on c.lattes=d.lattes and c.test),
     dpair as (select d.lattes, d.pkey, coalesce(p.touches_dev,false) p_touches from dt d left join ptb p using(lattes,pkey))
select (select avg(coalesce(touches_dev,false)::int) from ptb) frac_test_proj_with_dev_member,
       (select avg(coalesce(touches_dev,false)::int) from atb) frac_test_art_with_dev_coauthor,
       (select avg(p_touches::int) from dpair) frac_test_decl_proj_with_dev_member
""").fetchdf().iloc[0].to_dict()

# Components of the researcher–researcher graph (co-participation by ID + coauthorship by ID),
# restricted to the CVs with articles in the database.
ids = con.execute("select distinct lattes from art order by 1").fetchdf().lattes
idx = {x: n for n, x in enumerate(ids)}
e1 = con.execute("select distinct lattes, mid from pm where mid<>lattes").fetchdf()
e2 = con.execute("select distinct lattes, cid mid from ac where cid<>lattes").fetchdf()
e = np.concatenate([e1.values, e2.values])
a = np.array([idx.get(x, -1) for x in e[:, 0]]); b = np.array([idx.get(x, -1) for x in e[:, 1]])
ok = (a >= 0) & (b >= 0)
g = coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(len(ids), len(ids)))
nc, lab = connected_components(g, directed=False)
sz = np.bincount(lab)
lk.update(n_cv_art=len(ids), n_components=int(nc), largest_component=int(sz.max()),
          frac_largest_component=float(sz.max() / len(ids)), n_edges=int(ok.sum()),
          frac_isolated=float((sz == 1).sum() / len(ids)))
lk = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in lk.items()}
json.dump(lk, open(f"{OUT}/leakage.json", "w"), indent=2, ensure_ascii=False)
print(lk)
