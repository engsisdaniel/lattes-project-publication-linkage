"""suc2_independence: is the Sucupira production -> project link independent of the Lattes declaration? (plan stage 3)

Decision test before any fine matching. Whole development set (no pi needed): uses only the p02 tables (dev_proj, dev_art,
art_seq, decl in $DATA_DIR/linkage.duckdb) and the suc1_extract files. Sucupira is an arbiter only, never a feature x.

Coarse matching (the fine one is stage 4, suc3_match):
  article <-> production : same owner (owner's Lattes ID among the production's authors), and normalized title equal with
                           |year difference| <= 1, or the same DOI;
  project <-> owner copy : the owner is a member of the Sucupira project (idPessoa -> Lattes ID) and has a RESEARCH copy with
                           the p07 criterion (difflib >= 0.9 on the normalized name, same start year). Diagnostics: exact name,
                           +-1 year, exact name in any year.
Universe U: pairs (owner article, owner copy) where the copy matches a Sucupira project J of the owner, and the article is a
production of J's program in a base year in which J existed (so J was available to be chosen). suc = the production points
to J. s = the owner declared the pair in Lattes; h = the copy declares something. Main results on the pairs inside the
pipeline window [t_start - D1, t_end + D2] (the candidate set); all pairs as a check.

Tests (plan, section 0):
  I1 P(suc | s=1, h=1) vs P(suc | s=0, h=1), by stratum. Copying from Lattes: the first close to 1.
  I2 per h=1 copy, Jaccard between the declared set and the Sucupira set. Copying: mass at 1.
  I3 Sucupira links in h=1 copies that neither the owner nor a sibling declared.
  I4 three lists (owner, sibling, Sucupira) where a sibling (another member of J with a matched copy that declares
     something, who also signs the article) exists: odds ratios owner x Sucupira | sibling and sibling x Sucupira | owner
     (Mantel-Haenszel, bootstrap over projects J).
  I5 I1 and I2 by program; programs that look like "imports the link" are flagged.
Also: coverage of the coarse matching (preview of pending items 1 and 3).

Outputs: results/sucupira/indep_*.csv; $DATA_DIR/sucupira/universe.pkl, proj_copy_match.pkl
Usage: python robustness/suc2_independence.py [--sim 0.9] [--B 200]
"""
from linkage import config as cfg
import argparse, difflib, os, time
import duckdb, numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--sim", type=float, default=0.9); ap.add_argument("--B", type=int, default=200)
a = ap.parse_args()
D = cfg.D; S = f"{D}/sucupira"; R = cfg.results("sucupira"); D1, D2 = cfg.D1, cfg.D2
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 100)
def show(name, df): df.to_csv(f"{R}/indep_{name}.csv", index=False); print(f"\n=== {name}\n{df.round(4).to_string(index=False)}", flush=True)
for f in ("teachers", "productions", "links", "projects", "article_dois"):
    if not os.path.exists(f"{S}/{f}.csv.gz"): raise SystemExit(f"missing {S}/{f}.csv.gz: run robustness/suc1_extract.py")

test = cfg.test_ids()
con = duckdb.connect(); con.execute(f"pragma threads={cfg.THREADS}")
con.execute(f"attach '{D}/linkage.duckdb' as L (read_only)")
NORM = "trim(regexp_replace(lower(strip_accents(coalesce({c}, ''))), '[^a-z0-9]+', ' ', 'g'))"
DOI = "regexp_extract(lower(coalesce({c}, '')), '10\\.[0-9]{{4,9}}/[^\\s?#]+')"
RC = "header=true, all_varchar=true, sample_size=-1"

# ---------------- Sucupira side ----------------
con.execute(f"""create table teach as select distinct id_pessoa, lattes from read_csv('{S}/teachers.csv.gz', {RC})""")
con.execute(f"""create table links as select try_cast(id_producao as bigint) id_producao, try_cast(ano as int) ano_base,
  id_programa, nullif(id_projeto, '') id_projeto from read_csv('{S}/links.csv.gz', {RC})""")
con.execute(f"""create table prod as
  select try_cast(id_producao as bigint) id_producao, try_cast(ano_base as int) ano_base, try_cast(ano as int) pyear,
         {NORM.format(c='titulo')} tn, {DOI.format(c='doi')} doi, unnest(string_split(authors_lattes, ' ')) lattes
  from read_csv('{S}/productions.csv.gz', {RC})""")
con.execute("create table prodl as select p.*, l.id_programa, l.id_projeto from prod p join links l using (id_producao, ano_base)")
con.execute(f"""create table projy as select id_projeto, try_cast(ano as int) ano_base, id_programa, nome,
  try_cast(regexp_extract(coalesce(inicio, ''), '(19|20)[0-9]{{2}}') as int) start_year, members
  from read_csv('{S}/projects.csv.gz', {RC})""")
con.execute(f"""create table proj as select id_projeto, any_value(id_programa) id_programa, arg_max(nome, ano_base) nome,
  {NORM.format(c='arg_max(nome, ano_base)')} sn, arg_max(start_year, ano_base) start_year, list(distinct ano_base) yrs
  from projy group by id_projeto""")
con.execute("""create table pmem as select distinct p.id_projeto, t.lattes
  from (select id_projeto, split_part(unnest(string_split(coalesce(members, ''), ';')), ':', 1) id_pessoa from projy) p
  join teach t using (id_pessoa)""")
log("productions x owner:", con.execute("select count(*) from prodl").fetchall()[0][0],
    "| projects:", con.execute("select count(*) from proj").fetchall()[0][0], "| project x member:", con.execute("select count(*) from pmem").fetchall()[0][0])

# ---------------- article <-> production (coarse) ----------------
con.execute(f"create table art as select aid, lattes, pub_year, {NORM.format(c='title')} tn from L.dev_art")
con.execute(f"""create table adoi as select s.aid, d.lattes, {DOI.format(c='d.doi')} doi
  from read_csv('{S}/article_dois.csv.gz', {RC}) d join L.art_seq s on s.lattes = d.lattes and s.seq = try_cast(d.seq as int)""")
con.execute("""create table amatch as
  select a.aid, a.lattes, a.pub_year, p.id_producao, p.ano_base, p.id_programa, p.id_projeto, 'title' via
  from art a join prodl p on p.lattes = a.lattes and p.tn = a.tn and abs(a.pub_year - p.pyear) <= 1 where length(a.tn) >= 15
  union
  select a.aid, a.lattes, a.pub_year, p.id_producao, p.ano_base, p.id_programa, p.id_projeto, 'doi' via
  from adoi d join art a using (aid) join prodl p on p.lattes = d.lattes and p.doi = d.doi where d.doi <> ''""")
cov = con.execute("""
  with docs as (select distinct lattes from teach),
       base as (select a.aid from art a join docs using (lattes) where a.pub_year between 2013 and 2024),
       m as (select aid, bool_or(via = 'title') t, bool_or(via = 'doi') d, bool_or(id_projeto is not null) lk from amatch group by aid)
  select count(*) articles_docentes_2013_2024, avg((m.aid is not null)::int) matched, avg(coalesce(m.t, false)::int) by_title,
         avg(coalesce(m.d, false)::int) by_doi, avg(coalesce(m.lk, false)::int) matched_with_project
  from base left join m using (aid)""").fetchdf()
show("coverage_articles", cov)

# ---------------- project <-> owner copy (coarse, p07 criterion) ----------------
con.execute("""create table cop as select pid, lattes, t_start, t_end_imp, coalesce(owner_is_lead, false) lead,
  split_part(pid, '|', 2) nn from L.dev_proj""")
# only (J, owner) where the owner has some matched article in J's program
con.execute("""create table jl as select distinct m.id_projeto, m.lattes, p.sn, p.start_year, p.id_programa
  from pmem m join proj p using (id_projeto)
  where exists (select 1 from amatch x where x.lattes = m.lattes and x.id_programa = p.id_programa)""")
cand = con.execute("""select j.id_projeto, j.lattes, j.sn, j.start_year, c.pid, c.nn, c.t_start from jl j join cop c using (lattes)
  where c.nn = j.sn or abs(c.t_start - j.start_year) <= 1""").fetchdf()
log(f"(project, owner) pairs: {con.execute('select count(*) from jl').fetchall()[0][0]} | candidate copies: {len(cand)}")
def ratio(x, y):
    m = difflib.SequenceMatcher(None, x, y)
    return m.ratio() if m.real_quick_ratio() >= a.sim and m.quick_ratio() >= a.sim else 0.0
cand["sim"] = [1.0 if x == y else ratio(x, y) for x, y in zip(cand.sn, cand.nn)]
cand["exact"] = cand.sn == cand.nn
cand["same_year"] = cand.t_start == cand.start_year
cand["p07"] = (cand.sim >= a.sim) & cand.same_year
cand["pm1"] = (cand.sim >= a.sim) & ((cand.t_start - cand.start_year).abs() <= 1)
cand["exact_any_year"] = cand.exact
pcm = cand[cand.p07 | cand.pm1 | cand.exact_any_year]
pcm.to_pickle(f"{S}/proj_copy_match.pkl")
jl_n = con.execute("select count(*) from jl").fetchall()[0][0]
g = pcm.groupby(["id_projeto", "lattes"])
show("coverage_projects", pd.DataFrame([{"(project, owner) pairs": jl_n,
      **{f"matched {k}": g[k].any().sum() / jl_n for k in ("exact", "p07", "pm1", "exact_any_year")},
      "p07 with 2+ copies": (g.p07.sum() >= 2).sum() / max(g.p07.any().sum(), 1)}]))

# ---------------- universe U ----------------
con.register("pm", pcm[pcm.p07][["id_projeto", "lattes", "pid"]])
con.execute(f"""create table u0 as
  select m.aid, pm.pid, m.lattes, pm.id_projeto J, p.id_programa, m.pub_year, (m.id_projeto = pm.id_projeto) suc
  from pm join proj p using (id_projeto)
  join amatch m on m.lattes = pm.lattes and m.id_programa = p.id_programa and list_contains(p.yrs, m.ano_base)""")
con.execute(f"""create table U as
  select u.aid, u.pid, any_value(u.lattes) lattes, list(distinct u.J) Js, any_value(u.id_programa) id_programa,
         any_value(u.pub_year) pub_year, bool_or(coalesce(u.suc, false)) suc,
         (d.aid is not null) s, (h.pid is not null) h, any_value(c.t_start) t_start, any_value(c.lead) lead,
         (any_value(u.pub_year) between any_value(c.t_start) - {D1} and any_value(c.t_end_imp) + {D2}) in_window
  from u0 u join cop c using (pid)
  left join L.decl d on d.aid = u.aid and d.pid = u.pid
  left join (select distinct pid from L.decl) h on h.pid = u.pid
  group by u.aid, u.pid, d.aid, h.pid""")
U = con.execute("select * from U").fetchdf()
assert not (set(U.lattes) & test), "universe contains a test CV"
U.to_pickle(f"{S}/universe.pkl")
log(f"universe: {len(U)} pairs | in window {U.in_window.mean():.3f} | suc {U.suc.mean():.3f} | s {U.s.mean():.4f} | h {U.h.mean():.3f}")
U["period"] = np.where(U.t_start < 2010, "up to 2009", "2010+")
U["coord"] = np.where(U.lead, "coordinator", "member")
U["pub"] = pd.cut(U.pub_year, [0, 2016, 2020, 3000], labels=["2013-16", "2017-20", "2021-24"]).astype(str)

# ---------------- I1 ----------------
def i1(d):
    d1 = d[d.s]; d0 = d[~d.s]; ps1 = d1.suc.mean() if len(d1) else np.nan; ps0 = d0.suc.mean() if len(d0) else np.nan
    return dict(pairs=len(d), declared=len(d1), copies=d.pid.nunique(), **{"P(suc|s=1)": ps1, "P(suc|s=0)": ps0,
                "ratio": ps1 / ps0 if ps0 else np.nan, "P(s=1|suc)": d[d.suc].s.mean() if d.suc.any() else np.nan})
W = U[U.in_window]; H = W[W.h]
rows = [dict(subset="h=1, in window", stratum="all", value="all", **i1(H)),
        dict(subset="h=1, all pairs", stratum="all", value="all", **i1(U[U.h])),
        dict(subset="h=0, in window", stratum="all", value="all", **i1(W[~W.h]))]
for st in ("period", "coord", "pub"):
    for v, d in H.groupby(st): rows.append(dict(subset="h=1, in window", stratum=st, value=v, **i1(d)))
show("I1_agreement", pd.DataFrame(rows))

# ---------------- I2 ----------------
def jac(d):
    D_ = set(d.aid[d.s]); S_ = set(d.aid[d.suc]); u_ = D_ | S_
    return pd.Series(dict(n=len(u_), jac=len(D_ & S_) / len(u_) if u_ else np.nan, s_in_suc=D_ <= S_ if D_ else np.nan))
jc = H.groupby("pid").apply(jac).reset_index().merge(H.groupby("pid").id_programa.first().reset_index(), on="pid")
j2 = jc[jc.n >= 2]
show("I2_jaccard", pd.DataFrame([{"h=1 copies with >= 2 articles in D or S": len(j2), "mean Jaccard": j2.jac.mean(),
      "share Jaccard = 1": (j2.jac == 1).mean(), "share Jaccard = 0": (j2.jac == 0).mean(),
      "share declared set inside Sucupira set": j2.s_in_suc.astype(float).mean()}]))

# ---------------- I4 (siblings) and I3 ----------------
con.register("pm_all", pcm[pcm.p07][["id_projeto", "lattes", "pid"]].rename(columns={"id_projeto": "J"}))
con.execute("create table UJ as select aid, pid, lattes, unnest(Js) J, s, h, suc, in_window from U")
sib = con.execute("""
  select u.aid, u.pid, u.J, max((d.aid is not null)::int) sib_s
  from UJ u join art a0 on a0.aid = u.aid
  join pm_all m on m.J = u.J and m.lattes <> u.lattes
  join (select distinct pid from L.decl) hf on hf.pid = m.pid
  join art a2 on a2.lattes = m.lattes and a2.tn = a0.tn
  left join L.decl d on d.pid = m.pid and d.aid = a2.aid
  where u.h and u.in_window group by u.aid, u.pid, u.J""").fetchdf()
T = sib.merge(U[["aid", "pid", "s", "suc"]], on=["aid", "pid"])
T["o"] = T.s.astype(int); T["sb"] = T.sib_s.astype(int); T["sc"] = T.suc.astype(int)
def mh(df, x, y, z):
    num = den = 0.0
    for _, g_ in df.groupby(z):
        n = len(g_); a_ = ((g_[x] == 1) & (g_[y] == 1)).sum() + .5; b_ = ((g_[x] == 1) & (g_[y] == 0)).sum() + .5
        c_ = ((g_[x] == 0) & (g_[y] == 1)).sum() + .5; d_ = ((g_[x] == 0) & (g_[y] == 0)).sum() + .5
        num += a_ * d_ / (n + 2); den += b_ * c_ / (n + 2)
    return num / den if den else np.nan
rng = np.random.default_rng(cfg.SEED)
out = {}
if len(T) >= 20:
    ix = T.groupby("J").indices; Ls = list(ix)
    for name, (x, y, z) in {"OR owner x Sucupira | sibling": ("o", "sc", "sb"), "OR sibling x Sucupira | owner": ("sb", "sc", "o"),
                            "OR owner x sibling | Sucupira": ("o", "sb", "sc")}.items():
        est = mh(T, x, y, z); bs = []
        for _ in range(a.B):
            bs.append(mh(T.iloc[np.concatenate([ix[k] for k in rng.choice(Ls, len(Ls))])], x, y, z))
        out[name] = dict(OR=est, lo=np.nanquantile(bs, .025), hi=np.nanquantile(bs, .975))
    show("I4_counts", T.groupby(["o", "sb", "sc"]).size().rename("pairs").reset_index())
    show("I4_odds_ratios", pd.DataFrame(out).T.reset_index().rename(columns={"index": "association"}).assign(pairs=len(T), projects=len(Ls)))
else:
    print(f"\nI4: only {len(T)} pairs with a sibling: skipped")
HS = H[H.suc].merge(sib.groupby(["aid", "pid"]).sib_s.max().reset_index(), on=["aid", "pid"], how="left")
show("I3_suc_only", pd.DataFrame([{"Sucupira links in h=1 copies (window)": len(HS), "owner did not declare": (~HS.s).mean(),
      "neither owner nor sibling declared": ((~HS.s) & (HS.sib_s.fillna(0) == 0)).mean(),
      "has a sibling (I4 universe)": HS.sib_s.notna().mean()}]))

# ---------------- I5 by program ----------------
pr = H.groupby("id_programa").apply(lambda d: pd.Series(i1(d))).reset_index()
pr = pr.merge(j2.groupby("id_programa").agg(copies_j=("jac", "size"), jac1=("jac", lambda v: (v == 1).mean())).reset_index(),
              on="id_programa", how="left")
pr["imports_link"] = (pr.declared >= 10) & (pr["P(suc|s=1)"] >= 0.9) & (pr.copies_j.fillna(0) >= 5) & (pr.jac1.fillna(0) >= 0.5)
pr.to_csv(f"{R}/indep_I5_programs.csv", index=False)
fl = pr[pr.imports_link]
show("I5_summary", pd.DataFrame([{"programs with h=1 pairs": len(pr), "programs with >= 10 declared pairs": int((pr.declared >= 10).sum()),
      "flagged 'imports the link'": len(fl), "share of declared pairs in flagged programs": fl.declared.sum() / max(pr.declared.sum(), 1),
      "P(suc|s=1) in >=10-declared programs, median": pr[pr.declared >= 10]["P(suc|s=1)"].median(),
      "IQR low": pr[pr.declared >= 10]["P(suc|s=1)"].quantile(.25), "IQR high": pr[pr.declared >= 10]["P(suc|s=1)"].quantile(.75)}]))
log("tables in", R)
