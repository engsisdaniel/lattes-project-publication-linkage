"""Stability test of the project ranking under the uncertainty of the article→project link.

Question: does the uncertainty left in pi_ij change the position of the projects in the ranking that the thesis consumes?
Imitated pipeline (Daniel's figure): linked articles (0 or more projects, D1) → article score → split credit
and aggregate → project score (sum or mean of the top 3) → position.

STAND-IN FOR THE ARTICLE SCORE (novelty/adoption does not exist here):
  --score lognormal (default): fixed score per article, drawn once from LogNormal(0, 1.2), skewness similar to that of
      citations, independent of pi. Fixed across draws: only the link varies. Three seeds (--seeds) to see whether the
      result depends on the drawn score.
  --score unit: every article is worth 1 (sum = article count; the mean of the top 3 becomes almost degenerate).
Credit: an article linked to n projects in a draw gives score/n to each. Mean of the top 3 = sum of the 3 largest / 3
(a project with fewer than 3 articles is padded with zero).

Unit: the project record in each member's CV (pid), since the sample does not have the final deduplication (D5).
Version on the deduplicated project (--projects cluster, D5: clusters of the deduplicated projects with up to --cap researchers,
linkage/entity.py; or --projects FILE.csv, columns pid,project): the copies of the same project become one unit;
an article linked to several copies of the same project counts once, with weight 1 - prod(1 - w) (in a draw, the maximum).
With 'cluster' the articles are also deduplicated across CVs (normalized title and year; generic titles are not merged).
A copy without a cluster (or without a row in the file) stays as its own project.
Only projects with some candidate enter (those without candidates are tied at zero in every scenario).

Scenarios:
  MC      each undeclared pair ~ Bernoulli(pi) (posterior, out of fold, D4); declared by the owner = 1. B draws.
  frac    deterministic weighted sum (D3): expected credit.
  decl    declared only (the ranking that exists today).
  bands   declared or pi>=0.7 is worth 1; 0.1<=pi<0.7 enters with weight pi; pi<0.1 stays out.
  Gamma   odds of pi of the undeclared multiplied by Gamma in {0.5; 2} (systematic calibration error; SI-1 violated).
  dilig   declared pairs also with (prior) pi, without the forced 1: measures how much the ranking rewards those who declare.
  other pi  the fractional ranking with each available pi_* column (range of k and recalibration).

Measures: Kendall tau-b between draws and between scenarios; overlap of the top decile; width of the 95% interval
of the percentile position per project, by size (expected articles) and by start period; shift relative to the
declared-only ranking by period (recent projects declare less).
Note: Kendall between draws measures only the noise of drawing links given pi; the systematic error of pi shows up in
Gamma, in the pi columns and in the comparison with 'decl'. The thesis's final position mixes other metrics, so
this is the worst case (the component alone).

Outputs: results/ranking/<pi>/*.csv
Usage: python robustness/ranking_stability.py [--pi k0.8_cal] [--B 500]
"""
from linkage import config as cfg
import argparse, os, warnings
import duckdb, numpy as np, pandas as pd
from scipy.stats import kendalltau, rankdata
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--pi", default="k0.8_cal", help="suffix: uses post_<pi> (posterior) and pi_<pi> (prior)")
ap.add_argument("--B", type=int, default=500); ap.add_argument("--kendall_pairs", type=int, default=200)
ap.add_argument("--score", default="lognormal", choices=["lognormal", "unit"])
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--projects", default="", help="'cluster' (deduplicated projects of p02, D5) or a CSV pid,project: ranking on the deduplicated project")
ap.add_argument("--cap", type=int, default=20, help="with --projects cluster: largest cluster (development researchers) that becomes one project")
a = ap.parse_args()
D = cfg.D; N = cfg.SAMPLE; AM = cfg.label(N)
R = f"{cfg.RES}/ranking/{a.pi}_{a.score}" + ("_dedup" if a.projects else ""); os.makedirs(R, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def show(name, df): df.to_csv(f"{R}/{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)

o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")
if os.path.exists(cfg.test_file()):
    test = cfg.test_ids()
    assert not (set(o.lattes) & test), "sample contains a test CV"
PRI = f"pi_{a.pi}"; POS = f"post_{a.pi}" if f"post_{a.pi}" in o else PRI
print(f"pi used for the undeclared: {POS} | prior (diligence variant): {PRI}")
PI_COLS = [c for c in o.columns if c.startswith("pi_")]
o = o[["aid", "pid", "lattes", "declared", "h"] + sorted(set(PI_COLS + [POS]))].reset_index(drop=True)
dec = o.declared.values.astype(bool)
g, pids = pd.factorize(o.pid); NP = len(pids)
ai, aids = pd.factorize(o.aid); NA = len(aids)
print(f"pairs {len(o)} | articles {NA} | project records {NP} | researchers {o.lattes.nunique()} | declared {dec.sum()}")

con = cfg.duckdb_con()
pj = con.execute("select pid, t_start from dev_proj").fetchdf().drop_duplicates("pid").set_index("pid").t_start
start = pd.Series(pids).map(pj).values.astype(float)
PERIODS = ["up to 1999", "2000–09", "2010–19", "2020+"]
period = pd.cut(start, [-np.inf, 1999, 2009, 2019, np.inf], labels=PERIODS).astype(str)
period[np.isnan(start)] = "no date"
h_proj = pd.Series(o.h.values).groupby(g).max().reindex(range(NP)).values
aggregate = lambda w: w
if a.projects:   # ranking on the deduplicated project
    if a.projects == "cluster":
        from linkage.entity import project_map, article_key
        mp = project_map(o.pid, D, a.cap)
        # the same article in two members' CVs is one article (its credit is split once among its projects)
        ai, aids = pd.factorize(article_key(o.aid)); NA = len(aids)
        print(f"articles across CVs: {NA}")
    else:
        mp = pd.read_csv(a.projects, dtype=str).drop_duplicates("pid").set_index("pid").project
    proj_pair = o.pid.map(mp)
    print(f"copies with a deduplicated project in the file: {o.pid.drop_duplicates().isin(mp.index).mean():.3f}")
    gp, projs = pd.factorize(proj_pair.fillna(o.pid)); NPJ = len(projs)
    rec2proj = pd.Series(gp).groupby(g).first().reindex(range(NP)).values
    u, uk = pd.factorize(ai.astype(np.int64) * NPJ + gp)
    def aggregate(w): return 1 - np.exp(np.bincount(u, np.log1p(-np.clip(w, 0, 1 - 1e-12)), len(uk)))
    start = pd.Series(start).groupby(rec2proj).min().reindex(range(NPJ)).values
    h_proj = pd.Series(h_proj).groupby(rec2proj).max().reindex(range(NPJ)).values
    period = pd.cut(start, [-np.inf, 1999, 2009, 2019, np.inf], labels=PERIODS).astype(str)
    period[np.isnan(start)] = "no date"
    ai, g, NP = (uk // NPJ).astype(np.int64), (uk % NPJ).astype(np.int64), NPJ
    print(f"deduplicated projects: {NP} | article-project pairs: {len(uk)}")

def odds(p, G): return G * p / (1 - p + G * p)

def scores(w, sc):
    """w: link weight per pair (0/1 in a draw, or a fraction). Credit split by n (sum of the article's weights)."""
    w = aggregate(w)
    n = np.bincount(ai, weights=w, minlength=NA); n[n == 0] = 1
    v = w * sc[ai] / n[ai]
    total = np.bincount(g, weights=v, minlength=NP)
    order = np.lexsort((-v, g)); gs = g[order]
    g_start = np.searchsorted(gs, np.arange(NP)); pos = np.arange(len(gs)) - g_start[gs]
    m = pos < 3
    top3 = np.bincount(gs[m], weights=v[order][m], minlength=NP) / 3
    return total, top3

def pct(x): return rankdata(-x, method="average") / len(x)          # 0 = top
def tau(x, y): return kendalltau(x, y, variant="b")[0]
def top10(x, y):
    k = max(int(0.1 * len(x)), 1); A = set(np.argsort(-x)[:k]); B = set(np.argsort(-y)[:k]); return len(A & B) / k

p_pos = np.where(dec, 1.0, o[POS].values); p_pri = o[PRI].values
size = np.bincount(g, weights=aggregate(p_pos), minlength=NP)                 # expected articles per record
size_band = pd.cut(size, [-np.inf, 1, 3, 10, np.inf], labels=["<1", "1–3", "3–10", "10+"]).astype(str)
print(f"expected articles per record: median {np.median(size):.2f} | p90 {np.quantile(size, .9):.2f}")

AGG = ["sum", "top3"]
RES_K, RES_C, RES_POS, RES_SHIFT = [], [], [], []
for sd in range(a.seeds):
    rng = np.random.default_rng(20261213 + sd)
    sc = rng.lognormal(0, 1.2, NA) if a.score == "lognormal" else np.ones(NA)
    # --- deterministic scenarios
    det = {"frac": scores(p_pos, sc), "decl": scores(dec.astype(float), sc),
           "bands": scores(np.where(dec | (p_pos >= 0.7), 1.0, np.where(p_pos >= 0.1, p_pos, 0.0)), sc),
           "dilig": scores(p_pri, sc)}
    for G in (0.5, 2.0): det[f"Gamma{G}"] = scores(np.where(dec, 1.0, odds(o[POS].values, G)), sc)
    for c in PI_COLS:
        if c != PRI: det[f"frac_{c}"] = scores(np.where(dec, 1.0, o[c].values), sc)
    # --- Monte Carlo
    S = {k: np.empty((a.B, NP)) for k in AGG}
    for b in range(a.B):
        w = np.where(dec, 1.0, (rng.random(len(o)) < p_pos).astype(float))
        s_, t_ = scores(w, sc); S["sum"][b] = s_; S["top3"][b] = t_
    for j, k in enumerate(AGG):
        M = S[k]; PC = np.apply_along_axis(pct, 1, M)
        pairs = rng.choice(a.B, (a.kendall_pairs, 2))
        tk = np.array([tau(M[i], M[l]) for i, l in pairs if i != l]); tt = np.array([top10(M[i], M[l]) for i, l in pairs if i != l])
        med = np.median(M, 0)
        RES_K.append(dict(seed=sd, aggregation=k, scenario="MC×MC", kendall_med=np.median(tk), kendall_p05=np.quantile(tk, .05),
                          top10_med=np.median(tt)))
        mt = size >= 1                                                 # only records with at least 1 expected article
        tk1 = np.array([tau(M[i][mt], M[l][mt]) for i, l in pairs if i != l])
        RES_K.append(dict(seed=sd, aggregation=k, scenario=f"MC×MC size>=1 only ({mt.sum()} rec.)", kendall_med=np.median(tk1),
                          kendall_p05=np.quantile(tk1, .05), top10_med=np.nan))
        for name, v in det.items():
            RES_C.append(dict(seed=sd, aggregation=k, scenario=name, kendall_vs_frac=tau(det["frac"][j], v[j]),
                              kendall_vs_MCmedian=tau(med, v[j]), top10_vs_frac=top10(det["frac"][j], v[j])))
        width = np.quantile(PC, .975, 0) - np.quantile(PC, .025, 0)
        df = pd.DataFrame(dict(width=width, size=size_band, period=period, h=h_proj))
        for col in ["size", "period", "h"]:
            for v_, d_ in df.groupby(col):
                RES_POS.append(dict(seed=sd, aggregation=k, breakdown=col, level=v_, records=len(d_), CI95_width_med=d_.width.median(),
                                    CI95_width_p90=d_.width.quantile(.9), frac_width_above_0_2=(d_.width > 0.2).mean()))
        RES_POS.append(dict(seed=sd, aggregation=k, breakdown="all", level="all", records=len(df), CI95_width_med=df.width.median(),
                            CI95_width_p90=df.width.quantile(.9), frac_width_above_0_2=(df.width > 0.2).mean()))
        # shift: median MC percentile position − position with declared only (negative = moves up)
        d = np.median(PC, 0) - pct(det["decl"][j]); dg = det["dilig"][j]
        dd = pd.DataFrame(dict(d=d, period=period, h=h_proj, dil=pct(dg) - pct(det["frac"][j])))
        for col in ["period", "h"]:
            for v_, d_ in dd.groupby(col):
                RES_SHIFT.append(dict(seed=sd, aggregation=k, breakdown=col, level=v_, records=len(d_),
                                      shift_vs_decl_med=d_.d.median(), shift_vs_decl_abs_med=d_.d.abs().median(),
                                      shift_dilig_med=d_.dil.median()))
    print(f"seed {sd} done", flush=True)

def summarize(L, keys):
    df = pd.DataFrame(L); num = [c for c in df.columns if c not in keys + ["seed"]]
    return df.groupby(keys, sort=False)[num].agg(["mean", "min", "max"]) if a.seeds > 1 else df.set_index(keys)[num]
show("kendall_between_draws", summarize(RES_K, ["aggregation", "scenario"]))
show("kendall_between_scenarios", summarize(RES_C, ["aggregation", "scenario"]))
show("position_interval", summarize(RES_POS, ["aggregation", "breakdown", "level"]))
show("shift", summarize(RES_SHIFT, ["aggregation", "breakdown", "level"]))
print("\nReading: percentile position 0 = top; width 0.2 = the project may land anywhere within a 20% band of the ranking."
      "\nNegative shift = the project moves up when the inferred links enter (vs declared only).")
