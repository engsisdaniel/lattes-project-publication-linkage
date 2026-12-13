"""p11: three-band assignment for the applied pipeline: assign (pi >= t_high), fractional (carries pi, D3), do not assign (pi < t_low).

Uses only what already exists: out-of-fold prior pi by researcher (p08, D4), declarations of the owner and of the sibling copies (p07).
Evaluation against the declaration only in the records that filled the field (h = 1). Since the declaration is incomplete (k < 1),
the measured precision is a lower bound; the column 'prec_corr' divides by the siblings' k (0.45, an upper bound of k; without FAPESP),
capped at 1, and is only indicative (SI-1 violated).
In the real pipeline, the pair declared by the researcher is assigned directly, and the others use the posterior (post_*).
Outputs: $RESULTS_DIR/bands/<tag><pi>/*.csv
Usage: python pipeline/p11_bands.py [--pi pi_k0.8_cal] [--B 200]
"""
from linkage import config as cfg
import argparse, os, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--pi", default="pi_k0.8_cal"); ap.add_argument("--B", type=int, default=200)
ap.add_argument("--k", type=float, default=0.45); ap.add_argument("--tag", default="")
a = ap.parse_args(); P = a.pi
D = cfg.D; N = cfg.SAMPLE; AM = cfg.label(N); R = f"{cfg.RES}/bands/{a.tag}{P}"; os.makedirs(R, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def show(name, df): df.to_csv(f"{R}/{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)

o = pd.read_pickle(f"{D}/pi_pu_{a.tag}{AM}.pkl")[["aid", "pid", "lattes", "declared", "h", "team_n", P]]
sib = pd.read_pickle(f"{D}/decl_siblings_pu_{AM}.pkl")[["aid", "pid"]].drop_duplicates()
o = o.merge(sib.assign(sibling=True), on=["aid", "pid"], how="left"); o["sibling"] = o.sibling.fillna(False).astype(bool)
o["s_or"] = o.declared.astype(bool) | o.sibling
sib_pids = set(sib.pid); pi = o[P].values
print(f"pairs {len(o)} | articles {o.aid.nunique()} | records {o.pid.nunique()} | researchers {o.lattes.nunique()}")
HIGHS, LOWS = [0.5, 0.6, 0.7, 0.8, 0.9], [0.05, 0.1, 0.2]
rng = np.random.default_rng(20261213)

# ---------------- 1. distribution of the articles by band (every article of the sample) ----------------
amax = o.groupby("aid")[P].max()
L = []
for th in HIGHS:
    for tl in LOWS:
        L.append(dict(t_high=th, t_low=tl, articles_assign=(amax >= th).mean(), articles_fractional=((amax < th) & (amax >= tl)).mean(),
                      articles_no_assign=(amax < tl).mean(),
                      pairs_assigned_per_assigned_article=(o[pi >= th].groupby("aid").size().mean())))
show("bands_articles", pd.DataFrame(L).set_index(["t_high", "t_low"]))

# ---------------- 2. precision and coverage of the "assign" band (records h = 1) ----------------
h1 = o[o.h == 1]; y = h1.declared.values.astype(int); s = h1[P].values; lat = h1.lattes.values
grp = pd.Series(np.arange(len(h1))).groupby(lat).indices
def prec_rec(ix, t):
    m = s[ix] >= t; yy = y[ix]
    return (yy[m].mean() if m.any() else np.nan), (yy[m].sum() / max(yy.sum(), 1)), m.mean()
L = []
for th in HIGHS:
    pr, rc, fr = prec_rec(np.arange(len(h1)), th)
    bs = []
    for _ in range(a.B):
        ix = np.concatenate([grp[l] for l in rng.choice(list(grp.keys()), len(grp))])
        bs.append(prec_rec(ix, th)[0])
    sub = h1[h1.pid.isin(sib_pids)]; mi = sub[P].values >= th
    L.append(dict(t_high=th, pairs_assigned=int((s >= th).sum()), frac_pairs=fr, precision_vs_declaration=pr,
                  CI95_lo=np.nanquantile(bs, .025), CI95_hi=np.nanquantile(bs, .975),
                  prec_corr=min(pr / a.k, 1.0), recall_of_declarations=rc,
                  precision_owner_or_sibling=sub.s_or.values[mi].mean() if mi.any() else np.nan, pairs_with_sibling=int(mi.sum())))
show("precision_assign_h1", pd.DataFrame(L).set_index("t_high"))

# ---------------- 3. fractional band: is the carried pi calibrated? (records h = 1) ----------------
# With h = 1, E[s] = k * P(y=1 | x, h=1). Compare the sum of pi with declared / k, by pi decile (only pairs outside the 'assign' band).
fx = h1[(h1[P] < 0.7) & (h1[P] >= 0.05)].copy()
fx["decile"] = pd.qcut(fx[P], 10, duplicates="drop")
cal = fx.groupby("decile", observed=True).agg(pairs=(P, "size"), mean_pi=(P, "mean"), declared_rate=("declared", "mean"))
cal["declared_rate_over_k"] = cal.declared_rate / a.k
show("calibration_fractional_h1", cal)
print(f"\nsum of pi in the fractional band (h=1): {fx[P].sum():.0f} | declared: {fx.declared.sum()} | declared/k: {fx.declared.sum() / a.k:.0f}")

# ---------------- 4. article level: is the assigned project the declared one? ----------------
L = []
dec_art = h1.groupby("aid").declared.max()
for th in HIGHS:
    top = h1.sort_values(P, ascending=False).drop_duplicates("aid")
    top = top[top[P] >= th]
    top = top[top.aid.isin(dec_art[dec_art == 1].index)]          # articles with some declaration: is the top one declared?
    L.append(dict(t_high=th, declared_articles_with_assignment=len(top), top_hit=top.declared.mean() if len(top) else np.nan,
                  frac_of_declared_articles=len(top) / max((dec_art == 1).sum(), 1)))
show("hit_per_declared_article", pd.DataFrame(L).set_index("t_high"))

# ---------------- 5. where it fails: with and without a team coauthor-member (records h = 1) ----------------
# The three references (owner, sibling, FAPESP) under-represent links without a shared team (SI-1 violated twice):
# the precision of the "no team" group is the most uncertain and the most likely to be under/overestimated.
L = []
for name, m_ in [("with coauthor-member", h1.team_n > 0), ("without coauthor-member", h1.team_n == 0)]:
    sub = h1[m_]
    for th in (0.5, 0.7):
        mk = sub[P] >= th
        L.append(dict(group=name, t_high=th, pairs=len(sub), declared=int(sub.declared.sum()), assigned=int(mk.sum()),
                      precision=sub.declared[mk].mean() if mk.any() else np.nan,
                      recall=sub.declared[mk].sum() / max(sub.declared.sum(), 1)))
show("precision_by_team_h1", pd.DataFrame(L).set_index(["group", "t_high"]))
