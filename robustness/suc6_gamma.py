"""suc6_gamma: size of the SI-1 violation measured on the Sucupira positives, to set the Gamma of p09 (decision 1a, 2026-12-14).

p09 lets the completeness of each pair lie in [k / G, G k]; its band has ratio G^2 between the most and the least declared
pairs, so G = sqrt(k_max / k_min). Here k along an axis of x is P(s=1 | Sucupira hp, h=1) per bin (= prec x k; a constant
precision cancels in the ratio). Researchers of the PU sample are excluded: their Sucupira pairs recalibrate pi
(p08 --ext-pos), so Gamma comes from other researchers (no circularity).

Axes (only those available outside the PU sample): d_start = publication year - project start (bins by value, <=0 .. 5+,
which set the suggested Gamma; and the terciles used in p10), window (start <= publication <= start + 3 against later), period of the start, coordinator.
If precision falls with d_start (umbrella projects attach late articles), the ratio overstates the k ratio: G is then an
upper value. CI by bootstrap over Sucupira projects.

Outputs: results/sucupira/gamma_*.csv; suggested --gammas for p09.
Usage: python robustness/suc6_gamma.py [--B 500]
"""
from linkage import config as cfg
import argparse, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--B", type=int, default=500)
a = ap.parse_args()
D = cfg.D; S = f"{D}/sucupira"; R = cfg.results("sucupira"); AM = cfg.label()
pd.set_option("display.width", 250)
def show(name, df): df.to_csv(f"{R}/gamma_{name}.csv", index=False); print(f"\n=== {name}\n{df.round(4).to_string(index=False)}", flush=True)
if not os.path.exists(f"{S}/pairs_main.pkl"): raise SystemExit("missing pairs_main.pkl: run robustness/suc4_precision.py")
U = pd.read_pickle(f"{S}/pairs_main.pkl")
assert not (set(U.lattes) & cfg.test_ids())
pu = f"{D}/pairs_pu_{AM}.pkl"
excl = set(pd.read_pickle(pu).lattes.unique()) if os.path.exists(pu) else set()
H = U[U.h & U.suc_main & U.band.eq("1-5") & ~U.lattes.isin(excl)].copy()
print(f"Sucupira hp pairs in h=1 copies: {len(H)} | projects {H.J.nunique()} | PU-sample researchers excluded: {len(excl)}", flush=True)
if len(H) < 100: raise SystemExit("too few Sucupira hp pairs outside the PU sample")
H["d_start"] = H.pub_year.astype(float) - H.t_start.astype(float)
H["d_start bin"] = pd.cut(H.d_start, [-99, 0, 1, 2, 4, 99], labels=["<=0", "1", "2", "3-4", "5+"]).astype(str)   # by value (years tie)
H["d_start tercile"] = pd.qcut(H.d_start.rank(method="first"), 3, labels=["T1", "T2", "T3"]).astype(str)
H["window"] = np.where(H.d_start <= 3, "start..start+3", "later")
H["period"] = np.where(H.t_start < 2010, "up to 2009", "2010+")
H["coord"] = np.where(H.lead.fillna(False).astype(bool), "coordinator", "member")
rng = np.random.default_rng(cfg.SEED); ix = H.groupby("J").indices; L = list(ix)
boots = [H.iloc[np.concatenate([ix[j] for j in rng.choice(L, len(L))])] for _ in range(a.B)]

rows, gr = [], []
for ax in ("d_start bin", "d_start tercile", "window", "period", "coord"):
    t = H.groupby(ax).agg(pairs=("s", "size"), rate=("s", "mean"), d_start_mean=("d_start", "mean")).reset_index().rename(columns={ax: "bin"})
    t.insert(0, "axis", ax); rows.append(t)
    def G(d):
        r = d.groupby(ax).s.mean(); r = r[r > 0]
        return np.sqrt(r.max() / r.min()) if len(r) > 1 else np.nan
    bs = [G(b) for b in boots]
    gr.append({"axis": ax, "G = sqrt(max/min)": G(H), "CI2.5": np.nanquantile(bs, .025), "CI97.5": np.nanquantile(bs, .975)})
show("rates", pd.concat(rows))
g = pd.DataFrame(gr); show("G", g)
gs = sorted({1.25, 1.5, 2.0} | {round(float(g.loc[g.axis == "d_start bin", c].iloc[0]), 2) for c in ("G = sqrt(max/min)", "CI97.5")})
print(f"\nsuggested: python3 pipeline/p09_gamma_bounds.py --gammas {' '.join(map(str, gs))}", flush=True)
