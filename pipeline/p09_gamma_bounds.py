"""p09: Gamma bounds (partial identification) around the per-copy estimator with k from capture-recapture.

SI-1 is violated (p10, protocol §6.1): people declare the obvious link, so the true completeness varies with the pair.
Instead of assuming k known, the completeness of each pair is allowed to lie in [k_hat / G, G k_hat] (capped at 1).
  Totals (links per copy, c): worst case with a uniform scale (k_hat / G gives the most links, G k_hat the fewest).
  Ratios between groups (RQ2: coordinator/member, PQ/non-PQ, start up to 2009/2010+): worst case with opposite scales in the two groups.
Empirical reference for G: in the known positives of filled owner copies (p07), the ratio between the declaration rate
inside and outside the project window, G_ref = sqrt(k_inside / k_outside) (the band [k/G, kG] has ratio G^2).

Logic taken from the pilot's SI-1′ estimator (robustness/propensity_x.py, "Gamma bounds" block), here with k_hat = k per
profile from capture-recapture (p07) instead of the per-pair fitted propensity.
Outputs: $RESULTS_DIR/gamma_bounds_pu_<tag><A>.csv
Usage: python pipeline/p09_gamma_bounds.py [N] [--tag sup] [--gammas 1.25 1.5 2] [--k0 0.45 (if there is no k_cr)]
"""
import argparse, os, time
import numpy as np, pandas as pd
from scipy.special import expit
from linkage import config as cfg
from linkage.pu_common import load, fit

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.SAMPLE)
ap.add_argument("--tag", default=""); ap.add_argument("--gammas", nargs="+", type=float, default=[1.25, 1.5, 2.0])
ap.add_argument("--k0", type=float, default=0.45)
a = ap.parse_args(); N = a.N; AM = cfg.label(N); D = cfg.D
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)

c = load(N, D, a.tag); p = c.p; X, Z, jc, nC, copies = c.X, c.Z, c.jc, c.nC, c.copies
s_obs, h_obs = c.s_obs, c.h_obs
k_file = f"{D}/k_cr_pu_{AM}.pkl"
if os.path.exists(k_file):
    k_hat = p.pid.map(pd.read_pickle(k_file).set_index("pid").k).values.astype(float); source = "capture-recapture (p07)"
else:
    k_hat = np.full(len(p), a.k0); source = f"constant {a.k0} (no {k_file})"
log(f"pairs {len(p)} | copies {nC} | k: {source}, mean {k_hat.mean():.3f}")
ones = np.ones(len(p))


def fit_k(k):
    b, g, ok = fit(np.clip(k, 1e-6, 1), X, Z, jc, nC, s_obs, h_obs, ones, np.ones(nC))
    return expit(X @ b), expit(Z @ g)[jc] * np.clip(k, 0, 1), ok


GR = {"coordinator/member": copies.g_coord.values == "coordinator", "PQ/non-PQ": copies.g_pq.values == "PQ",
      "start up to 2009/2010+": p.groupby("pid", sort=False).t_start.first().loc[copies.index].values < 2010}
coord = (copies.g_coord.values == "coordinator")[jc]


def totals(pi, e):
    vc = np.bincount(jc, pi, nC)
    out = dict(links_per_copy=vc.mean(), c_total=np.average(e, weights=pi),
               c_coord=np.average(e[coord], weights=pi[coord]), c_member=np.average(e[~coord], weights=pi[~coord]))
    for nm, m in GR.items(): out[f"ratio {nm}"] = vc[m].mean() / vc[~m].mean()
    return out


pi0, e0, ok = fit_k(k_hat); central = totals(pi0, e0)
log("central (G = 1):", {k: round(v, 3) for k, v in central.items()}, "| converged", ok)
L = [dict(Gamma=1.0, **{f"{k}_lo": v for k, v in central.items()}, **{f"{k}_hi": v for k, v in central.items()})]
for G in a.gammas:
    hi = totals(*fit_k(k_hat / G)[:2]); lo = totals(*fit_k(k_hat * G)[:2])
    row = dict(Gamma=G, links_per_copy_lo=lo["links_per_copy"], links_per_copy_hi=hi["links_per_copy"],
               c_total_lo=lo["c_total"], c_total_hi=hi["c_total"])
    for nm, m in GR.items():
        mp = m[jc]; r = []
        for sa, sb in ((1 / G, G), (G, 1 / G)):        # group A with k/G and B with kG, and the opposite
            r.append(totals(*fit_k(np.where(mp, k_hat * sa, k_hat * sb))[:2])[f"ratio {nm}"])
        row[f"ratio {nm}_lo"], row[f"ratio {nm}_hi"] = min(r), max(r)
    L.append(row); log("Gamma", G, {k: round(v, 3) for k, v in row.items() if k != "Gamma"})

# empirical reference for G: known positives in filled owner copies
sib_file = f"{D}/decl_siblings_pu_{AM}.pkl"
if os.path.exists(sib_file):
    kp = p.reset_index().merge(pd.read_pickle(sib_file)[["aid", "pid"]], on=["aid", "pid"])
    kp = kp[kp.h == 1]
    if len(kp) and kp.inside.nunique() == 2:
        t = kp.groupby("inside").declared.agg(["mean", "size"])
        g_ref = np.sqrt(t.loc[1, "mean"] / max(t.loc[0, "mean"], 1e-9))
        log(f"known positives in filled copies: {len(kp)} | k inside the window {t.loc[1, 'mean']:.2f} (n={t.loc[1, 'size']})"
            f" | outside {t.loc[0, 'mean']:.2f} (n={t.loc[0, 'size']}) | G_ref = {g_ref:.2f}")
        for row in L: row["G_ref_known_positives"] = g_ref
r = pd.DataFrame(L); r.to_csv(f"{cfg.results()}/gamma_bounds_pu_{a.tag}{AM}.csv", index=False)
pd.set_option("display.width", 250); print(r.round(3).T.to_string())
