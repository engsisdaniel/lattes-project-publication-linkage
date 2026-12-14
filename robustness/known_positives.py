"""Unified known positives (PU sample), to calibrate the propensity and validate pi on the undeclared pairs.

Sources (a pair may have several), always from the point of view of the article OWNER's record:
  owner       the owner declared it (s = 1)                             -> it is the label to explain, not a known positive
  sibling     the sibling copy of the same project declared it (improvement 1) -> declaration by another member
  fap_txt     same FAPESP number in the article and in the Lattes description  -> written by the researcher
  fap_bv      same FAPESP number in the article and matched via the BV only    -> the only source external to Lattes
  sucupira    Sucupira (CAPES): the graduate program linked the production to a project matched to this copy (suc3/suc4);
              external to Lattes (stage 3: not copied from the declaration); precision < 1 (umbrella projects).
              suc_hp = projects with up to 5 journal articles (precision lower bound 0.85); suc_all = every project.
Known positive K = sibling OR fap_txt OR fap_bv (does not depend on the owner's declaration), as before; K_ext = fap_bv OR suc_hp
(sources external to Lattes) and K_all = K OR suc_hp are reported beside it. Sucupira is an arbiter only, never a feature x. The FAPESP pairs have precision < 1
(acknowledgements list several grants): ~0.6 [0.47; 0.85], and so each analysis is also reported by source.

A. Counts by source.
B. Owner's propensity to declare a known positive, in records that filled the field (h = 1), cross-fitted by
   halves of researchers (D4): SI-1 model (s ~ g, constant k per profile) x SAR model (s ~ g + x). Log-likelihood
   and AUC out of the half, calibration by decile. Cross-source variant: fit on sibling and validate on FAPESP, and vice versa.
C. Does pi find the links that the owner did NOT declare? Recall at thresholds and position among the article's candidates (MRR),
   compared with the declared pairs. CI by bootstrap over researchers.
Usage: python robustness/known_positives.py [--pi pi_k0.8_cal] [--B 200]
"""
from linkage import config as cfg
import argparse, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
from linkage.pu_common import load, GV
ap = argparse.ArgumentParser(); ap.add_argument("--pi", default="pi_k0.8_cal"); ap.add_argument("--B", type=int, default=200)
a = ap.parse_args(); P = a.pi
D = cfg.D; N = cfg.SAMPLE; AM = cfg.label(N); R = f"{cfg.RES}/positives/{P}"; os.makedirs(R, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def show(name, df): df.to_csv(f"{R}/{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)
rng = np.random.default_rng(20261213)
XF = ["cos", "csls3", "team_n", "team_fmem", "team_faut", "coord_author", "inside", "d_start", "log_ncand", "desc_empty"]

c = load(N, D); p = c.p
o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "h", "fold", P]]
p = p.merge(o, on=["aid", "pid"], suffixes=("", "_o"))
if "h_o" in p: p["h"] = p.h_o
sib = pd.read_pickle(f"{D}/decl_siblings_pu_{AM}.pkl")[["aid", "pid"]].drop_duplicates().assign(sibling=True)
e1f = f"{D}/funding/pairs_E1_{P}.pkl"
if os.path.exists(e1f): e1 = pd.read_pickle(e1f)[["aid", "pid", "E1_bv", "E1_txt"]]
else:
    print(f"WARNING: {e1f} missing (fund1-fund3 not run): FAPESP sources empty", flush=True)
    e1 = pd.DataFrame(columns=["aid", "pid", "E1_bv", "E1_txt"])
p = p.merge(sib, on=["aid", "pid"], how="left").merge(e1, on=["aid", "pid"], how="left")
suf = f"{D}/sucupira/pairs_main.pkl"
if os.path.exists(suf):
    su = pd.read_pickle(suf); su = su[su.suc_main][["aid", "pid", "band"]].drop_duplicates(["aid", "pid"])
    p = p.merge(su, on=["aid", "pid"], how="left")
else:
    print(f"WARNING: {suf} missing (robustness/suc4_precision.py): Sucupira sources empty", flush=True); p["band"] = np.nan
p["suc_all"] = p.band.notna(); p["suc_hp"] = p.band.eq("1-5")
p["sibling"] = p.sibling.fillna(False).astype(bool)
p["fap_txt"] = p.E1_txt.fillna(False).astype(bool); p["fap_bv"] = p.E1_bv.fillna(False).astype(bool) & ~p.fap_txt
p["K"] = p.sibling | p.fap_txt | p.fap_bv
p["K_ext"] = p.fap_bv | p.suc_hp; p["K_all"] = p.K | p.suc_hp
p["s"] = p.declared.astype(int)
print(f"pairs {len(p)} | known positives {int(p.K.sum())}", flush=True)
SRC = [("sibling", p.sibling), ("FAPESP text", p.fap_txt), ("FAPESP BV only", p.fap_bv), ("any (K)", p.K),
       ("Sucupira hp", p.suc_hp), ("Sucupira all", p.suc_all), ("external (K_ext)", p.K_ext), ("K or Sucupira hp (K_all)", p.K_all)]

# ---------------- A. counts ----------------
L = []
for name, m in SRC:
    s_ = p[m]; h1 = s_[s_.h == 1]
    L.append({"source": name, "pairs": len(s_), "researchers": s_.lattes.nunique(), "not declared by the owner": int((s_.s == 0).sum()),
              "in an h=1 record": len(h1), "P(owner declares | h=1)": h1.s.mean() if len(h1) else np.nan})
L.append({"source": "reference: all h=1 pairs", "pairs": int((p.h == 1).sum()), "P(owner declares | h=1)": p[p.h == 1].s.mean()})
show("A_counts", pd.DataFrame(L).set_index("source"))

# ---------------- B. propensity: constant k per profile (SI-1) x e(x, g) (SAR) ----------------
K1 = p[p.K_all & (p.h == 1)].copy()          # K rows (as before) plus the Sucupira hp rows; designs select by mask
Gd = pd.get_dummies(K1[GV], drop_first=True).astype(float)
_k = K1[K1.K][XF].astype(float)               # standardization on the K rows only, as before
Xs = (K1[XF].astype(float) - _k.mean()) / _k.std().replace(0, 1)
mK = K1.K.to_numpy().copy(); mS = K1.suc_hp.to_numpy().copy()
K1["half"] = K1.fold % 2; y = K1.s.values
def ll(y_, q): q = np.clip(q, 1e-6, 1 - 1e-6); return (y_ * np.log(q) + (1 - y_) * np.log(1 - q)).sum()
def crossfit(Xm, train_mask=None, test_mask=None):
    out = np.full(len(K1), np.nan)
    for H in (0, 1):
        tr = (K1.half != H).to_numpy().copy(); te = (K1.half == H).to_numpy().copy()
        if train_mask is not None: tr &= train_mask
        if test_mask is not None: te &= test_mask
        if tr.sum() < 20 or len(set(y[tr])) < 2 or te.sum() == 0: continue
        m = LogisticRegression(C=1.0, max_iter=5000).fit(Xm[tr], y[tr]); out[te] = m.predict_proba(Xm[te])[:, 1]
    return out
XG, XGX = Gd.values, np.hstack([Gd.values, Xs.values])
L = []; cal = {}
for name, trm, tem in [("all sources", mK, mK),
                       ("fit sibling -> validate FAPESP", K1.sibling.to_numpy().copy(), (K1.fap_txt | K1.fap_bv).to_numpy().copy()),
                       ("fit FAPESP -> validate sibling", (K1.fap_txt | K1.fap_bv).to_numpy().copy(), K1.sibling.to_numpy().copy()),
                       ("fit all -> validate FAPESP BV only", mK, K1.fap_bv.to_numpy().copy()),
                       ("fit sibling -> validate Sucupira hp", K1.sibling.to_numpy().copy(), mS & ~mK),
                       ("fit Sucupira hp -> validate sibling", mS, K1.sibling.to_numpy().copy()),
                       ("all incl. Sucupira hp", None, None)]:
    q0 = crossfit(XG, trm, tem); q1 = crossfit(XGX, trm, tem); ok = ~np.isnan(q0) & ~np.isnan(q1)
    if ok.sum() < 10: L.append({"design": name, "validated pairs": int(ok.sum())}); continue
    L.append({"design": name, "validated pairs": int(ok.sum()), "declared": int(y[ok].sum()),
              "loglik k per profile (SI-1)": ll(y[ok], q0[ok]), "loglik e(x,g) (SAR)": ll(y[ok], q1[ok]),
              "gain per pair": (ll(y[ok], q1[ok]) - ll(y[ok], q0[ok])) / ok.sum(),
              "AUC SI-1": roc_auc_score(y[ok], q0[ok]) if 0 < y[ok].sum() < ok.sum() else np.nan,
              "AUC SAR": roc_auc_score(y[ok], q1[ok]) if 0 < y[ok].sum() < ok.sum() else np.nan})
    if name == "all sources": cal = pd.DataFrame({"e_pred": q1[ok], "s": y[ok]})
show("B_crossfit_propensity", pd.DataFrame(L).set_index("design"))
if len(cal):
    cal["decile"] = pd.qcut(cal.e_pred, 5, duplicates="drop")
    show("B_calibration_e", cal.groupby("decile", observed=True).agg(pairs=("s", "size"), e_predicted=("e_pred", "mean"), observed_rate=("s", "mean")))
m_all = LogisticRegression(C=1.0, max_iter=5000).fit(XGX[mK], y[mK])
show("B_coef_e", pd.Series(m_all.coef_[0][-len(XF):], index=XF, name="standardized coef (x)").to_frame())

# ---------------- C. does pi find the undeclared links? ----------------
p["rank"] = p.groupby("aid")[P].rank(ascending=False, method="average")
grp = p.groupby("lattes").indices; labs = list(grp.keys())
def summary(mask):
    s_ = p[mask]
    r = {"pairs": len(s_), "mean pi": s_[P].mean(), "rec@0.5": (s_[P] >= 0.5).mean(), "rec@0.7": (s_[P] >= 0.7).mean(),
         "MRR in the article": (1 / s_["rank"]).mean(), "top-1 in the article": (s_["rank"] <= 1).mean()}
    return r
G = [("declared by the owner", p.s == 1), ("K not declared by the owner", p.K & (p.s == 0)),
     ("  sibling, not declared", p.sibling & (p.s == 0)), ("  FAPESP text, not declared", p.fap_txt & (p.s == 0)),
     ("  FAPESP BV only, not declared", p.fap_bv & (p.s == 0)), ("  Sucupira hp, not declared", p.suc_hp & (p.s == 0)),
     ("  Sucupira all, not declared", p.suc_all & (p.s == 0)), ("K declared by the owner", p.K & (p.s == 1)),
     ("K not declared, no coauthor-member", p.K & (p.s == 0) & (p.team_n == 0)),
     ("declared, no coauthor-member", (p.s == 1) & (p.team_n == 0)), ("all pairs (chance)", np.ones(len(p), bool))]
L = []
for name, m in G:
    r = summary(np.asarray(m)); bs = []
    if name in ("declared by the owner", "K not declared by the owner", "  Sucupira hp, not declared"):
        mm = np.asarray(m)
        for _ in range(a.B):
            ix = np.concatenate([grp[l] for l in rng.choice(labs, len(labs))]); ix = ix[mm[ix]]
            bs.append((p[P].values[ix] >= 0.5).mean() if len(ix) else np.nan)
        r["rec@0.5 CI95"] = f"[{np.nanquantile(bs, .025):.3f}; {np.nanquantile(bs, .975):.3f}]"
    L.append({"group": name, **r})
show("C_pi_on_positives", pd.DataFrame(L).set_index("group"))
os.makedirs(f"{D}/funding", exist_ok=True)
p[p.K_all][["aid", "pid", "lattes", "s", "h", "sibling", "fap_txt", "fap_bv", "suc_hp", "suc_all", P]].to_pickle(f"{D}/funding/known_positives_{P}.pkl")
print("\nset saved to", f"{D}/funding/known_positives_{P}.pkl")
