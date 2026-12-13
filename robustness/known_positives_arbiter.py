"""known_positives_arbiter: external arbiter between estimators with the known positives (pairs declared by a sibling copy).
In these pairs y = 1, so the fraction declared by the owner is a direct estimate of c on this subset.
Compares it with the c that each estimator implies for the same pairs (fit on the whole sample).
Caveat: owner and sibling of the same project may share diligence, so the observed fraction tends to overestimate c.
Usage: python robustness/known_positives_arbiter.py [--tag sup]
"""
from linkage import config as cfg
import os, sys, argparse, numpy as np, pandas as pd
sys.argv = [sys.argv[0], str(cfg.SAMPLE), "--R", "0"] + sys.argv[1:]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pu_estimators.py")).read()
exec(src[:src.index("# ---------------- fit on the whole sample")])
j = pd.read_pickle(f"{D}/decl_siblings_pu_{AM}.pkl")[["aid", "pid"]]
kp = p.reset_index().merge(j, on=["aid", "pid"])["index"].values
y = s_obs[kp]; cps = p.pid.values[kp]
rng = np.random.default_rng(1); idx = pd.Series(np.arange(len(kp))).groupby(cps).indices; L = list(idx)
B = [y[np.concatenate([idx[c_] for c_ in rng.choice(L, len(L))])].mean() for _ in range(2000)]
print(f"known positives {len(kp)} | copies {len(L)} | declared by the owner {y.mean():.3f} [{np.percentile(B, 2.5):.3f}; {np.percentile(B, 97.5):.3f}]")
ones_p, ones_c = np.ones(len(p)), np.ones(nC)
for met in METHODS:
    F = run(met, s_obs, ones_p, ones_c)
    print(f"{met:12s} implied c on the known positives: {F['c_pair'][kp].mean():.3f}")
