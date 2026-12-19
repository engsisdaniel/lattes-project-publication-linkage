"""p12: the single final evaluation on the locked test set (D4), with the specification frozen in the protocol (§8.8).

Two steps, run in this order and never again after the test numbers are seen:

  fit    (PARTITION=dev)  fits the frozen main model on the WHOLE development set: per-copy two-stage model (pu_common),
         features NUM (with the project-side terms of 2026-12-19), k per copy from Sucupira (suc5_k, period profile),
         classifier trained with the Sucupira hp positives as soft labels (rpos = precision lower bound, suc4), no
         recalibration (the main column pi_ksucX_raw). Saves $DATA_DIR/final_model.pkl (coefficients, encoding of x and of
         the strata, k by period, git commit). Also evaluates, with the same code as the test, the out-of-fold
         development pi (p08) so that development and test numbers come from one function.
  apply  (PARTITION=test) needs the test partition built by scripts/run_final.sh (p02-p04, p06, p07, Sucupira match).
         Applies the saved model with NO refit: the encoding (means, scales, categories) is the development one, k comes
         from the development period table. Writes pi_pu_all.pkl, k_suc_pu_all.pkl and distribution_pu_all.csv in the test
         folders in the p08 format, so robustness/project_view.py runs on the test unchanged (project view, calibration,
         expected links net of the placebo floor). Placebos of the test CVs give the floor.

Article view (both steps): articles with >= 2 candidates and >= 1 positive; positives 'decl' (declared by the owner) and
'suc_hp' (Sucupira link, projects with up to 5 articles). Per article: reciprocal rank of the first positive, AP,
recall@1 and @3; scores pi, csls3, cos and the random order (exact expectation for RR and recall, 50 permutations for AP).
CI by bootstrap over researchers (B = 500). Under PU an undeclared candidate is not a negative (§8.1): these are rankings
against the partial label, read as in the protocol.

Outputs: results[/test]/final/article_view.csv, distribution_pu_all.csv (test), $DATA_DIR/final_model.pkl (dev)
Usage: python pipeline/p12_final.py fit      (PARTITION=dev, SAMPLE=0)
       PARTITION=test python pipeline/p12_final.py apply
"""
from linkage import config as cfg
import argparse, os, subprocess, time
import numpy as np, pandas as pd
from scipy.special import expit
from linkage.pu_common import load, placebos, fit, NUM, GV

ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["fit", "apply"]); ap.add_argument("--B", type=int, default=500)
a = ap.parse_args()
N = cfg.SAMPLE; AM = cfg.label(N); D = cfg.D; SEED = cfg.SEED
MODEL = f"{cfg.DEV_D}/final_model.pkl"
R = cfg.results("final")
t0 = time.time()
def log(*x): print(f"[{time.time() - t0:7.1f}s]", *x, flush=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def show(name, df): df.to_csv(f"{R}/{name}.csv"); print(f"\n=== {name}\n{df.round(4).to_string()}", flush=True)
if a.step == "fit" and cfg.PARTITION != "dev": raise SystemExit("fit runs with PARTITION=dev")
if a.step == "apply" and cfg.PARTITION != "test": raise SystemExit("apply runs with PARTITION=test")
if N != 0: raise SystemExit("the final evaluation uses the whole partition: SAMPLE=0")


def period(t):
    return np.where(pd.Series(t).astype(float).values < 2010, "up to 2009", "2010+")


def suc_hp_pairs(Dd):
    f = f"{Dd}/sucupira/pairs_main.pkl"
    if not os.path.exists(f): raise SystemExit(f"missing {f} (robustness/suc3_match.py and suc4_precision.py)")
    su = pd.read_pickle(f); return su[su.suc_main & su.band.eq("1-5")][["aid", "pid"]].drop_duplicates()


def article_view(o, tag):
    """o: aid, pid, lattes, decl, suc_hp, pi, csls3, cos. Ranking per article against each label."""
    rng = np.random.default_rng(SEED); rows = []
    o = o.copy(); o["ncand"] = o.groupby("aid").aid.transform("size")
    for lab in ("decl", "suc_hp"):
        q = o[(o.ncand >= 2) & o.aid.isin(set(o.aid[o[lab]]))].copy()
        if q.empty: continue
        y = q[lab].values
        per = {}
        for sc in ("pi", "csls3", "cos"):
            q["r"] = q.groupby("aid")[sc].rank(ascending=False, method="average")
            g = q.assign(pos=np.where(y, q.r, np.inf)).groupby("aid")
            first = g.pos.min()
            # AP: mean over the positives of (positives ranked at or above) / rank
            qq = q[y].sort_values(["aid", "r"]); qq["k"] = qq.groupby("aid").cumcount() + 1
            ap_ = (qq.k / qq.r).groupby(qq.aid).mean()
            n_pos = g[lab].sum()
            per[sc] = pd.DataFrame({"rr": 1 / first, "ap": ap_, "r1": (first <= 1).astype(float),
                                    "rec3": q.assign(t=y & (q.r <= 3)).groupby("aid").t.sum() / n_pos})
        # random order: exact for RR (first positive among n with m positives) and recall@k; AP by permutations
        n = q.groupby("aid").size(); m = q.groupby("aid")[lab].sum()
        from functools import lru_cache
        @lru_cache(maxsize=None)
        def e_rr(nv, mv):   # E[1 / min rank] for m positives among n positions: P(min = r) = C(n-r, m-1) / C(n, m)
            pr, e = mv / nv, 0.0                      # P(min = 1)
            for r in range(1, nv - mv + 2):
                e += pr / r
                pr *= (nv - r - mv + 1) / (nv - r) if nv - r > 0 else 0.0   # ratio P(min = r+1) / P(min = r)
            return e
        rr_rand = pd.Series([e_rr(int(nv), int(mv)) for nv, mv in zip(n.values, m.values)], index=n.index)
        aps = []
        for _ in range(50):
            q["r"] = q.assign(u=rng.random(len(q))).groupby("aid").u.rank(method="first")
            qq = q[y].sort_values(["aid", "r"]); qq["k"] = qq.groupby("aid").cumcount() + 1
            aps.append((qq.k / qq.r).groupby(qq.aid).mean())
        per["random"] = pd.DataFrame({"rr": rr_rand, "ap": pd.concat(aps, axis=1).mean(axis=1), "r1": m / n,
                                      "rec3": (np.minimum(n, 3) / n)})
        lat = q.groupby("aid").lattes.first()
        ul, inv = np.unique(lat.reindex(n.index).values, return_inverse=True)
        W = [np.bincount(rng.integers(0, len(ul), len(ul)), minlength=len(ul))[inv] for _ in range(a.B)]
        for sc, df in per.items():
            df = df.reindex(n.index)
            r = dict(sample=tag, label=lab, score=sc, articles=len(df), researchers=len(ul), mean_candidates=n.mean())
            for met in ("rr", "ap", "r1", "rec3"):
                v = df[met].values; r[met] = v.mean()
                bs = [(w * v).sum() / w.sum() for w in W]; r[f"{met}_lo"], r[f"{met}_hi"] = np.quantile(bs, [.025, .975])
            rows.append(r)
    return pd.DataFrame(rows).set_index(["sample", "label", "score"])


def git_commit():
    try: return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cfg.ROOT, text=True).strip()
    except Exception: return ""


if a.step == "fit":
    c = load(N, D); p = c.p
    kv = p.pid.map(pd.read_pickle(f"{D}/k_suc_pu_{AM}.pkl").set_index("pid").k).values.astype(float)
    if np.isnan(kv).any(): raise SystemExit("k_suc has no value for some copy")
    su = suc_hp_pairs(D)
    ext = p[["aid", "pid"]].merge(su.assign(_e=True), on=["aid", "pid"], how="left")._e.fillna(False).to_numpy(bool)
    rpos = min(float(pd.read_csv(f"{cfg.results('sucupira')}/prec_sibling.csv").set_index("subset").loc["band 1-5", "precision lower bound"]), 1.0)
    log(f"pairs {len(p)} | copies {c.nC} | Sucupira hp positives {ext.sum()} (soft label {rpos:.3f})")
    b, g, ok = fit(kv, c.X, Z=c.Z, jc=c.jc, nC=c.nC, s_obs=c.s_obs, h_obs=c.h_obs, wp=np.ones(len(p)), wc=np.ones(c.nC),
                   Xpos=c.X[ext], wpos=np.ones(ext.sum()), rpos=rpos)
    log(f"fit on the whole development set: converged={ok}")
    if not ok: raise SystemExit("did not converge")
    kp = pd.read_csv(f"{cfg.results('sucupira')}/k_ratio_by_profile.csv")
    kp = kp[kp.profile == "period"].set_index("value")
    k_period = {v: dict(k=float(kp.loc[v, "k central"]), k_lo=float(kp.loc[v, "k_lo (prec=1)"]), k_hi=float(kp.loc[v, "k_hi (prec=lb)"]))
                for v in kp.index}
    zcols = list(pd.get_dummies(c.copies[GV], drop_first=True).columns)
    xcols = ["(int.)"] + NUM + [f"{cc}={k}" for cc in ("d_start", "d_end") for k in c.CATS[cc][1:]]
    model = dict(b=b, g=g, MU=c.MU, SD=c.SD, CATS=c.CATS, NUM=list(NUM), GV=list(GV), zcols=zcols, xcols=xcols, k_period=k_period,
                 rpos=rpos, commit=git_commit(), fitted=time.strftime("%Y-%m-%d %H:%M"), pairs=len(p), copies=int(c.nC))
    pd.to_pickle(model, MODEL); log(f"saved {MODEL} (commit {model['commit'][:10]})")
    show("coefficients", pd.Series(np.r_[b, g], index=xcols + ["(int.) c"] + zcols).to_frame("value"))
    show("k_period", pd.DataFrame(k_period).T)
    # development, out of fold (p08): same evaluation code as the test
    o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")[["aid", "pid", "lattes", "declared", "pi_ksucX_raw"]].rename(columns={"pi_ksucX_raw": "pi"})
    o = o.merge(pd.read_pickle(f"{D}/feat_pu_{AM}.pkl")[["aid", "pid", "csls3", "cos"]], on=["aid", "pid"])
    o = o.merge(su.assign(suc_hp=True), on=["aid", "pid"], how="left"); o["suc_hp"] = o.suc_hp.fillna(False).astype(bool)
    o["decl"] = o.declared.astype(bool)
    show("article_view", article_view(o, "development, out of fold"))
    log("done")

else:
    if not os.path.exists(MODEL): raise SystemExit(f"missing {MODEL}: run  python pipeline/p12_final.py fit  first (PARTITION=dev)")
    M = pd.read_pickle(MODEL); log(f"model of {M['fitted']} (commit {M['commit'][:10]}), fitted on {M['pairs']} development pairs")
    if list(M["NUM"]) != list(NUM): raise SystemExit("the features changed after the model was saved")
    c = load(N, D); p = c.p
    def design(df):
        if "log_rank_proj" not in df: df = c.proj_side(df)
        Xn = (df[NUM].astype(float).values - M["MU"]) / M["SD"]
        cols = [np.ones((len(df), 1)), Xn]
        for cc in ("d_start", "d_end"):
            ks = M["CATS"][cc]; v = df[cc].clip(ks[0], ks[-1]).astype(int).values
            cols.append(np.stack([(v == k) for k in ks[1:]], 1).astype(float))
        return np.hstack(cols)
    X = design(p); pi = expit(X @ M["b"])
    Z = np.hstack([np.ones((c.nC, 1)), pd.get_dummies(c.copies[GV], drop_first=False).reindex(columns=M["zcols"], fill_value=0).astype(float).values])
    log(f"test pairs {len(p)} | copies {c.nC} | researchers {p.lattes.nunique()} | declared {int(c.s_obs.sum())}")
    # k per copy from the development period table
    cop = p.groupby("pid").t_start.first()
    kt = pd.DataFrame({"pid": cop.index, "profile": period(cop.values)})
    for col in ("k", "k_lo", "k_hi"): kt[col] = kt.profile.map({v: d[col] for v, d in M["k_period"].items()})
    kt.to_pickle(f"{D}/k_suc_pu_{AM}.pkl")
    out = p[["aid", "pid", "lattes", "declared", "h", "team_n"]].copy(); out["fold"] = -1; out["pi_ksucX_raw"] = pi.astype("float32")
    out.to_pickle(f"{D}/pi_pu_{AM}.pkl"); log(f"written {D}/pi_pu_{AM}.pkl")
    # placebos of the test CVs: the floor of the totals
    pl_file = f"{D}/placebos_pu_{AM}.pkl"
    if os.path.exists(pl_file): pa, pb = pd.read_pickle(pl_file)
    else: pa, pb = placebos(c, N, D, SEED); pd.to_pickle((pa, pb), pl_file)
    pa_pi, pb_pi = expit(design(pa) @ M["b"]), expit(design(pb) @ M["b"])
    d = p.declared.values == 1; no_team = p.team_n.values == 0
    ncand = np.bincount(c.jc, minlength=c.nC).mean()
    dist = dict(k="sucX", recalibration="raw", pi_declared=pi[d].mean(), pi_declared_no_team=pi[d & no_team].mean(),
                pi_undeclared=pi[~d].mean(), pi_placebo_temporal=pa_pi.mean(), pi_placebo_off_author=pb_pi.mean(),
                floor_per_copy=pb_pi.mean() * ncand, links_per_copy_prior=np.bincount(c.jc, pi, c.nC).mean(),
                links_per_copy_net=np.bincount(c.jc, pi, c.nC).mean() - pb_pi.mean() * ncand)
    pd.DataFrame([dist]).to_csv(f"{cfg.RES}/distribution_pu_{AM}.csv", index=False)
    show("distribution_test", pd.Series(dist).to_frame("value"))
    o = out.rename(columns={"pi_ksucX_raw": "pi"}).merge(p[["aid", "pid", "csls3", "cos"]], on=["aid", "pid"])
    o = o.merge(suc_hp_pairs(D).assign(suc_hp=True), on=["aid", "pid"], how="left"); o["suc_hp"] = o.suc_hp.fillna(False).astype(bool)
    o["decl"] = o.declared.astype(bool)
    show("article_view", article_view(o, "locked test"))
    log("done")
