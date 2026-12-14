"""p08: full distribution pi_ij with 0 or more projects per article (D1, D3), out of fold by researcher (D4),
with and without recalibration by the placebos.

1. Folds: 5 groups of researchers. For each fold, the two-stage model (per-copy model, linkage/pu_common.py) is fitted on
   the other four, and eta_ij = beta'x_ij and p_g are predicted for the held-out fold. This gives the "prior pi", which uses
   no declaration of the researcher itself and is the only one that enters the evaluation.
2. Recalibration (optional, per scenario): pi_cal = sigma(a + b eta), with (a, b, gamma) fitted by the same PU likelihood
   plus the known-negatives term sum ln(1 - pi_cal) of the placebos. The classifier (beta) is not retrained.
   Cross-fitting over two halves of researchers: the recalibration estimated on half A is applied to half B, and vice versa.
   The placebos of the half that receives the recalibration only validate. Placebo (b) enters only if both researchers are in the same half.
3. Posterior given what was declared (this is what is persisted, D3):
     declared pair: 1
     copy with a declaration, undeclared pair: pi (1-k) / (1 - k pi)
     copy without a declaration: pi [1 - p + p (1-k) R_{-i}] / [1 - p (1 - R)],  R = prod_l (1 - k pi_l),  R_{-i} = R / (1 - k pi_i)
4. Summaries: per article, P(0 projects), P(1), P(2+), expected number of projects; per copy, expected links;
   diagnostics of the recalibration on the declared pairs (known positives), with and without a coauthor-member.

Completeness k (protocol §6.3), one scenario per value of --k:
  number   constant k (sensitivity scenarios; the pilot used 1.0, 0.8 and 0.6);
  cr       k per copy, from the copy's declaration profile, estimated by capture-recapture between sibling copies (p07);
  suc      k per copy from the Sucupira positives (robustness/suc5_k.py; suc_lo / suc_hi: precision 1 / its lower bound).
--ext-pos sucupira_hp adds the variant calx: recalibration with placebos (negatives) and the Sucupira positives of projects with
up to 5 articles (soft label = precision lower bound), cross-fitted by half like cal. Requires robustness/suc4_precision.py.
--ext-train (with --ext-pos) also fits beta with the Sucupira positives of the four training folds (soft label); its scenarios
carry the k label <k>X (pi_ksucX_calx ...). Every Sucupira pair is then predicted by a beta that did not see it, and by a
recalibration fitted on the other half.
Columns produced: pi_k<label>_<raw|cal|calx> and post_k<label>_<raw|cal>, with label 1.0, 0.8, 0.45, cr ...

Outputs: $DATA_DIR/pi_pu_<tag><A>.pkl (one pair per row, every pi column), $RESULTS_DIR/distribution_pu_<tag><A>.csv.
Main setup (Daniel, 2026-12-14): pi_ksucX_raw (k from Sucupira, classifier with the Sucupira hp positives, no recalibration:
the placebo recalibration depends on the ratio placebos/pairs and vanishes on the whole database); totals are reported net of
the placebo floor (links_per_copy_net). cal / calx are robustness.
Usage: python pipeline/p08_distribution.py [N] [--tag sup] [--k cr 1.0 0.8 0.6]
"""
from linkage import config as cfg
import argparse, os, time
import numpy as np, pandas as pd
from scipy.special import expit
from linkage.pu_common import load, placebos, fit

ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.SAMPLE); ap.add_argument("--tag", default="")
ap.add_argument("--k", nargs="+", default=["cr", "1.0", "0.8", "0.6"])
ap.add_argument("--ext-pos", choices=["sucupira_hp"], default=None,
                help="also recalibrate with external positives (soft label = their precision), same cross-fit by half: columns *_calx")
ap.add_argument("--ext-train", action="store_true",
                help="with --ext-pos: also fit the classifier (beta) with the external positives of the training folds; adds the k labels <k>X")
ap.add_argument("--ext-prec", type=float, default=None, help="precision of the external positives (default: suc4 lower bound, band 1-5)")
args = ap.parse_args(); N = args.N; T = args.tag; AM = cfg.label(N)
D = cfg.D; SEED = cfg.SEED
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

c = load(N, D, T); p = c.p


def klabel(k):
    return f"{k:.1f}" if abs(k * 10 - round(k * 10)) < 1e-9 else f"{k:.2f}"


KS = []   # (label, scalar k or vector per pair)
for v in args.k:
    if v == "cr":
        k_file = f"{D}/k_cr_pu_{AM}.pkl"
        if not os.path.exists(k_file):
            print(f"WARNING: {k_file} does not exist (run pipeline/p07_siblings.py); scenario 'cr' skipped", flush=True); continue
        kc = pd.read_pickle(k_file).set_index("pid").k
        kv = p.pid.map(kc).values.astype(float)
        if np.isnan(kv).any(): raise SystemExit("k_cr has no value for some copy: redo p07 with the same sample")
        KS.append(("cr", kv))
    elif v in ("suc", "suc_lo", "suc_hi"):
        k_file = f"{D}/k_suc_pu_{AM}.pkl"
        if not os.path.exists(k_file):
            print(f"WARNING: {k_file} does not exist (run robustness/suc5_k.py); scenario '{v}' skipped", flush=True); continue
        col = {"suc": "k", "suc_lo": "k_lo", "suc_hi": "k_hi"}[v]
        kv = p.pid.map(pd.read_pickle(k_file).set_index("pid")[col]).values.astype(float)
        if np.isnan(kv).any(): raise SystemExit("k_suc has no value for some copy: redo suc5_k with the same sample")
        KS.append((v, kv))
    else:
        KS.append((klabel(float(v)), float(v)))
log("k scenarios:", [r for r, _ in KS])
log(f"pairs {len(p)} | copies {c.nC}")
pl_file = f"{D}/placebos_pu_{T}{AM}.pkl"
if os.path.exists(pl_file): pa, pb = pd.read_pickle(pl_file)
else:
    pa, pb = placebos(c, N, D, SEED, T); pd.to_pickle((pa, pb), pl_file)
Xa, Xb = c.design(pa), c.design(pb)
log(f"placebos: temporal {len(pa)} | off-author {len(pb)}")

# ---------------- folds by researcher ----------------
owners = np.array(sorted(p.lattes.unique()))
fold_of = pd.Series(np.random.default_rng(SEED).permutation(len(owners)) % 5, index=owners)
fp = fold_of[p.lattes].values; fc = fold_of[c.copies.lattes].values
half = lambda f: f % 2                                     # halves for the recalibration: folds {0,2,4} and {1,3}
fa = fold_of[pa.lattes].values
fb, fb2 = fold_of[pb.lattes].values, fold_of[pb.lattes_proj].values
hp, hc, ha, hb = half(fp), half(fc), half(fa), np.where(half(fb) == half(fb2), half(fb), -1)

base = dict(Z=c.Z, jc=c.jc, nC=c.nC, s_obs=c.s_obs, h_obs=c.h_obs)
ext = np.zeros(len(p), bool); rpos = 1.0
if args.ext_pos:
    # Estimand (Daniel, 2026-12-14): a link is what a qualified informant (the researcher or the graduate program) would
    # report, so the program's links are labels of the same target. Their precision against the researcher's criterion
    # (< 1: umbrella projects) enters as a soft label. Each half is recalibrated with its own external positives and
    # applied to the other half, so every evaluation on Sucupira (known_positives) is out of half.
    su = pd.read_pickle(f"{D}/sucupira/pairs_main.pkl"); su = su[su.suc_main & su.band.eq("1-5")][["aid", "pid"]].drop_duplicates()
    ext = p[["aid", "pid"]].merge(su.assign(_e=True), on=["aid", "pid"], how="left")._e.fillna(False).to_numpy(bool)
    rpos = args.ext_prec
    if rpos is None:
        rpos = float(pd.read_csv(f"{cfg.results('sucupira')}/prec_sibling.csv").set_index("subset").loc["band 1-5", "precision lower bound"])
    rpos = min(rpos, 1.0)
    log(f"external positives ({args.ext_pos}): {ext.sum()} pairs, soft label {rpos:.3f}")
out = p[["aid", "pid", "lattes", "declared", "h", "team_n"]].copy(); out["fold"] = fp
res = []

RUNS = [(rk, k, False) for rk, k in KS] + ([(rk + "X", k, True) for rk, k in KS] if args.ext_pos and args.ext_train else [])
for rk, k, xt in RUNS:
    eta = np.zeros(len(p)); g_c = np.zeros(c.nC); eta_a = np.zeros(len(pa)); eta_b = np.zeros(len(pb)); x0 = None
    for f in range(5):
        mx = ext & (fp != f) if xt else np.zeros(len(p), bool)   # external positives of the training folds only
        b, g, ok = fit(k, c.X, wp=(fp != f).astype(float), wc=(fc != f).astype(float), x0=x0,
                       **(dict(Xpos=c.X[mx], wpos=np.ones(mx.sum()), rpos=rpos) if xt else {}), **base)
        x0 = np.concatenate([b, g])
        eta[fp == f] = c.X[fp == f] @ b; g_c[fc == f] = c.Z[fc == f] @ g
        eta_a[fa == f] = Xa[fa == f] @ b; eta_b[fb == f] = Xb[fb == f] @ b
        log(f"k={rk} fold {f}: converged={ok}")

    # cross recalibration by half
    Xc = np.column_stack([np.ones(len(p)), eta]); Xca = np.column_stack([np.ones(len(pa)), eta_a]); Xcb = np.column_stack([np.ones(len(pb)), eta_b])
    cal = {}
    eta_cal, g_cal = np.zeros(len(p)), np.zeros(c.nC)
    for H in (0, 1):
        Xpl = np.vstack([Xca[ha == H], Xcb[hb == H]])
        ab, g, ok = fit(k, Xc, wp=(hp == H).astype(float), wc=(hc == H).astype(float), x0=np.r_[0.0, 1.0, np.zeros(c.Z.shape[1])],
                        Xpl=Xpl, wpl=np.ones(len(Xpl)), **base)
        o = 1 - H; cal[H] = ab
        eta_cal[hp == o] = Xc[hp == o] @ ab; g_cal[hc == o] = c.Z[hc == o] @ g
        log(f"k={rk} recalibration on half {H}: a={ab[0]:.3f} b={ab[1]:.3f} converged={ok}")
    eta_cal_a = np.where(ha == 0, Xca @ cal[1], Xca @ cal[0])          # placebo recalibrated by the other half
    eta_cal_b = np.where(hb == 0, Xcb @ cal[1], np.where(hb == 1, Xcb @ cal[0], np.nan))
    variants = [("raw", eta, g_c, eta_a, eta_b, None), ("cal", eta_cal, g_cal, eta_cal_a, eta_cal_b, cal)]
    if args.ext_pos:
        calx = {}; eta_x, g_x = np.zeros(len(p)), np.zeros(c.nC)
        for H in (0, 1):
            Xpl = np.vstack([Xca[ha == H], Xcb[hb == H]]); m = ext & (hp == H)
            ab, g, ok = fit(k, Xc, wp=(hp == H).astype(float), wc=(hc == H).astype(float), x0=np.r_[0.0, 1.0, np.zeros(c.Z.shape[1])],
                            Xpl=Xpl, wpl=np.ones(len(Xpl)), Xpos=Xc[m], wpos=np.ones(m.sum()), rpos=rpos, **base)
            o = 1 - H; calx[H] = ab
            eta_x[hp == o] = Xc[hp == o] @ ab; g_x[hc == o] = c.Z[hc == o] @ g
            log(f"k={rk} recalibration with external positives on half {H}: a={ab[0]:.3f} b={ab[1]:.3f} n_ext={m.sum()} converged={ok}")
        variants.append(("calx", eta_x, g_x, np.where(ha == 0, Xca @ calx[1], Xca @ calx[0]),
                         np.where(hb == 0, Xcb @ calx[1], np.where(hb == 1, Xcb @ calx[0], np.nan)), calx))

    for name, et, gg, ea, eb, cv in variants:
        pi = expit(et); pc = expit(gg)[c.jc]
        q = np.clip(k * pi, 0, 1 - 1e-12); l1q = np.log1p(-q)
        R = np.exp(np.bincount(c.jc, l1q, c.nC))[c.jc]; R_i = R / (1 - q)
        post = np.where(c.h_obs[c.jc] == 1,
                        np.where(c.s_obs == 1, 1.0, pi * (1 - k) / (1 - q)),
                        pi * (1 - pc + pc * (1 - k) * R_i) / (1 - pc * (1 - R)))
        tag = f"k{rk}_{name}"; out[f"pi_{tag}"] = pi.astype("float32"); out[f"post_{tag}"] = post.astype("float32")

        # per article (D1): P(0), P(1), P(2+), expected number of projects
        pp = np.clip(post, 0, 1 - 1e-9); la = pd.Series(np.log1p(-pp)).groupby(p.aid.values).sum()
        r1 = pd.Series(pp / (1 - pp)).groupby(p.aid.values).sum()
        P0 = np.exp(la); P1 = P0 * r1; En = pd.Series(post).groupby(p.aid.values).sum()
        decl_art = pd.Series(c.s_obs).groupby(p.aid.values).max()
        pa_pi = expit(ea); pb_pi = expit(eb[~np.isnan(eb)])
        d = p.declared.values == 1; no_team = p.team_n.values == 0
        # out-of-fold ranking on the declared articles (sanity: a monotone recalibration does not change the order if b > 0)
        order = pd.DataFrame({"aid": p.aid.values, "e": et, "s": c.s_obs})
        order = order[order.aid.isin(decl_art[decl_art == 1].index)]
        order["pos"] = order.groupby("aid").e.rank(ascending=False, method="average")
        mrr = (1 / order[order.s == 1].groupby("aid").pos.min()).mean()
        ncand = np.bincount(c.jc, minlength=c.nC).mean()
        res.append(dict(k=rk, recalibration=name,
                        a_b_half0=None if cv is None else f"{cv[0][0]:.2f}; {cv[0][1]:.2f}",
                        a_b_half1=None if cv is None else f"{cv[1][0]:.2f}; {cv[1][1]:.2f}",
                        pi_ext_pos=pi[ext].mean() if ext.any() else np.nan,
                        mrr_declared=mrr,
                        pi_declared=pi[d].mean(), pi_declared_with_team=pi[d & ~no_team].mean(), pi_declared_no_team=pi[d & no_team].mean(),
                        pi_undeclared=pi[~d].mean(), pi_undeclared_no_team=pi[~d & no_team].mean(),
                        pi_placebo_temporal=pa_pi.mean(), pi_placebo_off_author=pb_pi.mean(),
                        floor_per_copy=pb_pi.mean() * ncand,
                        links_per_copy_prior=np.bincount(c.jc, pi, c.nC).mean(),
                        links_per_copy_post=np.bincount(c.jc, post, c.nC).mean(),
                        links_per_copy_net=np.bincount(c.jc, pi, c.nC).mean() - pb_pi.mean() * ncand,   # prior minus the placebo floor
                        art_P0=P0.mean(), art_P1=P1.mean(), art_P2plus=(1 - P0 - P1).mean(), art_E_projects=En.mean(),
                        art_E_projects_undeclared=En[decl_art == 0].mean(), art_P2plus_undeclared=(1 - P0 - P1)[decl_art == 0].mean(),
                        art_declared_more_than_1=(pd.Series(c.s_obs).groupby(p.aid.values).sum() > 1)[decl_art == 1].mean()))
        log(f"k={rk} {name}: links/copy={res[-1]['links_per_copy_post']:.2f} placebo={pb_pi.mean():.4f} "
            f"declared without team={res[-1]['pi_declared_no_team']:.3f} P(2+)={res[-1]['art_P2plus']:.3f}")

os.makedirs(cfg.RES, exist_ok=True)
out.to_pickle(f"{D}/pi_pu_{T}{AM}.pkl")
r = pd.DataFrame(res); r.to_csv(f"{cfg.RES}/distribution_pu_{T}{AM}.csv", index=False)
pd.set_option("display.width", 250); print(r.set_index(["k", "recalibration"]).T.to_string())
