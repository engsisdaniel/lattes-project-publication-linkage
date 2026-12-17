"""p06: features x_ij of every pair of the non-selected sample (p03_sample.py).

Same features as the reference model (robustness/text_model.py, without "owner is coordinator"):
  text: cos and CSLS_3 (MiniLM, title only, revised D2), empty description
  time: years to the start and to the end, inside the window, imputed end, duration
  team: coauthor-members (count and fractions), team with the owner only, coordinator is coauthor
  competition: ln of the article's number of candidates
No feature reads the declaration (s) nor any declarant attribute (stratum g).
Text encoding is the long step (about 40 min on CPU for the 2,000 sample) and is cached.

Usage: python pipeline/p06_features.py [N] [--tag sup] [--model PATH_OR_NAME]
  e.g.: python pipeline/p06_features.py --tag sup --model "$DATA_DIR/minilm_sup"  (encoder fine-tuned in p05)
Device: DEVICE from the environment (auto = cuda when available). On the full database there are tens of millions of pairs:
the cosine is computed in blocks so as not to materialize the pairs x dimension matrix.
"""
from linkage import config as cfg
import os, sys, time
import duckdb, numpy as np, pandas as pd
from linkage.team import team_features, pair_cos

import argparse
ap = argparse.ArgumentParser(); ap.add_argument("N", nargs="?", type=int, default=cfg.SAMPLE)
ap.add_argument("--tag", default=""); ap.add_argument("--model", default=cfg.TEXT_MODEL)
ap.add_argument("--batch", type=int, default=256)
args = ap.parse_args()
N = args.N; AM = cfg.label(N); D = cfg.D; TAG = args.tag; MODEL = args.model
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

p = pd.read_pickle(f"{D}/pairs_pu_{AM}.pkl").sort_values(["lattes", "aid", "pid"]).reset_index(drop=True)
con = cfg.duckdb_con()
con.register("own", pd.DataFrame({"lattes": p.lattes.unique()}))
arts = con.execute("select aid, lattes, coalesce(title, '') title from dev_art where lattes in (select lattes from own) order by lattes, aid").fetchdf()
projs = con.execute("""select pid, lattes, coalesce(name,'') || '. ' || coalesce(description,'') txt from dev_proj
                       where lattes in (select lattes from own) order by lattes, pid""").fetchdf()
projs = projs[projs.pid.isin(set(p.pid))].reset_index(drop=True)
log("articles", len(arts), "projects", len(projs), "pairs", len(p))

cache = f"{D}/vectors_pu_{TAG}{AM}.npz"
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    assert (z["aid"] == arts.aid.values).all() and (z["pid"] == projs.pid.values).all(), "cache misaligned"
    A, P = z["A"], z["P"]; log("vectors read from the cache")
else:
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(MODEL, device=cfg.device()); log("encoder", MODEL, "on", m.device)
    A = m.encode(arts.title.tolist(), batch_size=args.batch, normalize_embeddings=True, show_progress_bar=True); log("titles encoded")
    P = m.encode(projs.txt.str.slice(0, 2000).tolist(), batch_size=max(args.batch // 4, 8), normalize_embeddings=True, show_progress_bar=True)
    np.savez(cache, A=A, P=P, aid=arts.aid.values, pid=projs.pid.values); log("projects encoded")

# ---------------- cos and CSLS_3, per researcher ----------------
ai = pd.Series(np.arange(len(arts)), index=arts.aid)[p.aid].values
pj = pd.Series(np.arange(len(projs)), index=projs.pid)[p.pid].values
p["cos"] = pair_cos(A, P, ai, pj)
# r_T^3(i, -j): mean of the article's 3 largest cosines with its OTHER candidates (j excluded), symmetric with r_S^3(j, -i):
# neither neighbourhood contains the pair being scored. With a single candidate the neighbourhood is empty: r_T = 0
# (the case is identified by log_ncand = 0). rT3_all (all candidates) is kept for the placebos, whose project is never a
# candidate of the article, so excluding it changes nothing.
rk = p.groupby("aid").cos.rank(method="first", ascending=False)
p["rT3_all"] = p.cos.where(rk <= 3).groupby(p.aid).transform("mean")
s4 = p.cos.where(rk <= 4).groupby(p.aid).transform("sum")
c4 = p.groupby("aid").cos.transform("size").clip(upper=4)
others_top = np.where(c4 > 1, (s4 - p.cos) / (c4 - 1).clip(lower=1), 0.0)   # j among the 3 largest: top-4 without j
p["rT3"] = np.where(rk <= 3, others_top, p.rT3_all)
# r_S^3(j): mean of the project's 3 largest cosines with the author's other articles (i excluded)
rS = np.zeros(len(p), np.float32)
a_rng = arts.groupby("lattes").indices; p_rng = projs.groupby("lattes").indices
for own_, idx in p.groupby("lattes").indices.items():
    ia, ip = a_rng[own_], p_rng[own_]
    Mx = P[ip] @ A[ia].T                                    # projects x articles of the author
    n = Mx.shape[1]
    if n == 1: rS[idx] = 0.0; continue
    k = min(4, n)
    arg = np.argsort(-Mx, axis=1)[:, :k]; top = np.take_along_axis(Mx, arg, 1)
    lp = pd.Series(np.arange(len(ip)), index=ip)[pj[idx]].values
    la = pd.Series(np.arange(len(ia)), index=ia)[ai[idx]].values
    self_ = Mx[lp, la]
    in_top = (arg[lp, :min(3, n)] == la[:, None]).any(1)   # is the article itself among the 3 largest?
    m3 = np.where(in_top, (top[lp].sum(1) - self_) / (k - 1), top[lp, :3].mean(1))
    rS[idx] = m3
p["rS3"] = rS
p["csls3"] = 2 * p.cos - p.rT3 - p.rS3
log("text done")

# ---------------- time, competition, team ----------------
p["d_start"] = p.pub_year - p.t_start; p["d_end"] = p.pub_year - p.t_end_imp
p["inside"] = ((p.pub_year >= p.t_start) & (p.pub_year <= p.t_end_imp)).astype(int)
p["dur"] = (p.t_end_imp - p.t_start).clip(0, 40); p["end_imputed"] = p.end_imputed.astype(int)
p["desc_empty"] = (p.desc_len.fillna(0) == 0).astype(int)
p["log_ncand"] = np.log(p.groupby("aid").aid.transform("size"))
tm = team_features(p, con, f"{D}/members_pu_{AM}.csv.gz", f"{D}/authors_pu_{AM}.csv.gz")
p = pd.concat([p, tm], axis=1)
log("pairs with a coauthor-member:", round((p.team_n > 0).mean(), 3), "| among declared:", round((p.team_n[p.declared] > 0).mean(), 3))
p.to_pickle(f"{D}/feat_pu_{TAG}{AM}.pkl"); log("saved", f"{D}/feat_pu_{TAG}{AM}.pkl")
