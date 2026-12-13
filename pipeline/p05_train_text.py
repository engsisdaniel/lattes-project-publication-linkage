"""p05 (optional, GPU recommended): text encoder supervised by the declared pairs.

Fine-tuning of MiniLM (the same as in pipeline step 6) as a bi-encoder article (title) x project (name + description),
with MultipleNegativesRankingLoss: for each declared pair, the projects of the other pairs in the batch are the negatives.
One pair per researcher, so every negative is a project of another researcher: structurally impossible (like the
"off-author" placebo). Undeclared candidates of the same article are NOT used as negatives: with k ~ 0.45 many of them
are true links, and the encoder would learn to push undeclared links away (the naive approach the paper criticizes).
Remaining limitation: the positives are only declared pairs, so the text learns the pattern of those who declare (SI-1).

Split (D4): training uses only development researchers who are NOT in the PU sample (p03); the locked test set
is already outside development. Evaluation happens afterwards, on the PU sample, by recomputing the text features
(p06_features.py --model $DATA_DIR/minilm_sup --tag sup) and redoing p07 onwards with --tag sup.
WARNING, full database (SAMPLE=0): every development researcher is in the PU sample and nobody is left for
training. It would need cross-fitting by researcher fold (one encoder per fold), not implemented yet.

Usage: python pipeline/p05_train_text.py [--n 8000 (0 = one pair from each eligible researcher)] [--epochs 1] [--batch 32]
                                         [--maxlen 96] [--freeze 6] [--steps 0 (= all)]
On CPU (i5, 4 cores), about 7 s per batch: 8,000 pairs = 250 batches, about 30 min. On GPU, minutes.
Device: DEVICE from the environment (auto = cuda when available).
"""
from linkage import config as cfg
import argparse, os, time
import duckdb, numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=8000); ap.add_argument("--steps", type=int, default=0)
ap.add_argument("--batch", type=int, default=32); ap.add_argument("--maxlen", type=int, default=96)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--freeze", type=int, default=6, help="lower layers frozen (the vocabulary is always frozen)")
ap.add_argument("--out", default="minilm_sup", help="model folder, inside $DATA_DIR")
args = ap.parse_args()
D = cfg.D; SEED = cfg.SEED
MODEL = cfg.TEXT_MODEL
OUT = f"{D}/{args.out}"
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

con = cfg.duckdb_con()
test_ = cfg.test_ids()
pu = pd.read_pickle(f"{D}/pairs_pu_{cfg.label()}.pkl")[["lattes", "aid", "pid"]]
con.register("pu", pu)
# D5: also leave out the pairs whose project (normalized name + start) or article (normalized title) appears in the PU sample,
# so that the copy of the same project in a coauthor's CV does not leak memorized text into the evaluation
pos = con.execute("""
with pp as (select distinct split_part(pid,'|',2) || '|' || split_part(pid,'|',3) k from pu),
     pa as (select distinct split_part(aid,'|',2) k from pu)
select p.aid, p.pid, p.lattes from pairs p
where p.declared and p.lattes not in (select lattes from pu) and p.lattes not in (select lattes from test)
  and split_part(p.pid,'|',2) || '|' || split_part(p.pid,'|',3) not in (select k from pp)
  and split_part(p.aid,'|',2) not in (select k from pa)
""").fetchdf()
pos = pos.sample(frac=1, random_state=SEED).drop_duplicates("lattes")   # one declared pair per researcher
if args.n: pos = pos.head(args.n)
assert not (set(pos.lattes) & test_), "training contains a test CV"
if len(pos) < args.batch:
    raise SystemExit("no training pairs outside the PU sample (SAMPLE=0?): see the cross-fitting note at the top of the file")
con.register("pos", pos)
tx = con.execute("""
select 'a' t, aid id, coalesce(title,'') txt from dev_art where aid in (select aid from pos)
union all
select 'p', pid, coalesce(name,'') || '. ' || coalesce(description,'') from dev_proj where pid in (select pid from pos)
""").fetchdf()
ta = dict(zip(tx[tx.t == "a"].id, tx[tx.t == "a"].txt)); tp = dict(zip(tx[tx.t == "p"].id, tx[tx.t == "p"].txt.str.slice(0, 2000)))
d = pos
log(f"training pairs {len(d)} | researchers {d.lattes.nunique()}")

import torch
from sentence_transformers import SentenceTransformer, losses
torch.manual_seed(SEED)
DEV = cfg.device(); log("device", DEV)
m = SentenceTransformer(MODEL, device=DEV); m.max_seq_length = args.maxlen
loss_fn = losses.MultipleNegativesRankingLoss(m)
# freeze the embedding table (250 thousand-token vocabulary): most of the parameters and the CPU bottleneck
m[0].auto_model.embeddings.requires_grad_(False)
for layer in m[0].auto_model.encoder.layer[:args.freeze]: layer.requires_grad_(False)   # and the lower ones: tune only the upper layers
A_ = [ta[a] for a in d.aid]; P_ = [tp[p] for p in d.pid]
rng = np.random.default_rng(SEED); L = args.batch; batches = []
for _ in range(args.epochs):   # with 1 epoch, the same order as the pilot
    order = rng.permutation(len(d)); batches += [order[i:i + L] for i in range(0, len(order) - L + 1, L)]
if args.steps: batches = batches[:args.steps]
opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=2e-5)
wu = max(1, int(0.1 * len(batches)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / wu) * max(0.0, (len(batches) - t) / max(1, len(batches) - wu)) if t >= wu else (t + 1) / wu)
m.train(); total = 0.0
for t, b in enumerate(batches):
    feats = [{k: v.to(m.device) for k, v in m.tokenize([X[i] for i in b]).items()} for X in (A_, P_)]
    l = loss_fn(feats, None); opt.zero_grad(); l.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); total += l.item()
    if (t + 1) % 25 == 0: log(f"step {t + 1}/{len(batches)} mean loss {total / 25:.3f}"); total = 0.0
m.max_seq_length = 128; m.eval(); m.save(OUT); log("saved", OUT)   # encodes with the same length as the reference model
