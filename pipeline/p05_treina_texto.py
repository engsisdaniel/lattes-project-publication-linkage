"""p05 (opcional, GPU recomendada): codificador de texto supervisionado pelos pares declarados.

Ajuste fino do MiniLM (o mesmo do passo 6 do pipeline) como bi-codificador artigo (título) x projeto (nome + descrição),
com MultipleNegativesRankingLoss: para cada par declarado, os projetos dos outros pares do lote são os negativos.
Um par por pesquisador, então todo negativo é projeto de outro pesquisador: estruturalmente impossível (como o placebo
"fora do autor"). NÃO se usa candidato não declarado do mesmo artigo como negativo: com k ~ 0,45 boa parte deles é
vínculo verdadeiro, e o codificador aprenderia a afastar vínculos não declarados (a abordagem ingênua que o artigo critica).
Limitação que permanece: os positivos são só pares declarados, então o texto aprende o padrão de quem declara (SI-1).

Divisão (D4): o treino usa só pesquisadores do desenvolvimento que NÃO estão na amostra PU (p03); o teste travado
já está fora do desenvolvimento. A avaliação é feita depois, na amostra PU, recalculando as features de texto
(p06_features.py --modelo $DATA_DIR/minilm_sup --tag sup) e refazendo p07 em diante com --tag sup.
ATENÇÃO, base completa (AMOSTRA=0): todos os pesquisadores do desenvolvimento estão na amostra PU e não sobra ninguém para
treinar. Seria preciso ajuste cruzado por dobra de pesquisadores (um codificador por dobra), ainda não implementado.

Uso: python pipeline/p05_treina_texto.py [--n 8000 (0 = um par de cada pesquisador elegível)] [--epocas 1] [--lote 32]
                                         [--maxlen 96] [--congelar 6] [--passos 0 (= todas)]
No CPU (i5, 4 núcleos), uns 7 s por lote: 8.000 pares = 250 lotes, uns 30 min. Em GPU, minutos.
Dispositivo: DISPOSITIVO do ambiente (auto = cuda se houver).
"""
from vinculo import config as cfg
import argparse, os, time
import duckdb, numpy as np, pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=8000); ap.add_argument("--passos", type=int, default=0)
ap.add_argument("--lote", type=int, default=32); ap.add_argument("--maxlen", type=int, default=96)
ap.add_argument("--epocas", type=int, default=1)
ap.add_argument("--congelar", type=int, default=6, help="camadas de baixo congeladas (o vocabulário fica sempre congelado)")
ap.add_argument("--saida", default="minilm_sup", help="pasta do modelo, dentro de $DATA_DIR")
args = ap.parse_args()
D = cfg.D; SEED = cfg.SEED
MODELO = cfg.MODELO_TEXTO
SAIDA = f"{D}/{args.saida}"
t0 = time.time()
def log(*a): print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)

con = cfg.duckdb_con()
teste_ = cfg.teste_ids()
pu = pd.read_pickle(f"{D}/pares_pu_{cfg.rotulo()}.pkl")[["lattes", "aid", "pid"]]
con.register("pu", pu)
# D5: fora também os pares cujo projeto (nome normalizado + início) ou artigo (título normalizado) aparece na amostra PU,
# para que a cópia do mesmo projeto no currículo de um coautor não vaze texto memorizado para a avaliação
pos = con.execute("""
with pp as (select distinct split_part(pid,'|',2) || '|' || split_part(pid,'|',3) k from pu),
     pa as (select distinct split_part(aid,'|',2) k from pu)
select p.aid, p.pid, p.lattes from pares p
where p.declarado and p.lattes not in (select lattes from pu) and p.lattes not in (select lattes from teste)
  and split_part(p.pid,'|',2) || '|' || split_part(p.pid,'|',3) not in (select k from pp)
  and split_part(p.aid,'|',2) not in (select k from pa)
""").fetchdf()
pos = pos.sample(frac=1, random_state=SEED).drop_duplicates("lattes")   # um par declarado por pesquisador
if args.n: pos = pos.head(args.n)
assert not (set(pos.lattes) & teste_), "treino contém currículo do teste"
if len(pos) < args.lote:
    raise SystemExit("sem pares de treino fora da amostra PU (AMOSTRA=0?): ver a nota de ajuste cruzado no topo do arquivo")
con.register("pos", pos)
tx = con.execute("""
select 'a' t, aid id, coalesce(titulo,'') texto from dev_art where aid in (select aid from pos)
union all
select 'p', pid, coalesce(nome,'') || '. ' || coalesce(descricao,'') from dev_proj where pid in (select pid from pos)
""").fetchdf()
ta = dict(zip(tx[tx.t == "a"].id, tx[tx.t == "a"].texto)); tp = dict(zip(tx[tx.t == "p"].id, tx[tx.t == "p"].texto.str.slice(0, 2000)))
d = pos
log(f"pares de treino {len(d)} | pesquisadores {d.lattes.nunique()}")

import torch
from sentence_transformers import SentenceTransformer, losses
torch.manual_seed(SEED)
DEV = cfg.dispositivo(); log("dispositivo", DEV)
m = SentenceTransformer(MODELO, device=DEV); m.max_seq_length = args.maxlen
perda = losses.MultipleNegativesRankingLoss(m)
# congela a tabela de embeddings (vocabulário de 250 mil tokens): é a maior parte dos parâmetros e o gargalo no CPU
m[0].auto_model.embeddings.requires_grad_(False)
for camada in m[0].auto_model.encoder.layer[:args.congelar]: camada.requires_grad_(False)   # e as de baixo: ajuste só nas de cima
A_ = [ta[a] for a in d.aid]; P_ = [tp[p] for p in d.pid]
rng = np.random.default_rng(SEED); L = args.lote; lotes = []
for _ in range(args.epocas):   # com 1 época, a mesma ordem do piloto
    ordem = rng.permutation(len(d)); lotes += [ordem[i:i + L] for i in range(0, len(ordem) - L + 1, L)]
if args.passos: lotes = lotes[:args.passos]
opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=2e-5)
aq = max(1, int(0.1 * len(lotes)))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / aq) * max(0.0, (len(lotes) - t) / max(1, len(lotes) - aq)) if t >= aq else (t + 1) / aq)
m.train(); soma = 0.0
for t, b in enumerate(lotes):
    feats = [{k: v.to(m.device) for k, v in m.tokenize([X[i] for i in b]).items()} for X in (A_, P_)]
    l = perda(feats, None); opt.zero_grad(); l.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); soma += l.item()
    if (t + 1) % 25 == 0: log(f"passo {t + 1}/{len(lotes)} perda média {soma / 25:.3f}"); soma = 0.0
m.max_seq_length = 128; m.eval(); m.save(SAIDA); log("salvo", SAIDA)   # codifica com o mesmo comprimento do modelo de referência
