"""resumos_ganho: ganho de acrescentar o resumo do OpenAlex ao texto do artigo.

Comparação PAREADA: mesmas consultas, mesmos candidatos, mesmos pesquisadores; só o vetor do artigo muda
(título  ->  título + resumo, quando há resumo). Diferenças com IC 95% por bootstrap de pesquisadores (D4).
Estratos: o artigo da consulta tem resumo?; via do resumo (DOI do Lattes, casamento por título, nenhum);
idioma do artigo; década de publicação. No estrato "sem resumo" o vetor do artigo não muda, então
qualquer diferença ali vem só da vizinhança do CSLS (outros artigos do autor) ou do reajuste do modelo:
serve de controle.

Uso: python robustez/resumos_ganho.py   (depois de texto_ranking.py --resumos e texto_modelo.py nas duas versões)
"""
from vinculo import config as cfg
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score

D = cfg.D
SEED = cfg.SEED_RANKING; B_MRR, B_AP = 1000, 200
ESC = {"cos": "cos (sem ajuste)", "csls3": "CSLS_3 (sem ajuste)", "log_texto": "logística: texto", "log_todas": "logística: todas"}


def carrega(suf):
    p = pd.read_pickle(f"{D}/pares_{suf.replace('comb_am', 'res_am')}.pkl")
    e = pd.read_pickle(f"{D}/escores_{suf}.pkl")
    p = p[p.groupby("aid").aid.transform("size") >= 2]
    return p.merge(e[["aid", "pid", "log_texto", "log_todas"]], on=["aid", "pid"], validate="1:1")


VAR = sys.argv[1] if len(sys.argv) > 1 else "embres_am2000"
BASE = sys.argv[2] if len(sys.argv) > 2 else "emb_am2000"
a, b = carrega(BASE), carrega(VAR)
k = ["aid", "pid", "lattes", "declarado"]
m = a[k + ["ano", "idioma_art"] + list(ESC)].merge(b[k + list(ESC)], on=k, suffixes=("_0", "_1"), validate="1:1")
assert len(m) == len(a) == len(b), "as duas versões não têm os mesmos pares"
RZ = f"{D}/resumos_emb_" + BASE.split("_")[-1] + ".pkl"   # ex.: resumos_emb_am2000.pkl
via = pd.read_pickle(RZ).set_index("aid").via.replace("", "nenhum")
m["via"] = m.aid.map(via).fillna("nenhum")
tem = pd.read_pickle(RZ).set_index("aid").resumo.fillna("").str.len() > 50
m["tem_resumo"] = m.aid.map(tem).fillna(False).astype(bool)
m["decada"] = pd.cut(m.ano.astype(float), [0, 1999, 2009, 2019, 3000], labels=["até 1999", "2000-09", "2010-19", "2020+"]).astype(str)
top = m.idioma_art.value_counts().index[:3]; m["idioma"] = m.idioma_art.where(m.idioma_art.isin(top), "outro")
m["resumo"] = m.tem_resumo.map({True: "com resumo", False: "sem resumo"})
print("pares", len(m), "consultas", m.aid.nunique(), "pesquisadores", m.lattes.nunique())
print("consultas cujo artigo tem resumo:", round(m.groupby("aid").tem_resumo.first().mean(), 3))

# ---------------- métricas por consulta ----------------
Q = m.groupby("aid")[["lattes", "resumo", "via", "decada", "idioma"]].first()
for s in ESC:
    for v in ("0", "1"):
        rk = m.groupby("aid")[f"{s}_{v}"].rank(ascending=False, method="average")
        rel = m.declarado
        Q[f"rr_{s}_{v}"] = (1 / rk[rel]).groupby(m.aid[rel]).max()
        Q[f"r1_{s}_{v}"] = (rk[rel] <= 1).groupby(m.aid[rel]).mean()

own = Q.lattes.astype("category"); oc = own.cat.codes.values; n_own = oc.max() + 1
pc = m.lattes.map(dict(zip(own.values, oc))).values
rng = np.random.default_rng(SEED)
W = [np.bincount(rng.integers(0, n_own, n_own), minlength=n_own) for _ in range(B_MRR)]


def ic(v): return np.percentile(v, [2.5, 97.5])


def resume(mask_q, mask_p, nome_estrato, valor):
    out = []
    qc, cnt = oc[mask_q], np.bincount(oc[mask_q], minlength=n_own)
    for s, rot in ESC.items():
        lin = dict(estrato=nome_estrato, valor=valor, escore=rot, consultas=int(mask_q.sum()))
        for met in ("rr", "r1"):
            x0, x1 = Q[f"{met}_{s}_0"].values[mask_q], Q[f"{met}_{s}_1"].values[mask_q]
            s0, s1 = np.bincount(qc, x0, n_own), np.bincount(qc, x1, n_own)
            d = [(w @ (s1 - s0)) / (w @ cnt) for w in W]
            nm = "mrr" if met == "rr" else "rec1"
            lin.update({f"{nm}_sem": x0.mean(), f"{nm}_com": x1.mean(), f"d_{nm}": x1.mean() - x0.mean()})
            lin[f"d_{nm}_lo"], lin[f"d_{nm}_hi"] = ic(d)
        y = m.declarado.values[mask_p]; s0, s1 = m[f"{s}_0"].values[mask_p], m[f"{s}_1"].values[mask_p]
        ap0, ap1 = average_precision_score(y, s0), average_precision_score(y, s1)
        dd = []
        for w in W[:B_AP]:
            ww = w[pc[mask_p]]
            dd.append(average_precision_score(y, s1, sample_weight=ww) - average_precision_score(y, s0, sample_weight=ww))
        lin.update(ap_sem=ap0, ap_com=ap1, d_ap=ap1 - ap0); lin["d_ap_lo"], lin["d_ap_hi"] = ic(dd)
        out.append(lin)
    return out


R = resume(np.ones(len(Q), bool), np.ones(len(m), bool), "total", "total")
mq = m.aid.map(Q.resumo)
for est in ("resumo", "via", "decada", "idioma"):
    for val in sorted(Q[est].unique()):
        mask_q = (Q[est] == val).values
        if mask_q.sum() < 200: continue
        R += resume(mask_q, m.aid.map(Q[est]).eq(val).values, est, val)
    print("estrato", est, "pronto", flush=True)

r = pd.DataFrame(R)
os.makedirs(cfg.RES, exist_ok=True); r.to_csv(f"{cfg.RES}/ganho_{VAR}_vs_{BASE}.csv", index=False)
pd.set_option("display.width", 220)
col = ["estrato", "valor", "escore", "consultas", "mrr_sem", "mrr_com", "d_mrr", "d_mrr_lo", "d_mrr_hi", "d_rec1", "ap_sem", "ap_com", "d_ap", "d_ap_lo", "d_ap_hi"]
print(r[col].round(3).to_string(index=False))
