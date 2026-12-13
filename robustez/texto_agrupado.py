"""texto_agrupado: discriminação agrupada entre pesquisadores (todos os pares candidatos num só limiar).

Dentro de uma consulta, qualquer deslocamento que dependa só do artigo ou do autor não muda a ordem.
Num classificador por par com limiar comum (π_ij > τ, §6), o nível basal do autor passa a importar.
Esta métrica mede isso: ROC-AUC e precisão média (AP) de declarado vs. não declarado, agrupando os
pares de todas as consultas. IC por bootstrap de pesquisadores (B = 100).
Uso: python robustez/texto_agrupado.py pares_tfidf [pares_emb_am2000 ...]
"""
from vinculo import config as cfg
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

D = cfg.D
B, SEED = 100, 20261208
for arq in sys.argv[1:]:
    p = pd.read_pickle(f"{D}/{arq}.pkl")
    p = p[p.groupby("aid").aid.transform("size") >= 2]
    codes = p.lattes.astype("category").cat.codes.values; n = codes.max() + 1
    rng = np.random.default_rng(SEED)
    W = [np.bincount(rng.integers(0, n, n), minlength=n)[codes] for _ in range(B)]
    y = p.declarado.values
    rows = []
    for k in [c for c in p.columns if c in ("temporal", "cos", "delta_art", "resid", "resid_z", "cos+temporal") or c.startswith("csls")]:
        s = p[k].values
        auc = [roc_auc_score(y, s, sample_weight=w) for w in W]
        apr = [average_precision_score(y, s, sample_weight=w) for w in W]
        rows.append(dict(ordem=k, auc=roc_auc_score(y, s), auc_lo=np.percentile(auc, 2.5), auc_hi=np.percentile(auc, 97.5),
                         ap=average_precision_score(y, s), ap_lo=np.percentile(apr, 2.5), ap_hi=np.percentile(apr, 97.5),
                         prevalencia=y.mean(), n_pares=len(y)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f"{cfg.RES}/{arq}_agrupado.csv", index=False)
