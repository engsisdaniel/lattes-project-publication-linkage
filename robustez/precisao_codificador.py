"""precisao_codificador: precisão da atribuição (par a par) com cada versão do modelo, fora da dobra.

Rótulo do dono: cópias com declaração (h = 1), onde o rótulo é o mais completo disponível (limite inferior da precisão, k < 1).
Rótulo "dono ou irmã": cópias em que dono e cópia irmã declararam (pipeline/p07_irmas.py, decl_irmas_pu_<A>.pkl).
Uso: python robustez/precisao_codificador.py [TAG ...]   (ex.: python robustez/precisao_codificador.py "" sup)
"""
from vinculo import config as cfg
import sys, os
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
D = cfg.D; N = cfg.AMOSTRA; AM = cfg.rotulo(N)
TAGS = sys.argv[1:] or ["", "sup"]
j = pd.read_pickle(f"{D}/decl_irmas_pu_{AM}.pkl").set_index(["aid", "pid"]).index
L = []
for tag in TAGS:
    o = pd.read_pickle(f"{D}/pi_pu_{tag}{AM}.pkl")
    o["s_or"] = o.declarado | o.set_index(["aid", "pid"]).index.isin(j)
    dist = pd.read_csv(f"{cfg.RES}/distribuicao_pu_{tag}{AM}.csv", dtype={"k": str}).set_index(["k", "recalibracao"])
    for col in ("pi_k1.0_sem", "pi_k0.8_cal"):
        for nome, sub, lab in [("dono", o[o.h == 1], "declarado"),
                               ("dono ou irmã", o[(o.h == 1) & o.pid.isin(j.get_level_values(1))], "s_or")]:
            y, s = sub[lab].values, sub[col].values
            lin = dict(modelo=tag or "MiniLM genérico", pi=col, rotulo=nome, pares=len(sub), positivos=int(y.sum()),
                       AP=average_precision_score(y, s), MRR_declarados=dist.loc[(col.split("_")[1][1:], col.split("_")[2]), "mrr_declarados"])
            for t in (0.7, 0.5, 0.3):
                m = s >= t; lin[f"n@{t}"] = int(m.sum()); lin[f"prec@{t}"] = y[m].mean() if m.any() else np.nan; lin[f"rev@{t}"] = y[m].sum() / y.sum()
            ordem = np.argsort(-s); tp = np.cumsum(y[ordem]); i = np.searchsorted(tp, 0.5 * tp[-1]); lin["prec@rev0.5"] = tp[i] / (i + 1)
            L.append(lin)
r = pd.DataFrame(L); os.makedirs(cfg.RES, exist_ok=True); r.to_csv(f"{cfg.RES}/precisao_atribuicao.csv", index=False)
pd.set_option("display.width", 250); print(r.round(3).to_string(index=False))
