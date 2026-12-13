"""arbitro_positivos: árbitro externo entre estimadores com os positivos sabidos (pares declarados por uma cópia irmã).
Nesses pares y = 1, então a fração declarada pelo dono é uma estimativa direta de c nesse subconjunto.
Compara com o c que cada estimador implica para os mesmos pares (ajuste em toda a amostra).
Ressalva: dono e irmã do mesmo projeto podem partilhar diligência, então a fração observada tende a superestimar c.
Uso: python robustez/arbitro_positivos.py [--tag sup]
"""
from vinculo import config as cfg
import os, sys, argparse, numpy as np, pandas as pd
sys.argv = [sys.argv[0], str(cfg.AMOSTRA), "--R", "0"] + sys.argv[1:]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "estimadores_pu.py")).read()
exec(src[:src.index("# ---------------- ajuste em toda a amostra")])
j = pd.read_pickle(f"{D}/decl_irmas_pu_{AM}.pkl")[["aid", "pid"]]
kp = p.reset_index().merge(j, on=["aid", "pid"])["index"].values
y = s_obs[kp]; cps = p.pid.values[kp]
rng = np.random.default_rng(1); idx = pd.Series(np.arange(len(kp))).groupby(cps).indices; L = list(idx)
B = [y[np.concatenate([idx[c_] for c_ in rng.choice(L, len(L))])].mean() for _ in range(2000)]
print(f"positivos sabidos {len(kp)} | cópias {len(L)} | declarados pelo dono {y.mean():.3f} [{np.percentile(B, 2.5):.3f}; {np.percentile(B, 97.5):.3f}]")
um_p, um_c = np.ones(len(p)), np.ones(nC)
for met in METODOS:
    F = roda(met, s_obs, um_p, um_c)
    print(f"{met:12s} c implicado nos positivos sabidos: {F['c_par'][kp].mean():.3f}")
