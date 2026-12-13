"""Teste de estabilidade do ranking de projetos sob a incerteza do vínculo artigo→projeto.

Pergunta: a incerteza que sobra em pi_ij muda a posição dos projetos no ranking que a dissertação consome?
Pipeline imitado (figura do Daniel): artigos vinculados (0 ou mais projetos, D1) → escore do artigo → dividir crédito
e agregar → escore do projeto (soma ou média dos 3 melhores) → posição.

SUBSTITUTO DO ESCORE DO ARTIGO (inéditos/adoção não existe aqui):
  --escore lognormal (padrão): escore fixo por artigo, sorteado uma vez de LogNormal(0, 1,2), assimetria parecida com a de
      citações, independente de pi. Fixo entre sorteios: só o vínculo varia. Três sementes (--sementes) para ver se o
      resultado depende do escore sorteado.
  --escore unitario: todo artigo vale 1 (soma = contagem de artigos; a média dos 3 melhores fica quase degenerada).
Crédito: um artigo ligado a n projetos no sorteio dá escore/n a cada um. Média dos 3 melhores = soma dos 3 maiores / 3
(projeto com menos de 3 artigos completa com zero).

Unidade: registro do projeto no currículo de cada membro (pid), pois a amostra não tem a deduplicação final (D5).
Versão no projeto deduplicado (--projetos ARQ.csv, colunas pid,projeto): as cópias do mesmo projeto viram uma unidade;
um artigo ligado a várias cópias do mesmo projeto conta uma vez, com peso 1 - prod(1 - w) (no sorteio, o máximo).
Cópia sem linha no arquivo fica como projeto próprio. O mapeamento vem da deduplicação final (pendente; rodar no servidor).
Só projetos com algum candidato entram (os sem candidato ficam empatados em zero em qualquer cenário).

Cenários:
  MC      cada par não declarado ~ Bernoulli(pi) (posterior, fora da dobra, D4); declarado pelo dono = 1. B sorteios.
  frac    soma ponderada determinística (D3): crédito esperado.
  decl    só declarados (o ranking que existe hoje).
  faixas  declarado ou pi>=0,7 vale 1; 0,1<=pi<0,7 entra com peso pi; pi<0,1 fica fora.
  Gamma   odds de pi dos não declarados multiplicadas por Gamma em {0,5; 2} (erro sistemático de calibração; SI-1 violada).
  dilig   declarados também com pi (a priori), sem o 1 forçado: mede quanto o ranking premia quem declara.
  outro pi  o ranking fracionado com cada coluna pi_* disponível (faixa de k e recalibração).

Medidas: Kendall tau-b entre sorteios e entre cenários; sobreposição do decil superior; largura do intervalo de 95%
da posição percentil por projeto, por tamanho (artigos esperados) e por período de início; deslocamento em relação ao
ranking só com declarados por período (os recentes declaram menos).
Atenção: Kendall entre sorteios mede só o ruído de sortear vínculos dado pi; o erro sistemático de pi aparece em
Gamma, nas colunas de pi e na comparação com 'decl'. A posição final da dissertação mistura outras métricas, então
este é o pior caso (o componente sozinho).

Saídas: resultados/ranking/<pi>/*.csv
Uso: python robustez/ranking_estabilidade.py [--pi k0.8_cal] [--B 500]
"""
from vinculo import config as cfg
import argparse, os, warnings
import duckdb, numpy as np, pandas as pd
from scipy.stats import kendalltau, rankdata
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--pi", default="k0.8_cal", help="sufixo: usa post_<pi> (posterior) e pi_<pi> (a priori)")
ap.add_argument("--B", type=int, default=500); ap.add_argument("--pares_kendall", type=int, default=200)
ap.add_argument("--escore", default="lognormal", choices=["lognormal", "unitario"])
ap.add_argument("--sementes", type=int, default=3)
ap.add_argument("--projetos", default="", help="CSV pid,projeto para o ranking no projeto deduplicado")
a = ap.parse_args()
D = cfg.D; N = cfg.AMOSTRA; AM = cfg.rotulo(N)
R = f"{cfg.RES}/ranking/{a.pi}_{a.escore}" + ("_dedup" if a.projetos else ""); os.makedirs(R, exist_ok=True)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
def mostra(nome, df): df.to_csv(f"{R}/{nome}.csv"); print(f"\n=== {nome}\n{df.round(4).to_string()}", flush=True)

o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")
if os.path.exists(cfg.arq_teste()):
    teste = cfg.teste_ids()
    assert not (set(o.lattes) & teste), "amostra contém currículo do teste"
PRI = f"pi_{a.pi}"; POS = f"post_{a.pi}" if f"post_{a.pi}" in o else PRI
print(f"pi usado nos não declarados: {POS} | a priori (variante diligência): {PRI}")
COLS_PI = [c for c in o.columns if c.startswith("pi_")]
o = o[["aid", "pid", "lattes", "declarado", "h"] + sorted(set(COLS_PI + [POS]))].reset_index(drop=True)
dec = o.declarado.values.astype(bool)
g, pids = pd.factorize(o.pid); NP = len(pids)
ai, aids = pd.factorize(o.aid); NA = len(aids)
print(f"pares {len(o)} | artigos {NA} | registros de projeto {NP} | pesquisadores {o.lattes.nunique()} | declarados {dec.sum()}")

con = cfg.duckdb_con()
pj = con.execute("select pid, ini from dev_proj").fetchdf().drop_duplicates("pid").set_index("pid").ini
ini = pd.Series(pids).map(pj).values.astype(float)
periodo = pd.cut(ini, [-np.inf, 1999, 2009, 2019, np.inf], labels=["até 1999", "2000–09", "2010–19", "2020+"]).astype(str)
periodo[np.isnan(ini)] = "sem data"
h_proj = pd.Series(o.h.values).groupby(g).max().reindex(range(NP)).values
agrega = lambda w: w
if a.projetos:   # ranking no projeto deduplicado
    mp = pd.read_csv(a.projetos, dtype=str).drop_duplicates("pid").set_index("pid").projeto
    proj_par = o.pid.map(mp)
    print(f"cópias com projeto deduplicado no arquivo: {o.pid.drop_duplicates().isin(mp.index).mean():.3f}")
    gp, projs = pd.factorize(proj_par.fillna(o.pid)); NPJ = len(projs)
    reg2proj = pd.Series(gp).groupby(g).first().reindex(range(NP)).values
    u, uk = pd.factorize(ai.astype(np.int64) * NPJ + gp)
    def agrega(w): return 1 - np.exp(np.bincount(u, np.log1p(-np.clip(w, 0, 1 - 1e-12)), len(uk)))
    ini = pd.Series(ini).groupby(reg2proj).min().reindex(range(NPJ)).values
    h_proj = pd.Series(h_proj).groupby(reg2proj).max().reindex(range(NPJ)).values
    periodo = pd.cut(ini, [-np.inf, 1999, 2009, 2019, np.inf], labels=["até 1999", "2000–09", "2010–19", "2020+"]).astype(str)
    periodo[np.isnan(ini)] = "sem data"
    ai, g, NP = (uk // NPJ).astype(np.int64), (uk % NPJ).astype(np.int64), NPJ
    print(f"projetos deduplicados: {NP} | pares artigo-projeto: {len(uk)}")

def odds(p, G): return G * p / (1 - p + G * p)

def escores(w, sc):
    """w: peso do vínculo por par (0/1 no sorteio ou fração). Crédito dividido por n (soma dos pesos do artigo)."""
    w = agrega(w)
    n = np.bincount(ai, weights=w, minlength=NA); n[n == 0] = 1
    v = w * sc[ai] / n[ai]
    soma = np.bincount(g, weights=v, minlength=NP)
    ordem = np.lexsort((-v, g)); gs = g[ordem]
    ini_g = np.searchsorted(gs, np.arange(NP)); pos = np.arange(len(gs)) - ini_g[gs]
    m = pos < 3
    top3 = np.bincount(gs[m], weights=v[ordem][m], minlength=NP) / 3
    return soma, top3

def pct(x): return rankdata(-x, method="average") / len(x)          # 0 = topo
def tau(x, y): return kendalltau(x, y, variant="b")[0]
def top10(x, y):
    k = max(int(0.1 * len(x)), 1); A = set(np.argsort(-x)[:k]); B = set(np.argsort(-y)[:k]); return len(A & B) / k

p_pos = np.where(dec, 1.0, o[POS].values); p_pri = o[PRI].values
tam = np.bincount(g, weights=agrega(p_pos), minlength=NP)                     # artigos esperados por registro
faixa_tam = pd.cut(tam, [-np.inf, 1, 3, 10, np.inf], labels=["<1", "1–3", "3–10", "10+"]).astype(str)
print(f"artigos esperados por registro: mediana {np.median(tam):.2f} | p90 {np.quantile(tam, .9):.2f}")

AGG = ["soma", "top3"]
RES_K, RES_C, RES_POS, RES_DESL = [], [], [], []
for sem in range(a.sementes):
    rng = np.random.default_rng(20261213 + sem)
    sc = rng.lognormal(0, 1.2, NA) if a.escore == "lognormal" else np.ones(NA)
    # --- cenários determinísticos
    det = {"frac": escores(p_pos, sc), "decl": escores(dec.astype(float), sc),
           "faixas": escores(np.where(dec | (p_pos >= 0.7), 1.0, np.where(p_pos >= 0.1, p_pos, 0.0)), sc),
           "dilig": escores(p_pri, sc)}
    for G in (0.5, 2.0): det[f"Gamma{G}"] = escores(np.where(dec, 1.0, odds(o[POS].values, G)), sc)
    for c in COLS_PI:
        if c != PRI: det[f"frac_{c}"] = escores(np.where(dec, 1.0, o[c].values), sc)
    # --- Monte Carlo
    S = {k: np.empty((a.B, NP)) for k in AGG}
    for b in range(a.B):
        w = np.where(dec, 1.0, (rng.random(len(o)) < p_pos).astype(float))
        s_, t_ = escores(w, sc); S["soma"][b] = s_; S["top3"][b] = t_
    for j, k in enumerate(AGG):
        M = S[k]; PC = np.apply_along_axis(pct, 1, M)
        pares = rng.choice(a.B, (a.pares_kendall, 2))
        tk = np.array([tau(M[i], M[l]) for i, l in pares if i != l]); tt = np.array([top10(M[i], M[l]) for i, l in pares if i != l])
        med = np.median(M, 0)
        RES_K.append(dict(semente=sem, agregacao=k, cenario="MC×MC", kendall_med=np.median(tk), kendall_p05=np.quantile(tk, .05),
                          top10_med=np.median(tt)))
        mt = tam >= 1                                                  # só registros com pelo menos 1 artigo esperado
        tk1 = np.array([tau(M[i][mt], M[l][mt]) for i, l in pares if i != l])
        RES_K.append(dict(semente=sem, agregacao=k, cenario=f"MC×MC só tam>=1 ({mt.sum()} reg.)", kendall_med=np.median(tk1),
                          kendall_p05=np.quantile(tk1, .05), top10_med=np.nan))
        for nome, v in det.items():
            RES_C.append(dict(semente=sem, agregacao=k, cenario=nome, kendall_vs_frac=tau(det["frac"][j], v[j]),
                              kendall_vs_MCmediana=tau(med, v[j]), top10_vs_frac=top10(det["frac"][j], v[j])))
        larg = np.quantile(PC, .975, 0) - np.quantile(PC, .025, 0)
        df = pd.DataFrame(dict(larg=larg, tam=faixa_tam, periodo=periodo, h=h_proj))
        for col in ["tam", "periodo", "h"]:
            for v_, d_ in df.groupby(col):
                RES_POS.append(dict(semente=sem, agregacao=k, quebra=col, nivel=v_, registros=len(d_), larg_IC95_med=d_.larg.median(),
                                    larg_IC95_p90=d_.larg.quantile(.9), frac_larg_maior_0_2=(d_.larg > 0.2).mean()))
        RES_POS.append(dict(semente=sem, agregacao=k, quebra="todos", nivel="todos", registros=len(df), larg_IC95_med=df.larg.median(),
                            larg_IC95_p90=df.larg.quantile(.9), frac_larg_maior_0_2=(df.larg > 0.2).mean()))
        # deslocamento: posição percentil mediana MC − posição só com declarados (negativo = sobe)
        d = np.median(PC, 0) - pct(det["decl"][j]); dg = det["dilig"][j]
        dd = pd.DataFrame(dict(d=d, periodo=periodo, h=h_proj, dil=pct(dg) - pct(det["frac"][j])))
        for col in ["periodo", "h"]:
            for v_, d_ in dd.groupby(col):
                RES_DESL.append(dict(semente=sem, agregacao=k, quebra=col, nivel=v_, registros=len(d_),
                                     desloc_vs_decl_med=d_.d.median(), desloc_vs_decl_abs_med=d_.d.abs().median(),
                                     desloc_dilig_med=d_.dil.median()))
    print(f"semente {sem} concluída", flush=True)

def resume(L, chaves):
    df = pd.DataFrame(L); num = [c for c in df.columns if c not in chaves + ["semente"]]
    return df.groupby(chaves, sort=False)[num].agg(["mean", "min", "max"]) if a.sementes > 1 else df.set_index(chaves)[num]
mostra("kendall_entre_sorteios", resume(RES_K, ["agregacao", "cenario"]))
mostra("kendall_entre_cenarios", resume(RES_C, ["agregacao", "cenario"]))
mostra("intervalo_posicao", resume(RES_POS, ["agregacao", "quebra", "nivel"]))
mostra("deslocamento", resume(RES_DESL, ["agregacao", "quebra", "nivel"]))
print("\nLeitura: posição percentil 0 = topo; largura 0,2 = o projeto pode cair em qualquer lugar de uma faixa de 20% do ranking."
      "\nDeslocamento negativo = o projeto sobe quando os vínculos inferidos entram (vs só declarados).")
