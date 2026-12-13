"""Código comum ao modelo por cópia: dados da amostra PU, desenho de x, modelo de duas etapas e placebos.
(Extraído do passo 8 do piloto sem mudança de lógica; placebos com caminho rápido para a base completa.)"""
import os
import duckdb, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from types import SimpleNamespace
from vinculo.equipe import features_equipe
from vinculo.config import rotulo

NUM = ["cos", "csls3", "desc_vazia", "dentro", "fim_imputado", "dur", "eq_n", "eq_fmem", "eq_faut", "eq_unitaria", "coord_autor", "log_ncand"]
GV = ["g_coord", "g_pq", "g_sen", "g_coorte"]


def carrega(N, D, tag=""):
    p = pd.read_pickle(f"{D}/feat_pu_{tag}{rotulo(N)}.pkl")
    e = pd.read_pickle(f"{D}/estratos_pu_{rotulo(N)}.pkl").set_index("lattes")
    p = p.join(e, on="lattes")
    sen = p.ini - p.ano_doutorado
    p["g_sen"] = np.select([sen.isna() | (sen < 0), sen < 10], ["antes do dout.", "0-9 anos"], "10+ anos")
    p["g_coorte"] = pd.cut(p.ini, [0, 1999, 2009, 2019, 3000], labels=["até 1999", "2000-09", "2010-19", "2020+"]).astype(str)
    p["g_coord"] = np.where(p.dono_resp.fillna(False).astype(bool), "coordenador", "membro")
    p["g_pq"] = np.where(p.pq, "PQ", "não PQ")

    # ---------------- desenho de x com codificação fixa (para aplicar aos placebos) ----------------
    MU, SD = p[NUM].astype(float).mean().values, p[NUM].astype(float).std(ddof=0).replace(0, 1).values
    CATS = {c: sorted(p[c].clip(-3, 10).astype(int).unique()) for c in ("d_ini", "d_fim")}


    def desenho(df):
        Xn = (df[NUM].astype(float).values - MU) / SD
        cols = [np.ones((len(df), 1)), Xn]
        for c in ("d_ini", "d_fim"):
            v = df[c].clip(CATS[c][0], CATS[c][-1]).astype(int).values   # fora do intervalo visto: vai ao limite
            cols.append(np.stack([(v == k) for k in CATS[c][1:]], 1).astype(float))
        return np.hstack(cols)


    X = desenho(p)
    cop = pd.Series(np.arange(p.pid.nunique()), index=p.pid.unique()); jc = cop[p.pid].values; nC = len(cop)
    copias = p.groupby("pid", sort=False).agg(lattes=("lattes", "first"), **{c: (c, "first") for c in GV}).loc[cop.index]
    Z = np.hstack([np.ones((nC, 1)), pd.get_dummies(copias[GV], drop_first=True).astype(float).values])
    s_obs = p.declarado.values.astype(float); h_obs = np.bincount(jc, s_obs, nC).clip(0, 1)
    return SimpleNamespace(**{k: v for k, v in locals().items() if k in
        ("p", "X", "Z", "jc", "nC", "cop", "copias", "s_obs", "h_obs", "desenho", "MU", "SD", "CATS")})


def sorteia_fora_autor(art, proj, rng, n_art=75_000, limite_exato=200_000):
    """Placebo (b): para até n_art artigos, até 2 projetos de OUTRO pesquisador cuja janela [ini-1, fim+3] contém o ano.
    Até limite_exato projetos usa o laço exato do piloto (mesmos sorteios). Acima disso (base completa) usa um índice
    por ano e rejeição dos projetos do próprio autor: mesma distribuição (uniforme entre os elegíveis), outros sorteios."""
    anos = art.ano.values; a_own = art.lattes.values; pb = []
    pj_ini, pj_fim, pj_own = proj.ini.values, proj.fim_imp.values, proj.lattes.values
    if len(proj) <= limite_exato:
        for i in rng.permutation(len(art))[:n_art]:
            ok = np.flatnonzero((pj_ini - 1 <= anos[i]) & (anos[i] <= pj_fim + 3) & (pj_own != a_own[i]))
            if len(ok): pb += [(art.aid.values[i], proj.pid.values[j]) for j in rng.choice(ok, min(2, len(ok)), replace=False)]
        return pb
    elig = {y: np.flatnonzero((pj_ini - 1 <= y) & (y <= pj_fim + 3)) for y in np.unique(anos)}
    for i in rng.permutation(len(art))[:n_art]:
        e_ = elig[anos[i]]
        if not len(e_): continue
        esc = rng.choice(e_, min(len(e_), 20), replace=False)
        esc = esc[pj_own[esc] != a_own[i]][:2]
        if len(esc) < min(2, len(e_)):    # raro: muitos projetos do próprio autor; cai no filtro completo
            ok = e_[pj_own[e_] != a_own[i]]
            esc = rng.choice(ok, min(2, len(ok)), replace=False) if len(ok) else esc
        pb += [(art.aid.values[i], proj.pid.values[j]) for j in esc]
    return pb


def placebos(ctx, N, D, SEED, tag=""):
    p = ctx.p; rng = np.random.default_rng(SEED + 1)
    con = duckdb.connect(f"{D}/piloto.duckdb", read_only=True)
    from vinculo.equipe import cos_pares
    con.register("own", pd.DataFrame({"lattes": p.lattes.unique()}))
    proj = p.groupby("pid").agg(lattes=("lattes", "first"), ini=("ini", "first"), fim_imp=("fim_imp", "first"),
                                fim_imputado=("fim_imputado", "first"), dur=("dur", "first"), desc_vazia=("desc_vazia", "first"),
                                rS3_proj=("rS3", "mean")).reset_index()
    art = p.groupby("aid").agg(lattes=("lattes", "first"), ano=("ano", "first"), rT3=("rT3", "first"), log_ncand=("log_ncand", "first")).reset_index()
    z = np.load(f"{D}/vetores_pu_{tag}{rotulo(N)}.npz", allow_pickle=True)
    A, P = z["A"], z["P"]; a_ix = pd.Series(np.arange(len(z["aid"])), index=z["aid"]); p_ix = pd.Series(np.arange(len(z["pid"])), index=z["pid"])

    # (a) temporal: artigos do próprio pesquisador de 3 a 6 anos antes do início (todos os artigos do pesquisador, não só os candidatos)
    todos = con.execute("select aid, lattes, ano from dev_art where lattes in (select lattes from own) order by aid").fetchdf()   # ordem fixa: sem ela o sorteio abaixo varia entre execuções (DuckDB é paralelo)
    todos = todos[todos.aid.isin(a_ix.index)]
    pa = todos.merge(proj, on="lattes")
    pa = pa[(pa.ano <= pa.ini - 3) & (pa.ano >= pa.ini - 6)].sort_values(["aid", "pid"]).reset_index(drop=True)
    pa = pa.sample(min(len(pa), 150_000), random_state=SEED)
    # (b) fora do autor: para cada artigo, até 2 projetos de outro pesquisador cuja janela contém o ano
    pb = sorteia_fora_autor(art, proj, rng)
    pb = pd.DataFrame(pb, columns=["aid", "pid"]).merge(art[["aid", "lattes", "ano"]], on="aid").merge(proj.rename(columns={"lattes": "lattes_proj"}), on="pid")


    def completa(df, rT_de_art):
        df = df.copy()
        df["cos"] = cos_pares(A, P, a_ix[df.aid].values, p_ix[df.pid].values)
        if rT_de_art: df = df.drop(columns=[c for c in ("rT3", "log_ncand") if c in df]).merge(art[["aid", "rT3", "log_ncand"]], on="aid", how="left")
        df["rT3"] = df.rT3.fillna(art.rT3.median()); df["log_ncand"] = df.log_ncand.fillna(0.0)
        df["csls3"] = 2 * df.cos - df.rT3 - df.rS3_proj
        df["d_ini"] = df.ano - df.ini; df["d_fim"] = df.ano - df.fim_imp
        df["dentro"] = ((df.ano >= df.ini) & (df.ano <= df.fim_imp)).astype(int); df["fim_imputado"] = df.fim_imputado.astype(int)
        df = df.reset_index(drop=True)
        eq = features_equipe(df, con, f"{D}/membros_pu_{rotulo(N)}.csv.gz", f"{D}/autores_pu_{rotulo(N)}.csv.gz")
        return pd.concat([df, eq], axis=1)


    pa = completa(pa, True); pb = completa(pb, True)
    pb = pb[(pb.eq_n == 0) & (pb.coord_autor == 0)].reset_index(drop=True)
    return pa, pb


def nll(theta, k, X, Z, jc, nC, s_obs, h_obs, wp, wc, Xpl=None, wpl=None):
    """Menos log-verossimilhança do modelo de duas etapas com completude k; termo opcional de negativos sabidos (placebos)."""
    kb = X.shape[1]; b, g = theta[:kb], theta[kb:]
    pi = expit(X @ b); q = np.clip(k * pi, 1e-12, 1 - 1e-12); pc = expit(Z @ g)
    l1q = np.log1p(-q); R = np.exp(np.bincount(jc, l1q, nC)); den = np.clip(1 - pc * (1 - R), 1e-12, None)
    hp = h_obs[jc]
    ll = (wp * np.where(hp == 1, s_obs * np.log(q) + (1 - s_obs) * l1q, 0.0)).sum()
    ll += (wc * np.where(h_obs == 1, np.log(np.clip(pc, 1e-12, None)), np.log(den))).sum()
    dq = k * pi * (1 - pi)
    gp = np.where(hp == 1, s_obs * (1 - pi) - (1 - s_obs) * dq / (1 - q), -(pc * R / den)[jc] * dq / (1 - q))
    gc = np.where(h_obs == 1, 1 - pc, -(1 - R) * pc * (1 - pc) / den)
    gb = X.T @ (wp * gp)
    if Xpl is not None:
        ppl = expit(Xpl @ b); ll += (wpl * np.log1p(-np.clip(ppl, 0, 1 - 1e-12))).sum(); gb = gb - Xpl.T @ (wpl * ppl)
    return -ll, -np.concatenate([gb, Z.T @ (wc * gc)])


def ajusta(k, X, Z, jc, nC, s_obs, h_obs, wp, wc, x0=None, Xpl=None, wpl=None):
    th0 = np.zeros(X.shape[1] + Z.shape[1]) if x0 is None else x0
    r = minimize(nll, th0, args=(k, X, Z, jc, nC, s_obs, h_obs, wp, wc, Xpl, wpl), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    for _ in range(3):   # parada prematura da busca linear: recomeça do ponto atingido
        if r.success: break
        r = minimize(nll, r.x, args=(k, X, Z, jc, nC, s_obs, h_obs, wp, wc, Xpl, wpl), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    return r.x[:X.shape[1]], r.x[X.shape[1]:], r.success
