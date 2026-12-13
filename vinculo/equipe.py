"""Features de equipe (coautores do artigo que são membros do projeto), as mesmas do modelo combinado, em forma de função."""
import re, unicodedata
import numpy as np, pandas as pd

SUFIXOS = {"filho", "junior", "jr", "neto", "sobrinho", "segundo"}
PART = {"de", "da", "do", "das", "dos", "e"}


def chave(nome):
    """Sobrenome + inicial do primeiro nome, para "SOBRENOME, Nome" ou nome completo."""
    if not isinstance(nome, str) or not nome.strip(): return None
    n = unicodedata.normalize("NFKD", nome).encode("ascii", "ignore").decode().lower()
    if "," in n:
        sob, dado = n.split(",", 1)
        sob = [w for w in re.findall(r"[a-z]+", sob) if w not in PART]
        dado = [w for w in re.findall(r"[a-z]+", dado) if w not in PART]
        if not sob or not dado: return None
        s = sob[-1] if sob[-1] not in SUFIXOS or len(sob) == 1 else sob[-2]
        return f"{s}_{dado[0][0]}"
    w = [x for x in re.findall(r"[a-z]+", n) if x not in PART]
    if len(w) < 2: return None
    s = w[-1] if w[-1] not in SUFIXOS else w[-2]
    return f"{s}_{w[0][0]}"


def features_equipe(p, con, arq_membros, arq_autores):
    """p: pares com aid, pid, lattes. Devolve DataFrame alinhado a p com eq_n, eq_fmem, eq_faut, eq_unitaria, coord_autor."""
    lat = set(p.lattes) | (set(p.lattes_proj) if "lattes_proj" in p else set())   # donos dos artigos e dos projetos
    own = pd.DataFrame({"lattes": sorted(lat)}); con.register("own_eq", own)
    cop = con.execute("select lattes, pkey, pid from cop where lattes in (select lattes from own_eq)").fetchdf()
    aseq = con.execute("select lattes, sequencia, aid from art_seq where lattes in (select lattes from own_eq)").fetchdf()
    mem = pd.read_csv(arq_membros, dtype=str).merge(cop, on=["lattes", "pkey"])
    mem["k"] = mem.nome.map(chave); mem["resp"] = mem.resp == "t"
    aut = pd.read_csv(arq_autores, dtype={"lattes": str, "aut_lattes": str})
    aut["sequencia"] = pd.to_numeric(aut.sequencia, errors="coerce")
    aut = aut.merge(aseq, on=["lattes", "sequencia"])
    aut["k"] = aut.citacao.map(chave).fillna(aut.nome.map(chave))
    dono_k = mem[mem.mid == mem.lattes].groupby("lattes").k.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    dono_k2 = aut[aut.aut_lattes.isna()].groupby("lattes").k.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    dono_k = dono_k.combine_first(dono_k2)
    mem["dono"] = (mem.mid == mem.lattes) | (mem.k == mem.lattes.map(dono_k))
    aut["dono"] = (aut.k == aut.lattes.map(dono_k)) | (aut.aut_lattes == aut.lattes)
    print("chave do dono encontrada em", round(own.lattes.isin(dono_k.dropna().index).mean(), 3), "dos pesquisadores", flush=True)
    M = mem[~mem.dono].groupby("pid").agg(m_k=("k", lambda s: set(s.dropna())), m_id=("mid", lambda s: set(s.dropna())), n_mem=("k", "size"))
    coord = mem[~mem.dono & mem.resp].groupby("pid").agg(c_k=("k", lambda s: set(s.dropna())), c_id=("mid", lambda s: set(s.dropna())))
    A = aut[~aut.dono].groupby("aid").agg(a_k=("k", lambda s: set(s.dropna())), a_id=("aut_lattes", lambda s: set(s.dropna())), n_aut=("k", "size"))
    q = p[["aid", "pid"]].join(M, on="pid").join(coord, on="pid").join(A, on="aid")
    E = set(); S = lambda x: x if isinstance(x, set) else E
    out = pd.DataFrame(index=p.index)
    out["eq_n"] = [len((S(a) & S(m)) | (S(ai) & S(mi))) for a, m, ai, mi in zip(q.a_k, q.m_k, q.a_id, q.m_id)]
    out["coord_autor"] = [int(bool((S(a) & S(c)) | (S(ai) & S(ci)))) for a, c, ai, ci in zip(q.a_k, q.c_k, q.a_id, q.c_id)]
    nmem, naut = q.n_mem.fillna(0).values, q.n_aut.fillna(0).values
    out["eq_fmem"] = out.eq_n / np.maximum(nmem, 1)
    out["eq_faut"] = out.eq_n / np.maximum(naut, 1)
    out["eq_unitaria"] = (nmem == 0).astype(int)
    return out


def cos_pares(A, P, ia, ip, bloco=1_000_000):
    """cos(A[ia], P[ip]) linha a linha, em blocos (vetores já normalizados)."""
    out = np.empty(len(ia), np.float32)
    for i in range(0, len(ia), bloco):
        out[i:i + bloco] = np.einsum("ij,ij->i", A[ia[i:i + bloco]], P[ip[i:i + bloco]])
    return out
