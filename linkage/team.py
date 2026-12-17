"""Team features (article coauthors who are project members), the same as in the combined model, as a function."""
import re, unicodedata
import numpy as np, pandas as pd

SUFFIXES = {"filho", "junior", "jr", "neto", "sobrinho", "segundo"}   # Portuguese name suffixes
PARTICLES = {"de", "da", "do", "das", "dos", "e"}                     # Portuguese name particles


def name_key(name):
    """Surname + first-name initial, for "SURNAME, Name" or a full name."""
    if not isinstance(name, str) or not name.strip(): return None
    n = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    if "," in n:
        sur, given = n.split(",", 1)
        sur = [w for w in re.findall(r"[a-z]+", sur) if w not in PARTICLES]
        given = [w for w in re.findall(r"[a-z]+", given) if w not in PARTICLES]
        if not sur or not given: return None
        s = sur[-1] if sur[-1] not in SUFFIXES or len(sur) == 1 else sur[-2]
        return f"{s}_{given[0][0]}"
    w = [x for x in re.findall(r"[a-z]+", n) if x not in PARTICLES]
    if len(w) < 2: return None
    s = w[-1] if w[-1] not in SUFFIXES else w[-2]
    return f"{s}_{w[0][0]}"


def team_features(p, con, members_file, authors_file):
    """p: pairs with aid, pid, lattes. Returns a DataFrame aligned to p with team_n, team_fmem, team_faut, team_single, coord_author."""
    lat = set(p.lattes) | (set(p.lattes_proj) if "lattes_proj" in p else set())   # owners of the articles and of the projects
    own = pd.DataFrame({"lattes": sorted(lat)}); con.register("own_team", own)
    cop = con.execute("select lattes, pkey, pid from copies where lattes in (select lattes from own_team)").fetchdf()
    aseq = con.execute("select lattes, seq, aid from art_seq where lattes in (select lattes from own_team)").fetchdf()
    mem = pd.read_csv(members_file, dtype=str).merge(cop, on=["lattes", "pkey"])
    mem["k"] = mem.name.map(name_key); mem["lead"] = mem.lead == "t"
    aut = pd.read_csv(authors_file, dtype={"lattes": str, "author_lattes": str})
    aut["seq"] = pd.to_numeric(aut.seq, errors="coerce")
    aut = aut.merge(aseq, on=["lattes", "seq"])
    aut["k"] = aut.citation.map(name_key).fillna(aut.name.map(name_key))
    owner_k = mem[mem.mid == mem.lattes].groupby("lattes").k.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    owner_k2 = aut[aut.author_lattes.isna()].groupby("lattes").k.agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    owner_k = owner_k.combine_first(owner_k2)
    mem["owner"] = (mem.mid == mem.lattes) | (mem.k == mem.lattes.map(owner_k))
    aut["owner"] = (aut.k == aut.lattes.map(owner_k)) | (aut.author_lattes == aut.lattes)
    print("owner key found for", round(own.lattes.isin(owner_k.dropna().index).mean(), 3), "of the researchers", flush=True)
    M = mem[~mem.owner].groupby("pid").agg(m_k=("k", lambda s: set(s.dropna())), m_id=("mid", lambda s: set(s.dropna())), n_mem=("k", "size"))
    coord = mem[~mem.owner & mem.lead].groupby("pid").agg(c_k=("k", lambda s: set(s.dropna())), c_id=("mid", lambda s: set(s.dropna())))
    A = aut[~aut.owner].groupby("aid").agg(a_k=("k", lambda s: set(s.dropna())), a_id=("author_lattes", lambda s: set(s.dropna())), n_aut=("k", "size"))
    q = p[["aid", "pid"]].join(M, on="pid").join(coord, on="pid").join(A, on="aid")
    E = set(); S = lambda x: x if isinstance(x, set) else E
    out = pd.DataFrame(index=p.index)
    out["team_n"] = [len((S(a) & S(m)) | (S(ai) & S(mi))) for a, m, ai, mi in zip(q.a_k, q.m_k, q.a_id, q.m_id)]
    out["coord_author"] = [int(bool((S(a) & S(c)) | (S(ai) & S(ci)))) for a, c, ai, ci in zip(q.a_k, q.c_k, q.a_id, q.c_id)]
    nmem, naut = q.n_mem.fillna(0).values, q.n_aut.fillna(0).values
    out["team_fmem"] = out.team_n / np.maximum(nmem, 1)
    out["team_faut"] = out.team_n / np.maximum(naut, 1)
    out["team_single"] = (nmem == 0).astype(int)
    return out


def pair_cos(A, P, ia, ip, block=1_000_000):
    """cos(A[ia], P[ip]) row by row, in blocks (vectors already normalized)."""
    out = np.empty(len(ia), np.float32)
    for i in range(0, len(ia), block):
        out[i:i + block] = np.einsum("ij,ij->i", A[ia[i:i + block]], P[ip[i:i + block]])
    return out


def csls_neighbourhoods(p, A, P, arts, projs, ai, pj, col="cos"):
    """r_T^3(i, -j), r_T^3(i) over all candidates, r_S^3(j, -i) for every pair of p (sorted by lattes, aid, pid as in p06).
    p[col]: similarity of the pair; A, P: normalized vectors of arts / projs (rows aligned to ai, pj).
    r_T: mean of the article's 3 largest similarities with its OTHER candidates (j excluded; 0 with a single candidate);
    r_S: mean of the project's 3 largest similarities with the author's OTHER articles (i excluded; 0 with a single article).
    Neither neighbourhood contains the pair being scored."""
    c = p[col]
    rk = c.groupby(p.aid).rank(method="first", ascending=False)
    rT_all = c.where(rk <= 3).groupby(p.aid).transform("mean")
    s4 = c.where(rk <= 4).groupby(p.aid).transform("sum")
    c4 = p.groupby("aid")[col].transform("size").clip(upper=4)
    others_top = np.where(c4 > 1, (s4 - c) / (c4 - 1).clip(lower=1), 0.0)
    rT = np.where(rk <= 3, others_top, rT_all)
    rS = np.zeros(len(p), np.float32)
    a_rng = arts.groupby("lattes").indices; p_rng = projs.groupby("lattes").indices
    for own_, idx in p.groupby("lattes").indices.items():
        ia, ip = a_rng[own_], p_rng[own_]
        Mx = P[ip] @ A[ia].T
        n = Mx.shape[1]
        if n == 1: rS[idx] = 0.0; continue
        k = min(4, n)
        arg = np.argsort(-Mx, axis=1)[:, :k]; top = np.take_along_axis(Mx, arg, 1)
        lp = pd.Series(np.arange(len(ip)), index=ip)[pj[idx]].values
        la = pd.Series(np.arange(len(ia)), index=ia)[ai[idx]].values
        self_ = Mx[lp, la]
        in_top = (arg[lp, :min(3, n)] == la[:, None]).any(1)
        rS[idx] = np.where(in_top, (top[lp].sum(1) - self_) / (k - 1), top[lp, :3].mean(1))
    return rT, rT_all.values, rS
