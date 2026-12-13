"""texto_ranking: ordena os projetos candidatos de cada consulta e calcula as métricas por consulta.

Ordenações:
  acaso     ordem aleatória dentro da janela (valor exato, sem simulação)
  temporal  -|t_pub - t_ini - L|, L = mediana do atraso nos pares declarados (dev)
  cos       cos(v_i, v_j) bruto, artigo-projeto
  cos+temporal  soma dos postos percentuais de cos e temporal (sem ajuste)
  csls<K>   2cos(v_i,v_j) - r_T^K(i) - r_S^K(j), vizinhanças restritas ao autor (K = 1, 3, 5, 10)
(O resíduo Δij contra a produção basal, testado no piloto, foi descartado: D2 revisada para CSLS + cos.)
Representação: --repr tfidf (padrão) ou --repr emb (sentence-transformers, modelo em --modelo).
--amostra N restringe a N pesquisadores sorteados por hash (semente fixa).

Amostra selecionada pela declaração (só pesquisadores e artigos com declaração): serve para ranking, nunca para c_g.
Saídas em $DATA_DIR: consultas_<repr>[_amN].pkl (uma linha por consulta e ordenação), pares_<repr>[_amN].pkl
"""
from vinculo import config as cfg
import argparse, hashlib, os, re, time
import duckdb, numpy as np, pandas as pd
from scipy import sparse

ap = argparse.ArgumentParser()
ap.add_argument("--repr", default="tfidf")
ap.add_argument("--amostra", type=int, default=0)
ap.add_argument("--resumos", action="store_true", help="texto do artigo = título + resumo do OpenAlex, quando houver")
ap.add_argument("--modelo", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
ap.add_argument("--tag", default="emb", help="etiqueta do codificador nos nomes de arquivo (emb = MiniLM)")
ap.add_argument("--maxlen", type=int, default=0, help="máximo de tokens do codificador (0 = padrão do modelo)")
ap.add_argument("--prefixo", default="", help='prefixo dos textos, por exemplo "query: " no e5')
args = ap.parse_args()
D = cfg.D
SEMENTE = cfg.SEMENTE_DIVISAO
con = cfg.duckdb_con()
t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

NORM = "trim(regexp_replace(lower(strip_accents({c})), '[^a-z0-9]+', ' ', 'g'))"
pares = con.execute(f"""
select pr.aid, pr.lattes, pr.pid, pr.declarado, q.ano, q.idioma, p.ini, p.fim_imp, p.fim_imputado, p.len_desc,
       p.dono_resp, length(a.tnorm) >= 30 and strpos({NORM.format(c="p.nome || ' ' || p.descricao")}, lower(a.tnorm)) > 0 titulo_no_projeto
from pares pr join consultas q using(aid) join dev_proj p using(pid) join dev_art a using(aid)
where pr.aid in (select aid from pares group by aid having bool_or(declarado))
""").fetchdf()
if args.amostra:
    own = pd.Series(pares.lattes.unique())
    h = own.map(lambda x: int(hashlib.sha256(f"{SEMENTE}:amostra:{x}".encode()).hexdigest()[:15], 16))
    pares = pares[pares.lattes.isin(set(own[h.rank(method="first") <= args.amostra]))]
owners = np.sort(pares.lattes.unique())
log("pares", len(pares), "consultas", pares.aid.nunique(), "pesquisadores", len(owners))

con.register("own", pd.DataFrame({"lattes": owners}))
arts = con.execute("select aid, lattes, titulo from dev_art where lattes in (select lattes from own) order by lattes, aid").fetchdf()
projs = con.execute("""select pid, lattes, coalesce(nome,'') || '. ' || coalesce(descricao,'') texto from dev_proj
                       where pid in (select distinct pid from pares) order by lattes, pid""").fetchdf()
projs = projs[projs.pid.isin(set(pares.pid))].reset_index(drop=True)
projs["texto"] = projs.texto.fillna(""); arts["titulo"] = arts.titulo.fillna("")
arts["tem_resumo"] = False
if args.resumos:
    assert args.repr == "emb" and args.amostra, "--resumos só com --repr emb e --amostra"
    rz = pd.read_pickle(f"{D}/resumos_emb_am{args.amostra}.pkl")   # resumos independem do codificador[["aid", "resumo"]]
    rz["resumo"] = rz.resumo.fillna("")
    arts = arts.merge(rz, on="aid", how="left"); arts["resumo"] = arts.resumo.fillna("")
    arts["tem_resumo"] = arts.resumo.str.len() > 50
    log("artigos com resumo:", round(arts.tem_resumo.mean(), 3))
# Idioma do texto do projeto, por contagem de palavras funcionais (heurística)
_PT = set("de da do das dos que para com uma não nas nos pela pelo como entre sobre".split())
_EN = set("the of and to with for this that from are which these".split())
def _idioma(t):
    w = re.findall(r"[a-zà-ú]+", t.lower()); pt = sum(x in _PT for x in w); en = sum(x in _EN for x in w)
    return "PT" if pt > en else ("EN" if en > pt else "?")
projs["idioma_proj"] = projs.texto.map(_idioma)
pares["idioma_proj"] = pares.pid.map(projs.set_index("pid").idioma_proj)
log("artigos (produção basal)", len(arts), "projetos", len(projs))

# ---------------- representação ----------------
if args.repr == "tfidf":
    from sklearn.feature_extraction.text import TfidfVectorizer
    STOP = """a o as os um uma uns umas de do da dos das em no na nos nas por para pelo pela pelos pelas com sem sob
    sobre entre e ou que se seu sua seus suas ao aos à às este esta estes estas esse essa isso isto como mais menos
    the of and in on for to with from by an at as is are be this that its their into between using under""".split()
    vec = TfidfVectorizer(strip_accents="unicode", lowercase=True, token_pattern=r"(?u)\b[^\W\d_]{3,}\b",
                          stop_words=STOP, min_df=3, max_df=0.3, sublinear_tf=True, dtype=np.float32)
    # Ajuste só no desenvolvimento (estes textos já são todos de desenvolvimento)
    vec.fit(pd.concat([arts.titulo, projs.texto]))
    A = vec.transform(arts.titulo).tocsr(); P = vec.transform(projs.texto).tocsr()
else:
    # Vetores em cache: a codificação é a etapa longa. A etiqueta (--tag) separa os codificadores.
    T, am = args.tag, (f"_am{args.amostra}" if args.amostra else "")
    cache, cache_res = f"{D}/vetores_{T}{am}.npz", f"{D}/vetores_{T}res{am}.npz"
    PRE = args.prefixo   # e5: "query: " nos dois lados (tarefa simétrica)
    NCH = 1500 if T == "emb" else 4000   # caracteres de resumo e de descrição passados ao codificador
    _m = {}
    def modelo():
        if "m" not in _m:
            from sentence_transformers import SentenceTransformer
            _m["m"] = SentenceTransformer(args.modelo, device=cfg.dispositivo())
            if args.maxlen: _m["m"].max_seq_length = args.maxlen
            log("codificador", args.modelo, "máx. tokens", _m["m"].max_seq_length)
        return _m["m"]
    def le(arq):
        z = np.load(arq, allow_pickle=True)
        assert (z["aid"] == arts.aid.values).all() and (z["pid"] == projs.pid.values).all(), "cache desalinhado"
        log("vetores lidos do cache", arq); return z["A"], z["P"]
    if os.path.exists(cache):
        A, P = le(cache)
    else:
        A = modelo().encode((PRE + arts.titulo).tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=True)
        log("títulos codificados")
        P = modelo().encode((PRE + projs.texto.str.slice(0, 2000 if T == "emb" else NCH)).tolist(), batch_size=32,
                            normalize_embeddings=True, show_progress_bar=True)
        np.savez(cache, A=A, P=P, aid=arts.aid.values, pid=projs.pid.values); log("projetos codificados")
    if args.resumos:
        if os.path.exists(cache_res):
            A, P = le(cache_res)
        else:
            # Reaproveita projetos e títulos; recodifica só os artigos com resumo
            A = A.copy()
            if T == "emb": modelo().max_seq_length = 256   # título + início do resumo (rodada de 11/12/2026)
            ix = np.flatnonzero(arts.tem_resumo.values)
            txt = (PRE + arts.titulo.values[ix] + ". " + arts.resumo.str.slice(0, NCH).values[ix]).tolist()
            log(f"codificando {len(ix)} artigos com resumo (longo)")
            A[ix] = modelo().encode(txt, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
            np.savez(cache_res, A=A, P=P, aid=arts.aid.values, pid=projs.pid.values); log("artigos com resumo codificados")
    A = sparse.csr_matrix(A); P = sparse.csr_matrix(P)
log("vetores", A.shape, P.shape)
a_vazio = np.asarray((A.multiply(A)).sum(1)).ravel() < 1e-9

# ---------------- similaridades por pesquisador ----------------
a_pos = pd.Series(np.arange(len(arts)), index=arts.aid)
p_pos = pd.Series(np.arange(len(projs)), index=projs.pid)
a_rng = arts.groupby("lattes").indices; p_rng = projs.groupby("lattes").indices
pares = pares.sort_values(["lattes", "aid", "pid"]).reset_index(drop=True)
KS = (1, 3, 5, 10)   # vizinhanças do CSLS
out = {k: np.zeros(len(pares), np.float32) for k in ["cos"] + [f"rS{K}" for K in KS]}
for own_, grp in pares.groupby("lattes").indices.items():
    ai, pj = a_rng[own_], p_rng[own_]
    Ak, Pk = A[ai], P[pj]
    M = (Pk @ Ak.T).toarray()                       # projetos x artigos
    nz = ~a_vazio[ai]; n_nz = nz.sum()
    lp = {a: n for n, a in enumerate(arts.aid.values[ai])}; lj = {p: n for n, p in enumerate(projs.pid.values[pj])}
    g = pares.iloc[grp]
    ia = np.array([lp[x] for x in g.aid]); ij = np.array([lj[x] for x in g.pid])
    c = M[ij, ia]; self_nz = nz[ia].astype(int)
    out["cos"][grp] = c
    # CSLS, termo do projeto: média dos K maiores cos(v_j, v_i') sobre os artigos i' != i do autor
    if n_nz > 0:
        Ms = -np.sort(-M[:, nz], axis=1)
        cs = np.concatenate([np.zeros((len(Ms), 1), M.dtype), np.cumsum(Ms, axis=1)], axis=1)
        for K in KS:
            ke = np.minimum(K, np.maximum(n_nz - self_nz, 1))
            dentro = (self_nz == 1) & (c >= Ms[ij, ke - 1])
            top = np.where(dentro, cs[ij, np.minimum(ke + 1, n_nz)] - c, cs[ij, ke])
            out[f"rS{K}"][grp] = np.where(n_nz - self_nz > 0, top / ke, 0)
for k, v in out.items(): pares[k] = v
# CSLS, termo do artigo: média dos K maiores cos(v_i, v_j) entre os candidatos da consulta
_rk = pares.groupby("aid").cos.rank(method="first", ascending=False)
for K in KS:
    pares[f"rT{K}"] = pares.cos.where(_rk <= K).groupby(pares.aid).transform("mean")
pares["art_vazio"] = a_vazio[a_pos[pares.aid].values]
log("similaridades prontas")
if os.environ.get("DEPURAR"): pares.to_pickle(f"{D}/depurar_pares.pkl")

# ---------------- ordenações ----------------
dec = pares[pares.declarado]
L = float(np.median(dec.ano - dec.ini))
log("atraso mediano L =", L)
S = {"acaso": np.zeros(len(pares)),
     "temporal": -np.abs(pares.ano - pares.ini - L).values,
     "cos": pares.cos.values}
# Combinação sem ajuste: soma dos postos percentuais (dentro da consulta) de cos e temporal
_pct = lambda v: pd.Series(v).groupby(pares.aid.values).rank(pct=True).values
S["cos+temporal"] = _pct(S["cos"]) + _pct(S["temporal"])
# CSLS (Conneau et al., 2018) com vizinhança restrita ao autor: 2cos - r_T(i) - r_S(j)
for K in KS:
    S[f"csls{K}"] = (2 * pares.cos - pares[f"rT{K}"] - pares[f"rS{K}"]).values


def metricas(score):
    """Métricas exatas sob desempate aleatório: recall@k marginal e E[1/posto] do primeiro declarado."""
    df = pd.DataFrame({"aid": pares.aid.values, "s": np.round(score, 6), "rel": pares.declarado.values})
    gr = df.groupby("aid")["s"]
    lo = gr.rank(method="min", ascending=False).values      # G + 1
    hi = gr.rank(method="max", ascending=False).values      # G + T + 1
    df["lo"], df["w"] = lo, hi - lo + 1
    r = {}
    rel = df[df.rel]
    for k in (1, 3, 5):
        p = np.clip((k - (rel.lo - 1)) / rel.w, 0, 1)
        r[f"rec@{k}"] = p.groupby(rel.aid).mean()
    # MRR: o declarado de maior escore; empates com não declarados e com outros declarados
    best = rel.groupby("aid").s.max().rename("sb")
    d2 = df.join(best, on="aid")
    agg = d2.assign(gt=d2.s > d2.sb, tn=(d2.s == d2.sb) & ~d2.rel, tr=(d2.s == d2.sb) & d2.rel).groupby("aid")[["gt", "tn", "tr"]].sum()
    rr = np.empty(len(agg))
    for n, (g_, t_, m_) in enumerate(agg.values):
        if t_ == 0: rr[n] = 1 / (g_ + 1); continue
        p = np.arange(1, t_ + 2)
        # P(primeiro declarado na posição p entre t+m empatados)
        from math import comb
        pr_ = np.array([comb(t_ + m_ - q, m_ - 1) for q in p], float) / comb(t_ + m_, m_)
        rr[n] = (pr_ / (g_ + p)).sum()
    r["rr"] = pd.Series(rr, index=agg.index)
    return pd.DataFrame(r)


q = pares.groupby("aid").agg(lattes=("lattes", "first"), ano=("ano", "first"), idioma=("idioma", "first"),
                             n_cand=("pid", "size"), n_rel=("declarado", "sum"), art_vazio=("art_vazio", "first"))
dq = dec.groupby("aid").agg(ini_decl=("ini", "min"), len_desc_decl=("len_desc", "max"),
                            fim_imp_decl=("fim_imputado", "all"), titulo_no_projeto=("titulo_no_projeto", "any"),
                            dono_resp_decl=("dono_resp", "any"), idioma_proj_decl=("idioma_proj", "first"))
q = q.join(dq)
res = []
for nome, s in S.items():
    m = metricas(s); m["ordem"] = nome
    res.append(q.join(m, how="inner"))
    log("ordenação", nome, m.mean(numeric_only=True).round(3).to_dict())
res = pd.concat(res).reset_index()
res["repr"], res["L"] = args.repr, L
os.makedirs(cfg.RES, exist_ok=True)
suf = (args.tag if args.repr == "emb" else args.repr) + ("res" if args.resumos else "") + (f"_am{args.amostra}" if args.amostra else "")
res.to_pickle(f"{D}/consultas_{suf}.pkl")
# Escores por par, para a métrica agrupada entre pesquisadores (onde o deslocamento basal importa)
pd.DataFrame({"aid": pares.aid, "lattes": pares.lattes, "pid": pares.pid, "declarado": pares.declarado, "cos_bruto": pares.cos,
              **{c: pares[c] for c in ["ano", "ini", "fim_imp", "fim_imputado", "dono_resp", "len_desc", "rT3", "rS3", "rT5", "rS5"]},
              "idioma_art": pares.idioma, "idioma_proj": pares.idioma_proj, "tem_resumo": pares.aid.map(dict(zip(arts.aid, arts.tem_resumo))),
              **{k: v.astype(np.float32) for k, v in S.items() if k != "acaso"}}).to_pickle(f"{D}/pares_{suf}.pkl")
