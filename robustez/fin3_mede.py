"""fin3_mede: cobertura, teto e ganho da evidência de financiamento da FAPESP (só FAPESP, decisão de 2026-12-13) na amostra PU de 2.000 pesquisadores.

Entradas: $DATA_DIR/financiamento/{copias.pkl, artigos.pkl, works.jsonl, awards_fapesp.jsonl} (fin1, fin2)
          $DATA_DIR/pi_pu_<A>.pkl (pi a priori fora da dobra, p08), decl_irmas_pu_<A>.pkl (p07)
Medidas:
  (b) lado do projeto: fração das cópias com nº de processo confiável, por fonte, e taxa de casamento ambíguo;
  (c) lado do artigo: fração com nº de auxílio FAPESP, por período e domínio;
  (d) teto: fração dos pares e dos pares declarados que a evidência pode cobrir;
  ganho: precisão x cobertura (como robustez/precisao_codificador.py), pi sozinho x pi + evidência, fora da dobra por pesquisador (D4),
         separado em pares avaliáveis (financiados com número dos dois lados) e o resto;
  extra: terceira lista para captura e recaptura (completude k) e teste da SI-1 nos pares com evidência.
Saídas: resultados/financiamento/*.csv e resumo no terminal.
Uso: python robustez/fin3_mede.py [--pi pi_k0.8_cal]
"""
from vinculo import config as cfg
import argparse, json, os, sys, warnings
warnings.filterwarnings("ignore")
import duckdb, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from vinculo.fin_comum import FAPESP, nums_fapesp, chave_nome, sim_titulo

ap = argparse.ArgumentParser(); ap.add_argument("--pi", default="pi_k0.8_cal"); ap.add_argument("--B", type=int, default=200)
args = ap.parse_args()
D = cfg.D; N = cfg.AMOSTRA; AM = cfg.rotulo(N); OUT = f"{D}/financiamento"; R = f"{cfg.RES}/financiamento/{args.pi}"
os.makedirs(R, exist_ok=True); SEED = cfg.SEED
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
TAB = {}
def mostra(nome, df):
    TAB[nome] = df; df.to_csv(f"{R}/{nome}.csv", index=True); print(f"\n=== {nome}\n{df.round(4).to_string()}", flush=True)

P = args.pi
# ---------------- dados ----------------
o = pd.read_pickle(f"{D}/pi_pu_{AM}.pkl")
o = o[["aid", "pid", "lattes", "declarado", "h", "eq_n", "dobra", "pi_k1.0_sem", args.pi]].copy() if args.pi != "pi_k1.0_sem" else \
    o[["aid", "pid", "lattes", "declarado", "h", "eq_n", "dobra", "pi_k1.0_sem"]].copy()
irm = pd.read_pickle(f"{D}/decl_irmas_pu_{AM}.pkl")[["aid", "pid"]].drop_duplicates()
o = o.merge(irm.assign(irma=True), on=["aid", "pid"], how="left"); o["irma"] = o.irma.fillna(False).astype(bool)
o["s_or"] = o.declarado.astype(bool) | o.irma
pids_irma = set(irm.pid)
con = cfg.duckdb_con()
con.register("pp", pd.DataFrame({"pid": o.pid.unique()})); con.register("aa", pd.DataFrame({"aid": o.aid.unique()}))
pj = con.execute("select pid, ini, fim_imp from dev_proj where pid in (select pid from pp)").fetchdf()
aa = con.execute("select aid, ano from dev_art where aid in (select aid from aa)").fetchdf()
cop = pd.read_pickle(f"{OUT}/copias.pkl").merge(pj, on="pid", how="left")
art = pd.read_pickle(f"{OUT}/artigos.pkl").merge(aa, on="aid", how="left")
wk = pd.DataFrame([json.loads(l) for l in open(f"{OUT}/works.jsonl")]).drop_duplicates("doi_consultado").rename(columns={"ano": "ano_oa"})
art = art.merge(wk, left_on="doi", right_on="doi_consultado", how="left")
art["achado"] = art.achado.fillna(False).astype(bool)
print(f"pares {len(o)} | cópias {o.pid.nunique()} | artigos {o.aid.nunique()} | pesquisadores {o.lattes.nunique()}", flush=True)

# ---------------- (c) lado do artigo ----------------
def nums_artigo(aws):
    r, tipos, nf = set(), set(), {}
    for a in (aws if isinstance(aws, list) else []):
        num = a.get("num") or ""; f = a.get("funder")
        nf[f] = nf.get(f, 0) + 1
        if f == FAPESP: r |= {"FAPESP:" + x for x in nums_fapesp(num)}   # só FAPESP (decisão do Daniel, 2026-12-13)
    return r, tipos, nf
x = art.awards.map(nums_artigo)
art["nums"] = x.map(lambda t: t[0])
art["n_aw_fapesp"] = x.map(lambda t: t[2].get(FAPESP, 0))
art["tem_funder"] = art.funders.map(lambda v: isinstance(v, list) and len(v) > 0)
art["tem_award"] = art.awards.map(lambda v: isinstance(v, list) and len(v) > 0)
art["fapesp_num"] = art.nums.map(lambda s: any(v.startswith("FAPESP:") for v in s))
art["periodo"] = pd.cut(art.ano, [0, 1999, 2009, 2019, 3000], labels=["até 1999", "2000-09", "2010-19", "2020+"]).astype(str)
col_c = ["doi_ok", "achado", "tem_funder", "tem_award", "fapesp_num"]
art["doi_ok"] = art.doi != ""
t = pd.concat([art[col_c].mean().rename("todos").to_frame().T,
               art.groupby("periodo")[col_c].mean(),
               art[art.achado].groupby(art.dominio.fillna("sem domínio"))[col_c].mean().add_prefix("")])
t["artigos"] = [len(art)] + list(art.groupby("periodo").size()) + list(art[art.achado].groupby(art.dominio.fillna("sem domínio")).size())
mostra("c_artigos_cobertura", t)
m = art[art.fapesp_num]
mostra("c_auxilios_por_artigo", pd.DataFrame({
    "artigos com nº FAPESP": [len(m)],
    "nºs distintos por artigo (média)": [m.nums.map(len).mean()],
    "fração com 2+ nºs": [(m.nums.map(len) >= 2).mean()],
    "fração com 4+ nºs": [(m.nums.map(len) >= 4).mean()]}))

# ---------------- (b) lado do projeto ----------------
aw = pd.DataFrame([json.loads(l) for l in open(f"{OUT}/awards_fapesp.jsonl")]).drop_duplicates("g")
# só auxílios citados por algum artigo da amostra (fin2 B): num_bv é limite inferior das cópias com nº da BV,
# mas cobre todos os pares em que o nº pode aparecer dos dois lados
aw["bv"] = aw.origem.astype(str).str.contains("fapesp_bv")
aw["chave"] = aw.resp.map(chave_nome)
aw["nk"] = aw.num.map(lambda s: sorted(nums_fapesp(s or "")))
aw = aw[aw.bv & aw.chave.notna() & aw.titulo.notna() & (aw.nk.map(len) > 0)].copy()
aw["nk"] = aw.nk.map(lambda v: "FAPESP:" + v[0])
print(f"\nauxílios FAPESP da BV com título e responsável: {len(aw)} | modalidades: {aw.modalidade.fillna('?').str.split(' - ').str[0].value_counts().head(6).to_dict()}", flush=True)
idx = aw.groupby("chave").indices
cop["chaves"] = cop.apply(lambda r: {k for k in [chave_nome(r.nome_dono)] + [chave_nome(n) for n in r.nomes_resp] if k}, axis=1)
cand = []
A_ini, A_nk, A_tit, A_mod = pd.to_numeric(aw.ini, errors="coerce").values.astype(float), aw.nk.values, aw.titulo.values, aw.modalidade.values
for r in cop.itertuples():
    kd = chave_nome(r.nome_dono)
    for k in r.chaves:
        ii = idx.get(k, [])
        if len(ii) and pd.notna(r.ini): ii = ii[~(np.abs(A_ini[ii] - r.ini) > 2)]
        for i in ii:
            ov, jc = sim_titulo(r.nome, A_tit[i])
            if jc < 0.15 and ov < 0.5: continue
            cand.append((r.pid, A_nk[i], ov, jc, A_mod[i], A_tit[i], r.nome, k == kd))
cand = pd.DataFrame(cand, columns=["pid", "nk", "ov", "jac", "modalidade", "titulo_bv", "titulo_lattes", "dono_e_resp"]).drop_duplicates(["pid", "nk"])
cand["aceito"] = (cand.jac >= 0.35) | ((cand.ov >= 0.75) & (cand.titulo_lattes.str.split().str.len() >= 4))
ac = cand[cand.aceito].sort_values("jac", ascending=False)
nacc = ac.groupby("pid").nk.nunique()
top2 = ac.groupby("pid").jac.apply(lambda s: (len(s) > 1) and (s.iloc[0] - s.iloc[1] < 0.1))
cop["n_bv"] = cop.pid.map(ac.groupby("pid").nk.agg(set)).map(lambda v: v if isinstance(v, set) else set())
cop["ambiguo_bv"] = cop.pid.map(top2).fillna(False).astype(bool)
print("\nAmostra de casamentos aceitos (Lattes || BV FAPESP), para conferência visual:")
for r in ac.sample(min(25, len(ac)), random_state=SEED).itertuples():
    print(f"  jac={r.jac:.2f} ov={r.ov:.2f} | {str(r.titulo_lattes)[:90]} || {str(r.titulo_bv)[:90]}")
print("Limítrofes (0,25 <= jac < 0,35, não aceitos):")
lim = cand[~cand.aceito & (cand.jac >= 0.25)]
for r in lim.sample(min(10, len(lim)), random_state=SEED).itertuples():
    print(f"  jac={r.jac:.2f} ov={r.ov:.2f} | {str(r.titulo_lattes)[:90]} || {str(r.titulo_bv)[:90]}")

cop["nums"] = cop.apply(lambda r: {"FAPESP:" + v for v in r.n_fapesp} | r.n_bv, axis=1)
cop["fin_fapesp"] = cop.agencias.map(lambda v: "FAPESP" in v)
cop["fin_algum"] = cop.agencias.map(bool)
cop["fin_so_capes"] = cop.agencias.map(lambda v: v == ["CAPES"])
cop["num_texto"] = cop.n_fapesp.map(bool)
cop["num_bv"] = cop.n_bv.map(bool); cop["num_algum"] = cop.nums.map(bool)
cols_b = ["fin_algum", "fin_fapesp", "num_texto", "num_bv", "num_algum", "ambiguo_bv"]
cop["periodo"] = pd.cut(cop.ini, [0, 1999, 2009, 2019, 3000], labels=["até 1999", "2000-09", "2010-19", "2020+"]).astype(str)
t = pd.concat([cop[cols_b].mean().rename("todas").to_frame().T,
               cop[cop.fin_fapesp][cols_b].mean().rename("financiador FAPESP no Lattes").to_frame().T,
               cop.groupby("periodo")[cols_b].mean()])
t["cópias"] = [len(cop), cop.fin_fapesp.sum()] + list(cop.groupby("periodo").size())
mostra("b_copias_cobertura", t)
print(f"cópias com nº pela BV: {cop.num_bv.sum()} | destas ambíguas (2+ auxílios com títulos parecidos): {cop[cop.num_bv].ambiguo_bv.mean():.3f}"
      f" | com 2+ nºs aceitos: {(cop.n_bv.map(len) >= 2).sum()}", flush=True)

# ---------------- (d) pares: evidência e teto ----------------
p = o.merge(cop[["pid", "nums", "fin_algum", "fin_fapesp", "num_algum"]], on="pid", how="left") \
     .merge(art[["aid", "nums", "achado", "fapesp_num"]].rename(columns={"nums": "anums"}), on="aid", how="left")
for c_ in ("nums", "anums"): p[c_] = p[c_].map(lambda v: v if isinstance(v, set) else set())
ag = lambda s: {v.split(":")[0] for v in s}
p["avaliavel"] = [bool(ag(a) & ag(b)) for a, b in zip(p.nums, p.anums)]        # mesma agência com nº dos dois lados
p["E1"] = [bool(a & b) for a, b in zip(p.nums, p.anums)]
p["E0"] = p.avaliavel & ~p.E1
p["art_num"] = p.anums.map(bool); p["cop_num"] = p.nums.map(bool).astype(bool)
p["financiada"] = p.fin_fapesp.fillna(False).astype(bool)
dec = p[p.declarado == 1]
linhas = {}
for nome, sub in [("todos os pares", p), ("pares declarados", dec), ("pares declarados em cópia FAPESP (Lattes)", dec[dec.financiada]),
                  ("pares declarados nas demais cópias", dec[~dec.financiada])]:
    linhas[nome] = dict(pares=len(sub), artigo_com_nº=sub.art_num.mean(), cópia_com_nº=sub.cop_num.mean(),
                        avaliável=sub.avaliavel.mean(), E1=sub.E1.mean(), E0=sub.E0.mean())
mostra("d_teto_pares", pd.DataFrame(linhas).T)
art_E1 = p.groupby("aid").E1.sum()
print(f"artigos com algum par E1: {(art_E1 > 0).mean():.4f} | destes, com E1 em 2+ cópias: {(art_E1[art_E1 > 0] >= 2).mean():.3f}"
      f" | cópias com algum par E1: {p.groupby('pid').E1.any().mean():.4f}", flush=True)

# ---------------- qualidade da evidência contra a declaração (cópias que preencheram, h = 1) ----------------
h1 = p[p.h == 1].copy()
q = {}
for nome, m_ in [("E1 (mesmo nº)", h1.E1), ("E0 (nº da mesma agência, outro)", h1.E0), ("não avaliável", ~h1.avaliavel)]:
    s = h1[m_]; s2 = s[s.pid.isin(pids_irma)]
    q[nome] = dict(pares=len(s), P_decl=s.declarado.mean(), P_dono_ou_irma=s2.s_or.mean() if len(s2) else np.nan,
                   pares_com_irma=len(s2), pi_medio=s[P].mean())
mostra("qualidade_evidencia_h1", pd.DataFrame(q).T)

# ---------------- E1 por número de auxílios citados pelo artigo e por caminho do nº do projeto ----------------
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    ph = k / n; d = 1 + z * z / n; c = ph + z * z / (2 * n); m = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)
nbv = cop.set_index("pid").n_bv; ntx = cop.set_index("pid").n_fapesp.map(lambda v: {"FAPESP:" + x for x in v})
p["n_aux_art"] = p.anums.map(len)
p["E1_bv"] = [bool(a & nbv.get(j, set())) for a, j in zip(p.anums, p.pid)]
p["E1_txt"] = [bool(a & ntx.get(j, set())) for a, j in zip(p.anums, p.pid)]
p["faixa_aux"] = pd.cut(p.n_aux_art, [0, 1, 3, 1000], labels=["1 nº", "2-3 nºs", "4+ nºs"]).astype(str)
e1a = p[p.E1].copy()
U = []
for nome, sub in [("todos E1", e1a)] + [(f"artigo cita {f_}", e1a[e1a.faixa_aux == f_]) for f_ in ["1 nº", "2-3 nºs", "4+ nºs"]] + \
                 [("E1 só pela BV", e1a[e1a.E1_bv & ~e1a.E1_txt]), ("E1 pelo texto do Lattes", e1a[e1a.E1_txt]),
                  ("1 nº e só pela BV", e1a[(e1a.faixa_aux == "1 nº") & e1a.E1_bv & ~e1a.E1_txt])]:
    h = sub[sub.h == 1]; hi = h[h.pid.isin(pids_irma)]
    lo, up = wilson(int(h.declarado.sum()), len(h))
    U.append({"subconjunto": nome, "pares E1": len(sub), "não declarados": int((sub.declarado == 0).sum()),
              "em registro h=1": len(h), "P(decl | h=1)": h.declarado.mean() if len(h) else np.nan, "IC95 inf": lo, "IC95 sup": up,
              "pares com irmã": len(hi), "P(dono ou irmã)": hi.s_or.mean() if len(hi) else np.nan, "pi médio": sub[P].mean(),
              "registros": sub.pid.nunique(), "pesquisadores": sub.lattes.nunique()})
mostra("e1_por_numero_de_auxilios", pd.DataFrame(U).set_index("subconjunto"))
print(f"referência: P(decl | h=1) em todos os pares = {p[p.h == 1].declarado.mean():.4f}", flush=True)
e1a[["aid", "pid", "lattes", "declarado", "h", "irma", "s_or", "n_aux_art", "E1_bv", "E1_txt", P]].to_pickle(f"{OUT}/pares_E1_{P}.pkl")

# ---------------- ganho: precisão x cobertura (fora da dobra por pesquisador) ----------------
def lg(v): v = np.clip(v, 1e-6, 1 - 1e-6); return np.log(v / (1 - v))
def ajusta_cv(df, cols, y):
    X = df[cols].astype(float).values; out = np.zeros(len(df))
    for f in sorted(df.dobra.unique()):
        tr, te = df.dobra.values != f, df.dobra.values == f
        if tr.sum() < 20 or len(set(y[tr])) < 2: out[te] = np.nan; continue
        m_ = LogisticRegression(C=1e4, max_iter=2000).fit(X[tr], y[tr]); out[te] = m_.predict_proba(X[te])[:, 1]
    return out
def metricas(y, s):
    ok = ~np.isnan(s); y, s = y[ok], s[ok]
    r = dict(pares=len(y), positivos=int(y.sum()), AP=average_precision_score(y, s) if 0 < y.sum() < len(y) else np.nan)
    for t_ in (0.7, 0.5, 0.3):
        mk = s >= t_; r[f"n@{t_}"] = int(mk.sum()); r[f"prec@{t_}"] = y[mk].mean() if mk.any() else np.nan
        r[f"rev@{t_}"] = y[mk].sum() / max(y.sum(), 1)
    if y.sum():
        ordem = np.argsort(-s); tp = np.cumsum(y[ordem]); i = np.searchsorted(tp, 0.5 * tp[-1]); r["prec@rev0.5"] = tp[i] / (i + 1)
    return r
h1["lpi"] = lg(h1[P].values)
for c_ in ("E1", "E0", "avaliavel", "art_num", "cop_num"): h1[c_] = h1[c_].astype(float)
G = []
for rot, df, lab in [("dono", h1, "declarado"), ("dono ou irmã", h1[h1.pid.isin(pids_irma)], "s_or")]:
    if len(df) < 100: continue
    y = df[lab].astype(int).values
    sb = ajusta_cv(df, ["lpi"], y); sn = ajusta_cv(df, ["lpi", "E1", "E0", "avaliavel", "art_num", "cop_num"], y)
    for sub_nome, mk in [("todos", np.ones(len(df), bool)), ("avaliáveis (nº dos dois lados)", df.avaliavel.values == 1),
                         ("cópia financiada FAPESP", df.financiada.values), ("demais", (df.avaliavel.values == 0) & ~df.financiada.values)]:
        for mod, s in [("pi recalibrado", sb), ("pi + financiamento", sn), ("pi bruto", df[P].values)]:
            G.append(dict(rotulo=rot, subconjunto=sub_nome, modelo=mod, **metricas(y[mk], s[mk])))
        e1 = df.E1.values[mk] == 1
        G.append(dict(rotulo=rot, subconjunto=sub_nome, modelo="regra E1 sozinha", pares=int(mk.sum()), positivos=int(y[mk].sum()),
                      **{"n@0.5": int(e1.sum()), "prec@0.5": y[mk][e1].mean() if e1.any() else np.nan, "rev@0.5": y[mk][e1].sum() / max(y[mk].sum(), 1)}))
mostra("ganho_precisao", pd.DataFrame(G).set_index(["rotulo", "subconjunto", "modelo"]))

# ---------------- terceira lista: completude k entre os pares com E1 ----------------
rng = np.random.default_rng(SEED)
e1 = h1[h1.E1 == 1]
if len(e1):
    gp = e1.groupby("pid").agg(n=("declarado", "size"), d=("declarado", "sum"))
    bs = [gp.iloc[rng.integers(0, len(gp), len(gp))].pipe(lambda g: g.d.sum() / g.n.sum()) for _ in range(args.B)]
    mostra("k_terceira_lista", pd.DataFrame({"pares E1 em cópias h=1": [len(e1)], "cópias": [len(gp)],
            "k (fração declarada)": [e1.declarado.mean()], "IC2.5": [np.quantile(bs, .025)], "IC97.5": [np.quantile(bs, .975)]}))

# ---------------- SI-1: nos pares com E1, x prediz a declaração? ----------------
try:
    from vinculo.pu_comum import carrega, GV
    from scipy.stats import chi2
    c = carrega(N, D); f_ = c.p.merge(e1[["aid", "pid"]], on=["aid", "pid"])
    XF = ["cos", "csls3", "eq_n", "eq_fmem", "coord_autor", "dentro", "log_ncand", "desc_vazia"]
    y = f_.declarado.astype(int).values
    Zg = pd.get_dummies(f_[GV], drop_first=True).astype(float)
    Xx = (f_[XF].astype(float) - f_[XF].astype(float).mean()) / f_[XF].astype(float).std().replace(0, 1)
    def ll(X):
        m_ = LogisticRegression(C=1e6, max_iter=5000).fit(X, y); pr = np.clip(m_.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9)
        return (y * np.log(pr) + (1 - y) * np.log(1 - pr)).sum(), m_
    l0, _ = ll(Zg.values); l1, m1 = ll(np.hstack([Zg.values, Xx.values]))
    LR = 2 * (l1 - l0)
    mostra("si1_teste_E1", pd.DataFrame({"pares": [len(f_)], "declarados": [int(y.sum())], "LR": [LR], "gl": [len(XF)],
                                          "p": [chi2.sf(LR, len(XF))]}))
    mostra("si1_coef_E1", pd.Series(m1.coef_[0][-len(XF):], index=XF, name="coef padronizado").to_frame())
except Exception as e:
    print("SI-1 não rodou:", repr(e))
print("\nTabelas em", R)
