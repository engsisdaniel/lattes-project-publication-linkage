"""resumos_openalex: resumos dos artigos no OpenAlex, com casamento medido (D5).

Estratégia (custo do OpenAlex: busca textual US$ 0,001 por chamada; filtro por DOI US$ 0,0001 por chamada de até 100 DOIs;
sem chave o orçamento é US$ 0,10/dia por IP, com chave gratuita US$ 1/dia):
  A. Artigo com DOI  -> OpenAlex em lote, 100 DOIs por chamada.
  B. Artigo sem DOI (ou DOI não achado) -> Crossref (gratuito) por título, com ano ±1; aceita se a similaridade
     dos títulos normalizados >= LIMIAR; o DOI achado vai para o lote A.
  C. Calibração do casamento por título: N artigos COM DOI passam pelo passo B como se não tivessem DOI;
     precisão = DOI aceito igual ao verdadeiro; cobertura = fração aceita.
Retomável: cada etapa grava JSONL em $DATA_DIR/openalex_<amostra>/ e pula o que já foi feito.

Uso: python robustez/resumos_openalex.py pares_emb_am2000 [--calibracao 500] [--so-doi]
Variáveis opcionais: OPENALEX_API_KEY (chave gratuita do próprio usuário), CROSSREF_MAILTO (e-mail para o pool educado do Crossref).
"""
from vinculo import config as cfg
import argparse, difflib, json, os, random, re, subprocess, time, unicodedata
import urllib.parse, urllib.request
import duckdb, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("pares"); ap.add_argument("--calibracao", type=int, default=500); ap.add_argument("--so-doi", action="store_true")
ap.add_argument("--limite", type=int, default=0, help="só para teste: usa os N primeiros artigos")
args = ap.parse_args()
D = cfg.D
suf = args.pares.replace("pares_", "")
OUT = f"{D}/openalex_{suf}"; os.makedirs(OUT, exist_ok=True)
KEY = os.environ.get("OPENALEX_API_KEY", ""); MAILTO = os.environ.get("CROSSREF_MAILTO", "")
LIMIAR = 0.92
UA = "lattes-vinculo/0.1" + (f" (mailto:{MAILTO})" if MAILTO else "")


def get(url, tentativas=5):
    for t in range(tentativas):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            code = getattr(e, "code", None)
            if code == 404: return None
            if code == 400: return {"_erro400": True}
            espera = 2 ** t * (5 if code == 429 else 1)
            print(f"  erro {code or e}; nova tentativa em {espera}s", flush=True); time.sleep(espera)
    raise RuntimeError(f"falhou: {url[:120]}")


def norm(t):
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def ndoi(d):
    d = d.strip().lower() if isinstance(d, str) else ""
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", d)
    d = re.sub(r"[\s\u00ad|]+", "", d).split("?")[0].rstrip(".,;")   # espaços, hífen mole, barra vertical, sufixos
    return d if re.fullmatch(r"10\.\d{4,9}/\S+", d) else ""


def resumo(inv):
    if not inv: return ""
    pos = [(i, w) for w, l in inv.items() for i in l]
    return " ".join(w for _, w in sorted(pos))


def feitos(arq, chave):
    if not os.path.exists(arq): return set()
    return {json.loads(l)[chave] for l in open(arq)}


# ---------------- artigos da amostra ----------------
ids = sorted(pd.read_pickle(f"{D}/{args.pares}.pkl").lattes.unique())
teste = cfg.teste_ids()
assert not (set(ids) & teste), "amostra contém currículo do teste"
arq_art = f"{OUT}/artigos.csv"
if not os.path.exists(arq_art):
    from vinculo import db
    q = f"COPY (select lattes, sequencia, ano, titulo, doi from artigos where lattes = any({db.array_sql(ids)})) TO STDOUT WITH CSV HEADER"
    a = db.copy_df(q, dtype={"lattes": str})
    con = cfg.duckdb_con(); con.register("a", a)
    a = con.execute("select s.aid, a.ano, a.titulo, a.doi from a join art_seq s on s.lattes=a.lattes and s.sequencia=a.sequencia").fetchdf()
    a["doi"] = a.doi.map(ndoi)
    a = a.sort_values("doi", ascending=False).drop_duplicates("aid")   # um registro por artigo deduplicado, DOI se houver
    a.to_csv(arq_art, index=False)
a = pd.read_csv(arq_art, dtype=str).fillna("")
a["doi"] = a.doi.map(ndoi)
if args.limite:
    a = a.sample(args.limite, random_state=1); OUT = OUT + "_teste"; os.makedirs(OUT, exist_ok=True); suf = suf + "_teste"
print("artigos", len(a), "com DOI", (a.doi != "").sum(), flush=True)


# ---------------- A: OpenAlex por DOI ----------------
def buscar_lote(b):
    """Busca um lote; se o OpenAlex recusar (400, DOI malformado), divide o lote ao meio até isolar o DOI."""
    url = ("https://api.openalex.org/works?per-page=100&select=id,doi,title,publication_year,language,abstract_inverted_index"
           "&filter=doi:" + urllib.parse.quote("|".join(b), safe="|/:") + (f"&api_key={KEY}" if KEY else ""))
    d = get(url)
    if d and d.get("_erro400"):
        if len(b) == 1:
            print(f"  DOI recusado pelo OpenAlex: {b[0]}", flush=True); return {}
        m = len(b) // 2; return {**buscar_lote(b[:m]), **buscar_lote(b[m:])}
    return {ndoi(w.get("doi")): w for w in (d or {}).get("results", [])}


def lote_openalex(dois, arq):
    ja = feitos(arq, "doi"); falta = sorted(set(dois) - ja - {""})
    print(f"OpenAlex por DOI: {len(falta)} a buscar ({len(ja)} já feitos)", flush=True)
    with open(arq, "a") as f:
        for n in range(0, len(falta), 100):
            b = falta[n:n + 100]
            url = ("https://api.openalex.org/works?per-page=100&select=id,doi,title,publication_year,language,abstract_inverted_index"
                   "&filter=doi:" + urllib.parse.quote("|".join(b), safe="|/:") + (f"&api_key={KEY}" if KEY else ""))
            achados = buscar_lote(b)
            for x in b:
                w = achados.get(x)
                f.write(json.dumps({"doi": x, "oa_id": w and w["id"], "titulo_oa": w and w.get("title"),
                                    "ano_oa": w and w.get("publication_year"), "idioma_oa": w and w.get("language"),
                                    "resumo": resumo(w and w.get("abstract_inverted_index"))}, ensure_ascii=False) + "\n")
            f.flush(); time.sleep(0.12)
            if n % 5000 == 0: print(f"  {n + len(b)}/{len(falta)}", flush=True)


# ---------------- B: Crossref por título ----------------
def busca_titulo(linhas, arq):
    ja = feitos(arq, "aid"); falta = [r for r in linhas if r["aid"] not in ja]
    print(f"Crossref por título: {len(falta)} a buscar ({len(ja)} já feitos); cerca de {len(falta) * 0.7 / 3600:.1f} h", flush=True)
    with open(arq, "a") as f:
        for n, r in enumerate(falta):
            ano = int(float(r["ano"])) if r["ano"] else None
            par = {"query.bibliographic": r["titulo"][:300], "rows": 3, "select": "DOI,title,issued"}
            if ano: par["filter"] = f"from-pub-date:{ano - 1},until-pub-date:{ano + 1}"
            if MAILTO: par["mailto"] = MAILTO
            d = get("https://api.crossref.org/works?" + urllib.parse.urlencode(par))
            melhor, sim = "", 0.0
            for it in (d or {}).get("message", {}).get("items", []):
                t = (it.get("title") or [""])[0]
                s = difflib.SequenceMatcher(None, norm(t), norm(r["titulo"])).ratio()
                if s > sim: melhor, sim = ndoi(it.get("DOI")), s
            f.write(json.dumps({"aid": r["aid"], "doi_achado": melhor if sim >= LIMIAR else "", "sim": round(sim, 4),
                                "doi_candidato": melhor}) + "\n")
            f.flush(); time.sleep(0.5)
            if n % 1000 == 0: print(f"  {n}/{len(falta)}", flush=True)


# C: calibração primeiro (pequena), depois A, depois B
com = a[a.doi != ""]
random.seed(20261208)
cal = com.sample(min(args.calibracao, len(com)), random_state=20261208)
if not args.so_doi:
    busca_titulo(cal.to_dict("records"), f"{OUT}/calibracao_titulo.jsonl")
    c = pd.read_json(f"{OUT}/calibracao_titulo.jsonl", lines=True, dtype={"aid": str}).merge(cal[["aid", "doi"]], on="aid")
    aceitos = c[c.doi_achado != ""]
    print(f"CALIBRAÇÃO (n={len(c)}): cobertura {len(aceitos) / len(c):.3f}, precisão {(aceitos.doi_achado == aceitos.doi).mean():.3f}", flush=True)
lote_openalex(com.doi.tolist(), f"{OUT}/openalex_doi.jsonl")
if not args.so_doi:
    oa = pd.read_json(f"{OUT}/openalex_doi.jsonl", lines=True, dtype={"doi": str})
    sem = a[(a.doi == "") | a.doi.isin(oa.doi[oa.oa_id.isna()])]
    busca_titulo(sem.to_dict("records"), f"{OUT}/crossref_titulo.jsonl")
    t = pd.read_json(f"{OUT}/crossref_titulo.jsonl", lines=True, dtype={"aid": str})
    lote_openalex(t.doi_achado[t.doi_achado != ""].tolist(), f"{OUT}/openalex_doi.jsonl")

# ---------------- consolidação ----------------
oa = pd.read_json(f"{OUT}/openalex_doi.jsonl", lines=True, dtype={"doi": str}).drop_duplicates("doi")
a["doi_final"] = a.doi; a["via"] = (a.doi != "").map({True: "doi", False: ""})
if os.path.exists(f"{OUT}/crossref_titulo.jsonl"):
    t = pd.read_json(f"{OUT}/crossref_titulo.jsonl", lines=True, dtype={"aid": str}).set_index("aid")
    m = a.aid.isin(t.index[t.doi_achado != ""]) & ~a.doi.isin(oa.doi[oa.oa_id.notna()])
    a.loc[m, "doi_final"] = a.aid[m].map(t.doi_achado); a.loc[m, "via"] = "titulo"
a = a.merge(oa.rename(columns={"doi": "doi_final"}), on="doi_final", how="left")
a["tem_resumo"] = a.resumo.fillna("").str.len() > 50
a[["aid", "via", "doi_final", "oa_id", "idioma_oa", "resumo"]].to_pickle(f"{D}/resumos_{suf}.pkl")
res = a.groupby("via").agg(artigos=("aid", "size"), no_openalex=("oa_id", lambda s: s.notna().mean()), com_resumo=("tem_resumo", "mean"))
print(res); res.to_csv(f"{cfg.RES}/resumos_{suf}_cobertura.csv")
print("com resumo, total:", round(a.tem_resumo.mean(), 3))
