"""fin2_openalex: financiamento no OpenAlex (licença CC0), retomável.

  A. Artigos da amostra com DOI -> works em lotes de 50 DOIs: funders, awards (nº do auxílio e financiador), domínio.
  B. Os auxílios da FAPESP citados pelos artigos da amostra (entidade awards). Os de origem 'fapesp_bv' vêm da Biblioteca
     Virtual da FAPESP e trazem título, responsável, vigência e modalidade: é a fonte (1) sem raspar a BV.
Só FAPESP (decisão de 2026-12-13): o CNPq não publica título nem responsável dos processos em fonte aberta histórica.
Custo: ~1.300 chamadas; sem chave o limite gratuito é ~1.000/dia (retoma de onde parou).
Saídas em $DATA_DIR/financiamento/: works.jsonl, awards_fapesp.jsonl
Uso: python robustez/fin2_openalex.py   (~30-60 min)
"""
from vinculo import config as cfg
import json, os, sys, time, urllib.parse, urllib.request
import pandas as pd
from vinculo.fin_comum import FAPESP

D = cfg.D; OUT = f"{D}/financiamento"
KEY = os.environ.get("OPENALEX_API_KEY", "").strip()
if KEY.upper() in ("SUA_CHAVE", "..."): KEY = ""
UA = "lattes-vinculo/0.1"


def get(url, tentativas=6):
    if KEY: url += ("&" if "?" in url else "?") + "api_key=" + KEY
    for t in range(tentativas):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=90) as r:
                return json.load(r)
        except Exception as e:
            code = getattr(e, "code", None)
            if code in (400, 404): return {"_erro": code}
            if code in (401, 403):
                sys.exit("OpenAlex recusou a chave (erro %s). Confira OPENALEX_API_KEY ou rode sem ela: unset OPENALEX_API_KEY" % code)
            espera = 2 ** t * (5 if code == 429 else 1)
            if code == 429 and t >= 3: break
            print(f"  erro {code or e}; nova tentativa em {espera}s", flush=True); time.sleep(espera)
    if code == 429:
        sys.exit("Limite diário gratuito do OpenAlex esgotado (erro 429). O que já foi baixado está salvo; rode de novo "
                 "depois que o limite renovar (meia-noite UTC, 21h em Brasília) ou com OPENALEX_API_KEY.")
    raise RuntimeError("falhou: " + url[:150])


# ---------------- A. works por DOI ----------------
art = pd.read_pickle(f"{OUT}/artigos.pkl")
dois = sorted({d for d in art.doi if d and "," not in d and "|" not in d})
arq = f"{OUT}/works.jsonl"
feitos = set()
if os.path.exists(arq):
    for l in open(arq): feitos.add(json.loads(l)["doi_consultado"])
falta = [d for d in dois if d not in feitos]
print(f"A. DOIs: {len(dois)} | já feitos {len(feitos)} | faltam {len(falta)}", flush=True)
SEL = "id,doi,publication_year,funders,awards,primary_topic"
with open(arq, "a") as f:
    for b in range(0, len(falta), 50):
        lote = falta[b:b + 50]
        url = ("https://api.openalex.org/works?per_page=100&select=" + SEL + "&filter=doi:" +
               urllib.parse.quote("|".join(lote), safe="|/:"))
        r = get(url)
        if "_erro" in r:   # lote com DOI problemático: um a um
            res = []
            for d in lote:
                x = get("https://api.openalex.org/works?per_page=1&select=" + SEL + "&filter=doi:" + urllib.parse.quote(d, safe="/:"))
                res += x.get("results", [])
        else: res = r.get("results", [])
        por_doi = {(w.get("doi") or "").lower().replace("https://doi.org/", ""): w for w in res}
        for d in lote:
            w = por_doi.get(d)
            f.write(json.dumps({"doi_consultado": d, "achado": w is not None,
                                "oa_id": w and w["id"].split("/")[-1], "ano": w and w.get("publication_year"),
                                "dominio": w and ((w.get("primary_topic") or {}).get("domain") or {}).get("display_name"),
                                "funders": w and [x["id"].split("/")[-1] for x in (w.get("funders") or [])],
                                "awards": w and [{"g": (a.get("id") or "").split("/")[-1], "num": a.get("funder_award_id"),
                                                   "funder": (a.get("funder_id") or "").split("/")[-1]} for a in (w.get("awards") or [])]},
                               ensure_ascii=False) + "\n")
        if (b // 50) % 50 == 0: print(f"  {b + len(lote)}/{len(falta)}", flush=True); f.flush()

# ---------------- B. auxílios da FAPESP citados pelos artigos da amostra ----------------
# Para o rótulo par a par (nº do artigo = nº do projeto) só interessam auxílios citados por algum artigo da amostra, então
# não é preciso baixar os ~170 mil da FAPESP. Busca por id (100 por chamada) e retoma de onde parou.
arq = f"{OUT}/awards_fapesp.jsonl"
gs = set()
for l in open(f"{OUT}/works.jsonl"):
    w = json.loads(l)
    for a in (w.get("awards") or []):
        if a.get("funder") == FAPESP and a.get("g"): gs.add(a["g"])
feitos = set()
if os.path.exists(arq):
    for l in open(arq): feitos.add(json.loads(l)["g"])
falta = sorted(gs - feitos)
print(f"B. auxílios FAPESP citados: {len(gs)} | já feitos {len(feitos)} | faltam {len(falta)}", flush=True)
SELA = "id,funder_award_id,display_name,lead_investigator,start_year,end_year,funder_scheme,provenance,funded_outputs_count"
with open(arq, "a") as f:
    for b in range(0, len(falta), 100):
        lote = falta[b:b + 100]
        r = get(f"https://api.openalex.org/awards?per_page=100&select={SELA}&filter=id:" + "|".join(lote))
        if "_erro" in r: r = get(f"https://api.openalex.org/awards?per_page=100&filter=id:" + "|".join(lote))
        achados = set()
        for a in r.get("results", []):
            li = a.get("lead_investigator") or {}
            nome = li.get("display_name") or " ".join(x for x in (li.get("given_name"), li.get("family_name")) if x)
            g = a["id"].split("/")[-1]; achados.add(g)
            f.write(json.dumps({"g": g, "num": a.get("funder_award_id"), "titulo": a.get("display_name"),
                                "resp": nome, "ini": a.get("start_year"), "fim": a.get("end_year"),
                                "modalidade": a.get("funder_scheme"), "origem": a.get("provenance"),
                                "n_pub": a.get("funded_outputs_count")}, ensure_ascii=False) + "\n")
        for g in set(lote) - achados: f.write(json.dumps({"g": g, "num": None, "titulo": None, "resp": None, "ini": None, "fim": None,
                                                        "modalidade": None, "origem": "nao_achado", "n_pub": None}) + "\n")
        f.flush()
        if (b // 100) % 20 == 0: print(f"  {b + len(lote)}/{len(falta)}", flush=True)
print("B. pronto")
