"""fund2_openalex: funding in OpenAlex (CC0 license), resumable.

  A. Sample articles with a DOI -> works in batches of 50 DOIs: funders, awards (grant no. and funder), domain.
  B. The FAPESP grants cited by the sample articles (awards entity). Those with provenance 'fapesp_bv' come from the FAPESP
     Virtual Library (BV) and carry title, lead investigator, period and scheme: this is source (1) without scraping the BV.
FAPESP only (decision of 2026-12-13): CNPq does not publish title or lead investigator of its grants in an open historical source.
Cost: ~1,300 calls; without a key the free limit is ~1,000/day (resumes where it stopped).
Outputs in $DATA_DIR/funding/: works.jsonl, awards_fapesp.jsonl
Usage: python robustness/fund2_openalex.py   (~30-60 min)
"""
from linkage import config as cfg
import json, os, sys, time, urllib.parse, urllib.request
import pandas as pd
from linkage.funding_common import FAPESP

D = cfg.D; OUT = f"{D}/funding"
KEY = os.environ.get("OPENALEX_API_KEY", "").strip()
if KEY.upper() in ("YOUR_KEY", "..."): KEY = ""
UA = "lattes-linkage/0.1"


def get(url, attempts=6):
    if KEY: url += ("&" if "?" in url else "?") + "api_key=" + KEY
    code = None
    for t in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=90) as r:
                return json.load(r)
        except Exception as e:
            code = getattr(e, "code", None)
            if code in (400, 404): return {"_error": code}
            if code in (401, 403):
                sys.exit("OpenAlex rejected the key (error %s). Check OPENALEX_API_KEY or run without it: unset OPENALEX_API_KEY" % code)
            wait = 2 ** t * (5 if code == 429 else 1)
            if code == 429 and t >= 3: break
            print(f"  error {code or e}; retrying in {wait}s", flush=True); time.sleep(wait)
    if code == 429:
        sys.exit("OpenAlex free daily limit exhausted (error 429). What was downloaded is saved; run again "
                 "after the limit renews (midnight UTC, 9 pm in Brasília) or with OPENALEX_API_KEY.")
    raise RuntimeError("failed: " + url[:150])


# ---------------- A. works by DOI ----------------
art = pd.read_pickle(f"{OUT}/articles.pkl")
dois = sorted({d for d in art.doi if d and "," not in d and "|" not in d})
fname = f"{OUT}/works.jsonl"
done = set()
if os.path.exists(fname):
    for l in open(fname): done.add(json.loads(l)["doi_queried"])
todo = [d for d in dois if d not in done]
print(f"A. DOIs: {len(dois)} | already done {len(done)} | remaining {len(todo)}", flush=True)
SEL = "id,doi,publication_year,funders,awards,primary_topic"
with open(fname, "a") as f:
    for b in range(0, len(todo), 50):
        batch = todo[b:b + 50]
        url = ("https://api.openalex.org/works?per_page=100&select=" + SEL + "&filter=doi:" +
               urllib.parse.quote("|".join(batch), safe="|/:"))
        r = get(url)
        if "_error" in r:   # batch with a problematic DOI: one by one
            res = []
            for d in batch:
                x = get("https://api.openalex.org/works?per_page=1&select=" + SEL + "&filter=doi:" + urllib.parse.quote(d, safe="/:"))
                res += x.get("results", [])
        else: res = r.get("results", [])
        by_doi = {(w.get("doi") or "").lower().replace("https://doi.org/", ""): w for w in res}
        for d in batch:
            w = by_doi.get(d)
            f.write(json.dumps({"doi_queried": d, "found": w is not None,
                                "oa_id": w and w["id"].split("/")[-1], "year": w and w.get("publication_year"),
                                "domain": w and ((w.get("primary_topic") or {}).get("domain") or {}).get("display_name"),
                                "funders": w and [x["id"].split("/")[-1] for x in (w.get("funders") or [])],
                                "awards": w and [{"g": (a.get("id") or "").split("/")[-1], "num": a.get("funder_award_id"),
                                                   "funder": (a.get("funder_id") or "").split("/")[-1]} for a in (w.get("awards") or [])]},
                               ensure_ascii=False) + "\n")
        if (b // 50) % 50 == 0: print(f"  {b + len(batch)}/{len(todo)}", flush=True); f.flush()

# ---------------- B. FAPESP grants cited by the sample articles ----------------
# For the pairwise label (article's no. = project's no.) only grants cited by some sample article matter, so there is
# no need to download FAPESP's ~170 thousand. Fetch by id (100 per call) and resume where it stopped.
fname = f"{OUT}/awards_fapesp.jsonl"
gs = set()
for l in open(f"{OUT}/works.jsonl"):
    w = json.loads(l)
    for a in (w.get("awards") or []):
        if a.get("funder") == FAPESP and a.get("g"): gs.add(a["g"])
done = set()
if os.path.exists(fname):
    for l in open(fname): done.add(json.loads(l)["g"])
todo = sorted(gs - done)
print(f"B. FAPESP grants cited: {len(gs)} | already done {len(done)} | remaining {len(todo)}", flush=True)
SELA = "id,funder_award_id,display_name,lead_investigator,start_year,end_year,funder_scheme,provenance,funded_outputs_count"
with open(fname, "a") as f:
    for b in range(0, len(todo), 100):
        batch = todo[b:b + 100]
        r = get(f"https://api.openalex.org/awards?per_page=100&select={SELA}&filter=id:" + "|".join(batch))
        if "_error" in r: r = get(f"https://api.openalex.org/awards?per_page=100&filter=id:" + "|".join(batch))
        found = set()
        for a in r.get("results", []):
            li = a.get("lead_investigator") or {}
            name = li.get("display_name") or " ".join(x for x in (li.get("given_name"), li.get("family_name")) if x)
            g = a["id"].split("/")[-1]; found.add(g)
            f.write(json.dumps({"g": g, "num": a.get("funder_award_id"), "title": a.get("display_name"),
                                "lead": name, "start": a.get("start_year"), "end": a.get("end_year"),
                                "scheme": a.get("funder_scheme"), "provenance": a.get("provenance"),
                                "n_pub": a.get("funded_outputs_count")}, ensure_ascii=False) + "\n")
        for g in set(batch) - found: f.write(json.dumps({"g": g, "num": None, "title": None, "lead": None, "start": None, "end": None,
                                                       "scheme": None, "provenance": "not_found", "n_pub": None}) + "\n")
        f.flush()
        if (b // 100) % 20 == 0: print(f"  {b + len(batch)}/{len(todo)}", flush=True)
print("B. done")
