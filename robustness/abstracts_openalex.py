"""abstracts_openalex: article abstracts from OpenAlex, with a measured match (D5).

Strategy (OpenAlex cost: text search US$ 0.001 per call; DOI filter US$ 0.0001 per call of up to 100 DOIs;
without a key the budget is US$ 0.10/day per IP, with a free key US$ 1/day):
  A. Article with a DOI  -> OpenAlex in batches, 100 DOIs per call.
  B. Article without a DOI (or DOI not found) -> Crossref (free) by title, with year ±1; accepted if the similarity
     of the normalized titles >= THRESHOLD; the DOI found goes to batch A.
  C. Calibration of the title match: N articles WITH a DOI go through step B as if they had no DOI;
     precision = accepted DOI equal to the true one; coverage = accepted fraction.
Resumable: each step writes JSONL in $DATA_DIR/openalex_<sample>/ and skips what was already done.

Usage: python robustness/abstracts_openalex.py pairs_emb_s2000 [--calibration 500] [--doi-only] [--aids]
Optional variables: OPENALEX_API_KEY (the user's own free key), CROSSREF_MAILTO (e-mail for Crossref's polite pool).
"""
from linkage import config as cfg
import argparse, difflib, json, os, random, re, subprocess, time, unicodedata
import urllib.parse, urllib.request
import duckdb, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("pairs"); ap.add_argument("--calibration", type=int, default=500); ap.add_argument("--doi-only", action="store_true")
ap.add_argument("--aids", action="store_true", help="only the articles in the pairs file's aid column (e.g. pairs_lexabs)")
ap.add_argument("--limit", type=int, default=0, help="testing only: uses the first N articles")
args = ap.parse_args()
D = cfg.D
suf = args.pairs.replace("pairs_", "")
OUT = f"{D}/openalex_{suf}"; os.makedirs(OUT, exist_ok=True)
KEY = os.environ.get("OPENALEX_API_KEY", ""); MAILTO = os.environ.get("CROSSREF_MAILTO", "")
THRESHOLD = 0.92
UA = "lattes-linkage/0.1" + (f" (mailto:{MAILTO})" if MAILTO else "")


def get(url, attempts=5):
    for t in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception as e:
            code = getattr(e, "code", None)
            if code == 404: return None
            if code == 400: return {"_error400": True}
            wait = 2 ** t * (5 if code == 429 else 1)
            print(f"  error {code or e}; retrying in {wait}s", flush=True); time.sleep(wait)
    raise RuntimeError(f"failed: {url[:120]}")


def norm(t):
    t = unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


def ndoi(d):
    d = d.strip().lower() if isinstance(d, str) else ""
    d = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", d)
    d = re.sub(r"[\s­|]+", "", d).split("?")[0].rstrip(".,;")   # spaces, soft hyphen, vertical bar, suffixes
    return d if re.fullmatch(r"10\.\d{4,9}/\S+", d) else ""


def abstract(inv):
    if not inv: return ""
    pos = [(i, w) for w, l in inv.items() for i in l]
    return " ".join(w for _, w in sorted(pos))


def done(fname, key):
    if not os.path.exists(fname): return set()
    return {json.loads(l)[key] for l in open(fname)}


# ---------------- sample articles ----------------
_pairs = pd.read_pickle(f"{D}/{args.pairs}.pkl")
ids = sorted(_pairs.lattes.unique())
test = cfg.test_ids()
assert not (set(ids) & test), "sample contains a test CV"
art_file = f"{OUT}/articles.csv"
if not os.path.exists(art_file):
    from linkage import db
    q = f"COPY (select lattes, sequencia as seq, ano as pub_year, titulo as title, doi from __ARTICLES__ where lattes = any({db.array_sql(ids)})) TO STDOUT WITH CSV HEADER"
    a = db.copy_df(q, dtype={"lattes": str})
    con = cfg.duckdb_con(); con.register("a", a)
    a = con.execute("select s.aid, a.pub_year, a.title, a.doi from a join art_seq s on s.lattes=a.lattes and s.seq=a.seq").fetchdf()
    a["doi"] = a.doi.map(ndoi)
    a = a.sort_values("doi", ascending=False).drop_duplicates("aid")   # one record per deduplicated article, DOI if any
    a.to_csv(art_file, index=False)
a = pd.read_csv(art_file, dtype=str).fillna("")
a["doi"] = a.doi.map(ndoi)
if args.aids:
    a = a[a.aid.isin(set(_pairs.aid))].reset_index(drop=True)
if args.limit:
    a = a.sample(args.limit, random_state=1); OUT = OUT + "_test"; os.makedirs(OUT, exist_ok=True); suf = suf + "_test"
print("articles", len(a), "with a DOI", (a.doi != "").sum(), flush=True)


# ---------------- A: OpenAlex by DOI ----------------
def fetch_batch(b):
    """Fetches a batch; if OpenAlex rejects it (400, malformed DOI), splits the batch in half until the DOI is isolated."""
    url = ("https://api.openalex.org/works?per-page=100&select=id,doi,title,publication_year,language,abstract_inverted_index"
           "&filter=doi:" + urllib.parse.quote("|".join(b), safe="|/:") + (f"&api_key={KEY}" if KEY else ""))
    d = get(url)
    if d and d.get("_error400"):
        if len(b) == 1:
            print(f"  DOI rejected by OpenAlex: {b[0]}", flush=True); return {}
        m = len(b) // 2; return {**fetch_batch(b[:m]), **fetch_batch(b[m:])}
    return {ndoi(w.get("doi")): w for w in (d or {}).get("results", [])}


def openalex_batches(dois, fname):
    have = done(fname, "doi"); todo = sorted(set(dois) - have - {""})
    print(f"OpenAlex by DOI: {len(todo)} to fetch ({len(have)} already done)", flush=True)
    with open(fname, "a") as f:
        for n in range(0, len(todo), 100):
            b = todo[n:n + 100]
            found = fetch_batch(b)
            for x in b:
                w = found.get(x)
                f.write(json.dumps({"doi": x, "oa_id": w and w["id"], "title_oa": w and w.get("title"),
                                    "year_oa": w and w.get("publication_year"), "language_oa": w and w.get("language"),
                                    "abstract": abstract(w and w.get("abstract_inverted_index"))}, ensure_ascii=False) + "\n")
            f.flush(); time.sleep(0.12)
            if n % 5000 == 0: print(f"  {n + len(b)}/{len(todo)}", flush=True)


# ---------------- B: Crossref by title ----------------
def title_search(rows, fname):
    have = done(fname, "aid"); todo = [r for r in rows if r["aid"] not in have]
    print(f"Crossref by title: {len(todo)} to fetch ({len(have)} already done); about {len(todo) * 0.7 / 3600:.1f} h", flush=True)
    with open(fname, "a") as f:
        for n, r in enumerate(todo):
            year = int(float(r["pub_year"])) if r["pub_year"] else None
            par = {"query.bibliographic": r["title"][:300], "rows": 3, "select": "DOI,title,issued"}
            if year: par["filter"] = f"from-pub-date:{year - 1},until-pub-date:{year + 1}"
            if MAILTO: par["mailto"] = MAILTO
            d = get("https://api.crossref.org/works?" + urllib.parse.urlencode(par))
            best, sim = "", 0.0
            for it in (d or {}).get("message", {}).get("items", []):
                t = (it.get("title") or [""])[0]
                s = difflib.SequenceMatcher(None, norm(t), norm(r["title"])).ratio()
                if s > sim: best, sim = ndoi(it.get("DOI")), s
            f.write(json.dumps({"aid": r["aid"], "doi_found": best if sim >= THRESHOLD else "", "sim": round(sim, 4),
                                "doi_candidate": best}) + "\n")
            f.flush(); time.sleep(0.5)
            if n % 1000 == 0: print(f"  {n}/{len(todo)}", flush=True)


# C: calibration first (small), then A, then B
withdoi = a[a.doi != ""]
random.seed(20261208)
cal = withdoi.sample(min(args.calibration, len(withdoi)), random_state=20261208)
if not args.doi_only:
    title_search(cal.to_dict("records"), f"{OUT}/title_calibration.jsonl")
    c = pd.read_json(f"{OUT}/title_calibration.jsonl", lines=True, dtype={"aid": str}).merge(cal[["aid", "doi"]], on="aid")
    acc = c[c.doi_found != ""]
    print(f"CALIBRATION (n={len(c)}): coverage {len(acc) / len(c):.3f}, precision {(acc.doi_found == acc.doi).mean():.3f}", flush=True)
openalex_batches(withdoi.doi.tolist(), f"{OUT}/openalex_doi.jsonl")
if not args.doi_only:
    oa = pd.read_json(f"{OUT}/openalex_doi.jsonl", lines=True, dtype={"doi": str})
    nodoi = a[(a.doi == "") | a.doi.isin(oa.doi[oa.oa_id.isna()])]
    title_search(nodoi.to_dict("records"), f"{OUT}/crossref_title.jsonl")
    t = pd.read_json(f"{OUT}/crossref_title.jsonl", lines=True, dtype={"aid": str})
    openalex_batches(t.doi_found[t.doi_found != ""].tolist(), f"{OUT}/openalex_doi.jsonl")

# ---------------- consolidation ----------------
oa = pd.read_json(f"{OUT}/openalex_doi.jsonl", lines=True, dtype={"doi": str}).drop_duplicates("doi")
a["doi_final"] = a.doi; a["via"] = (a.doi != "").map({True: "doi", False: ""})
if os.path.exists(f"{OUT}/crossref_title.jsonl"):
    t = pd.read_json(f"{OUT}/crossref_title.jsonl", lines=True, dtype={"aid": str}).set_index("aid")
    m = a.aid.isin(t.index[t.doi_found != ""]) & ~a.doi.isin(oa.doi[oa.oa_id.notna()])
    a.loc[m, "doi_final"] = a.aid[m].map(t.doi_found); a.loc[m, "via"] = "title"
a = a.merge(oa.rename(columns={"doi": "doi_final"}), on="doi_final", how="left")
a["has_abstract"] = a.abstract.fillna("").str.len() > 50
a[["aid", "via", "doi_final", "oa_id", "language_oa", "abstract"]].to_pickle(f"{D}/abstracts_{suf}.pkl")
res = a.groupby("via").agg(articles=("aid", "size"), in_openalex=("oa_id", lambda s: s.notna().mean()), with_abstract=("has_abstract", "mean"))
print(res); os.makedirs(cfg.RES, exist_ok=True); res.to_csv(f"{cfg.RES}/abstracts_{suf}_coverage.csv")
print("with an abstract, total:", round(a.has_abstract.mean(), 3))
