"""Helpers shared by the funding steps: normalization of DOIs, names, titles and grant numbers."""
import re, unicodedata

FAPESP = "F4320320997"   # funder id in OpenAlex
DASHES = "‐‑‒–—−­"


def strip_accents(t):
    return unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode()


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", strip_accents(t).lower()).strip()


def ndoi(d):
    """Clean DOI or ''. Accepts junk before the prefix (e.g. '10.org/10.23900/...')."""
    if not isinstance(d, str): return ""
    d = re.sub(r"[\s­|]+", "", d.lower())
    m = list(re.finditer(r"10\.\d{4,9}/[^\s?#]+", d))
    return m[-1].group(0).rstrip(".,;") if m else ""


def _clean(s):
    s = s or ""
    for c in DASHES: s = s.replace(c, "-")
    return strip_accents(re.sub(r"#x0?2010;", "-", s))


def fapesp_numbers(s):
    """FAPESP grant numbers 'YY/NNNNN-D' or 'YYYY/NNNNN-D' -> {'YY/NNNNN'} (without the check digit)."""
    s = _clean(s)
    return {f"{a[-2:]}/{n}" for a, n in re.findall(r"(?<!\d)((?:19|20)?\d{2})\s*/\s*(\d{5})(?:\s*-\s*\d)?(?!\d)", s)}


def agency(name):
    """Funding agency from its (Portuguese) name."""
    n = norm(name)
    if re.search(r"\bfapesp\b|amparo a pesquisa do estado de sao paulo", n): return "FAPESP"
    if re.search(r"\bcnpq\b|conselho nacional de desenvolvimento cientifico", n): return "CNPq"
    if re.search(r"\bcapes\b|aperfeicoamento de pessoal", n): return "CAPES"
    if re.search(r"\bfinep\b|financiadora de estudos", n): return "FINEP"
    if re.search(r"\bfap[a-z]{1,5}\b|fundacao de amparo|fundacao araucaria|\bfacepe\b|\bfundect\b|\bfunca", n): return "other FAP"
    return "other" if n else ""


PARTICLES = {"de", "da", "do", "das", "dos", "e"}


def name_key(name):
    """Surname + initial (same rule as team.name_key); accepts 'SURNAME, Name' and full names."""
    if not isinstance(name, str) or not name.strip(): return None
    n = strip_accents(name).lower()
    suf = {"filho", "junior", "jr", "neto", "sobrinho", "segundo"}
    if "," in n:
        sur, given = n.split(",", 1)
        sur = [w for w in re.findall(r"[a-z]+", sur) if w not in PARTICLES]; given = [w for w in re.findall(r"[a-z]+", given) if w not in PARTICLES]
        if not sur or not given: return None
        s = sur[-1] if sur[-1] not in suf or len(sur) == 1 else sur[-2]
        return f"{s}_{given[0][0]}"
    w = [x for x in re.findall(r"[a-z]+", n) if x not in PARTICLES]
    if len(w) < 2: return None
    s = w[-1] if w[-1] not in suf else w[-2]
    return f"{s}_{w[0][0]}"


# Portuguese and English stopwords plus generic research words
STOPWORDS = set("de da do das dos e em no na nos nas para por com sem a o as os um uma ao aos the of and in for on to with an by from at"
                " estudo analise avaliacao projeto pesquisa sobre".split())


def tokens(t):
    return {w for w in norm(t).split() if len(w) > 2 and w not in STOPWORDS}


def title_sim(a, b):
    """Title similarity: term overlap over the smaller set, and Jaccard."""
    A, B = tokens(a), tokens(b)
    if not A or not B: return 0.0, 0.0
    i = len(A & B)
    return i / min(len(A), len(B)), i / len(A | B)
