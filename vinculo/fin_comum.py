"""Funções comuns aos passos de financiamento: normalização de DOI, de nomes, de títulos e dos números de processo."""
import re, unicodedata

FAPESP = "F4320320997"   # id do financiador no OpenAlex
TRACOS = "‐‑‒–—−­"


def sem_acento(t):
    return unicodedata.normalize("NFKD", t or "").encode("ascii", "ignore").decode()


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", sem_acento(t).lower()).strip()


def ndoi(d):
    """DOI limpo ou ''. Aceita lixo antes do prefixo (ex.: '10.org/10.23900/...')."""
    if not isinstance(d, str): return ""
    d = re.sub(r"[\s­|]+", "", d.lower())
    m = list(re.finditer(r"10\.\d{4,9}/[^\s?#]+", d))
    return m[-1].group(0).rstrip(".,;") if m else ""


def _limpa(s):
    s = s or ""
    for c in TRACOS: s = s.replace(c, "-")
    return sem_acento(re.sub(r"#x0?2010;", "-", s))


def nums_fapesp(s):
    """Processos FAPESP 'AA/NNNNN-D' ou 'AAAA/NNNNN-D' -> {'AA/NNNNN'} (sem dígito verificador)."""
    s = _limpa(s)
    return {f"{a[-2:]}/{n}" for a, n in re.findall(r"(?<!\d)((?:19|20)?\d{2})\s*/\s*(\d{5})(?:\s*-\s*\d)?(?!\d)", s)}


def agencia(nome):
    n = norm(nome)
    if re.search(r"\bfapesp\b|amparo a pesquisa do estado de sao paulo", n): return "FAPESP"
    if re.search(r"\bcnpq\b|conselho nacional de desenvolvimento cientifico", n): return "CNPq"
    if re.search(r"\bcapes\b|aperfeicoamento de pessoal", n): return "CAPES"
    if re.search(r"\bfinep\b|financiadora de estudos", n): return "FINEP"
    if re.search(r"\bfap[a-z]{1,5}\b|fundacao de amparo|fundacao araucaria|\bfacepe\b|\bfundect\b|\bfunca", n): return "outra FAP"
    return "outra" if n else ""


PART = {"de", "da", "do", "das", "dos", "e"}


def chave_nome(nome):
    """sobrenome + inicial (mesma regra de equipe.chave), aceita 'SOBRENOME, Nome' e nome completo."""
    if not isinstance(nome, str) or not nome.strip(): return None
    n = sem_acento(nome).lower()
    suf = {"filho", "junior", "jr", "neto", "sobrinho", "segundo"}
    if "," in n:
        sob, dado = n.split(",", 1)
        sob = [w for w in re.findall(r"[a-z]+", sob) if w not in PART]; dado = [w for w in re.findall(r"[a-z]+", dado) if w not in PART]
        if not sob or not dado: return None
        s = sob[-1] if sob[-1] not in suf or len(sob) == 1 else sob[-2]
        return f"{s}_{dado[0][0]}"
    w = [x for x in re.findall(r"[a-z]+", n) if x not in PART]
    if len(w) < 2: return None
    s = w[-1] if w[-1] not in suf else w[-2]
    return f"{s}_{w[0][0]}"


PARADAS = set("de da do das dos e em no na nos nas para por com sem a o as os um uma ao aos the of and in for on to with an by from at"
              " estudo analise avaliacao projeto pesquisa sobre".split())


def tokens(t):
    return {w for w in norm(t).split() if len(w) > 2 and w not in PARADAS}


def sim_titulo(a, b):
    """Semelhança de títulos: sobreposição de termos sobre o menor conjunto, e Jaccard."""
    A, B = tokens(a), tokens(b)
    if not A or not B: return 0.0, 0.0
    i = len(A & B)
    return i / min(len(A), len(B)), i / len(A | B)
