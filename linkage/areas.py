"""Workers of robustness/area_features.py: CNPq area profile of texts with the vocabulary-1.0 reader (dicionario_cnpq.Leitor).
Kept in a module of their own so that multiprocessing (fork, forkserver or spawn) never re-runs the script."""
import sys

_L = None
_chave = None


def init(reader_dir):
    global _L, _chave
    sys.path.insert(0, reader_dir)
    from dicionario_cnpq import Leitor, chave
    _L = Leitor(); _chave = chave


def profile(texts):
    """list of tuples of texts -> list of (w, mu), dicts area code -> value.
    mu: membership of the ramp (the reader's profile; empty when no term counts).
    w: term weights for the study's title-vs-profile fit: each counting term (once per singular key, as in the reader)
       spreads 1/|areas| over its areas, and w is divided by the number of terms, so that  fit(title, profile) = w . mu
       = mean over the title's terms of the mean membership of the term's areas in the profile (explanatory note, §5).
    Each text is read on its own (an expression never spans two texts); the terms of all texts enter one profile."""
    out = []
    for tt in texts:
        ach = []
        for x in tt:
            if x: ach += _L.achar(x)
        mu = _L.perfil_dos_termos(ach)[0]
        its = _L._its(ach); w = {}; seen = set()
        for perfil, cs in its.items():
            k = _chave(perfil)
            if k in seen: continue
            seen.add(k)
            for c in cs: w[c] = w.get(c, 0.0) + 1 / len(cs)
        T = len(seen)
        out.append(({c: v / T for c, v in w.items()} if T else {}, mu))
    return out


_TERMS = None


def init_terms(reader_dir):
    """As init, plus the set of vocabulary expressions (termos_casador: every expression the reader searches, with or
    without an area, context ones included), so that places and institutions are left out."""
    global _TERMS
    init(reader_dir)
    import os
    with open(os.path.join(reader_dir, "dados", "termos_casador.csv"), encoding="utf-8") as f:
        next(f); _TERMS = {line.split(";")[0] for line in f}


def terms(texts):
    """list of texts -> list of lists of vocabulary expressions found (longest match; places and institutions dropped;
    each expression once per text, singular and plural kept apart as written)."""
    out = []
    for x in texts:
        seen, lst = set(), []
        for t in (_L.achar(x) if x else []):
            if t in _TERMS and t not in seen: seen.add(t); lst.append(t)
        out.append(lst)
    return out
