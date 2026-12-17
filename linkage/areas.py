"""Workers of robustness/area_features.py: CNPq area profile of texts with the vocabulary-1.0 reader (dicionario_cnpq.Leitor).
Kept in a module of their own so that multiprocessing (fork, forkserver or spawn) never re-runs the script."""
import sys

_L = None


def init(reader_dir):
    global _L
    sys.path.insert(0, reader_dir)
    from dicionario_cnpq import Leitor
    _L = Leitor()


def profile(texts):
    """list of tuples of texts -> list of dict area code -> membership (0-1; empty when no term counts).
    Each text is read on its own (an expression never spans two texts); the terms of all texts enter one profile."""
    out = []
    for tt in texts:
        ach = []
        for x in tt:
            if x: ach += _L.achar(x)
        out.append(_L.perfil_dos_termos(ach)[0])
    return out
