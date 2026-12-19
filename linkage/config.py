"""Single project configuration, read from environment variables (and from a .env file at the repo root, if present).

Variables (all optional; see config.example.env):
  DATA_DIR     folder for extracted and intermediate data (default: ./data). Contains Lattes IDs: never goes to git.
  RESULTS_DIR  folder for result tables (default: ./results)
  SPLIT_DIR    folder for the locked test set (default: ./split)
  SAMPLE       number of researchers in the PU sample (default 2000; 0 = all development researchers)
  DEVICE       auto | cpu | cuda | mps (text encoders; auto = cuda when available)
  THREADS      DuckDB threads (default 8)
  PARTITION    dev (default) | test. With test, the pipeline runs on the locked test CVs only, for the single final
               evaluation (pipeline/p12_final.py): data in $DATA_DIR/test, results in $RESULTS_DIR/test; the raw p00 CSVs
               are still read from $DATA_DIR (RAW). excluded_ids() flips: every development CV is excluded.
  Database: see linkage/db.py (LATTES_PSQL_MODE, LATTES_PG_CONTAINER, PGHOST, ...)
  OPENALEX_API_KEY, CROSSREF_MAILTO: only in the robustness steps that query external APIs.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_env(path=ROOT / ".env"):
    """Read KEY=VALUE lines from .env without overriding what is already in the environment."""
    if not path.exists(): return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip()
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))


_load_env()


def _env(name, default):
    v = os.environ.get(name, "")
    return v if v.strip() else default


DATA_DIR = Path(_env("DATA_DIR", ROOT / "data")).expanduser().resolve()
RESULTS_DIR = Path(_env("RESULTS_DIR", ROOT / "results")).expanduser().resolve()
SPLIT_DIR = Path(_env("SPLIT_DIR", ROOT / "split")).expanduser().resolve()
SAMPLE = int(_env("SAMPLE", "2000"))
THREADS = int(_env("THREADS", "8"))

# Protocol seeds. DO NOT change: the test-split seed defines who stays out of every fit (D4).
# The string values are kept from the pilot so that the locked test set is reproduced exactly.
SPLIT_SEED = "vinculo-piloto-2026-12-08"
PU_SEED = "vinculo-piloto-2026-12-08:pu"
SEED = 20261212                       # bootstrap, folds, simulations
RANKING_SEED = 20261208               # text-representation steps (pilot of 2026-12-08)
D1, D2, MISSING_END = 1, 3, 2026      # temporal blocking [t_start - D1, t_end + D2]; missing end = 2026 (imputed)
TEXT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

PARTITION = _env("PARTITION", "dev")
if PARTITION not in ("dev", "test"): raise SystemExit(f"PARTITION must be dev or test, not {PARTITION}")
RAW = str(DATA_DIR)                   # raw p00 extractions (cvs, articles, declarations, projects), shared by both partitions
DEV_D, DEV_RES = str(DATA_DIR), str(RESULTS_DIR)   # development outputs (the final model is fitted there)
if PARTITION == "test":
    DATA_DIR, RESULTS_DIR = DATA_DIR / "test", RESULTS_DIR / "test"
D = str(DATA_DIR)                     # shortcuts used in the scripts
RES = str(RESULTS_DIR)
SPLIT = str(SPLIT_DIR)


def label(n=None):
    """Suffix of the PU-sample files: 's2000' or 'all' (SAMPLE=0)."""
    n = SAMPLE if n is None else n
    return f"s{n}" if n else "all"


def test_file():
    return f"{SPLIT}/test_researchers.csv"


def test_ids():
    """CVs of the locked test set (written by pipeline/p01_split.py). Never use them in a fit or pilot."""
    import pandas as pd
    a = test_file()
    if not os.path.exists(a):
        raise SystemExit(f"missing {a}: run  python pipeline/p01_split.py  first")
    return set(pd.read_csv(a, dtype=str).lattes)


class _NotIn:
    """'Every CV outside the set': membership, intersection and difference with ordinary sets, without listing them."""
    def __init__(self, keep): self.keep = keep
    def __contains__(self, x): return x not in self.keep
    def __rand__(self, other): return {x for x in other if x not in self.keep}
    __and__ = __rand__
    def __rsub__(self, other): return {x for x in other if x in self.keep}
    def __len__(self): return 0    # not listed (every CV outside the test set); only printed


def excluded_ids():
    """CVs that must never reach this partition's files: the locked test CVs in development; every CV that is NOT in the
    locked test set in the test partition. The scripts filter and assert with this object (x in it, set(ids) & it,
    set(ids) - it), so the same code serves both partitions."""
    test = test_ids()
    return test if PARTITION == "dev" else _NotIn(test)


def device():
    d = _env("DEVICE", "auto")
    if d != "auto": return d
    try:
        import torch
        if torch.cuda.is_available(): return "cuda"
    except ImportError:
        pass
    return "cpu"


def results(*sub):
    """Create and return the results folder (or a subfolder)."""
    p = RESULTS_DIR.joinpath(*sub); p.mkdir(parents=True, exist_ok=True); return str(p)


def duckdb_con(read_only=True):
    """Connection to the pipeline's intermediate database ($DATA_DIR/linkage.duckdb)."""
    import duckdb
    con = duckdb.connect(f"{D}/linkage.duckdb", read_only=read_only)
    con.execute(f"pragma threads={THREADS}")
    return con


DATA_DIR.mkdir(parents=True, exist_ok=True)
