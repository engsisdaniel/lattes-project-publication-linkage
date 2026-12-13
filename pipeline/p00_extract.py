"""p00: extract from the raw database (read-only) into $DATA_DIR the four compressed CSVs of the pipeline.

  cvs.csv.gz           all CVs (sampling unit of the locked test set, D4)
  articles.csv.gz      articles with title and coauthor IDs
  declarations.csv.gz  declared items of article type in research projects (the partial label s)
  projects.csv.gz      research-project copies, with text and team

Usage: python pipeline/p00_extract.py [--only cvs articles ...] [--redo]
On the full database this takes from tens of minutes to a few hours (jsonpath queries over ~650 thousand CVs).
"""
import argparse, os, time
from linkage import config as cfg, db

ap = argparse.ArgumentParser()
ap.add_argument("--only", nargs="*", default=["cvs", "articles", "declarations", "projects"])
ap.add_argument("--redo", action="store_true", help="extract again even if the file already exists")
a = ap.parse_args()
SQL = cfg.ROOT / "sql"
for name in a.only:
    dest = f"{cfg.D}/{name}.csv.gz"
    if os.path.exists(dest) and not a.redo:
        print(f"{name}: already exists ({dest}); use --redo to extract again", flush=True); continue
    t0 = time.time(); print(f"extracting {name} ...", flush=True)
    db.copy_gz((SQL / f"{name}.sql").read_text(), dest)
    print(f"{name}: {os.path.getsize(dest) / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
