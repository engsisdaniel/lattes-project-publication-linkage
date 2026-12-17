"""Units of the project-side view (D5): deduplicated project and article deduplicated across CVs.

Project: the copies (pid) of the same cluster of the deduplicated projects ($DATA_DIR/entity/pid_cluster.pkl, from p02)
become one project when the cluster has at most `cap` development researchers (larger clusters mix institutional
programmes such as PIBID or PET, as in p07); a copy without a cluster, or in a larger cluster, is its own project.
Article: aid is lattes|normalized title|year (deduplicated within the CV, p02). Across CVs the key drops the Lattes ID,
so the same article in two coauthors' CVs is one article; generic or very short titles ("Editorial", "Apresentação")
are never merged across CVs (they keep the aid).
"""
import os
import numpy as np, pandas as pd

GENERIC = {"editorial", "apresentacao", "introducao", "prefacio", "resenha", "entrevista", "errata", "nota do editor",
           "nota dos editores", "carta ao editor", "in memoriam", "obituario", "homenagem", "preface", "introduction",
           "foreword", "book review", "review", "erratum", "corrigendum", "letter to the editor", "editor s note",
           "editors note", "editorial note", "presentacion", "presentation", "comentario", "commentary", "editorial board"}


def article_key(aid):
    """Cross-CV article key: normalized title|year, unless the title is generic or shorter than 3 words / 15 characters."""
    aid = pd.Series(aid, dtype=str)
    parts = aid.str.split("|", n=2, expand=True)
    tn, yr = parts[1].fillna(""), parts[2].fillna("")
    ok = (tn.str.len() >= 15) & (tn.str.count(" ") >= 2) & ~tn.isin(GENERIC)
    return pd.Series(np.where(ok, tn + "|" + yr, aid), index=aid.index)


def project_map(pids, D, cap=20):
    """pid -> deduplicated project id (str). Cluster 'c<id>' when the cluster has <= cap development researchers, else the pid."""
    pids = pd.Series(pd.unique(pd.Series(pids, dtype=str)))
    f = f"{D}/entity/pid_cluster.pkl"
    if not os.path.exists(f):
        raise SystemExit(f"{f} not found: run robustness/ent1_extract.py and pipeline/p02_candidates.py first (D5)")
    pc = pd.read_pickle(f).drop_duplicates("pid").set_index("pid")
    cl, nr = pids.map(pc.cluster), pids.map(pc.n_res)
    use = cl.notna() & (nr <= cap)
    proj = np.where(use, "c" + cl.fillna(-1).astype("int64").astype(str), pids)
    return pd.Series(proj, index=pids.values, name="project")


def coauthor_blocks(lattes, project):
    """Connected components of the researcher-project graph: resampling unit for the bootstrap (dependent researchers
    of the same group stay together). Returns a block id aligned to the input rows."""
    la, lk = pd.factorize(pd.Series(lattes, dtype=str)); pj, _ = pd.factorize(pd.Series(project, dtype=str))
    parent = np.arange(len(lk))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    first = {}
    for a_, p_ in zip(la, pj):
        if p_ in first:
            r1, r2 = find(a_), find(first[p_])
            if r1 != r2: parent[r1] = r2
        else: first[p_] = a_
    root = np.array([find(x) for x in range(len(lk))])
    return root[la]
