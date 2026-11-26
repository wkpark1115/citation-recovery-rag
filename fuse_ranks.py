# Step 4c: combine the four kinds of query (no new searches; reuses the cached library embeddings).
#   UNION@k : is the true reference in the top k of ANY of the four queries?
#             (this is the candidate list a reranker would receive: up to 4k papers)
#   RRF     : reciprocal rank fusion, a standard way to merge rankings:
#             score(paper) = sum over queries of 1 / (60 + rank in that query)
# Put this script in FOLDER, then run:  %run fuse_ranks.py

import json, re, difflib
from itertools import combinations
from pathlib import Path
import numpy as np
import ollama

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
EMB_MODEL, QUERY_PREFIX = "nomic-embed-text", "search_query: "
RRF_K = 60

slots = json.loads((FOLDER / "slots.json").read_text(encoding="utf-8"))
library = [json.loads(l) for l in open(FOLDER / "library.jsonl", encoding="utf-8")]
E = np.load(FOLDER / "library_emb.npy")
dense = json.loads((FOLDER / "dense_candidates.json").read_text(encoding="utf-8"))   # holds the queries


def norm(t):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"<[^>]+>", "", t or "").lower())


def truth_index(slot):
    t, ref = slot["online"], slot["reference"]
    for i, p in enumerate(library):
        if (t.get("arxiv") and p["arxiv"] == t["arxiv"]) or \
           (t.get("doi") and p["doi"] and p["doi"] == t["doi"].lower()) or \
           difflib.SequenceMatcher(None, norm(p["title"]), norm(ref["title"])).ratio() >= 0.90:
            return i
    return None


def ranks_for(q):
    v = np.array(ollama.embed(model=EMB_MODEL, input=[QUERY_PREFIX + q], options={"num_ctx": 2048})["embeddings"][0])
    v /= np.linalg.norm(v)
    order = np.argsort(-(E @ v))
    r = np.empty(len(order), dtype=int)
    r[order] = np.arange(1, len(order) + 1)
    return r                                  # r[i] = rank of paper i


QNAMES = ["context", "sentence", "expert", "9B"]
per_slot = {}
for s in slots:
    ti = truth_index(s)
    if ti is None:
        continue
    R = {q: ranks_for(dense[s["slot"]][q]["query"]) for q in QNAMES if q in dense[s["slot"]]}
    per_slot[s["slot"]] = (ti, R)

print(f"{len(per_slot)} slots with the true reference in the library\n")

# ---- union of top-k lists ----
print("UNION@k: true reference in the top k of any of the four queries")
for k in (10, 20, 50, 100):
    hits = [sl for sl, (ti, R) in per_slot.items() if min(R[q][ti] for q in R) <= k]
    size = np.mean([len(set().union(*[set(np.where(R[q] <= k)[0]) for q in R])) for _, R in per_slot.values()])
    print(f"  k={k:3d}: {len(hits)}/{len(per_slot)} found   (candidate list about {size:.0f} papers)   {hits}")

# ---- reciprocal rank fusion, all 4 and every 2- and 3-query combination ----
print("\nRRF rank of the true reference")
combos = [c for n in (2, 3, 4) for c in combinations(QNAMES, n)]
print(f"{'combination':32s} " + " ".join(f"{sl:>5s}" for sl in per_slot) + "   top10 top50")
for c in combos:
    row = []
    for sl, (ti, R) in per_slot.items():
        fused = sum(1.0 / (RRF_K + R[q]) for q in c if q in R)
        row.append(int((fused > fused[ti]).sum()) + 1)
    print(f"{'+'.join(c):32s} " + " ".join(f"{x:5d}" for x in row)
          + f"   {sum(x <= 10 for x in row):5d} {sum(x <= 50 for x in row):5d}")
