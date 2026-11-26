# Step 4b: semantic (embedding) search over the subject library.
#   1. embed every paper in library.jsonl (title + abstract) with a local embedding model
#      through Ollama; the vectors are cached in library_emb.npy, so later runs skip this
#   2. for each of the eight slots, embed four kinds of query and rank all papers by cosine
#      similarity:
#        context  : the two-sentence context, [CITE] removed
#        sentence : the citing sentence only
#        expert   : your key phrases
#        9B       : the 9B's key phrases (from the step-3 run saved in results.jsonl)
#   3. report the rank of the true reference among all papers, and save the top 50 per query
#      for the next step (the 9B choosing among candidates)
#
# Before the first run, in a terminal:  ollama pull nomic-embed-text
# Put this script in FOLDER, then run:  %run embed_rank.py

import json, re, time, datetime, difflib
from pathlib import Path
import numpy as np
import ollama

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
EMB_MODEL = "nomic-embed-text"
DOC_PREFIX, QUERY_PREFIX = "search_document: ", "search_query: "     # what nomic-embed-text expects
BATCH = 64
TOP_K = 50

slots = json.loads((FOLDER / "slots.json").read_text(encoding="utf-8"))
library = [json.loads(l) for l in open(FOLDER / "library.jsonl", encoding="utf-8")]
print(f"library: {len(library)} papers")


def norm(t):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"<[^>]+>", "", t or "").lower())


def doc_text(p):
    return (p["title"] + ". " + p["abstract"]) if p["abstract"] else p["title"]


def embed(texts):
    r = ollama.embed(model=EMB_MODEL, input=texts, options={"num_ctx": 2048})
    v = np.array(r["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)          # unit length: dot product = cosine


# ---------------- 1. embed the library (cached) ----------------
emb_file, ids_file = FOLDER / "library_emb.npy", FOLDER / "library_emb_ids.json"
ids = [p["id"] for p in library]
if emb_file.exists() and ids_file.exists() and json.loads(ids_file.read_text()) == ids:
    E = np.load(emb_file)
    print(f"loaded cached embeddings {E.shape}")
else:
    t0, parts = time.time(), []
    for i in range(0, len(library), BATCH):
        parts.append(embed([DOC_PREFIX + doc_text(p) for p in library[i:i + BATCH]]))
        if (i // BATCH) % 20 == 0:
            print(f"  embedded {i + len(parts[-1])}/{len(library)}  ({round(time.time() - t0)} s)")
    E = np.vstack(parts)
    np.save(emb_file, E)
    ids_file.write_text(json.dumps(ids))
    print(f"embedded {E.shape[0]} papers, dimension {E.shape[1]}, in {round(time.time() - t0)} s")


# ---------------- 2. queries ----------------
def truth_index(slot):
    t, ref = slot["online"], slot["reference"]
    for i, p in enumerate(library):
        if (t.get("arxiv") and p["arxiv"] == t["arxiv"]) or \
           (t.get("doi") and p["doi"] and p["doi"] == t["doi"].lower()) or \
           difflib.SequenceMatcher(None, norm(p["title"]), norm(ref["title"])).ratio() >= 0.90:
            return i
    return None


def citing_sentence(context):
    return next((s for s in re.split(r"(?<=[.?!])\s+", context) if "[CITE]" in s), context)


phrases = {}                       # latest step-3 record per slot: expert and 9B phrases
for line in open(FOLDER / "results.jsonl", encoding="utf-8"):
    rec = json.loads(line)
    if rec.get("experiment") == "phys_expert_vs_9B_queries":
        phrases[rec["slot"]] = rec["phrases"]

rows, saved = [], {}
for s in slots:
    ti = truth_index(s)
    queries = {"context": s["context"].replace("[CITE]", ""),
               "sentence": citing_sentence(s["context"]).replace("[CITE]", ""),
               "expert": phrases.get(s["slot"], {}).get("expert", ""),
               "9B": phrases.get(s["slot"], {}).get("9B", "")}
    row = {"slot": s["slot"], "key": s["answer_key"], "difficulty": s["difficulty"],
           "in_library": ti is not None}
    saved[s["slot"]] = {}
    for qname, q in queries.items():
        if not q:
            row[qname] = None; continue
        qv = embed([QUERY_PREFIX + q])[0]
        scores = E @ qv
        order = np.argsort(-scores)
        rank = int(np.where(order == ti)[0][0]) + 1 if ti is not None else None
        row[qname] = rank
        saved[s["slot"]][qname] = {
            "query": q,
            "top": [{**{k: library[j][k] for k in ("id", "title", "year", "doi", "arxiv", "abstract")},
                     "score": round(float(scores[j]), 4)} for j in order[:TOP_K]]}
    rows.append(row)

(FOLDER / "dense_candidates.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
with open(FOLDER / "results.jsonl", "a", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "experiment": "phys_dense_retrieval", "embedding_model": EMB_MODEL,
                            "library_size": len(library), **row}, ensure_ascii=False) + "\n")

# ---------------- 3. summary ----------------
cols = ["context", "sentence", "expert", "9B"]
print(f"\nRank of the true reference among {len(library)} papers ('n/a' = not in library)\n")
print(f"{'slot':4s} {'answer key':24s} {'difficulty':14s} " + " ".join(f"{c:>9s}" for c in cols))
for r in rows:
    cells = [("n/a" if not r["in_library"] else (r[c] if r[c] else "-")) for c in cols]
    print(f"{r['slot']:4s} {r['key']:24s} {r['difficulty']:14s} " + " ".join(f"{str(x):>9s}" for x in cells))
print()
for c in cols:
    ranks = [r[c] for r in rows if isinstance(r[c], int)]
    print(f"{c:9s}: top 1: {sum(x == 1 for x in ranks)}/8   top 10: {sum(x <= 10 for x in ranks)}/8   "
          f"top 50: {sum(x <= 50 for x in ranks)}/8")
