# Step 5: the 9B chooses among the candidates (reranking).
# For each slot whose true reference is in the library:
#   candidates (two conditions, both from the union of top-50 lists of semantic search):
#     WITH EXPERT : queries = context, sentence, your phrases, 9B phrases   (about 150 papers)
#     AUTOMATIC   : queries = context, sentence, 9B phrases                  (a subset of the above)
#   the 9B reads the passage and the candidates in batches of 10, and scores each 0-3 for how
#   well it fits at [CITE], quoting the phrase of the abstract its score rests on.
#   Each candidate is scored once; both conditions use the same scores.
# Ranking after reranking = by score, ties broken by the fused search rank (RRF).
# Reported: rank of the true reference before (RRF) and after (9B scores), per condition.
#
# Put this script in FOLDER, then run:  %run rerank.py      (about 15-20 minutes)
# Outputs (in FOLDER): rerank_scores.json, records appended to results.jsonl

import json, re, time, datetime, difflib
from pathlib import Path
import numpy as np
import ollama

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
MODEL, EMB_MODEL, QUERY_PREFIX = "qwen3.5:9b", "nomic-embed-text", "search_query: "
TOP_K, BATCH, RRF_K, MAX_ABS = 50, 10, 60, 1200
OPTS = {"num_ctx": 16384, "temperature": 0, "num_predict": 3000}
CONDITIONS = {"with_expert": ["context", "sentence", "expert", "9B"],
              "automatic":   ["context", "sentence", "9B"]}

slots = json.loads((FOLDER / "slots.json").read_text(encoding="utf-8"))
library = [json.loads(l) for l in open(FOLDER / "library.jsonl", encoding="utf-8")]
E = np.load(FOLDER / "library_emb.npy")
dense = json.loads((FOLDER / "dense_candidates.json").read_text(encoding="utf-8"))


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
    return r


SCHEMA = {"type": "object", "properties": {"scores": {"type": "array", "items": {
    "type": "object",
    "properties": {"n": {"type": "integer"}, "score": {"type": "integer", "enum": [0, 1, 2, 3]},
                   "evidence": {"type": "string"}},
    "required": ["n", "score", "evidence"]}}}, "required": ["scores"]}


def score_batch(context, papers):
    listing = "\n\n".join(
        f"[{n}] {p['title']} ({p['year']})\n"
        f"{(p['abstract'][:MAX_ABS] + ('...' if len(p['abstract']) > MAX_ABS else '')) if p['abstract'] else '(no abstract available)'}"
        for n, p in enumerate(papers, 1))
    prompt = (
        "Below is a passage from a condensed-matter physics paper. The marker [CITE] shows where a "
        "reference has been removed. After it are candidate papers (title and abstract).\n\n"
        f"<passage>\n{context}\n</passage>\n\n<candidates>\n{listing}\n</candidates>\n\n"
        "Score EVERY candidate for how well it fits as the reference at [CITE]:\n"
        "3 = it directly supports the specific statement at [CITE]\n"
        "2 = closely related; a reasonable citation there\n"
        "1 = same field, but not what the statement needs\n"
        "0 = unrelated\n"
        "For each, give its number n, the score, and as evidence a short phrase copied exactly from "
        "its title or abstract that the score rests on.")
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}],
                    options=OPTS, think=False, format=SCHEMA)
    out = {}
    for item in json.loads(r["message"]["content"]).get("scores", []):
        n = item.get("n")
        if isinstance(n, int) and 1 <= n <= len(papers):
            p = papers[n - 1]
            ev = item.get("evidence", "")
            out[n - 1] = {"score": item.get("score", 0), "evidence": ev,
                          "evidence_verified": bool(ev) and norm(ev) in norm(p["title"] + " " + p["abstract"])}
    return out


rows, saved = [], {}
t_all = time.time()
for s in slots:
    ti = truth_index(s)
    if ti is None:
        print(f"{s['slot']}: true reference not in the library, skipped"); continue
    R = {q: ranks_for(dense[s["slot"]][q]["query"]) for q in CONDITIONS["with_expert"] if q in dense[s["slot"]]}

    # candidate sets and their fused (RRF) order
    cand, rrf = {}, {}
    for cname, qs in CONDITIONS.items():
        qs = [q for q in qs if q in R]
        idx = sorted(set().union(*[set(np.where(R[q] <= TOP_K)[0]) for q in qs]))
        fused = {i: sum(1.0 / (RRF_K + R[q][i]) for q in qs) for i in idx}
        cand[cname] = sorted(idx, key=lambda i: -fused[i])
        rrf[cname] = fused

    # score every paper in the larger set once, in RRF order, batches of 10
    to_score = cand["with_expert"]
    scores, t0 = {}, time.time()
    for b in range(0, len(to_score), BATCH):
        chunk = to_score[b:b + BATCH]
        try:
            res = score_batch(s["context"], [library[i] for i in chunk])
        except Exception as e:
            print(f"  {s['slot']} batch {b // BATCH + 1}: {str(e)[:80]}"); res = {}
        for k, i in enumerate(chunk):
            scores[i] = res.get(k, {"score": 0, "evidence": "", "evidence_verified": False, "missing": True})
    print(f"{s['slot']}: scored {len(to_score)} candidates in {round(time.time() - t0)} s")

    row = {"slot": s["slot"], "key": s["answer_key"], "difficulty": s["difficulty"],
           "truth_score": scores.get(ti, {}).get("score"),
           "truth_evidence": scores.get(ti, {}).get("evidence", "")}
    for cname, idx in cand.items():
        before = idx.index(ti) + 1 if ti in idx else None
        after_order = sorted(idx, key=lambda i: (-scores[i]["score"], -rrf[cname][i]))
        after = after_order.index(ti) + 1 if ti in idx else None
        row[cname] = {"n_candidates": len(idx), "rank_before": before, "rank_after": after,
                      "n_scored_3": sum(scores[i]["score"] == 3 for i in idx),
                      "top3_after": [library[i]["title"][:90] for i in after_order[:3]]}
    row["missing_scores"] = sum(1 for v in scores.values() if v.get("missing"))
    row["evidence_verified_rate"] = round(np.mean([v["evidence_verified"] for v in scores.values()]), 2)
    rows.append(row)
    saved[s["slot"]] = {library[i]["id"]: scores[i] for i in to_score}

(FOLDER / "rerank_scores.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
with open(FOLDER / "results.jsonl", "a", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "experiment": "phys_rerank", "model": MODEL, "options": OPTS,
                            "batch": BATCH, "top_k": TOP_K, **row}, ensure_ascii=False) + "\n")

# ---------------- summary ----------------
print(f"\nTotal {round((time.time() - t_all) / 60)} min.  Rank of the true reference within the candidate "
      f"list, before (search, RRF) and after (9B scores); '-' = not among the candidates\n")
print(f"{'slot':4s} {'truth score':>11s} | {'WITH EXPERT  n  before  after  #3s':>36s} | "
      f"{'AUTOMATIC  n  before  after  #3s':>34s}")
for r in rows:
    cells = []
    for c in CONDITIONS:
        d = r[c]
        cells.append(f"{d['n_candidates']:4d} {str(d['rank_before'] or '-'):>7s} {str(d['rank_after'] or '-'):>6s} {d['n_scored_3']:4d}")
    print(f"{r['slot']:4s} {str(r['truth_score']):>11s} | {cells[0]:>36s} | {cells[1]:>34s}")
for c in CONDITIONS:
    after = [r[c]["rank_after"] for r in rows if r[c]["rank_after"]]
    before = [r[c]["rank_before"] for r in rows if r[c]["rank_before"]]
    print(f"\n{c}: top 1 before {sum(x == 1 for x in before)}, after {sum(x == 1 for x in after)};  "
          f"top 5 before {sum(x <= 5 for x in before)}, after {sum(x <= 5 for x in after)};  "
          f"top 10 before {sum(x <= 10 for x in before)}, after {sum(x <= 10 for x in after)}  (of {len(rows)})")
print("\nEvidence phrases found verbatim in the abstract:",
      ", ".join(f"{r['slot']} {int(100 * r['evidence_verified_rate'])}%" for r in rows))
print("Missing scores (candidates the 9B skipped):", ", ".join(f"{r['slot']} {r['missing_scores']}" for r in rows))
print("\nTop 3 after reranking (with expert):")
for r in rows:
    print(f"  {r['slot']} (truth: {r['key']}):")
    for t in r["with_expert"]["top3_after"]:
        print(f"     - {t}")
