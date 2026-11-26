# Step 6: compare the top candidates against each other, then make a sheet for expert labels.
# For each of the 8 slots (S7 included: its picks can still be judged acceptable or not):
#   1. take the top 10 after reranking (condition WITH EXPERT; rebuilt from rerank_scores.json)
#   2. the 9B, with thinking on, reads the passage and all 10 abstracts TOGETHER and names the
#      three best citations for [CITE], in order, each with a one-sentence reason
#   3. writes labels.csv: one row per pick, with an empty column for your judgment
#      (acceptable as the citation here? Y / N)
# Reported now: is the ORIGINAL reference among the 9B's top 3 (strict measure).
# After you fill labels.csv: count the Y labels per slot for the acceptance rate.
#
# Put this script in FOLDER, then run:  %run compare_and_label.py   (about 10-15 minutes)

import json, re, csv, time, datetime, difflib
from pathlib import Path
import numpy as np
import ollama

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
MODEL, EMB_MODEL, QUERY_PREFIX = "qwen3.5:9b", "nomic-embed-text", "search_query: "
TOP_K, RRF_K, N_COMPARE, MAX_ABS = 50, 60, 10, 1500
QUERIES = ["context", "sentence", "expert", "9B"]          # the WITH EXPERT condition
OPTS = {"num_ctx": 32768, "num_predict": 16000,
        "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}

slots = json.loads((FOLDER / "slots.json").read_text(encoding="utf-8"))
library = [json.loads(l) for l in open(FOLDER / "library.jsonl", encoding="utf-8")]
by_id = {p["id"]: i for i, p in enumerate(library)}
E = np.load(FOLDER / "library_emb.npy")
dense = json.loads((FOLDER / "dense_candidates.json").read_text(encoding="utf-8"))
rer = json.loads((FOLDER / "rerank_scores.json").read_text(encoding="utf-8"))


def norm(t):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"<[^>]+>", "", t or "").lower())


def is_original(p, slot):
    t, ref = slot["online"], slot["reference"]
    return bool((t.get("arxiv") and p["arxiv"] == t["arxiv"]) or
                (t.get("doi") and p["doi"] and p["doi"] == t["doi"].lower()) or
                difflib.SequenceMatcher(None, norm(p["title"]), norm(ref["title"])).ratio() >= 0.90)


def ranks_for(q):
    v = np.array(ollama.embed(model=EMB_MODEL, input=[QUERY_PREFIX + q], options={"num_ctx": 2048})["embeddings"][0])
    v /= np.linalg.norm(v)
    order = np.argsort(-(E @ v))
    r = np.empty(len(order), dtype=int)
    r[order] = np.arange(1, len(order) + 1)
    return r


def top_after_rerank(slot):
    R = {q: ranks_for(dense[slot["slot"]][q]["query"]) for q in QUERIES if q in dense[slot["slot"]]}
    idx = sorted(set().union(*[set(np.where(R[q] <= TOP_K)[0]) for q in R]))
    fused = {i: sum(1.0 / (RRF_K + R[q][i]) for q in R) for i in idx}
    sc = rer.get(slot["slot"], {})        # S7 was not reranked (answer not in library): search order only
    score = lambda i: sc.get(library[i]["id"], {}).get("score", 0)
    return sorted(idx, key=lambda i: (-score(i), -fused[i]))[:N_COMPARE]


def compare(context, papers):
    listing = "\n\n".join(
        f"[{n}] {p['title']} ({p['year']})\n"
        f"{(p['abstract'][:MAX_ABS] + ('...' if len(p['abstract']) > MAX_ABS else '')) if p['abstract'] else '(no abstract available)'}"
        for n, p in enumerate(papers, 1))
    prompt = (
        "Below is a passage from a condensed-matter physics paper. The marker [CITE] shows where a "
        "reference has been removed. After it are candidate papers.\n\n"
        f"<passage>\n{context}\n</passage>\n\n<candidates>\n{listing}\n</candidates>\n\n"
        "Compare the candidates with each other and choose the three that would best serve as the "
        "reference at [CITE], best first. Prefer the paper that supports the specific statement at "
        "[CITE] over papers that are merely on the same topic.\n"
        "Answer in exactly this form, nothing else:\n"
        "1. [n] reason in one sentence\n2. [n] reason in one sentence\n3. [n] reason in one sentence")
    t0 = time.time()
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}], options=OPTS, think=True)
    text = r["message"]["content"]
    picks = [(int(m.group(1)), m.group(2).strip())
             for m in re.finditer(r"^\s*\d\.\s*\[(\d+)\]\s*(.*)$", text, re.M)]
    info = {"seconds": round(time.time() - t0), "output_tokens": r.get("eval_count"),
            "done_reason": r.get("done_reason")}
    return [(n, why) for n, why in picks if 1 <= n <= len(papers)][:3], text, info


rows, sheet = [], []
for s in slots:
    top = top_after_rerank(s)
    papers = [library[i] for i in top]
    orig_in_top10 = next((k + 1 for k, p in enumerate(papers) if is_original(p, s)), None)
    picks, raw, info = compare(s["context"], papers)
    pick_papers = [(papers[n - 1], why) for n, why in picks]
    orig_rank = next((k + 1 for k, (p, _) in enumerate(pick_papers) if is_original(p, s)), None)
    rows.append({"slot": s["slot"], "key": s["answer_key"], "original_in_top10": orig_in_top10,
                 "original_in_picks": orig_rank, "n_picks": len(picks), "info": info, "raw": raw,
                 "picks": [{"title": p["title"], "id": p["id"], "why": w} for p, w in pick_papers]})
    for k, (p, why) in enumerate(pick_papers, 1):
        sheet.append({"slot": s["slot"], "pick": k, "is_original": "Y" if is_original(p, s) else "",
                      "acceptable_Y_or_N": "Y" if is_original(p, s) else "",
                      "title": p["title"], "year": p["year"],
                      "link": f"https://arxiv.org/abs/{p['arxiv']}" if p["arxiv"] else
                              (f"https://doi.org/{p['doi']}" if p["doi"] else p["id"]),
                      "9B_reason": why, "passage": s["context"]})
    print(f"{s['slot']}: original in top 10 at {orig_in_top10 or '-'}, in 9B's top 3 at "
          f"{orig_rank or '-'}   ({info['seconds']} s, {info['done_reason']})")

with open(FOLDER / "labels.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(sheet[0].keys()))
    w.writeheader(); w.writerows(sheet)
with open(FOLDER / "results.jsonl", "a", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "experiment": "phys_compare_top10", "model": MODEL, "options": OPTS,
                            **row}, ensure_ascii=False) + "\n")

hit = sum(1 for r in rows if r["original_in_picks"])
reach = sum(1 for r in rows if r["original_in_top10"])
print(f"\nOriginal reference in the 9B's top 3: {hit}/8   (it was in the top 10 for {reach}/8)")
print(f"labels.csv written: {len(sheet)} picks. Rows for the original are pre-filled 'Y'.")
print("Fill the empty 'acceptable_Y_or_N' cells (Excel is fine), save as CSV, and tell me.")
