# Step 7: two follow-ups to the labeled run (P10).
#
# PART A - claim marking (S5 and S8 only, the two failures).
#   Hypothesis: the 9B attached the citation to the wrong claim. Here the statement the
#   reference must support is marked <claim>...</claim> inside the passage, and the prompts
#   say to judge candidates on that statement only. Scoring (batches of 10) and the
#   compare-top-10 step are both redone for these two slots. -> labels_claimfix.csv
#
# PART B - fully automatic condition (all 8 slots, no expert phrases).
#   Candidates = union of the top-50 lists of the context, sentence and 9B queries only.
#   Same method as P10 (no claim marking), reusing the scores in rerank_scores.json.
#   -> labels_automatic.csv, with your earlier labels pre-filled where the same paper
#      was already judged for the same slot.
#
# Put this script in FOLDER, then run:  %run step7_claim_and_auto.py   (about 25 minutes)

import json, re, csv, time, datetime, difflib
from pathlib import Path
import numpy as np
import ollama

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
MODEL, EMB_MODEL, QUERY_PREFIX = "qwen3.5:9b", "nomic-embed-text", "search_query: "
TOP_K, RRF_K, BATCH, N_COMPARE, MAX_ABS_SCORE, MAX_ABS_CMP = 50, 60, 10, 10, 1200, 1500
OPTS_SCORE = {"num_ctx": 16384, "temperature": 0, "num_predict": 3000}
OPTS_CMP = {"num_ctx": 32768, "num_predict": 16000,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
WITH_EXPERT = ["context", "sentence", "expert", "9B"]
AUTOMATIC = ["context", "sentence", "9B"]
CLAIM_SLOTS = ["S5", "S8"]

slots = json.loads((FOLDER / "slots.json").read_text(encoding="utf-8"))
library = [json.loads(l) for l in open(FOLDER / "library.jsonl", encoding="utf-8")]
E = np.load(FOLDER / "library_emb.npy")
dense = json.loads((FOLDER / "dense_candidates.json").read_text(encoding="utf-8"))
rer = json.loads((FOLDER / "rerank_scores.json").read_text(encoding="utf-8"))

# earlier labels: (slot, title) -> Y/N
old_labels = {}
lab_file = FOLDER / "labels.csv"
if lab_file.exists():
    for r in csv.DictReader(open(lab_file, encoding="utf-8-sig")):
        if r.get("acceptable_Y_or_N", "").strip():
            old_labels[(r["slot"], r["title"])] = r["acceptable_Y_or_N"].strip().upper()


# ---------------- helpers ----------------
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


def candidates(slot, qnames):
    R = {q: ranks_for(dense[slot["slot"]][q]["query"]) for q in qnames if q in dense[slot["slot"]]}
    idx = sorted(set().union(*[set(np.where(R[q] <= TOP_K)[0]) for q in R]))
    fused = {i: sum(1.0 / (RRF_K + R[q][i]) for q in R) for i in idx}
    return idx, fused


def mark_claim(context):
    """Wrap the statement the citation supports in <claim>...</claim>.
    [CITE] right after a sentence end -> the whole preceding sentence.
    [CITE] inside a sentence -> the clause back to the previous comma, semicolon or sentence start."""
    pre, post = context.split("[CITE]", 1)
    pre_s = pre.rstrip()
    if re.search(r"[.?!]$", pre_s):
        start = max(pre_s[:-1].rfind(". "), pre_s[:-1].rfind("? "), pre_s[:-1].rfind("! "))
        start = start + 2 if start >= 0 else 0
    else:
        body = pre_s.rstrip(",;")
        start = max(body.rfind(","), body.rfind(";"), body.rfind(". "))
        start = start + 1 if start >= 0 else 0
    claim = pre_s[start:].strip()
    return pre_s[:start] + " <claim>" + claim + "</claim> [CITE]" + post


def listing(papers, max_abs):
    return "\n\n".join(
        f"[{n}] {p['title']} ({p['year']})\n"
        f"{(p['abstract'][:max_abs] + ('...' if len(p['abstract']) > max_abs else '')) if p['abstract'] else '(no abstract available)'}"
        for n, p in enumerate(papers, 1))


CLAIM_NOTE = ("The reference at [CITE] supports ONLY the statement marked <claim>...</claim>. Judge the "
              "candidates on that statement alone; the rest of the passage is context, and nearby "
              "statements are supported by other references.\n\n")

SCHEMA = {"type": "object", "properties": {"scores": {"type": "array", "items": {
    "type": "object",
    "properties": {"n": {"type": "integer"}, "score": {"type": "integer", "enum": [0, 1, 2, 3]},
                   "evidence": {"type": "string"}},
    "required": ["n", "score", "evidence"]}}}, "required": ["scores"]}


def score_batch(context, papers, claim_mode):
    prompt = (
        "Below is a passage from a condensed-matter physics paper. The marker [CITE] shows where a "
        "reference has been removed. After it are candidate papers (title and abstract).\n\n"
        + (CLAIM_NOTE if claim_mode else "")
        + f"<passage>\n{context}\n</passage>\n\n<candidates>\n{listing(papers, MAX_ABS_SCORE)}\n</candidates>\n\n"
        "Score EVERY candidate for how well it fits as the reference at [CITE]:\n"
        "3 = it directly supports the specific statement at [CITE]\n"
        "2 = closely related; a reasonable citation there\n"
        "1 = same field, but not what the statement needs\n"
        "0 = unrelated\n"
        "For each, give its number n, the score, and as evidence a short phrase copied exactly from "
        "its title or abstract that the score rests on.")
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}],
                    options=OPTS_SCORE, think=False, format=SCHEMA)
    out = {}
    for item in json.loads(r["message"]["content"]).get("scores", []):
        n = item.get("n")
        if isinstance(n, int) and 1 <= n <= len(papers):
            out[n - 1] = item.get("score", 0)
    return out


def compare(context, papers, claim_mode):
    prompt = (
        "Below is a passage from a condensed-matter physics paper. The marker [CITE] shows where a "
        "reference has been removed. After it are candidate papers.\n\n"
        + (CLAIM_NOTE if claim_mode else "")
        + f"<passage>\n{context}\n</passage>\n\n<candidates>\n{listing(papers, MAX_ABS_CMP)}\n</candidates>\n\n"
        "Compare the candidates with each other and choose the three that would best serve as the "
        "reference at [CITE], best first. Prefer the paper that supports the specific statement at "
        "[CITE] over papers that are merely on the same topic.\n"
        "Answer in exactly this form, nothing else:\n"
        "1. [n] reason in one sentence\n2. [n] reason in one sentence\n3. [n] reason in one sentence")
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}], options=OPTS_CMP, think=True)
    text = r["message"]["content"]
    picks = [(int(m.group(1)), m.group(2).strip())
             for m in re.finditer(r"^\s*\d\.\s*\[(\d+)\]\s*(.*)$", text, re.M)]
    return [(n, w) for n, w in picks if 1 <= n <= len(papers)][:3], text, r.get("done_reason")


def write_sheet(path, sheet):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet[0].keys()))
        w.writeheader(); w.writerows(sheet)


def sheet_rows(s, pick_papers, passage):
    rows = []
    for k, (p, why) in enumerate(pick_papers, 1):
        prev = old_labels.get((s["slot"], p["title"]), "")
        rows.append({"slot": s["slot"], "pick": k, "is_original": "Y" if is_original(p, s) else "",
                     "acceptable_Y_or_N": "Y" if is_original(p, s) else prev,
                     "already_labeled": "yes" if prev else "",
                     "title": p["title"], "year": p["year"],
                     "link": f"https://arxiv.org/abs/{p['arxiv']}" if p["arxiv"] else
                             (f"https://doi.org/{p['doi']}" if p["doi"] else p["id"]),
                     "9B_reason": why, "passage": passage})
    return rows


log = []

# ---------------- PART A: claim marking for S5 and S8 ----------------
print("PART A: claim marking (S5, S8)")
sheetA = []
for s in [x for x in slots if x["slot"] in CLAIM_SLOTS]:
    marked = mark_claim(s["context"])
    claim = re.search(r"<claim>(.*?)</claim>", marked).group(1)
    print(f"\n{s['slot']} claim: {claim}")
    idx, fused = candidates(s, WITH_EXPERT)
    order = sorted(idx, key=lambda i: -fused[i])
    scores, t0 = {}, time.time()
    for b in range(0, len(order), BATCH):
        chunk = order[b:b + BATCH]
        try:
            res = score_batch(marked, [library[i] for i in chunk], claim_mode=True)
        except Exception as e:
            print(f"  batch {b // BATCH + 1}: {str(e)[:80]}"); res = {}
        for k, i in enumerate(chunk):
            scores[i] = res.get(k, 0)
    after = sorted(idx, key=lambda i: (-scores[i], -fused[i]))
    truth = next((k + 1 for k, i in enumerate(after) if is_original(library[i], s)), None)
    top = [library[i] for i in after[:N_COMPARE]]
    picks, raw, dr = compare(marked, top, claim_mode=True)
    pick_papers = [(top[n - 1], w) for n, w in picks]
    in_picks = next((k + 1 for k, (p, _) in enumerate(pick_papers) if is_original(p, s)), None)
    print(f"  rescored {len(idx)} candidates in {round(time.time() - t0)} s; original rank after "
          f"rescoring: {truth or '-'} (was {'21' if s['slot'] == 'S5' else '-'}); in 9B's top 3: {in_picks or '-'}")
    for k, (p, w) in enumerate(pick_papers, 1):
        print(f"   {k}. {p['title'][:100]}")
    sheetA += sheet_rows(s, pick_papers, marked)
    log.append({"part": "A_claim", "slot": s["slot"], "claim": claim, "original_rank_after_rescoring": truth,
                "original_in_picks": in_picks, "picks": [p["title"] for p, _ in pick_papers], "done_reason": dr})
if sheetA:
    write_sheet(FOLDER / "labels_claimfix.csv", sheetA)

# ---------------- PART B: fully automatic condition ----------------
print("\nPART B: automatic condition (no expert phrases), all 8 slots")
sheetB, hitsB = [], 0
for s in slots:
    idx, fused = candidates(s, AUTOMATIC)
    sc = rer.get(s["slot"], {})
    score = lambda i: sc.get(library[i]["id"], {}).get("score", 0)
    after = sorted(idx, key=lambda i: (-score(i), -fused[i]))
    top = [library[i] for i in after[:N_COMPARE]]
    in_top10 = next((k + 1 for k, p in enumerate(top) if is_original(p, s)), None)
    picks, raw, dr = compare(s["context"], top, claim_mode=False)
    pick_papers = [(top[n - 1], w) for n, w in picks]
    in_picks = next((k + 1 for k, (p, _) in enumerate(pick_papers) if is_original(p, s)), None)
    hitsB += bool(in_picks)
    pre = sum(1 for p, _ in pick_papers if (s["slot"], p["title"]) in old_labels)
    print(f"{s['slot']}: original in top 10 at {in_top10 or '-'}, in 9B's top 3 at {in_picks or '-'}; "
          f"{pre}/3 picks already labeled")
    sheetB += sheet_rows(s, pick_papers, s["context"])
    log.append({"part": "B_automatic", "slot": s["slot"], "original_in_top10": in_top10,
                "original_in_picks": in_picks, "picks": [p["title"] for p, _ in pick_papers], "done_reason": dr})
write_sheet(FOLDER / "labels_automatic.csv", sheetB)

with open(FOLDER / "results.jsonl", "a", encoding="utf-8") as f:
    for rec in log:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "experiment": "phys_step7", "model": MODEL, **rec}, ensure_ascii=False) + "\n")

todo_A = sum(1 for r in sheetA if not r["acceptable_Y_or_N"])
todo_B = sum(1 for r in sheetB if not r["acceptable_Y_or_N"])
print(f"\nAutomatic: original in the 9B's top 3 for {hitsB}/8")
print(f"labels_claimfix.csv: {len(sheetA)} picks, {todo_A} to label")
print(f"labels_automatic.csv: {len(sheetB)} picks, {todo_B} to label (the rest pre-filled from labels.csv)")
