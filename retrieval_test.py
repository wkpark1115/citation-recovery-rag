# Step 2: can a search find the right paper at all?
# For each of the eight slots in slots.json:
#   1. two queries are made:
#        - MODEL: the 9B reads the context and writes a search query
#        - SENTENCE: the citing sentence itself, cleaned (no model; the baseline)
#   2. each query is run on OpenAlex and on arXiv, keeping only papers published before the
#      paper's arXiv posting (cutoff below) and excluding the paper itself,
#   3. code records the rank of the true reference in each result list (top 25 kept).
# Candidates are saved for the next step (the 9B choosing among them).
#
# Put this script in FOLDER (next to slots.json), then run:  %run retrieval_test.py
# Outputs (in FOLDER): retrieval_candidates.json, and records appended to results.jsonl

import json, re, time, datetime, difflib, socket, urllib.request, urllib.parse, urllib.error
import xml.etree.ElementTree as ET
from pathlib import Path
import ollama

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
MODEL = "qwen3.5:9b"
CUTOFF = "2026-05-31"                 # the paper was posted on arXiv in June 2026 (2606.21507)
SELF_ARXIV = "2606.21507"
SELF_TITLE = "nontrivial boundary-mediated superconducting transport"
TOP_N = 25
OPTS = {"num_ctx": 8192, "temperature": 0}

slots = json.loads((FOLDER / "slots.json").read_text(encoding="utf-8"))


# ---------------- helpers ----------------
def norm(t):
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def get(url, as_json=True, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "citation-recovery-study"})
            with urllib.request.urlopen(req, timeout=40) as r:
                data = r.read()
            return json.loads(data.decode()) if as_json else data
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(6 * (k + 1)); continue
            raise
        except (urllib.error.URLError, socket.timeout, TimeoutError):
            time.sleep(5 * (k + 1)); continue
    raise RuntimeError("no response after retries")


def is_self(title, arxiv_id=""):
    return SELF_ARXIV in (arxiv_id or "") or norm(SELF_TITLE) in norm(title)


# ---------------- search back-ends ----------------
def search_openalex(query):
    url = ("https://api.openalex.org/works?search=" + urllib.parse.quote(query)
           + f"&filter=to_publication_date:{CUTOFF}&per-page={TOP_N}")
    out = []
    for w in (get(url) or {}).get("results", []):
        inv = w.get("abstract_inverted_index") or {}
        abstract = " ".join(word for _, word in sorted((i, word) for word, idx in inv.items() for i in idx))
        arx = ""
        for loc in w.get("locations") or []:
            m = re.search(r"arxiv\.org/(?:abs|pdf)/([\w./-]+?)(?:v\d+)?(?:\.pdf)?$", loc.get("landing_page_url") or "")
            if m:
                arx = m.group(1); break
        title = w.get("title") or ""
        if is_self(title, arx):
            continue
        out.append({"source": "openalex", "title": title, "year": w.get("publication_year"),
                    "doi": (w.get("doi") or "").replace("https://doi.org/", "").lower(),
                    "arxiv": arx, "abstract": abstract})
    return out


ATOM = {"a": "http://www.w3.org/2005/Atom"}
STOP = {"the", "and", "for", "with", "from", "that", "this", "into", "via", "are", "was", "were",
        "its", "their", "which", "such", "has", "have", "not", "but", "can", "our", "these"}


def search_arxiv(query):
    words = [w for w in re.findall(r"[A-Za-z0-9]{3,}", query) if w.lower() not in STOP][:8]
    date = f"submittedDate:[190001010000+TO+{CUTOFF.replace('-', '')}2359]"
    # all words required first; if that finds nothing, require only the first four
    for n in (len(words), 4):
        q = "+AND+".join("all:" + urllib.parse.quote(w) for w in words[:n])
        root = ET.fromstring(get(f"http://export.arxiv.org/api/query?search_query=({q})+AND+{date}"
                                 f"&sortBy=relevance&max_results={TOP_N}", as_json=False))
        entries = root.findall("a:entry", ATOM)
        time.sleep(3)                                  # arXiv asks for 3 s between calls
        if entries:
            break
    out = []
    for e in entries:
        title = " ".join(e.find("a:title", ATOM).text.split())
        aid = re.sub(r"v\d+$", "", e.find("a:id", ATOM).text.rsplit("/abs/", 1)[-1])
        if is_self(title, aid):
            continue
        out.append({"source": "arxiv", "title": title, "year": int(e.find("a:published", ATOM).text[:4]),
                    "doi": "", "arxiv": aid, "abstract": " ".join(e.find("a:summary", ATOM).text.split())})
    return out


def rank_of_truth(results, slot):
    """1-based rank of the true reference in a result list, or None."""
    t = slot["online"]; ref = slot["reference"]
    for i, r in enumerate(results, 1):
        if t.get("arxiv") and r["arxiv"] and r["arxiv"] == t["arxiv"]:
            return i
        if t.get("doi") and r["doi"] and r["doi"] == t["doi"].lower():
            return i
        if sim(r["title"], ref["title"]) >= 0.90:
            return i
    return None


# ---------------- queries ----------------
def model_query(context):
    prompt = ("Below is a passage from a condensed-matter physics paper. The marker [CITE] shows where "
              "a reference has been removed.\n\n"
              f"<passage>\n{context}\n</passage>\n\n"
              "Write one search query (5 to 12 words) for finding the paper that belongs at [CITE] in a "
              "scientific literature database. Use the technical terms that paper's title or abstract "
              "would contain. Output only the query, nothing else.")
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}], options=OPTS, think=False)
    return " ".join(r["message"]["content"].strip().strip('"').split())


def sentence_query(context):
    """Baseline without the model: the sentence containing [CITE], LaTeX removed."""
    sent = next((s for s in re.split(r"(?<=[.?!])\s+", context) if "[CITE]" in s), context)
    sent = re.sub(r"\[CITE\]|\$[^$]*\$|[\\{}_^]", " ", sent)
    return " ".join(sent.split())[:300]


# ---------------- run ----------------
results, candidates = [], {}
for s in slots:
    row = {"slot": s["slot"], "key": s["answer_key"], "type": s["type"], "difficulty": s["difficulty"]}
    queries = {"model": model_query(s["context"]), "sentence": sentence_query(s["context"])}
    candidates[s["slot"]] = {}
    for qname, q in queries.items():
        for engine, fn in (("openalex", search_openalex), ("arxiv", search_arxiv)):
            try:
                res = fn(q)
                row[f"{qname}/{engine}"] = rank_of_truth(res, s)
            except Exception as e:
                res = []
                row[f"{qname}/{engine}"] = f"error: {str(e)[:40]}"
            candidates[s["slot"]][f"{qname}/{engine}"] = {"query": q, "results": res}
            time.sleep(1)
    row["queries"] = queries
    results.append(row)
    print(f"{s['slot']} done: model query = {queries['model']!r}")

(FOLDER / "retrieval_candidates.json").write_text(json.dumps(candidates, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
with open(FOLDER / "results.jsonl", "a", encoding="utf-8") as f:
    for row in results:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "experiment": "phys_retrieval_test", "cutoff": CUTOFF, "top_n": TOP_N,
                            "options": OPTS, **row}, ensure_ascii=False) + "\n")

# ---------------- summary ----------------
cols = ["model/openalex", "model/arxiv", "sentence/openalex", "sentence/arxiv"]
print(f"\nRank of the true reference among the top {TOP_N} ('-' = not found)\n")
print(f"{'slot':4s} {'answer key':24s} {'difficulty':14s} " + " ".join(f"{c:>18s}" for c in cols))
for r in results:
    cells = [r[c] if isinstance(r[c], int) else ("-" if r[c] is None else "err") for c in cols]
    print(f"{r['slot']:4s} {r['key']:24s} {r['difficulty']:14s} " + " ".join(f"{str(c):>18s}" for c in cells))
for c in cols:
    ranks = [r[c] for r in results if isinstance(r[c], int)]
    print(f"{c:18s}: found {len(ranks)}/{len(results)}, in top 10: {sum(x <= 10 for x in ranks)}/{len(results)}")
print("\nQueries written by the 9B:")
for r in results:
    print(f"  {r['slot']}: {r['queries']['model']}")
