# Step 2b: diagnosis of the retrieval test. No model calls; reuses the queries saved in
# retrieval_candidates.json. Three changes are tested, each against the same eight slots:
#   CONTROL : the true reference's own title as the query (should rank 1 if search + matching work)
#   OR      : the same model / sentence queries, with words joined by OR (ranked by relevance)
#             instead of all words being required, and chemical-formula tokens removed
# The original step-2 header follows for reference.
#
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
ATOM = {"a": "http://www.w3.org/2005/Atom"}
STOP = {"the", "and", "for", "with", "from", "that", "this", "into", "via", "are", "was", "were",
        "its", "their", "which", "such", "has", "have", "not", "but", "can", "our", "these"}

FORMULA = re.compile(r"\w*\d\w*|\w*\(.*?\)\w*|FeTeSe|FeSeTe", re.I)


def clean_words(query):
    q = FORMULA.sub(" ", query)
    return [w for w in re.findall(r"[A-Za-z][A-Za-z-]{2,}", q) if w.lower() not in STOP]


def search_openalex(query, mode="all"):
    if mode == "or":
        query = " OR ".join(clean_words(query))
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




def search_arxiv(query, mode="all"):
    words = [w for w in re.findall(r"[A-Za-z0-9]{3,}", query) if w.lower() not in STOP][:8]
    if mode == "or":
        words = clean_words(query)[:12]
    joiner = "+OR+" if mode == "or" else "+AND+"
    date = f"submittedDate:[190001010000+TO+{CUTOFF.replace('-', '')}2359]"
    # all words required first; if that finds nothing, require only the first four
    for n in (len(words), 4):
        q = joiner.join("all:" + urllib.parse.quote(w) for w in words[:n])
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


# ---------------- run the diagnosis ----------------
saved = json.loads((FOLDER / "retrieval_candidates.json").read_text(encoding="utf-8"))
variants = [("control/title", None, "all"),
            ("model-OR", "model", "or"),
            ("sentence-OR", "sentence", "or")]
rows = []
for s in slots:
    row = {"slot": s["slot"], "key": s["answer_key"], "difficulty": s["difficulty"]}
    for vname, qsrc, mode in variants:
        q = s["reference"]["title"] if qsrc is None else saved[s["slot"]][f"{qsrc}/openalex"]["query"]
        for engine, fn in (("openalex", search_openalex), ("arxiv", search_arxiv)):
            try:
                res = fn(q, mode)
                row[f"{vname}/{engine}"] = (rank_of_truth(res, s), len(res))
            except Exception as e:
                row[f"{vname}/{engine}"] = ("err", 0)
            time.sleep(1)
    rows.append(row)
    print(f"{s['slot']} done")

with open(FOLDER / "results.jsonl", "a", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "experiment": "phys_retrieval_diagnosis", "cutoff": CUTOFF,
                            **{k: v for k, v in row.items()}}, ensure_ascii=False) + "\n")

cols = [f"{v}/{e}" for v, _, _ in variants for e in ("openalex", "arxiv")]
print(f"\nRank of the true reference (number of results returned), top {TOP_N}; '-' = not found\n")
print(f"{'slot':4s} " + " ".join(f"{c:>20s}" for c in cols))
for r in rows:
    print(f"{r['slot']:4s} " + " ".join(f"{(str(r[c][0]) if r[c][0] else '-') + ' (' + str(r[c][1]) + ')':>20s}" for c in cols))
for c in cols:
    ranks = [r[c][0] for r in rows if isinstance(r[c][0], int)]
    print(f"{c:22s}: found {len(ranks)}/8, in top 10: {sum(x <= 10 for x in ranks)}/8")
