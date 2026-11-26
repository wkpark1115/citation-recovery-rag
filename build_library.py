# Step 4a: build the subject library for semantic search.
# Broad searches on the paper's FIELD topics (not on any reference's title) collect abstracts
# published between 1960 and the cutoff. The library is saved for embedding in the next step.
# At the end it reports which of the eight true references made it into the library:
# that is the ceiling for any search over this library.
#
# Edit TOPICS freely: they should describe the field, never a specific cited paper.
# Put this script in FOLDER (next to slots.json), then run:  %run build_library.py
# Output (in FOLDER): library.jsonl  (one paper per line)

import json, re, os, time, difflib, socket, urllib.request, urllib.parse, urllib.error
from pathlib import Path

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
FROM_DATE, TO_DATE = "1960-01-01", "2026-05-31"
SELF_ARXIV = "2606.21507"
SELF_TITLE = "nontrivial boundary-mediated superconducting transport"
PER_TOPIC = 400            # results kept per topic (2 pages of 200, ranked by relevance)

TOPICS = [
    "Andreev reflection",
    "point-contact spectroscopy superconductor",
    "crossed Andreev reflection nonlocal transport",
    "topological superconductivity",
    "Majorana zero modes",
    "chiral superconductor edge states",
    "Weyl superconductor",
    "Dirac surface states superconductivity",
    "iron chalcogenide superconductor",
    "FeTeSe OR FeSeTe",
    "time-reversal symmetry breaking superconductivity",
    "muon spin rotation superconductor",
    "polar Kerr effect superconductor",
    "Fulde-Ferrell-Larkin-Ovchinnikov finite-momentum pairing",
    "superconducting diode effect",
    "superconducting spintronics",
    "quantum Hall superconductor proximity",
    "upper critical field coherence length iron-based superconductor",
    "van der Waals tunneling spectroscopy superconductor",
    "zero-bias conductance peak",
]

slots = json.loads((FOLDER / "slots.json").read_text(encoding="utf-8"))

# OpenAlex API key (free, from https://help.openalex.org/api/authentication/).
# Put it in a file named openalex_key.txt in FOLDER (just the key, one line), or in the
# environment variable OPENALEX_API_KEY. It is never printed or written anywhere else.
KEY_FILE = FOLDER / "openalex_key.txt"
API_KEY = os.environ.get("OPENALEX_API_KEY") or (KEY_FILE.read_text().strip() if KEY_FILE.exists() else "")
print("OpenAlex API key:", "found" if API_KEY else "NOT found (using the shared free budget)")


def norm(t):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"<[^>]+>", "", t or "").lower())


class BudgetExhausted(Exception):
    pass


def get(url, tries=6):
    headers = {"User-Agent": "citation-recovery-study"}
    if API_KEY:
        headers["Authorization"] = f"Bearer {API_KEY}"
    last = ""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            try:
                msg = json.loads(body).get("message", body)
            except Exception:
                msg = body
            if e.code == 429 and "budget" in msg.lower():
                raise BudgetExhausted(msg[:300])       # retrying will not help until the reset
            if e.code in (429, 503):
                last = f"HTTP {e.code}: {msg[:120]}"
                time.sleep(10 * (k + 1)); continue
            raise RuntimeError(f"HTTP {e.code}: {msg[:200]}")
        except (urllib.error.URLError, socket.timeout, TimeoutError) as e:
            last = f"network: {e!r}"[:120]
            time.sleep(10 * (k + 1)); continue
    raise RuntimeError(f"no response after retries ({last})")


def fetch_topic(topic):
    out = []
    for page in (1, 2):
        url = ("https://api.openalex.org/works?search=" + urllib.parse.quote(topic)
               + f"&filter=from_publication_date:{FROM_DATE},to_publication_date:{TO_DATE}"
               + f"&per-page=200&page={page}")
        data = get(url) or {}
        out += data.get("results", [])
        time.sleep(2)                        # gentle pacing: OpenAlex throttled bursts before
        if len(data.get("results", [])) < 200:
            break
    return out[:PER_TOPIC]


library, n_raw = {}, 0
for i, topic in enumerate(TOPICS, 1):
    try:
        works = fetch_topic(topic)
    except BudgetExhausted as e:
        print(f"[{i:2d}/{len(TOPICS)}] STOPPED: OpenAlex budget used up.\n  {e}")
        break
    except Exception as e:
        print(f"[{i:2d}/{len(TOPICS)}] {topic}: FAILED ({str(e)[:60]})"); continue
    new = 0
    for w in works:
        n_raw += 1
        wid = w.get("id")
        title = w.get("title") or ""
        locs = " ".join(l.get("landing_page_url") or "" for l in (w.get("locations") or []))
        if not wid or not title or SELF_ARXIV in locs or norm(SELF_TITLE) in norm(title):
            continue
        if wid in library:
            library[wid]["topics"].append(topic); continue
        inv = w.get("abstract_inverted_index") or {}
        abstract = " ".join(x for _, x in sorted((j, x) for x, idx in inv.items() for j in idx))
        arx = re.search(r"arxiv\.org/(?:abs|pdf)/([\w./-]+?)(?:v\d+)?(?:\.pdf)?(?:\s|$)", locs + " ")
        library[wid] = {"id": wid, "title": re.sub(r"<[^>]+>", "", title), "year": w.get("publication_year"),
                        "doi": (w.get("doi") or "").replace("https://doi.org/", "").lower(),
                        "arxiv": arx.group(1) if arx else "", "abstract": abstract,
                        "topics": [topic]}
        new += 1
    print(f"[{i:2d}/{len(TOPICS)}] {topic}: {len(works)} results, {new} new, library = {len(library)}")

with open(FOLDER / "library.jsonl", "w", encoding="utf-8") as f:
    for rec in library.values():
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

with_abs = sum(1 for r in library.values() if r["abstract"])
print(f"\nlibrary.jsonl: {len(library)} papers ({with_abs} with abstracts) from {n_raw} search results")

# ---------------- which true references are in the library? ----------------
print("\nTrue references present in the library (the ceiling for search over it):")
found = 0
for s in slots:
    t, ref = s["online"], s["reference"]
    hit = None
    for r in library.values():
        if (t.get("arxiv") and r["arxiv"] == t["arxiv"]) or \
           (t.get("doi") and r["doi"] and r["doi"] == t["doi"].lower()) or \
           difflib.SequenceMatcher(None, norm(r["title"]), norm(ref["title"])).ratio() >= 0.90:
            hit = r; break
    found += bool(hit)
    print(f"  {s['slot']} {s['answer_key']:24s} "
          + (f"YES  via topics: {', '.join(hit['topics'])}" if hit else "no"))
print(f"\n{found}/8 true references are in the library.")
