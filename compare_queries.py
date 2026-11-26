# Step 3: expert queries vs 9B queries, in the same format and the same search.
#   EXPERT : the user's key phrases per slot (separated by ';')
#   9B     : the 9B writes 2-3 key phrases per slot, told to describe the CITED paper
#            (which may concern a different material or a broader topic), not this paper
# Each phrase list is searched on OpenAlex four ways:
#   fields : 'all'  = OpenAlex default search (title, abstract and full text)
#            'ta'   = title and abstract only
#   logic  : 'AND'  = every phrase required;  'OR' = any phrase, ranked by relevance
# Fe(Te,Se) is expanded to its common spellings. Date cutoff and self-exclusion as before.
#
# Put this script in FOLDER (next to slots.json), then run:  %run compare_queries.py

import json, re, time, datetime, difflib, socket, urllib.request, urllib.parse, urllib.error
from pathlib import Path
import ollama

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
MODEL = "qwen3.5:9b"
CUTOFF = "2026-05-31"
SELF_ARXIV = "2606.21507"
SELF_TITLE = "nontrivial boundary-mediated superconducting transport"
TOP_N = 50
OPTS = {"num_ctx": 8192, "temperature": 0}

EXPERT = {
    "S1": "Dirac surface states; perfect Andreev reflection; Klein paradox",
    "S2": "Fe(Te,Se); muon spin rotation; Kerr effect",
    "S3": "Fe(Te,Se); surface oxidation; Dirac surface states",
    "S4": "Fe(Te,Se); topological superconductivity; surface states",
    "S5": "Fulde-Ferrell-Larkin-Ovchinnikov (FFLO) states; finite-momentum pairing; topological superconductivity",
    "S6": "Fe(Te,Se); superconducting coherence length",
    "S7": "Andreev reflection; superconductivity; review article",
    "S8": "topological superconductivity; boundary states; transport measurement",
}

slots = json.loads((FOLDER / "slots.json").read_text(encoding="utf-8"))


# ---------------- helpers ----------------
def norm(t):
    t = re.sub(r"<[^>]+>", "", t or "")              # OpenAlex titles can carry <sub>...</sub> tags
    return re.sub(r"[^a-z0-9]", "", t.lower())


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


def get(url, tries=4):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "citation-recovery-study"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(6 * (k + 1)); continue
            raise
        except (urllib.error.URLError, socket.timeout, TimeoutError):
            time.sleep(5 * (k + 1)); continue
    raise RuntimeError("no response after retries")


FETESE = '(FeTeSe OR FeSeTe OR "iron chalcogenide" OR "FeTe0.55Se0.45" OR "FeSe0.45Te0.55")'


def to_boolean(phrases, logic):
    parts = []
    for p in phrases:
        p = p.strip()
        if not p:
            continue
        if re.fullmatch(r"Fe\s*\(\s*Te\s*,\s*Se\s*\)|Fe\(Se,Te\)|FeTeSe|FeSeTe", p, re.I):
            parts.append(FETESE)
        else:
            p = re.sub(r"\s*\([^)]*\)", "", p).replace("--", "-").replace('"', "")
            parts.append(f'"{p}"')
    return f" {logic} ".join(parts)


def search_openalex(query, fields):
    if fields == "ta":
        url = ("https://api.openalex.org/works?filter=title_and_abstract.search:" + urllib.parse.quote(query)
               + f",to_publication_date:{CUTOFF}&per-page={TOP_N}")
    else:
        url = ("https://api.openalex.org/works?search=" + urllib.parse.quote(query)
               + f"&filter=to_publication_date:{CUTOFF}&per-page={TOP_N}")
    out = []
    for w in (get(url) or {}).get("results", []):
        title = w.get("title") or ""
        locs = " ".join(l.get("landing_page_url") or "" for l in (w.get("locations") or []))
        if SELF_ARXIV in locs or norm(SELF_TITLE) in norm(title):
            continue
        inv = w.get("abstract_inverted_index") or {}
        abstract = " ".join(x for _, x in sorted((i, x) for x, idx in inv.items() for i in idx))
        arx = re.search(r"arxiv\.org/(?:abs|pdf)/([\w./-]+?)(?:v\d+)?(?:\.pdf)?(?:\s|$)", locs + " ")
        out.append({"title": title, "year": w.get("publication_year"),
                    "doi": (w.get("doi") or "").replace("https://doi.org/", "").lower(),
                    "arxiv": arx.group(1) if arx else "", "abstract": abstract})
    return out


def rank_of_truth(results, slot):
    t, ref = slot["online"], slot["reference"]
    for i, r in enumerate(results, 1):
        if t.get("arxiv") and r["arxiv"] == t["arxiv"]:
            return i
        if t.get("doi") and r["doi"] and r["doi"] == t["doi"].lower():
            return i
        if sim(r["title"], ref["title"]) >= 0.90:
            return i
    return None


def model_phrases(context):
    prompt = ("Below is a passage from a condensed-matter physics paper. The marker [CITE] shows where "
              "a reference has been removed.\n\n"
              f"<passage>\n{context}\n</passage>\n\n"
              "Write 2 or 3 key phrases that the TITLE or ABSTRACT of the cited paper would contain, "
              "separated by semicolons. The cited paper may be about a different material, an earlier "
              "experiment, a theory, or a broader topic than this passage: describe the cited work "
              "itself, not this paper's own findings. Output only the phrases, nothing else.")
    r = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}], options=OPTS, think=False)
    return " ".join(r["message"]["content"].strip().strip('"').split())


# ---------------- run ----------------
rows = []
for s in slots:
    sets = {"expert": EXPERT[s["slot"]], "9B": model_phrases(s["context"])}
    row = {"slot": s["slot"], "key": s["answer_key"], "difficulty": s["difficulty"], "phrases": sets}
    for who, text in sets.items():
        phrases = [p for p in text.split(";") if p.strip()]
        for logic in ("AND", "OR"):
            q = to_boolean(phrases, logic)
            for fields in ("all", "ta"):
                try:
                    res = search_openalex(q, fields)
                    row[f"{who}/{fields}/{logic}"] = (rank_of_truth(res, s), len(res))
                except Exception as e:
                    row[f"{who}/{fields}/{logic}"] = ("err", 0)
                    print(f"  {s['slot']} {who}/{fields}/{logic}: {str(e)[:80]}")
                time.sleep(1)
    rows.append(row)
    print(f"{s['slot']}: 9B phrases = {sets['9B']}")

with open(FOLDER / "results.jsonl", "a", encoding="utf-8") as f:
    for row in rows:
        f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"),
                            "experiment": "phys_expert_vs_9B_queries", "cutoff": CUTOFF,
                            "top_n": TOP_N, "options": OPTS, **row}, ensure_ascii=False) + "\n")

# ---------------- summary ----------------
cols = [f"{w}/{f}/{l}" for w in ("expert", "9B") for f in ("all", "ta") for l in ("AND", "OR")]
print(f"\nRank of the true reference among the top {TOP_N} (number of results); '-' = not found")
print("fields: all = title+abstract+full text, ta = title+abstract only\n")
print(f"{'slot':4s} " + " ".join(f"{c:>16s}" for c in cols))
for r in rows:
    cells = []
    for c in cols:
        rank, n = r[c]
        cells.append(f"{rank if rank else '-'} ({n})")
    print(f"{r['slot']:4s} " + " ".join(f"{x:>16s}" for x in cells))
print()
for c in cols:
    ranks = [r[c][0] for r in rows if isinstance(r[c][0], int)]
    print(f"{c:16s}: found {len(ranks)}/8, in top 10: {sum(x <= 10 for x in ranks)}/8")
