# Step 1 of the citation-recovery project.
# For eight chosen citations in the paper (main.tex + Reference.bib):
#   - pull the citing sentence and the sentence before it, with ALL citation keys removed
#     (the target position is marked [CITE]),
#   - record the true reference (the answer key) from the .bib,
#   - look it up on Semantic Scholar (and arXiv) to get its arXiv ID, DOI and abstract.
# Also writes the whole paper with citations stripped, for later tasks.
#
# Put this script, main.tex and Reference.bib in FOLDER, then run:  %run extract_slots.py
# Outputs (written to FOLDER): slots.json, stripped_paper.txt

import json, re, time, difflib, urllib.request, urllib.parse, xml.etree.ElementTree as ET
from pathlib import Path

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in
TEX = (FOLDER / "main.tex").read_text(encoding="utf-8")
BIB = (FOLDER / "Reference.bib").read_text(encoding="utf-8")

# The eight test citations: (slot id, bib key, section label where the single-key \cite sits,
#                            citation type, expected difficulty)
TARGETS = [
    ("S1", "lee2019perfect",         "sec:Results4", "distinctive concept",       "easy"),
    ("S2", "roppongi2025topology",   "sec:Results2", "credit for a result",       "easy-moderate"),
    ("S3", "zalic2019fete",          "sec:Results3", "specific fact",             "moderate"),
    ("S4", "mascot2022topological",  "Discussion",   "theory support",            "moderate"),
    ("S5", "wan2023orbital",         "Introduction", "concept example",           "moderate"),
    ("S6", "galluzzi2019transport",  "sec:Results4", "numerical value",           "ambiguous"),
    ("S7", "deutscher2005andreev",   "sec:Results1", "method/background",         "hard"),
    ("S8", "kim2024edge",            "Introduction", "indirect support",          "hard"),
]


# ---------------- LaTeX to plain text ----------------
def strip_comments(t):
    return re.sub(r"(?<!\\)%.*", "", t)


def plain(t):
    """Light LaTeX cleanup for model input. Inline math stays as LaTeX."""
    t = re.sub(r"\\ch\{((?:[^{}]|\{[^{}]*\})*)\}", lambda m: m.group(1).replace("{", "").replace("}", ""), t)
    t = re.sub(r"\\ref\{[^}]*\}", "?", t)
    t = re.sub(r"\\(?:textit|textbf|emph|mathrm|text)\{([^}]*)\}", r"\1", t)
    t = t.replace("~", " ").replace("--", "-")
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"\s+([.,;:)])", r"\1", t)          # space left where a citation was removed
    return t.strip()


CITE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])?\{([^}]*)\}")


def sentences(par):
    # split after . ? ! (optionally followed by a \cite{...}) when the next sentence starts
    return [s for s in re.split(r"(?<=[.?!])(?:\s*(?=\\cite))?\s+(?=[A-Z\\])", par) if s.strip()]


body = strip_comments(TEX)
body = body[body.find(r"\section*{Introduction}"):body.find(r"\section*{Competing")]

# walk the body, section by section, sentence by sentence
records = []          # (section, sentence index in section, raw sentence)
section = "Introduction"
for line in body.split("\n"):
    m = re.match(r"\\section\*?\{(?:\\label\{([^}]*)\})?([^}]*)\}", line.strip())
    if m:
        section = m.group(1) or m.group(2).strip()
        continue
    if line.strip().startswith("\\") and not CITE.search(line):
        continue      # skip figure environments, includegraphics, etc.
    for s in sentences(line.strip()):
        records.append((section, s))

# whole paper, citations removed (no markers)
stripped = "\n".join(plain(CITE.sub("", s)) for _, s in records)
(FOLDER / "stripped_paper.txt").write_text(stripped, encoding="utf-8")
print(f"stripped_paper.txt: {len(records)} sentences, {len(stripped.split())} words, "
      f"{len(CITE.findall(body))} \\cite commands removed")


# ---------------- .bib ----------------
def bib_entries(bib):
    out = {}
    for chunk in re.split(r"\n(?=@)", bib):
        m = re.match(r"@\w+\{([^,]+),", chunk.strip())
        if not m:
            continue
        key = m.group(1).strip()
        def field(name):
            f = re.search(rf"\b{name}\s*=\s*[{{\"](.+?)[}}\"]\s*,?\s*\n", chunk, re.S | re.I)
            return re.sub(r"[{}]", "", f.group(1)).strip() if f else ""
        out[key] = {"key": key, "title": field("title"), "author": field("author"),
                    "year": field("year"), "journal": field("journal") or field("booktitle"),
                    "doi": field("doi"), "eprint": field("eprint")}
        arx = re.search(r"arXiv:(\d{4}\.\d{4,5})", chunk)
        if arx and not out[key]["eprint"]:
            out[key]["eprint"] = arx.group(1)
    return out


BIBS = bib_entries(BIB)


# ---------------- online lookup ----------------
# Three free sources, tried in order, each filling what the previous one lacked:
#   Semantic Scholar (by DOI or title) -> arXiv (title search) -> OpenAlex (title search; covers
#   journals not on arXiv, and has abstracts). Every attempt is recorded in "tried".

def norm(t):
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def title_sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


MIN_SIM = 0.80


def get(url, tries=4, as_json=True):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "citation-recovery-study"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            return json.loads(data.decode()) if as_json else data
        except urllib.error.HTTPError as e:
            if e.code == 429:                      # rate limited: wait and retry
                time.sleep(6 * (k + 1)); continue
            if e.code == 404:
                return None
            raise
    raise RuntimeError("rate-limited (429) after retries")


def s2_lookup(ref, tried):
    fields = "title,year,venue,externalIds,abstract"
    try:
        if ref["doi"]:
            r = get(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{urllib.parse.quote(ref['doi'])}?fields={fields}")
            if r:
                tried.append("s2-doi: found"); return r
        r = get(f"https://api.semanticscholar.org/graph/v1/paper/search?query={urllib.parse.quote(ref['title'])}&limit=5&fields={fields}")
        cands = (r or {}).get("data", [])
        best = max(cands, key=lambda p: title_sim(ref["title"], p.get("title")), default=None)
        sim = title_sim(ref["title"], best.get("title")) if best else 0
        tried.append(f"s2-title: best similarity {sim:.2f}")
        return best if sim >= MIN_SIM else None
    except Exception as e:
        tried.append(f"s2: {str(e)[:60]}"); return None
    finally:
        time.sleep(2)                              # the free S2 API is easily rate-limited


ATOM = {"a": "http://www.w3.org/2005/Atom"}


def arxiv_search(ref, tried):
    words = [w for w in re.findall(r"[A-Za-z]{4,}", ref["title"])][:6]
    if not words:
        return None
    q = "+AND+".join("ti:" + urllib.parse.quote(w) for w in words)
    try:
        root = ET.fromstring(get(f"http://export.arxiv.org/api/query?search_query={q}&max_results=10", as_json=False))
        best, sim = None, 0
        for e in root.findall("a:entry", ATOM):
            t = " ".join(e.find("a:title", ATOM).text.split())
            s = title_sim(ref["title"], t)
            if s > sim:
                best, sim = e, s
        tried.append(f"arxiv-title: best similarity {sim:.2f}")
        if best is None or sim < MIN_SIM:
            return None
        aid = best.find("a:id", ATOM).text.rsplit("/abs/", 1)[-1]
        return {"arxiv": re.sub(r"v\d+$", "", aid),
                "abstract": " ".join(best.find("a:summary", ATOM).text.split())}
    except Exception as e:
        tried.append(f"arxiv: {str(e)[:60]}"); return None
    finally:
        time.sleep(3)                              # arXiv asks for 3 s between calls


def arxiv_abstract(arxiv_id):
    root = ET.fromstring(get(f"http://export.arxiv.org/api/query?id_list={arxiv_id}", as_json=False))
    e = root.find("a:entry", ATOM)
    return " ".join(e.find("a:summary", ATOM).text.split()) if e is not None else ""


def openalex_search(ref, tried):
    try:
        r = get(f"https://api.openalex.org/works?search={urllib.parse.quote(ref['title'])}&per-page=5")
        cands = (r or {}).get("results", [])
        best = max(cands, key=lambda w: title_sim(ref["title"], w.get("title")), default=None)
        sim = title_sim(ref["title"], best.get("title")) if best else 0
        tried.append(f"openalex: best similarity {sim:.2f}")
        if not best or sim < MIN_SIM:
            return None
        inv = best.get("abstract_inverted_index") or {}
        pos = sorted((i, w) for w, idx in inv.items() for i in idx)
        arx = ""
        for loc in best.get("locations") or []:
            m = re.search(r"arxiv\.org/(?:abs|pdf)/([\w./-]+?)(?:v\d+)?(?:\.pdf)?$", loc.get("landing_page_url") or "")
            if m:
                arx = m.group(1); break
        return {"doi": (best.get("doi") or "").replace("https://doi.org/", ""),
                "abstract": " ".join(w for _, w in pos), "arxiv": arx,
                "where": [l.get("landing_page_url") for l in (best.get("locations") or [])][:4]}
    except Exception as e:
        tried.append(f"openalex: {str(e)[:60]}"); return None


def lookup(ref):
    tried, out = [], {"found": False, "arxiv": ref["eprint"], "doi": ref["doi"], "abstract": ""}
    p = s2_lookup(ref, tried)
    if p:
        ext = p.get("externalIds") or {}
        out.update(found=True, s2_title=p.get("title"), venue=p.get("venue"),
                   arxiv=ext.get("ArXiv") or out["arxiv"], doi=ext.get("DOI") or out["doi"],
                   abstract=p.get("abstract") or "")
    if not out["arxiv"]:
        a = arxiv_search(ref, tried)
        if a:
            out.update(found=True, arxiv=a["arxiv"], abstract=out["abstract"] or a["abstract"])
    if out["arxiv"] and not out["abstract"]:
        try:
            out["abstract"] = arxiv_abstract(out["arxiv"])
        except Exception as e:
            tried.append(f"arxiv-abstract: {str(e)[:60]}")
    if not out["abstract"] or not out["doi"]:
        o = openalex_search(ref, tried)
        if o:
            out.update(found=True, doi=out["doi"] or o["doi"], abstract=out["abstract"] or o["abstract"],
                       arxiv=out["arxiv"] or o["arxiv"], where=o["where"])
    out["tried"] = tried
    return out


# ---------------- build the eight slots ----------------
slots = []
for sid, key, sec, ctype, diff in TARGETS:
    idx = next((i for i, (s, sent) in enumerate(records)
                if s == sec and any([k.strip() for k in c.split(",")] == [key]
                                    for c in CITE.findall(sent))), None)
    if idx is None:
        print(f"{sid}: single-key \\cite{{{key}}} not found in {sec}"); continue
    target_sent = records[idx][1]
    marked = CITE.sub(lambda m: " [CITE]" if [k.strip() for k in m.group(1).split(",")] == [key] else "",
                      target_sent, count=0)
    prev = CITE.sub("", records[idx - 1][1]) if idx > 0 and records[idx - 1][0] == sec else ""
    ref = dict(BIBS[key])

    online = lookup(ref)

    slots.append({"slot": sid, "section": sec, "type": ctype, "difficulty": diff,
                  "context": plain(prev + " " + marked), "answer_key": key,
                  "reference": ref, "online": online})

(FOLDER / "slots.json").write_text(json.dumps(slots, ensure_ascii=False, indent=1), encoding="utf-8")

# ---------------- summary ----------------
print(f"\nslots.json: {len(slots)} slots\n")
print(f"{'slot':4s} {'answer key':24s} {'year':5s} {'on arXiv':12s} {'abstract':8s} found")
for s in slots:
    o = s["online"]
    print(f"{s['slot']:4s} {s['answer_key']:24s} {s['reference']['year']:5s} "
          f"{(o.get('arxiv') or '-'):12s} {('yes' if o.get('abstract') else 'no'):8s} "
          f"{'yes' if o.get('found') else 'NO'}")
    print(f"       tried: {'; '.join(o.get('tried', []))}")
print("\nExample context (S1):\n ", slots[0]["context"] if slots else "")
