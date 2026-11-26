# Remove every version of the paper under test from the library (fixes the leak found in P8).
#   - entries whose title closely matches a known version are removed
#   - other entries that look like possible versions are only LISTED, for you to decide
# The original library is kept as library_with_self.jsonl, and the embedding cache is deleted
# so that embed_rank.py re-embeds the cleaned library on its next run.
#
# Put this script in FOLDER, then run:  %run exclude_self.py

import json, re, difflib, shutil
from pathlib import Path

FOLDER = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()   # the folder this script is in

# Known versions of the paper under test. Add any other title it appeared under.
SELF_TITLES = [
    "Nontrivial boundary-mediated superconducting transport in a time-reversal-symmetry-breaking "
    "topological iron-based superconductor",
    "Weyl-Superconductivity revealed by Edge Mode mediated Nonlocal Transport",
]


def norm(t):
    return re.sub(r"[^a-z0-9]", "", re.sub(r"<[^>]+>", "", t or "").lower())


def sim(a, b):
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


src = FOLDER / "library.jsonl"
backup = FOLDER / "library_with_self.jsonl"
if not backup.exists():
    shutil.copy(src, backup)                    # keep the original once
library = [json.loads(l) for l in open(backup, encoding="utf-8")]

keep, removed, review = [], [], []
for p in library:
    best = max(sim(p["title"], t) for t in SELF_TITLES)
    if best >= 0.85:
        removed.append((best, p)); continue
    t = p["title"].lower()
    looks_related = (best >= 0.5) or (
        "edge" in t and ("nonlocal" in t or "boundary" in t) and
        any(x in t for x in ("fete", "fese", "fe(te", "fe(se", "iron", "weyl")))
    if looks_related:
        review.append((best, p))
    keep.append(p)

with open(src, "w", encoding="utf-8") as f:
    for p in keep:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
for name in ("library_emb.npy", "library_emb_ids.json"):
    (FOLDER / name).unlink(missing_ok=True)

print(f"library: {len(library)} -> {len(keep)} papers\n")
print("REMOVED (versions of the paper under test):")
for s, p in removed:
    print(f"  {s:.2f}  {p['year']}  {p['title']}  {p['arxiv'] or p['doi']}")
print("\nTO REVIEW (kept; tell me if any is another version):")
for s, p in sorted(review, key=lambda x: -x[0]):
    print(f"  {s:.2f}  {p['year']}  {p['title'][:110]}  {p['arxiv'] or p['doi']}")
print("\nEmbedding cache deleted: run embed_rank.py next (it re-embeds in about 90 s).")
