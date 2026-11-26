# llm_phys_cit experiment log

Citation recovery with a local RAG pipeline (qwen3.5:9b, nomic-embed-text, OpenAlex).  
Entries P1–P11, 2026-11-09 to 2026-11-11

## Setup

Paper: Liu et al., PRX 16, 041022 (2026), arXiv 2606.21507 (user co-author). main.tex: 59 \cite commands, 66 distinct references; Reference.bib has 125 entries, 59 never cited in the text (\nocite{*} would print them all), so the answer key comes from \cite only. Test set: 8 single-reference citations (S1-S8), easy to hard.

## P1. Reference lookup (extract_slots.py), 2026-11-11

Semantic Scholar's free API returned 429 on every request; arXiv title search + OpenAlex found all 8. Seven have arXiv IDs; Galluzzi 2019 (EPJ ST) has none and no abstract anywhere (web-only case).

## P2. Retrieval test (retrieval_test.py), 2026-11-11

9B (think off, T=0) writes a 5-12 word query per slot; baseline = the citing sentence. OpenAlex + arXiv, published <= 2026-05-31, paper itself excluded. True reference in top 25: model 1/8 (S1 on arXiv), sentence 0/8. Several 9B queries describe the CITING paper (e.g. S7 asks for Fe(Te,Se) flakes; the answer is Deutscher's cuprate review).

## P3. Diagnosis (retrieval_diag.py), 2026-11-11

Title control: OpenAlex 7/8 at rank 1, arXiv 5/8, so matching and the date filter work (S4 misses: likely HTML tags in titles; S6 not on arXiv). OR-joined queries with formula tokens removed return 25 results but the true reference in none (model 1/8 on arXiv, rank 3; sentence 0/8). Conclusion: search mechanics are not the bottleneck; generic keyword queries cannot single out a paper among ~250M works. The query content is the problem.

## P4. Expert vs 9B key phrases (compare_queries.py), 2026-11-11

Same format (2-3 phrases), same OpenAlex search; AND/OR x all-text / title+abstract; top 50; Fe(Te,Se) expanded to its spellings. S7 (9B) and S8 (all) failed: OpenAlex stopped responding (to rerun). Expert, best of four searches, slots S1-S7: S1 rank 1, S2 rank 1, S3 rank 5, S5 rank 11; S4, S6, S7 missed (4/7 found, 3 in top 10). 9B: S1 at rank 50 only (1/7). The title+abstract filter returned 0 results for nearly every AND search (phrase/boolean syntax probably not supported there), so those columns are unreliable. 9B phrases improved in form (S8: "Majorana zero modes; bulk-boundary correspondence") but still borrow the citing paper's specifics (S2 "onset temperature T_Kerr", S6 "edge mode transport", S7 "surface normal definition"), which kills AND searches.

Conclusion: query writing is part of the gap (expert 4 vs 9B 1 of 7), but keyword search caps even the expert at about half. Next: semantic (embedding) retrieval over a field-restricted collection.

## P5. Subject library (build_library.py), 2026-11-11

OpenAlex's keyless budget is shared per IP and ran out ("Insufficient budget ... resets at midnight UTC"); fixed with a free personal API key read from openalex_key.txt (never printed or committed). 20 field-level topic searches (not reference titles), 1960-01-01 to 2026-05-31, top 400 each: 7,318 papers (6,136 with abstracts). Ceiling: 7/8 true references in the library. Missing: Deutscher 2005 (its title says "Andreev-Saint-James reflections"; not in the top 400 for "Andreev reflection"). Left as built rather than tuning the topic list on the test set.

## P6. Dense retrieval (embed_rank.py), 2026-11-11

nomic-embed-text via Ollama, 7,318 papers embedded in 88 s (768-dim). Rank of the true reference among 7,318 (S7 not in library):

| Slot | Context | Sentence | Expert | 9B |
|---|---|---|---|---|
| S1 | 1079 | 3395 | 1 | 12 |
| S2 | 4 | 35 | 178 | 20 |
| S3 | 193 | 141 | 223 | 120 |
| S4 | 100 | 89 | 3 | 4019 |
| S5 | 1682 | 145 | 23 | 718 |
| S6 | 3994 | 565 | 144 | 47 |
| S8 | 67 | 1709 | 530 | 1282 |

Expert phrases best overall (top 50: 3/7); 9B phrases now useful (S1 12, S2 20, S6 47; keyword search had found only S1 at rank 50). No query type wins everywhere; best-of-four puts 5/7 in the top 50. Whole-passage queries are diluted when the passage describes the citing paper's own setup (S1 context rank 1079), but context alone came closest for S8 (67). Next: fuse the four rankings (union, RRF).

## P7. Combining query types (fuse_ranks.py), 2026-11-11

Union of top-k lists (7 slots in library): k=10 3/7 (~32 candidates), k=20 3/7 (~62), k=50 5/7 (~152), k=100 6/7 (~283). Reciprocal rank fusion did not beat the union: best pair expert+9B puts 4/7 in the top 50 (S1 rank 1, S4 8, S2 37, S5 50). S3 (Zalic, a specific fact inside a paper on another topic) stays at rank 120+. Without the expert's phrases (context + sentence + 9B only), best-of gives 3/7 in the top 50, 5/7 in the top 100.

Decision: rerank the union of top-50 lists (~150 papers per slot) with the 9B, in small batches (lesson from the legal study: long lists dilute attention).

## P8. Reranking by the 9B (rerank.py), 2026-11-11

Union of top-50 semantic-search lists per slot (119-185 candidates), 9B scores each 0-3 in batches of 10 (think off, T=0, JSON schema), with a verbatim evidence phrase. 13 min for 7 slots. Where the true reference was a candidate, the 9B gave it a 3 and moved it up: S1 5->2 (automatic 77->15), S2 11->2 (10->2), S4 23->7, S5 78->23. Top 10 with expert: 1 -> 3 of 7; top 1: 0 both. S6 Galluzzi (title only, no abstract) scored 0: linking "high upper critical field" to a coherence length takes the GL relation, which the 9B did not make. Weak discrimination: 5-50 candidates scored 3 per slot, so the order within the 3s is the search order. Evidence phrases verbatim: 80-92%. LEAK CONFIRMED by the user (co-author): S4's top candidate, "Weyl-Superconductivity revealed by Edge Mode mediated Nonlocal Transport", is an earlier version of the paper under test. The self-filter knew only the final title and arXiv ID. Fix: exclude_self.py removes all known versions; P6-P8 to be rerun on the cleaned library. User's note: one place can take several valid references; authors pick the one they have read. So the original is one acceptable answer, and alternatives need an expert's acceptable / not acceptable label.

## P9. Rerun after removing the leaked earlier version (exclude_self.py), 2026-11-11

Embeddings rebuilt; rerank rerun. With expert: top 10 now 2/7 (S1 5->2, S2 11->2); S5 77->21. S4's true reference dropped from score 3 to 2 (rank 23->34) although only one other paper left the library: removing it changed which papers share a batch of 10, and the 9B's score for the same abstract changed. The same input sensitivity seen in the legal study, now in scoring; a robust version would score each candidate in two or more shuffled batches. Evidence phrases verbatim: 80-97% (S1 97, S2 91, S3 90, S4 92, S5 80, S6 91, S8 82). S6: a plausible alternative surfaced in the top 3 ("Upper Critical Fields of the 11-System Iron-Chalcogenide FeSe0.25Te0.75").

Next: compare the top 10 together (thinking on) and have the expert label the 9B's top 3 per slot as acceptable or not.

## P10. Compare top 10 together + expert labels (compare_and_label.py), 2026-11-11

9B (thinking on, sampled) reads each slot's top 10 after reranking together and names the 3 best for [CITE]. With-expert condition. Strict: original reference in the 9B's top 3 for 2/8 (S1, S2), both now at pick 1 (they were at 2 after reranking: comparing fixed the order). Expert labels (user, co-author; 24 picks): an ACCEPTABLE citation is the 9B's FIRST pick in 6/8 slots (S1, S2 originals; S3, S4, S6, S7 alternatives). Every acceptable pick was pick 1; picks 2-3 were never acceptable. Alternatives accepted: S3 vacuum-annealing study reporting iron-oxide layers under moderate vacuum (Zalic unreachable); S4 multiband topological-SC theory; S6 a direct coherence-length measurement in FeSe0.5Te0.5; S7 Andreev spectroscopy in Fe(Te,Se) nano-devices (Deutscher not in the library). Both failures attach the citation to the wrong claim: S5 picks diode-effect papers (the next item in the list) instead of finite-momentum pairing; S8 picks zero-bias-peak papers that support the FOLLOWING sentence, not the [CITE] sentence. Locating what a citation supports is the remaining weakness.

Caveats: 8 slots, one sampled run, one labeler who co-wrote the paper, and the with-expert query condition.

## P11. Claim marking (S5, S8) and the fully automatic condition (step7), 2026-11-11

- **A.** Claim marked `<claim>...</claim>`, rescoring + compare redone for the two failures. S5: all three picks now on finite-momentum pairing (before: diode-effect papers); pick 2 acceptable. S8: pick 3 acceptable ("Concomitant opening of a bulk-gap ..."). Attachment fixed; first pick still not acceptable in either. Tested only on the two failures, so a rerun on all 8 is needed before calling it the better method.

- **B.** Automatic (no expert phrases; same method as P10), user labels: original in top 3: 1/8 (S2); acceptable first pick: 3/8 (S2, S3, S6); acceptable in top 3: 6/8 (+S4, S7, S8). S1 lost: the Klein-paradox paper did not reach the automatic top 10. Attachment errors again (S7 pick 2 justified by "the sentence following the citation marker"). Format artifact: some reasons begin "reason in one sentence:", echoing the template.

Summary (8 slots, one sampled run, labels by the co-author):

| Condition | Original in top 3 | Acceptable first pick | Acceptable in top 3 |
|---|---|---|---|
| Expert-assisted (P10) | 2/8 | 6/8 | 6/8 |
| Expert-assisted + claim marking (S5, S8 only) | 2/8 | 6/8 | 8/8 |
| Fully automatic | 1/8 | 3/8 | 6/8 |
