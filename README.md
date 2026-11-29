# Citation recovery with a local RAG pipeline

Can a small local language model find the reference that belongs at a citation in a physics paper, given only the surrounding text? This repository holds the code, data and results of an experiment that tests this on a published paper I co-authored. Everything runs on a laptop: a 9-billion-parameter model (`qwen3.5:9b`) and an embedding model (`nomic-embed-text`) through [Ollama](https://ollama.com), with [OpenAlex](https://openalex.org) and arXiv as the literature sources.

**Test paper:** Liu *et al.*, "Nontrivial Boundary-Mediated Superconducting Transport in a TRSB Topological Iron-Based Superconductor," *Phys. Rev. X* **16**, 041022 (2026), [doi:10.1103/8vgt-twh5](https://doi.org/10.1103/8vgt-twh5); [arXiv:2606.21507](https://arxiv.org/abs/2606.21507).

The published article is open access under the [Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/); the short passages from it in the label sheets (the `passage` column) and in the saved queries are quoted under that license, with this attribution.

**Test set:** 8 citations (S1–S8) that each cite a single reference, chosen from easy to hard. For each, the citing sentence and the sentence before it are kept, every citation key is removed, and the target position is marked `[CITE]`.

A full write-up is in [`report/`](report/); the run-by-run log is [`llm_phys_cit_log.md`](llm_phys_cit_log.md).

**Companion study:** [llm-legal-eval](https://github.com/wkpark1115/llm-legal-eval) puts the same 9B model to an expert question in law: a procedural due process question across three court opinions, compared with Claude Opus. There the remaining gap was planning which passages to compare; here it is locating the claim a citation supports.

## Main result

A reference can be correct without being the one the authors chose: several papers often support the same statement. So besides the strict measure (did the model find the original reference?), each of the model's top 3 picks was labeled *acceptable* or *not acceptable* as the citation at that position, by me as a co-author of the paper.

| Condition | Original in top 3 | Acceptable first pick | Acceptable in top 3 |
|---|---|---|---|
| Expert-assisted (my key phrases added to the search) | 2/8 | 6/8 | 6/8 |
| Expert-assisted + claim marking (applied to S5, S8 only) | 2/8 | 6/8 | 8/8 |
| Fully automatic (no expert input) | 1/8 | 3/8 | 6/8 |

When the model scored a candidate, it also quoted the phrase in the abstract its score rested on. These quotes were verbatim in 80–97% of cases, per slot.

## What the experiment showed

1. **Keyword search is not enough.** Searching OpenAlex and arXiv with a query written by the 9B found the true reference in the top 25 for 1 of 8 slots; searching with the citing sentence found none. A control search with each reference's own title found it at rank 1 for 7 of 8, so the search mechanics worked and the queries were the problem. Even my own key phrases found only 4 of 7.
2. **Semantic search over a field library works better.** I built a library of 7,318 papers from 20 field-level topic searches (never from reference titles); 7 of the 8 true references were in it. Embedding search with four kinds of query (context, sentence, expert phrases, 9B phrases) put 5 of 7 in the top 50 of at least one query.
3. **Reranking by the 9B, then comparing the top 10 together,** turned that candidate list into the result in the table above.
4. **The remaining weakness is locating what a citation supports.** Both expert-assisted failures attached the citation to the wrong claim. In S5 the model chose papers on the next item in the sentence's list. In S8 it chose papers supporting the following sentence. Marking the supported statement with `<claim>…</claim>` fixed the attachment in both and put an acceptable reference in the top 3. It did not make the first pick acceptable.

Other findings:
- **Data leak.** An earlier version of the test paper, under a different title, was in the library and ranked first for S4. The self-filter knew only the final title and arXiv ID. `exclude_self.py` removes all known versions; every later result is on the cleaned library.
- **Batch-order sensitivity.** Removing one paper from the library changed which candidates shared a batch of 10, and the 9B's score for the same abstract changed. A robust version would score each candidate in two or more shuffled batches.
- **Queries describing the wrong paper.** The 9B's search queries often described the *citing* paper's material or setup instead of what the *cited* paper is about.

**Limits:** 8 citations, one sampled run per condition, and one labeler who co-wrote the paper. Claim marking was tested only on the two failures. These are pilot results, not a benchmark.

## Pipeline and run order

Each script is meant to be run from this folder (in Jupyter: `%run script.py`). Each reads the outputs of the earlier steps from the same folder.

| Step | Script | What it does | Writes |
|---|---|---|---|
| 1 | `extract_slots.py` | Pulls the 8 citation contexts from `main.tex`, strips all citation keys, records the true reference from `Reference.bib`, and looks up its arXiv ID, DOI and abstract | `slots.json`, `stripped_paper.txt` |
| 2 | `retrieval_test.py` | Keyword search (OpenAlex, arXiv) with a 9B-written query vs. the citing sentence | `retrieval_candidates.json` |
| 2b | `retrieval_diag.py` | Diagnosis: title-as-query control; OR-joined queries | — |
| 3 | `compare_queries.py` | Expert key phrases vs. 9B key phrases, same search | — |
| 4a | `build_library.py` | Builds the field library (abstracts published 1960 to the cutoff) | `library.jsonl` |
| 4a′ | `exclude_self.py` | Removes every version of the test paper from the library | cleaned `library.jsonl` |
| 4b | `embed_rank.py` | Embeds the library; ranks it with four query types | `library_emb.npy`, `dense_candidates.json` |
| 4c | `fuse_ranks.py` | Union of top-k lists and reciprocal rank fusion | — |
| 5 | `rerank.py` | The 9B scores each candidate 0–3 in batches of 10, quoting its evidence | `rerank_scores.json` |
| 6 | `compare_and_label.py` | The 9B reads the top 10 together and names its 3 best picks; writes a sheet for expert labels | `labels.csv` |
| 7 | `step7_claim_and_auto.py` | (A) claim marking for S5, S8; (B) the fully automatic condition | `labels_claimfix.csv`, `labels_automatic.csv` |

Every step also appends a record to `results.jsonl`. Only papers published on or before 2026-05-31 are retrieved, before the test paper's arXiv posting, and the test paper itself is excluded.

## Files in this repository

- **Scripts:** the eleven listed above.
- **`Reference.bib`:** the test paper's bibliography, which supplies the answer key.
- **Results:** `results.jsonl`, `retrieval_candidates.json`, `dense_candidates.json`, `rerank_scores.json`, and the label sheets `labels.csv`, `labels_claimfix.csv` and `labels_automatic.csv`. The `acceptable_Y_or_N` column in the label sheets holds my labels.
- **Not included:**
  - The paper's LaTeX source and the files made from it: `main.tex`, `stripped_paper.txt` and `slots.json`. Download the source from arXiv yourself (see below).
  - The 7,318-paper library and its embeddings, which can be rebuilt with steps 4a–4b.

## Reproducing

Requirements:
- Python 3.11 with `numpy` and `ollama` (`pip install numpy ollama`)
- [Ollama](https://ollama.com) with the two models: `ollama pull qwen3.5:9b` and `ollama pull nomic-embed-text`
- A GPU is recommended. On a laptop RTX Pro 3000, embedding the library took about 90 s, reranking about 15 minutes and comparing about 10–15 minutes.

Steps:
1. Download the source of [arXiv:2606.21507](https://arxiv.org/abs/2606.21507) (the "TeX Source" link) and put `main.tex` in this folder, next to `Reference.bib`.
2. Optional but recommended: get a free OpenAlex API key and put it, alone on one line, in a file named `openalex_key.txt` in this folder. Alternatively, set the environment variable `OPENALEX_API_KEY`. Without a key, OpenAlex's shared free budget can run out midway through `build_library.py`. `.gitignore` keeps the key file out of the repository.
3. Run the scripts in the order of the table, starting with `extract_slots.py`.

The compare steps (6 and 7) use the 9B with thinking on, which is sampled, so the picks can differ from run to run.

## How this was made

I designed the study and directed each step based on the previous results. I also chose the test citations, wrote the expert key phrases, identified the leaked earlier version, and labeled every pick. The code was written by Claude (Anthropic) to my specifications, and I ran it and checked the outputs.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). It does not cover the test paper, whose quoted passages remain under CC BY 4.0 as stated above.
