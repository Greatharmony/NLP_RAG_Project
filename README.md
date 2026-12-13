# Ewha NLP RAG Project — Final System

A retrieval-augmented multiple-choice QA system for two kinds of questions, built without fine-tuning:

- **Ewha university regulations** (Korean), answered from the supplied `ewha.pdf`
- **MMLU-style questions** in law, psychology, business, philosophy and history (up to 10 options), answered with
  English Wikipedia retrieved through the designated API

The final system (experiment name **X2**) keeps the team's E03 pipeline for the regulations and, for MMLU questions,
replaces the LLM relevance judge with a call-free evidence check and spends the saved calls on **choice shuffling**:
the question is answered three times with the options in different orders and the answers are combined by majority vote.

![Final pipeline](pipeline.png)

## Large files (cloud)

The indexes, data files and raw Wikipedia documents are too large for GitHub and are kept in a cloud folder.
The submission ZIP already contains `indexes/` and `data/`; when working from the GitHub repository, download them
and place them as shown.

| Download | Put it at | Contents |
|---|---|---|
| [indexes](https://drive.google.com/drive/folders/1ptNeLjHsCPN6DsLN715oBtAky0tUbyJ5?usp=drive_link) | `indexes/mmlu/`, `indexes/ewha_table/` | `chunks.json`, `embeddings.npy`, `meta.json` for each index (needed to run) |
| [data](https://drive.google.com/drive/folders/1ptNeLjHsCPN6DsLN715oBtAky0tUbyJ5?usp=drive_link) | `data/test_samples.csv`, `data/raw/ewha.pdf` | supplied practice questions and regulations PDF (needed to run) |
| [wiki_documents.jsonl](https://drive.google.com/drive/folders/1ptNeLjHsCPN6DsLN715oBtAky0tUbyJ5?usp=drive_link) | project root (only to rebuild the index) | raw Wikipedia API results used to build `indexes/mmlu` |

```
indexes/mmlu/{chunks.json, embeddings.npy, meta.json}
indexes/ewha_table/{chunks.json, embeddings.npy, meta.json}
data/test_samples.csv
data/raw/ewha.pdf
```

`python run.py --input data/test_samples.csv --check-only` confirms that everything is in place (no API calls).

## Quick start

```bash
pip install -r requirements.txt
#   PowerShell:  $env:UPSTAGE_API_KEY = "<your key>"

python run.py --input data/test_samples.csv --check-only         
python run.py --input data/test_samples.csv --output responses.csv
python eval.py responses.csv data/test_samples.csv
```

| Option | Meaning |
|---|---|
| `--input` | CSV with a `prompts` column (`question_id` optional) |
| `--output` | output CSV; an existing file is never overwritten |
| `--log` | execution log, default `<output>.log.jsonl` |
| `--workers` | questions answered in parallel (default 3; use 1 for a strictly sequential run) |
| `--check-only` | load and check everything without calling the LLM |

**Output.** A UTF-8 CSV with exactly two columns, `question_id,responses`, one row per input row in input order.
Each response is a single `[ANSWER]: (X)` tag. `question_id` is preserved if the input has it; otherwise rows are
numbered `row-0001`, `row-0002`, ... The answers column of the input, if present, is never read by `run.py`.

**Execution log.** One JSON line per question: route, every LLM request (kind, finish reason, token count or API
error), context chunk ids, evidence margin, the three answers and the vote.

## How it works

| Step | Regulations (Korean questions) | MMLU questions |
|---|---|---|
| Retrieval | question-text embedding → `indexes/ewha_table` top 5 | question + all options as one query → `indexes/mmlu` dense top 40 → 5-gram near-duplicate removal (≥ 0.7) → top 5 |
| Evidence | one-hop cross references: up to 3 more chunks for articles named in the retrieved text | margin check, no LLM: for each chunk, the share of each option's words found in it; if some chunk favours one option by ≥ 0.25 over the next, the 5 chunks become the context, otherwise no context |
| Prompt | `regulation_v1` | `base` if the question stem is longer than 600 characters, otherwise `stepwise_v2` |
| Answer | 1 LLM call | 3 LLM calls: original, reversed and a fixed shuffled option order (seeded by question id); answers mapped back to the original letters; majority vote, ties go to the original-order answer |

Questions whose options refer to other options ("all of the above", "A and B") are not shuffled and are answered
once in the original order.

## Settings and limits

| Item | Value |
|---|---|
| LLM | `solar-mini4-260922` for every LLM request |
| Generation | temperature 0, `max_tokens` 4096, `reasoning_effort` "none" |
| LLM calls per question | regulations 1, MMLU 3 (1 if not shuffled); hard limit 5 per question, counting every request sent, retries included |
| Embeddings | `solar-embedding-2-query` / `-passage` (not LLM calls) |
| API errors | the OpenAI SDK's own retries are off; a rate-limit error pauses all workers (waiting is not a call) and a request is retried only while the question's 5-request budget allows |
| No answer within the budget | the first option is written and the row is marked `"fallback": true` in the log, so every input row has one response |
| Model adaptation | none (no fine-tuning, no weight updates) |

## Knowledge sources

| Source | Used for | Raw files |
|---|---|---|
| Ewha regulations `ewha.pdf` (course-provided) | `indexes/ewha_table` ([auto] chunks; article-level, grade table repaired) | [data](https://drive.google.com/drive/folders/1ptNeLjHsCPN6DsLN715oBtAky0tUbyJ5?usp=drive_link) and the submission ZIP |
| English Wikipedia, designated API `https://en.wikipedia.org/w/api.php` | `indexes/mmlu` ([auto] chunks of 500 characters with 150 overlap,full article text) | [wiki_documents.jsonl](https://drive.google.com/drive/folders/1ptNeLjHsCPN6DsLN715oBtAky0tUbyJ5?usp=drive_link) |

- `wiki_documents.jsonl` holds the saved Wikipedia API results actually used, before chunking and embedding:
  [auto] records, [auto] distinct pages, [auto] search keywords over [auto] fields (keywords: `src/keywords.json`).
- Every record keeps its source `url`, `page_id`, `revision_id` and retrieval time `retrieved_at`.
  Retrieval dates: [auto] to [auto] (UTC).
- No benchmark question dumps, answer keys or evaluation question–answer pairs are used as retrieval sources.
- Documents prepared during experiments but not used by this system (extra Wikipedia keywords, OpenStax textbooks,
  U.S. Federal Rules) are not in these indexes.

## Files

```
run.py                     final system (entry point)
eval.py                    supplied evaluator, unchanged
README.md
requirements.txt
docs/pipeline.png          pipeline figure (pipeline.svg: vector version)
src/
  llm.py                   question loading, answer-tag parsing, output CSV               
  retriever.py             routing (Korean / MMLU), index loading, embedding, retrieval  
  retrieval.py             all-options query, near-duplicate removal                       
  reranker.py              imported by retrieval.py (the LLM reranker is not called by X2) 
  pipeline.py              school-route retrieval (get_final_context)
  reading.py               prompts: regulation_v1, base, stepwise_v2                       
  cross_reference.py       one-hop article cross references                                 
  exp_methods.py           evidence margin, choice shuffling, majority vote               
  collect.py, preprocess.py, build_mmlu.py, build_ewha.py, repair_table.py, keywords.json
                           index rebuilding only (not imported by run.py)
indexes/                   download (see Large files) — included in the submission ZIP
data/                      download (see Large files) — included in the submission ZIP
```

## Results (development runs, mean of 2 runs)

| Question set | Overall | Regulations | MMLU |
|---|---|---|---|
| `test_samples.csv` (25 questions) | 21.5 / 25 (86.0%) | 11.0 / 12 | 10.5 / 13 |
| Team development set (413 questions) | 287.0 / 413 (69.5%) | 144.5 / 150 (96.3%) | 142.5 / 263 (54.2%) |

## Rebuilding the indexes (optional, uses the embedding API)

The indexes in the cloud folder and the ZIP are the ones used for the results. To rebuild them from the raw sources
(put `wiki_documents.jsonl` in this folder first):

```bash
python src/preprocess.py --input wiki_documents.jsonl --output data/processed/documents.jsonl --scope 5000 --min-chars 100
python src/build_mmlu.py --jsonl data/processed/documents.jsonl --out indexes/mmlu_rebuilt --chunk-size 500 --overlap 150
python src/build_ewha.py --pdf data/raw/ewha.pdf --out indexes/ewha_article --max-chars 1800 --overlap 150
python src/repair_table.py --pdf data/raw/ewha.pdf --base-index indexes/ewha_article --out indexes/ewha_table_rebuilt
```

`wiki_documents.jsonl` was collected with `python src/collect.py --keywords src/keywords.json --out <folder>
--contact <contact for the User-Agent>` (designated API only). A new collection would return newer page revisions,
so the saved file is the reference.

## Requirements

Python [auto]. Package versions used are listed in `requirements.txt`
(`PyMuPDF` and `requests` are needed only for rebuilding the indexes).
