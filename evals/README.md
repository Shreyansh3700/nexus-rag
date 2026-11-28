# Retrieval eval

A fixed set of questions with known answers. Use it to measure retrieval
quality and to compare modes: dense only, hybrid (RRF), and hybrid with the
reranker.

## Files

| File | What it is |
|---|---|
| `dataset.json` | The questions, their targets (where the answer is), and reference answers |
| `download_docs.py` | Downloads the public documents into `docs/public/` and checks their SHA-256 |
| `build_handbook.py` | Generates the fictional Quillbrook Labs handbook (v2024, v2025) into `docs/own/` |
| `docs/own/product_catalog.csv` | Fictional product catalog. The handbook refers to it |
| `check_dataset.py` | Checks that every target in `dataset.json` exists in the real chunks |

`docs/public/` and the generated `.docx` files are not committed (see `.gitignore`).

## Documents

| File | Source | Pages / chunks | What it tests |
|---|---|---|---|
| `nist_csf_2.0.pdf` | NIST CSWP 29 (public domain) | 32 / 93 | IDs such as `GV.OC`, structured prose, page citations |
| `irs_p463.pdf` | IRS Publication 463, 2025 (public domain) | 62 / 366 | Rules and amounts, page citations |
| `rfc6749_oauth2.txt` | RFC 6749 (IETF; notice kept in file) | — / 208 | Exact tokens such as `invalid_grant`, TXT parsing |
| `fastapi_dependencies.md` | FastAPI 0.139.0 docs (MIT) | — / 12 | Markdown and code, technical terms |
| `quillbrook_handbook_2024.docx`, `_2025.docx` | Fictional, generated | — / 5 each | Facts the LLM cannot know; version confusion |
| `product_catalog.csv` | Fictional | — / 2 | Tabular rows, multi-document questions |

`fastapi_LICENSE.txt` is also downloaded to keep the MIT license with the docs.
It is not an eval document. Do not upload it.

## Setup

```bash
python evals/download_docs.py     # public docs, with hash check
python evals/build_handbook.py    # fictional handbook, both versions
python evals/check_dataset.py     # every target must be "ok"
```

Then upload every file in `docs/public/` (except `fastapi_LICENSE.txt`) and
`docs/own/` to one Nexus chat session. Keep the filenames, because targets match
on them.

## Dataset schema

```json
{
  "id": "hb-15",
  "type": "multi",
  "question": "How much would an employee pay for one Fernlight Desk Lamp ...?",
  "targets": [
    {"files": ["quillbrook_handbook_2024.docx", "quillbrook_handbook_2025.docx"],
     "pages": null,
     "evidence": ["30 percent discount"]},
    {"files": ["product_catalog.csv"], "pages": null,
     "evidence": ["QB-1001, Fernlight Desk Lamp, lighting, 89.00"]}
  ],
  "reference_answer": "62.30 EUR (30 percent off the 89.00 EUR list price)."
}
```

- **type**: `fact`, `keyword`, `paraphrase`, `version`, `multi` or `unanswerable`.
  Report scores for each type, not only one overall number.
- **targets**: the places that contain the answer. A question with two targets
  needs both pieces of information. `unanswerable` questions have no targets.
- **files**: any of these files can satisfy the target. Use two files when a fact
  is the same in both handbook versions.
- **pages**: PDF page indexes as the Nexus parser counts them (first page = 1),
  not the printed page numbers. `null` for non-PDF files or when any page is fine.
- **evidence**: alternative exact strings. One of them must appear in the chunk.

## Matching rule

A retrieved chunk matches a target when all three are true:

1. Its filename is in `files`.
2. Its page is in `pages`, or `pages` is `null`.
3. After collapsing whitespace, its text contains one of the `evidence` strings.

The eval runner must use the same rule as `check_dataset.py` (`normalize()`).

## Metrics

- **Hit Rate@k**: share of answerable questions where at least one target matches a chunk in the top k.
- **MRR**: mean of 1 / rank of the first matching chunk (0 if none in the top k).
- **Target recall@k**: share of targets matched in the top k. This is the useful metric for `multi`.
- **Unanswerable**: retrieval always returns chunks, so score these in the answer
  step instead. The correct answer says that the documents do not contain it.

## Adding questions

The set has 39 questions. The goal is about 50.

1. Find the evidence in the parsed text, not in a PDF viewer. PDF extraction can
   add hyphens ("operat- ing") or split words ("Y ou"), so copy the string from the
   parser output.
2. Keep evidence short (one clause). Long evidence can cross a chunk boundary.
3. Run `python evals/check_dataset.py`. Fix every `FAIL` before you commit.
4. Keep about 10 questions aside, and do not look at them while you tune the
   system. Use them only for the final numbers.
