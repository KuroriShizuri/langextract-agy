---
name: langextract-agy
description: Extract structured data (entities, attributes, verbatim source spans) from unstructured text such as questionnaire answers, reviews, reports, transcripts, or clinical notes, using the lx CLI with the agy agent as the model. Use when free text must become a table or JSONL with traceable quotes, instead of prompting for ad-hoc JSON.
---

# LangExtract (agy CLI)

Turn unstructured text into structured, source-grounded extractions.
The model is the local `agy` CLI, so no cloud API key is needed.
Every extraction is verified in code as an exact quote with a character span.

## Usage

```sh
python3 lx.py input.txt \
  --prompt "Extract medications with dosage, complaints, and vital signs." \
  --examples examples/medical.json \
  --out extractions.jsonl --html
```

- `--prompt` (required): what to extract, in plain language.
- `--examples`: few-shot JSON, `[{text, extractions: [{extraction_class, extraction_text, attributes}]}]`. One good example beats a long prompt.
- `--model`: agy model name; omit to use agy's own default. Choose per task, e.g. gemini-4-neon-high when recall matters, a low model when speed does.
- `--chunk`: characters per model call (default 2000, recall over speed; use 1000 for dense repetitive text). `--jobs`: parallel chunk calls (default 4). Long documents are chunked automatically and spans stay global.
- `--html`: also write a highlight view for human review.
- Results are cached by content hash and identical chunks are extracted once, so reruns and boilerplate-heavy documents are fast. `--no-cache` bypasses the cache.

Input may be `-` for stdin, or several files at once (rows then carry a `source` field). Output is JSONL, one extraction per line:
`extraction_class`, `extraction_text`, `attributes`, `char_start`, `char_end`, `grounded`.

## Rules

- Trust `grounded: true` rows; review or drop `grounded: false` rows, they are paraphrases or hallucinations the verifier caught.
- Keep extraction classes few and stable across a dataset so the JSONL pivots cleanly into a table (e.g. with pandas `read_json(..., lines=True)`).
- Write the example's `extraction_text` as an exact quote from its `text`, or the model learns to paraphrase.
- For bulk work, pass all files in one call; cache and chunk deduplication make reruns nearly free. Do not paste whole corpora into a chat prompt.

## Requirements

- Python 3.9+, no third-party packages.
- `agy` CLI installed and signed in (`~/.local/bin/agy`, override with `AGY_BIN`).
