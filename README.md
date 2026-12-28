# langextract-agy

Structured extraction from unstructured text, powered by the local
[`agy`](https://antigravity.google) CLI instead of a cloud API key.
A small, dependency-free take on Google's
[LangExtract](https://github.com/google/langextract) concept:
give an instruction plus a few examples, get back structured extractions
where every value is verified in code as an exact quote from the source,
with its character span recorded.

## Why

Prompting a model for ad-hoc JSON gives you paraphrases you cannot audit.
`lx` enforces a fixed schema through agy's structured output, chunks long
documents automatically, and flags any extraction that is not a verbatim
quote (`grounded: false`) instead of silently trusting it. Output is JSONL,
ready for pandas.

Existing LangExtract MCP wrappers still require a Gemini API key.
This one runs on your existing agy sign-in and quota.

## Install

Requirements: Python 3.9+ (no third-party packages) and the `agy` CLI
installed and signed in.

```sh
pip install git+<this-repository-url>
lx --help
```

That installs the `lx` command directly; nothing else to download.
The original LangExtract repository is not needed at runtime.
For development, clone instead and run `python3 lx.py --help`.

Set `AGY_BIN` if `agy` is not at `~/.local/bin/agy`.

## Usage

```sh
python3 lx.py examples/medical.txt \
  --prompt "Extract complaints, medications with dosage, vital signs, and medical history." \
  --examples examples/medical.json \
  --out extractions.jsonl --html
```

```
6 extractions, 6 grounded verbatim, 0 not found in source -> extractions.jsonl
highlight view -> extractions.jsonl.html
```

Each JSONL row:

```json
{"extraction_class": "medication", "extraction_text": "Aspirin 300 mg",
 "attributes": {"name": "Aspirin", "dosage": "300 mg"},
 "char_start": 78, "char_end": 92, "grounded": true}
```

Options: `--model` (default: agy's own default; pick e.g. `gemini-4-neon-high` for reliability or a low model for speed), `--jobs` (parallel chunk calls, default 4),
`--no-cache` (results are cached by content hash in `~/.cache/langextract-agy`,
and identical chunks are extracted once with spans remapped),
`--chunk` (characters per model call, default 2000, recall over speed),
`--out`, `--html` (highlight view for human review).
Input `-` reads stdin. Multiple files are accepted in one run; each row
then carries a `source` field. Chunks split on paragraph or sentence
boundaries where possible, failed model calls retry with backoff, and
cache writes are atomic, model output is sanitized, exact duplicates are dropped, and `--strict` exits non-zero on any ungrounded extraction. Standard library only.

## Agent skill

`skills/langextract-agy/SKILL.md` is a ready-to-use agent skill describing
when and how to run this CLI. Copy it into your agent's skills directory.

## Tests

```sh
python3 tests/test_lx.py
```

Tests run offline against a fake `agy` binary.

## License

MIT. See [LICENSE](LICENSE).
