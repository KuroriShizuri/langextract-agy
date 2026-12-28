#!/usr/bin/env python3
"""lx - structured extraction from unstructured text, powered by the agy CLI.

A LangExtract-style CLI that uses the local `agy` agent as its model instead
of a cloud API key. Every extraction is verified in code: the extracted text
must be an exact quote from the source, and its character span is recorded.
Extractions that cannot be found verbatim are flagged, never silently dropped.
"""
import argparse
import hashlib
import html
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

__version__ = "1.0.0"
AGY = os.environ.get("AGY_BIN", os.path.expanduser("~/.local/bin/agy"))

SCHEMA = {
    "type": "object",
    "properties": {
        "extractions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "extraction_class": {"type": "string"},
                    "extraction_text": {"type": "string"},
                    "attributes": {"type": "object"},
                },
                "required": ["extraction_class", "extraction_text"],
            },
        }
    },
    "required": ["extractions"],
}


def _find_extractions(obj):
    """Locate the structured payload anywhere in agy's JSON output."""
    if isinstance(obj, dict):
        if "extractions" in obj:
            return obj
        for value in obj.values():
            found = _find_extractions(value)
            if found:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_extractions(value)
            if found:
                return found
    elif isinstance(obj, str):
        try:
            return _find_extractions(json.loads(obj))
        except (ValueError, TypeError):
            return None
    return None


def call_agy(prompt, model=None, timeout=600):
    """Run one agy turn with enforced structured output; return extraction dicts."""
    cmd = [AGY, "-p", prompt, "--output-format", "json",
           "--json-schema", json.dumps(SCHEMA)]
    if model:
        cmd += ["--model", model]
    proc = None
    for attempt in range(3):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=timeout)
        except FileNotFoundError:
            raise SystemExit(
                f"agy binary not found at {AGY}; set AGY_BIN to its path")
        except subprocess.TimeoutExpired:
            proc = None
        if proc is not None and proc.returncode == 0:
            break
        if attempt < 2:
            time.sleep(2 ** attempt)
    if proc is None:
        raise SystemExit(f"agy timed out after {timeout}s (3 attempts)")
    if proc.returncode != 0:
        raise SystemExit(
            f"agy failed (exit {proc.returncode}): {proc.stderr[-500:]}")
    try:
        payload = _find_extractions(json.loads(proc.stdout))
    except ValueError:
        payload = None
    if not payload:
        raise SystemExit("agy output did not contain an 'extractions' payload")
    items = payload["extractions"]
    if not isinstance(items, list):
        raise SystemExit("agy 'extractions' payload is not a list")
    clean = []
    for item in items:
        if not isinstance(item, dict):
            continue
        cls = item.get("extraction_class")
        txt = item.get("extraction_text")
        if not isinstance(cls, str) or not cls.strip():
            continue
        if not isinstance(txt, str) or not txt.strip():
            continue
        attrs = item.get("attributes")
        clean.append({
            "extraction_class": cls.strip(),
            "extraction_text": txt,
            "attributes": attrs if isinstance(attrs, dict) else {},
        })
    return clean


def ground(extractions, chunk, offset):
    """Verify each extraction is a verbatim quote; record its global span."""
    for item in extractions:
        text = item.get("extraction_text", "")
        pos = chunk.find(text) if text else -1
        item["char_start"] = offset + pos if pos >= 0 else None
        item["char_end"] = offset + pos + len(text) if pos >= 0 else None
        item["grounded"] = pos >= 0
    return extractions


CACHE_DIR = os.environ.get(
    "LX_CACHE_DIR", os.path.expanduser("~/.cache/langextract-agy"))


def _cache_key(prompt, example_block, model, chunk):
    raw = "\0".join([prompt, example_block, model or "", chunk])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def extract(text, prompt, examples=None, model=None,
            chunk_size=2000, jobs=4, use_cache=True):
    """Extract from full text, chunking long documents. Returns list of dicts."""
    example_block = ""
    if examples:
        example_block = "\nExamples:\n" + json.dumps(examples, ensure_ascii=False)
    chunks = []
    offset = 0
    while offset < len(text):
        end = min(offset + chunk_size, len(text))
        if end < len(text):
            # Prefer a paragraph or sentence boundary so entities are not
            # cut in half; fall back to the hard limit.
            window = text[offset:end]
            cut = max(window.rfind("\n\n"), window.rfind(". "),
                      window.rfind("\n"))
            if cut > chunk_size // 2:
                end = offset + cut + 1
        chunks.append((offset, text[offset:end]))
        offset = end
    # Identical chunks (repeated boilerplate, templates) are extracted once
    # and their spans remapped to every occurrence.
    unique = {}
    for offset, chunk in chunks:
        unique.setdefault(chunk, []).append(offset)

    def run(chunk):
        key = _cache_key(prompt, example_block, model, chunk)
        cache_path = os.path.join(CACHE_DIR, key + ".json")
        if use_cache and os.path.exists(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as fh:
                    cached = json.load(fh)
                if isinstance(cached, list):
                    return cached
            except (ValueError, OSError):
                pass  # corrupt cache entry: fall through and re-extract
        full_prompt = (
            f"{prompt}\nRules: extraction_text MUST be an exact quote from the "
            f"text, never paraphrased, never overlapping. Extract EVERY occurrence, do not skip any. Add attributes where "
            f"useful.{example_block}\n\nText:\n{chunk}"
        )
        items = ground(call_agy(full_prompt, model), chunk, 0)
        if use_cache:
            os.makedirs(CACHE_DIR, exist_ok=True)
            tmp_path = f"{cache_path}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(items, fh, ensure_ascii=False)
            os.replace(tmp_path, cache_path)
        return items

    unique_chunks = list(unique)
    if jobs <= 1 or len(unique_chunks) == 1:
        extracted = [run(chunk) for chunk in unique_chunks]
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            extracted = list(pool.map(run, unique_chunks))

    results = []
    for chunk, items in zip(unique_chunks, extracted):
        for offset in unique[chunk]:
            for item in items:
                clone = dict(item)
                if clone["grounded"]:
                    clone["char_start"] += offset
                    clone["char_end"] += offset
                results.append(clone)
    results.sort(key=lambda e: (e["char_start"] is None, e["char_start"] or 0))
    # Drop exact duplicates (same class and span), which chunk boundaries
    # and repeated model passes can produce.
    seen, deduped = set(), []
    for item in results:
        key = (item["extraction_class"], item["char_start"], item["char_end"],
               item["extraction_text"])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def write_html(text, extractions, path):
    """Write a self-contained HTML view with grounded spans highlighted."""
    spans = sorted((e for e in extractions if e["grounded"]),
                   key=lambda e: e["char_start"])
    parts, last = [], 0
    for item in spans:
        if item["char_start"] < last:
            continue
        parts.append(html.escape(text[last:item["char_start"]]))
        parts.append(
            f'<mark title="{html.escape(item["extraction_class"])}">'
            f'{html.escape(text[item["char_start"]:item["char_end"]])}</mark>'
        )
        last = item["char_end"]
    parts.append(html.escape(text[last:]))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            "<meta charset=utf-8><body style='font-family:sans-serif;"
            "white-space:pre-wrap;max-width:800px;margin:2em auto'>"
            + "".join(parts) + "</body>"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="lx",
        description="Extract structured data from unstructured text using the "
                    "agy CLI as the model. Spans are verified verbatim.")
    parser.add_argument("text", nargs="+",
                        help="input text file(s), or - for stdin")
    parser.add_argument("--prompt", required=True, help="extraction instruction")
    parser.add_argument("--examples",
                        help="JSON few-shot examples file: "
                             "[{text, extractions:[{extraction_class, "
                             "extraction_text, attributes}]}]")
    parser.add_argument("--model", default=None,
                        help="agy model name (default: agy's own default; "
                             "e.g. gemini-4-neon-high for reliability, "
                             "gemini-4-neon-low for speed)")
    parser.add_argument("--chunk", type=int, default=2000,
                        help="chunk size in characters (default 2000, small on purpose: recall over speed)")
    parser.add_argument("--jobs", type=int, default=4,
                        help="parallel chunk calls (default 4, 1 = sequential)")
    parser.add_argument("--out", default="extractions.jsonl",
                        help="output JSONL path (default extractions.jsonl)")
    parser.add_argument("--strict", action="store_true",
                        help="exit non-zero if any extraction is ungrounded")
    parser.add_argument("--no-cache", action="store_true",
                        help="ignore the on-disk result cache")
    parser.add_argument("--html", action="store_true",
                        help="also write an HTML highlight view next to --out")
    parser.add_argument("--version", action="version",
                        version=f"lx {__version__}")
    args = parser.parse_args(argv)

    examples = None
    if args.examples:
        examples = json.load(open(args.examples, encoding="utf-8"))

    if args.chunk < 500:
        parser.error("--chunk must be at least 500 characters")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    results = []
    texts = {}
    for path in args.text:
        if path == "-":
            text = sys.stdin.read()
        else:
            try:
                text = open(path, encoding="utf-8").read()
            except OSError as exc:
                raise SystemExit(f"cannot read {path}: {exc.strerror}")
        if not text.strip():
            print(f"warning: {path} is empty, skipped", file=sys.stderr)
            texts[path] = text
            continue
        texts[path] = text
        for item in extract(text, args.prompt, examples, args.model or None,
                            args.chunk, args.jobs, not args.no_cache):
            if len(args.text) > 1:
                item = {"source": path, **item}
            results.append(item)
    text = texts[args.text[0]]
    with open(args.out, "w", encoding="utf-8") as fh:
        for item in results:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    grounded = sum(1 for e in results if e["grounded"])
    print(f"{len(results)} extractions, {grounded} grounded verbatim, "
          f"{len(results) - grounded} not found in source -> {args.out}")
    if args.html:
        write_html(text, results, args.out + ".html")
        print(f"highlight view -> {args.out}.html")
    if args.strict and grounded < len(results):
        print("strict mode: ungrounded extractions present", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
