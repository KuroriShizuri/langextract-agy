#!/usr/bin/env python3
"""lx - structured extraction from unstructured text, powered by the agy CLI.

A LangExtract-style CLI that uses the local `agy` agent as its model instead
of a cloud API key. Every extraction is verified in code: the extracted text
must be an exact quote from the source, and its character span is recorded.
Extractions that cannot be found verbatim are flagged, never silently dropped.
"""
import argparse
import html
import json
import os
import subprocess
import sys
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


def call_agy(prompt, model=None, timeout=600, effort="low"):
    """Run one agy turn with enforced structured output; return extraction dicts."""
    cmd = [AGY, "-p", prompt, "--output-format", "json",
           "--json-schema", json.dumps(SCHEMA), "--effort", effort]
    if model:
        cmd += ["--model", model]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        raise SystemExit(f"agy binary not found at {AGY}; set AGY_BIN to its path")
    except subprocess.TimeoutExpired:
        raise SystemExit(f"agy timed out after {timeout}s")
    if proc.returncode != 0:
        raise SystemExit(f"agy failed (exit {proc.returncode}): {proc.stderr[-500:]}")
    try:
        payload = _find_extractions(json.loads(proc.stdout))
    except ValueError:
        payload = None
    if not payload:
        raise SystemExit("agy output did not contain an 'extractions' payload")
    return payload["extractions"]


def ground(extractions, chunk, offset):
    """Verify each extraction is a verbatim quote; record its global span."""
    for item in extractions:
        text = item.get("extraction_text", "")
        pos = chunk.find(text) if text else -1
        item["char_start"] = offset + pos if pos >= 0 else None
        item["char_end"] = offset + pos + len(text) if pos >= 0 else None
        item["grounded"] = pos >= 0
    return extractions


def extract(text, prompt, examples=None, model="gemini-4-neon-low",
            chunk_size=12000, jobs=4):
    """Extract from full text, chunking long documents. Returns list of dicts."""
    example_block = ""
    if examples:
        example_block = "\nExamples:\n" + json.dumps(examples, ensure_ascii=False)
    chunks = [(offset, text[offset:offset + chunk_size])
              for offset in range(0, len(text), chunk_size)]

    def run(pair):
        offset, chunk = pair
        full_prompt = (
            f"{prompt}\nRules: extraction_text MUST be an exact quote from the "
            f"text, never paraphrased, never overlapping. Add attributes where "
            f"useful.{example_block}\n\nText:\n{chunk}"
        )
        return ground(call_agy(full_prompt, model), chunk, offset)

    if jobs <= 1 or len(chunks) == 1:
        per_chunk = [run(pair) for pair in chunks]
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            per_chunk = list(pool.map(run, chunks))
    return [item for chunk_items in per_chunk for item in chunk_items]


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
    parser.add_argument("text", help="input text file, or - for stdin")
    parser.add_argument("--prompt", required=True, help="extraction instruction")
    parser.add_argument("--examples",
                        help="JSON few-shot examples file: "
                             "[{text, extractions:[{extraction_class, "
                             "extraction_text, attributes}]}]")
    parser.add_argument("--model", default="gemini-4-neon-low",
                        help="agy model name (default gemini-4-neon-low; "
                             "pass empty string for agy's default)")
    parser.add_argument("--chunk", type=int, default=12000,
                        help="chunk size in characters (default 12000)")
    parser.add_argument("--jobs", type=int, default=4,
                        help="parallel chunk calls (default 4, 1 = sequential)")
    parser.add_argument("--out", default="extractions.jsonl",
                        help="output JSONL path (default extractions.jsonl)")
    parser.add_argument("--html", action="store_true",
                        help="also write an HTML highlight view next to --out")
    parser.add_argument("--version", action="version",
                        version=f"lx {__version__}")
    args = parser.parse_args(argv)

    text = sys.stdin.read() if args.text == "-" else \
        open(args.text, encoding="utf-8").read()
    examples = None
    if args.examples:
        examples = json.load(open(args.examples, encoding="utf-8"))

    results = extract(text, args.prompt, examples, args.model or None,
                      args.chunk, args.jobs)
    with open(args.out, "w", encoding="utf-8") as fh:
        for item in results:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    grounded = sum(1 for e in results if e["grounded"])
    print(f"{len(results)} extractions, {grounded} grounded verbatim, "
          f"{len(results) - grounded} not found in source -> {args.out}")
    if args.html:
        write_html(text, results, args.out + ".html")
        print(f"highlight view -> {args.out}.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
