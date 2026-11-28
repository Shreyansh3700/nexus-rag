"""Validate evals/dataset.json against the real documents.

For every target, this script parses and chunks the files with the same code
that Nexus uses at ingestion time (src.documents.parser and chunker). It then
checks that each evidence string appears inside at least one chunk of the
listed files, on one of the listed pages. If evidence only exists across a
chunk boundary, retrieval can never match it, so the check fails.

Run it after you add questions or after a document changes.

Usage:
    python evals/check_dataset.py
"""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
logging.disable(logging.CRITICAL)

from src.documents.chunker import chunk_units  # noqa: E402
from src.documents.parser import parse_file  # noqa: E402

EVALS_DIR = ROOT / "evals"
DOC_DIRS = [EVALS_DIR / "docs" / "public", EVALS_DIR / "docs" / "own"]
VALID_TYPES = {"fact", "keyword", "paraphrase", "version", "multi", "unanswerable"}


def normalize(text: str) -> str:
    """Collapse all whitespace. The eval runner must use the same rule."""
    return re.sub(r"\s+", " ", text).strip()


def find_file(name: str) -> Path | None:
    for directory in DOC_DIRS:
        path = directory / name
        if path.exists():
            return path
    return None


def load_chunks(name: str, cache: dict) -> list[tuple[int | None, str]] | None:
    if name not in cache:
        path = find_file(name)
        if path is None:
            cache[name] = None
        else:
            chunks = chunk_units(parse_file(name, path.read_bytes()))
            cache[name] = [(chunk.page, normalize(chunk.text)) for chunk in chunks]
    return cache[name]


def check_target(target: dict, cache: dict) -> list[str]:
    errors: list[str] = []
    pages = target.get("pages")
    evidence = [normalize(item) for item in target["evidence"]]
    for name in target["files"]:
        chunks = load_chunks(name, cache)
        if chunks is None:
            errors.append(f"file not found: {name} (run download_docs.py and build_handbook.py)")
            continue
        found = any(
            (pages is None or page in pages) and any(item in text for item in evidence)
            for page, text in chunks
        )
        if not found:
            errors.append(f"evidence not in any single chunk of {name} pages={pages}: {evidence[0][:70]!r}")
    return errors


def main() -> int:
    dataset = json.loads((EVALS_DIR / "dataset.json").read_text(encoding="utf-8"))
    cache: dict = {}
    seen_ids: set[str] = set()
    failures = 0
    counts: dict[str, int] = {}

    for question in dataset["questions"]:
        qid = question["id"]
        errors: list[str] = []
        if qid in seen_ids:
            errors.append("duplicate id")
        seen_ids.add(qid)
        qtype = question["type"]
        counts[qtype] = counts.get(qtype, 0) + 1
        if qtype not in VALID_TYPES:
            errors.append(f"unknown type {qtype!r}")
        if qtype == "unanswerable" and question["targets"]:
            errors.append("unanswerable questions must have no targets")
        if qtype != "unanswerable" and not question["targets"]:
            errors.append("answerable questions need at least one target")
        for target in question["targets"]:
            errors.extend(check_target(target, cache))

        if errors:
            failures += 1
            print(f"FAIL {qid}")
            for error in errors:
                print(f"     {error}")
        else:
            print(f"ok   {qid}")

    total = len(dataset["questions"])
    summary = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
    print(f"\n{total - failures}/{total} questions valid ({summary})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
