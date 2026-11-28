"""Download the public documents used by the retrieval eval.

The files are not committed to the repo. Each one is pinned by SHA-256, because
the expected pages and evidence in evals/dataset.json are only valid for that
exact version. If a publisher updates a file (the IRS revises Publication 463
every year), the hash check fails and the dataset entries for it must be
re-checked with evals/check_dataset.py.

Usage:
    python evals/download_docs.py            # download and verify
    python evals/download_docs.py --force    # download again, even if present
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

PUBLIC_DIR = Path(__file__).resolve().parent / "docs" / "public"
USER_AGENT = "nexus-rag-eval/1.0"


@dataclass(frozen=True)
class Source:
    filename: str
    url: str
    sha256: str
    license: str


SOURCES: list[Source] = [
    Source(
        filename="nist_csf_2.0.pdf",
        url="https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf",
        sha256="3c31f46fee98cac0c4323453e5109291a213b4de7fef8c058af9bf67f717433c",
        license="US federal government work (public domain)",
    ),
    Source(
        filename="irs_p463.pdf",
        url="https://www.irs.gov/pub/irs-pdf/p463.pdf",
        sha256="ddc3bb15e437bd65c37da2036debdae78c1a0bf5a080b19d5301c81f5ec5ae5d",
        license="US federal government work (public domain)",
    ),
    Source(
        filename="rfc6749_oauth2.txt",
        url="https://www.rfc-editor.org/rfc/rfc6749.txt",
        sha256="f204fc8661d6c92d2ec6e0b54808f961a9ad26e792f57f312d9528335519bd71",
        license="IETF Trust; copyright notice is kept inside the file",
    ),
    Source(
        filename="fastapi_dependencies.md",
        url="https://raw.githubusercontent.com/fastapi/fastapi/0.139.0/docs/en/docs/tutorial/dependencies/index.md",
        sha256="83319cc87297bb0959c5721a112133e6a3cd19900163c348a8ee6cf4818cd21f",
        license="MIT (see fastapi_LICENSE.txt)",
    ),
    Source(
        filename="fastapi_LICENSE.txt",
        url="https://raw.githubusercontent.com/fastapi/fastapi/0.139.0/LICENSE",
        sha256="4ec89ffc81485b97fec584b2d4a961032eeffe834453894fd9c1274906cc744e",
        license="MIT license text for fastapi_dependencies.md (not an eval document)",
    ),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _download(source: Source, target: Path) -> None:
    request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    target.write_bytes(data)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args()

    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0
    for source in SOURCES:
        target = PUBLIC_DIR / source.filename
        if args.force or not target.exists():
            print(f"download  {source.filename}")
            _download(source, target)
        actual = _sha256(target)
        if actual == source.sha256:
            print(f"ok        {source.filename}")
        else:
            failures += 1
            print(
                f"MISMATCH  {source.filename}\n"
                f"          expected {source.sha256}\n"
                f"          actual   {actual}\n"
                "          The publisher changed the file. Re-check its dataset entries."
            )
    print(f"\nFiles are in {PUBLIC_DIR}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
