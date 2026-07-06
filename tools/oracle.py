"""Differential oracle for the C++ BPE kernel. Builds a corpus of real text spanning several content
types, pre-tokenizes each text into pieces with the validated qwen2 regex, feeds the pieces to the C++
encoder (which also checks naive == heap internally), concatenates the ids per text, and compares them
to the reference tokenizer (llama.cpp /tokenize). Exits non-zero on any mismatch.

The pre-tokenizer regex and byte remap here are validated by construction: if any text's concatenated
C++ ids disagree with the reference over the whole corpus, the run fails. This is what lets the C++
merge kernel be trusted as correct without re-deriving the reference.

Usage: python tools/oracle.py [TOKENIZE_URL]   (default http://127.0.0.1:8081/tokenize)
"""
from __future__ import annotations

import json
import subprocess
import sys
import urllib.request

import regex as re

# The qwen2 pre-tokenizer, as used by llama.cpp (GPT-2 family with Unicode letter/number classes).
_PAT = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def corpus() -> list[str]:
    """A spread of content types, including the long-piece classes that stress the merge cost."""
    return [
        "The quick brown fox jumps over the lazy dog near the riverbank at dawn.",
        "def tokenize(text: str) -> list[int]:\n    return [vocab[t] for t in bpe(text)]",
        '{"name": "widget", "price": 12.5, "tags": ["a", "b"], "in_stock": true, "n": null}',
        "Order 4471 shipped 2024-11-03; invoice #A-99821 total $12,345.67 (net 30).",
        "https://example.com/api/v2/users?id=42&sort=desc&fields=name,email,created_at",
        "1234567890" * 8,  # a long digit run: one \p{N} piece -> long symbol sequence
        "----------------------------------------====================",  # long punctuation run
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",  # long letter run
        "Mixed 42 tokens, some_code(), and https://x.io plus 3.14159 and END.",
        "Contact: john.doe+test@example.co.uk or call +1-800-555-0199 today!",
    ]


def reference_ids(text: str, url: str) -> list[int]:
    req = urllib.request.Request(
        url, data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        obj = json.loads(r.read())
    return [int(t) for t in obj["tokens"]]


def main(argv: list[str]) -> int:
    url = argv[1] if len(argv) > 1 else "http://127.0.0.1:8081/tokenize"
    texts = corpus()
    # Flatten to pieces, remembering how many pieces each text produced.
    all_pieces: list[str] = []
    counts: list[int] = []
    for t in texts:
        pcs = _PAT.findall(t)
        counts.append(len(pcs))
        all_pieces.extend(pcs)
    pieces_file = "results/oracle_pieces.bin"
    with open(pieces_file, "wb") as f:
        for p in all_pieces:
            assert "\0" not in p, "a piece must not contain NUL (the separator)"
            f.write(p.encode("utf-8"))
            f.write(b"\0")
    proc = subprocess.run(
        ["bin/encode_cli", "results/vocab.tsv", "results/merges.tsv", pieces_file],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        print(f"encode_cli failed: {proc.stderr}", file=sys.stderr)
        return 1
    lines = proc.stdout.splitlines()
    if len(lines) != len(all_pieces):
        print(f"expected {len(all_pieces)} output lines, got {len(lines)}", file=sys.stderr)
        return 1
    cpp_ids = [[int(x) for x in ln.split()] if ln else [] for ln in lines]

    ok = True
    idx = 0
    for t, c in zip(texts, counts):
        mine = [i for k in range(c) for i in cpp_ids[idx + k]]
        idx += c
        ref = reference_ids(t, url)
        match = mine == ref
        ok = ok and match
        label = t[:44].replace("\n", " ")
        print(f"  {'OK  ' if match else 'MISS'} {len(mine):>3} ids  {label!r}")
        if not match:
            print(f"     mine[:16]={mine[:16]}")
            print(f"     ref [:16]={ref[:16]}")
    if ok:
        print(f"ORACLE OK: C++ BPE (naive == heap) matches the reference tokenizer on all "
              f"{len(texts)} texts.")
        return 0
    print("ORACLE FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
