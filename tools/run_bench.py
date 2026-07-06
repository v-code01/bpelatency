"""Drive the C++ merge benchmark and collect per-piece latencies into results/bench.jsonl.

Two families of input:
  * synthetic scaling ladder - single pre-tokenizer pieces of controlled length, to trace how naive and
    heap merging scale. Three kinds: a punctuation run and a letter run (both highly mergeable, so the
    merge count grows with length - the quadratic case) and a digit run (barely mergeable - the flat
    control that stays near-linear even for naive).
  * real text by content type - English prose, source code, and JSON, pre-tokenized with the validated
    qwen2 regex, to show the realistic piece-length distribution and that ordinary text is dominated by
    short pieces where the quadratic never bites.

The C++ side checks naive == heap on every piece, so any algorithmic divergence fails the run.

Usage: python tools/run_bench.py [REPS]   (default 400)
"""
from __future__ import annotations

import json
import subprocess
import sys

import regex as re

_PAT = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)

_LADDER = [2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]


def _run_bench(pieces: list[str], reps: int) -> list[tuple[int, float, float, int]]:
    """Feed pieces (NUL-separated) to bin/bench; return (bytes, naive_ns, heap_ns, n_ids) per piece."""
    blob = b"".join(p.encode("utf-8") + b"\0" for p in pieces)
    with open("results/_pieces.bin", "wb") as f:
        f.write(blob)
    proc = subprocess.run(
        ["bin/bench", "results/vocab.tsv", "results/merges.tsv", "results/_pieces.bin", str(reps)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"bench failed: {proc.stderr}")
    rows = []
    for ln in proc.stdout.splitlines():
        b, nn, hn, k = ln.split("\t")
        rows.append((int(b), float(nn), float(hn), int(k)))
    return rows


def _real_corpus() -> dict[str, str]:
    english = (
        "The tokenizer sits on the hot path of every inference request, so its latency is part of the "
        "time to first token. Most natural language is split into short word pieces, and each piece is "
        "merged independently. Because the pieces are short, the cost of merging any one of them is "
        "small, and the choice of merge algorithm barely matters for ordinary prose. The interesting "
        "behaviour appears only at the tail, where a single piece can be very long."
    )
    code = (
        "def encode(text: str, vocab: dict[str, int], ranks: dict[tuple[str, str], int]) -> list[int]:\n"
        "    pieces = pretokenize(text)\n"
        "    out: list[int] = []\n"
        "    for piece in pieces:\n"
        "        symbols = [BYTE_TO_UNICODE[b] for b in piece.encode('utf-8')]\n"
        "        while len(symbols) > 1:\n"
        "            pair = min_rank_pair(symbols, ranks)\n"
        "            if pair is None:\n"
        "                break\n"
        "            symbols = merge(symbols, pair)\n"
        "        out.extend(vocab[s] for s in symbols)\n"
        "    return out\n"
    )
    js = json.dumps(
        {"users": [{"id": i, "name": f"user{i}", "active": bool(i % 2), "score": i * 1.5}
                   for i in range(20)], "meta": {"total": 20, "page": 1, "sort": "id"}},
        indent=2,
    )
    return {"english": english, "code": code, "json": js}


def main(argv: list[str]) -> int:
    reps = int(argv[1]) if len(argv) > 1 else 400
    out: list[dict[str, object]] = []

    kinds = {"punct": "-", "alpha": "a", "digit": "1"}
    for kind, ch in kinds.items():
        pieces = [ch * length for length in _LADDER]
        for (b, nn, hn, k), length in zip(_run_bench(pieces, reps), _LADDER):
            out.append({"family": "synthetic", "kind": kind, "bytes": b, "len": length,
                        "n_ids": k, "naive_ns": nn, "heap_ns": hn})

    for ctype, text in _real_corpus().items():
        pieces = _PAT.findall(text)
        for b, nn, hn, k in _run_bench(pieces, max(reps, 400)):
            out.append({"family": "real", "kind": ctype, "bytes": b, "len": b,
                        "n_ids": k, "naive_ns": nn, "heap_ns": hn})

    with open("results/bench.jsonl", "w") as f:
        for row in out:
            f.write(json.dumps(row) + "\n")
    n_syn = sum(1 for r in out if r["family"] == "synthetic")
    n_real = sum(1 for r in out if r["family"] == "real")
    print(f"wrote results/bench.jsonl ({n_syn} synthetic + {n_real} real pieces, reps={reps})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
