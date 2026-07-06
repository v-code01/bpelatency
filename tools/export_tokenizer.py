"""Export the pieces of a byte-level BPE tokenizer that the C++ merge kernel needs, from a GGUF model
file into two plain text files under results/:

  results/vocab.tsv  - one line per token: <id>\t<token-string>   (the token string is the GPT-2
                       byte-remapped form exactly as stored in the GGUF, so it round-trips byte-for-byte)
  results/merges.tsv - one line per merge rule in rank order: <left>\t<right>   (rank == line number)

Keeping GGUF parsing in Python means the C++ benchmark reads only simple tables and stays focused on
the merge algorithm. Token strings can contain any byte except tab/newline after remapping; the GPT-2
remap maps every byte to a printable non-whitespace character, so tab and newline never appear inside a
token and are safe field/line separators.

Usage: python tools/export_tokenizer.py MODEL.gguf
"""
from __future__ import annotations

import os
import struct
import sys
from typing import BinaryIO

_STRING, _ARRAY = 8, 9
_SCALAR_WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_WANT = {"tokenizer.ggml.tokens", "tokenizer.ggml.merges"}


def _rstr(f: BinaryIO) -> bytes:
    return f.read(struct.unpack("<Q", f.read(8))[0])


def _rscalar(f: BinaryIO, t: int) -> bytes:
    return _rstr(f) if t == _STRING else f.read(_SCALAR_WIDTH[t])


def read_arrays(path: str) -> tuple[list[bytes], list[bytes]]:
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        f.read(4)  # version
        f.read(8)  # tensor count
        n_kv = struct.unpack("<Q", f.read(8))[0]
        found: dict[str, list[bytes]] = {}
        for _ in range(n_kv):
            key = _rstr(f).decode("utf-8", "replace")
            vtype = struct.unpack("<I", f.read(4))[0]
            if vtype == _ARRAY:
                et = struct.unpack("<I", f.read(4))[0]
                ln = struct.unpack("<Q", f.read(8))[0]
                if key in _WANT:
                    found[key] = [_rscalar(f, et) for _ in range(ln)]
                else:
                    for _ in range(ln):
                        _rscalar(f, et)
            else:
                _rscalar(f, vtype)
            if len(found) == len(_WANT):
                break
    return found["tokenizer.ggml.tokens"], found["tokenizer.ggml.merges"]


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: export_tokenizer.py MODEL.gguf", file=sys.stderr)
        return 2
    tokens, merges = read_arrays(argv[1])
    os.makedirs("results", exist_ok=True)
    with open("results/vocab.tsv", "w", encoding="utf-8") as f:
        for i, t in enumerate(tokens):
            s = t.decode("utf-8")
            assert "\t" not in s and "\n" not in s, "remapped token must not contain tab/newline"
            f.write(f"{i}\t{s}\n")
    with open("results/merges.tsv", "w", encoding="utf-8") as f:
        for m in merges:
            left, right = m.decode("utf-8").split(" ")
            f.write(f"{left}\t{right}\n")
    print(f"exported {len(tokens)} tokens, {len(merges)} merges to results/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
