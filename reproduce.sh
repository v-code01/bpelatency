#!/usr/bin/env bash
# Regenerate the bpelatency study end to end.
# Usage: ./reproduce.sh MODEL.gguf [TOKENIZE_URL]
#   MODEL.gguf     - a Qwen2.5 (byte-level BPE) GGUF to export the tokenizer tables from
#   TOKENIZE_URL   - a running llama.cpp /tokenize endpoint for the differential oracle
#                    (default http://127.0.0.1:8081/tokenize; the oracle is skipped if unreachable)
set -euo pipefail
cd "$(dirname "$0")"
. .venv/bin/activate
MODEL="${1:?usage: ./reproduce.sh MODEL.gguf [TOKENIZE_URL]}"
URL="${2:-http://127.0.0.1:8081/tokenize}"

make >/dev/null
python tools/export_tokenizer.py "$MODEL"

if curl -s -m 3 "${URL%/tokenize}/health" >/dev/null 2>&1; then
    echo "== differential oracle vs reference tokenizer =="
    python tools/oracle.py "$URL"
else
    echo "== oracle skipped (no reachable tokenizer at $URL); C++ still self-checks naive==heap =="
fi

python tools/run_bench.py 400
python tools/analyze.py
python tools/verify.py
echo "regenerated; see bench_results/frontier.md"
