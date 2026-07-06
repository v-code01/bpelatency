# bpelatency: the quadratic cost of naive BPE merging, and where it bites

Tokenization runs on the hot path of every inference request - it is part of the time to first token.
The core of a byte-level BPE tokenizer is, per pre-tokenized piece, a loop that repeatedly merges the
adjacent symbol pair with the lowest merge rank. The textbook way to write that loop rescans the whole
piece each step, which is O(L^2) in the piece length L. This measures when that quadratic actually
costs anything, using a real tokenizer (Qwen2.5) and two implementations that produce **identical**
token ids - a naive rescan and a heap - so the only difference is asymptotic cost.

Correctness is not assumed: both algorithms are checked against llama.cpp's reference tokenizer on a
real corpus (a differential oracle), and against each other on every piece including 5000 randomized
ones. The C++ merge kernel matches the reference exactly.

## Pre-registration

Five predictions were committed to git (`PREREG.md`) before benchmarking: (P1) naive is O(L^2), heap
sub-quadratic; (P2) naive wins the common case (short real pieces); (P3) a crossover exists in [8, 64];
(P4) real text is short-piece dominated; (P5) merge count, not length, drives the quadratic. **All five
held.**

## Results

**Synthetic scaling ladder** - single pre-tokenizer pieces of controlled length:

```
 kind     naive slope   heap slope   crossover L   naive/heap @ L=1024
 punct        2.02          1.17          16              48.0x
 alpha        2.03          1.11          16              57.5x
 digit        1.01          0.92         none              0.8x
```

The two mergeable kinds - a punctuation run and a repeated-letter run, both of which BPE collapses
heavily - scale as **naive ~ L^2.0, heap ~ L^1.1**: exactly the O(L^2) vs O(L log L) you would predict.
Their naive/heap ratio grows without bound with length, reaching 48-58x by L=1024 (a single ~1 KB
piece takes the naive merger ~6.0 ms versus ~124 us for the heap). The **digit run is the control**: it
barely merges, so even the naive algorithm stays linear (slope 1.01) and never crosses over - proof
that the quadratic is driven by the number of merges performed, not the raw length.

**Real text** - pieces from the qwen2 pre-tokenizer:

```
 content   pieces   median len   max len   naive median   heap median
 english      88         5          14         146 ns         208 ns
 code        117         4          15          83 ns         166 ns
 json        751         2           6           0 ns          83 ns
```

Ordinary prose, code, and JSON are dominated by short pieces (median 2-5 bytes, longest ~15): the
pre-tokenizer caps piece length, so merging always runs in the cheap region, and the naive algorithm is
if anything **faster** than the heap there (lower constant, no priority-queue bookkeeping). For real
input, the simple algorithm is the right default.

## The one-line finding

Naive per-piece BPE merging is O(L^2), but pre-tokenization normally caps piece length so short real
text never pays for it - and the naive loop is actually the faster choice there. The quadratic only
appears when a *single* piece is both long and highly mergeable (a run of punctuation or repeated
characters), where it runs tens of times slower than a heap and the gap keeps growing with length: a
crafted-input latency tail in request preprocessing that a heap-based merger removes without hurting the
common case.

## Reproduce

```
./reproduce.sh MODEL.gguf [TOKENIZE_URL]   # export tables, differential oracle, bench, analyze, verify
./scripts/gate.sh                          # C++ -Werror build + tests, ruff, mypy, ASCII, leak, verify
```

`reproduce.sh` exports the tokenizer tables from the GGUF, runs the differential oracle against a
running llama.cpp `/tokenize` endpoint (if reachable), benchmarks, and verifies. The gate needs neither
the model nor a server: the C++ tests are self-contained, and `tools/verify.py` recomputes the scaling
exponents, the crossover, and the real-text medians from the committed `results/bench.jsonl` with its
own arithmetic, sharing no code with `analyze.py`.

## Limitations and falsifiers

- One tokenizer (Qwen2.5, byte-level BPE), one machine, one compiler at `-O3 -march=native`. Absolute
  nanoseconds and the exact crossover (L=16 here) are machine-specific; the scaling exponents and the
  qualitative picture are not.
- The naive algorithm's constant includes growing-string concatenation on each merge, which is part of
  why real implementations that keep this loop still perform acceptably on short pieces; the point is
  the asymptotic blow-up on long mergeable pieces, not a claim that naive is unusable.
- Pre-tokenization cost is deliberately excluded (it is O(L) and not the interesting term); the study is
  about the merge step.
- The real-text absolute latencies are sub-100 ns per piece (some reported as 0 ns) and sit at the
  steady_clock timer-resolution floor, so on that table only the ORDERING (naive <= heap) is meaningful,
  not the absolute nanoseconds; the ordering claim stands.
- **Falsifier (triggered against a strawman):** if the digit control had also gone quadratic, the cause
  would be length, not merge count; it stays linear (slope 1.01), so the cause is merge count.

MIT licensed. The oracle is exact agreement with llama.cpp's tokenizer plus naive == heap on every
piece; timing is minimum-over-reps monotonic-clock latency. No LLM judgement.
