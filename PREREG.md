# Pre-registration: bpelatency

Committed to git BEFORE the benchmark was run. Not edited afterward.

## What is measured

The per-piece latency of two byte-level-BPE merge algorithms that produce identical token ids:

- **naive** - each step rescans all adjacent symbol pairs to find the globally lowest merge rank, merges
  the leftmost such pair, and repeats. The textbook per-piece BPE loop.
- **heap** - a priority queue of candidate merges over a doubly linked list of symbols.

Both are validated to match llama.cpp's reference tokenizer exactly (a differential oracle over a real
corpus), so this compares two correct implementations that differ only in asymptotic cost. Timing is in
C++, minimum over repetitions, with pre-tokenization excluded so the measured region is pure merging.
The question: how does merge cost scale with the length L of a pre-tokenized piece, and does that ever
matter for request-preprocessing latency (the tokenization step sits on the time-to-first-token path)?

## Predictions

**P1 - Naive is quadratic; heap is sub-quadratic.** On highly mergeable pieces (long runs of one
character that BPE collapses), the naive algorithm's log-log scaling exponent in L is ~2 (predict in
[1.8, 2.2]); the heap's is sub-quadratic (predict <= 1.4). *Falsifier:* naive exponent < 1.7, or heap
exponent > 1.4.

**P2 - The simple algorithm wins the common case.** On real text - which is dominated by short pieces -
the naive algorithm is no slower than the heap at the median (its lower constant beats the heap's
bookkeeping). *Falsifier:* heap median strictly faster than naive median on real text.

**P3 - There is a crossover length.** For mergeable pieces the heap overtakes naive beyond some length
L\*, and I predict L\* lies in [8, 64]. *Falsifier:* no crossover, or one outside that range.

**P4 - Real text is short-piece dominated.** The pre-tokenizer caps piece length, so English, code, and
JSON all have a median pre-tokenized piece length below 8 bytes. *Falsifier:* any of the three with
median piece length >= 8 bytes.

**P5 - Merge count, not length, drives the quadratic (control).** A long but barely-mergeable piece (a
digit run, which stays near one token per digit) keeps the naive algorithm near-linear. Predict the
naive exponent on the digit control is <= 1.3 and there is no crossover. *Falsifier:* naive digit
exponent > 1.3, or a crossover appears.

## Commitment

P1, P3, P5 are the quantitative bets I am least sure of (exact exponents and crossover). Whatever the
benchmark shows is reported as-is, including any prediction the exact numbers contradict.
