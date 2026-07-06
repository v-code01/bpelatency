# Adversarial review: bpelatency

A skeptic's pass over the claims, and why each survives.

## "You benchmarked a strawman naive implementation you wrote to lose."
The naive algorithm is the textbook per-piece BPE loop - repeatedly merge the lowest-rank adjacent pair
- and it is validated to produce exactly the reference tokenizer's ids. It is not a strawman; it is what
a straightforward implementation does, and real tokenizers have shipped it. The comparison is between
two *correct* implementations, and the study's own headline is that this naive loop is the right default
for real input - hardly a rigged fight.

## "Nanoseconds on repeated identical characters are meaningless microbenchmarks."
The synthetic ladder exists to extract the scaling exponent, which is a machine-independent property:
naive fits L^2.0 and heap L^1.1 across three orders of magnitude in length. The absolute times are
reported as machine-specific and the real-text section grounds the numbers in actual content. The
exponent, not the nanosecond count, is the claim.

## "The quadratic can never happen because pre-tokenization keeps pieces short."
That is exactly claim 2, and the study makes it itself: on English/code/JSON the median piece is 2-5
bytes and the quadratic never bites. But "pieces are short" is a property of *typical* input, not a
guarantee. The qwen2 pre-tokenizer matches a run of punctuation, or a run of one repeated letter, as a
*single* piece of unbounded length - and those are the pieces the ladder shows blowing up. A caller who
assumes all pieces are short is exposed to a crafted-input latency tail.

## "Maybe it is just length, and long pieces are slow for any reason."
The digit control answers this directly. A digit run is just as long as the punctuation run but barely
merges (Qwen keeps digits near one token each), and there the naive algorithm stays linear (exponent
1.01) with no crossover. Same length, different merge count, different scaling - so the driver is merge
count, which is the mechanism the O(L^2) analysis predicts.

## "The heap might be producing different tokens, so the comparison is apples-to-oranges."
Every benchmarked piece is passed through both algorithms and their ids are asserted equal before timing
(and the whole pipeline is checked against llama.cpp's /tokenize on a real corpus). A divergence fails
the run. The two algorithms are token-for-token identical; only their cost differs.

## "verify.py just reprints analyze.py's numbers."
verify.py re-reads the raw per-piece timings and recomputes the log-log exponents, the crossover, and
the real-text medians with its own least-squares and its own median, sharing no code with analyze.py. It
independently re-derives every asserted verdict.

## "You excluded pre-tokenization to make the effect look bigger."
Pre-tokenization is O(L) and is the same for both algorithms, so including it would only add a common
linear term and shrink the *ratio* - it cannot manufacture the quadratic. Excluding it isolates the
merge step, which is the term under study, and the exclusion is stated up front.

## Pre-registration honesty
All five predictions were committed before the benchmark and PREREG.md is unedited. They include the
non-obvious control prediction (P5) that the digit run stays linear, which is the one that turns a "long
things are slow" observation into a mechanism.
