# bpelatency: the quadratic cost of naive BPE merging, and where it bites

Per-piece latency of two byte-level-BPE merge algorithms that produce identical token ids: a naive rescan (find the globally lowest-rank adjacent pair each step) and a heap (a priority queue of candidate merges over a linked list). Timed in C++; pre-tokenization is excluded so these are pure merge costs.

## Synthetic scaling ladder (single pieces of controlled length)

   kind     naive slope   heap slope   crossover L   naive/heap @ L=1024
   ------   -----------   ----------   -----------   -------------------
   punct           2.02         1.17            16                48.0x
   alpha           2.03         1.11            16                57.5x
   digit           1.01         0.92          none                 0.8x

The two mergeable kinds (punctuation and letter runs) scale as naive ~L^2, heap ~L^1.1 - the expected O(L^2) vs O(L log L). Their naive/heap ratio grows without bound with length (tens of x by L=1024). The digit run is the control: it barely merges, so even naive stays ~linear (slope ~1) and there is no crossover - the quadratic is driven by the number of MERGES, not the raw length.

## Real text by content type (pre-tokenized pieces)

   content   pieces   median len   max len   naive median   heap median
   -------   ------   ----------   -------   ------------   -----------
   english       88            5        14          146ns         208ns
   code         117            4        15           83ns         166ns
   json         751            2         6            0ns          83ns

Real prose, code, and JSON are dominated by short pieces (median 2-5 bytes, max ~15): pre-tokenization caps piece length, so the merge is always in the cheap region and naive is if anything faster than heap (lower constant, no heap bookkeeping). The quadratic never bites ordinary text.

## findings

1. Naive BPE merging is O(L^2) in piece length (fitted exponent 2.02 / 2.03); the heap is near-linear (1.17 / 1.11).
2. In the common case - real text, short pieces - naive is as fast or faster than heap, so the simple algorithm is the right default for ordinary input.
3. But a single long, mergeable piece (a run of punctuation or repeated letters) drives naive tens of x slower than heap by L=1024 and the gap keeps growing - a crafted-input latency tail in request preprocessing that the heap removes. Crossover at L=16.
4. The digit control isolates the cause: long but non-mergeable pieces stay linear even for naive, so it is merge count, not length, that triggers the quadratic.

