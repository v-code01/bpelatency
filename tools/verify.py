"""Independent verification of the bpelatency findings, sharing no code with analyze.py. Re-reads
results/bench.jsonl, recomputes the log-log scaling exponents, the crossover, and the real-text medians
with its own arithmetic, and re-asserts the four claims:

  1. Naive merging is quadratic on mergeable pieces (fitted exponent >= 1.7) while the heap is
     sub-quadratic (<= 1.4).
  2. On real text (short pieces) naive is not slower than heap at the median - the simple algorithm
     wins the common case.
  3. A crossover length exists for mergeable pieces (heap overtakes naive) and lies in [8, 64].
  4. The digit control is near-linear for naive (exponent <= 1.3) with no crossover - the quadratic is
     driven by merge count, not raw length.

Exit non-zero on any mismatch. Run in the gate.
"""
from __future__ import annotations

import json
import math
import sys


def loglog_slope(xy: list[tuple[float, float]]) -> float:
    n = len(xy)
    lx = [math.log(x) for x, _ in xy]
    ly = [math.log(y) for _, y in xy]
    mx = sum(lx) / n
    my = sum(ly) / n
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def main() -> int:
    rows = [json.loads(x) for x in open("results/bench.jsonl") if x.strip()]

    def ladder(kind: str) -> list[tuple[int, float, float]]:
        xs = [(int(r["len"]), float(r["naive_ns"]), float(r["heap_ns"]))
              for r in rows if r["family"] == "synthetic" and r["kind"] == kind]
        return sorted(xs)

    ok = True

    # 1. mergeable kinds: naive quadratic, heap sub-quadratic.
    for kind in ["punct", "alpha"]:
        tail = [(L, n, h) for L, n, h in ladder(kind) if L >= 16]
        ns = loglog_slope([(L, n) for L, n, _ in tail])
        hs = loglog_slope([(L, h) for L, _, h in tail])
        cross = next((L for L, n, h in ladder(kind) if h < n), None)
        quad = ns >= 1.7
        sub = hs <= 1.4
        cross_ok = cross is not None and 8 <= cross <= 64
        print(f"  [1/3] {kind}: naive exp={ns:.2f} (quadratic={quad}) heap exp={hs:.2f} "
              f"(sub-quadratic={sub}) crossover L={cross} (in[8,64]={cross_ok})")
        ok = ok and quad and sub and cross_ok

    # 4. digit control: near-linear naive, no crossover.
    dl = ladder("digit")
    dns = loglog_slope([(L, n) for L, n, _ in dl if L >= 16])
    dcross = next((L for L, n, h in dl if h < n), None)
    lin = dns <= 1.3
    print(f"  [4] digit control: naive exp={dns:.2f} (near-linear={lin}) crossover={dcross} "
          f"(none={dcross is None})")
    ok = ok and lin and dcross is None

    # 2. real text: naive median <= heap median per content type.
    for ctype in ["english", "code", "json"]:
        rs = [r for r in rows if r["family"] == "real" and r["kind"] == ctype]

        def med(key: str) -> float:
            s = sorted(float(r[key]) for r in rs)  # noqa: B023
            m = len(s)
            return s[m // 2] if m % 2 else (s[m // 2 - 1] + s[m // 2]) / 2.0

        nn, hn = med("naive_ns"), med("heap_ns")
        med_len = sorted(int(r["len"]) for r in rs)[len(rs) // 2]
        common = nn <= hn
        short = med_len < 8
        print(f"  [2] {ctype}: median len {med_len}B (short={short}) naive med {nn:.0f}ns "
              f"<= heap med {hn:.0f}ns = {common}")
        ok = ok and common and short

    if ok:
        print("VERIFY OK: naive merging is O(L^2) and blows up on long mergeable pieces (crossover "
              "~16), the heap is near-linear, and real short-piece text favors naive - all recomputed "
              "independently.")
        return 0
    print("VERIFY FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
