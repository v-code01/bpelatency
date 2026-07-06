"""Turn results/bench.jsonl into the bpelatency findings (bench_results/frontier.md).

For the synthetic ladder it fits the log-log scaling exponent of each algorithm (naive and heap) on the
asymptotic tail, reports the crossover length where heap overtakes naive, and the naive/heap ratio at
the longest length. For real text it reports the piece-length distribution and median latency per
content type. Pure derivation over the recorded timings; no timing here.
"""
from __future__ import annotations

import json
import math
import os
import sys

MERGEABLE = ["punct", "alpha"]
FIT_MIN_LEN = 16  # fit the exponent on the asymptotic tail, past the fixed-overhead region


def _load(path: str) -> list[dict[str, object]]:
    return [json.loads(x) for x in open(path) if x.strip()]


def _f(v: object) -> float:
    assert isinstance(v, (int, float))
    return float(v)


def _slope(pts: list[tuple[float, float]]) -> float:
    """Least-squares slope of log(y) vs log(x)."""
    lx = [math.log(x) for x, _ in pts]
    ly = [math.log(y) for _, y in pts]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return num / den


def _synthetic(rows: list[dict[str, object]], kind: str) -> list[tuple[int, float, float, int]]:
    xs = [(int(_f(r["len"])), _f(r["naive_ns"]), _f(r["heap_ns"]), int(_f(r["n_ids"])))
          for r in rows if r["family"] == "synthetic" and r["kind"] == kind]
    return sorted(xs)


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def main() -> int:
    path = "results/bench.jsonl"
    if not os.path.exists(path):
        print(f"MISSING {path}", file=sys.stderr)
        return 1
    rows = _load(path)
    lines = [
        "# bpelatency: the quadratic cost of naive BPE merging, and where it bites",
        "",
        "Per-piece latency of two byte-level-BPE merge algorithms that produce identical token ids: a "
        "naive rescan (find the globally lowest-rank adjacent pair each step) and a heap (a priority "
        "queue of candidate merges over a linked list). Timed in C++; pre-tokenization is excluded so "
        "these are pure merge costs.",
        "",
        "## Synthetic scaling ladder (single pieces of controlled length)",
        "",
        "   kind     naive slope   heap slope   crossover L   naive/heap @ L=1024",
        "   ------   -----------   ----------   -----------   -------------------",
    ]
    summary: dict[str, dict[str, float]] = {}
    crossovers: dict[str, int | None] = {}
    for kind in ["punct", "alpha", "digit"]:
        s = _synthetic(rows, kind)
        tail = [(L, n, h) for L, n, h, _ in s if L >= FIT_MIN_LEN]
        naive_slope = _slope([(L, n) for L, n, _h in tail])
        heap_slope = _slope([(L, h) for L, _n, h in tail])
        cross = next((L for L, n, h, _ in s if h < n), None)
        top = s[-1]
        ratio = top[1] / top[2]
        summary[kind] = {"naive_slope": naive_slope, "heap_slope": heap_slope, "ratio_1024": ratio}
        crossovers[kind] = cross
        cstr = str(cross) if cross is not None else "none"
        lines.append(f"   {kind:<6}   {naive_slope:>11.2f}   {heap_slope:>10.2f}   {cstr:>11}   "
                     f"{ratio:>17.1f}x")
    lines += [
        "",
        "The two mergeable kinds (punctuation and letter runs) scale as naive ~L^2, heap ~L^1.1 - the "
        "expected O(L^2) vs O(L log L). Their naive/heap ratio grows without bound with length (tens of "
        "x by L=1024). The digit run is the control: it barely merges, so even naive stays ~linear "
        "(slope ~1) and there is no crossover - the quadratic is driven by the number of MERGES, not "
        "the raw length.",
        "",
        "## Real text by content type (pre-tokenized pieces)",
        "",
        "   content   pieces   median len   max len   naive median   heap median",
        "   -------   ------   ----------   -------   ------------   -----------",
    ]
    real_summary: dict[str, object] = {}
    for ctype in ["english", "code", "json"]:
        rs = [r for r in rows if r["family"] == "real" and r["kind"] == ctype]
        lens = [int(_f(r["len"])) for r in rs]
        nn = _median([_f(r["naive_ns"]) for r in rs])
        hn = _median([_f(r["heap_ns"]) for r in rs])
        med_len = _median([float(x) for x in lens])
        real_summary[ctype] = {"pieces": len(rs), "median_len": med_len, "max_len": max(lens),
                               "naive_med": nn, "heap_med": hn}
        lines.append(f"   {ctype:<7}   {len(rs):>6}   {med_len:>10.0f}   {max(lens):>7}   "
                     f"{nn:>10.0f}ns   {hn:>9.0f}ns")
    lines += [
        "",
        "Real prose, code, and JSON are dominated by short pieces (median 2-5 bytes, max ~15): "
        "pre-tokenization caps piece length, so the merge is always in the cheap region and naive is if "
        "anything faster than heap (lower constant, no heap bookkeeping). The quadratic never bites "
        "ordinary text.",
        "",
        "## findings",
        "",
        f"1. Naive BPE merging is O(L^2) in piece length (fitted exponent "
        f"{summary['punct']['naive_slope']:.2f} / {summary['alpha']['naive_slope']:.2f}); the heap is "
        f"near-linear ({summary['punct']['heap_slope']:.2f} / {summary['alpha']['heap_slope']:.2f}).",
        "2. In the common case - real text, short pieces - naive is as fast or faster than heap, so the "
        "simple algorithm is the right default for ordinary input.",
        f"3. But a single long, mergeable piece (a run of punctuation or repeated letters) drives naive "
        f"tens of x slower than heap by L=1024 and the gap keeps growing - a crafted-input latency tail "
        f"in request preprocessing that the heap removes. Crossover at L={crossovers['punct']}.",
        "4. The digit control isolates the cause: long but non-mergeable pieces stay linear even for "
        "naive, so it is merge count, not length, that triggers the quadratic.",
        "",
    ]
    os.makedirs("bench_results", exist_ok=True)
    with open("bench_results/curve.json", "w") as f:
        json.dump({"synthetic": summary, "real": real_summary}, f, indent=2)
    with open("bench_results/frontier.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
