// Time the two BPE merge algorithms on each supplied piece and emit per-piece latencies. The Python
// harness supplies the pieces (controlled-length synthetic pieces to trace the scaling curve, and real
// pre-tokenized text to show the realistic distribution); this does only the timing, so the numbers
// are the merge cost with no regex or I/O in the measured region.
//
// Usage: bench VOCAB.tsv MERGES.tsv PIECES.bin REPS
//   PIECES.bin: pieces concatenated with a NUL after each (as produced by the harness).
//   REPS: inner repetitions per piece; the reported latency is the minimum over reps (the cleanest
//         estimate of the intrinsic cost, least polluted by scheduler noise).
// Output (one line per piece): <bytes>\t<naive_ns>\t<heap_ns>\t<n_ids>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "bpe.hpp"

namespace {
using Clock = std::chrono::steady_clock;

// Minimum wall-time in nanoseconds to run fn() over `reps` repetitions. A volatile sink stops the
// optimizer from eliding the work.
template <typename F>
double min_ns(F&& fn, int reps) {
    double best = 1e300;
    volatile size_t sink = 0;
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        std::vector<int> ids = fn();
        auto t1 = Clock::now();
        sink += ids.size();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        best = std::min(best, ns);
    }
    (void)sink;
    return best;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s VOCAB.tsv MERGES.tsv PIECES.bin REPS\n", argv[0]);
        return 2;
    }
    bpe::Tokenizer tok;
    tok.load(argv[1], argv[2]);
    const int reps = std::atoi(argv[4]);

    std::ifstream pf(argv[3], std::ios::binary);
    if (!pf) {
        std::fprintf(stderr, "cannot open %s\n", argv[3]);
        return 2;
    }
    std::ostringstream buf;
    buf << pf.rdbuf();
    const std::string data = buf.str();

    std::string out;
    size_t start = 0;
    while (start < data.size()) {
        size_t end = data.find('\0', start);
        if (end == std::string::npos) break;
        std::string piece = data.substr(start, end - start);
        start = end + 1;
        // Correctness guard even in the timing path: the two algorithms must agree on this piece.
        std::vector<int> a = tok.encode_naive(piece);
        std::vector<int> b = tok.encode_heap(piece);
        if (a != b) {
            std::fprintf(stderr, "DIVERGENCE naive!=heap on piece of %zu bytes\n", piece.size());
            return 1;
        }
        double naive_ns = min_ns([&] { return tok.encode_naive(piece); }, reps);
        double heap_ns = min_ns([&] { return tok.encode_heap(piece); }, reps);
        char row[128];
        std::snprintf(row, sizeof(row), "%zu\t%.1f\t%.1f\t%zu\n", piece.size(), naive_ns, heap_ns,
                      a.size());
        out += row;
    }
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}
