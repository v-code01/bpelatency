// Self-contained correctness tests for the BPE kernel. They do not need the real model tables: the
// byte-map tests check the GPT-2 remap directly, and the merge tests build a tiny tokenizer from
// temporary files so the expected token ids are known by hand. The property test asserts the two
// algorithms agree on many random pieces - the invariant the whole study rests on.
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "bpe.hpp"

namespace {

int g_checks = 0;
void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

void test_byte_map() {
    auto m = bpe::byte_to_symbol();
    // Printable ASCII maps to itself.
    check(m['!'] == "!", "byte '!' maps to itself");
    check(m['A'] == "A", "byte 'A' maps to itself");
    check(m['~'] == "~", "byte '~' maps to itself");
    // Space and NUL are shifted above the byte range (2-byte UTF-8).
    check(m[0x20] == bpe::utf8_encode(256 + 0x20), "space byte is remapped");
    check(m[0x00] == bpe::utf8_encode(256), "NUL byte is the first shifted code point");
    // All 256 images are distinct: a bijection.
    std::vector<std::string> all(m.begin(), m.end());
    std::sort(all.begin(), all.end());
    check(std::unique(all.begin(), all.end()) == all.end(), "byte map is a bijection over 256 bytes");
}

// Write a tiny tokenizer: single letters a,b,c,d then merges (a b)->ab, (c d)->cd, (ab cd)->abcd.
void write_tiny_tables(const std::string& vocab, const std::string& merges) {
    std::ofstream vf(vocab);
    vf << "0\ta\n1\tb\n2\tc\n3\td\n4\tab\n5\tcd\n6\tabcd\n";
    std::ofstream mf(merges);
    mf << "a\tb\n" << "c\td\n" << "ab\tcd\n";  // rank 0, 1, 2
}

void test_tiny_merges() {
    const std::string v = "bin/_tiny_vocab.tsv", m = "bin/_tiny_merges.tsv";
    write_tiny_tables(v, m);
    bpe::Tokenizer tok;
    tok.load(v, m);
    // "abcd" -> a b c d -> (merge a,b) ab c d -> (merge c,d) ab cd -> (merge ab,cd) abcd -> [6]
    std::vector<int> want = {6};
    check(tok.encode_naive("abcd") == want, "naive encodes abcd to [abcd]");
    check(tok.encode_heap("abcd") == want, "heap encodes abcd to [abcd]");
    // "abc" -> a b c -> ab c (no merge for ab,c) -> [4,2]
    std::vector<int> want2 = {4, 2};
    check(tok.encode_naive("abc") == want2, "naive encodes abc to [ab,c]");
    check(tok.encode_heap("abc") == want2, "heap encodes abc to [ab,c]");
    // single symbol, no merge
    std::vector<int> want3 = {0};
    check(tok.encode_naive("a") == want3, "naive single symbol");
    check(tok.encode_heap("a") == want3, "heap single symbol");
    // empty piece
    check(tok.encode_naive("").empty(), "naive empty");
    check(tok.encode_heap("").empty(), "heap empty");
}

// A cheap deterministic PRNG so the property test is reproducible without <random> nondeterminism.
uint64_t xorshift(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

void test_naive_equals_heap_random() {
    const std::string v = "bin/_tiny_vocab.tsv", m = "bin/_tiny_merges.tsv";
    bpe::Tokenizer tok;
    tok.load(v, m);
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    const char alphabet[] = "abcd";
    for (int t = 0; t < 5000; ++t) {
        size_t len = 1 + (xorshift(s) % 40);
        std::string piece;
        for (size_t i = 0; i < len; ++i) piece.push_back(alphabet[xorshift(s) % 4]);
        check(tok.encode_naive(piece) == tok.encode_heap(piece), "naive == heap on random piece");
    }
}

// Write a table where a RIGHT-hand merge symbol itself grows while the adjacency to its left persists,
// so the heap must skip a candidate whose recorded right symbol has changed. Symbols a,b,c,d with the
// (b c) merge ranked strictly below (a b): on the piece "abc" the heap pops (b,c) first (rank 0),
// growing sym at b's slot from "b" to "bc" while a still points at that slot; the still-queued (a,b)
// candidate then pops with next[a] unchanged and dead[b] false, so the ONLY thing that has changed is
// sym[b].size() - forcing the `sym[b].size() != c.blen` branch of the stale guard. This exercises the
// subtle staleness case the two-pointer size stamps exist to catch.
void write_growing_tables(const std::string& vocab, const std::string& merges) {
    std::ofstream vf(vocab);
    vf << "0\ta\n1\tb\n2\tc\n3\td\n4\tbc\n5\tab\n6\tcd\n7\tbcd\n8\tabc\n9\tabcd\n";
    std::ofstream mf(merges);
    // Ranks: (b c) is lowest so it fires before (a b), which is what makes sym[b] grow under a live
    // (a,b) candidate. The rest give random pieces a richer merge table to walk.
    mf << "b\tc\n"    // rank 0
       << "a\tb\n"    // rank 1
       << "c\td\n"    // rank 2
       << "bc\td\n"   // rank 3  (right symbol "bc" can grow again)
       << "a\tbc\n"   // rank 4
       << "ab\tcd\n"; // rank 5
}

void test_heap_stale_guard() {
    const std::string v = "bin/_grow_vocab.tsv", m = "bin/_grow_merges.tsv";
    write_growing_tables(v, m);
    bpe::Tokenizer tok;
    tok.load(v, m);
    // Crafted piece that drives sym[b] to grow beneath a live (a,b) candidate (see write_growing_tables).
    check(tok.encode_naive("abc") == tok.encode_heap("abc"), "naive == heap on growing-right piece abc");
    check(tok.encode_naive("abcd") == tok.encode_heap("abcd"), "naive == heap on abcd over growing table");
    // Random pieces over the richer table: the invariant must hold everywhere, including the stale paths.
    uint64_t s = 0xD1B54A32D192ED03ULL;
    const char alphabet[] = "abcd";
    for (int t = 0; t < 5000; ++t) {
        size_t len = 1 + (xorshift(s) % 32);
        std::string piece;
        for (size_t i = 0; i < len; ++i) piece.push_back(alphabet[xorshift(s) % 4]);
        check(tok.encode_naive(piece) == tok.encode_heap(piece),
              "naive == heap on random piece over growing table");
    }
}

}  // namespace

int main() {
    test_byte_map();
    test_tiny_merges();
    test_naive_equals_heap_random();
    test_heap_stale_guard();
    std::printf("OK: %d checks passed\n", g_checks);
    return 0;
}
