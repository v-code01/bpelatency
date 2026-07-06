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

}  // namespace

int main() {
    test_byte_map();
    test_tiny_merges();
    test_naive_equals_heap_random();
    std::printf("OK: %d checks passed\n", g_checks);
    return 0;
}
