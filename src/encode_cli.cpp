// Encode pre-tokenized pieces with both merge algorithms and emit their token ids. Used by the Python
// harness as the differential oracle: the Python side pre-tokenizes real text into pieces (with the
// validated qwen2 regex), this encodes each piece, and the concatenated ids are compared to the
// reference tokenizer. It also asserts naive == heap on every piece, so a divergence between the two
// algorithms fails loudly rather than silently.
//
// Usage: encode_cli VOCAB.tsv MERGES.tsv PIECES.bin
//   PIECES.bin is the pre-tokenized pieces concatenated with a NUL ('\0') after each one (real text
//   never contains NUL, so it is an unambiguous separator even for whitespace/newline pieces). Output:
//   one line of space-separated token ids per piece, in order.
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#include "bpe.hpp"

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s VOCAB.tsv MERGES.tsv PIECES.bin\n", argv[0]);
        return 2;
    }
    bpe::Tokenizer tok;
    tok.load(argv[1], argv[2]);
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
        if (end == std::string::npos) break;  // ignore any trailing bytes without a separator
        std::string piece = data.substr(start, end - start);
        start = end + 1;
        std::vector<int> a = tok.encode_naive(piece);
        std::vector<int> b = tok.encode_heap(piece);
        if (a != b) {
            std::fprintf(stderr, "DIVERGENCE naive!=heap on piece of %zu bytes\n", piece.size());
            return 1;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (i) out += ' ';
            out += std::to_string(a[i]);
        }
        out += '\n';
    }
    std::fwrite(out.data(), 1, out.size(), stdout);
    return 0;
}
