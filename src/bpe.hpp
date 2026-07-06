// Byte-level BPE encoding of a single pre-tokenized piece, with two interchangeable merge algorithms
// whose only difference is asymptotic cost. Both reproduce llama.cpp's rule exactly - repeatedly merge
// the adjacent symbol pair with the globally lowest merge rank, breaking ties by leftmost position -
// so they produce identical token ids to each other and to the reference tokenizer.
//
//   encode_naive  - rescan all adjacent pairs each step to find the min-rank pair. O(L^2) in the
//                   number of symbols L of the piece: L merges, each an O(L) scan.
//   encode_heap   - a doubly linked list of symbols plus a priority queue of candidate merges keyed by
//                   (rank, position). O(L log L): each merge pops/pushes O(1) heap entries.
//
// Pre-tokenization (the regex split into pieces) is done by the validated Python harness and is NOT
// part of this kernel; this measures the merge cost, which is the part with the interesting
// complexity. The finding is that pre-tokenization normally bounds L to a few characters (short words),
// so O(L^2) is cheap - except on content classes whose pieces are long (runs of CJK, digits, or
// punctuation), where the quadratic bites.
#ifndef BPE_HPP
#define BPE_HPP

#include <array>
#include <cstdint>
#include <fstream>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace bpe {

// UTF-8 encode a single code point in [0, 0x800). That covers the GPT-2 byte-remap image (code points
// <= 323), which is all this kernel ever needs.
inline std::string utf8_encode(unsigned cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

// The GPT-2 / Qwen byte-to-Unicode bijection: every one of the 256 byte values maps to a distinct
// printable, non-whitespace character. Returned as 256 short UTF-8 strings (the per-byte base symbols).
inline std::array<std::string, 256> byte_to_symbol() {
    std::array<bool, 256> keep{};
    for (int c = '!'; c <= '~'; ++c) keep[static_cast<unsigned>(c)] = true;
    for (int c = 0xA1; c <= 0xAC; ++c) keep[static_cast<unsigned>(c)] = true;
    for (int c = 0xAE; c <= 0xFF; ++c) keep[static_cast<unsigned>(c)] = true;
    std::array<std::string, 256> out;
    unsigned shift = 0;
    for (int b = 0; b < 256; ++b) {
        unsigned cp = keep[static_cast<unsigned>(b)] ? static_cast<unsigned>(b) : (256 + shift++);
        out[static_cast<unsigned>(b)] = utf8_encode(cp);
    }
    return out;
}

class Tokenizer {
public:
    // Load the vocabulary (remapped-token -> id) and ranked merge rules exported from the GGUF.
    void load(const std::string& vocab_tsv, const std::string& merges_tsv) {
        byte_sym_ = byte_to_symbol();
        std::ifstream vf(vocab_tsv);
        std::string line;
        while (std::getline(vf, line)) {
            auto tab = line.find('\t');
            if (tab == std::string::npos) continue;
            int id = std::stoi(line.substr(0, tab));
            vocab_[line.substr(tab + 1)] = id;
        }
        std::ifstream mf(merges_tsv);
        int rank = 0;
        while (std::getline(mf, line)) {
            auto tab = line.find('\t');
            if (tab == std::string::npos) continue;
            merge_rank_[line.substr(0, tab) + '\t' + line.substr(tab + 1)] = rank++;
        }
    }

    // Initial per-byte symbols of a raw piece (before any merge).
    std::vector<std::string> to_symbols(const std::string& piece) const {
        std::vector<std::string> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) syms.push_back(byte_sym_[b]);
        return syms;
    }

    int rank_of(const std::string& a, const std::string& b) const {
        auto it = merge_rank_.find(a + '\t' + b);
        return it == merge_rank_.end() ? kNoRank : it->second;
    }

    // O(L^2): each step scans every adjacent pair for the globally lowest rank, merges the leftmost
    // such pair, and repeats.
    std::vector<int> encode_naive(const std::string& piece) const {
        std::vector<std::string> syms = to_symbols(piece);
        while (syms.size() > 1) {
            int best = kNoRank;
            size_t best_i = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                int r = rank_of(syms[i], syms[i + 1]);
                if (r != kNoRank && (best == kNoRank || r < best)) {
                    best = r;
                    best_i = i;
                }
            }
            if (best == kNoRank) break;
            syms[best_i] += syms[best_i + 1];
            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_i) + 1);
        }
        return to_ids(syms);
    }

    // O(L log L): linked list of symbols + a min-heap of candidate merges keyed by (rank, position).
    std::vector<int> encode_heap(const std::string& piece) const {
        std::vector<std::string> sym = to_symbols(piece);
        const size_t n = sym.size();
        if (n == 0) return {};
        std::vector<int> prev(n), next(n);
        std::vector<bool> dead(n, false);
        for (size_t i = 0; i < n; ++i) {
            prev[i] = static_cast<int>(i) - 1;
            next[i] = (i + 1 < n) ? static_cast<int>(i + 1) : kEnd;
        }
        // A candidate merge of the symbols at list positions (a, b=next[a]) with a given rank. The heap
        // yields the smallest rank first, ties broken by smaller left position - exactly llama.cpp.
        std::priority_queue<Cand, std::vector<Cand>, CandCmp> pq;
        auto push = [&](int a) {
            int b = next[a];
            if (b == kEnd) return;
            int r = rank_of(sym[static_cast<size_t>(a)], sym[static_cast<size_t>(b)]);
            if (r != kNoRank)
                pq.push(Cand{r, a, b,
                             static_cast<uint32_t>(sym[static_cast<size_t>(a)].size()),
                             static_cast<uint32_t>(sym[static_cast<size_t>(b)].size())});
        };
        for (size_t i = 0; i < n; ++i) push(static_cast<int>(i));
        while (!pq.empty()) {
            Cand c = pq.top();
            pq.pop();
            size_t a = static_cast<size_t>(c.a), b = static_cast<size_t>(c.b);
            // Skip stale entries: an endpoint merged away, no longer adjacent, or (the subtle case) a
            // symbol grew from an earlier merge so this candidate's recorded pair no longer exists.
            // A merge only ever grows a symbol, so a size mismatch means the symbol changed.
            if (dead[a] || dead[b] || next[a] != c.b) continue;
            if (sym[a].size() != c.alen || sym[b].size() != c.blen) continue;
            sym[a] += sym[b];
            dead[b] = true;
            next[a] = next[b];
            if (next[a] != kEnd) prev[static_cast<size_t>(next[a])] = static_cast<int>(a);
            push(static_cast<int>(a));                 // new pair (merged, right neighbor)
            if (prev[a] != kEnd) push(prev[a]);        // new pair (left neighbor, merged)
        }
        std::vector<std::string> out;
        for (int i = 0; i != kEnd; i = next[static_cast<size_t>(i)]) out.push_back(sym[static_cast<size_t>(i)]);
        return to_ids(out);
    }

    size_t vocab_size() const { return vocab_.size(); }
    size_t merge_count() const { return merge_rank_.size(); }

private:
    static constexpr int kNoRank = INT32_MAX;
    static constexpr int kEnd = -1;

    struct Cand {
        int rank;
        int a;
        int b;
        uint32_t alen;  // sym[a].size() when this candidate was created (grows on merge -> staleness)
        uint32_t blen;  // sym[b].size() when this candidate was created
    };
    struct CandCmp {
        bool operator()(const Cand& x, const Cand& y) const {
            if (x.rank != y.rank) return x.rank > y.rank;  // smaller rank = higher priority
            return x.a > y.a;                              // tie: smaller (leftmost) position first
        }
    };

    std::vector<int> to_ids(const std::vector<std::string>& syms) const {
        std::vector<int> ids;
        ids.reserve(syms.size());
        for (const auto& s : syms) {
            auto it = vocab_.find(s);
            ids.push_back(it == vocab_.end() ? -1 : it->second);
        }
        return ids;
    }

    std::array<std::string, 256> byte_sym_{};
    std::unordered_map<std::string, int> vocab_;
    std::unordered_map<std::string, int> merge_rank_;
};

}  // namespace bpe

#endif  // BPE_HPP
