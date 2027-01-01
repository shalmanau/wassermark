// Count recurring cloze frames in a tokenized monolingual corpus.
// A frame is (L2, L1, R1, R2), with no wildcard on either flank.
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

using U64 = std::uint64_t;
using U32 = std::uint32_t;
using Token = std::uint16_t;
using Row = std::pair<U64, U32>;

constexpr int max_code = 15000;
constexpr int min_frequency = 30;
constexpr int n_shards = 12;
constexpr int max_branches = 20;
constexpr int min_frames = 3;

struct Count {
    U32 shared = 0;
    U32 mass = 0;
    U64 example = 0;
};

template <typename Callback>
void enumerate(const std::vector<Token>& seq, int shard, Callback handle) {
    for (std::size_t i = 2; i + 1 < seq.size(); ++i) {
        U64 left = U64(seq[i-2]) << 16 | seq[i-1];
        if (!seq[i-2] || !seq[i-1]) continue;
        if (shard >= 0 && int((left * 3935559000370003845ULL >> 32) % n_shards) != shard)
            continue;
        U64 slot = 0;
        for (std::size_t j = i; j < i + 4 && j + 1 < seq.size(); ++j) {
            if (!seq[j] || !seq[j+1]) break;
            U64 right = U64(seq[j]) << 16 | seq[j+1];
            handle(left << 32 | right, slot);
            if (seq[j] > max_code) break;
            slot = slot << 16 | seq[j];
        }
    }
}

U32 first(U64 n) {
    while (n > 65535) n >>= 16;
    return U32(n);
}

int main(int argc, char **argv) {
    if (argc != 2) throw std::invalid_argument("expected corpus.bin as argument");
    std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("cannot open corpus");
    auto size = in.tellg();
    std::vector<Token> seq(std::size_t(size) / sizeof(Token));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(seq.data()), size);
    if (!in || seq.size() < 5) throw std::runtime_error("invalid input");
    std::unordered_map<U64,U32> ids;
    std::vector<U64> forms;
    std::vector<U32> totals;
    for (int k = 0; k < 4; ++k) {
        std::vector<U64> items;
        items.reserve(seq.size());
        enumerate(seq, -1, [&](U64, U64 slot) {
            if ((k == 0 && !slot) || (k && slot >> (16*(k-1)) && !(slot >> (16*k))))
                items.push_back(slot);
        });
        std::sort(items.begin(), items.end());
        for (std::size_t i = 0, j; i < items.size(); i = j) {
            auto form = items[i];
            j = i+1;
            while (j < items.size() && items[j] == form) ++j;
            if (j-i < min_frequency) continue;
            ids[form] = U32(forms.size());
            forms.push_back(form);
            totals.push_back(U32(j-i));
        }
        std::cerr << "slots of length " << k << ": " << items.size()
                  << ", cumulative vocabulary: " << forms.size() << "\n";
    }

    std::vector<U32> contexts(forms.size());
    std::unordered_map<U64, Count> counts;
    for (int shard = 0; shard < n_shards; ++shard) {
        std::vector<Row> rows;
        rows.reserve(seq.size()*4/n_shards);
        enumerate(seq, shard, [&](U64 frame, U64 slot) {
            auto found = ids.find(slot);
            if (found != ids.end()) rows.emplace_back(frame, found->second);
        });
        std::sort(rows.begin(), rows.end());
        std::vector<std::pair<U32,U32>> branch;
        for (std::size_t i = 0, j; i < rows.size(); i = j) {
            U64 frame = rows[i].first;
            branch.clear();
            j = i;
            while (j < rows.size() && rows[j].first == frame) {
                U32 id = rows[j].second;
                std::size_t k = j++;
                while (j < rows.size() && rows[j] == rows[k]) ++j;
                branch.emplace_back(id, U32(j-k));
                ++contexts[id];
            }
            if (branch.size() > max_branches) continue;
            for (auto a : branch) for (auto b : branch) {
                if (b.first <= a.first) continue;
                U64 x = forms[a.first], y = forms[b.first];
                // A shared prefix/suffix means the real replacement is shorter.
                if (x && (first(x) == first(y) || Token(x) == Token(y))) continue;
                Count& c = counts[U64(a.first) << 32 | b.first];
                c.shared++;
                c.mass += std::min(a.second,b.second);
                c.example = frame;
            }
        }
        std::cerr << "shard " << shard << ": " << rows.size()
                  << " records, " << counts.size() << " pairs\n";
    }
    for (const auto& [pair, c] : counts) {
        if (c.shared < min_frames) continue;
        U32 a = U32(pair >> 32), b = U32(pair);
        std::cout << forms[a] << ' ' << forms[b] << ' ' << totals[a] << ' '
                  << totals[b] << ' ' << contexts[a] << ' ' << contexts[b] << ' '
                  << c.shared << ' ' << c.mass << ' ' << c.example << '\n';
    }
}
