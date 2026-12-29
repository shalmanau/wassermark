// Count unordered pairs of different stages (i<j), in the S16 ranking order.
// Each input row supplies a duration and the result, in common integer units.
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <map>
#include <vector>

static void histogram(const char* role, const std::vector<std::uint32_t>& counts) {
    std::map<std::uint32_t, std::uint32_t> freq;
    for (auto c : counts) if (c) ++freq[c];
    for (auto [mult, size] : freq) std::cout << role << ' ' << mult << ' ' << size << '\n';
}

int main() {
    unsigned n, p;
    if (!(std::cin >> n >> p) || n == 0 || p > std::uint64_t(n)*(n-1)/2) return 1;
    std::vector<unsigned> duration(n), value(n);
    for (unsigned j = 0; j < n; ++j)
        if (!(std::cin >> duration[j] >> value[j]) || !duration[j] || !value[j]) return 2;
    const auto stride = 1U + 2U * *std::max_element(value.begin(), value.end());
    const auto nrows = 1U + 2U * *std::max_element(duration.begin(), duration.end());
    if (std::uint64_t(stride) * nrows > 80000000ULL) return 3;
    std::vector<std::uint32_t> total(stride);
    std::vector<std::uint32_t> both(std::size_t(stride)*nrows);
    unsigned used = 0;
    for (unsigned j = 1; j < n && used < p; ++j) {
        const auto limit = std::min(p - used, j);
        const auto offset = stride * duration[j] + value[j];
        for (unsigned i = 0; i < limit; ++i) {
            ++total[value[i] + value[j]];
            ++both[offset + duration[i]*stride + value[i]];
        }
        used += limit;
    }
    if (used != p) return 4;
    histogram("total", total);
    histogram("both", both);
}
