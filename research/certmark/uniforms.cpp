// CPU implementation of the public, model-independent CertMark score inputs.
// Derived from Batorskq/CertMark, SHA-256 and full MIT license in NOTICE.json.
// Copyright (c) 2026 Paweł Batorski, Przemysław Spurek, Paul Swoboda.
// This local variant leaves log1p and ordered reduction to the same NumPy as
// the reference. It changes neither the addressing nor the returned law.
#include <cstddef>
#include <cstdint>

using std::uint64_t;
using std::size_t;

static inline uint64_t mix(uint64_t a) {
    a = (a ^ (a >> 30)) * 0xBF58476D1CE4E5B9ULL;
    a = (a ^ (a >> 27)) * 0x94D049BB133111EBULL;
    return a ^ (a >> 31);
}

extern "C" void certmark_fill(size_t n, size_t width,
                             const uint64_t * __restrict__ contexts,
                             const uint64_t * __restrict__ tokens,
                             const uint64_t * __restrict__ messages,
                             double * __restrict__ dst) {
    for (size_t j=0; j<n; ++j) {
        const uint64_t a = contexts[j];
        const uint64_t c = (tokens[j]+1) * 0x9E3779B97F4A7C15ULL;
        for (size_t i=0; i<width; ++i) {
            const uint64_t x = mix(mix(a ^ messages[i]) + c);
            dst[j*width+i] = -(static_cast<double>(x >> 11)+0.5)*0x1.0p-53;
        }
    }
}
