// Scalar-integer S5-L score accumulator and Walsh-Hadamard transform.
// signed_weights is the original 32 by 32 Walsh table, laid out by symbol.
// The wrapper bounds n, so the sum of absolute contributions fits int64_t.
#include <cstddef>
#include <cstdint>

extern "C" int walsh_scores(std::size_t n, unsigned bits,
                            const std::uint16_t* symbols, const std::uint16_t* masks,
                            const std::int64_t* signed_weights, std::int64_t* out) {
    if ((bits != 8 && bits != 16) || n > 1000000000U)
        return 1;
    const unsigned size = 1U << bits;
    for (std::size_t i=0; i<n; ++i) {
        const unsigned u = symbols[i];
        if (u >= 32)
            return 2;
        unsigned addr[32] = {0};
        for (unsigned j=0; j<5; ++j) {
            const unsigned v = masks[5*i+j];
            if (v >= size)
                return 3;
            const unsigned half = 1U << j;
            for (unsigned l=0; l<half; ++l)
                addr[l+half] = addr[l] ^ v;
        }
        // Repeated addresses must be accumulated even within one symbol.
        for (unsigned j=0; j<32; ++j)
            out[addr[j]] += signed_weights[32*u+j];
    }
    for (unsigned d=1; d<size; d*=2) {
        for (unsigned start=0; start<size; start+=2*d) {
            for (unsigned j=start; j<start+d; ++j) {
                const auto a=out[j], b=out[j+d];
                out[j]=a+b;
                out[j+d]=a-b;
            }
        }
    }
    for (unsigned i=0; i<size; ++i)
        out[i] /= 32;
    return 0;
}
