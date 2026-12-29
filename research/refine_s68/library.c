/* Batch glue for the installed libsodium, with exactly S50's byte format.
 * This module contains no implementation of a cryptographic primitive.
 */
#include <stdint.h>
#include <stddef.h>

typedef int (*salt_personal_fn)(
    unsigned char *, size_t, const unsigned char *, unsigned long long,
    const unsigned char *, size_t, const unsigned char *, const unsigned char *
);

int batch(salt_personal_fn digest,
          const unsigned char *data, size_t bytes, const uint32_t *offsets, size_t rows,
          const unsigned char *keys, size_t width, int64_t *out) {
    static const unsigned char person[16] = "wm.lex.pivot1";
    static const unsigned char salt[16] = {0};
    unsigned char parts[8];
    if (!digest || !width || offsets[0] != 0 || offsets[rows] != bytes) return -1;
    for (size_t i = 0; i < rows; ++i) {
        size_t start = offsets[i], stop = offsets[i+1];
        if (start >= stop || stop > bytes) return -2;
        for (size_t j = 0; j < width; ++j) {
            if (digest(parts, 8, data + start, stop - start,
                       keys + 32*j, 32, salt, person) != 0) return -3;
            uint64_t value = 0;
            for (int k = 0; k < 8; ++k)
                value = (value << 8) | parts[7-k];
            out[i*width+j] = (int64_t)(value >> 12);
        }
    }
    return 0;
}
