"""Check SeqMark adapter against upstream NearPy and CPU functions, no model."""
from __future__ import annotations

import hashlib
import inspect
from pathlib import Path

import numpy as np
from nearpy.hashes import RandomBinaryProjections
from watermark import correct_watermark as upstream

from seq_control import binary_codes, choose, eligible, planes_and_table


class IdentityEncoder:
    """Pass the already embedded vectors to the original hash functions."""
    @staticmethod
    def encode(vectors):
        return np.array(vectors)


def verify():
    file = Path(inspect.getsourcefile(upstream))
    expected = "f96a036fea30c337242716c2dc1e39b2c7fbdc2fb3988c4bfa3b1ad39464e374"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == expected
    assert upstream.device == "cpu"
    seeds = [2027, 2039, 2053, 162141, 3214530824]
    n, k, d = 12, 4, 25
    rng = np.random.default_rng(116024)
    r = rng.normal(size=(n, d))
    r /= np.linalg.norm(r, axis=-1, keepdims=True)
    x = rng.normal(size=(n, k, d))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    x[0, 0] = r[0]
    x[1] = r[1]
    encoder = IdentityEncoder()
    planes, masks = planes_and_table(seeds, d)
    checks = 0
    for b, seed in enumerate(seeds):
        hasher = RandomBinaryProjections("rbp_perm", projection_count=3, rand_seed=seed)
        hasher.reset(d)
        assert np.array_equal(hasher.normals, planes[b])
        for h in range(8):
            idx = upstream.get_mask_from_seed(3, .25, h, seed).tolist()
            assert sorted(idx) == np.flatnonzero(masks[b, h]).tolist()
        for center in (r, x.mean(axis=1)):
            starts = binary_codes(r, planes)[b]
            ends = binary_codes(x - center[:, None], planes)[b]
            valid = eligible(r, x, center, (planes, masks))[b]
            for i, row in enumerate(x):
                first = None
                assert starts[i] == upstream.get_hash([r[i]], encoder, hasher)[0][0]
                for j, candidate in enumerate(row):
                    _, hit, details = upstream.detect_lsh(
                        r[i], [candidate], encoder, .25, 3, hash_key=seed,
                        hasher=hasher, mean_embedding=center[i],
                    )
                    assert hit == valid[i, j]
                    assert details["lsh_signature"] == [ends[i, j]]
                    if hit and first is None:
                        first = j
                    checks += 1
                assert choose(valid[None])[0, i] == (first if first is not None else k-1)
    print(checks, "source/mean decisions, 40 acceptance masks and 120 selections matched SeqMark.")


if __name__ == "__main__":
    verify()
