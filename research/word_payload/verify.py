"""Finite mechanical checks of both S7 profiles, before any text experiments."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from wassermark.word_payload import WordPayload, PROFILES, bit_masks


def trial(alpha):
    rng = np.random.default_rng([72819, 1741])
    key = rng.bytes(37)
    reader = WordPayload(key, alpha=alpha)
    counts, syndromes, coverage = {}, {}, {}
    for bits, size in [(0, 1), (8, 256), (16, 65536)]:
        targets = set()
        for i in range(size):
            value = None if bits == 0 else i
            mask, width = reader.center(value, bits)
            result = reader.read_vector(mask)
            assert result.detected and (result.value, result.bits) == (value, bits)
            assert result.distance == 0
            assert mask not in targets
            targets.add(mask)
        counts[bits] = len(targets)
        # Each subsystem is linear. Uniqueness of syndromes for all weight
        # 0..2 patterns ensures the same correction for every assigned center.
        coverage[bits] = len(targets)*sum(1 for _ in bit_masks(width))
        examples = [0] if not bits else [0, 1, size//2, size-1]
        for i in examples:
            value = i if bits else None
            mask, width = reader.center(value, bits)
            for e in bit_masks(reader.long):
                result = reader.read_vector(mask ^ e)
                assert (result.detected, result.bits, result.value) == (True, bits, value)
    for code in (reader.byte, reader.pair):
        check = [code.syndrome(e) for e in bit_masks(code.n)]
        assert len(check) == len(set(check))
        assert not any(code.syndrome(c) for c in code.columns)
        syndromes[code.n] = dict(checked=len(check), dimension=len(code.columns),
                        digest=sha256(json.dumps(code.check).encode()).hexdigest())
    # Uniform shifts for an arbitrary fixed projection. The code need not
    # depend on word frequencies for this null distribution.
    alarms = [0, 0, 0]
    trials = 100000
    for mask in rng.integers(1 << reader.long, size=trials):
        r = reader.read_vector(int(mask))
        if r.detected:
            alarms[r.distance] += 1
    return dict(alpha=alpha, width=[reader.short, reader.long], messages=counts,
                certified_patterns_by_linearity=coverage, syndrome_test=syndromes,
                exact_family_rate=reader.false_alarm, trials=trials, alarms_by_radius=alarms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    p = parser.parse_args()
    out = [trial(alpha) for alpha in PROFILES]
    p.out.write_text(json.dumps(out, indent=2)+'\n')
    print([(a['alpha'], a['exact_family_rate'], a['alarms_by_radius']) for a in out])
