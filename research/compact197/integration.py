"""Supplementary measurement including the current multi-format prefix."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from wassermark import meaning_message as wire
from .evaluate import TEST, checked, describe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sets', type=Path)
    records = json.loads(checked(parser.parse_args().sets / 'test.json', TEST))
    samples = {k: [] for k in range(1, 6)}
    rng = Random(197)
    for n, _, text in records:
        packet = wire.pack(text)
        if packet is not None:
            word, width = packet
            assert wire.unpack(word | (rng.getrandbits(256) << width)) == text
            samples[n].append(width)
        else:
            samples[n].append(None)
    print(json.dumps({
        'meaning_message_sha256': sha256(Path(wire.__file__).read_bytes()).hexdigest(),
        'total': describe([w for row in samples.values() for w in row]),
        'by_words': {k: describe(row) for k, row in samples.items()},
    }, indent=2))


if __name__ == '__main__':
    main()
