"""One-process latency measurements, excluding import of Python itself."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from wassermark import meaning_compact as codec
from .evaluate import TEST, checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sets', type=Path)
    records = json.loads(checked(parser.parse_args().sets / 'test.json', TEST))
    t0 = perf_counter_ns()
    model = codec._model()
    cold = (perf_counter_ns() - t0) / 1e6
    writing = []
    reading = []
    refusals = dict(interval=0, unsupported=0)
    for _, _, text in records:
        t = perf_counter_ns()
        packet = codec.pack(text)
        writing.append((perf_counter_ns() - t) / 1000)
        if packet is not None:
            t = perf_counter_ns()
            answer = codec.unpack(packet[0])
            reading.append((perf_counter_ns() - t) / 1000)
            assert answer == text
        else:
            # Distinguish an exhausted integer interval from unsupported syntax.
            box = codec._Interval()
            box.hi = 1 << 2048
            try:
                allowed = model.transfer(box, text) == text
            except codec._Invalid:
                allowed = False
            refusals['interval' if allowed else 'unsupported'] += 1
    print(f'Model load {cold:.2f} ms')
    for name, samples in [('pack', writing), ('unpack', reading)]:
        print(f'{name} n={len(samples)}, median {median(samples):.2f} µs, '
              f'p95 {sorted(samples)[len(samples) * 95 // 100]:.2f} µs')
    print('Failures:', refusals)


if __name__ == '__main__':
    main()
