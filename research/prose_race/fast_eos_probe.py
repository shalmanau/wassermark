"""Reproduce B5's nonmonotone EOS boundary using a tiny synthetic masked decoder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch

from research.paired_prose.run import fast
from wassermark.qwen25 import MASK, PAD, END


class Recorder:
    def __init__(self):
        self.positions = []
        self.ready = []

    def forward_done(self, device):
        pass

    def draw(self, logits, pos, prefix):
        self.positions.append(pos)
        self.ready.append(all(i < PAD for i in prefix))
        return int(logits.argmax())


class Toy:
    device = 'cpu'

    def __init__(self, early_suffix):
        self.early_suffix = early_suffix

    def block_logits(self, ids, pads, positions, *, cache=None, update=False):
        assert cache is None and not update
        scores = torch.full((1, len(positions), MASK+1), -40.)
        # Prompt length 2. First open subblock has answer slots 0 through 5.
        for j, slot in enumerate(positions.tolist()):
            pos = slot+1-2
            predicted = END if pos == 3 else 33+pos
            # A hidden, already committed suffix can be attended to within a block.
            if pos == 1 and int(ids[0, 6]) == 37:
                predicted = 111
            scores[0, j, predicted] = 4.
            if pos in (1, 2) or (pos > 3 and not self.early_suffix):
                scores[0, j, 1000] = 3.5
        return scores, None


def run():
    report = []
    for early in (False, True):
        trace = Recorder()
        sequence = fast(Toy(early), [7, 9], trace, 6)
        report.append(dict(early_suffix=early, order=trace.positions, ready=trace.ready,
                           visible=sequence))
    if (report[0]['visible'] != [33, 34, 35] or report[1]['visible'] != [33, 111, 35]
            or report[1]['order'][:4] != [0, 3, 4, 5]):
        raise ValueError('Different EOS policy. Inspect the new implementation before reusing this probe.')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.write_text(json.dumps(run(), indent=2)+'\n')
