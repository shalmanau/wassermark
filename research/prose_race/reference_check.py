"""Small direct check against the inspected, pinned local MarkLLM EXP code."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from research.prose_race.context_pilot import MarkLLMField
from wassermark.prose_token import VOCAB

COMMIT = '55218a9f9783ad71b64d0c6a0006201b1fcf9d7d'


def run(path):
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=path, text=True).strip()
    if head != COMMIT:
        raise ValueError("Check the MarkLLM revision")
    sys.path.insert(0, str(path.resolve()))
    from watermark.exp.exp import EXPUtils
    fields, trials = 0, 0
    rng = np.random.default_rng(74450)
    for h in (0, 1):
        for key in (17, 43, 101):
            official = EXPUtils(SimpleNamespace(vocab_size=VOCAB, prefix_length=h,
                                                hash_key=key, top_k=-1))
            for prev in (9, 300, 1986, VOCAB-1):
                official.seed_rng(torch.tensor([[prev]]))
                u = torch.rand((1, VOCAB), generator=official.rng)
                d = MarkLLMField(key, 1)
                row = prev if h else 1
                assert np.array_equal(u[0].numpy(), d.base(row))
                fields += 1
                for bit in (0, 1):
                    d.bit = bit
                    ids = rng.choice(VOCAB, size=64, replace=False)
                    p = rng.random(64)
                    p /= p.sum()
                    uniform = u[:, ids].double() if bit else 1.-u[:, ids].double()
                    chosen = official.exp_sampling(torch.from_numpy(p)[None], uniform)
                    actual = int(np.argmin(d.scores(row, ids)/p))
                    assert int(chosen.item()) == actual
                    trials += 1
    return dict(commit=head, vocab=VOCAB, exact_fields=fields, choices=trials,
                torch=torch.__version__)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--markllm', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(run(args.markllm), indent=2)+'\n')
