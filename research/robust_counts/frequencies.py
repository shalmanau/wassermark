"""Prepare the frozen, separate OPUS training block. Do not retain source text."""
import argparse
from collections import Counter
import json
from pathlib import Path

from research.prose_token.fit import pairs, N_TRAIN, N_DEV, DATA
from wassermark.clock_race import Classes
from wassermark.prose_token import ProseToken


def build(opus,models,out):
    cls=Classes(ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok)
    assert N_TRAIN+N_DEV+30000==140000
    rows=pairs(opus,offset=30000,extra=30000)[2]
    freq=Counter()
    for en,_ in rows:
        freq.update(cls.histogram(en))
    metadata=dict(rows=len(rows),start=140000,stop=170000,opus_sha256=DATA,
                  types=len(freq),events=freq.total())
    print(metadata,flush=True)
    metadata['counts']={c.decode():freq[c] for c in sorted(freq)}
    out.write_text(json.dumps(metadata,ensure_ascii=False)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['opus','models','out']:
        p.add_argument(name,type=Path)
    build(**vars(p.parse_args()))
