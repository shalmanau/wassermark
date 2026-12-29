"""Cross-check first and split on archived texts, not a new power estimate."""
from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median
import time
import numpy as np

from wassermark.lexical_pivot import Lexicon, sample_key
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import tail
from wassermark.wordcode import MIN_WORDS, words
from .adapter import load_common, Reader as Split
from .first import Reader as First
from .replay import packet, STAGES
from .edits import envelope, needed


def verify(tokenizer):
    lex = Lexicon(vocabulary(tokenizer))
    seen = 0
    key = np.random.default_rng([8, 634781]).bytes(32)
    value = sample_key(key)
    times = {'first': [], 'split': []}
    sizes = []
    for stage in STAGES:
        for _,item in packet(stage):
            lang = item['id'][:2]
            text = item['text']
            common = load_common(lang)
            seq = [(t,lex.path(t)[0]) for t in words(text)]
            lookup = {k:np.array([value(k)]) for k in needed(seq,'first',common)}
            sizes.append(len(seq))
            for method,cls in [('first',First), ('split',Split)]:
                reference = envelope(seq,method,common,lookup,1)
                reader = cls(lex,key,common)
                start = time.process_time()
                got = reader.certify(text)
                times[method].append((time.process_time()-start)*1000)
                for k,field in (('clean','clean'),('ins','insertion'),('sub','substitution'),('del','deletion')):
                    p = max(tail(n,int(s[0])) for n,s in reference[k].items())
                    if len(seq) < MIN_WORDS or (len(seq)==MIN_WORDS and k=='del'):
                        p = 1.
                    if getattr(got,field) != p:
                        raise AssertionError((stage,item['id'],method,k))
            seen += 1
    if seen != 96:
        raise AssertionError('missing rows')
    print('rows',seen,'words',sum(sizes),'median',median(sizes),'max',max(sizes))
    for k,t in times.items():
        print(k,'cpu_ms',sum(t),'median',median(t),'max',max(t))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tokenizer',type=Path)
    verify(**vars(cli.parse_args()))
