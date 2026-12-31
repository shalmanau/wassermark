"""Generate natural-vs-counterfactual minimal pairs from real training trees."""
from __future__ import annotations

import hashlib
from pathlib import Path
import random
import re
from itertools import islice

from research.meaning_linearize.train import TRAIN, trees
from wassermark.meaning_linearize import _topology, _windows, _complex
from wassermark.meaning_models import Graph, focus

SEED = 1562026
PUNCT = re.compile(r"\s+([.,;:?!])")
ALLOWED = {'nsubj', 'advmod', 'H', 'obj', 'iobj', 'obl', 'xcomp'}


def _moves(t):
    fan, spans = _topology(t)
    for h, row in _windows(t, fan, spans):
        if t[h].pos not in ('VERB','AUX','ADJ'):
            continue
        row = _complex(t, row)
        for i, u in enumerate(row):
            for j in range(i+1, min(len(row), i+4)):
                if any(x.role not in ALLOWED for x in row[i:j+1]):
                    break
                a, b = u.start, row[j].stop
                if b-a>12 or any(x.pos in ('PUNCT','SCONJ','CCONJ','X','PART') for x in t[a:b]):
                    continue
                if 'obl' not in {x.role for x in row[i:j+1]} and j>i+1:
                    continue
                for cut in sorted({u.stop, row[j].start}):
                    yield a, cut, b


def _render(words):
    return PUNCT.sub(r'\1',' '.join(words))


def _expand(t, graph, rng):
    ws=[x.word for x in t]
    text=_render(ws)
    seen=set()
    moves=list(_moves(t))
    rng.shuffle(moves)
    for a,c,b in moves:
        alt=ws[:a]+ws[c:b]+ws[a:c]+ws[b:]
        # Both views use identical normalization. Don't let capitalization
        # of the old first word serve as a stand-in for fluency.
        t2=_render(alt)
        if t2.lower()==text.lower() or t2 in seen:
            continue
        yield focus(text.lower(),t2.lower(),0)
        seen.add(t2)
        if len(seen)>=3:
            break
    choices={}
    for e,meta in graph.edits(text,limit=4):
        if not (meta['shared'] or meta['syn'] or meta['high']>=4):
            continue
        choices.setdefault(e.start,[]).append(e)
    for key in rng.sample(list(choices),k=min(2,len(choices))):
        e=rng.choice(choices[key])
        t2=text[:e.start]+e.text+text[e.end:]
        yield focus(text.lower(),t2.lower(),1)


def generate(directory, graphfile, maximum=None):
    graph=Graph(graphfile)
    rng=random.Random(SEED)
    train,val=[],[]
    seen=set()
    for name in TRAIN:
        for t in islice(trees(directory,name),maximum):
            if not 5<=len(t)<=45 or sum(len(n.word) for n in t)>310:
                continue
            key=hashlib.sha256(' '.join(n.word.lower() for n in t).encode()).digest()
            if key in seen:
                continue
            seen.add(key)
            rows=val if key[0]<10 else train
            rows.extend(_expand(t,graph,rng))
        print('pairs',name,len(train),len(val),flush=True)
    rng.shuffle(train)
    rng.shuffle(val)
    return train[:131072],val[:4096]
