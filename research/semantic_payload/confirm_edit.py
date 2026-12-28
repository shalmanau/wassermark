"""One fixed sentence rewrite per English release, with full coarse overlap accounting."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np

from research.rewriting.generate import split
from .alias_edit import transform, words
from .alias_extract import compare
from .confirm_prepare import dump, N


def surfaces(texts, earlier):
    docs = [words(text) for text in texts]
    bigrams = [set(zip(doc, doc[1:])) for doc in docs]
    overlap = [len(x&y)/max(1,len(x|y)) for x,y in combinations(bigrams, 2)]
    parts = [s for text in texts for s in split(text)]
    return dict(words=float(np.mean([len(x) for x in docs])),
                min_words=min(map(len,docs)), max_words=max(map(len,docs)),
                mean_bigram_jaccard=float(np.mean(overlap)),
                total_sentences=len(parts), distinct_sentences=len(set(parts)),
                shared_with_previous=sum(s in earlier for s in parts),
                exact_shared_types=len(set(parts)&earlier))


def releases(frozen):
    return {f'{i}-{j}':text for i, g in enumerate(frozen['cases'])
            for j,text in g['release'].items()}


def audit(folder, records, cases):
    blind = folder/'blind'
    blind.mkdir(exist_ok=True)
    rng = np.random.default_rng(221885)
    keys = [f"{i}-{cases[i]['slot']}" for i in rng.choice(N, 4, replace=False)]
    order = [(k, mode) for k in keys for mode in ('A','PAWS')]
    rng.shuffle(order)
    inputs = [dict(id=i, text=records[k][mode]) for i,(k,mode) in enumerate(order)]
    digest = dump(blind/'input.json', inputs)
    dump(folder/'correspondence.json', order)
    shutil.copyfile(Path(__file__).with_name('RUBRIC.md'), blind/'RUBRIC.md')
    print('quality sha256', digest, flush=True)


def run(folder, aliases, models):
    old = [json.loads(s) for s in (aliases/'PAWS.jsonl').read_text().splitlines()]
    earlier = {x['source'] for x in old}
    old_texts = {x['text'] for x in old}
    if not (folder/'PAWS.jsonl').exists():
        shutil.copyfile(aliases/'PAWS.jsonl', folder/'PAWS.jsonl')
    source = json.loads((folder/'frozen.json').read_text())
    english = releases(source)
    parts = [s for text in english.values() for s in split(text)]
    mapped, meta = transform(parts, models, folder, 'PAWS')
    edits = {key:dict(A=text, PAWS=' '.join(mapped[s] for s in split(text)))
             for key,text in english.items()}
    details = {}
    for method in ('One','A8'):
        keys = [f"{i}-{0 if method=='One' else case['slot']}"
                for i,case in enumerate(source['cases'])]
        own = [edits[key]['A'] for key in keys]
        changed = [edits[key]['PAWS'] for key in keys]
        differences = [compare(a,b) for a,b in zip(own,changed,strict=True)]
        details[method] = dict(A=surfaces(own,earlier), PAWS=surfaces(changed,old_texts),
            neg_changed=sum(x['neg_change'] for x in differences),
            unchanged=sum(x['change']==0. for x in differences),
            lost_rows=sum(bool(x['removed']) for x in differences),
            mean_change=float(np.mean([x['change'] for x in differences])))
    info = dict(cases=len(edits), types=len(set(parts)), total=len(parts),
                reused_types=len(set(parts)&earlier),
                same_slot=sum(g['slot']==0 for g in source['cases']), editor=meta, details=details)
    print('edited sha256', dump(folder/'edited.json', edits))
    dump(folder/'edit_meta.json', info)
    audit(folder, edits, source['cases'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','aliases','models'):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
