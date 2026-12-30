"""Measure phrase-level convergence, lost edit signal and abstention on unmarked prose."""
import argparse
from collections import Counter
import json
from pathlib import Path

from research.meaning_joint.codec import SEEDS, words
from .data import cached, sources
from .extended import DEPTHS
from .measure import mark
from .prepare import models
from .reader import final_reader


def parity(text):
    return {w for w,n in Counter(words(text)).items() if n%2}


def compare(canonical,source,other,mode):
    counts=Counter(pairs=1)
    try:
        a,b = canonical.mapped(source,mode),canonical.mapped(other,mode)
    except KeyError:
        counts['missing']+=1
        return counts
    counts['evaluated']+=1
    if not a or not b:
        counts['neither' if not a and not b else 'one_unavailable']+=1
        return counts
    counts['both']+=1
    counts['equal']+=int(a==b)
    counts['same_parity']+=int(parity(a)==parity(b))
    return counts


def measure(docs, api, beam, depth, mode):
    canonical = api.canonical(depth)
    baseline, alternatives, unmarked=Counter(),Counter(),Counter()
    for rows in docs.values():
        article=' '.join(row[0] for row in rows)
        form = canonical.form(article,mode)
        for bits in (4,8):
            for seed in SEEDS:
                answer=mark(form,final_reader(seed,bits))
                unmarked['accepted' if answer not in ('..','!!') else 'refused']+=1
        for row in rows:
            for i,phrase in enumerate(row):
                baseline.update(compare(canonical,api.t(phrase),beam[phrase],mode))
                if i:
                    alternatives.update(compare(canonical,api.t(row[0]),api.t(phrase),mode))
    return dict(depth=depth,mode=mode,beam=baseline,editor=alternatives,unmarked=unmarked)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','root','storage','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--depth',type=int,default=12)
    args=parser.parse_args()
    docs=sources(args.corpus)
    api=models(args.root,None,args.storage)
    beam=cached(args.root,'beam')
    results=[measure(docs,api,beam,0,'pivot')]
    for depth in DEPTHS:
        if depth<=args.depth:
            for mode in ('strict','last','skip'):
                results.append(measure(docs,api,beam,depth,mode))
    args.output.write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    main()
