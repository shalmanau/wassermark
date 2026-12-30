"""Reveal anonymised Russian sentence pairs only. Keep the permutation internal."""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random

from .records import PROJECT, attach
from .ranking import human_groups


def permutation(groups):
    chosen = dict.fromkeys(i for seq in groups.values() for i in seq[:10])
    k = 10
    while len(chosen)<50:
        if not any(len(seq)>k for seq in groups.values()):
            raise ValueError('Insufficient unique pairs')
        for seq in groups.values():
            if k<len(seq):
                chosen.setdefault(seq[k],None)
                if len(chosen)>=50:
                    break
        k+=1
    rng=Random(1002026)
    items=list(chosen)
    rng.shuffle(items)
    return [(i, bool(rng.getrandbits(1))) for i in items]


def anonymize(rows):
    mapping=permutation(human_groups(rows))
    prompts=[]
    for i,swapped in mapping:
        r=rows[i]
        a,b=r['s'],r['t']
        prompts.append([b,a] if swapped else [a,b])
    return prompts,mapping


def digest(prompts):
    return hashlib.sha256(json.dumps(prompts,ensure_ascii=False).encode()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--report',type=Path,default=PROJECT/'scores.json')
    args=parser.parse_args()
    pairs,_=anonymize(attach(args.work,args.report,blind=True))
    data=[f"{n:02d} A {a}\n   B {b}" for n,(a,b) in enumerate(pairs,1)]
    args.out.write_text('\n'.join(data)+'\n')
    print(len(data),digest(pairs))


if __name__=='__main__':
    main()
