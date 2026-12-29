"""Catalog-only antecedent exposure, independent of all generated answers."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import itertools
import json
from math import comb, perm
from pathlib import Path
import re


HERE = Path(__file__).parent
JOHNSON = HERE.parent / 'evidence_s72' / 'johnson.json'
DIGEST = '82be2c778d9555d136bbf24581b388eb4727bb34ae40519dbc04dedc529a2e99'
DISTRACTORS = (16,39)


def exposure(n, k, triggers, targets, *, sorted_order):
    """Inclusion-exclusion on disjoint adjacent pairs; at most k//2 can occur."""
    a,b = sorted(set(triggers)), sorted(set(targets))
    if not 2 <= k <= n or set(a)&set(b) or any(t<1 or t>n for t in a+b):
        raise ValueError('invalid population or overlapping trigger and target classes')
    event = Fraction()
    for r in range(1, min(len(a),len(b),k//2)+1):
        if sorted_order:
            count = 0
            for uu in itertools.combinations(a,r):
                for vv in itertools.combinations(b,r):
                    if any(u>=v for u,v in zip(uu,vv)) or any(v>=u for v,u in zip(vv,uu[1:])):
                        continue
                    holes = sum(v-u-1 for u,v in zip(uu,vv))
                    count += comb(n-2*r-holes,k-2*r)
            term = Fraction(count,comb(n,k))
        else:
            # Choose triggers and assign distinct targets, then permute r merged units.
            count = comb(len(a),r)*perm(len(b),r)*comb(n-2*r,k-2*r)*perm(k-r)
            term = Fraction(count,perm(n,k))
        event += (-1)**(r+1)*term
    return event


def describe(p):
    return {'numerator':p.numerator,'denominator':p.denominator,
            'probability':float(p),'six_independent_at_least_one':float(1-(1-p)**6)}


def main():
    data = JOHNSON.read_bytes()
    if hashlib.sha256(data).hexdigest()!=DIGEST:
        raise ValueError('catalog changed')
    cards = json.loads(data)['extra']
    assert len(cards)==40
    out = {'catalog':DIGEST, 'distractors':DISTRACTORS,
           'any':describe(1-Fraction(comb(38,6),comb(40,6)))}
    for key,pattern in (('initial',r'^(?:she|her)\b'),('anywhere',r'\b(?:she|her)\b')):
        targets = [i for i,t in enumerate(cards,1) if i not in DISTRACTORS and re.search(pattern,t,re.I)]
        out[key] = {'targets':targets}
        for order,flag in (('catalog',True),('shuffle',False)):
            p = exposure(40,6,DISTRACTORS,targets,sorted_order=flag)
            out[key][order] = describe(p)
    (HERE/'exposure.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(out)


if __name__ == '__main__':
    main()
