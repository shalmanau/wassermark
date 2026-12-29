"""One-word edits within and beyond each frozen set of fictional variants."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from math import prod
from pathlib import Path

from wassermark.prose_variants import collect, apply, read, VariantError
from wassermark.wordcode import words
from .frontier import analyse, LEVELS


HERE=Path(__file__).parent
BIOGRAPHIES=HERE.parent/'prose_variants'/'withheld.json'
SHA256='e2095b4845c06a63271fec8e0d369f165a148bb87f6913e42bffad82292481f6'
WIDTHS=(1,2,256,676,2**16,2**64)
EXTERNAL={1:[('небольшом','маленьком'),('прежних','бывших')],
          2:[('коротким','небольшим'),('рассказы','истории')],
          3:[('окончила','закончила'),('использовать','применять')]}


def single(a,b):
    return len(a)==len(b) and sum(x!=y for x,y in zip(a,b))==1


def substitute(w,old,new):
    ix=[i for i,t in enumerate(w) if t in old]
    if len(ix)!=1:
        return None
    i=ix[0]
    changed=w[:i]+(new,)+w[i+1:]
    return changed if single(changed,w) else None


def originals(text):
    radices=[len(s.variants) for s in collect(text)]
    seen={}
    rejected=0
    for choice in product(*(range(d) for d in radices)):
        try:
            result=apply(text,choice)
            if read(result)!=list(zip(choice,radices)):
                rejected+=1
                continue
        except VariantError:
            rejected+=1
            continue
        string=tuple(words(result))
        seen.setdefault(string,len(seen))
    return seen,dict(radices=radices,combinations=prod(radices),rejected=rejected,
                     collisions=prod(radices)-rejected-len(seen))


def edits(seq,doc):
    internal=[[z for z in seq if single(w,z)] or [None] for w in seq]
    external=[[substitute(w,[old],new) for old,new in EXTERNAL[doc]] for w in seq]
    merged=[[substitute(w,['но','однако'],'а')] for w in seq]
    channels={'internal':[[z] for z in internal],
              'external':[[z] for z in external]}
    if doc!=1:
        channels['merged']=[[z] for z in merged]
    channels['mixed']=list(zip(internal,external))
    for name,groups in channels.items():
        labels=dict(seq)
        rows=[]
        for parts in groups:
            row=Counter()
            for outcomes in parts:
                for z in outcomes:
                    j=None if z is None else labels.setdefault(z,len(labels))
                    row[j]+=F(1,len(parts)*len(outcomes))
            rows.append(dict(row))
        incoming=Counter(j for row in rows for j in row if j is not None)
        yield name,rows,dict(inside=sum(j<len(seq) for j in incoming),
             outside=sum(j>=len(seq) for j in incoming),
             in_degree=dict(sorted(Counter(incoming.values()).items())),
             failed_rows=sum(None in row for row in rows),
             inside_degree=dict(sorted(Counter(sum(j is not None and j<len(seq) for j in row)
                                              for row in rows).items())))


def ideal(q,a,m,robust):
    if q not in (2,3) or not 0<a<=F(1,q) or m<1:
        raise ValueError('Outside the stated construction')
    b=0
    while q**b*a<m*(1+(q-1)*b*robust):
        b+=1
    d=(q-1)*b
    s=0
    while q**s<1+d:
        s+=1
    if robust:
        assert q**(b-s)>=m
    return b


def run(reference=None):
    raw=BIOGRAPHIES.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA256:
        raise ValueError('Biographies changed')
    docs={}
    for bio in json.loads(raw):
        doc=bio['id']
        seq,stats=originals(bio['text'])
        print(doc,len(seq),stats)
        channels={}
        for name,rows,profile in edits(seq,doc):
            ref=None if reference is None else reference['docs'][str(doc)]['channels'][name]['bounds']
            summary=analyse(rows,WIDTHS,reference=ref)
            channels[name]=dict(transitions=profile,bounds=summary)
            print(name,profile,summary['levels']['1/1000']['1']['free'])
        docs[str(doc)]=dict(originals=stats,channels=channels)
    thresholds={str(a):{str(m):{str(q):[ideal(q,a,m,r) for r in (False,True)]
                                 for q in (2,3)} for m in WIDTHS} for a in LEVELS}
    print('Minimum lengths',thresholds)
    return dict(docs=docs,thresholds=thresholds)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'word_cap.json')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    saved=json.loads(args.out.read_text()) if args.verify else None
    encoded=json.dumps(run(saved),ensure_ascii=False,separators=(',',':'))+'\n'
    if args.verify:
        assert json.loads(encoded)==saved
        print('Verified')
    else:
        args.out.write_text(encoded)


if __name__=='__main__':
    main()
