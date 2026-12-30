"""Measure compact lexical projections with no changes to the site protocol."""
from collections import Counter
import json
from pathlib import Path
import sys
import re
import random
from functools import lru_cache

from research.meaning_studio.negatives import KEYS
from wassermark.meaning_text import (_Profile, _pieces, _options, _digest, _polynomial_product,
    Edit, apply, words, serialize, WORD_RE, encode, decode, WIDTH, CHECK,valid_message,deserialize)
from wassermark.meaning_short import ALPHABET, write_short,tentative
from wassermark.meaning_select import capacity, select


def lexicon(spans):
    counts=Counter()
    for a,b,n,m,high,q in spans:
        if min(n,m)==0:continue
        for w in set(words(a))^set(words(b)):
            counts[w]+=high+.25*(n+m)
    return [w for w,s in sorted(counts.items(),key=lambda z:(-z[1],z[0]))]


class Projection(_Profile):
    def __init__(self,p,key,retain):
        super().__init__(p,True,key+b'/sparse/v1')
        self.retain=retain
        self.check=CHECK
        self.offset=_digest(self.key,b'offset')

    def name(self,w):
        return w if (self.retain is None or not w or (w.isdecimal() and
                 getattr(self.retain,'numerals',True)) or w in self.retain) else '*'

    def _links(self,left,seq,right):
        prev=self.name(left)
        anchor=getattr(self.retain,"anchor",False)
        value=0
        for word in (*seq,right):
            node=self.name(word)
            if prev!='*' or node!='*':
                a,b=(left,word) if anchor else (prev,node)
                value^=_digest(self.key,b'pair:'+a.encode()+b'\0'+b.encode())
            prev,left=node,word
        return value

    def _symbol(self,i,v):
        # Linear map shared by the expression for a sentence and each local delta.
        col=_digest(self.key,b'id:'+i.to_bytes(4,'little'))&0xffffffff
        return _polynomial_product(v,col|1)&((1<<WIDTH)-1)


def attempt(text,edits,mail,key,retain,short):
    p=_pieces(text)
    pr=Projection(p,key,retain)
    value,size=serialize(mail)
    width=14 if short else CHECK+size
    mask=(1<<width)-1
    val=(ALPHABET.index(mail)<<7) if short else value<<CHECK
    opts,variants=_options(p,pr,edits,width)
    if capacity(opts)+5<width:return
    steps=select(opts,(val^pr.value())&mask,width)
    if not steps:return
    doc=apply(text,[variants[i] for i in steps])
    if not doc or doc==text:return
    got=Projection(_pieces(doc),key,retain).value()
    if got&mask != val:raise ValueError('inconsistent projection')
    if not short:assert deserialize(got>>CHECK,WIDTH-CHECK)==mail
    return doc,len(steps)


def survival(text,retain,rng,size=120):
    # For equal-length token edits, test equality of the final projected
    # measurement. A strict lower bound when changed values could collide.
    p=_pieces(text)
    pr=Projection(p,KEYS[0],retain)
    ok=0
    for _ in range(size):
        i=rng.randrange(len(p.tokens))
        word=rng.choice(p.tokens)
        while word==p.tokens[i]:word=rng.choice(p.tokens)
        d=pr.delta(Edit(p.starts[i],p.ends[i],word))
        if d and d[2]==0:ok+=1
    return ok


def run(w,output,*,custom=None,path='main'):
    vocab=lexicon(json.loads((w/'spans.json').read_text()))
    views={'B':False,'A':False,'groups':None,**{str(n):set(vocab[:n]) for n in (32,128,512,2048)}}
    if custom is not None:views=custom
    res=[]
    for group,folder in [('grammar',w/'fast'),('combined',w/'channel/subject'/path/'edits')]:
        for file in sorted(folder.glob('*.json')):
            r=json.loads(file.read_text())
            s=r['text']
            edits=[Edit(**e) for e in r.get('combined',r['edits'])]
            trials=[]
            for short in (False,True):
                for name,keep in views.items():
                    if name=='A' and short:continue
                    record=dict(method=name,short=short,accepted=0,retained=0,changes=0,draws=0,n=0)
                    for key in KEYS:
                        for msg in ('h','я'):
                            record['n']+=1
                            if keep is False:
                                q=write_short(s,msg,edits,key=key) if short else encode(s,msg,edits,key=key,protect=name=='A')
                                out=(q.text,len(q.edits)) if q and q.edits else None
                            else:out=attempt(s,edits,msg,key,keep,short)
                            if out:
                                record['changes']+=out[1]
                                record['accepted']+=1
                                record['draws']+=120
                                if name=='A':record['retained']+=120
                                elif name!='B':record['retained']+=survival(out[0],keep,random.Random(730+record['n']))
                    trials.append(record)
            print(file.stem,' '.join(str(q['accepted']) for q in trials),flush=True)
            res.append(dict(doc=file.stem,type=group,trials=trials))
            output.write_text(json.dumps(res,indent=2)+'\n')
    return res


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
