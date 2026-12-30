"""Optimistic rate with raw alternatives. NO quality guarantee or live release."""
from collections import Counter
import argparse
from pathlib import Path
import math
import json
from wassermark.meaning_text import WORD_RE, words, Edit, encode, decode, estimate

def values(text, s, t, offset, kind):
    old,new = list(WORD_RE.finditer(s)),list(WORD_RE.finditer(t))
    if not old or not new or s[:old[0].start()]!=t[:new[0].start()] or s[old[-1].end():]!=t[new[-1].end():]:
        return
    a = 0
    while (a+1<min(len(old),len(new))
           and s[:old[a+1].start()]==t[:new[a+1].start()]):
        a+=1
    b = 1
    while (a+b<min(len(old),len(new))
           and s[old[-b-1].end():]==t[new[-b-1].end():]):
        b+=1
    i,j = old[a].start()+offset,old[-b].end()+offset
    q = t[new[a].start():new[-b].end()]
    assert text[i:j]==s[i-offset:j-offset]
    assert s[:i-offset]+q+s[j-offset:]==t
    if words(text[i:j])==words(q):
        return
    return Edit(i,j,q,1.0+.03*(len(old)-a-b),kind)


def run(corpus,results,t5):
    q = {(row['id'].rsplit('/',1)[0],row['id'][-1]):row['text'].strip() for row in map(json.loads,results.read_text().splitlines())}
    beams = {f"{r['doc']}/{r['i']}":[k['s'] for k in r['alts']] for r in map(json.loads,t5.read_text().splitlines())}
    stats=[]
    for doc in json.loads(corpus.read_bytes())[:6]:
        text=' '.join(doc['sentences'])
        for profile in ('order','qwen','t5','both','everything'):
            offset=0
            choices = []
            for i,s in enumerate(doc['sentences']):
                name=f"{doc['id']}/{i}"
                variants = []
                if profile!='t5':
                    variants.extend((q[name,str(k)],'qorder') for k in range(2))
                if profile in ('qwen','everything'):
                    variants.append((q[name,'2'],'qfree'))
                if profile in ('t5','both','everything'):
                    variants.extend((v,'t5') for v in beams[name])
                for v,kind in variants:
                    if profile!='everything' and Counter(words(s))!=Counter(words(v)):continue
                    ed=values(text,s,v,offset,kind)
                    if ed:choices.append(ed)
                offset+=len(s)+1
            r=dict(id=doc['id'],words=len(words(text)),mode=profile,options=len(choices),
                   ceiling=round(estimate(text,choices),2))
            for message in ('5','h','Я','hu'):
                result=encode(text,message,choices)
                if result:
                    assert decode(result.text).message==message
                    r[message]=dict(edits=len(result.edits),protected=result.protected)
                else:r[message]=None
            stats.append(r)
            print(r['id'],profile,r['words'],r['ceiling'],*[y if not r[y] else '+' if r[y]['protected'] else '-' for y in ('5','h','Я','hu')],flush=True)
    return stats


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for arg in ('corpus','qwen','beam','out'): cli.add_argument(arg,type=Path)
    opt = cli.parse_args()
    res=run(opt.corpus,opt.qwen,opt.beam)
    opt.out.write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n')
