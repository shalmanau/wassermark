"""Private temporary cache of deterministic channels on the public snapshots."""
from pathlib import Path
import json
import sys
import time
from hashlib import sha256
from research.meaning_automatic_pivot.project import Translator,variants
from .translate import render
from wassermark.meaning_editor import sentences
from wassermark.meaning_style import filtered
from wassermark.meaning_text import Edit,words


def documents(w):
    rows=json.loads((w/'joint.json').read_text())
    index=json.loads((Path(__file__).parent/'index.json').read_text())
    for r,meta in zip(rows,index,strict=True):
        assert sha256(r['text'].encode()).hexdigest()==meta['sha256']
        yield r


def all_edits(w):
    return {r['id']:[Edit(**e) for e in r['edits']] for r in
            map(json.loads,(w/'joint_grammar'/'edits.jsonl').read_text().splitlines())}


def phrases(doc,edits):
    text=doc['text']
    choices=filtered(text,edits)
    for i,(offset,s) in enumerate(sentences(text)):
        yield i,offset,s,[(s,())]+[(t,items) for cost,t,items in variants(s,offset,choices)]


def cachepath(w,channel,doc):
    return w/'multiview'/channel/(doc['id']+'.jsonl')


def src_id(s):
    return sha256(s.encode()).hexdigest()


def read_cache(path):
    if not path.exists():return {}
    return {k:v for k,v in map(json.loads,path.read_text().splitlines())}


def run(w,channel,mode='all',start=0,stop=12):
    net=Translator(w,width=int(channel))
    edits=all_edits(w) if mode!='source' else {}
    for doc in list(documents(w))[int(start):int(stop)]:
        if mode=='feasible':
            # h requires 19 constraints for every channel. Skip only by
            # linguistic degrees of freedom before translation, not by success.
            import math
            bound=sum(math.log2(len(opts)) for _,_,_,opts in phrases(doc,edits[doc['id']]))
            if bound+5<57:
                print('outside budget',doc['id'],bound,flush=True)
                continue
        path=cachepath(w,channel+('-alt' if mode=='changed' else ''),doc)
        path.parent.mkdir(parents=True,exist_ok=True)
        cache=read_cache(path)
        t0=time.monotonic()
        old=len(cache)
        with path.open('a') as f:
            for i,_,s,opts in phrases(doc,edits.get(doc['id'],[])):
                entries=opts[1:] if mode=='changed' else opts
                for item,_ in entries:
                    key=src_id(item)
                    if key not in cache:
                        value=render(net,item)
                        cache[key]=value
                        print(json.dumps([key,value],ensure_ascii=False),file=f,flush=True)
                if i%100==99:
                    print(doc['id'],i+1,len(cache),round(time.monotonic()-t0,1),flush=True)
        print('finished',doc['id'],len(cache)-old,round(time.monotonic()-t0,1),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]),*sys.argv[2:])
