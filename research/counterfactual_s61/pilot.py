"""S61. Reconstruct the changed words, subtracting what was already shared."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import resource
import time

from research.rewriting.generate import Paraphraser, split
from research.rewriting.weights import MANIFEST, sha
from research.trace_s49.cpu import save
from wassermark.wordcode import words


HERE=Path(__file__).parent
SOURCE=HERE.parent/"prose_variants/withheld.json"
TOKEN=re.compile(r"[а-яё]+|[a-z]+|\d+",re.I)
NEG={"не","нет","никогда","ничего","вовсе","нельзя","никто","без","ни","никак","лишь","только"}
ARMS=("first","nearest","reverse","gain","positive","direct_near","reverse_near","gain_near")


def sequence(s):
    return tuple(TOKEN.findall(s.lower().replace("ё","е")))


def distance(x,y):
    previous=list(range(len(y)+1))
    for i,a in enumerate(x,1):
        now=[i]
        for j,b in enumerate(y,1):
            now.append(min(now[-1]+1,previous[j]+1,previous[j-1]+int(a!=b)))
        previous=now
    return previous[-1]


def lcs(a,b):
    """The lexicographically smallest of the longest subsequences, in either direction."""
    old=[()]*(len(b)+1)
    for x in a:
        row=[()]
        for j,y in enumerate(b):
            if x==y:
                best=old[j]+(x,)
            elif len(old[j+1])!=len(row[-1]):
                best=max((old[j+1],row[-1]),key=len)
            else:
                best=min(old[j+1],row[-1])
            row.append(best)
        old=row
    return old[-1]


def cap_words(s):
    return Counter(t for t in TOKEN.findall(s)[1:] if t[0].isupper())


def reason(src,alt):
    if (not alt or alt[-1]!="." or not alt[0].isupper() or re.search(r"[.!?]",alt[:-1])
            or re.search(r"[^А-Яа-яЁёA-Za-z0-9 ,:–—.«»()-]",alt)):
        return "shape"
    if re.findall(r"\d+",src)!=re.findall(r"\d+",alt):
        return "numbers"
    x,y=sequence(src),sequence(alt)
    if [t for t in x if t in NEG]!=[t for t in y if t in NEG]:
        return "negation"
    a,b=cap_words(src),cap_words(alt)
    if a-b or any(t.lower().replace("ё","е") not in x for t in b-a):
        return "names"
    s,t=words(src),words(alt)
    d=distance(s,t)
    if not d:
        return "copy"
    if d*2>max(len(s),len(t)):
        return "distance"
    return None


def proposals(net,sentence):
    import torch
    tokens=net.tok(sentence,return_tensors="pt")
    if tokens.input_ids.shape[1]>96:
        raise ValueError("pilot sentence too long")
    with torch.inference_mode():
        for width in (0,6):
            output=net.model.generate(**tokens,do_sample=False,num_beams=8,num_return_sequences=8,
                                      max_new_tokens=64,encoder_no_repeat_ngram_size=width)
            for i,text in enumerate(net.tok.batch_decode(output,skip_special_tokens=True)):
                yield width,i,text.strip()


def likelihood(net,pairs):
    """Teacher-forced full sequence log likelihood. Include EOS, exclude padding."""
    import torch
    seq=list(dict.fromkeys(pairs))
    result={}
    with torch.inference_mode():
        for i in range(0,len(seq),8):
            part=seq[i:i+8]
            data=net.tok([b for a,b in part],padding=True,return_tensors="pt")
            labels=net.tok([a for a,b in part],padding=True,return_tensors="pt")
            y=labels.input_ids.masked_fill(labels.attention_mask==0,-100)
            logits=net.model(**data,labels=y,use_cache=False).logits
            ll=-torch.nn.functional.cross_entropy(logits.transpose(1,2),y,reduction="none",ignore_index=-100)
            for pair,total,length in zip(part,ll.double().sum(dim=-1).tolist(),
                                         labels.attention_mask.sum(dim=1).tolist(),strict=True):
                result[pair]=(total,length)
    return result


def rankings(options):
    if not options:
        return dict.fromkeys(ARMS)
    nearest=min(v['cost'] for v in options)
    close=[v for v in options if v['cost']==nearest]
    gain=max(options,key=lambda v:v['gain'])
    chosen=dict(first=options[0],nearest=close[0],reverse=max(options,key=lambda v:v["reverse"]),
                gain=gain,positive=gain if gain["gain"]>0 else None,
                direct_near=max(close,key=lambda v:v['direct_per_token']),
                reverse_near=max(close,key=lambda v:v['reverse']),gain_near=max(close,key=lambda v:v['gain']))
    return {k:v['candidate'] if v is not None else None for k,v in chosen.items()}


def evaluate(net,sentence):
    tests=[]
    seen=set()
    pairs=[]
    x=sequence(sentence)
    s=" ".join(x)
    for width,i,alt in proposals(net,sentence):
        item=dict(width=width,index=i,candidate=len(tests),text=alt)
        tests.append(item)
        error=reason(sentence,alt)
        form=tuple(words(alt))
        if not error and form in seen:
            error="duplicate"
        if error:
            item['reject']=error
            continue
        seen.add(form)
        y=sequence(alt)
        t=" ".join(y)
        c=" ".join(lcs(x,y))
        item.update(cost=distance(words(sentence),words(alt)),target=t,common=c)
        pairs.extend(((s,t),(s,c),(t,s),(t,c)))
    ll=likelihood(net,pairs)
    allowed=[]
    for item in tests:
        if 'reject' in item:
            continue
        t,c=item.pop('target'),item['common']
        rev,den=ll[s,t]
        fwd,n=ll[t,s]
        a=rev-ll[s,c][0]
        b=fwd-ll[t,c][0]
        item.update(reverse=rev,reverse_per_token=rev/den,direct=fwd,direct_per_token=fwd/n,
                    forward_gain=b,reverse_gain=a,gain=min(a,b)/item['cost'])
        allowed.append(item)
    return dict(source=sentence,proposals=tests,best=rankings(allowed))


def run(models,dest):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(610095)
    folder=models/'ru-t5'
    config=json.loads(MANIFEST.read_text())["ru-t5"]
    for name,spec in config["files"].items():
        if sha(folder/name)!=spec['sha256']:
            raise ValueError("wrong checkpoint "+name)
    start=time.perf_counter()
    net=Paraphraser(folder,'ru')
    script_hash=sha(Path(__file__))
    meta=dict(input=sha(SOURCE),source=script_hash,model=config["revision"],
              versions={k:version(k) for k in ('torch','transformers','sentencepiece')})
    records=[]
    if dest.exists():
        data=json.loads(dest.read_text())
        if data['metadata']!=meta:
            raise ValueError('incompatible partial results')
        records=data['records']
    i=0
    for doc in json.loads(SOURCE.read_text()):
        for j,s in enumerate(split(doc['text'])):
            if i>=len(records):
                t=time.perf_counter()
                item=evaluate(net,s)
                item.update(doc=doc['id'],slot=j,seconds=time.perf_counter()-t)
                records.append(item)
                save(dest,dict(metadata=meta,records=records))
                print(i,doc['id'],j,sum("reject" not in v for v in item['proposals']),
                      int(item["best"]["positive"] is not None),round(item['seconds'],2),flush=True)
            if (records[i]["source"],records[i]["doc"],records[i]["slot"])!=(s,doc["id"],j):
                raise ValueError("mismatch")
            i+=1
    if len(records)!=i:
        raise ValueError("unexpected rows")
    print("done",i,round(time.perf_counter()-start,1),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('models',type=Path)
    cli.add_argument('dest',type=Path)
    opt=cli.parse_args()
    run(opt.models,opt.dest)
