"""Reproduce B/C decisions independently of PyTorch and of the generation loop."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import re

import numpy as np
from tokenizers import Tokenizer

from research.trace_s49.audit import check_text, verify_rows
from research.trace_s49.steps import PAD, START, END, Step
from wassermark.lexical_pivot import Lexicon
from wassermark.pivot_sampling import Projection, pools
from .archive import digest, jobs, load_tokenizer, SOURCE

HERE=Path(__file__).parent
LIMIT=320
FIELDS=("slot","forward","open","chosen","mode","boundary","top_mass","confidence",
        "ids","logits","priorities")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def confidence_ok(priorities, logged):
    """Compare two FP32 reductions, never change the actual argmax rule."""
    best, second = sorted(map(float, priorities), reverse=True)[:2]
    err = abs(best-float(logged))
    if err <= 2e-5*float(logged)+1e-7:
        return True
    # FP32 softmax and exp(max-logsumexp) use different reductions on >150k IDs.
    # A marginally larger error requires a 100-fold margin over the runner-up.
    return (err <= 256*np.finfo(np.float32).eps*float(logged)+1e-7
            and best-second > 100*err)


def verify(item, data):
    """Check reveal order and selection, including holes before/after an early EOS."""
    arm=item['arm']
    require(arm in ('B','C'), "unexpected arm")
    n=item['decisions']
    size=len(item['ids'])
    require(size==item['tokens'] and 0<=size<=n<=LIMIT and size<=LIMIT, "decision count")
    require(item['capped']==(size==LIMIT) and set(data)==set(FIELDS), "cap or columns")
    for field in FIELDS:
        m=64 if field in ('ids','logits') else 8 if field=='priorities' else 1
        require(data[field].shape==((n,m) if m>1 else (n,)), "invalid "+field)
        require(np.all(np.isfinite(data[field])), "nonfinite "+field)
    require(np.all(np.diff(data["logits"],axis=1)<=0), "top-k not sorted")
    require(np.all(np.diff(np.sort(data["ids"],axis=1),axis=1)>0), "top-k repeated")
    require(np.all((data["ids"]>=0)&(data["ids"]<=END)&(data["ids"]!=START)), "bad ID")
    raw=data['logits'].astype(float)
    expected=np.exp(raw-raw[:,:1]).sum(1)*data['confidence']
    require(np.allclose(expected,data['top_mass'],rtol=1.e-5,atol=1.e-7),"mass mismatch")
    require(np.all((data['top_mass']>0)&(data['top_mass']<=1.0001)), "mass outside [0,1]")
    generated={}
    records=[]
    offset=item["prompt_tokens"]
    require(offset>32, "short input")
    first_forward=1+int(offset%32!=0)
    rng=np.random.default_rng(item['seed'])
    stopped=False
    frontier=0
    for i,slot in enumerate(data['slot'].tolist()):
        f=int(data['forward'][i])
        require(not stopped and f==i+first_forward, "nonsequential call after stop")
        require(slot not in generated and 0<=slot<LIMIT, "repeated or invalid position")
        base=frontier+offset
        boundary=base%32==0
        # The first slot of a block is committed by the preceding block.
        require(bool(data["boundary"][i])==boundary,"wrong boundary status")
        if boundary:
            positions=[frontier]+[-1]*7
        else:
            start=base//8*8-offset
            positions=[j if 0<=j<LIMIT and j not in generated else -1 for j in range(start,start+8)]
        priorities=data["priorities"][i]
        require(np.all((priorities==-1.)==(np.asarray(positions)==-1)),"invalid subblock mask")
        require(all(0<float(c)<=1 for c,j in zip(priorities,positions) if j>=0),"invalid priority")
        req=positions[int(np.argmax(priorities))]
        require(slot==req,"not the most confident available slot")
        ready=slot==frontier
        require(ready==bool(data['open'][i]),"incorrect readiness")
        v=raw[i]
        p=np.exp((v-v[0])/.75)
        p/=p.sum()
        options=data['ids'][i].tolist()
        mode=int(data['mode'][i])
        chosen=int(data['chosen'][i])
        if arm=='B':
            require(confidence_ok(priorities,data["confidence"][i]),
                    "mode confidence mismatch")
            index=min(int(np.searchsorted(np.cumsum(p),rng.random(),side='right')),63)
            require(options[index]==chosen,"wrong seeded sample")
        else:
            require(mode==chosen,"greedy mismatch")
            index=options.index(chosen) if chosen in options else None
        if mode in options:
            require(v[options.index(mode)]==v[0],"mode differs from top-k")
        else:
            require(arm=='C' and item["failed"] and i==n-1,"mode outside support")
        records.append(Step(slot,f,ready,slot<size,item['ids'][:slot] if ready else None,
                            options,p,index))
        generated[slot]=chosen
        if slot<size:
            require(chosen==item["ids"][slot] and 0<=chosen<PAD, "visible ID mismatch")
        while frontier in generated and generated[frontier]<PAD:
            frontier+=1
        stopped=frontier==LIMIT or frontier in generated
    require(frontier==size and item['forwards']==n+first_forward-1, "invalid end or calls")
    if item["failed"]:
        require(arm=="C" and generated[slot]>=PAD and generated[slot]!=END,"spurious failure")
    else:
        require(stopped, "incomplete text")
        if frontier<LIMIT:
            require(generated[frontier] in ((END,) if arm=='C' else (PAD,END)), "no stop")
    return records


def collect(root, baseline, tok, *, partial=False):
    meta=json.loads((root/'run.json').read_bytes())
    original=json.loads((SOURCE/'audit_fastcpu.json').read_bytes())['files']
    require(digest(baseline/'fast.jsonl')==original['fast.jsonl'], "wrong reference")
    require(digest(HERE/'order.py')==meta['program_sha256'] and meta['warm_verified']==8,
            "program changed or warm-up failed")
    require(meta['limit']==LIMIT and meta['revision']=='25093b6f63300adfd57f72145083c8a528fe4f16',
            "unregistered model or limit")
    lines=list(map(json.loads,(baseline/'fast.jsonl').read_bytes().splitlines()))[:4]
    for job,base in zip(jobs()[:4],lines,strict=True):
        check_text(tok,base,job)
        path=baseline/base['file']
        require(digest(path)==original[path.name], "wrong baseline")
        base['arm']='A'
        base['failed']=False
        with np.load(path,allow_pickle=False) as data:
            records=verify_rows(data,base)
        yield base,records
        for arm in ('B','C'):
            stem=arm+'-'+job['id']
            if partial and stem+'.json' not in meta['files']:
                continue
            for ext in ('.json','.npz'):
                require(digest(root/(stem+ext))==meta['files'][stem+ext], "changed test data")
            item=json.loads((root/(stem+'.json')).read_bytes())
            require(item["arm"]==arm and item['file']==stem+'.npz', "wrong row")
            check_text(tok,dict(item,file=base['file']),job)
            with np.load(root/item['file'],allow_pickle=False) as z:
                new=verify(item,dict(z))
            yield item,new


def starts(tok,item,terms):
    """Ranges are byte offsets, including tokens made of partial UTF-8 bytes."""
    ids=item['ids']
    raw=tok.decode(ids,skip_special_tokens=False)
    m=list(re.finditer('[a-zA-Zа-яА-ЯёЁ]+',raw))
    require([s.group().lower().replace('ё','е') for s in m]==terms, "word projection mismatch")
    ends=list(itertools.accumulate(len(tok.id_to_token(t)) for t in ids))
    if not item["partial"]:
        require((ends[-1] if ends else 0)==len(raw.encode()),"invalid BPE offset")
    idx=defaultdict(list)
    for i,s in enumerate(m):
        idx[bisect_right(ends,len(raw[:s.start()].encode()))].append(i)
    return idx


def entropy(prob):
    return -math.fsum(float(p)*math.log2(float(p)) for p in prob if p>0)


def exposure(tok,lex,project,item,records):
    """S50 opportunity at real word starts, always in revelation order."""
    terms,edges=lex.edges(item['text'])
    starts_at=starts(tok,item,terms)
    retired=set()
    out=Counter(answers=1,words=len(terms),tokens=item["tokens"],decisions=item["decisions"],
                calls=item["forwards"],capped=int(item["capped"]),failed=int(item["failed"]),
                elapsed_s=item["seconds_including_trace"])
    for s in records:
        if s.visible:
            out['q_entropy_bits']+=entropy(s.prob)
            out['mode_KL_to_q_nats']+=-math.log(float(s.prob[0]))
            out['reverse_KL_infinite']+=int(np.sum(s.prob>0)>1)
            out['open_slots']+=int(s.ready)
            out['nonmodal']+=int(s.selected!=0)
            out['generator_bits']+=entropy(s.prob) if item['arm']!='C' else 0.
        if not s.ready:
            continue
        if s.visible:
            out['ready_heads']+=len(starts_at.get(s.slot,()))
        if item['arm']=='C':
            continue
        events=project.project(s.prefix,s.options)[2]
        _,mass=pools(events,s.prob,retired)
        winner=events[s.selected]
        if winner in retired:
            winner=None
        if s.visible:
            out['event_entropy_bits']+=entropy(mass.values())
            out['keyed_mass']+=sum(p for e,p in mass.items() if e is not None)
            headp=[p for e,p in mass.items() if e is not None and len(e[1])==1]
            out['head_entropy_bits']+=entropy(headp+[max(0.,1.-math.fsum(headp))])
            out['head_mass']+=math.fsum(headp)
            for i in starts_at.get(s.slot,()):
                if i and winner==edges[i-1].features()[0]:
                    out['aligned']+=1
                    if len(mass)>1:
                        out['aligned_competitive']+=1
                        out['other_mass_when_win']+=max(0.,1.-mass[winner])
                        out['other_heads_when_win']+=max(0.,math.fsum(headp)-mass[winner])
                        out['aligned_with_other_head']+=int(len(headp)>1)
        if winner is not None:
            retired.add(winner)
    return dict(out)


def evaluate(root,baseline,model,reader,*,partial=False):
    tok=load_tokenizer(model)
    r=Tokenizer.from_file(str(reader))
    lexical,proj=Lexicon(r),Projection(r)
    result={name:dict(rows=[],totals=Counter()) for name in 'ABC'}
    for item,records in collect(root,baseline,tok,partial=partial):
        target=result[item["arm"]]
        stats=exposure(tok,lexical,proj,item,records)
        target['rows'].append(dict(id=item['id'],counts=stats))
        target['totals'].update(stats)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('ref',type=Path)
    cli.add_argument('model',type=Path)
    cli.add_argument('reader',type=Path)
    cli.add_argument('--partial',action='store_true')
    cli.add_argument('--save',type=Path)
    args=cli.parse_args()
    if args.partial and args.save:
        raise SystemExit("partial runs cannot be saved")
    scores=evaluate(args.out,args.ref,args.model,args.reader,partial=args.partial)
    for name,value in scores.items():
        print(name,json.dumps(value['totals']))
    if args.save:
        args.save.write_text(json.dumps(scores,indent=2,sort_keys=True)+'\n')
