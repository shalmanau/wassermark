"""Closing the last five-cell exception. No story format or key changes on failure."""
from collections import Counter
import json
from itertools import permutations
from pathlib import Path
import time
import numpy as np
from wassermark.event_code import EventCode,EventKey,EXTENDED as Q,plan,radius,rs
from wassermark.event_text import EventText,_WORD,normalize
from wassermark import event_extra as lex
from .run_two import MESSAGES,erase_and_change
from .run_auto import pack

KEYS=(633201,633203,633207)
HERE=Path(__file__).parent


def classify(reader,rows,n,data):
    r=reader.read(rows)
    return 'correct' if r.detected and r.size==n and r.data==data else 'wrong' if r.detected else 'refused'


def mixed(n,seed,*,version="plus"):
    expanded=EventCode(EventKey.demo(seed,q=Q),version=version)
    control=EventCode(EventKey.demo(seed))
    records=[]
    times=[]
    for s in range(max(4,rs.DIM[n]),3*n+1):
        gen=np.random.default_rng([633211,n,s,seed])
        e=radius(n,s,version)
        counts=Counter()
        for i in range(100):
            w=int(gen.integers(n+1))
            msg=gen.bytes(w) if w else None
            places=gen.permutation(n*3)
            edits=[(int(j),float(gen.random())) for j in places[:e]]
            shuffle=gen.permutation(n)
            for tag,reader in ((version,expanded),('c',control)):
                q=reader.key.q
                source=sum(reader.encode(msg,n=n),())
                vals=list(source)
                for j in places[s:]:
                    vals[j]=None
                for jj,(j,u) in enumerate(edits):
                    vals[j]=source[(j+3)%(3*n)] if i%2==1 and jj==0 else (source[j]+1+int(u*(q-1)))%q
                    assert vals[j]!=source[j]
                rows=pack(vals)
                rows=[rows[t] for t in shuffle]
                start=time.process_time_ns()
                status=classify(reader,rows,n,msg)
                if tag==version:
                    times.append((time.process_time_ns()-start)/1.e6)
                counts[tag+"_"+status]+=1
        records.append(dict(s=s,e=e,**dict(counts)))
    return dict(n=n,seed=seed,groups=records,ms=np.percentile(times,[50,95,99]).tolist())


def two(seed,*,version="plus"):
    reader=EventCode(EventKey.demo(seed,q=Q),version=version)
    counts=Counter()
    for data in MESSAGES:
        rows=reader.encode(data)
        for i,j in permutations(range(6),2):
            for x in range(Q):
                if x!=rows[j//3][j%3]:
                    observation=erase_and_change(rows,i,j,x)
                    counts[classify(reader,observation,2,data)]+=1
    return dict(seed=seed,**dict(counts))


def texts(n,lang,*,version="plus"):
    counts=Counter()
    failures=[]
    times=[]
    for k,data in enumerate((bytes(n),b'\xff'*n)):
        reader=EventText(EventKey.demo(KEYS[k],q=Q),version=version)
        rows=reader.encode(data,n=n)
        original=lex.render(rows,lang)
        clean=lex.extract(original)
        assert clean==rows
        def try_text(label,text):
            start=time.process_time_ns()
            z=reader.detect(text)
            times.append((time.process_time_ns()-start)/1e6)
            outcome='correct' if z.detected and z.data==data and z.size==n else 'wrong' if z.detected else 'refused'
            counts[label+'_'+outcome]+=1
            if outcome!="correct" and len(failures)<5:
                failures.append([label,text])
        try_text("original",original)
        try_text("unformatted"," ".join(original.replace('.','').upper().replace('Ё','Е').split()))
        hits=[m for m in _WORD.finditer(original) if normalize(m[0]) in lex.aliases()]
        field="form" if lang=="ru" else "en"
        assert len(hits)==n*3
        for t,m in enumerate(hits):
            a,x=lex.aliases()[normalize(m[0])]
            try_text('erasure',original[:m.start()]+original[m.end():])
            for role in range(3):
                if role!=a and n not in (2,8):
                    continue
                for target,entry in enumerate(lex.vocabulary()[role]):
                    if target==x and role==a:
                        continue
                    label='same' if role==a else 'other'
                    try_text(label,original[:m.start()]+entry[field]+original[m.end():])
        if n==2:
            for i,j in permutations(range(6),2):
                for x in ((rows[j//3][j%3]+1)%Q,rows[1-j//3][j%3]):
                    try_text('one_each',lex.render(erase_and_change(rows,i,j,x),lang))
        for m in _WORD.finditer(original):
            if normalize(m[0]) in lex.aliases():
                continue
            for role in range(3):
                replacement=lex.vocabulary()[role][(k+161)%Q][field]
                try_text("spill",original[:m.start()]+replacement+original[m.end():])
    return dict(n=n,lang=lang,counts=dict(counts),ms=np.percentile(times,[50,95,99]).tolist(),
                failures=failures)


def run():
    peak=max((plan(r,s,'plus')[1],r,s) for r in range(1,9) for s in range(r,r*3+1))
    assert peak[0]<=.001
    merged=[mixed(n,seed) for n in range(2,9) for seed in KEYS]
    twice=[two(seed) for seed in KEYS]
    print('tables',twice,flush=True)
    (HERE/'plus.json').write_text(json.dumps(dict(maximum=peak,mixed=merged,two=twice),indent=2)+"\n")
    items=[]
    for n in range(2,9):
        for lang in ('ru','en'):
            row=texts(n,lang)
            items.append(row)
            print(n,lang,row['counts'],row['ms'][:2],flush=True)
    (HERE/'plus_text.json').write_text(json.dumps(items,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    run()
