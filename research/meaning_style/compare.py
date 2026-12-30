"""Measure screened selections on frozen banks. Nothing here opens the new test."""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
from collections import Counter
import json
import sys

from wassermark.meaning_style import filtered,guarded,conflict
from wassermark.meaning_protocol import read,choose,protected
from wassermark.meaning_text import Edit,estimate,words,SEED


def options(w):
    for f in sorted((w/'bank3').glob('wiki-*.json')):
        doc=json.loads(f.read_text())
        yield f.stem,doc['text'],[Edit(**e) for e in doc['edits']],'dev' if doc['summary']['words']<400 else 'extended'
    docs={d['id']:d for d in json.loads((w/'s115.json').read_text())}
    for r in map(json.loads,(w/'longdata/edits.jsonl').read_text().splitlines()):
        d=docs[r['id']]
        yield r['id'],d['text'],[Edit(**e) for e in r['edits']],d['group']


def run(w,output):
    rows=[]
    private=[]
    for doc,text,edits,group in options(w):
        stats=[]
        for mode,bank in [('v4',edits),('safe',filtered(text,edits)),('strict',filtered(text,edits,no_order=True))]:
            attempts=[]
            for msg in (('h','я','да') if group=='dev' else ('h','036cf7c6aea61b1f')):
                def tryit(opts):
                    return protected(text,msg,opts,key=SEED) or choose(text,msg,opts,short=len(msg)==1,key=SEED)
                packet=tryit(bank) if mode=='v4' else guarded(text,bank,tryit)
                data=dict(message=msg)
                if packet:
                    value=read(packet.text)
                    assert value and value.message==msg
                    data.update(mode=value.method,short=value.tentative,edits=len(packet.edits),
                                years=sum('year' in e.kind for e in packet.edits),
                                triple=conflict(text,packet) is not None,sha256=sha256(packet.text.encode()).hexdigest())
                    if mode=='safe':private.append(dict(id=doc,text=text,message=msg,packet=asdict(packet)))
                attempts.append(data)
            stats.append(dict(profile=mode,choices=len(bank),capacity=round(estimate(text,bank),3),attempts=attempts))
        print(doc,group,' '.join(str(s['capacity'])+':'+','.join(a.get('mode','-') for a in s['attempts']) for s in stats),flush=True)
        rows.append(dict(id=doc,words=len(words(text)),group=group,stats=stats))
        output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
        (w/'s120-private.json').write_text(json.dumps(private,ensure_ascii=False))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
