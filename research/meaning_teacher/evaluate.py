"""Measure proposals once. No payload-conditioned variant generation or per-article lookup on reading."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

from research.meaning_studio.frozen import docs,check,KEYS,PAYLOADS
from wassermark.meaning_protocol import read,protected,choose
from wassermark.meaning_text import Edit,estimate,words,apply,WORD_RE,END_RE
from wassermark.meaning_style import guarded

HERE=Path(__file__).parent


def valid(s,e):
    return (0<=e.start<e.end<=len(s) and e.text and
             not END_RE.search(e.text) and not END_RE.search(s[e.start:e.end]) and
             words(s[e.start:e.end])!=words(e.text) and
             all(x[0].isalnum() and x[-1].isalnum() for x in (s[e.start:e.end],e.text)) and
             not (e.start and s[e.start-1].isalnum()) and
             not (e.end<len(s) and s[e.end].isalnum()) and
             all(c.isprintable() or c.isspace() for c in e.text))


def variants(w,name,s):
    entries=json.loads((w/'teacher'/(name+'.json')).read_text())
    raw=[Edit(**e) for e in entries]
    return raw,[e for e in raw if valid(s,e)]


def send(s,choices,mail,key,short=False):
    def write(options):
        return protected(s,mail,options,key=key) or choose(s,mail,options,key=key,short=short)
    return guarded(s,choices,write)


def run(w):
    result=[]
    output=w/'teacher-packets'
    output.mkdir(exist_ok=True)
    for r in docs(w):
        s=r['text']
        name=r['id']
        source=w/'teacher'/(name+'.json')
        if not source.exists() or r['paragraphs']!=4:continue
        summary=output/(name+'-out.json')
        if summary.exists():
            rec=json.loads(summary.read_text())
            if rec['input']==sha256(source.read_bytes()).hexdigest():
                result.append(rec)
                continue
        raw,choices=variants(w,name,s)
        record=dict(id=name,input=sha256(source.read_bytes()).hexdigest(),words=r['words'],total=len(raw),
                 candidates=len(choices),positions=len(set((e.start,e.end) for e in choices)),
                 bound=round(estimate(s,choices),3),trials=[])
        for j,key in enumerate(KEYS):
            for mail in (PAYLOADS if j==0 else PAYLOADS[:2]):
                for short in ((False,True) if len(mail)==1 and j==0 else (False,)):
                    t=time.monotonic()
                    packet=send(s,choices,mail,key,short)
                    elapsed=time.monotonic()-t
                    rec=check(packet,mail,key,j==0 and not short)
                    if packet and not j and not short:
                        (output/f'{name}-{mail}.json').write_text(json.dumps(asdict(packet),ensure_ascii=False))
                    record['trials'].append(dict(seed=j,payload=mail,weak=short,seconds=round(elapsed,4),result=rec))
        result.append(record)
        print(name,len(raw),len(choices),record['bound'],[q['result'] and q['result']['mode'] for q in record['trials']],flush=True)
        summary.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        (HERE/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (HERE/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]))
