"""Public nine-paragraph follow-up with the same blind reader, masks and edits."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

from research.meaning_length.bench import messages
from .evaluate import check,docs,send,valid,HERE,estimate,Edit,KEYS


def run(w):
    result=[]
    output=w/'long-packets'
    output.mkdir(exist_ok=True)
    for r in list(docs(w))[12:]:
        s=r['text']
        name=r['id']
        source=w/'teacher-long'/(name+'.json')
        if not source.exists():continue
        summary=output/(name+'-out.json')
        if summary.exists():
            rec=json.loads(summary.read_text())
            if rec['input']==sha256(source.read_bytes()).hexdigest():
                result.append(rec)
                continue
        raw=[Edit(**e) for e in json.loads(source.read_text())]
        choices=[e for e in raw if valid(s,e)]
        record=dict(id=name,input=sha256(source.read_bytes()).hexdigest(),words=r['words'],total=len(raw),
                 candidates=len(choices),positions=len(set((e.start,e.end) for e in choices)),
                 bound=round(estimate(s,choices),3),trials=[])
        for mail in messages():
            t=time.monotonic()
            packet=send(s,choices,mail,KEYS[0])
            elapsed=time.monotonic()-t
            rec=check(packet,mail,KEYS[0],True)
            if packet:
                (output/f'{name}-{mail}.json').write_text(json.dumps(asdict(packet),ensure_ascii=False))
            record['trials'].append(dict(payload=mail,seconds=round(elapsed,4),result=rec))
            print(name,record['bound'],mail,round(elapsed,2),rec and rec['mode'],rec and rec['edits'],flush=True)
        result.append(record)
        summary.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        (HERE/'long.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (HERE/'long.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]))
