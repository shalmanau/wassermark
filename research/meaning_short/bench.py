"""One sign, multiple prompts, including non-writes in the denominator."""
from dataclasses import asdict
from pathlib import Path
import json
import hashlib
import sys
import time

from research.meaning_studio.negatives import KEYS
from wassermark.meaning_short import tentative,write_short
from wassermark.meaning_text import Edit,decode,encode,estimate


MESSAGES=('h','я','4','Ю')


def test(text,edits,mail=MESSAGES):
    records=[]
    for j,key in enumerate(KEYS):
        for msg in mail:
            t=time.perf_counter()
            packet=encode(text,msg,edits,key=key)
            mode=None
            if packet:
                mode='A' if packet.protected else 'B'
                assert decode(packet.text,key=key).message==msg
            else:
                packet=write_short(text,msg,edits,key=key)
                if packet:
                    mode='C'
                    assert decode(packet.text,key=key) is None
                    assert tentative(packet.text,key=key)==msg
            records.append(dict(j=j,message=msg,mode=mode,
                          changes=len(packet.edits) if packet else None,
                          digest=hashlib.sha256(packet.text.encode()).hexdigest() if packet else None,
                          elapsed=round(time.perf_counter()-t,5)))
    return records


def bench(folder,output):
    rows=[]
    for file in sorted(folder.glob('wiki-*.json')):
        r=json.loads(file.read_bytes())
        text=r['text']
        edits=[Edit(**e) for e in r['edits']]
        for version in ('normal','mentions'):
            if version=='mentions':edits.extend(Edit(**e) for e in r['names'])
            tests=test(text,edits)
            print(file.stem,version,round(estimate(text,edits),2),
                  ''.join(z['mode'] or '-' for z in tests),flush=True)
            rows.append(dict(doc=file.stem,version=version,bits=round(estimate(text,edits),3),trials=tests))
    output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':bench(*map(Path,sys.argv[1:]))
