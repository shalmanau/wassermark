"""Literal single-word edits, never re-render after an edit; score raw text only."""
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from wassermark.event_code import EventKey,Q
from wassermark.event_text import EventText,render,extract,_WORD,aliases,vocabulary,normalize

HERE=Path(__file__).parent


def run(n,lang):
    rows=[]
    for seed,body in ((632891,bytes(n)),(632893,b"\xff"*n)):
        reader=EventText(EventKey.demo(seed))
        events=reader.encode(body)
        original=render(events,lang)
        assert events==extract(original)
        hits=[m for m in _WORD.finditer(original) if normalize(m[0]) in aliases()]
        ids=[aliases()[normalize(m[0])] for m in hits]
        assert ids==[v for row in events for v in enumerate(row)]
        counts=Counter()
        times=[]
        failures=[]
        for pos,(m,(role,val)) in enumerate(zip(hits,ids,strict=True)):
            for target in [None,*range(Q)]:
                if val==target:
                    continue
                edit="erasure" if target is None else "replacement"
                word="" if target is None else vocabulary()[role][target]["form" if lang=="ru" else "en"]
                text=original[:m.start()]+word+original[m.end():]
                start=time.process_time_ns()
                received=reader.detect(text)
                times.append((time.process_time_ns()-start)/1e6)
                counts[edit]+=1
                if received.detected and received.data==body and received.size==n:
                    counts[edit+"_correct"]+=1
                else:
                    counts["wrong" if received.detected else "abstain"]+=1
                    if len(failures)<3:
                        failures.append([pos,target,text])
        item=dict(lang=lang,n=n,seed=seed,**dict(counts),ms=np.percentile(times,[50,95,99]).tolist(),
                  failures=failures)
        rows.append(item)
        print(n,lang,seed,len(failures),item["ms"][:2],flush=True)
    return rows


if __name__=="__main__":
    data=[]
    for n in range(2,9):
        for lang in ("ru","en"):
            data.extend(run(n,lang))
    (HERE/"words.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")
