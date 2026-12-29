"""Exploratory matched-cell ablation only. This table depends on the text."""
from dataclasses import asdict
import json
from hashlib import sha256
from pathlib import Path
import sys
import time
import numpy as np
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.local_race import LocalRace
from wassermark.prose_generate import vocabulary
from research.word_heads.trial import items,HERE as HEADS

HERE=Path(__file__).parent
MODES=(("rim3",3),("rim3",1),("first3",3),("rim1",3),("first1",3),("first1",1))


class Matched(TrackRace):
    def follow(self,old,ids):
        self.path={(new,v):old.uniform(orig,v)
                   for new,orig,v in zip(self.addresses(ids),old.addresses(ids),ids,strict=True)}

    def uniform(self,address,token_id):
        x=self.path.get((address,token_id))
        return x if x is not None else super().uniform(address,token_id)


def run(root,path,out):
    expected={r['sha']:r for r in json.loads((HEADS/'trial.json').read_bytes())['records'] if r['marked']}
    tok=vocabulary(path)
    output=[]
    readers={}
    for corpus,model,marked,text,seed in items(root):
        if not marked:
            continue
        key=np.random.default_rng([8,seed]).bytes(32)
        old=LocalRace(tok,key)
        if seed not in readers:
            q=Matched(tok,key)
            readers[seed]=(q,[(f"{name}-{scale}",TrackReader(q,mode=name,scale=scale)) for name,scale in MODES])
        q,rs=readers[seed]
        q.follow(old,old.ids(text))
        digest=sha256(text.encode()).hexdigest()
        entry=dict(sha=digest,seed=seed,corpus=corpus,model=model)
        for label,r in rs:
            p=r.detect(text)
            t=time.process_time_ns()
            b=r.certify(text)
            ms=(time.process_time_ns()-t)/1.e6
            assert p==b.clean
            entry[label]=dict(**asdict(b),worst=b.worst,ms=ms)
        assert expected[digest]['heads']=={k:v for k,v in entry["first1-1"].items() if k!='ms'}
        output.append(entry)
    assert len(output)==60
    summary={}
    for name,p in MODES:
        label=f"{name}-{p}"
        sub=[r for r in output if r['model']=='ar4' and r['corpus']=='R4']
        assert len(sub)==6
        s={str(a):[sum(r[label][metric]<=a for r in samples)
                  for samples in (output,sub) for metric in ("clean","worst")] for a in (.01,.001)}
        s['ms']=np.percentile([r[label]['ms'] for r in output],[50,95]).tolist()
        print(label,s,flush=True)
        summary[label]=s
    out.write_text(json.dumps(dict(summary=summary,records=output),indent=2)+"\n")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
