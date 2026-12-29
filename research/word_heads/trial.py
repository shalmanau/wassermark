"""One fixed P8d presence method and two post-hoc proofs on the same plain and marked answers."""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.special import gammaincc
from wassermark.local_certificate import LocalCertificate
from wassermark.local_race import LocalRace
from wassermark.word_heads import HeadReader
from wassermark.prose_generate import vocabulary
from wassermark.wordcode import words,MIN_WORDS

HERE=Path(__file__).parent
SOURCES=dict(R2L="length-1-v1/length",Q7="qwen7-prose-v1/qwen7",R3="grounded-prose-v1/r3")
LEVELS=(.01,.001)


def items(root):
    for label,folder in SOURCES.items():
        for family in ("ar","fast"):
            rows=[json.loads(line) for line in (root/folder/(family+".jsonl")).read_bytes().splitlines()]
            for r in rows:
                if r['arm'] in ("local","plain"):
                    yield label,family,r["arm"]=="local",r["text"],r["key"]
    for row in json.loads((HERE.parent/"ordinary_prose/answers.json").read_bytes()):
        if row["arm"] in ("plain","presence"):
            yield "R4",row["model"],row["arm"]=="presence",row["text"],row["key"]


def local_p(race,text):
    y=race.detect(text)
    return float(gammaincc(y["units"],y["s1"])) if y["count"]>=MIN_WORDS else 1.


def trial(root,tok,out):
    tokens=vocabulary(tok)
    records=[]
    readers={}
    for idx,(label,family,marked,text,seed) in enumerate(items(root)):
        if seed not in readers:
            race=LocalRace(tokens,np.random.default_rng([8,seed]).bytes(32))
            readers[seed]=HeadReader(race),LocalCertificate(race)
        r,baseline=readers[seed]
        before=local_p(r.race,text)
        digest=sha256(text.encode()).hexdigest()
        r.detect(text)
        tick=time.process_time_ns()
        cert=r.certify(text)
        t1=time.process_time_ns()
        assert cert.clean==r.detect(text)
        record=dict(doc=idx,corpus=label,model=family,marked=marked,sha=digest,seed=seed,
                    heads=dict(**asdict(cert),worst=cert.worst),b7=dict(clean=before),
                    cert_ms=(t1-tick)/1.e6)
        if marked:
            tick=time.process_time_ns()
            old=baseline.bounds(text,k=6).summary()
            record["b7_ms"]=(time.process_time_ns()-tick)/1.e6
            record["b7"].update(dict(deletion=old["delete"],substitution=old["syntax"]["sub"][-1],
                                    insertion=old["syntax"]["ins"][-1]))
            record["b7"]["worst"]=max(record["b7"].values())
            probes=("antidisestablishmentarianism"*9,"высококвалифицированный"*12)
            seq=words(text)
            ids=sorted({0,1,len(seq)//2,len(seq)-1,len(seq)})
            known=[]
            for j in ids:
                for word in probes:
                    t=" ".join(seq[:j]+[word]+seq[j:])
                    assert len(r.race.ids(word))>6
                    hit=r.detect(t)
                    assert hit<=cert.insertion
                    known.append(dict(b7=local_p(r.race,t),heads=hit))
            record["long_insert"]=known
        records.append(record)
    assert len(records)==120 and sum(r["marked"] for r in records)==60
    plus=[r for r in records if r["marked"]]
    summary={}
    for level in LEVELS:
        out_data=summary[str(level)]={}
        for name in ("b7","heads"):
            row={test:sum(bool(r[name][test]<=level) for r in plus)
                 for test in ("clean","deletion","substitution","insertion","worst")}
            row['fp']=sum(not x["marked"] and x[name]["clean"]<=level for x in records)
            row['all_long']=sum(all(a[name]<=level for a in r["long_insert"]) for r in plus)
            row['n_long']=sum(a[name]<=level for r in plus for a in r["long_insert"])
            row["group"]=dict(Counter(r["corpus"]+"-"+r["model"] for r in plus if r[name]["worst"]<=level))
            out_data[name]=row
        print(level,out_data)
    speed={name:np.percentile([r[name] for r in plus],[50,95,99]).tolist() for name in ("cert_ms","b7_ms")}
    print(speed,flush=True)
    out.write_text(json.dumps(dict(summary=summary,ms=speed,records=records),indent=2)+"\n")


if __name__=="__main__":
    trial(*map(Path,sys.argv[1:]))
